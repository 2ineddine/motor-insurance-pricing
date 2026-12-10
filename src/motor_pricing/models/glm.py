"""GLMs the way a pricing team fits them, on statsmodels.

- Rating factors are banded and enter as categories; each band's coefficient is a
  relativity, exp(beta), against a reference band, the one with the most exposure.
- Continuous inputs (log density) enter linearly, centred on their mean so that the
  intercept is the rate of a policy in every reference band at the average density.
- Frequency: Poisson, log link, log(exposure) as offset.
  Severity: Gamma, log link, one row per claim.
  Pure premium: Tweedie, log link, loss per year as response and exposure as weight.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import linalg, optimize, stats

log = logging.getLogger(__name__)

Z95 = stats.norm.ppf(0.975)


def make_family(name: str, var_power: float | None = None) -> sm.families.Family:
    log_link = sm.families.links.Log()
    if name == "poisson":
        return sm.families.Poisson(log_link)
    if name == "gamma":
        return sm.families.Gamma(log_link)
    if name == "tweedie":
        return sm.families.Tweedie(link=log_link, var_power=var_power)
    raise ValueError(f"unknown family {name}")


@dataclass
class PricingGLM:
    """A log-link GLM on banded factors and centred numeric inputs."""

    family: str  # poisson, gamma or tweedie
    factors: list[str]  # categorical columns
    numeric: list[str] = field(default_factory=list)
    var_power: float | None = None  # Tweedie only

    # Set by fit
    levels_: dict[str, list[str]] = field(default_factory=dict, repr=False)  # reference first
    columns_: list[str] = field(default_factory=list, repr=False)
    centers_: dict[str, float] = field(default_factory=dict, repr=False)
    params_: pd.Series | None = field(default=None, repr=False)
    bse_: pd.Series | None = field(default=None, repr=False)
    scale_: float = 1.0
    deviance_: float = np.nan
    df_resid_: float = np.nan
    nobs_: int = 0

    @property
    def terms(self) -> list[str]:
        return [*self.factors, *self.numeric]

    # ------------------------------------------------------------------ design
    def design(self, df: pd.DataFrame) -> np.ndarray:
        """Intercept, one dummy per non-reference level, centred numeric columns."""
        X = np.zeros((len(df), len(self.columns_)))
        X[:, 0] = 1.0
        j = 1
        for f in self.factors:
            values = df[f].astype(str).to_numpy()
            unknown = ~np.isin(values, self.levels_[f])
            if unknown.any():
                raise ValueError(f"{f}: levels unseen in training {set(values[unknown])}")
            for level in self.levels_[f][1:]:
                X[:, j] = values == level
                j += 1
        for c in self.numeric:
            X[:, j] = df[c].to_numpy(dtype=float) - self.centers_[c]
            j += 1
        return X

    def _set_levels(self, df: pd.DataFrame, weights: np.ndarray) -> None:
        self.levels_ = {}
        for f in self.factors:
            w = pd.Series(weights, index=df.index).groupby(df[f].astype(str)).sum()
            w = w[w > 0]
            ref = w.idxmax()
            others = [lvl for lvl in _ordered_levels(df[f]) if lvl in w.index and lvl != ref]
            self.levels_[f] = [ref, *others]
        self.centers_ = {c: float(np.average(df[c], weights=weights)) for c in self.numeric}
        self.columns_ = [
            "Intercept",
            *(f"{f}[{lvl}]" for f in self.factors for lvl in self.levels_[f][1:]),
            *self.numeric,
        ]

    # ------------------------------------------------------------------ fit / predict
    def fit(
        self,
        df: pd.DataFrame,
        y: np.ndarray,
        exposure: np.ndarray | None = None,
        weights: np.ndarray | None = None,
        offset: np.ndarray | None = None,
    ) -> PricingGLM:
        """Poisson: y = claim counts, exposure as offset. Gamma: y = claim amounts.
        Tweedie: y = loss per year, weights = exposure.
        offset: a known log relativity, added to log(exposure) (prediction excludes it)."""
        n = len(df)
        ref_weights = exposure if exposure is not None else weights if weights is not None else np.ones(n)
        self._set_levels(df, np.asarray(ref_weights, dtype=float))
        X = self.design(df)
        log_expo = np.log(exposure) if exposure is not None else 0.0
        offset = (
            None if exposure is None and offset is None else log_expo + (0.0 if offset is None else offset)
        )
        res = irls(X, np.asarray(y, dtype=float), make_family(self.family, self.var_power), offset, weights)
        if not res["converged"]:
            log.warning("%s GLM did not converge", self.family)
        self.params_ = pd.Series(res["params"], index=self.columns_)
        self.bse_ = pd.Series(res["bse"], index=self.columns_)
        self.scale_, self.deviance_ = res["scale"], res["deviance"]
        self.df_resid_, self.nobs_ = res["df_resid"], len(df)
        return self

    def predict_log(self, df: pd.DataFrame) -> np.ndarray:
        return self.design(df) @ self.params_.to_numpy()

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Expected value per unit: frequency per year, cost per claim or loss per year."""
        return np.exp(self.predict_log(df))

    # ------------------------------------------------------------------ outputs
    def relativities(self, df: pd.DataFrame | None = None, weights: np.ndarray | None = None) -> pd.DataFrame:
        """One row per level of each factor: relativity exp(beta) and its 95% interval.

        Numeric inputs get one row: the relativity per unit (for LogDensity, per factor e
        of density). With df and weights, adds each level's share of the weight.
        """
        rows = []
        for f in self.factors:
            for i, level in enumerate(self.levels_[f]):
                name = f"{f}[{level}]"
                beta, se = (0.0, 0.0) if i == 0 else (self.params_[name], self.bse_[name])
                rows.append((f, level, i == 0, beta, se))
        for c in self.numeric:
            rows.append((c, "per unit", False, self.params_[c], self.bse_[c]))
        out = pd.DataFrame(rows, columns=["factor", "level", "reference", "beta", "se"])
        out["relativity"] = np.exp(out["beta"])
        out["low"] = np.exp(out["beta"] - Z95 * out["se"])
        out["high"] = np.exp(out["beta"] + Z95 * out["se"])
        if df is not None:
            w = np.ones(len(df)) if weights is None else np.asarray(weights, dtype=float)
            shares = {}
            for f in self.factors:
                s = pd.Series(w, index=df.index).groupby(df[f].astype(str)).sum() / w.sum()
                shares.update({(f, lvl): v for lvl, v in s.items()})
            out["share"] = [
                shares.get((f, lvl), np.nan) for f, lvl in zip(out["factor"], out["level"], strict=True)
            ]
        return out

    @property
    def base_rate(self) -> float:
        """Expected value of a policy in every reference band, at the mean of numeric inputs."""
        return float(np.exp(self.params_["Intercept"]))

    def n_params(self) -> int:
        return len(self.params_)


# ============================================================================
# Fitting
# ============================================================================
def irls(
    X: np.ndarray,
    y: np.ndarray,
    family: sm.families.Family,
    offset: np.ndarray | None = None,
    var_weights: np.ndarray | None = None,
    maxiter: int = 50,
    tol: float = 1e-10,
) -> dict:
    """Iteratively reweighted least squares for a log-link GLM, on the normal equations.

    statsmodels' own fit solves an n x k least-squares problem at each iteration, about
    50 s here; X'WX is only k x k, and the designs (dummies of well-filled bands) are well
    conditioned. Same estimates, standard errors and dispersion as statsmodels (tested).
    """
    n, k = X.shape
    w0 = np.ones(n) if var_weights is None else np.asarray(var_weights, dtype=float)
    off = np.zeros(n) if offset is None else np.asarray(offset, dtype=float)
    mu = (y + np.average(y, weights=w0)) / 2.0  # statsmodels' starting values
    eta = np.log(mu)
    dev_old, converged = np.inf, False
    for _ in range(maxiter):
        W = w0 * mu**2 / family.variance(mu)  # log link: (dmu/deta)^2 / V(mu)
        z = eta - off + (y - mu) / mu
        XtW = X.T * W
        beta = linalg.solve(XtW @ X, XtW @ z, assume_a="pos")
        eta = X @ beta + off
        mu = np.exp(eta)
        dev = float(family.deviance(y, mu, var_weights=w0))
        if abs(dev - dev_old) <= tol * (abs(dev) + 0.1):
            converged = True
            break
        dev_old = dev
    W = w0 * mu**2 / family.variance(mu)
    df_resid = n - k
    if isinstance(family, sm.families.Poisson):
        scale = 1.0
    else:  # Pearson estimate of the dispersion, as statsmodels
        scale = float(np.sum(w0 * (y - mu) ** 2 / family.variance(mu)) / df_resid)
    cov = scale * linalg.inv((X.T * W) @ X)
    return {
        "params": beta,
        "bse": np.sqrt(np.diag(cov)),
        "scale": scale,
        "deviance": dev,
        "df_resid": float(df_resid),
        "converged": converged,
    }


def _ordered_levels(s: pd.Series) -> list[str]:
    if isinstance(s.dtype, pd.CategoricalDtype):
        cats = [str(c) for c in s.cat.categories]
        if all(c.lstrip("R").isdigit() for c in cats):  # regions R11, R21, ...
            return sorted(cats)
        return cats
    return sorted(s.astype(str).unique())


# ============================================================================
# Factor selection
# ============================================================================
def drop_term_test(full: PricingGLM, reduced: PricingGLM) -> tuple[float, float, int]:
    """Test of the term(s) in full but not in reduced.

    Poisson: likelihood ratio, chi-squared. Gamma and Tweedie (dispersion estimated):
    F test with the full model's dispersion. Returns (statistic, p-value, degrees of freedom).
    """
    df_diff = int(round(reduced.df_resid_ - full.df_resid_))
    delta = reduced.deviance_ - full.deviance_
    if full.family == "poisson":
        stat = delta
        p = stats.chi2.sf(stat, df_diff)
    else:
        stat = delta / df_diff / full.scale_
        p = stats.f.sf(stat, df_diff, full.df_resid_)
    return float(stat), float(p), df_diff


def backward_eliminate(
    template: PricingGLM, df: pd.DataFrame, alpha: float, **fit_kwargs
) -> tuple[PricingGLM, pd.DataFrame]:
    """Drop, one at a time, the least significant term while its p-value is above alpha.

    Returns the final model and every test made (one row per round and term).
    """
    factors, numeric = list(template.factors), list(template.numeric)
    tests = []
    for rnd in range(1, len(factors) + len(numeric) + 1):
        full = PricingGLM(template.family, factors, numeric, template.var_power).fit(df, **fit_kwargs)
        round_tests = []
        for term in [*factors, *numeric]:
            reduced = PricingGLM(
                template.family,
                [f for f in factors if f != term],
                [c for c in numeric if c != term],
                template.var_power,
            ).fit(df, **fit_kwargs)
            stat, p, dof = drop_term_test(full, reduced)
            round_tests.append({"round": rnd, "term": term, "df": dof, "statistic": stat, "p_value": p})
            log.info("  round %d  %-16s df=%2d  stat=%10.1f  p=%.2g", rnd, term, dof, stat, p)
        tests.extend(round_tests)
        worst = max(round_tests, key=lambda t: t["p_value"])
        if worst["p_value"] <= alpha:
            return full, pd.DataFrame(tests)
        log.info("  dropped %s (p = %.3f)", worst["term"], worst["p_value"])
        factors = [f for f in factors if f != worst["term"]]
        numeric = [c for c in numeric if c != worst["term"]]
    raise RuntimeError("every term was dropped")


# ============================================================================
# Tweedie power
# ============================================================================
def tweedie_loglik(y: np.ndarray, mu: np.ndarray, weights: np.ndarray, power: float) -> tuple[float, float]:
    """Log-likelihood maximised over the dispersion phi (series density of Dunn & Smyth).

    Returns (log-likelihood, phi).
    """
    family = sm.families.Tweedie(link=sm.families.links.Log(), var_power=power, eql=False)

    def nll(log_phi: float) -> float:
        return -float(np.sum(family.loglike_obs(y, mu, var_weights=weights, scale=np.exp(log_phi))))

    best = optimize.minimize_scalar(nll, bounds=(np.log(1e-2), np.log(1e6)), method="bounded")
    return -float(best.fun), float(np.exp(best.x))


def tweedie_profile(
    template: PricingGLM, df: pd.DataFrame, y: np.ndarray, weights: np.ndarray, powers: list[float]
) -> pd.DataFrame:
    """Profile log-likelihood of the Tweedie power: fit the GLM at each power, then phi."""
    rows = []
    for p in powers:
        glm = PricingGLM("tweedie", template.factors, template.numeric, var_power=p).fit(
            df, y, weights=weights
        )
        ll, phi = tweedie_loglik(y, glm.predict(df), weights, p)
        rows.append({"power": p, "loglik": ll, "phi": phi})
        log.info("  Tweedie p=%.2f  log-likelihood=%.1f  phi=%.1f", p, ll, phi)
    return pd.DataFrame(rows)
