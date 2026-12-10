"""The yardsticks of a pricing team.

- Deviance: the fit of the predicted means, in the loss each model is fitted with.
- Lorenz curve and Gini: how well the predicted rate ranks the risks. Policies sorted from
  the lowest to the highest predicted rate; x = share of the exposure, y = share of the
  losses. Gini = 1 - 2 x area under the curve: 0 for a flat tariff.
- Lift chart: actual against predicted by decile of the prediction.
- Double lift: policies sorted by the ratio of two models' predictions; in each decile,
  the model closer to the actual losses is the better one where they disagree.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_tweedie_deviance


def deviance(y: np.ndarray, mu: np.ndarray, weights: np.ndarray | None, power: float) -> float:
    """Mean unit deviance of the Tweedie family: power 1 Poisson, 2 Gamma."""
    return float(mean_tweedie_deviance(y, mu, sample_weight=weights, power=power))


def deviance_explained(y, mu, weights, power: float) -> float:
    """1 - deviance / deviance of a flat prediction (the weighted mean)."""
    flat = np.full_like(np.asarray(mu, dtype=float), np.average(y, weights=weights))
    return 1.0 - deviance(y, mu, weights, power) / deviance(y, flat, weights, power)


# ============================================================================
# Lorenz curve and Gini
# ============================================================================
def lorenz_curve(loss: np.ndarray, rate: np.ndarray, exposure: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Cumulative shares of exposure and of losses, from the lowest predicted rate."""
    order = np.argsort(rate, kind="stable")
    x = np.concatenate([[0.0], np.cumsum(exposure[order])])
    y = np.concatenate([[0.0], np.cumsum(loss[order])])
    return x / x[-1], y / y[-1]


def gini(loss: np.ndarray, rate: np.ndarray, exposure: np.ndarray) -> float:
    x, y = lorenz_curve(loss, rate, exposure)
    return float(1.0 - 2.0 * np.trapezoid(y, x))


def bootstrap_gini(
    loss: np.ndarray,
    rates: dict[str, np.ndarray],
    exposure: np.ndarray,
    groups: np.ndarray,
    n_boot: int,
    seed: int = 0,
) -> pd.DataFrame:
    """Gini of each model on resamples of the groups (one row per resample, one column per model).

    Groups (one policyholder seen several times) are drawn with replacement, so that their
    policies stay together. A resample is a weight per policy: how many times its group was
    drawn. The order of each model's predictions is sorted once.
    """
    rng = np.random.default_rng(seed)
    codes, n_groups = pd.factorize(groups)[0], len(np.unique(groups))
    orders = {m: np.argsort(r, kind="stable") for m, r in rates.items()}
    out = np.empty((n_boot, len(rates)))
    for b in range(n_boot):
        draws = np.bincount(rng.integers(0, n_groups, n_groups), minlength=n_groups)[codes]
        for j, order in enumerate(orders.values()):
            e = np.concatenate([[0.0], np.cumsum((exposure * draws)[order])])
            s = np.concatenate([[0.0], np.cumsum((loss * draws)[order])])
            out[b, j] = 1.0 - 2.0 * np.trapezoid(s / s[-1], e / e[-1])
    return pd.DataFrame(out, columns=list(rates))


# ============================================================================
# Lift charts
# ============================================================================
def weighted_bins(score: np.ndarray, exposure: np.ndarray, n_bins: int) -> np.ndarray:
    """Bin 0..n_bins-1 per policy, by quantiles of the score, each with the same exposure."""
    order = np.argsort(score, kind="stable")
    cum = np.cumsum(exposure[order]) / exposure.sum()
    bins = np.empty(len(score), dtype=int)
    bins[order] = np.minimum((cum * n_bins - 1e-12).astype(int), n_bins - 1)
    return bins


def lift_table(loss: np.ndarray, rate: np.ndarray, exposure: np.ndarray, n_bins: int) -> pd.DataFrame:
    """Actual and predicted loss per year by bin of predicted rate."""
    b = weighted_bins(rate, exposure, n_bins)
    df = pd.DataFrame({"bin": b + 1, "exposure": exposure, "loss": loss, "pred": rate * exposure})
    t = df.groupby("bin").sum()
    t["actual_rate"] = t["loss"] / t["exposure"]
    t["predicted_rate"] = t["pred"] / t["exposure"]
    return t.reset_index()


def double_lift(
    loss: np.ndarray, rate_a: np.ndarray, rate_b: np.ndarray, exposure: np.ndarray, n_bins: int
) -> pd.DataFrame:
    """Double lift of model b against model a: bins of the ratio b / a.

    In each bin, actual and predicted losses as a ratio to the portfolio average (each
    model rebalanced to the actual total first, so that only the ranking is compared).
    """
    total = loss.sum()
    pa = rate_a * exposure * total / (rate_a * exposure).sum()
    pb = rate_b * exposure * total / (rate_b * exposure).sum()
    b = weighted_bins(rate_b / rate_a, exposure, n_bins)
    df = pd.DataFrame({"bin": b + 1, "exposure": exposure, "actual": loss, "a": pa, "b": pb})
    t = df.groupby("bin").sum()
    avg = total / exposure.sum()
    for c in ["actual", "a", "b"]:
        t[c] = t[c] / t["exposure"] / avg
    t["ratio_b_to_a"] = t["b"] / t["a"]
    return t.reset_index()


def double_lift_error(table: pd.DataFrame) -> dict[str, float]:
    """Exposure-weighted mean absolute gap between each model and the actual, over the bins."""
    w = table["exposure"] / table["exposure"].sum()
    return {
        "a": float((w * (table["a"] - table["actual"]).abs()).sum()),
        "b": float((w * (table["b"] - table["actual"]).abs()).sum()),
    }
