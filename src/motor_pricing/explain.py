"""Explaining the gradient boosting models in the GLM's own terms.

Both models predict log(expected value) as a sum of contributions, so both can be read as
relativities, exp(contribution):
- GLM: the contribution of a factor is its term x'beta. Centred on the portfolio, these
  terms are exactly the GLM's SHAP values.
- GBM: TreeSHAP splits each policy's log prediction into one contribution per input
  (LightGBM's own exact implementation, categorical splits included), and partial
  dependence on the log scale gives the average effect of one input, like a GLM curve.
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from motor_pricing.models.glm import PricingGLM

# GLM term of each raw input
TERM_OF_INPUT = {
    "DrivAge": "DrivAgeBand",
    "VehAge": "VehAgeBand",
    "VehPower": "VehPowerBand",
    "BonusMalus": "BonusMalusBand",
    "LogDensity": "LogDensity",
    "VehBrand": "VehBrand",
    "VehGas": "VehGas",
    "Region": "Region",
}


def glm_contributions(glm: PricingGLM, df: pd.DataFrame, weights: np.ndarray | None = None) -> pd.DataFrame:
    """Each GLM term's contribution to log(prediction), centred on its weighted mean."""
    X = glm.design(df)
    out = {}
    for term in glm.terms:
        cols = [i for i, c in enumerate(glm.columns_) if c == term or c.startswith(f"{term}[")]
        contrib = X[:, cols] @ glm.params_.to_numpy()[cols]
        out[term] = contrib - np.average(contrib, weights=weights)
    return pd.DataFrame(out, index=df.index)


def gbm_shap(booster: lgb.Booster, X: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """TreeSHAP values on the log scale (one column per input) and the expected value."""
    contrib = booster.predict(X, num_iteration=booster.best_iteration, pred_contrib=True)
    return pd.DataFrame(contrib[:, :-1], columns=X.columns, index=X.index), contrib[:, -1]


def partial_dependence(booster: lgb.Booster, X: pd.DataFrame, feature: str, values) -> np.ndarray:
    """Mean log prediction with the feature set to each value, every other input as observed."""
    out = []
    Xc = X.copy()
    for v in values:
        if isinstance(X[feature].dtype, pd.CategoricalDtype):
            Xc[feature] = pd.Categorical([v] * len(Xc), categories=X[feature].cat.categories)
        else:
            Xc[feature] = v
        out.append(booster.predict(Xc, num_iteration=booster.best_iteration, raw_score=True).mean())
    return np.array(out)


def shap_by_value(shap: pd.Series, values: pd.Series, weights: np.ndarray | None = None) -> pd.Series:
    """Mean SHAP value at each value of the input: the GBM's relativity curve (log scale)."""
    w = np.ones(len(shap)) if weights is None else weights
    df = pd.DataFrame({"s": shap.to_numpy() * w, "w": w, "v": values.to_numpy()})
    g = df.groupby("v", observed=True).sum()
    return g["s"] / g["w"]


def importance(contrib: pd.DataFrame, weights: np.ndarray | None = None) -> pd.Series:
    """Mean absolute contribution of each input to log(prediction), largest first."""
    return contrib.abs().apply(lambda c: np.average(c, weights=weights)).sort_values(ascending=False)


def _grid_frame(X: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Every row of X combined with the values of `features` taken from every row of X.

    Row i * n + r holds row r of X with `features` set to their values in row i.
    """
    n = len(X)
    rep = X.iloc[np.tile(np.arange(n), n)].reset_index(drop=True)
    for f in features:
        vals = X[f].to_numpy()[np.repeat(np.arange(n), n)]
        if isinstance(X[f].dtype, pd.CategoricalDtype):
            rep[f] = pd.Categorical(vals, categories=X[f].cat.categories)
        else:
            rep[f] = vals
    return rep


def _centred_pd(booster: lgb.Booster, X: pd.DataFrame, features: list[str]) -> np.ndarray:
    """Partial dependence (log scale) on `features` at each row's own values, centred."""
    n = len(X)
    raw = booster.predict(_grid_frame(X, features), num_iteration=booster.best_iteration, raw_score=True)
    pd_ = raw.reshape(n, n).mean(axis=1)
    return pd_ - pd_.mean()


def h_statistics(booster: lgb.Booster, X: pd.DataFrame) -> pd.DataFrame:
    """Friedman's H statistic of every pair of inputs, on the log scale.

    H^2 is the share of the joint effect of a pair that is not the sum of the two effects;
    `strength` is the root mean square of that non-additive part, in log units, comparable
    to a relativity: exp(strength) - 1 is the typical size of the interaction. Exact for
    any model (computed from its predictions), categorical inputs included; quadratic in
    the sample size, so run on a few hundred policies.
    """
    one = {f: _centred_pd(booster, X, [f]) for f in X.columns}
    rows = []
    cols = list(X.columns)
    for i, a in enumerate(cols):
        for b in cols[i + 1 :]:
            joint = _centred_pd(booster, X, [a, b])
            inter = joint - one[a] - one[b]
            rows.append(
                {
                    "input_1": a,
                    "input_2": b,
                    "H": float(np.sqrt(np.sum(inter**2) / np.sum(joint**2))),
                    "strength": float(np.sqrt(np.mean(inter**2))),
                }
            )
    return pd.DataFrame(rows).sort_values("strength", ascending=False).reset_index(drop=True)
