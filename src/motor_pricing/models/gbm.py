"""Gradient boosting challengers on LightGBM, with the GLMs' losses.

- Frequency: Poisson loss on the claim rate N / exposure, weighted by exposure. Its
  gradient, exposure x exp(f) - N, is the one of a Poisson model with log(exposure) as
  offset: the two formulations fit the same model.
- Severity: Gamma loss on capped claim amounts, one row per claim.
- Pure premium: Tweedie loss on the capped loss per year, weighted by exposure.

The inputs are the GLMs' raw ones, unbanded: the trees find their own cut points and
interactions. Bonus-malus is constrained to raise the prediction.
"""

from __future__ import annotations

import itertools
import logging
import time
from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

# The early-stopping metric of each objective: its deviance or negative log-likelihood
METRICS = {"poisson": "poisson", "gamma": "gamma_deviance", "tweedie": "tweedie"}


@dataclass
class Sample:
    X: pd.DataFrame
    y: np.ndarray
    w: np.ndarray | None = None


def inputs(df: pd.DataFrame, numeric: list[str], categorical: list[str]) -> pd.DataFrame:
    """Model inputs: numeric columns as they are, categorical ones as pandas categories."""
    return df[[*numeric, *categorical]].copy()


def fit_gbm(
    objective: str,
    train: Sample,
    valid: Sample,
    cfg: dict,
    extra_params: dict | None = None,
    monotone: list[str] | None = None,
    seed: int = 0,
) -> tuple[lgb.Booster, pd.DataFrame]:
    """Grid over tree size, each early-stopped on validation; returns the best and the grid."""
    gcfg = cfg["gbm"]
    features = list(train.X.columns)
    constraints = [1 if f in (monotone or []) else 0 for f in features]
    dtrain = lgb.Dataset(train.X, train.y, weight=train.w, free_raw_data=False)
    dvalid = lgb.Dataset(valid.X, valid.y, weight=valid.w, reference=dtrain, free_raw_data=False)

    grid = gcfg["grid"]
    keys = list(grid)
    results, best, best_score = [], None, np.inf
    for values in itertools.product(*(grid[k] for k in keys)):
        params = {
            **gcfg["base"],
            **dict(zip(keys, values, strict=True)),
            **(extra_params or {}),
            "objective": objective,
            "metric": METRICS[objective],
            "monotone_constraints": constraints,
            "monotone_constraints_method": "advanced",
            "seed": seed,
            "num_threads": 4,
        }
        start = time.time()
        booster = lgb.train(
            params,
            dtrain,
            num_boost_round=gcfg["num_boost_round"],
            valid_sets=[dvalid],
            valid_names=["valid"],
            callbacks=[lgb.early_stopping(gcfg["early_stopping_rounds"], verbose=False)],
        )
        score = booster.best_score["valid"][METRICS[objective]]
        results.append(
            {
                **dict(zip(keys, values, strict=True)),
                "trees": booster.best_iteration,
                "valid_score": score,
                "seconds": round(time.time() - start, 1),
            }
        )
        log.info(
            "  %s %s: %d trees, valid %s = %.6f",
            objective,
            dict(zip(keys, values, strict=True)),
            booster.best_iteration,
            METRICS[objective],
            score,
        )
        if score < best_score:
            best, best_score = booster, score
    return best, pd.DataFrame(results)


def predict(booster: lgb.Booster, X: pd.DataFrame) -> np.ndarray:
    """Expected value per unit (the log link is applied by LightGBM)."""
    return booster.predict(X, num_iteration=booster.best_iteration)


def predict_log(booster: lgb.Booster, X: pd.DataFrame) -> np.ndarray:
    return booster.predict(X, num_iteration=booster.best_iteration, raw_score=True)
