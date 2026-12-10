"""Large claims: capping, the loading that spreads the excess, and tail diagnostics.

A claim above the threshold u is cut at u. What lies above (the excess) is too rare to be
priced by risk factor, so it is charged to every policy in proportion to its capped
expected cost: premium = capped prediction x (1 + loading), with
loading = sum of excesses / sum of capped amounts on the training claims.
"""

from __future__ import annotations

import numpy as np


def cap(amounts: np.ndarray, threshold: float) -> np.ndarray:
    """Claim amounts cut at the threshold."""
    return np.minimum(np.asarray(amounts, dtype=float), threshold)


def excess(amounts: np.ndarray, threshold: float) -> np.ndarray:
    """What each claim costs above the threshold (0 below it)."""
    return np.maximum(np.asarray(amounts, dtype=float) - threshold, 0.0)


def loading(amounts: np.ndarray, threshold: float) -> float:
    """Proportional loading that restores the cost removed by capping."""
    return float(excess(amounts, threshold).sum() / cap(amounts, threshold).sum())


def mean_excess(amounts: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    """Mean excess e(u) = E[X - u | X > u] at each threshold: linear and rising for a Pareto tail."""
    x = np.asarray(amounts, dtype=float)
    return np.array([(x[x > u] - u).mean() if (x > u).any() else np.nan for u in thresholds])


def hill(amounts: np.ndarray, k: int) -> float:
    """Hill estimate of the Pareto tail index alpha from the k largest claims.

    alpha <= 2 means an infinite variance, alpha <= 1 an infinite mean.
    """
    x = np.sort(np.asarray(amounts, dtype=float))
    top = np.log(x[-k:])
    return float(1.0 / np.mean(top - np.log(x[-k - 1])))
