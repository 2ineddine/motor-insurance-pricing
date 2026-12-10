"""Pricing metrics: Lorenz curve, Gini, lift and double lift, bootstrap."""

import numpy as np
import pytest

from motor_pricing.evaluation import metrics as mx


@pytest.fixture()
def book():
    rng = np.random.default_rng(0)
    n = 20_000
    expo = rng.uniform(0.2, 1.0, n)
    rate = rng.lognormal(0, 0.6, n) * 0.1
    loss = rng.poisson(rate * expo) * 1000.0
    return loss, rate, expo


def test_gini_of_flat_and_random_prediction_is_zero(book):
    loss, rate, expo = book
    assert mx.gini(loss, np.ones_like(rate), expo) == pytest.approx(0.0, abs=0.02)
    rng = np.random.default_rng(1)
    assert abs(mx.gini(loss, rng.random(len(rate)), expo)) < 0.03


def test_gini_rewards_ranking_and_ignores_scale(book):
    loss, rate, expo = book
    g = mx.gini(loss, rate, expo)
    assert g > 0.2
    assert mx.gini(loss, 7.5 * rate, expo) == pytest.approx(g)
    assert mx.gini(loss, -rate, expo) < 0  # reversed ranking


def test_lorenz_curve_runs_from_origin_to_one(book):
    x, y = mx.lorenz_curve(*book)
    assert (x[0], y[0], x[-1], y[-1]) == (0.0, 0.0, 1.0, 1.0)
    assert np.all(np.diff(x) >= 0) and np.all(np.diff(y) >= 0)


def test_bins_hold_equal_exposure(book):
    _, rate, expo = book
    bins = mx.weighted_bins(rate, expo, 10)
    shares = np.bincount(bins, weights=expo) / expo.sum()
    np.testing.assert_allclose(shares, 0.1, atol=0.002)


def test_double_lift_is_balanced_and_favours_the_true_model(book):
    loss, rate, expo = book
    rng = np.random.default_rng(2)
    noisy = rate * rng.lognormal(0, 0.5, len(rate))
    t = mx.double_lift(loss, noisy, rate, expo, 5)
    for c in ["actual", "a", "b"]:
        assert np.average(t[c], weights=t["exposure"]) == pytest.approx(1.0)
    err = mx.double_lift_error(t)
    assert err["b"] < err["a"]


def test_deviance_explained(book):
    loss, rate, expo = book
    y = loss / 1000 / expo
    assert mx.deviance_explained(y, rate, expo, 1.0) > 0
    flat = np.full_like(rate, np.average(y, weights=expo))
    assert mx.deviance_explained(y, flat, expo, 1.0) == pytest.approx(0.0)


def test_bootstrap_gini_centres_on_the_point_estimate(book):
    loss, rate, expo = book
    groups = np.arange(len(loss)) // 2
    boot = mx.bootstrap_gini(loss, {"m": rate}, expo, groups, 200)
    assert boot.shape == (200, 1)
    assert boot["m"].mean() == pytest.approx(mx.gini(loss, rate, expo), abs=0.01)
