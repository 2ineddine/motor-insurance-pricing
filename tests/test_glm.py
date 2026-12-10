"""The GLM wrapper: IRLS against statsmodels, recovery of known relativities, selection."""

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from motor_pricing.models.glm import PricingGLM, backward_eliminate, make_family, tweedie_loglik


@pytest.fixture(scope="module")
def portfolio():
    rng = np.random.default_rng(0)
    n = 150_000
    df = pd.DataFrame(
        {
            "age": rng.choice(["young", "mid", "old"], n, p=[0.2, 0.6, 0.2]),
            "zone": rng.choice(list("ABCD"), n),
            "noise": rng.choice(["x", "y"], n),
            "logd": rng.normal(6, 1.5, n),
        }
    )
    df["exposure"] = rng.uniform(0.1, 1.0, n)
    true = {"young": np.log(2.0), "mid": 0.0, "old": np.log(0.8)}
    eta = (
        np.log(0.08)
        + df["age"].map(true)
        + 0.1 * (df["logd"] - 6)
        + df["zone"].map(dict(A=0, B=0.2, C=-0.1, D=0.3))
    )
    df["n"] = rng.poisson(np.exp(eta) * df["exposure"])
    df["sev"] = rng.gamma(2.0, np.exp(7 + 0.3 * (df["age"] == "young")) / 2.0)
    return df


def test_poisson_recovers_relativities(portfolio):
    glm = PricingGLM("poisson", ["age", "zone"], ["logd"]).fit(
        portfolio, portfolio["n"].to_numpy(), exposure=portfolio["exposure"].to_numpy()
    )
    rel = glm.relativities().set_index(["factor", "level"])
    assert glm.levels_["age"][0] == "mid"  # reference = most exposure
    assert rel.loc[("age", "young"), "relativity"] == pytest.approx(2.0, rel=0.08)
    assert rel.loc[("age", "old"), "relativity"] == pytest.approx(0.8, rel=0.08)
    assert rel.loc[("logd", "per unit"), "beta"] == pytest.approx(0.1, abs=0.02)
    assert rel.loc[("age", "young"), "low"] < 2.0 < rel.loc[("age", "young"), "high"]


@pytest.mark.parametrize("family,power", [("poisson", None), ("gamma", None), ("tweedie", 1.5)])
def test_irls_matches_statsmodels(portfolio, family, power):
    df = portfolio
    if family == "poisson":
        kw = dict(y=df["n"].to_numpy(), exposure=df["exposure"].to_numpy())
    elif family == "gamma":
        kw = dict(y=df["sev"].to_numpy())
    else:
        kw = dict(y=(df["n"] * df["sev"] / df["exposure"]).to_numpy(), weights=df["exposure"].to_numpy())
    glm = PricingGLM(family, ["age", "zone"], ["logd"], var_power=power).fit(df, **kw)
    X = glm.design(df)
    offset = np.log(kw["exposure"]) if "exposure" in kw else None
    ref = sm.GLM(
        kw["y"], X, family=make_family(family, power), offset=offset, var_weights=kw.get("weights")
    ).fit(tol=1e-12)
    np.testing.assert_allclose(glm.params_.to_numpy(), ref.params, rtol=1e-4, atol=1e-6)
    np.testing.assert_allclose(glm.bse_.to_numpy(), ref.bse, rtol=1e-4)
    assert glm.scale_ == pytest.approx(ref.scale, rel=1e-4)
    assert glm.deviance_ == pytest.approx(ref.deviance, rel=1e-6)


def test_offset_is_a_fixed_relativity(portfolio):
    """With log(2) as offset, the estimated level falls by exactly that factor."""
    df, y, e = portfolio, portfolio["n"].to_numpy(), portfolio["exposure"].to_numpy()
    plain = PricingGLM("poisson", ["age"]).fit(df, y, exposure=e)
    shifted = PricingGLM("poisson", ["age"]).fit(df, y, exposure=e, offset=np.full(len(df), np.log(2.0)))
    assert shifted.base_rate == pytest.approx(plain.base_rate / 2, rel=1e-6)


def test_backward_elimination_drops_noise(portfolio):
    model, tests = backward_eliminate(
        PricingGLM("poisson", ["age", "zone", "noise"], ["logd"]),
        portfolio,
        0.05,
        y=portfolio["n"].to_numpy(),
        exposure=portfolio["exposure"].to_numpy(),
    )
    assert "noise" not in model.terms
    assert {"age", "zone", "logd"} <= set(model.terms)
    assert tests["round"].max() == 2


def test_tweedie_loglik_peaks_near_true_power():
    rng = np.random.default_rng(1)
    n, mu = 20_000, 100.0
    counts = rng.poisson(0.1, n)  # compound Poisson-gamma: Tweedie with p = (a + 2) / (a + 1)
    shape = 1.0  # gamma shape 1 -> p = 1.5
    y = np.array([rng.gamma(shape, mu / 0.1 / shape, k).sum() if k else 0.0 for k in counts])
    lls = {p: tweedie_loglik(y, np.full(n, y.mean()), np.ones(n), p)[0] for p in [1.2, 1.5, 1.8]}
    assert max(lls, key=lls.get) == 1.5
