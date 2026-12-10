"""Cleaning of the two tables, grouped split, rating bands, large claims."""

import numpy as np
import pandas as pd
import pytest

from motor_pricing import large_claims
from motor_pricing.data import add_bands, add_capped_amounts, add_groups, band_labels, clean, split

CFG = {"data": {"max_claims": 4, "max_exposure": 1.0}}


def _freq(rows):
    base = dict(
        Area="A",
        VehPower=5,
        VehAge=2,
        DrivAge=40,
        BonusMalus=50,
        VehBrand="B1",
        VehGas="Diesel",
        Density=100.0,
        Region="R11",
    )
    return pd.DataFrame([{**base, **r} for r in rows])


def test_clean_counts_claims_from_the_severity_table():
    freq = _freq(
        [
            dict(IDpol=1.0, ClaimNb=2, Exposure=0.5),  # two claims, one amount known
            dict(IDpol=2.0, ClaimNb=1, Exposure=1.5),  # claim without amount, exposure too long
            dict(IDpol=3.0, ClaimNb=0, Exposure=1.0),
            dict(IDpol=4.0, ClaimNb=5, Exposure=1.0),  # too many claims: dropped
        ]
    )
    sev = pd.DataFrame(
        {"IDpol": [1.0, 4.0, 4.0, 4.0, 4.0, 4.0, 9.0], "ClaimAmount": [800.0, 1, 1, 1, 1, 1, 50.0]}
    )  # 9: no policy
    policies, claims = clean(freq, sev, CFG)
    p = policies.set_index("IDpol")
    assert list(p.index) == [1, 2, 3]
    assert p["ClaimNb"].tolist() == [1, 0, 0]
    assert p["ClaimAmount"].tolist() == [800.0, 0.0, 0.0]
    assert p.loc[2, "Exposure"] == 1.0
    assert claims["IDpol"].tolist() == [1]
    assert p.loc[1, "LogDensity"] == pytest.approx(np.log(100))


def test_capped_amounts_are_capped_claim_by_claim():
    policies = pd.DataFrame({"IDpol": [1, 2]})
    claims = pd.DataFrame({"IDpol": [1, 1, 2], "ClaimAmount": [30_000.0, 80_000.0, 10.0]})
    out = add_capped_amounts(policies, claims, 50_000)
    assert out["ClaimAmountCapped"].tolist() == [80_000.0, 10.0]


def test_split_keeps_each_group_in_one_split():
    rng = np.random.default_rng(0)
    df = _freq([dict(DrivAge=int(a)) for a in rng.integers(18, 30, 2000)])
    df = add_groups(df)
    labels = split(df, 0.1, 0.2, seed=0)
    assert labels.groupby(df["group"]).nunique().max() == 1
    shares = labels.value_counts(normalize=True)
    assert set(shares.index) == {"train", "valid", "test"}


def test_bands():
    assert band_labels([18, 21, 26, 31]) == ["18-20", "21-25", "26-30", "31+"]
    assert band_labels([50, 51, 55]) == ["50", "51-54", "55+"]
    df = add_bands(pd.DataFrame({"DrivAge": [18, 20, 21, 99]}), {"DrivAge": [18, 21, 26]})
    assert df["DrivAgeBand"].astype(str).tolist() == ["18-20", "18-20", "21-25", "26+"]


def test_large_claim_loading_restores_the_total():
    x = np.array([100.0, 2_000.0, 60_000.0, 1_000_000.0])
    u = 50_000
    capped = large_claims.cap(x, u)
    assert capped.sum() * (1 + large_claims.loading(x, u)) == pytest.approx(x.sum())


def test_hill_estimates_a_pareto_tail():
    rng = np.random.default_rng(0)
    x = 1000 * (1 + rng.pareto(1.5, 200_000))
    assert large_claims.hill(x, 2000) == pytest.approx(1.5, rel=0.08)
