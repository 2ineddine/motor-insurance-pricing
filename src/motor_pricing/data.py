"""Cleaning of the two freMTPL2 tables, rating bands and the train / valid / test split.

The two tables disagree: 9,116 policies report claims in freMTPL2freq that have no amount
in freMTPL2sev. Nearly all are the first 9,387 policies (IDpol < 24,952), every one of which
reports a claim, at 1.4 to 3.3 claims per year against 0.07 elsewhere: an extract of
claims, not a sample of the portfolio. Counting the claims from the severity table instead
makes counts and amounts agree, and brings those policies back to the portfolio's frequency.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

# Columns that describe the policyholder and the car. Rows identical on all of them are
# taken as one policyholder seen over several periods (Wuthrich & Merz, 2023).
RISK_COLUMNS = [
    "Area",
    "VehPower",
    "VehAge",
    "DrivAge",
    "BonusMalus",
    "VehBrand",
    "VehGas",
    "Density",
    "Region",
]
SPLITS = ("train", "valid", "test")


def clean(freq: pd.DataFrame, sev: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One row per policy and one row per claim, consistent with each other.

    policies: risk factors, Exposure, ClaimNb (claims with a known amount), ClaimAmount (their sum)
    claims:   IDpol, ClaimAmount
    """
    freq = freq.copy()
    sev = sev.copy()
    freq["IDpol"] = freq["IDpol"].astype(np.int64)
    sev["IDpol"] = sev["IDpol"].astype(np.int64)

    # Claims whose policy is missing from the frequency table
    orphans = ~sev["IDpol"].isin(freq["IDpol"])
    log.info("Claims without a policy dropped: %d", orphans.sum())
    sev = sev[~orphans]

    # Counts and amounts from the severity table
    per_policy = sev.groupby("IDpol")["ClaimAmount"].agg(["size", "sum"])
    reported = freq["ClaimNb"].astype(int)
    freq["ClaimNb"] = freq["IDpol"].map(per_policy["size"]).fillna(0).astype(int)
    freq["ClaimAmount"] = freq["IDpol"].map(per_policy["sum"]).fillna(0.0)
    log.info(
        "Claims reported without an amount: %d on %d policies, set to 0",
        (reported - freq["ClaimNb"]).clip(lower=0).sum(),
        ((reported > 0) & (freq["ClaimNb"] == 0)).sum(),
    )

    # Data errors
    too_many = freq["ClaimNb"] > cfg["data"]["max_claims"]
    log.info("Policies with more than %d claims dropped: %d", cfg["data"]["max_claims"], too_many.sum())
    freq = freq[~too_many]
    sev = sev[sev["IDpol"].isin(freq["IDpol"])]
    log.info(
        "Exposures above %.1f year capped: %d",
        cfg["data"]["max_exposure"],
        (freq["Exposure"] > cfg["data"]["max_exposure"]).sum(),
    )
    freq["Exposure"] = freq["Exposure"].clip(upper=cfg["data"]["max_exposure"])

    # Types and derived inputs
    for col in ["VehPower", "VehAge", "DrivAge", "BonusMalus", "ClaimNb"]:
        freq[col] = freq[col].astype(np.int64)
    for col in ["Area", "VehBrand", "VehGas", "Region"]:
        freq[col] = freq[col].astype(str).astype("category")
    freq["LogDensity"] = np.log(freq["Density"])
    return freq.reset_index(drop=True), sev.reset_index(drop=True)


def add_capped_amounts(policies: pd.DataFrame, claims: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Per-claim capped amounts, summed per policy (ClaimAmountCapped)."""
    capped = np.minimum(claims["ClaimAmount"], threshold).groupby(claims["IDpol"]).sum()
    policies = policies.copy()
    policies["ClaimAmountCapped"] = policies["IDpol"].map(capped).fillna(0.0)
    return policies


def add_groups(policies: pd.DataFrame) -> pd.DataFrame:
    """Group id shared by rows identical on every risk column."""
    policies = policies.copy()
    policies["group"] = policies.groupby(RISK_COLUMNS, observed=True, sort=False).ngroup()
    return policies


def split(policies: pd.DataFrame, valid_size: float, test_size: float, seed: int) -> pd.Series:
    """train / valid / test label per policy, drawn by group so a policyholder sits in one split."""
    rng = np.random.default_rng(seed)
    groups = policies["group"].unique()
    u = pd.Series(rng.random(len(groups)), index=groups)
    draw = policies["group"].map(u).to_numpy()
    labels = np.where(draw < test_size, "test", np.where(draw < test_size + valid_size, "valid", "train"))
    return pd.Series(pd.Categorical(labels, categories=SPLITS), index=policies.index, name="split")


def band_labels(bounds: list[int]) -> list[str]:
    """Readable labels for lower bounds: [18, 21, 26] -> ['18-20', '21-25', '26+']."""
    labels = []
    for lo, hi in zip(bounds, [*bounds[1:], None], strict=True):
        if hi is None:
            labels.append(f"{lo}+")
        elif hi == lo + 1:
            labels.append(str(lo))
        else:
            labels.append(f"{lo}-{hi - 1}")
    return labels


def add_bands(df: pd.DataFrame, bands: dict[str, list[int]]) -> pd.DataFrame:
    """Banded copies of numeric factors for the GLMs: DrivAge -> DrivAgeBand, ..."""
    df = df.copy()
    for col, bounds in bands.items():
        edges = [-np.inf, *bounds[1:], np.inf]  # values below the first bound join the first band
        df[f"{col}Band"] = pd.cut(df[col], edges, right=False, labels=band_labels(bounds))
    return df


def add_age_bonus_malus(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """AgeBM: driver age band x bonus-malus group, the GLM+ interaction ('none' outside it)."""
    icfg = cfg["glm"]["interaction"]
    df = df.copy()
    age_labels = band_labels(icfg["age_bounds"])
    age = pd.cut(df["DrivAge"], [-np.inf, *icfg["age_bounds"][1:], np.inf], right=False, labels=age_labels)
    bm_bounds = icfg["bonus_malus_groups"]
    bm = pd.cut(
        df["BonusMalus"], [-np.inf, *bm_bounds[1:], np.inf], right=False, labels=band_labels(bm_bounds)
    )
    age, bm = age.astype(str), bm.astype(str)
    none = (bm == band_labels(bm_bounds)[0]) | (age == icfg["reference_age"])
    df["AgeBM"] = pd.Categorical(np.where(none, "none", age + " x " + bm))
    return df
