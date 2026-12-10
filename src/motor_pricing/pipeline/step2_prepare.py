"""Step 2: clean the two tables, cap the claims, group the policyholders, split.

    python -m motor_pricing.pipeline.step2_prepare

Outputs: data/processed/policies.parquet (one row per policy: risk factors, rating bands,
exposure, claim count, claim cost raw and capped, group, split) and data/processed/claims.parquet
(one row per claim, with its policy's factors). artifacts/reports/data_summary.json.
"""

from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd

from motor_pricing import large_claims
from motor_pricing.config import get_paths, load_config, setup_logging
from motor_pricing.data import add_age_bonus_malus, add_bands, add_capped_amounts, add_groups, clean, split

log = logging.getLogger(__name__)


def prepare(cfg: dict) -> None:
    paths = get_paths(cfg)
    freq_raw = pd.read_parquet(paths["raw"] / "freMTPL2freq.parquet")
    sev_raw = pd.read_parquet(paths["raw"] / "freMTPL2sev.parquet")

    policies, claims = clean(freq_raw, sev_raw, cfg)
    threshold = cfg["large_claims"]["threshold"]
    policies = add_capped_amounts(policies, claims, threshold)
    policies = add_bands(add_groups(policies), cfg["glm_bands"])
    policies = add_age_bonus_malus(policies, cfg)
    policies["split"] = split(policies, cfg["data"]["valid_size"], cfg["data"]["test_size"], cfg["seed"])

    # One row per claim with its policy's factors, for the severity models
    claims = claims.merge(policies.drop(columns=["ClaimNb", "ClaimAmount", "ClaimAmountCapped"]), on="IDpol")
    claims["ClaimAmountCapped"] = large_claims.cap(claims["ClaimAmount"], threshold)

    policies.to_parquet(paths["processed"] / "policies.parquet", index=False)
    claims.to_parquet(paths["processed"] / "claims.parquet", index=False)

    # Summary for the report
    reported = freq_raw["ClaimNb"].astype(int)
    by_split = policies.groupby("split", observed=True).agg(
        policies=("IDpol", "size"),
        exposure=("Exposure", "sum"),
        claims=("ClaimNb", "sum"),
        cost=("ClaimAmount", "sum"),
        groups=("group", "nunique"),
    )
    by_split["frequency"] = by_split["claims"] / by_split["exposure"]
    amounts = claims["ClaimAmount"].to_numpy()
    in_freq = sev_raw["IDpol"].isin(freq_raw["IDpol"])
    top = np.sort(amounts)[::-1]
    summary = {
        "raw_policies": len(freq_raw),
        "raw_claims_reported": int(reported.sum()),
        "raw_claims_with_amount": int(in_freq.sum()),
        "orphan_claims": int((~in_freq).sum()),
        "policies_without_amounts": int(((reported > 0) & ~freq_raw["IDpol"].isin(sev_raw["IDpol"])).sum()),
        "claims_only_block_policies": int(
            (freq_raw["IDpol"] < freq_raw.loc[reported == 0, "IDpol"].min()).sum()
        ),
        "policies": len(policies),
        "claims": int(policies["ClaimNb"].sum()),
        "exposure": float(policies["Exposure"].sum()),
        "frequency": float(policies["ClaimNb"].sum() / policies["Exposure"].sum()),
        "groups": int(policies["group"].nunique()),
        "policies_in_shared_groups": int(policies["group"].duplicated(keep=False).sum()),
        "area_density_corr": float(np.corrcoef(policies["Area"].cat.codes, policies["LogDensity"])[0, 1]),
        "claim_mean": float(amounts.mean()),
        "claim_median": float(np.median(amounts)),
        "claim_max": float(amounts.max()),
        "largest_claim_share": float(top[0] / amounts.sum()),
        "fixed_amount_share": float(np.isin(np.round(amounts, 2), [1204.0, 1128.12, 1172.0, 1128.0]).mean()),
        "threshold": threshold,
        "threshold_quantile": float((amounts <= threshold).mean()),
        "claims_above_threshold": int((amounts > threshold).sum()),
        "excess_share": float(large_claims.excess(amounts, threshold).sum() / amounts.sum()),
        "hill_alpha_100": large_claims.hill(amounts, 100),
        "hill_alpha_200": large_claims.hill(amounts, 200),
        "splits": by_split.reset_index().to_dict(orient="records"),
    }
    with open(paths["reports"] / "data_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    log.info(
        "Policies %d, claims %d, exposure %.0f years, frequency %.4f",
        summary["policies"],
        summary["claims"],
        summary["exposure"],
        summary["frequency"],
    )
    log.info("Split:\n%s", by_split.to_string())


if __name__ == "__main__":
    setup_logging()
    prepare(load_config())
