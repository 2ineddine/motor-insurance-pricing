"""Step 6: what the new tariff would do to each customer.

Current tariff (legacy): a base rate per area and vehicle power group, times the
bonus-malus coefficient (BonusMalus / 100), the way French tariffs apply it. The base
rates are fitted by a Tweedie GLM with log(BonusMalus / 100) as offset.
New tariff: the GLM+ frequency (with the driver age x bonus-malus interaction) times the
GLM severity, with the large-claim loading: the interpretable model a team would file.

Both are set to collect the same total premium on the portfolio (a revenue-neutral
change), so every difference is a transfer between customers. The study reports:
- the spread of premium changes, overall and by segment (driver age, bonus-malus,
  vehicle power, density, region);
- the loss ratio of each segment under each tariff on the test policies: under the legacy
  tariff, the segments far from 100% are the cross-subsidies the new one removes;
- a transition rule that caps each change at +-20% in the first year, and its cost;
- how far a further move from the GLM to the GBM would shift premiums.

    python -m motor_pricing.pipeline.step6_tariff

Outputs: artifacts/reports/ (tariff_segments.csv, tariff.json, tariff_policies.parquet);
report/generated/ (tariff_change, tariff_segments).
"""

from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd

from motor_pricing.config import get_paths, load_config, setup_logging
from motor_pricing.data import add_bands
from motor_pricing.evaluation import figures as fg
from motor_pricing.models.glm import PricingGLM

log = logging.getLogger(__name__)

SEGMENTS = {
    "DrivAgeBand": "Driver age",
    "BonusMalusBand": "Bonus-malus",
    "VehPowerBand": "Vehicle power",
    "DensityBand": "Density (inhabitants/km²)",
    "Region": "Region",
}
DENSITY_BANDS = [1, 50, 200, 1000, 5000]


def legacy_tariff(
    policies: pd.DataFrame, cfg: dict, power: float, loading: float
) -> tuple[np.ndarray, PricingGLM]:
    """Base rate by area x power group, times BonusMalus / 100 (annual premium)."""
    df = add_bands(policies, {"VehPower": cfg["tariff"]["legacy_power_groups"]})
    df["PowerGroup"] = df["VehPowerBand"]
    tr = df[df["split"] == "train"]
    glm = PricingGLM("tweedie", ["Area", "PowerGroup"], var_power=power).fit(
        tr,
        (tr["ClaimAmountCapped"] / tr["Exposure"]).to_numpy(),
        weights=tr["Exposure"].to_numpy(),
        offset=np.log(tr["BonusMalus"].to_numpy() / 100),
    )
    return glm.predict(df) * df["BonusMalus"].to_numpy() / 100 * (1 + loading), glm


def segment_table(df: pd.DataFrame, col: str, max_change: float) -> pd.DataFrame:
    """Premium change and loss ratios of each level of a segment."""

    def agg(g: pd.DataFrame) -> pd.Series:
        e = g["Exposure"]
        test = g["split"] == "test"
        lr = lambda p: g.loc[test, "loss_loaded"].sum() / (g.loc[test, p] * e[test]).sum()  # noqa: E731
        return pd.Series(
            {
                "exposure_share": e.sum(),
                "legacy": np.average(g["legacy"], weights=e),
                "new": np.average(g["new"], weights=e),
                "change": np.average(g["new"], weights=e) / np.average(g["legacy"], weights=e) - 1,
                "share_up_20": np.average(g["ratio"] > 1 + max_change, weights=e),
                "share_down_20": np.average(g["ratio"] < 1 - max_change, weights=e),
                "loss_ratio_legacy": lr("legacy"),
                "loss_ratio_new": lr("new"),
                "test_claims": g.loc[test, "ClaimNb"].sum(),
            }
        )

    t = df.groupby(col, observed=True)[list(df.columns)].apply(agg)
    t["exposure_share"] /= t["exposure_share"].sum()
    return t.reset_index().rename(columns={col: "level"}).assign(segment=col)


def tariff(cfg: dict) -> None:
    paths = get_paths(cfg)
    tcfg = cfg["tariff"]
    max_change = tcfg["max_change"]
    policies = pd.read_parquet(paths["processed"] / "policies.parquet")
    pred = pd.read_parquet(paths["reports"] / "predictions.parquet")
    with open(paths["reports"] / "train_summary.json") as f:
        ts = json.load(f)
    loading, power = ts["loading"], ts["tweedie_power"]
    expo = policies["Exposure"].to_numpy()

    # The two tariffs, revenue-neutral on the whole portfolio
    legacy, legacy_glm = legacy_tariff(policies, cfg, power, loading)
    new = (pred["freq_glm_int"] * pred["sev_glm"]).to_numpy() * (1 + loading)
    gbm = (pred["freq_gbm"] * pred["sev_gbm"]).to_numpy() * (1 + loading)
    total = (new * expo).sum()
    legacy *= total / (legacy * expo).sum()
    gbm *= total / (gbm * expo).sum()

    df = policies.copy()
    df["legacy"], df["new"], df["gbm"] = legacy, new, gbm
    df["ratio"] = new / legacy
    df["loss_loaded"] = df["ClaimAmountCapped"] * (1 + loading)  # actual cost, large claims pooled
    df["DensityBand"] = pd.cut(
        df["Density"],
        [*DENSITY_BANDS, np.inf],
        right=False,
        labels=["<50", "50-199", "200-999", "1000-4999", "5000+"],
    )
    df[["IDpol", "split", "Exposure", "legacy", "new", "gbm"]].to_parquet(
        paths["reports"] / "tariff_policies.parquet", index=False
    )

    seg = pd.concat([segment_table(df, c, max_change) for c in SEGMENTS])
    seg.to_csv(paths["reports"] / "tariff_segments.csv", index=False)

    # Transition: each change capped at +-max_change in the first year
    capped = legacy * np.clip(df["ratio"], 1 - max_change, 1 + max_change)
    test = (df["split"] == "test").to_numpy()
    r = df["ratio"].to_numpy()
    out = {
        "mean_premium": float(np.average(new, weights=expo)),
        "legacy_base_rates": legacy_glm.relativities()[["factor", "level", "relativity"]].to_dict(
            orient="records"
        ),
        "legacy_base_rate": legacy_glm.base_rate * (1 + loading),
        "ratio_quantiles": dict(
            zip(
                ["p05", "p25", "p50", "p75", "p95"],
                np.quantile(r, [0.05, 0.25, 0.5, 0.75, 0.95]).tolist(),
                strict=True,
            )
        ),
        "share_up_20": float(np.average(r > 1 + max_change, weights=expo)),
        "share_down_20": float(np.average(r < 1 - max_change, weights=expo)),
        "share_within_10": float(np.average(np.abs(r - 1) <= 0.10, weights=expo)),
        "share_up": float(np.average(r > 1, weights=expo)),
        "transition_revenue": float((capped * expo).sum() / total),
        "transition_share_capped": float(np.average(np.abs(r - 1) > max_change, weights=expo)),
        "loss_ratio_test": {
            name: float(df.loc[test, "loss_loaded"].sum() / (p[test] * expo[test]).sum())
            for name, p in [("legacy", legacy), ("new", new), ("gbm", gbm)]
        },
        "gbm_vs_glm_quantiles": dict(
            zip(["p05", "p50", "p95"], np.quantile(gbm / new, [0.05, 0.5, 0.95]).tolist(), strict=True)
        ),
        "gbm_vs_glm_within_10": float(np.average(np.abs(gbm / new - 1) <= 0.10, weights=expo)),
        "max_change": max_change,
    }
    # Spread of segment loss ratios under each tariff (exposure-weighted, test): the cross-subsidies
    for name in ["legacy", "new"]:
        dev = []
        for col in SEGMENTS:
            t = seg[seg["segment"] == col]
            dev.append(
                np.average(
                    np.abs(t[f"loss_ratio_{name}"] - out["loss_ratio_test"][name]),
                    weights=t["exposure_share"],
                )
            )
        out[f"segment_lr_gap_{name}"] = float(np.mean(dev))
    with open(paths["reports"] / "tariff.json", "w") as f:
        json.dump(out, f, indent=2)
    log.info(
        "Tariff impact: %s", json.dumps({k: v for k, v in out.items() if k != "legacy_base_rates"}, indent=1)
    )

    plot_change(r, expo, max_change, paths["figures"])
    plot_segments(seg, paths["figures"])


# ============================================================================
# Figures
# ============================================================================
def plot_change(ratio, expo, max_change, folder) -> None:
    fig, ax = fg.plt.subplots(figsize=(5.8, 3.0))
    change = 100 * (ratio - 1)
    bins = np.arange(-70, 155, 5)
    ax.hist(
        np.clip(change, bins[0], bins[-1] - 0.01),
        bins=bins,
        weights=expo / expo.sum() * 100,
        color=fg.BLUE,
        edgecolor="white",
        linewidth=0.8,
    )
    for v in (-100 * max_change, 100 * max_change):
        ax.axvline(v, color=fg.INK_2, lw=0.9, ls="--")
    ax.text(
        100 * max_change + 2,
        ax.get_ylim()[1] * 0.9,
        f"transition cap ±{100 * max_change:.0f}%",
        fontsize=8,
        color=fg.INK_2,
    )
    ax.set_xlabel("Premium change, new GLM+ tariff against the legacy tariff (%)")
    ax.set_ylabel("Share of exposure (%)")
    ax.grid(axis="x", visible=False)
    ax.set_title("How premiums would move (revenue-neutral)")
    fg.save(fig, folder, "tariff_change")


def plot_segments(seg, folder) -> None:
    keys = ["DrivAgeBand", "BonusMalusBand", "VehPowerBand", "DensityBand"]
    fig, axes = fg.plt.subplots(2, 4, figsize=(11, 5.4), gridspec_kw={"height_ratios": [1, 1]})
    for j, key in enumerate(keys):
        t = seg[seg["segment"] == key]
        x = np.arange(len(t))
        ax = axes[0, j]
        colors = [fg.ORANGE if c > 0 else fg.BLUE for c in t["change"]]
        ax.bar(x, 100 * t["change"], color=colors, width=0.75)
        ax.axhline(0, color=fg.NEUTRAL, lw=0.8)
        ax.set_xticks(x, t["level"], rotation=45, ha="right", fontsize=7.5)
        ax.set_title(SEGMENTS[key])
        ax.grid(axis="x", visible=False)
        ax = axes[1, j]
        ax.axhline(100, color=fg.NEUTRAL, lw=0.8)
        ax.plot(
            x, 100 * t["loss_ratio_legacy"], color=fg.INK_2, marker="o", ms=4, lw=1.2, label="Legacy tariff"
        )
        ax.plot(
            x, 100 * t["loss_ratio_new"], color=fg.BLUE, marker="o", ms=4, lw=1.6, label="New tariff (GLM+)"
        )
        ax.set_xticks(x, t["level"], rotation=45, ha="right", fontsize=7.5)
        ax.set_ylim(0, max(250, 100 * t[["loss_ratio_legacy", "loss_ratio_new"]].to_numpy().max() * 1.05))
    axes[0, 0].set_ylabel("Average premium change (%)")
    axes[1, 0].set_ylabel("Loss ratio on test policies (%)")
    axes[1, 0].legend(loc="upper left", fontsize=7.5)
    fig.tight_layout()
    fg.save(fig, folder, "tariff_segments")


if __name__ == "__main__":
    setup_logging()
    tariff(load_config())
