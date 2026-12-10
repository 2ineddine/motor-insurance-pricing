"""Step 5: what drives the price, and the GBM explained in a GLM's terms.

1. GLM relativities of the frequency, severity and Tweedie models (tables).
2. Importance: mean absolute contribution to log(premium) of each input, GLM against GBM
   (both are SHAP values: the GLM's centred terms, the GBM's TreeSHAP).
3. Relativity curves: the GLM's banded relativities with their 95% intervals against the
   GBM's partial dependence, both relative to the GLM's reference band.
4. Interactions: Friedman's H statistic of every pair of inputs in the frequency GBM; the
   strongest pair, which an additive GLM cannot represent.

    python -m motor_pricing.pipeline.step5_explain

Outputs: artifacts/reports/ (importance.csv, interactions.csv, explain.json);
report/generated/ (importance, relativities, relativities_categorical, interaction).
"""

from __future__ import annotations

import json
import logging

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from motor_pricing.config import get_paths, load_config, setup_logging
from motor_pricing.evaluation import figures as fg
from motor_pricing.explain import (
    TERM_OF_INPUT,
    gbm_shap,
    glm_contributions,
    h_statistics,
    importance,
    partial_dependence,
)
from motor_pricing.models.gbm import inputs

log = logging.getLogger(__name__)

LABELS = {
    "DrivAge": "Driver age",
    "VehAge": "Vehicle age",
    "VehPower": "Vehicle power",
    "BonusMalus": "Bonus-malus",
    "LogDensity": "Population density",
    "VehBrand": "Vehicle brand",
    "VehGas": "Fuel",
    "Region": "Region",
}
CURVES = ["DrivAge", "BonusMalus", "VehAge", "VehPower", "LogDensity"]
CURVE_RANGE = {"DrivAge": (18, 90), "BonusMalus": (50, 150), "VehAge": (0, 25), "VehPower": (4, 15)}


def explain(cfg: dict) -> None:
    paths = get_paths(cfg)
    ecfg = cfg["explain"]
    policies = pd.read_parquet(paths["processed"] / "policies.parquet")
    freq_glm = joblib.load(paths["models"] / "freq_glm.joblib")
    freq_gbm = lgb.Booster(model_file=str(paths["models"] / "freq_gbm.txt"))
    tw_glm = joblib.load(paths["models"] / "tw_glm.joblib")
    tw_gbm = lgb.Booster(model_file=str(paths["models"] / "tw_gbm.txt"))
    num, cat = cfg["features"]["numeric"], cfg["features"]["categorical"]

    test = policies[policies["split"] == "test"]
    sample = test.sample(min(ecfg["sample"], len(test)), random_state=cfg["seed"])
    X = inputs(sample, num, cat)
    w = sample["Exposure"].to_numpy()
    out: dict = {}

    # 2. Importance -------------------------------------------------------------------
    imp = {}
    for kind, glm, booster in [("frequency", freq_glm, freq_gbm), ("pure_premium", tw_glm, tw_gbm)]:
        g = importance(glm_contributions(glm, sample, w), w).rename(
            index={v: k for k, v in TERM_OF_INPUT.items()}
        )
        s, _ = gbm_shap(booster, X)
        b = importance(s, w)
        imp[kind] = pd.DataFrame({"glm": g, "gbm": b}).sort_values("gbm", ascending=False)
    pd.concat(imp, names=["model", "input"]).to_csv(paths["reports"] / "importance.csv")
    out["importance_frequency"] = imp["frequency"].to_dict()
    plot_importance(imp["frequency"], paths["figures"])

    # 3. Relativity curves of the frequency models -----------------------------------------
    tr = policies[policies["split"] == "train"]
    rel = freq_glm.relativities(tr, tr["Exposure"].to_numpy())
    curves = {}
    for feat in CURVES:
        term = TERM_OF_INPUT[feat]
        if feat == "LogDensity":
            grid = np.linspace(np.quantile(X[feat], 0.01), np.quantile(X[feat], 0.99), 40)
        else:
            lo, hi = CURVE_RANGE[feat]
            grid = np.arange(lo, hi + 1)
        pd_log = partial_dependence(freq_gbm, X, feat, grid)
        if feat == "LogDensity":  # GLM: linear, centred; GBM: relative to the same centre
            ref_pd = np.interp(freq_glm.centers_[feat], grid, pd_log)
        else:  # relative to the GLM's reference band, weighted like the sample
            ref_label = freq_glm.levels_[term][0]
            in_ref = sample[term].astype(str) == ref_label
            ref_values = sample.loc[in_ref, feat].clip(grid.min(), grid.max())
            ref_pd = np.average(np.interp(ref_values, grid, pd_log), weights=sample.loc[in_ref, "Exposure"])
        curves[feat] = (grid, np.exp(pd_log - ref_pd))
    plot_curves(curves, rel, freq_glm, cfg["glm_bands"], paths["figures"])

    # Regions and brands: GLM relativity against the GBM's partial dependence
    cats = {}
    for feat in ["Region", "VehBrand"]:
        levels = freq_glm.levels_[feat]
        pd_log = partial_dependence(freq_gbm, X, feat, levels)
        cats[feat] = pd.DataFrame({"level": levels, "gbm": np.exp(pd_log - pd_log[0])}).merge(
            rel[rel["factor"] == feat][["level", "relativity", "low", "high", "share"]], on="level"
        )
    plot_categorical(cats, paths["figures"])
    out["region_range_glm"] = [
        float(cats["Region"]["relativity"].min()),
        float(cats["Region"]["relativity"].max()),
    ]
    out["region_range_gbm"] = [float(cats["Region"]["gbm"].min()), float(cats["Region"]["gbm"].max())]

    # 4. Interactions (Friedman's H statistic, frequency GBM) ----------------------------------
    pairs = h_statistics(freq_gbm, X.iloc[: ecfg["interaction_sample"]])
    pairs.to_csv(paths["reports"] / "interactions.csv", index=False)
    out["top_interactions"] = pairs.head(5).to_dict(orient="records")
    log.info("Strongest interactions:\n%s", pairs.head(8).to_string(index=False))

    top = pairs.iloc[0]
    plot_interaction(freq_gbm, X, sample, top["input_1"], top["input_2"], paths["figures"])

    with open(paths["reports"] / "explain.json", "w") as f:
        json.dump(out, f, indent=2, default=float)


# ============================================================================
# Figures
# ============================================================================
def plot_importance(imp: pd.DataFrame, folder) -> None:
    imp = imp.iloc[::-1]
    y = np.arange(len(imp))
    fig, ax = fg.plt.subplots(figsize=(5.6, 3.2))
    h = 0.38
    ax.barh(y + h / 2, imp["glm"], height=h - 0.04, color=fg.BLUE, label="GLM (centred terms)")
    ax.barh(y - h / 2, imp["gbm"], height=h - 0.04, color=fg.ORANGE, label="GBM (TreeSHAP)")
    ax.set_yticks(y, [LABELS[i] for i in imp.index])
    ax.set_xlabel("Mean |contribution| to log(claim frequency)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    ax.set_title("What drives the claim frequency")
    fg.save(fig, folder, "importance")


def _band_edges(bounds: list[int], hi: float) -> list[tuple[float, float]]:
    edges = [*bounds, hi + 1]
    return [(edges[i], edges[i + 1]) for i in range(len(bounds))]


def plot_curves(curves, rel, glm, bands, folder) -> None:
    fig, axes = fg.plt.subplots(2, 3, figsize=(9.4, 5.6))
    axes = axes.ravel()
    for ax, feat in zip(axes, CURVES, strict=False):
        grid, gbm_rel = curves[feat]
        term = TERM_OF_INPUT[feat]
        if feat == "LogDensity":
            r = rel[rel["factor"] == term].iloc[0]
            x = np.exp(grid)
            c = glm.centers_[feat]
            ax.plot(x, np.exp(r["beta"] * (grid - c)), color=fg.BLUE, label="GLM")
            ax.fill_between(
                x,
                np.exp(np.log(r["low"]) * (grid - c)),
                np.exp(np.log(r["high"]) * (grid - c)),
                color=fg.BLUE,
                alpha=0.15,
                lw=0,
            )
            ax.plot(x, gbm_rel, color=fg.ORANGE, label="GBM")
            ax.set_xscale("log")
            ax.set_xlabel("Inhabitants per km² (log scale)")
        else:
            r = rel[rel["factor"] == term].set_index("level")
            labels = glm.levels_[term]
            from motor_pricing.data import band_labels

            ordered = band_labels(bands[feat])
            spans = dict(zip(ordered, _band_edges(bands[feat], grid.max()), strict=True))
            for lvl in ordered:
                if lvl not in labels:
                    continue
                lo, hi = spans[lvl]
                lo, hi = max(lo, grid.min()), min(hi, grid.max() + 1)
                ax.fill_between(
                    [lo, hi], r.loc[lvl, "low"], r.loc[lvl, "high"], color=fg.BLUE, alpha=0.15, lw=0
                )
                ax.plot(
                    [lo, hi], [r.loc[lvl, "relativity"]] * 2, color=fg.BLUE, lw=1.8, solid_capstyle="butt"
                )
            ax.plot(grid + 0.5, gbm_rel, color=fg.ORANGE, lw=1.4)
            ax.set_xlabel(LABELS[feat])
        ax.axhline(1, color=fg.NEUTRAL, lw=0.8, zorder=0)
        ax.set_title(LABELS[feat])
        if feat == "BonusMalus":
            ax.set_yscale("log")
            ax.set_yticks([1, 2, 4, 8], ["1", "2", "4", "8"])
            ax.minorticks_off()
    ax = axes[-1]
    ax.axis("off")
    ax.plot([], [], color=fg.BLUE, lw=1.8, label="GLM relativity of the band")
    ax.fill_between([], [], [], color=fg.BLUE, alpha=0.15, label="GLM 95% interval")
    ax.plot([], [], color=fg.ORANGE, lw=1.4, label="GBM partial dependence")
    ax.legend(loc="center left", fontsize=9)
    ax.text(
        0.0,
        0.18,
        "Relativity of the claim frequency,\n1 = the GLM's reference band\n(the band with most exposure)",
        transform=ax.transAxes,
        color=fg.INK_2,
        fontsize=8.5,
    )
    for a in axes[[0, 3]]:
        a.set_ylabel("Frequency relativity")
    fig.tight_layout()
    fg.save(fig, folder, "relativities")


def plot_categorical(cats, folder) -> None:
    fig, axes = fg.plt.subplots(1, 2, figsize=(9.0, 5.2), gridspec_kw={"width_ratios": [1.6, 1]})
    for ax, feat in zip(axes, ["Region", "VehBrand"], strict=True):
        t = cats[feat].sort_values("relativity")
        y = np.arange(len(t))
        ax.hlines(y, t["low"], t["high"], color=fg.BLUE, lw=2, alpha=0.5)
        ax.plot(t["relativity"], y, "o", color=fg.BLUE, ms=6, mec="white", mew=1, label="GLM (95% interval)")
        ax.plot(
            t["gbm"], y, "D", color=fg.ORANGE, ms=4.5, mec="white", mew=0.8, label="GBM partial dependence"
        )
        ax.axvline(1, color=fg.NEUTRAL, lw=0.8, zorder=0)
        ax.set_yticks(y, [f"{lvl}  ({100 * s:.1f}%)" for lvl, s in zip(t["level"], t["share"], strict=True)])
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("Frequency relativity (1 = largest level)")
        ax.set_title(f"{LABELS[feat]}  (share of exposure)")
    axes[0].legend(loc="lower right")
    fig.tight_layout()
    fg.save(fig, folder, "relativities_categorical")


def plot_interaction(booster, X, sample, f1: str, f2: str, folder) -> None:
    """Partial dependence on f1, computed separately within groups of f2."""
    if f1 == "BonusMalus":  # draw age-like inputs along x
        f1, f2 = f2, f1
    lo, hi = CURVE_RANGE.get(f1, (X[f1].quantile(0.01), X[f1].quantile(0.99)))
    grid = np.arange(lo, hi + 1) if f1 in CURVE_RANGE else np.linspace(lo, hi, 40)
    if f2 == "BonusMalus":
        groups = [
            ("Bonus-malus 50 (best)", X[f2] == 50, fg.BLUE),
            ("51-99", (X[f2] > 50) & (X[f2] < 100), fg.AQUA),
            ("100+ (malus)", X[f2] >= 100, fg.ORANGE),
        ]
    else:
        q = X[f2].quantile([1 / 3, 2 / 3]).to_numpy()
        groups = [
            (f"{LABELS[f2]} low", X[f2] <= q[0], fg.BLUE),
            ("middle", (X[f2] > q[0]) & (X[f2] <= q[1]), fg.AQUA),
            ("high", X[f2] > q[1], fg.ORANGE),
        ]
    fig, ax = fg.plt.subplots(figsize=(5.6, 3.6))
    for label, mask, color in groups:
        # only over the values the group actually holds (no 18-year-old has the best bonus-malus)
        lo_g, hi_g = X.loc[mask.to_numpy(), f1].quantile([0.01, 0.99])
        g = grid[(grid >= lo_g) & (grid <= hi_g)]
        pdl = partial_dependence(booster, X[mask.to_numpy()], f1, g)
        ax.plot(g, np.exp(pdl - pdl.mean()), color=color, label=f"{label} (n={int(mask.sum()):,})")
    ax.axhline(1, color=fg.NEUTRAL, lw=0.8, zorder=0)
    ax.set_xlabel(LABELS[f1])
    ax.set_ylabel("Frequency relativity (1 = group's average)")
    ax.set_xlim(grid.min() - 1, grid.max() + 1)
    ax.legend(loc="upper right")
    ax.set_title(f"GBM: the effect of {LABELS[f1].lower()} depends on {LABELS[f2].lower()}")
    fg.save(fig, folder, "interaction")


if __name__ == "__main__":
    setup_logging()
    explain(load_config())
