"""Step 7: the numbers and tables of the results report, read from the steps' outputs.

Every number in report/report.tex is a macro written here (report/generated/numbers.tex),
so the report cannot drift from the results. Then `make report` compiles the PDF.

    python -m motor_pricing.pipeline.step7_report

Outputs: report/generated/numbers.tex and the tables *.tex; report/generated/tail.pdf
"""

from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd

from motor_pricing import large_claims
from motor_pricing.config import get_paths, load_config, setup_logging
from motor_pricing.evaluation import figures as fg

log = logging.getLogger(__name__)


def _load(paths, name):
    with open(paths["reports"] / name) as f:
        return json.load(f)


def thousands(x: float) -> str:
    return f"{x:,.0f}".replace(",", "{,}")


def pct(x: float, digits: int = 1) -> str:
    return f"{100 * x:.{digits}f}\\%"


def report(cfg: dict) -> None:
    paths = get_paths(cfg)
    gen = paths["figures"]
    data = _load(paths, "data_summary.json")
    train = _load(paths, "train_summary.json")
    ev = _load(paths, "evaluation.json")
    ex = _load(paths, "explain.json")
    tf = _load(paths, "tariff.json")
    pp = ev["pure_premium"]

    m: dict[str, str] = {}
    # Data
    m["RawPolicies"] = thousands(data["raw_policies"])
    m["RawClaimsReported"] = thousands(data["raw_claims_reported"])
    m["RawClaimsWithAmount"] = thousands(data["raw_claims_with_amount"])
    m["PoliciesWithoutAmounts"] = thousands(data["policies_without_amounts"])
    m["ClaimsOnlyBlock"] = thousands(data["claims_only_block_policies"])
    m["Policies"] = thousands(data["policies"])
    m["Claims"] = thousands(data["claims"])
    m["Exposure"] = thousands(data["exposure"])
    m["Frequency"] = f"{data['frequency']:.4f}"
    m["Groups"] = thousands(data["groups"])
    m["SharedGroupPolicies"] = thousands(data["policies_in_shared_groups"])
    m["AreaDensityCorr"] = f"{data['area_density_corr']:.2f}"
    m["ClaimMean"] = thousands(data["claim_mean"])
    m["ClaimMedian"] = thousands(data["claim_median"])
    m["ClaimMax"] = f"{data['claim_max'] / 1e6:.1f}"
    m["LargestClaimShare"] = pct(data["largest_claim_share"])
    m["FixedAmountShare"] = pct(data["fixed_amount_share"], 0)
    m["Threshold"] = thousands(data["threshold"])
    m["ThresholdQuantile"] = pct(data["threshold_quantile"])
    m["ClaimsAboveThreshold"] = str(data["claims_above_threshold"])
    m["ExcessShare"] = pct(data["excess_share"], 0)
    m["HillAlpha"] = f"{data['hill_alpha_100']:.1f}"
    splits = {s["split"]: s for s in data["splits"]}
    for s in ["train", "valid", "test"]:
        m[f"{s.capitalize()}Policies"] = thousands(splits[s]["policies"])
        m[f"{s.capitalize()}Claims"] = thousands(splits[s]["claims"])

    # Models
    m["Loading"] = pct(train["loading"])
    m["TweediePower"] = f"{train['tweedie_power']:.1f}"
    m["FreqParams"] = str(train["freq_glm_params"])
    m["SevParams"] = str(train["sev_glm_params"])
    m["FreqBase"] = f"{train['freq_glm_base']:.3f}"
    m["SevBase"] = thousands(train["sev_glm_base"])
    m["SevTerms"] = ", ".join(_term_name(t) for t in train["sev_glm_terms"])
    for k, v in train["gbm_trees"].items():
        m[f"Trees{k.replace('_', ' ').title().replace(' ', '')}"] = thousands(v)
    for k, v in train["gbm_best"].items():
        m[f"Leaves{k.title().replace('_', '')}"] = str(int(v["num_leaves"]))
        m[f"MinLeaf{k.title().replace('_', '')}"] = thousands(v["min_data_in_leaf"])

    # Evaluation
    f = ev["frequency"]
    m["FreqDevFlat"] = f"{f['Flat']['deviance']:.4f}"
    m["FreqDevGLM"] = f"{f['GLM']['deviance']:.4f}"
    m["FreqDevGBM"] = f"{f['GBM']['deviance']:.4f}"
    m["FreqGiniGLM"] = f"{f['GLM']['gini']:.3f}"
    m["FreqGiniGBM"] = f"{f['GBM']['gini']:.3f}"
    m["FreqDevGainGLM"] = pct(1 - f["GLM"]["deviance"] / f["Flat"]["deviance"])
    m["FreqDevGainGBM"] = pct(1 - f["GBM"]["deviance"] / f["Flat"]["deviance"])
    m["FreqDevGLMp"] = f"{f['GLM+']['deviance']:.4f}"
    m["FreqGiniGLMp"] = f"{f['GLM+']['gini']:.3f}"
    m["FreqDevGainGLMp"] = pct(1 - f["GLM+"]["deviance"] / f["Flat"]["deviance"])
    for name, key in [("GLM", "GLM"), ("GLM+", "GLMp"), ("GBM", "GBM")]:
        m[f"FreqGiniLow{key}"] = f"{f[name]['gini_low']:.3f}"
        m[f"FreqGiniHigh{key}"] = f"{f[name]['gini_high']:.3f}"
    m["FreqGiniDiff"] = f"{100 * (f['GBM']['gini'] - f['GLM']['gini']):+.1f}"
    m["FreqGiniDiffLow"] = f"{100 * f['gini_diff_low']:+.1f}"
    m["FreqGiniDiffHigh"] = f"{100 * f['gini_diff_high']:+.1f}"
    m["FreqGiniDiffInt"] = f"{100 * (f['GLM+']['gini'] - f['GLM']['gini']):+.1f}"
    m["FreqGiniDiffIntLow"] = f"{100 * f['gini_diff_int_low']:+.1f}"
    m["FreqGiniDiffIntHigh"] = f"{100 * f['gini_diff_int_high']:+.1f}"
    m["GapClosed"] = pct((f["GLM+"]["gini"] - f["GLM"]["gini"]) / (f["GBM"]["gini"] - f["GLM"]["gini"]), 0)
    m["InteractionLR"] = f"{train['interaction_test']['statistic']:.0f}"
    m["InteractionDf"] = str(train["interaction_test"]["df"])
    m["TestSevActual"] = thousands(ev["severity"]["GLM"]["mean_actual"])
    m["TestSevPred"] = thousands(ev["severity"]["GLM"]["mean_predicted"])
    s = ev["severity"]
    m["SevDevFlat"] = f"{s['Flat']['deviance']:.4f}"
    m["SevDevGLM"] = f"{s['GLM']['deviance']:.4f}"
    m["SevDevGBM"] = f"{s['GBM']['deviance']:.4f}"
    m["SevDevGainGLM"] = pct(1 - s["GLM"]["deviance"] / s["Flat"]["deviance"], 2)
    m["SevDevGainGBM"] = pct(1 - s["GBM"]["deviance"] / s["Flat"]["deviance"], 2)
    m["TestPolicies"] = thousands(ev["test_policies"])
    m["TestExposure"] = thousands(ev["test_exposure"])
    m["TestClaimsN"] = thousands(ev["test_claims"])
    for key, name in [
        ("GlmFs", "GLM freq x sev"),
        ("GlmIntFs", "GLM+ freq x sev"),
        ("GlmTw", "GLM Tweedie"),
        ("GbmFs", "GBM freq x sev"),
        ("GbmTw", "GBM Tweedie"),
    ]:
        r = pp[name]
        m[f"Gini{key}"] = f"{r['gini']:.3f}"
        m[f"GiniLow{key}"] = f"{r['gini_low']:.3f}"
        m[f"GiniHigh{key}"] = f"{r['gini_high']:.3f}"
        m[f"GiniDiff{key}"] = f"{100 * r['gini_vs_reference']:+.2f}"
        m[f"GiniDiffLow{key}"] = f"{100 * r['gini_vs_reference_low']:+.2f}"
        m[f"GiniDiffHigh{key}"] = f"{100 * r['gini_vs_reference_high']:+.2f}"
        m[f"Balance{key}"] = pct(r["balance_capped"])
    dl = ev["double_lift"]
    m["DlErrGLM"] = f"{dl['error_reference']:.3f}"
    m["DlErrGBM"] = f"{dl['error_challenger']:.3f}"
    m["DlRatioLow"] = f"{dl['ratio_low']:.2f}"
    m["DlRatioHigh"] = f"{dl['ratio_high']:.2f}"
    m["DlActualLow"] = f"{dl['actual_low']:.2f}"
    m["DlActualHigh"] = f"{dl['actual_high']:.2f}"
    m["DlfErrGLM"] = f"{ev['double_lift_frequency']['error_reference']:.3f}"
    m["DlfErrGBM"] = f"{ev['double_lift_frequency']['error_challenger']:.3f}"
    m["MeanPremium"] = thousands(tf["mean_premium"])
    m["LargestTestClaim"] = thousands(ev["largest_test_claim"])

    # Explanation
    top = ex["top_interactions"][0]
    m["TopInteraction"] = f"{_input_name(top['input_1'])} $\\times$ {_input_name(top['input_2'])}"
    m["InteractionH"] = f"{top['H']:.2f}"
    m["InteractionStrength"] = pct(np.exp(top["strength"]) - 1, 0)

    # Tariff
    q = tf["ratio_quantiles"]
    names = {"p05": "Five", "p25": "TwentyFive", "p50": "Fifty", "p75": "SeventyFive", "p95": "NinetyFive"}
    for k, word in names.items():
        m[f"RatioP{word}"] = f"{100 * (q[k] - 1):+.0f}\\%"
    m["ShareUpTwenty"] = pct(tf["share_up_20"], 0)
    m["ShareDownTwenty"] = pct(tf["share_down_20"], 0)
    m["ShareWithinTen"] = pct(tf["share_within_10"], 0)
    m["ShareUp"] = pct(tf["share_up"], 0)
    m["TransitionRevenue"] = pct(1 - tf["transition_revenue"])
    m["TransitionCapped"] = pct(tf["transition_share_capped"], 0)
    m["MaxChange"] = pct(tf["max_change"], 0)
    m["LrLegacy"] = pct(tf["loss_ratio_test"]["legacy"], 0)
    m["LrNew"] = pct(tf["loss_ratio_test"]["new"], 0)
    m["LrGapLegacy"] = f"{100 * tf['segment_lr_gap_legacy']:.0f}"
    m["LrGapNew"] = f"{100 * tf['segment_lr_gap_new']:.0f}"
    m["GbmWithinTen"] = pct(tf["gbm_vs_glm_within_10"], 0)
    m["GbmVsGlmPFive"] = f"{100 * (tf['gbm_vs_glm_quantiles']['p05'] - 1):+.0f}\\%"
    m["GbmVsGlmPNinetyFive"] = f"{100 * (tf['gbm_vs_glm_quantiles']['p95'] - 1):+.0f}\\%"

    seg = pd.read_csv(paths["reports"] / "tariff_segments.csv", dtype={"level": str}).set_index(
        ["segment", "level"]
    )
    for key, (segment, level) in {
        "Young": ("DrivAgeBand", "18-20"),
        "BmBest": ("BonusMalusBand", "50"),
        "Malus": ("BonusMalusBand", "100"),
    }.items():
        r = seg.loc[(segment, level)]
        m[f"Change{key}"] = f"{100 * r['change']:+.0f}\\%"
        m[f"LrLegacy{key}"] = pct(r["loss_ratio_legacy"], 0)
        m[f"LrNew{key}"] = pct(r["loss_ratio_new"], 0)
        m[f"Premium{key}"] = thousands(r["new"])
        m[f"PremiumLegacy{key}"] = thousands(r["legacy"])

    with open(gen / "numbers.tex", "w") as fh:
        fh.write("% Written by step7_report: do not edit\n")
        for k, v in m.items():
            fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")

    write_tables(paths, gen)
    plot_tail(paths, gen, cfg["large_claims"]["threshold"])
    log.info("%d numbers written to %s", len(m), gen / "numbers.tex")


def _term_name(t: str) -> str:
    return _input_name(t.replace("Band", ""))


def _input_name(t: str) -> str:
    return {
        "DrivAge": "driver age",
        "VehAge": "vehicle age",
        "VehPower": "vehicle power",
        "BonusMalus": "bonus-malus",
        "LogDensity": "density",
        "VehBrand": "brand",
        "VehGas": "fuel",
        "Region": "region",
    }.get(t, t)


# ============================================================================
# Tables
# ============================================================================
def write_tables(paths, gen) -> None:
    rel = pd.read_csv(paths["reports"] / "glm_relativities.csv", dtype={"level": str})
    # Frequency and severity relativities of the main factors, side by side
    freq = rel[rel["model"] == "frequency"].set_index(["factor", "level"])
    sev = rel[rel["model"] == "severity"].set_index(["factor", "level"])
    lines = []
    for factor, label in [
        ("DrivAgeBand", "Driver age"),
        ("BonusMalusBand", "Bonus-malus"),
        ("VehPowerBand", "Vehicle power"),
        ("VehAgeBand", "Vehicle age"),
    ]:
        f = freq.loc[factor]
        order = _band_order(f.index)
        lines.append(f"\\multicolumn{{4}}{{l}}{{\\textit{{{label}}}}}\\\\")
        for lvl in order:
            r = f.loc[lvl]
            fr = "1 (ref.)" if r["reference"] else f"{r['relativity']:.2f} [{r['low']:.2f}, {r['high']:.2f}]"
            if (factor, lvl) in sev.index:
                s = sev.loc[(factor, lvl)]
                sr = (
                    "1 (ref.)"
                    if s["reference"]
                    else f"{s['relativity']:.2f} [{s['low']:.2f}, {s['high']:.2f}]"
                )
            else:
                sr = "--"
            lines.append(f"\\quad {lvl} & {100 * r['share']:.1f}\\% & {fr} & {sr}\\\\")
    (gen / "table_relativities.tex").write_text("\n".join(lines) + "\n")

    # GLM+ interaction cells: age band (rows) x bonus-malus group (columns)
    inter = rel[(rel["model"] == "frequency_interaction") & (rel["factor"] == "AgeBM") & ~rel["reference"]]
    parts = inter["level"].str.split(" x ")
    cells = inter.assign(age=parts.str[0], bm=parts.str[1])
    lines = []
    for age in _band_order(cells["age"].unique()):
        row = [age]
        for bm in ["51-99", "100+"]:
            c = cells[(cells["age"] == age) & (cells["bm"] == bm)]
            row.append("--" if c.empty else _with_interval(c.iloc[0]))
        lines.append(" & ".join(row) + "\\\\")
    (gen / "table_interaction.tex").write_text("\n".join(lines) + "\n")

    seg = pd.read_csv(paths["reports"] / "tariff_segments.csv", dtype={"level": str})
    lines = []
    for key, label in [
        ("DrivAgeBand", "Driver age"),
        ("BonusMalusBand", "Bonus-malus"),
        ("DensityBand", "Density (inhabitants/km$^2$)"),
    ]:
        t = seg[seg["segment"] == key]
        lines.append(f"\\multicolumn{{7}}{{l}}{{\\textit{{{label}}}}}\\\\")
        for _, r in t.iterrows():
            lines.append(
                f"\\quad {r['level']} & {100 * r['exposure_share']:.1f}\\% & "
                f"{r['legacy']:.0f} & {r['new']:.0f} & "
                f"{100 * r['change']:+.0f}\\% & {100 * r['loss_ratio_legacy']:.0f}\\% & "
                f"{100 * r['loss_ratio_new']:.0f}\\%\\\\"
            )
    (gen / "table_segments.tex").write_text("\n".join(lines) + "\n")


def _with_interval(r) -> str:
    return f"{r['relativity']:.2f} [{r['low']:.2f}, {r['high']:.2f}]"


def _band_order(levels) -> list[str]:
    def key(lvl: str) -> float:
        return float(lvl.split("-")[0].rstrip("+"))

    return sorted(levels, key=key)


# ============================================================================
# Claim size figure
# ============================================================================
def plot_tail(paths, gen, threshold) -> None:
    claims = pd.read_parquet(paths["processed"] / "claims.parquet", columns=["ClaimAmount"])
    x = np.sort(claims["ClaimAmount"].to_numpy())
    fig, axes = fg.plt.subplots(1, 2, figsize=(8.6, 3.2))
    ax = axes[0]
    surv = 1 - np.arange(len(x)) / len(x)
    ax.loglog(x, surv, color=fg.BLUE, lw=1.4)
    ax.axvline(threshold, color=fg.ORANGE, lw=1, ls="--")
    ax.text(threshold * 1.15, 0.3, f"cap {threshold / 1000:.0f}k", color=fg.INK_2, fontsize=8)
    ax.set_xlabel("Claim amount (EUR, log scale)")
    ax.set_ylabel("Share of claims above (log scale)")
    ax.set_title("Claim sizes: a straight Pareto tail")
    ax = axes[1]
    u = np.geomspace(1_000, 300_000, 60)
    ax.plot(u, large_claims.mean_excess(x, u) / 1000, color=fg.BLUE, marker="o", ms=3, lw=1.2)
    ax.axvline(threshold, color=fg.ORANGE, lw=1, ls="--")
    ax.set_xscale("log")
    ax.set_xlabel("Threshold u (EUR, log scale)")
    ax.set_ylabel("Mean excess above u (kEUR)")
    ax.set_title("Mean excess grows with the threshold")
    fig.tight_layout()
    fg.save(fig, gen, "tail")


if __name__ == "__main__":
    setup_logging()
    report(load_config())
