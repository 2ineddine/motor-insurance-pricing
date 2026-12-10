"""Step 4: compare the GLMs with the gradient boosting challengers on the test policies.

- Frequency and severity separately: deviance, and Gini of the frequency.
- Pure premium, four ways (GLM or GBM, frequency x severity or Tweedie): Gini on capped
  losses with grouped-bootstrap 95% intervals, Lorenz curves, lift by decile, total
  balance, and the double-lift chart of the GBM against the GLM.

    python -m motor_pricing.pipeline.step4_evaluate

Outputs: artifacts/reports/evaluation.json, lift and double-lift tables;
report/generated/ lorenz, gini, double_lift, lift figures.
"""

from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd

from motor_pricing.config import get_paths, load_config, setup_logging
from motor_pricing.evaluation import figures as fg
from motor_pricing.evaluation import metrics as mx

log = logging.getLogger(__name__)

MODELS = ["GLM freq x sev", "GLM+ freq x sev", "GLM Tweedie", "GBM freq x sev", "GBM Tweedie"]
REFERENCE, CHALLENGER = "GLM freq x sev", "GBM freq x sev"


def pure_premiums(pred: pd.DataFrame) -> dict[str, np.ndarray]:
    """Capped expected loss per year of each pure premium model."""
    return {
        "GLM freq x sev": (pred["freq_glm"] * pred["sev_glm"]).to_numpy(),
        "GLM+ freq x sev": (pred["freq_glm_int"] * pred["sev_glm"]).to_numpy(),
        "GLM Tweedie": pred["tw_glm"].to_numpy(),
        "GBM freq x sev": (pred["freq_gbm"] * pred["sev_gbm"]).to_numpy(),
        "GBM Tweedie": pred["tw_gbm"].to_numpy(),
    }


def evaluate(cfg: dict) -> None:
    paths = get_paths(cfg)
    ecfg = cfg["evaluation"]
    policies = pd.read_parquet(paths["processed"] / "policies.parquet")
    claims = pd.read_parquet(paths["processed"] / "claims.parquet")
    pred = pd.read_parquet(paths["reports"] / "predictions.parquet")
    with open(paths["reports"] / "train_summary.json") as f:
        train_summary = json.load(f)
    loading, power = train_summary["loading"], train_summary["tweedie_power"]
    assert (pred["IDpol"].to_numpy() == policies["IDpol"].to_numpy()).all()

    test = (policies["split"] == "test").to_numpy()
    te, pt = policies[test], pred[test]
    expo = te["Exposure"].to_numpy()
    counts = te["ClaimNb"].to_numpy().astype(float)
    loss_capped = te["ClaimAmountCapped"].to_numpy()
    loss = te["ClaimAmount"].to_numpy()
    groups = te["group"].to_numpy()
    out: dict = {
        "test_policies": int(test.sum()),
        "test_exposure": float(expo.sum()),
        "test_claims": int(counts.sum()),
    }

    # 1. Frequency ------------------------------------------------------------------
    freq_rate = counts / expo
    train = policies["split"] == "train"
    flat_freq = policies.loc[train, "ClaimNb"].sum() / policies.loc[train, "Exposure"].sum()
    out["frequency"] = {}
    for name, mu in [
        ("Flat", np.full(len(te), flat_freq)),
        ("GLM", pt["freq_glm"].to_numpy()),
        ("GLM+", pt["freq_glm_int"].to_numpy()),
        ("GBM", pt["freq_gbm"].to_numpy()),
    ]:
        out["frequency"][name] = {
            "deviance": mx.deviance(freq_rate, mu, expo, 1.0),
            "gini": mx.gini(counts, mu, expo) if name != "Flat" else 0.0,
            "predicted_claims": float((mu * expo).sum()),
        }
    fboot = mx.bootstrap_gini(
        counts,
        {
            "GLM": pt["freq_glm"].to_numpy(),
            "GLM+": pt["freq_glm_int"].to_numpy(),
            "GBM": pt["freq_gbm"].to_numpy(),
        },
        expo,
        groups,
        ecfg["n_bootstrap"],
        seed=cfg["seed"],
    )
    for name in ["GLM", "GLM+", "GBM"]:
        out["frequency"][name]["gini_low"] = float(fboot[name].quantile(0.025))
        out["frequency"][name]["gini_high"] = float(fboot[name].quantile(0.975))
    diff = fboot["GBM"] - fboot["GLM"]
    out["frequency"]["gini_diff_low"] = float(diff.quantile(0.025))
    out["frequency"]["gini_diff_high"] = float(diff.quantile(0.975))
    diff = fboot["GLM+"] - fboot["GLM"]
    out["frequency"]["gini_diff_int_low"] = float(diff.quantile(0.025))
    out["frequency"]["gini_diff_int_high"] = float(diff.quantile(0.975))
    log.info("Frequency: %s", json.dumps(out["frequency"], indent=1))

    # 2. Severity (test claims) ----------------------------------------------------------
    ct = claims[claims["split"] == "test"]
    sev_pred = pred.set_index("IDpol").loc[ct["IDpol"], ["sev_glm", "sev_gbm"]]
    y_sev = ct["ClaimAmountCapped"].to_numpy()
    flat_sev = claims.loc[claims["split"] == "train", "ClaimAmountCapped"].mean()
    out["severity"] = {"test_claims": len(ct)}
    for name, mu in [
        ("Flat", np.full(len(ct), flat_sev)),
        ("GLM", sev_pred["sev_glm"].to_numpy()),
        ("GBM", sev_pred["sev_gbm"].to_numpy()),
    ]:
        out["severity"][name] = {
            "deviance": mx.deviance(y_sev, mu, None, 2.0),
            "mean_predicted": float(mu.mean()),
            "mean_actual": float(y_sev.mean()),
        }
    log.info("Severity: %s", json.dumps(out["severity"], indent=1))

    # 3. Pure premium --------------------------------------------------------------------
    pp = pure_premiums(pt)
    rate_capped = loss_capped / expo
    boot = mx.bootstrap_gini(loss_capped, pp, expo, groups, ecfg["n_bootstrap"], seed=cfg["seed"])
    boot.to_csv(paths["reports"] / "gini_bootstrap.csv", index=False)
    out["pure_premium"] = {}
    for name, rate in pp.items():
        g = mx.gini(loss_capped, rate, expo)
        diff = boot[name] - boot[REFERENCE]
        out["pure_premium"][name] = {
            "gini": g,
            "gini_low": float(boot[name].quantile(0.025)),
            "gini_high": float(boot[name].quantile(0.975)),
            "gini_vs_reference": g - mx.gini(loss_capped, pp[REFERENCE], expo),
            "gini_vs_reference_low": float(diff.quantile(0.025)),
            "gini_vs_reference_high": float(diff.quantile(0.975)),
            "gini_uncapped": mx.gini(loss, rate, expo),
            "tweedie_deviance": mx.deviance(rate_capped, rate, expo, power),
            "balance_capped": float((rate * expo).sum() / loss_capped.sum()),
            "balance_loaded": float((rate * (1 + loading) * expo).sum() / loss.sum()),
            "mean_premium": float(np.average(rate * (1 + loading), weights=expo)),
        }
    out["actual_loss_per_year"] = float(loss.sum() / expo.sum())
    out["actual_capped_loss_per_year"] = float(loss_capped.sum() / expo.sum())
    out["largest_test_claim"] = float(claims.loc[claims["split"] == "test", "ClaimAmount"].max())
    log.info("Pure premium: %s", json.dumps(out["pure_premium"], indent=1))

    # 4. Lift and double lift ----------------------------------------------------------------
    lifts = pd.concat(
        [mx.lift_table(loss_capped, r, expo, ecfg["n_bins"]).assign(model=m) for m, r in pp.items()]
    )
    lifts.to_csv(paths["reports"] / "lift.csv", index=False)
    dl = mx.double_lift(loss_capped, pp[REFERENCE], pp[CHALLENGER], expo, ecfg["n_bins"])
    dl.to_csv(paths["reports"] / "double_lift.csv", index=False)
    err = mx.double_lift_error(dl)
    out["double_lift"] = {
        "reference": REFERENCE,
        "challenger": CHALLENGER,
        "error_reference": err["a"],
        "error_challenger": err["b"],
        "ratio_low": float(dl["ratio_b_to_a"].iloc[0]),
        "ratio_high": float(dl["ratio_b_to_a"].iloc[-1]),
        "actual_low": float(dl["actual"].iloc[0]),
        "actual_high": float(dl["actual"].iloc[-1]),
    }
    # Same chart for frequency alone (counts are less noisy than costs)
    dlf = mx.double_lift(counts, pt["freq_glm"].to_numpy(), pt["freq_gbm"].to_numpy(), expo, ecfg["n_bins"])
    dlf.to_csv(paths["reports"] / "double_lift_frequency.csv", index=False)
    errf = mx.double_lift_error(dlf)
    out["double_lift_frequency"] = {"error_reference": errf["a"], "error_challenger": errf["b"]}

    with open(paths["reports"] / "evaluation.json", "w") as f:
        json.dump(out, f, indent=2)

    # 5. Figures ---------------------------------------------------------------------
    figs = paths["figures"]
    plot_lorenz(loss_capped, pp, expo, out, figs)
    plot_gini(out, figs)
    plot_double_lift(dl, dlf, figs)
    plot_lift(lifts, figs)


# ============================================================================
# Figures
# ============================================================================
def plot_lorenz(loss, pp, expo, out, folder) -> None:
    fig, ax = fg.plt.subplots(figsize=(4.6, 4.2))
    ax.plot([0, 1], [0, 1], color=fg.NEUTRAL, lw=1, ls="--")
    ax.text(0.62, 0.68, "flat premium", color=fg.INK_2, fontsize=8, rotation=38)
    for name in [REFERENCE, CHALLENGER]:
        x, y = mx.lorenz_curve(loss, pp[name], expo)
        step = max(1, len(x) // 2000)
        g = out["pure_premium"][name]["gini"]
        ax.plot(x[::step], y[::step], color=fg.MODEL_COLORS[name], label=f"{name}  (Gini {g:.3f})")
    ax.set_xlabel("Share of exposure, lowest predicted premium first")
    ax.set_ylabel("Share of claim cost (capped)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.legend(loc="upper left")
    ax.set_title("Lorenz curves on the test policies")
    fg.save(fig, folder, "lorenz")


def plot_gini(out, folder) -> None:
    """Left: each model's Gini and interval. Right: paired difference with the reference GLM."""
    fig, axes = fg.plt.subplots(1, 2, figsize=(8.8, 2.7), sharey=True, gridspec_kw={"width_ratios": [1.1, 1]})
    names = MODELS[::-1]
    for i, name in enumerate(names):
        r = out["pure_premium"][name]
        color = fg.MODEL_COLORS[name]
        ax = axes[0]
        ax.plot([r["gini_low"], r["gini_high"]], [i, i], color=color, lw=2, solid_capstyle="round", alpha=0.6)
        ax.plot(r["gini"], i, "o", color=color, ms=7, mec="white", mew=1.5)
        ax.text(r["gini_high"] + 0.003, i, f"{r['gini']:.3f}", va="center", fontsize=8, color=fg.INK)
        if name == REFERENCE:
            continue
        ax = axes[1]
        lo, hi, d = (
            100 * r[k] for k in ["gini_vs_reference_low", "gini_vs_reference_high", "gini_vs_reference"]
        )
        ax.plot([lo, hi], [i, i], color=color, lw=2, solid_capstyle="round", alpha=0.6)
        ax.plot(d, i, "o", color=color, ms=7, mec="white", mew=1.5)
        ax.text(hi + 0.15, i, f"{d:+.1f}", va="center", fontsize=8, color=fg.INK)
    axes[0].set_yticks(range(len(names)), names)
    axes[0].set_xlabel("Gini on capped claim cost (95% interval)")
    axes[0].set_title("Ranking power of the pure premium models (test)")
    axes[1].axvline(0, color=fg.NEUTRAL, lw=0.9)
    axes[1].set_xlabel("Gini points gained over GLM freq x sev (paired, 95%)")
    axes[1].set_title("Against the GLM, same resamples")
    for ax in axes:
        ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fg.save(fig, folder, "gini")


def plot_double_lift(dl, dlf, folder) -> None:
    fig, axes = fg.plt.subplots(1, 2, figsize=(8.6, 3.4), sharey=False)
    for ax, t, title in [
        (axes[0], dl, "Pure premium (capped cost)"),
        (axes[1], dlf, "Frequency (claim counts)"),
    ]:
        x = t["bin"]
        ax.axhline(1, color=fg.NEUTRAL, lw=0.8)
        ax.plot(x, t["actual"], color=fg.INK, marker="o", ms=4, lw=1.4, label="Actual")
        ax.plot(x, t["a"], color=fg.BLUE, marker="o", ms=4, label="GLM")
        ax.plot(x, t["b"], color=fg.ORANGE, marker="o", ms=4, label="GBM")
        ax.set_xticks(x)
        ax.set_xlabel("Decile of GBM / GLM prediction (exposure-weighted)")
        ax.set_title(title)
    axes[0].set_ylabel("Loss relative to the portfolio average")
    axes[0].legend(loc="upper left")
    fig.suptitle(
        "Double lift: where the two models disagree, which one is right?",
        x=0.01,
        ha="left",
        fontsize=10,
        fontweight="bold",
        y=1.02,
    )
    fg.save(fig, folder, "double_lift")


def plot_lift(lifts, folder) -> None:
    fig, axes = fg.plt.subplots(1, 2, figsize=(8.6, 3.2), sharey=True)
    for ax, name in zip(axes, [REFERENCE, CHALLENGER], strict=True):
        t = lifts[lifts["model"] == name]
        ax.bar(t["bin"], t["actual_rate"], color=fg.MODEL_COLORS[name], alpha=0.35, width=0.8, label="Actual")
        ax.plot(
            t["bin"], t["predicted_rate"], color=fg.MODEL_COLORS[name], marker="o", ms=4, label="Predicted"
        )
        ax.set_xticks(t["bin"])
        ax.set_xlabel("Decile of predicted pure premium")
        ax.set_title(name)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Capped claim cost per year (EUR)")
    axes[0].legend(loc="upper left")
    fg.save(fig, folder, "lift")


if __name__ == "__main__":
    setup_logging()
    evaluate(load_config())
