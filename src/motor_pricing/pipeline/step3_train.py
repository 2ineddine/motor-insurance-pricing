"""Step 3: fit the GLMs and their gradient boosting challengers.

1. Large claims: the loading that spreads the cost above the threshold.
2. GLMs, on the training policies:
   - frequency: Poisson with log(exposure) offset, factors chosen by backward elimination;
     GLM+ adds the driver age x bonus-malus interaction;
   - severity: Gamma on capped claims, factors chosen the same way;
   - pure premium in one model: Tweedie, its power chosen by profile likelihood.
3. Gradient boosting (LightGBM) with the same losses and the same raw inputs, tuned and
   early-stopped on the validation policies.
4. Predictions of every model for every policy.

    python -m motor_pricing.pipeline.step3_train

Outputs: artifacts/models/ (GLMs as joblib, boosters as text), artifacts/reports/
(predictions.parquet, factor tests, Tweedie profile, GBM grids, relativities, train_summary.json).
"""

from __future__ import annotations

import json
import logging
import time

import joblib
import numpy as np
import pandas as pd

from motor_pricing import large_claims
from motor_pricing.config import get_paths, load_config, setup_logging
from motor_pricing.models import gbm
from motor_pricing.models.glm import PricingGLM, backward_eliminate, drop_term_test, tweedie_profile

log = logging.getLogger(__name__)

GLM_FACTORS = ["DrivAgeBand", "VehAgeBand", "VehPowerBand", "BonusMalusBand", "VehBrand", "VehGas", "Region"]
GLM_NUMERIC = ["LogDensity"]


def train(cfg: dict) -> None:
    paths = get_paths(cfg)
    policies = pd.read_parquet(paths["processed"] / "policies.parquet")
    claims = pd.read_parquet(paths["processed"] / "claims.parquet")
    tr = policies[policies["split"] == "train"]
    va = policies[policies["split"] == "valid"]
    ctr = claims[claims["split"] == "train"]
    cva = claims[claims["split"] == "valid"]
    summary: dict = {}
    timings: dict = {}

    # 1. Large claims ---------------------------------------------------------------
    threshold = cfg["large_claims"]["threshold"]
    loading = large_claims.loading(ctr["ClaimAmount"], threshold)
    summary["loading"] = loading
    log.info(
        "Large-claim loading: +%.1f%% on the capped cost (train claims above %d)", 100 * loading, threshold
    )

    # Loss per year of exposure, capped: the response of the pure premium models
    tr_rate = (tr["ClaimAmountCapped"] / tr["Exposure"]).to_numpy()
    va_rate = (va["ClaimAmountCapped"] / va["Exposure"]).to_numpy()

    # 2. GLMs -------------------------------------------------------------------------
    alpha = cfg["glm"]["selection_alpha"]
    t0 = time.time()
    log.info("Frequency GLM (Poisson), backward elimination")
    freq_glm, freq_tests = backward_eliminate(
        PricingGLM("poisson", GLM_FACTORS, GLM_NUMERIC),
        tr,
        alpha,
        y=tr["ClaimNb"].to_numpy(),
        exposure=tr["Exposure"].to_numpy(),
    )
    # GLM+: the same model with the driver age x bonus-malus interaction
    freq_glm_int = PricingGLM("poisson", [*freq_glm.factors, "AgeBM"], freq_glm.numeric).fit(
        tr, tr["ClaimNb"].to_numpy(), exposure=tr["Exposure"].to_numpy()
    )
    stat, p_value, dof = drop_term_test(freq_glm_int, freq_glm)
    summary["interaction_test"] = {"statistic": stat, "p_value": p_value, "df": dof}
    log.info("GLM+ (driver age x bonus-malus): LR = %.1f on %d df, p = %.2g", stat, dof, p_value)
    timings["glm_frequency"] = time.time() - t0

    t0 = time.time()
    log.info("Severity GLM (Gamma), backward elimination")
    sev_glm, sev_tests = backward_eliminate(
        PricingGLM("gamma", GLM_FACTORS, GLM_NUMERIC),
        ctr,
        alpha,
        y=ctr["ClaimAmountCapped"].to_numpy(),
    )
    timings["glm_severity"] = time.time() - t0

    t0 = time.time()
    log.info("Tweedie GLM: profile likelihood of the power")
    profile = tweedie_profile(
        PricingGLM("tweedie", freq_glm.factors, freq_glm.numeric),
        tr,
        tr_rate,
        tr["Exposure"].to_numpy(),
        cfg["tweedie"]["powers"],
    )
    power = float(profile.loc[profile["loglik"].idxmax(), "power"])
    log.info("Tweedie power: %.2f", power)
    tw_glm = PricingGLM("tweedie", freq_glm.factors, freq_glm.numeric, var_power=power).fit(
        tr, tr_rate, weights=tr["Exposure"].to_numpy()
    )
    timings["glm_tweedie"] = time.time() - t0
    summary.update(
        tweedie_power=power,
        freq_glm_terms=freq_glm.terms,
        sev_glm_terms=sev_glm.terms,
        freq_glm_params=freq_glm.n_params(),
        sev_glm_params=sev_glm.n_params(),
        tw_glm_params=tw_glm.n_params(),
        freq_glm_base=freq_glm.base_rate,
        sev_glm_base=sev_glm.base_rate,
        tw_glm_base=tw_glm.base_rate,
        sev_glm_dispersion=sev_glm.scale_,
        tw_glm_dispersion=tw_glm.scale_,
    )

    # 3. Gradient boosting ------------------------------------------------------------
    num, cat = cfg["features"]["numeric"], cfg["features"]["categorical"]
    mono = cfg["gbm"]["monotone_increasing"]
    X = {s: gbm.inputs(d, num, cat) for s, d in [("tr", tr), ("va", va), ("ctr", ctr), ("cva", cva)]}

    t0 = time.time()
    log.info("Frequency GBM (Poisson)")
    freq_gbm, freq_grid = gbm.fit_gbm(
        "poisson",
        gbm.Sample(X["tr"], (tr["ClaimNb"] / tr["Exposure"]).to_numpy(), tr["Exposure"].to_numpy()),
        gbm.Sample(X["va"], (va["ClaimNb"] / va["Exposure"]).to_numpy(), va["Exposure"].to_numpy()),
        cfg,
        monotone=mono,
        seed=cfg["seed"],
    )
    timings["gbm_frequency"] = time.time() - t0

    t0 = time.time()
    log.info("Severity GBM (Gamma)")
    sev_gbm, sev_grid = gbm.fit_gbm(
        "gamma",
        gbm.Sample(X["ctr"], ctr["ClaimAmountCapped"].to_numpy()),
        gbm.Sample(X["cva"], cva["ClaimAmountCapped"].to_numpy()),
        cfg,
        seed=cfg["seed"],
    )
    timings["gbm_severity"] = time.time() - t0

    t0 = time.time()
    log.info("Pure premium GBM (Tweedie, power %.2f)", power)
    tw_gbm, tw_grid = gbm.fit_gbm(
        "tweedie",
        gbm.Sample(X["tr"], tr_rate, tr["Exposure"].to_numpy()),
        gbm.Sample(X["va"], va_rate, va["Exposure"].to_numpy()),
        cfg,
        extra_params={"tweedie_variance_power": power},
        monotone=mono,
        seed=cfg["seed"],
    )
    timings["gbm_tweedie"] = time.time() - t0
    summary["gbm_trees"] = {
        "frequency": freq_gbm.best_iteration,
        "severity": sev_gbm.best_iteration,
        "tweedie": tw_gbm.best_iteration,
    }
    summary["gbm_best"] = {
        name: grid.loc[grid["valid_score"].idxmin()].to_dict()
        for name, grid in [("frequency", freq_grid), ("severity", sev_grid), ("tweedie", tw_grid)]
    }
    summary["seconds"] = {k: round(v, 1) for k, v in timings.items()}

    # 4. Predictions for every policy (capped expectations per year or per claim) -------
    Xall = gbm.inputs(policies, num, cat)
    pred = pd.DataFrame(
        {
            "IDpol": policies["IDpol"],
            "split": policies["split"],
            "freq_glm": freq_glm.predict(policies),
            "freq_glm_int": freq_glm_int.predict(policies),
            "sev_glm": sev_glm.predict(policies),
            "tw_glm": tw_glm.predict(policies),
            "freq_gbm": gbm.predict(freq_gbm, Xall),
            "sev_gbm": gbm.predict(sev_gbm, Xall),
            "tw_gbm": gbm.predict(tw_gbm, Xall),
        }
    )
    pred.to_parquet(paths["reports"] / "predictions.parquet", index=False)

    # Save ----------------------------------------------------------------------------
    for name, model in [
        ("freq_glm", freq_glm),
        ("freq_glm_int", freq_glm_int),
        ("sev_glm", sev_glm),
        ("tw_glm", tw_glm),
    ]:
        joblib.dump(model, paths["models"] / f"{name}.joblib")
    for name, booster in [("freq_gbm", freq_gbm), ("sev_gbm", sev_gbm), ("tw_gbm", tw_gbm)]:
        booster.save_model(paths["models"] / f"{name}.txt", num_iteration=booster.best_iteration)

    reports = paths["reports"]
    freq_tests.to_csv(reports / "glm_frequency_tests.csv", index=False)
    sev_tests.to_csv(reports / "glm_severity_tests.csv", index=False)
    profile.to_csv(reports / "tweedie_profile.csv", index=False)
    freq_grid.to_csv(reports / "gbm_frequency_grid.csv", index=False)
    sev_grid.to_csv(reports / "gbm_severity_grid.csv", index=False)
    tw_grid.to_csv(reports / "gbm_tweedie_grid.csv", index=False)
    rel = pd.concat(
        [
            freq_glm.relativities(tr, tr["Exposure"].to_numpy()).assign(model="frequency"),
            freq_glm_int.relativities(tr, tr["Exposure"].to_numpy()).assign(model="frequency_interaction"),
            sev_glm.relativities(ctr).assign(model="severity"),
            tw_glm.relativities(tr, tr["Exposure"].to_numpy()).assign(model="tweedie"),
        ]
    )
    rel.to_csv(reports / "glm_relativities.csv", index=False)
    with open(reports / "train_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=_json_default)
    log.info("Done: %s", json.dumps(summary["seconds"]))


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(type(o))


if __name__ == "__main__":
    setup_logging()
    train(load_config())
