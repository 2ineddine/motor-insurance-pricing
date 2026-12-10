# Motor insurance pricing

What a motor pricing team does, on 678,005 French third-party liability policies
([freMTPL2](https://www.openml.org/d/41214)): predict how often each driver claims and what a
claim costs, turn that into a premium, challenge the actuarial **GLMs** with **gradient
boosting**, explain the challenger in a GLM's terms, and measure what a new tariff would do to
each customer.

<p align="center">
  <img src="report/generated/relativities.png" width="820"
       alt="Claim frequency relativities by driver age, bonus-malus, vehicle age, vehicle power and density: GLM bands with confidence intervals against the gradient boosting model's partial dependence">
</p>

## Results

The test split holds 136,117 policies (71,970 years of exposure, 5,217 claims), kept out of
every fit and every choice.

**Claim frequency**

| Model | Poisson deviance | Deviance explained | Gini [95% interval] |
|---|---:|---:|:---:|
| Poisson GLM, exposure as offset | 0.4461 | 5.4% | 0.312 [0.296, 0.328] |
| GLM+ (with driver age × bonus-malus) | 0.4452 | 5.6% | 0.317 [0.301, 0.333] |
| **LightGBM, Poisson loss** | **0.4420** | **6.2%** | **0.335** [0.320, 0.350] |

**Pure premium** (Gini on claim cost capped at 50,000 EUR)

| Model | Gini [95% interval] | Gain over the GLM, Gini points (paired) |
|---|:---:|:---:|
| GLM frequency × Gamma GLM severity | 0.353 [0.313, 0.392] | reference |
| **GLM+ frequency × severity** | **0.359** [0.319, 0.399] | **+0.57** [+0.05, +1.11] |
| GLM Tweedie (p = 1.5) | 0.343 [0.302, 0.386] | −0.94 [−1.85, −0.04] |
| **GBM frequency × GBM severity** | **0.359** [0.318, 0.399] | +0.62 [−0.92, +2.07] |
| GBM Tweedie | 0.347 [0.303, 0.389] | −0.62 [−2.32, +1.04] |

- **The GBM ranks drivers better.** It gains 2.3 Gini points on frequency [+1.6, +2.9]. On
  the double-lift chart, where the two models disagree most, its frequency tracks the claims
  (mean gap 0.03) and the GLM's does not (0.18).
- **Claim cost has almost no rating signal.** Neither a Gamma GLM nor a GBM beats a flat
  average cost on the test claims. So on the pure premium the GBM's lead shrinks to a gain
  that the test cannot tell apart from zero.
- **The GBM shows what the GLM misses.** Friedman's H statistic puts driver age ×
  bonus-malus first. Added to the GLM as ten relativities (likelihood ratio χ² = 214 on 10
  degrees of freedom), it closes a fifth of the frequency gap. It also makes the GLM+ as good
  as the GBM on the pure premium, while staying a table of relativities.
- **Frequency × severity beats a single Tweedie model**, for the GLM and for the GBM.
  Bonus-malus drives how often a driver claims, not what a claim costs. A Tweedie model makes
  every factor move both by the same proportion.
- **What drives the price.** Bonus-malus dominates: a driver at 100 claims 4.7 times as often
  as one at 50. Next come driver age, density, vehicle age and fuel. The GBM's partial
  dependence and TreeSHAP values agree with the GLM's relativities factor by factor.
- **What the new tariff does to customers.** It is set against a simple legacy tariff (a
  base rate by area and vehicle power, times bonus-malus / 100) at equal total premium:
  - the median customer pays 12% less;
  - the 18–20-year-olds pay 220% more: under the legacy tariff their claims cost 267% of
    their premium, under the new one 81%;
  - the 63% of drivers at bonus-malus 50 pay 19% less;
  - capping each change at ±20% in the first year touches 57% of the portfolio and costs 4.9%
    of the premium.

**Recommendation:** file the GLM+. Keep the GBM as a challenger that finds what the GLM
misses: bonus-malus × region and brand × vehicle age are the next interactions to test. Phase
the increases in over several years.

Method, statistics and limits: [results report (PDF, 10 pages)](report/report.pdf).

<p align="center">
  <img src="report/generated/double_lift.png" width="760"
       alt="Double-lift charts: in the deciles where the GBM and the GLM disagree most, the GBM's predictions track the actual losses and the GLM's do not">
  <img src="report/generated/tariff_segments.png" width="820"
       alt="Average premium change and loss ratio by driver age, bonus-malus, vehicle power and density, under the legacy and the new tariff">
</p>

## Run it

```bash
make setup     # .venv and dependencies (Python 3.11)
make all       # download, prepare, train, evaluate, explain, tariff, report (about 20 min on 4 cores)
```

Or step by step: `make data prepare train evaluate explain tariff report`. `make test`
runs the unit tests and `make lint` checks the code style. The data (CC0) come from OpenML
and need no account.

## How it works

**Data.** The two public tables disagree, and fixing them matters:
- 9,116 policies report claims that have no amount. Almost all of them are the first 9,387
  policies of the file, every one of which has a claim: an extract of claims, not a sample of
  the portfolio.
- Claims are therefore counted from the amounts table.
- Rows with identical risk factors are mostly one policyholder over several periods, so the
  train / valid / test split (70 / 10 / 20) draws them as groups, and so does the bootstrap.
- `Area` is a banding of log density and is dropped.

**Large claims.** The tail is Pareto (Hill index 1.1). The largest claim, 4.1 M EUR, is 6.8%
of everything paid, and 41% of claims are flat-rate settlements between insurers. Each claim
is capped at 50,000 EUR (the 99.7th percentile), and the excess (23% of the cost, carried by
88 claims) is spread over every premium as a 35% loading.

**GLMs.**
- *Frequency:* Poisson, with log(exposure) as offset.
- *Severity:* Gamma on capped claims.
- *Pure premium:* frequency × severity × (1 + loading), or a single Tweedie model whose power
  is chosen by profile likelihood.

All use a log link, and every band has a relativity with its 95% interval. Factors are kept
by backward elimination: likelihood-ratio tests for the Poisson model, F tests for the Gamma
model. The fits use a short IRLS solver on the normal equations, which matches statsmodels
to 1e-4 in the tests and is fifty times faster.

**Gradient boosting.** LightGBM with the same losses, on the same eight inputs, unbanded:
- Bonus-malus is constrained to raise the prediction.
- Tree size and minimum leaf size are tuned on validation deviance, and the number of trees
  by early stopping.

**Explanation.** On a log link, both models are sums of contributions, so both read as
relativities:
- the GLM's centred terms are its SHAP values;
- the GBM's come from LightGBM's exact TreeSHAP;
- partial dependence on the log scale draws the GBM's curve next to the GLM's bands.

The shap package's interaction values do not add up on LightGBM's categorical splits, so
interactions are measured with Friedman's H statistic, computed from the model's own
predictions.

**Choices made on purpose.**
- Bonus-malus is a rating factor here, as in the published studies of these data. In France
  the CRM coefficient is set by law and multiplies the premium; a filed tariff would apply it
  that way.
- The data carry no premiums, so the legacy tariff of the impact study is a plausible
  stand-in, not a real insurer's.
- The test split happens to hold more large claims than expected (57 above 20,000 EUR against
  about 38), on 57 different policyholders. Every model's capped premium covers about 91% of
  the test's capped cost. The split was not redrawn to hide it, and the Gini, which measures
  ranking only, is unaffected.

## Code

```
configs/config.yaml        every parameter, commented
src/motor_pricing/
├── pipeline/              the seven steps: download, prepare, train, evaluate, explain, tariff, report
├── data.py                cleaning, rating bands, the grouped split
├── large_claims.py        capping, loading, tail diagnostics
├── models/glm.py          GLMs: IRLS, relativities, backward elimination, Tweedie profile likelihood
├── models/gbm.py          LightGBM with Poisson, Gamma and Tweedie losses
├── explain.py             GLM terms, TreeSHAP, partial dependence, H statistics
└── evaluation/            deviance, Lorenz / Gini, bootstrap, lift and double lift; figure style
report/                    results report (LaTeX); every number is a macro written by step 7
tests/                     unit tests on synthetic data (IRLS against statsmodels, metrics, cleaning)
```

## References

- Noll, Salzmann, Wüthrich (2018), *Case study: French motor third-party liability claims*.
- Wüthrich, Merz (2023), *Statistical Foundations of Actuarial Learning and its Applications*.
- Goldburd, Khare, Tevet, Guller (2020), *Generalized Linear Models for Insurance Rating*, CAS Monograph 5.
- Dunn, Smyth (2005), *Series evaluation of Tweedie exponential dispersion model densities*.
