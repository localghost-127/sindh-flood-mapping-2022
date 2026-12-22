# Stage 2d — flood maps that know when they're wrong

Run: 22 Dec 2026, Colab T4, `notebooks/stage2d_uncertainty.ipynb`. Code: `src/floodmap/uncertainty.py`.
The coverage proof, step by step: [`stage2d_derivation.md`](stage2d_derivation.md).

## Question

Can a flood map come with honest, testable confidence, and where does that confidence break?

Two separate questions:
1. **Calibration.** When the U-Net says "70% water", is it water 70% of the time?
2. **Conformal prediction.** Can we turn the U-Net's output into per-pixel sets, `{water}`, `{dry}` or
   `{water, dry}` ("uncertain"), that contain the true label at least 90% (or 95%) of the time, with a guarantee
   that doesn't depend on the model being any good?

## Setup

- Models: the three Stage 2b `post` checkpoints (U-Net, ResNet-34, VV + VH, seeds 0–2), reloaded from Drive. Each
  reproduces its stored validation IoU (0.665 / 0.671 / 0.670), and their test and Bolivia IoUs match
  `data/stage2b/labelled_scores.csv` (checked in `tests/test_results.py`).
- Ensemble: mean of the three seeds' P(water).
- Data: Sen1Floods11 hand-labelled validation (89 chips, 86 with labelled pixels), test (90; 89), Bolivia (15).
  Validation and test chips come from the **same 10 events** (Sen1Floods11's random split); Bolivia is held out.
  "Pakistan" = the 6 test chips of the Pakistan event. Pakistan also has 6 chips in validation, so Pakistan is a
  **subgroup of the exchangeable pool**, not a distribution shift.
- Calibration: reliability (15 equal bins of P(water)), ECE, Brier, log loss. Temperature scaling
  P = sigmoid(z / T), with T fitted on validation only by minimising log loss.
- Conformal: score = 1 − P(true label) from the raw ensemble, thresholds fitted on validation, three ways:
  - **pixel**: pool all validation pixels;
  - **Mondrian**: separate threshold for water pixels and dry pixels (coverage per class);
  - **chip**: each validation chip gives the threshold covering (1 − α) of its own pixels; conformal over those
    86 chip scores. Promise: a new chip from the same pool is ≥ (1 − α) covered with probability ≥ 1 − α.
- Uncertainty on the numbers: **chip-level bootstrap** 95% intervals (resample whole chips, 5,000 draws,
  `uncertainty.chip_bootstrap`), conditional on the one calibration set. Chips, not pixels, because pixels in a chip
  are correlated.
- Sindh: the ensemble on the Stage 2 post-event stack (30 Aug – 11 Sep 2022, 10 m). Matches the Stage 2b cached
  ensemble to 0.003 (float16 rounding). UNOSAT and the Sentinel-2 cloud mask come from the Stage 2b cache, so
  no Earth Engine. Comparison area = Stage 2b protocol (2,118 km²). Zones: the three Stage 2 rectangles
  (`gee/measure_sentinel2_agreement.js`), placed on the map grid in `data/stage2d/sindh_zone_windows.json`.

All numbers: `data/stage2d/`. Headline numbers and intervals are checked against the data in CI
(`python -m floodmap.results`).

## Results: calibration

![Reliability before and after temperature scaling](../docs/figures/stage2d_reliability.png)

Temperature T = 1.17 for the ensemble (1.34 / 1.17 / 1.42 for the single seeds): the raw U-Net is somewhat
overconfident.

| Split | ECE raw | ECE scaled | Brier raw → scaled | Log loss raw → scaled |
|---|---|---|---|---|
| Test (89 labelled chips) | 0.018 | 0.013 | 0.036 → 0.036 | 0.136 → 0.130 |
| Bolivia (15) | 0.032 | 0.025 | 0.061 → 0.060 | 0.202 → 0.196 |
| Pakistan (6) | 0.076 | 0.066 | 0.092 → 0.091 | 0.355 → 0.327 |

3-seed ensemble, `data/stage2d/calibration.csv` (per-seed rows there too).

- **Temperature scaling helps the ensemble on every split, a little**: test ECE 0.018 → 0.013. (Not for every seed:
  seed 1's validation ECE rises slightly, 0.018 → 0.019.)
- **Ensembling helps more than temperature scaling does for one seed.** Single seeds have raw test ECE of
  0.026–0.028; the raw ensemble is at 0.018.
- **Pakistan stays badly calibrated, mostly in one direction.** Most of its ECE comes from the lowest bin: 866k pixels
  predicted 1% water that are 6.5% water, i.e. water the model calls dry. In the middle the curve sits above the
  diagonal (the bin predicted 43% is 66% water); only the top bin is below. T > 1 only pulls probabilities towards
  0.5; it can't fix an under-call of water.

## Results: conformal

![Coverage vs target](../docs/figures/stage2d_coverage.png)

Target 90% (α = 0.10), with chip-bootstrap 95% intervals for the coverage columns:

| Method | Split | Coverage | Water coverage | Dry cov. | Uncertain | Empty | Chips ≥ 90% |
|---|---|---|---|---|---|---|---|
| pixel | test | **0.900** [0.87, 0.92] | 0.679 [0.53, 0.80] | 0.932 | 0 | 0.080 | 0.640 [0.54, 0.74] |
| pixel | Bolivia | 0.812 [0.72, 0.90] | 0.425 [0.31, 0.58] | 0.885 | 0 | 0.164 | 0.333 |
| pixel | Pakistan | 0.778 [0.54, 0.93] | 0.150 [0.09, 0.60] | 0.916 | 0 | 0.162 | 0.500 |
| Mondrian | test | 0.899 [0.88, 0.92] | **0.892** [0.82, 0.94] | 0.900 | 0 | 0.046 | 0.596 |
| Mondrian | Bolivia | 0.847 [0.78, 0.90] | 0.877 [0.76, 0.94] | 0.842 | 0 | 0.066 | 0.333 |
| Mondrian | Pakistan | 0.810 [0.71, 0.89] | 0.630 [0.45, 0.95] | 0.849 | 0 | 0.098 | 0.167 |
| chip | test | 0.962 [0.95, 0.97] | 0.835 [0.73, 0.91] | 0.980 | 0.015 | 0 | **0.899** [0.83, 0.96] |
| chip | Bolivia | 0.933 [0.90, 0.96] | 0.755 [0.64, 0.84] | 0.967 | 0.037 | 0 | 0.733 [0.47, 0.93] |
| chip | Pakistan | 0.903 [0.75, 0.99] | 0.498 [0.37, 0.91] | 0.992 | 0.035 | 0 | 0.833 [0.50, 1.00] |

Target 95%, Mondrian: test 0.950 overall, water 0.940 [0.90, 0.97], uncertain 6.0%; Pakistan water 0.773
[0.63, 0.99], uncertain 12.6%. All intervals: `floodmap.results.stage2d_intervals()`; per chip:
`data/stage2d/conformal_chips.csv`.

1. **On the test split, coverage is consistent with the target.** Pooled pixel coverage is 0.900 [0.87, 0.92] at 90%
   and 0.947 [0.93, 0.96] at 95%. The interval comes from resampling chips, not pixels: with correlated pixels the
   "1/(n + 1) with n = 20 million" precision does not apply.
2. **"90% of pixels" hides "68% of water".** Water is 12% of test pixels, so pooled conformal meets the average by
   covering dry pixels well. The water shortfall is clear even with the interval (0.679 [0.53, 0.80]).
   Mondrian brings water to 0.892 [0.82, 0.94].
3. **Pixels aren't exchangeable, and it shows.** With pooled pixels only 64% [54%, 74%] of test chips individually
   reach 90% coverage. The chip-level method keeps its own, per-chip promise: 0.899 [0.83, 0.96] of test chips
   (80 of 89) are ≥ 90% covered, against a promise of ≥ 0.90 on average over calibration sets. It costs bigger sets
   (0.962 pixel coverage).
4. **Bolivia (a held-out event, real shift):** pooled coverage falls to 0.812 [0.72, 0.90] and water to 0.425
   [0.31, 0.58]: a clear failure for the pooled method. Mondrian water coverage (0.877 [0.76, 0.94]) and the chip
   method's chip share (0.733 [0.47, 0.93]) are below target but their intervals include it: with 15 chips we can't
   tell.
5. **Pakistan is a subgroup failure, and a statistically weak one.** No method promised coverage for any one event.
   Mondrian 90% water coverage is 0.630, but one chip (Pakistan_849790) holds 86% of the Pakistan water pixels, and
   the interval [0.45, 0.95] includes 0.90. The pooled method's Pakistan water coverage (0.150 [0.09, 0.60]) is the
   only clear Pakistan shortfall. The model does say "uncertain" more there (12.6% of pixels vs 6.0% on test at
   95% Mondrian). An event-level guarantee would need event-Mondrian calibration, and 6 Pakistan validation chips
   can't support it: ⌈7 × 0.9⌉ = 7 > 6, so the threshold is infinite.
6. **Empty sets.** A pixel's set is empty when 1 − p > q_water and p > q_dry. That can happen only if
   q_water + q_dry < 1; "uncertain" (`{water, dry}`) can happen only if q_water + q_dry ≥ 1. So a method gives
   empties or uncertains, never both:
   - pixel 90% (q = 0.093) and 95% (q = 0.386): empties for p in (q, 1 − q) — 8.0% and 1.4% of test pixels;
   - Mondrian 90% (0.850 + 0.045 < 1): empties for p in (0.045, 0.150), 4.6% of test pixels, no uncertain;
   - Mondrian 95% (0.961 + 0.180 ≥ 1) and both chip runs: uncertain, no empties.
   Empty sets count as misses in coverage. They mean "no label fits", which is a strong signal of doubt, so the
   "uncertain" share alone understates doubt at 90%.
7. **Temperature scaling doesn't change the sets.** With two classes, sigmoid(z / T) is monotone and symmetric
   about 0.5, so it reorders nothing: calibration and conformal coverage are separate questions (tested in
   `tests/test_uncertainty.py`).

## Results: Sindh 2022

![Sindh uncertainty map](../docs/figures/stage2d_sindh_uncertainty.png)

95% sets on the Stage 2 comparison box. What each method's sets mean in terms of the ensemble probability p:

| Method (95%) | `{water}` | `{water, dry}` | `{dry}` |
|---|---|---|---|
| Mondrian | p > 0.180 | 0.039 ≤ p ≤ 0.180 | p < 0.039 |
| chip | p > 0.934 | 0.066 ≤ p ≤ 0.934 | p < 0.066 |

So every conformal set here is a band of p; what conformal adds is *where the band edges go*, chosen so the
validation coverage promise holds.

| | Mondrian 95% | Chip 95% |
|---|---|---|
| Land marked uncertain (whole box) | 9.8% | 26.7% |
| Riverbed zone | 9.4% | 21.9% |
| Foothills zone | 16.1% | 47.9% |
| Centre zone (crops, ponds) | 10.2% | 37.2% |
| Uncertain where U-Net and UNOSAT disagree (260 km²) | 7.0% | 67.5% |
| Uncertain where they agree (1,858 km²) | 9.6% | 21.8% |
| Coverage vs UNOSAT (all / water / dry) | 0.841 / 0.990 / 0.609 | 0.960 / 0.986 / 0.920 |

Zones: the Stage 2 rectangles, on the map downsampled 6× (`floodmap.results.stage2d_zones()`; the whole-box values
match the full-resolution ones). Disagree/agree: both directions pooled by area, on the 2,118 km² UNOSAT comparison
area (`data/stage2d/sindh_zones.csv`).

- **Mondrian puts no doubt on the U-Net's water calls.** Its water threshold is lenient (water in the set whenever
  p ≥ 0.039, to cover 95% of water), and its dry threshold is strict (0.180), so every pixel with p > 0.18 is the
  singleton `{water}`. Pixels the U-Net maps as water have p > 0.5 by definition, so the 0% uncertain on "U-Net says
  water" categories is a consequence of the thresholds, not a finding about those places. Overall, Mondrian marks
  disagreement pixels *less* often than agreement pixels (7.0% vs 9.6%). Note `{water}` here means "dry is ruled
  out", not "confidently water".
- **Chip-level sets put the doubt where Stage 2 found the failures.** The foothills (Stage 2: U-Net-only pixels 96%
  bare soil, false alarms) are 47.9% uncertain, the mixed centre 37.2%, and the riverbed (Stage 2: mostly real water)
  21.9%, against 26.7% for the box. Disagreement pixels are 67.5% uncertain vs 21.8% for agreement pixels.
  Mechanically this says the disagreements have intermediate p; the chip calibration decides how wide that
  intermediate band is.
- **Coverage vs UNOSAT** falls short of 95% for Mondrian (0.841; dry pixels 0.609) and roughly holds for chip-level
  (0.960). UNOSAT is itself an optical estimate and Stage 2 showed it misses some riverbed water, so part of the
  "dry" shortfall is UNOSAT, not the model. This is one scene: no interval.
- An earlier, distance-based zone proxy ("within 2 km of permanent water", "within 5 km of steep ground") covered
  most of the box and showed nothing; it's kept in `sindh_zones.csv` for the record but superseded by the Stage 2
  rectangles. Flooded crops can't be separated from other land in the centre zone without a land-cover layer.

## What it means

1. The U-Net's probabilities are **close to calibrated on data like its training data**, a little overconfident, and
   ensembling plus temperature scaling fixes most of that. On Pakistan they stay miscalibrated, mainly by calling
   water dry.
2. Conformal prediction **does what it promises, and only what it promises**: marginal coverage on the exchangeable
   test split. It says nothing per class (pooled) or per event (any method). Bolivia shows a real shift failure for
   the pooled method; Pakistan's low numbers rest on one chip and don't establish a failure.
3. **The choice of guarantee changes the map.** A per-class guarantee looks certain everywhere the model says water;
   a per-chip guarantee puts the doubt on the foothills and on the disagreements with UNOSAT. For a responder map the
   chip version is the honest one: its assumption (exchangeable chips) is the defensible one, and its doubt sits
   where the method is known to fail.
4. None of this repairs the Pakistan gap. More Pakistan-labelled chips (Stage 2c) are needed both to train on and to
   calibrate an event-level guarantee.

## Caveats

- **Validation is used twice.** Stage 2b picked each seed's best epoch by validation IoU, and Stage 2d calibrates T
  and the conformal thresholds on the same chips. Model selection makes validation scores slightly optimistic, which
  would push test coverage *below* target; test coverage is on target here, so the effect looks small, but the
  derivation's "calibration data not used for training" is only approximately true. Clean fix: hold out separate
  calibration chips at retraining time.
- **Exchangeability is conditional on the Sen1Floods11 pool.** Valid and test chips were randomly split from the same
  events, so they are exchangeable; the guarantee covers new chips from those events, not new events (Bolivia, Sindh).
- **One calibration set.** Intervals here resample test chips only. They don't include calibration-set variability
  (see the Beta distribution in the derivation), so they are, if anything, too narrow.
- **Small groups.** Pakistan = 6 chips (one holds 86% of its water); Bolivia = 15; Sindh = one scene.
- **UNOSAT is a reference, not ground truth**, and covers only the analysed half of the box.
- MC dropout was not run (the U-Net has no dropout layers to switch on).
- Labels mark all water, permanent included, as in Stages 2–2b.

## Next

- With Stage 2c's Pakistan chips: hold out a **separate calibration set**, and calibrate **per event (event-Mondrian)**
  so a guarantee can cover Sindh-like ground. Weighted conformal (for covariate shift) after that.
- Try a **class-conditional chip-level** version (per class, per chip) to get both protections.
- Add a land-cover layer (e.g. ESA WorldCover) to measure uncertainty on flooded crops.
