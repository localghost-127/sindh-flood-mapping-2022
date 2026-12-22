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
  "Pakistan" = the 6 test chips of the Pakistan event, so they are also inside "test".
- Calibration: reliability (15 equal bins of P(water)), ECE, Brier, log loss. Temperature scaling
  P = sigmoid(z / T), with T fitted on validation only by minimising log loss.
- Conformal: score = 1 − P(true label) from the raw ensemble, thresholds fitted on validation, three ways:
  - **pixel**: pool all validation pixels (assumes pixels are exchangeable, which they aren't);
  - **Mondrian**: separate threshold for water pixels and dry pixels (coverage per class);
  - **chip**: each validation chip gives the threshold covering (1 − α) of its own pixels; conformal over those
    86 chip scores. Promise: a new chip is ≥ (1 − α) covered with probability ≥ 1 − α.
- Sindh: the ensemble on the Stage 2 post-event stack (30 Aug – 11 Sep 2022, 10 m). Matches the Stage 2b cached
  ensemble to 0.003 (float16 rounding). UNOSAT and the Sentinel-2 cloud mask come from the Stage 2b cache, so
  no Earth Engine. Comparison area = Stage 2b protocol (2,118 km²).

All numbers: `data/stage2d/`. Headline numbers are checked against the data in CI (`python -m floodmap.results`).

## Results: calibration

![Reliability before and after temperature scaling](../docs/figures/stage2d_reliability.png)

Temperature T = 1.17 for the ensemble (1.34 / 1.17 / 1.42 for the single seeds): the raw U-Net is somewhat
overconfident.

| Split | ECE raw | ECE scaled | Brier raw → scaled | Log loss raw → scaled |
|---|---|---|---|---|
| Test (90 chips) | 0.018 | 0.013 | 0.036 → 0.036 | 0.136 → 0.130 |
| Bolivia (15) | 0.032 | 0.025 | 0.061 → 0.060 | 0.202 → 0.196 |
| Pakistan (6) | 0.076 | 0.066 | 0.092 → 0.091 | 0.355 → 0.327 |

3-seed ensemble, `data/stage2d/calibration.csv` (per-seed rows there too).

- **Temperature scaling helps on every split, a little.** The test ECE falls from 0.018 to 0.013.
- **Ensembling helps more than temperature scaling does for one seed.** Single seeds have raw test ECE of
  0.026–0.028; the raw ensemble is at 0.018.
- **Pakistan stays badly calibrated, and in the wrong direction for temperature scaling to fix.** Its reliability
  curve sits *above* the diagonal: in the bin where the model says 43% water on average, 66% of pixels are water. The model
  under-calls water there (the Stage 2 finding: water with no dark radar signal). T > 1 only shrinks probabilities
  towards 0.5; it can't move a curve that is biased to one side.

## Results: conformal

![Coverage vs target](../docs/figures/stage2d_coverage.png)

Target 90% (α = 0.10):

| Method | Split | Coverage | Water coverage | Dry coverage | Uncertain | Empty | Chips ≥ 90% covered |
|---|---|---|---|---|---|---|---|
| pixel | test | **0.900** | 0.679 | 0.932 | 0 | 0.080 | 0.640 |
| pixel | Bolivia | 0.812 | 0.425 | 0.885 | 0 | 0.164 | 0.333 |
| pixel | Pakistan | 0.778 | 0.150 | 0.916 | 0 | 0.162 | 0.500 |
| Mondrian | test | 0.899 | **0.892** | 0.900 | 0 | 0.046 | 0.596 |
| Mondrian | Bolivia | 0.847 | 0.877 | 0.842 | 0 | 0.066 | 0.333 |
| Mondrian | Pakistan | 0.810 | **0.630** | 0.849 | 0 | 0.098 | 0.167 |
| chip | test | 0.962 | 0.835 | 0.980 | 0.015 | 0 | **0.899** |
| chip | Bolivia | 0.933 | 0.755 | 0.967 | 0.037 | 0 | 0.733 |
| chip | Pakistan | 0.903 | 0.498 | 0.992 | 0.035 | 0 | 0.833 |

Target 95% (α = 0.05), Mondrian: test 0.950 overall, water 0.940, uncertain 6.0%; Pakistan water 0.773, uncertain
12.6%. Full table: `data/stage2d/conformal.csv`; per chip: `conformal_chips.csv`.

1. **On the test split the guarantee holds as promised.** Pooled pixel coverage is 0.900 at 90% and 0.947 at 95%.
2. **"90% of pixels" hides "68% of water".** Water is 12% of test pixels, so pooled conformal meets the average by
   covering dry pixels well. Mondrian fixes that: 0.892 for water, 0.900 for dry.
3. **Pixels aren't exchangeable, and it shows.** With pooled pixels only 64% of test chips individually reach 90%
   coverage, and per event it ranges from 0.78 (Pakistan) to 0.96 (USA). The chip-level method makes a promise about
   chips instead, and keeps it: 90% of test chips (80 of 89) are ≥ 90% covered, against a promise of 90%. That costs
   bigger sets (96% pixel coverage instead of 90%).
4. **Under shift the guarantee breaks, mostly on water.** Bolivia: Mondrian water coverage 0.877, only 33% of chips at
   target. Pakistan: 0.630 water coverage at 90%, 0.773 at 95%. The model does say "uncertain" more in Pakistan
   (12.6% of pixels vs 6.0% at 95%), but not nearly enough.
5. **Empty sets.** With two classes, a threshold below 0.5 can leave a pixel with no label at all (both 1 − p and p
   above the threshold). At 90% the pooled method spends its 10% error budget this way: 8% of test pixels get `{}`.
   That's legitimate conformal output ("nothing fits") but it isn't an "uncertain" answer. At 95% the thresholds
   are above 0.5 and empty sets disappear.
6. **Temperature scaling doesn't change the sets.** With two classes, sigmoid(z / T) is monotone and symmetric
   about 0.5, so it reorders nothing: calibration and conformal coverage are separate questions (tested in
   `tests/test_uncertainty.py`).

## Results: Sindh 2022

![Sindh uncertainty map](../docs/figures/stage2d_sindh_uncertainty.png)

95% sets on the Stage 2 comparison box. Coverage scored against UNOSAT (31 Aug 2022) on the 2,118 km² comparison area.

| | Mondrian 95% | Chip 95% |
|---|---|---|
| Land marked uncertain | 9.8% | 26.7% |
| Coverage vs UNOSAT (all / water / dry) | 0.841 / 0.990 / 0.609 | 0.960 / 0.986 / 0.920 |
| Uncertain where U-Net says water and UNOSAT dry (183 km²) | 0% | 63.6% |
| Uncertain where both say water (1,211 km²) | 0% | 12.8% |
| Uncertain where U-Net says water and change detection dry (845 km²) | 0% | 56.6% |
| Uncertain where UNOSAT says water and U-Net dry (77 km²) | 23.8% | 76.9% |

`data/stage2d/sindh_zones.csv`, `sindh_vs_unosat.csv`.

- **The two methods disagree completely about where the doubt is.** Mondrian sets a lenient water threshold (water
  is in the set whenever P(water) ≥ 0.04) to cover 95% of water, so every pixel the U-Net calls water comes out as
  confident `{water}`, including its disagreements with UNOSAT and change detection. Its uncertainty sits only on
  the low-probability side.
- **Chip-level sets do flag the known failure modes.** Where the U-Net and UNOSAT disagree on water, 64% of pixels
  are "uncertain" versus 13% where they agree. Where the U-Net sees water and change detection doesn't (Stage 2:
  the Indus riverbed, mostly real, and the Kirthar foothills, mostly false), 57% are "uncertain" versus 3% where both
  see water.
- **Coverage vs UNOSAT** falls short of 95% for Mondrian (0.841; dry pixels 0.609) and roughly holds for chip-level
  (0.960). UNOSAT is itself an optical estimate and Stage 2 showed it misses some riverbed water, so part of the
  "dry" shortfall is UNOSAT, not the model.
- **The distance-based zone proxies were too blunt to be useful.** "Within 2 km of permanent water" covers 2,483 km²
  and "within 5 km of steep ground" 2,981 km² of the 4,559 km² mapped, so they overlap most of the box and their
  uncertain shares (8–12% for Mondrian 95%, 25–29% for chip 95%) barely differ from the box as a whole. The
  disagreement categories above are the meaningful test. Flooded crops can't be separated without a land-cover layer.

## What it means

1. The U-Net's probabilities are **close to calibrated on data like its training data**, a little overconfident, and
   temperature scaling or ensembling fixes most of that.
2. Conformal prediction **does what it promises where its assumption holds** (test split) and nowhere else. On
   Pakistan, the place this project cares about, the guarantee fails most for water, which is exactly the class the
   model misses.
3. **The choice of guarantee changes the map.** A per-class guarantee looks confident everywhere the model says water;
   a per-chip guarantee puts doubt on the riverbed/foothills disagreements. If the map is for responders, the chip
   version is the honest one: it is the only one whose assumption (exchangeable chips, not pixels) is defensible,
   and its doubt sits where the method is known to fail.
4. None of this repairs the Pakistan gap. Uncertainty tells you where not to trust the map; Pakistan-labelled
   training and calibration chips (Stage 2c) are still the fix.

## Caveats

- **Exchangeability.** Test chips come from the same events as validation chips (Sen1Floods11's random split), so
  test is the only place any guarantee applies. Bolivia, Pakistan and Sindh results are measurements, not guarantees.
- **One calibration set.** Coverage for one calibration set fluctuates around its expected value; with 86 chips the
  chip-level promise is loose (see the Beta distribution note in the derivation).
- **Pakistan = 6 chips, Sindh = one scene.** Indicative only.
- **UNOSAT is a reference, not ground truth**, and covers only the analysed half of the box.
- MC dropout was not run (the U-Net has no dropout layers to switch on).
- Labels mark all water, permanent included, as in Stages 2–2b.

## Next

- Calibrate and run conformal on **Pakistan-labelled chips** once Stage 2c is labelled: the guarantee will then apply
  to Sindh-like ground. Weighted conformal (for covariate shift) is the step after.
- Test a **class-conditional chip-level** version (per class, per chip) to get both protections.
- Add a land-cover layer (e.g. ESA WorldCover) to measure uncertainty on flooded crops.
