<p align="center"><img src="docs/figures/banner.png" width="900" alt="Pakistan floods from space: headline results and a Sentinel-1 flood map of Dadu district"></p>

# Sentinel-1 flood mapping of the 2022 Sindh floods

**Change detection vs. a U-Net, evaluated against UNOSAT and Sentinel-2, plus who was in the water and how
northern Pakistan's mountain lakes are changing.** Dadu district, Sindh, Pakistan · July–December 2022

![Sentinel-1](https://img.shields.io/badge/Sentinel--1-GRD%20IW%2010%20m-2f6db5)
![Sentinel-2](https://img.shields.io/badge/Sentinel--2-MSI%2010%20m-2f6db5)
![Google Earth Engine](https://img.shields.io/badge/Google%20Earth%20Engine-JavaScript-4285F4)
![PyTorch](https://img.shields.io/badge/PyTorch-U--Net%20ResNet--34-EE4C2C)
![Dataset](https://img.shields.io/badge/training-Sen1Floods11-555555)
![Tests](https://img.shields.io/badge/tests-52%20passing-2ea44f)
![Checks](https://github.com/localghost-127/sindh-flood-mapping-2022/actions/workflows/ci.yml/badge.svg)
![License](https://img.shields.io/badge/code-MIT-lightgrey)

Against UNOSAT's expert flood map of 31 August 2022, a U-Net working from a single post-event radar image
recovers **94%** of the mapped flood (IoU 0.82). Classic pre/post change detection recovers **75%** (IoU 0.72)
but is more precise. The two methods fail in different, physically explainable places. Both miss
inundated vegetation.

## At a glance

| Stage | Question | Result | Status | Notes |
| --- | --- | --- | --- | --- |
| 1 · Change detection | How far did the 2022 flood spread, and for how long? | Peak 3,863 km²; a quarter still under water in late December | Done | [stage1](notes/stage1.md) |
| 2 · U-Net | Does deep learning beat classic methods? | IoU 0.82 vs 0.72 against UNOSAT; every method fails on Pakistan chips | Done | [stage2](notes/stage2.md) |
| 2b · Before + after | Does giving the model the pre-flood image fix Pakistan? | No: helps on unseen Bolivia (+0.07), worse on Pakistan. The gap is training data | Done | [stage2b](notes/stage2b.md) |
| 2d · Uncertainty | Can the map say how sure it is, and is that honest? | Close to calibrated on test; 90% sets hit 0.900 on test but cover 68% of water; doubt lands on the foothills | Done | [stage2d](notes/stage2d.md) |
| 2c · Sindh labels | Do Pakistan-labelled chips fix it? | 93 chips exported, labelling tool built | In progress | [protocol](docs/labelling_protocol.md) |
| 3 · Mountain lakes | Are lakes in the north growing? | 2,689 lakes; no overall trend, glacier-adjacent ones included; 7 grow steadily | First pass | [stage3](notes/stage3.md) |
| 4 · Exposure | Who was in the water? | ~1.2 M people in flooded areas at the peak; ~430,000 for 3+ months | First pass | [stage4](notes/stage4.md) |
| 5 · Responder map | Where should help go? | Not started | Planned | |

<p align="center"><img src="docs/figures/flood_extent_2022.gif" width="560" alt="Flood extent every 12 days, July to December 2022"></p>

<p align="center"><img src="docs/figures/scores_vs_unosat.png" width="720" alt="Scores of both flood maps against UNOSAT"></p>

## Contents

- [At a glance](#at-a-glance)
- [Key findings](#key-findings)
- [Study area and data](#study-area-and-data)
- [Methods](#methods)
- [Results](#results)
- [Follow-up results](#follow-up-results)
- [Reproduce](#reproduce)
- [Repository layout](#repository-layout)
- [Limitations](#limitations)
- [Data and credits](#data-and-credits)

## Key findings

1. **The U-Net beats single-image thresholds on labelled data**, including a flood event it never saw.
   Water IoU is 0.654 against 0.454 (VV < −16 dB) on the Sen1Floods11 test split, and 0.604 against 0.505 on the held-out Bolivia event.
2. **On Sindh, the U-Net is the more complete map and change detection the more precise one.**
   - U-Net: IoU 0.816, precision 0.862, recall 0.938.
   - Change detection: IoU 0.721, precision 0.946, recall 0.752.
3. **The disagreement is systematic.** Checked against Sentinel-2, U-Net-only pixels in the Indus riverbed are
   65% water. Dry-season sand is already dark, so change detection sees no change there. On the
   Kirthar foothills, U-Net-only pixels are 96% bare soil: dry, smooth ground looks like water in one image.
4. **Radar under-counts flooded vegetation.** UNOSAT maps 11% of the area both methods call dry as flood, and
   every method scores ≤ 0.21 IoU on the Sen1Floods11 Pakistan chips.
5. **The flood persisted.** Flooded area peaked at 3,863 km² (30 Aug – 10 Sep window). On 16 – 27 Dec, 967 km² was
   still under water in the 18,500 km² study area: a quarter of the peak, more than three months later.
   (Areas measured at 30 m; a 10 m rerun is pending and is expected to raise them by a few percent, see
   [`notes/stage4.md`](notes/stage4.md).)

## Study area and data

| | |
|---|---|
| Study area | 67.2–68.4°E, 26.0–27.4°N (~18,500 km²): Dadu district, Manchar Lake |
| Comparison box | 67.5–68.0°E, 26.35–27.2°N (~4,700 km²) |
| Radar | Sentinel-1 GRD, IW mode, descending passes, VV and VH, 10 m |
| Pre-event | 1 May – 15 Jun 2022 |
| Post-event (comparison) | 30 Aug – 11 Sep 2022, one 12-day repeat cycle |
| Training data | Sen1Floods11 hand-labelled split: 252 train / 89 validation / 90 test chips, plus 15 Bolivia chips |
| Reference | UNOSAT `S2_20220831_FloodExtent_Sindh` (FL20220808PAK), Sentinel-2, 31 Aug 2022 |
| Masks | JRC GSW permanent water (seasonality ≥ 10 months), HydroSHEDS slope ≥ 5° |

## Methods

**Change detection** (`gee/flood_2022_sindh.js`, `gee/flood_duration_2022.js`)

```
flooded = (σ⁰_post − σ⁰_pre < −3 dB) AND (σ⁰_post < −16 dB)      # VV, after a 50 m focal median
```

**U-Net** (`notebooks/stage2_unet_sen1floods11.ipynb`, Google Colab, T4 GPU)

| Setting | Value |
|---|---|
| Architecture | U-Net, ResNet-34 encoder, ImageNet initialisation, 2 input bands (VV, VH), 24.4 M parameters |
| Normalisation | Per-band clip to the training 0.5–99.5th percentile, then standardisation |
| Augmentation | Random 256 px crops, flips, 90° rotations |
| Loss | Weighted cross-entropy (water × 3) + Dice; no-data ignored |
| Optimiser | AdamW, lr 3 × 10⁻⁴, one-cycle schedule, 60 epochs, batch 16 |
| Model selection | Best validation IoU (epoch 13) |
| Inference | 512 px sliding window, 64 px overlap, centre-weighted blending, p > 0.5 |

**Common post-processing.** Permanent water and slopes ≥ 5° are removed; the minimum mapping unit is 8 connected pixels.

**Evaluation**
- **Labelled data:** IoU, precision, recall and F1 from pixel counts summed over each split.
- **UNOSAT:** polygons rasterised to 10 m (EPSG:32642). The comparison is restricted to UNOSAT's analysed extent (north of ~26.81°N), pixels cloud-free on 31 Aug (Sentinel-2 SCL), and areas outside the masks.
- **Sentinel-2:** MNDWI > 0 (water) and NDVI > 0.4 (vegetation) on a cloud-masked median, 30 Aug – 30 Sep 2022.

## Results

### Benchmark on labelled data

| Method | Test IoU | Test precision | Test recall | Bolivia IoU |
|---|---|---|---|---|
| **U-Net** | **0.654** | 0.836 | 0.750 | **0.604** |
| VV < −16 dB | 0.454 | 0.710 | 0.558 | 0.505 |
| Otsu on VH | 0.230 | 0.253 | 0.714 | 0.403 |

<p align="center"><img src="docs/figures/iou_per_event.png" width="720" alt="Water IoU per flood event"></p>

On the Pakistan chips, one chip dominates the score: most of its labelled water shows little or no low-backscatter signal.

<details>
<summary>Pakistan test chips (VV, VH, label, U-Net, VV &lt; −16 dB)</summary>

<img src="docs/figures/pakistan_test_chips.png" width="900" alt="Pakistan test chips">
</details>

### Sindh 2022: U-Net vs. change detection

| Category | Area (km²) | Mean VV (dB) | UNOSAT flood (%)¹ | Sentinel-2 water (%) |
|---|---|---|---|---|
| Both flooded | 1,890 | −22.0 | 95 | 88 |
| U-Net only | 794 | −14.3 | 64 | 48 |
| Change detection only | 6 | −18.3 | 70 | 65 |
| Dry by both | 1,881 | −9.0 | 11 | 15 |

¹ Within the 2,118 km² UNOSAT comparison area only.

<p align="center"><img src="docs/figures/unet_vs_change_detection_map.png" width="420" alt="U-Net vs change detection map"></p>

**Where the U-Net-only pixels are** (Sentinel-2 false colour, right: U-Net only in orange):

| Zone | Sentinel-2 water | Interpretation |
|---|---|---|
| Indus riverbed | 65% | Mostly correct. Sandy bed already dark pre-event, so no change signal |
| Kirthar foothills | 3% (96% bare) | False alarms on smooth dry ground |
| Centre (crops, ponds) | 45% | Mixed |

<p align="center"><img src="docs/figures/sentinel2_check.png" width="720" alt="Sentinel-2 false colour with U-Net-only pixels"></p>

## Follow-up results

### Does the U-Net improve if it also sees the before-flood image? (Stage 2b)

Same U-Net with 4 input bands (post- and pre-event VV/VH) vs 2, three seeds each. Details: [`notes/stage2b.md`](notes/stage2b.md).

| | post only | post + pre | change |
|---|---|---|---|
| Sen1Floods11 test | 0.676 ± 0.010 | 0.683 ± 0.012 | +0.007 (noise) |
| Bolivia (unseen region) | 0.564 ± 0.079 | 0.631 ± 0.048 | +0.066 |
| Pakistan test chips (6) | 0.382 | 0.291 | −0.091 |
| Sindh vs UNOSAT (3-seed ensemble) | 0.823 | 0.807 | −0.016 |

The before image helps in an unseen region but not in Pakistan: the Pakistan failures look like a **training-data
gap** (no arid floodplains, riverbeds or saline flats in Sen1Floods11), not missing context. Hence the labelling work
in `tools/labeller/` and `docs/labelling_protocol.md`.

<p align="center"><img src="docs/figures/stage2b_pre_event.png" width="720" alt="Effect of adding the pre-event image"></p>

### Does the map know when it's wrong? (Stage 2d)

The Stage 2b U-Net (3 seeds, post-event only), checked for calibration and wrapped in conformal prediction sets:
`{water}`, `{dry}` or `{water, dry}` per pixel, with thresholds from the validation split. Intervals are 95% chip
bootstraps. Details: [`notes/stage2d.md`](notes/stage2d.md); the coverage proof:
[`notes/stage2d_derivation.md`](notes/stage2d_derivation.md).

- **Close to calibrated on test, slightly overconfident.** Temperature T = 1.17 for the 3-seed ensemble; test ECE
  0.018 → 0.013. On the Pakistan chips ECE stays at 0.066, mostly from water the model calls dry.
- **Coverage is on target for the test split as a whole**: 90% sets cover 0.900 [0.87, 0.92] of test pixels. That
  average hides water: 0.679 [0.53, 0.80]. Per-class (Mondrian) sets cover 0.892 [0.82, 0.94] of water.
- **Pixels aren't independent.** With pooled pixels only 64% of test chips reach 90% coverage; a chip-level version
  gets 0.899 [0.83, 0.96] of chips there, at the price of bigger sets.
- **Small groups can't be judged.** Pakistan's per-class water coverage is 0.630 [0.45, 0.95]: one chip holds 86% of
  its water, so 6 chips can't show whether the sets fail there.
- **On Sindh, the choice of guarantee decides where the doubt goes.** Chip-level 95% sets mark 26.7% of land
  uncertain: 47.9% of the Kirthar foothills zone (Stage 2's false alarms), 21.9% of the riverbed zone, and 67.5% of
  pixels where the U-Net and UNOSAT disagree vs 21.8% where they agree. Per-class sets mark 7.0% vs 9.6%.

<p align="center"><img src="docs/figures/stage2d_coverage.png" width="720" alt="Conformal coverage vs target by split"></p>
<p align="center"><img src="docs/figures/stage2d_sindh_uncertainty.png" width="620" alt="Sindh uncertainty map"></p>

### Who was in the water? (Stage 4, first pass)

WorldPop 2020 people weighted by the flooded share of each 100 m cell, per district and window.
Details and caveats: [`notes/stage4.md`](notes/stage4.md).

- About **1.2 million people** lived in flooded cells at the peak (window starting 11 Sep).
- About **430,000** were in cells flooded for 8+ windows (~3 months), 265,000 of them in Dadu.
- A modelled population in a flooded cell is not the same as displaced; radar misses water under houses, so villages
  are likely undercounted. Stage 4's flooded area runs 2–4% above Stage 1 from the peak on (6–11% in July–August),
  most likely because Stage 1's area table was measured at 30 m instead of 10 m; fixed scripts await a rerun.

<p align="center"><img src="docs/figures/exposure_2022.png" width="720" alt="People living in flood water by window and duration"></p>

### High-mountain lakes, 2019–2025 (Stage 3, first pass)

Sentinel-2 late-summer water for 2,689 lakes above 2,500 m in a box over northern Pakistan. Details: [`notes/stage3.md`](notes/stage3.md).

- **No overall trend** in total lake area (68–87 km² a year, p = 0.32); year-to-year swings are mostly snow, ice and cloud.
- After a false-discovery correction for testing 363 lakes at once, **7 lakes grow steadily and 1 shrinks**; one lake
  appeared between 2019 and 2025 and still needs checking against imagery.
- 58% of lakes lie within 2 km of a mapped glacier; that subset shows no trend either (p = 0.46), with 3 lakes
  growing steadily. The box reaches beyond Gilgit-Baltistan.

<p align="center"><img src="docs/figures/stage3_lakes.png" width="720" alt="High-mountain lake area per year and the lakes with a clear trend"></p>

## Reproduce

**Without a GPU or Earth Engine** (checks every quoted number against `data/` and rebuilds the data-only figures):

```bash
pip install -e ".[dev]"
make reproduce        # = pytest + python -m floodmap.results + make figures
```

`src/floodmap/` holds the scoring (`metrics.py`, identical to the notebooks), the label encoding shared with the
browser labeller (`labels.py`, tested against the labeller's own JavaScript), and `results.py`, which recomputes the
headline numbers and fails if the README and the data disagree. GitHub Actions runs all of it on every push.

**Full pipeline:**

1. `gee/export_sindh_for_unet.js`: export the post-event VV/VH stack, the change-detection map and the masks to Google Drive.
2. `notebooks/stage2_unet_sen1floods11.ipynb`: open in Colab with a GPU; it downloads Sen1Floods11, trains, scores and runs on Sindh.
3. Upload `sindh_unet_vs_threshold_2022.tif` (from step 2) and `data/UNOSAT_S2_20220831_flood_10m.tif` as Earth Engine assets.
4. `gee/accuracy_vs_unosat.js`, `gee/measure_sentinel2_agreement.js`, `gee/check_sentinel2_sept2022.js`: run the evaluation.
5. `gee/export_flood_timeseries.js`: 12-day flood time series and exact area per window (`data/sindh_flood_area_by_window_2022.csv`).
6. `docs/scripts/make_animation.py`: renders the animation from that export (matplotlib + ffmpeg).

## Repository layout

```
gee/          Earth Engine scripts (Code Editor, JavaScript)
notebooks/    U-Net training, evaluation and Sindh inference (Colab)
src/floodmap/ Shared Python: scores, label encoding, calibration and conformal sets, result checks
tests/        pytest suite (run by GitHub Actions)
tools/        Labelling tool (browser) and labels -> training-chip converter
data/         UNOSAT reference raster (0 dry, 1 flood, 254 not analysed, 255 outside box); flooded area per window;
              exposure tables (Stage 4); Stage 2b score tables; Stage 2d calibration and conformal tables
docs/figures/ Figures and animation used in this README
docs/scripts/ Figure and animation scripts
notes/        Working notes per stage
```

## Limitations

- Stage 2 used one training run; Stage 2b uses three seeds per variant. The training set has few South Asian chips.
- The UNOSAT reference is preliminary (not field-validated), from one date, and covers about half the comparison box.
- The post-event radar mosaic combines two acquisition dates, which leaves a visible seam.
- Sentinel-2 checks use a month-long composite while water was receding. Zones are rough rectangles.

## Next

- ~~A bitemporal U-Net~~ done (Stage 2b): it doesn't fix Pakistan.
- ~~Uncertainty~~ done (Stage 2d). Next: calibrate the conformal sets on Pakistan-labelled chips, so the guarantee covers Sindh-like ground.
- A hand-labelled Sindh training and validation set (93 chips exported, labelling tool ready), then retrain.
- Glacial lakes in Gilgit-Baltistan, 2019–2025 (Stage 3, `gee/stage3_glacial_lakes.js`).
- Fix the Stage 4 grid offset; add facilities for a responder map (Stage 5).

## Data and credits

- Contains modified Copernicus Sentinel-1 and Sentinel-2 data (2022), processed in Google Earth Engine.
- UNOSAT (2022). *Satellite detected water extent in Sindh Province, Pakistan as of 31 August 2022*, FL20220808PAK,
  via the Humanitarian Data Exchange. Preliminary analysis, not yet field-validated.
- Bonafilia, D., Tellman, B., Anderson, T., Issenberg, E. (2020). *Sen1Floods11: a georeferenced dataset to train and
  test deep learning flood algorithms for Sentinel-1.* CVPR Workshops.
- Pekel, J.-F. et al. (2016). High-resolution mapping of global surface water and its long-term changes. *Nature*.
  (JRC Global Surface Water.) HydroSHEDS DEM.
- Code is MIT-licensed. Data in `data/` remains under UNOSAT's terms. Earth Engine is used under its non-commercial terms.
