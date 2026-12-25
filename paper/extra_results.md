# Extra results

What was run beyond the letter's main results, and what is still waiting. E1 waits for the hand labels.

| Experiment | State |
|---|---|
| E1 local labels | Code ready and dry-run; needs labelled Sindh chips (steps below) |
| Baselines at a matched undecided share | Rules below; run by `paper/run_extras.py` |
| E2 missed water per chip | Rules below; run by `paper/run_extras.py`. Joint caps and leave-one-event-out are not done |
| E3 flooded area and people as ranges | Rules below; run by `paper/run_extras.py` |
| E4 calibration by terrain | Not run. Needs slope or HAND and land cover for every Sen1Floods11 chip and for Sindh |
| E5 weighting for covariate shift | Not run. Needs per-chip features for Sen1Floods11 and Sindh; report the effective sample size of the weights |

## Rules fixed before looking at the results

Written on 25 Dec 2026 before any of the three was run. The Stage 2d results on the same chips (Table I of the paper) were
already known, so these are not blind choices about the data, only about the new comparisons.

**Baselines.** Test split and Bolivia, same ensemble, labelled pixels only.

- *Threshold*: water where P(water) > 0.5. Never undecided.
- *Temperature scaling*: the Stage 2d temperature, fitted on validation. A pixel is undecided if its more likely label has a
  scaled probability below the target (0.90 or 0.95).
- *Spread*: the standard deviation of P(water) across the three seeds. The pixels with the largest spread are undecided.
- **Matching.** "Undecided" means both labels in the set, as in the paper. For each conformal version, on each split, the same
  number of pixels is made undecided by temperature scaling (lowest scaled probability of the more likely label) and by
  spread (largest). This uses the pixels of that split but not their labels. All other pixels get the more likely label.
- Known in advance: temperature scaling does not change the order of the pixels, so at a matched share it gives **exactly the
  same sets as per-chip conformal**, whose band is symmetric about 0.5. That row can't favour either; it is a fact about the
  methods, not a result.
- Some conformal versions leave pixels with an *empty* set and none undecided. They are compared with the plain threshold, with
  the empty share shown. As a second reading, empty sets are also counted as undecided (`_filled`) and matched again.
- Reported: coverage of all, water and dry pixels; share of chips, and of chips with water on their water, reaching the
  target; 95% chip-bootstrap intervals, and paired differences on the same chips.

**Missed water per chip.** Conformal risk control, calibrated on the validation chips, tested on the test split and Bolivia.

- Unit: the chip. Loss: the share of the chip's labelled water pixels whose set does not contain water. Targets 10% and 5%.
- **Chips without water** have no such loss. Main version: they are left out of calibration *and* evaluation, so the
  statement is about a new chip *that contains water*. "Contains water" means at least one labelled water pixel.
- Two variants, reported whatever they show: chips without water kept with a loss of zero (the choice of Nisfer et al.), which
  weakens the statement because dry chips dilute the average; and calibration only on chips with at least 5,000 water pixels.
- Reported: the mean loss over chips with water; how many single chips exceed the target; and the area where water is in the
  set, next to the labelled water area. The same for the water thresholds of the paper's three calibrations and for 0.5.

**Area and people as ranges.** Sindh box, 30 August to 11 September 2022, per-class and per-chip sets at 90% and 95%.

- Lower: pixels whose set is {water}. Upper: {water} plus undecided. Permanent water and slopes of 5° or more are excluded, as
  in Stage 2d. Empty sets are in neither; their area is given.
- People: WorldPop 2020, 100 m, unconstrained (`pak_ppp_2020`), the kind of product used in Stage 4. Each 10 m pixel gets its
  cell's people times pixel area over cell area.
- **These are sums over sets, not a 90% or 95% interval for the area or the people.** Coverage of pixels does not carry over to
  a total: errors within a chip go the same way and don't cancel.

## To run E1 once chips are labelled

1. In the labeller, **Export labels**.
2. Get `sindh_chip_probs.npz` from Drive (`flood_paper/`). `paper/predict_sindh_chips.py` writes it in Colab: the mean P(water)
   of the three `post` checkpoints on each chip's own Sentinel-1 image. **Don't open or plot it before labelling is finished.**
3. `python paper/run_e1.py labels.json sindh_chip_probs.npz` (about two minutes for 93 chips), then `python paper/build.py`.
4. Add the E1 numbers to `paper/make_numbers.py`, and the figure `local_labels.pdf` and text to `main.tex`.

`run_e1.py` ran end to end on 25 Dec 2026 on invented labels and probabilities at the real chip positions, once for all 93
chips and once for the first 55 in the labelling order. The outputs were deleted; `tests/test_e1_inputs.py` repeats a small
version. No real label or prediction was used.

Splits keep blocks of cells together, because the 93 chips cover only 68 distinct cells (20 cells were exported on two or
three dates). With n labelled chips the largest k is n − 10 − (largest block − 1). Everything is run with two block sizes:

| Blocks | All 93 chips: blocks, largest, largest k | First 55 in the labelling order |
|---|---|---|
| 2 × 2 cells (main result) | 41, 5 chips, k = 79 | 31, 4 chips, k = 42 |
| 4 × 4 cells (repeat) | 14, 11 chips, k = 73 | 13, 9 chips, k = 37 |

So **55 chips are enough for k = 40** with the main blocks, and the repeat then stops at k = 37.

Before any E1 number is quoted:

- Compare the two block sizes. 2 × 2 blocks keep the same ground out of both sides, but neighbours across a block edge can
  still be split. If coverage is lower with 4 × 4 blocks, report that.
- Give the number of blocks next to k (`cal_groups` in the output). Chips in one block are not independent, so the per-chip
  guarantee is only approximate for local chips.
- Results with `finite_share` below 1 are blank in `e1_summary.csv`: those splits include infinite thresholds, which cover
  everything. The figure leaves such points out; its caption must say so.
- About 2,000 pixels in 7 chips have no radar. They have no prediction and are left out.
