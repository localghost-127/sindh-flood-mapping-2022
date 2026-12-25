# Extra results (E3–E5), for a longer version

**None of these has been run.** The brief puts E2–E5 after E1, and E1 needs hand-labelled Sindh chips. On 23 Dec 2026 none
of the 93 chips (`data/sindh_label_chips_index.csv`) had been labelled: the labeller's database was empty and no export was found.

| Experiment | Needs, beyond E1 |
|---|---|
| E2 miss control and joint caps | Per-pixel probabilities and labels (Drive, `flood_stage2d/`); leave-one-event-out calibration on the existing model. The network saw every event but Bolivia in training, so this tests calibration transfer only |
| E3 flooded area and people, with bounds | Sindh probabilities (Drive) and WorldPop 2020 on the same grid. No labels |
| E4 calibration by terrain | Slope or HAND and land cover for every Sen1Floods11 chip and for Sindh |
| E5 weighting for covariate shift | Per-chip features for Sen1Floods11 and Sindh; report the effective sample size of the weights |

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
