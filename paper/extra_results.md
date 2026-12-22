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
2. Run the three `post` checkpoints on each labelled chip's own Sentinel-1 image (`flood_labelling/` in Drive) and save the
   mean P(water) as `sindh_chip_probs.npz` with `chip_id` and `p` (float16). **This step has no script yet.**
3. `python paper/run_e1.py labels.json sindh_chip_probs.npz`, then `python paper/build.py`.
4. Add the E1 numbers to `paper/make_numbers.py`, and the figure `local_labels.pdf` and text to `main.tex`.

Splits keep blocks of 2 × 2 cells together, because the 93 chips cover only 68 distinct cells (20 cells were exported on two
or three dates). With n labelled chips the largest k is n − 10 − (largest block − 1). The largest block has 5 chips, so
k = 40 needs up to 54 labelled chips, and all 93 would allow k = 79.

Before any E1 number is quoted:

- Repeat it with larger blocks. 2 × 2 blocks keep the same ground out of both sides, but neighbours across a block edge can
  still be split. If coverage drops with larger blocks, report that.
- Give the number of blocks next to k (`cal_groups` in the output). Chips in one block are not independent, so the per-chip
  guarantee is only approximate for local chips.
- Don't quote a mean where `finite_share` is below 1: those splits include infinite thresholds, which cover everything. The
  figure leaves such points out; its caption must say so.
