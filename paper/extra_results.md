# Extra results

What was run beyond the letter's main results, and what is still waiting. E1 waits for the hand labels.

| Experiment | State |
|---|---|
| E1 local labels | Code ready and dry-run; needs labelled Sindh chips (steps below) |
| Baselines at a matched undecided share | Done (`paper/run_extras.py`) |
| E2 missed water per chip | Done (`paper/run_extras.py`). Joint caps and leave-one-event-out are not done |
| E3 flooded area and people as ranges | Done (`paper/run_extras.py`) |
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

## Results

<!-- results: written by paper/make_numbers.py, do not edit -->

### Baselines

**Test split, 89 chips (83 with water).** 95% chip-bootstrap intervals in brackets.

| Target | Rule | Matched to | Undecided | Empty | Coverage | Water | Dry | Chips at target | Chips at target on water |
|---|---|---|---|---|---|---|---|---|---|
| 90% | threshold 0.5 |  | 0.0% | 0.0% | 0.955 [0.937, 0.969] | 0.812 [0.696, 0.898] | 0.975 [0.966, 0.983] | 85% [78%, 92%] | 28% [18%, 37%] |
| 90% | temperature (own cut-off) |  | 9.3% | 0.0% | 0.982 [0.974, 0.989] | 0.920 [0.868, 0.959] | 0.991 [0.986, 0.995] | 98% [94%, 100%] | 53% [42%, 64%] |
| 90% | pooled |  | 0.0% | 8.0% | 0.900 [0.872, 0.924] | 0.679 [0.525, 0.797] | 0.932 [0.914, 0.948] | 64% [54%, 74%] | 14% [7%, 23%] |
| 90% | per class |  | 0.0% | 4.6% | 0.899 [0.877, 0.918] | 0.892 [0.825, 0.942] | 0.900 [0.876, 0.921] | 60% [49%, 70%] | 41% [30%, 52%] |
| 90% | per chip |  | 1.5% | 0.0% | 0.962 [0.946, 0.974] | 0.835 [0.731, 0.912] | 0.980 [0.972, 0.986] | 90% [83%, 96%] | 29% [19%, 40%] |
| 90% | pooled, empty as undecided |  | 8.0% | 0.0% | 0.980 [0.971, 0.987] | 0.910 [0.853, 0.953] | 0.990 [0.985, 0.994] | 94% [89%, 99%] | 47% [36%, 58%] |
| 90% | per class, empty as undecided |  | 4.6% | 0.0% | 0.945 [0.932, 0.957] | 0.935 [0.892, 0.969] | 0.946 [0.931, 0.959] | 74% [65%, 83%] | 55% [45%, 66%] |
| 90% | temperature | per chip | 1.5% | 0.0% | 0.962 [0.946, 0.974] | 0.835 [0.731, 0.912] | 0.980 [0.972, 0.986] | 90% [83%, 96%] | 29% [19%, 40%] |
| 90% | spread | per chip | 1.5% | 0.0% | 0.960 [0.945, 0.972] | 0.838 [0.743, 0.909] | 0.977 [0.969, 0.984] | 89% [82%, 94%] | 29% [19%, 40%] |
| 90% | temperature | pooled, empty as undecided | 8.0% | 0.0% | 0.980 [0.971, 0.987] | 0.910 [0.853, 0.953] | 0.990 [0.985, 0.994] | 94% [89%, 99%] | 47% [36%, 58%] |
| 90% | spread | pooled, empty as undecided | 8.0% | 0.0% | 0.978 [0.969, 0.986] | 0.905 [0.847, 0.949] | 0.989 [0.983, 0.993] | 93% [88%, 98%] | 46% [35%, 57%] |
| 90% | temperature | per class, empty as undecided | 4.6% | 0.0% | 0.972 [0.961, 0.981] | 0.878 [0.802, 0.934] | 0.985 [0.979, 0.991] | 93% [88%, 98%] | 36% [27%, 47%] |
| 90% | spread | per class, empty as undecided | 4.6% | 0.0% | 0.970 [0.959, 0.980] | 0.876 [0.804, 0.930] | 0.984 [0.977, 0.989] | 93% [88%, 98%] | 33% [23%, 43%] |
| 95% | threshold 0.5 |  | 0.0% | 0.0% | 0.955 [0.937, 0.969] | 0.812 [0.696, 0.898] | 0.975 [0.966, 0.983] | 72% [62%, 81%] | 18% [10%, 28%] |
| 95% | temperature (own cut-off) |  | 15.1% | 0.0% | 0.989 [0.982, 0.994] | 0.947 [0.908, 0.976] | 0.995 [0.991, 0.997] | 96% [91%, 99%] | 51% [40%, 61%] |
| 95% | pooled |  | 0.0% | 1.4% | 0.947 [0.929, 0.963] | 0.791 [0.665, 0.884] | 0.970 [0.960, 0.978] | 70% [60%, 79%] | 17% [10%, 27%] |
| 95% | per class |  | 6.0% | 0.0% | 0.950 [0.937, 0.961] | 0.940 [0.898, 0.971] | 0.951 [0.937, 0.963] | 62% [52%, 72%] | 48% [37%, 59%] |
| 95% | per chip |  | 9.7% | 0.0% | 0.983 [0.975, 0.989] | 0.923 [0.873, 0.961] | 0.991 [0.987, 0.995] | 93% [88%, 98%] | 40% [29%, 51%] |
| 95% | pooled, empty as undecided |  | 1.4% | 0.0% | 0.961 [0.946, 0.974] | 0.833 [0.728, 0.911] | 0.979 [0.971, 0.986] | 76% [67%, 85%] | 22% [13%, 31%] |
| 95% | temperature | per class | 6.0% | 0.0% | 0.976 [0.965, 0.984] | 0.892 [0.826, 0.942] | 0.987 [0.982, 0.992] | 89% [82%, 94%] | 28% [18%, 37%] |
| 95% | spread | per class | 6.0% | 0.0% | 0.974 [0.963, 0.982] | 0.889 [0.823, 0.938] | 0.986 [0.980, 0.991] | 87% [80%, 93%] | 27% [17%, 36%] |
| 95% | temperature | per chip | 9.7% | 0.0% | 0.983 [0.975, 0.989] | 0.923 [0.873, 0.961] | 0.991 [0.987, 0.995] | 93% [88%, 98%] | 40% [29%, 51%] |
| 95% | spread | per chip | 9.7% | 0.0% | 0.981 [0.973, 0.988] | 0.917 [0.865, 0.957] | 0.990 [0.985, 0.994] | 92% [87%, 98%] | 35% [25%, 46%] |
| 95% | temperature | pooled, empty as undecided | 1.4% | 0.0% | 0.961 [0.946, 0.974] | 0.833 [0.728, 0.911] | 0.979 [0.971, 0.986] | 76% [67%, 85%] | 22% [13%, 31%] |
| 95% | spread | pooled, empty as undecided | 1.4% | 0.0% | 0.959 [0.944, 0.971] | 0.836 [0.739, 0.908] | 0.977 [0.968, 0.984] | 74% [64%, 83%] | 18% [10%, 28%] |

**Bolivia, 15 chips (all with water), one event.** 95% chip-bootstrap intervals in brackets.

| Target | Rule | Matched to | Undecided | Empty | Coverage | Water | Dry | Chips at target | Chips at target on water |
|---|---|---|---|---|---|---|---|---|---|
| 90% | threshold 0.5 |  | 0.0% | 0.0% | 0.915 [0.871, 0.953] | 0.712 [0.596, 0.808] | 0.953 [0.927, 0.972] | 73% [47%, 93%] | 27% [7%, 47%] |
| 90% | temperature (own cut-off) |  | 18.9% | 0.0% | 0.981 [0.971, 0.989] | 0.928 [0.841, 0.964] | 0.991 [0.987, 0.995] | 100% [100%, 100%] | 53% [27%, 80%] |
| 90% | pooled |  | 0.0% | 16.4% | 0.812 [0.715, 0.896] | 0.425 [0.308, 0.576] | 0.885 [0.823, 0.931] | 33% [13%, 60%] | 7% [0%, 20%] |
| 90% | per class |  | 0.0% | 6.6% | 0.847 [0.780, 0.903] | 0.877 [0.760, 0.936] | 0.842 [0.758, 0.904] | 33% [13%, 60%] | 40% [13%, 67%] |
| 90% | per chip |  | 3.7% | 0.0% | 0.933 [0.898, 0.965] | 0.755 [0.643, 0.838] | 0.967 [0.949, 0.980] | 73% [47%, 93%] | 27% [7%, 47%] |
| 90% | pooled, empty as undecided |  | 16.4% | 0.0% | 0.976 [0.964, 0.986] | 0.910 [0.812, 0.955] | 0.989 [0.983, 0.993] | 100% [100%, 100%] | 47% [20%, 73%] |
| 90% | per class, empty as undecided |  | 6.6% | 0.0% | 0.913 [0.871, 0.945] | 0.953 [0.883, 0.979] | 0.906 [0.854, 0.944] | 60% [33%, 87%] | 60% [33%, 87%] |
| 90% | temperature | per chip | 3.7% | 0.0% | 0.933 [0.898, 0.965] | 0.755 [0.643, 0.838] | 0.967 [0.949, 0.980] | 73% [47%, 93%] | 27% [7%, 47%] |
| 90% | spread | per chip | 3.7% | 0.0% | 0.935 [0.902, 0.963] | 0.783 [0.631, 0.873] | 0.963 [0.945, 0.978] | 73% [47%, 93%] | 27% [7%, 47%] |
| 90% | temperature | pooled, empty as undecided | 16.4% | 0.0% | 0.976 [0.964, 0.986] | 0.910 [0.812, 0.955] | 0.989 [0.983, 0.993] | 100% [100%, 100%] | 47% [20%, 73%] |
| 90% | spread | pooled, empty as undecided | 16.4% | 0.0% | 0.977 [0.965, 0.986] | 0.921 [0.808, 0.966] | 0.987 [0.981, 0.992] | 100% [100%, 100%] | 53% [27%, 80%] |
| 90% | temperature | per class, empty as undecided | 6.6% | 0.0% | 0.946 [0.918, 0.970] | 0.803 [0.678, 0.877] | 0.973 [0.959, 0.984] | 73% [47%, 93%] | 33% [13%, 60%] |
| 90% | spread | per class, empty as undecided | 6.6% | 0.0% | 0.947 [0.921, 0.968] | 0.827 [0.681, 0.907] | 0.969 [0.954, 0.981] | 80% [60%, 100%] | 33% [13%, 60%] |
| 95% | threshold 0.5 |  | 0.0% | 0.0% | 0.915 [0.871, 0.953] | 0.712 [0.596, 0.808] | 0.953 [0.927, 0.972] | 33% [13%, 60%] | 13% [0%, 33%] |
| 95% | temperature (own cut-off) |  | 28.6% | 0.0% | 0.992 [0.986, 0.995] | 0.968 [0.910, 0.989] | 0.996 [0.994, 0.998] | 100% [100%, 100%] | 60% [33%, 87%] |
| 95% | pooled |  | 0.0% | 3.4% | 0.898 [0.845, 0.944] | 0.664 [0.536, 0.776] | 0.942 [0.909, 0.966] | 33% [13%, 60%] | 13% [0%, 33%] |
| 95% | per class |  | 8.5% | 0.0% | 0.920 [0.880, 0.950] | 0.959 [0.894, 0.983] | 0.912 [0.864, 0.948] | 33% [13%, 60%] | 60% [33%, 87%] |
| 95% | per chip |  | 19.7% | 0.0% | 0.982 [0.973, 0.990] | 0.933 [0.849, 0.967] | 0.992 [0.988, 0.995] | 93% [80%, 100%] | 33% [13%, 60%] |
| 95% | pooled, empty as undecided |  | 3.4% | 0.0% | 0.932 [0.895, 0.964] | 0.751 [0.639, 0.835] | 0.966 [0.947, 0.980] | 47% [20%, 73%] | 20% [0%, 40%] |
| 95% | temperature | per class | 8.5% | 0.0% | 0.954 [0.930, 0.974] | 0.832 [0.704, 0.904] | 0.976 [0.965, 0.986] | 67% [40%, 87%] | 27% [7%, 47%] |
| 95% | spread | per class | 8.5% | 0.0% | 0.953 [0.931, 0.972] | 0.849 [0.707, 0.921] | 0.973 [0.959, 0.984] | 53% [27%, 80%] | 13% [0%, 33%] |
| 95% | temperature | per chip | 19.7% | 0.0% | 0.982 [0.973, 0.990] | 0.933 [0.849, 0.967] | 0.992 [0.988, 0.995] | 93% [80%, 100%] | 33% [13%, 60%] |
| 95% | spread | per chip | 19.7% | 0.0% | 0.983 [0.974, 0.989] | 0.942 [0.844, 0.979] | 0.991 [0.986, 0.994] | 93% [80%, 100%] | 47% [20%, 73%] |
| 95% | temperature | pooled, empty as undecided | 3.4% | 0.0% | 0.932 [0.895, 0.964] | 0.751 [0.639, 0.835] | 0.966 [0.947, 0.980] | 47% [20%, 73%] | 20% [0%, 40%] |
| 95% | spread | pooled, empty as undecided | 3.4% | 0.0% | 0.933 [0.899, 0.962] | 0.777 [0.624, 0.868] | 0.962 [0.944, 0.977] | 47% [20%, 73%] | 13% [0%, 33%] |

Differences in coverage at the same undecided share, conformal minus baseline, on the same chips:

| Split | Conformal version | Baseline | Water | Dry |
|---|---|---|---|---|
| Test | pooled, 90% | threshold 0.5 | −0.133 [−0.199, −0.086] | −0.043 [−0.054, −0.033] |
| Test | per class, 90% | threshold 0.5 | 0.080 [0.041, 0.134] | −0.076 [−0.093, −0.059] |
| Test | per class, 95% | temperature | 0.048 [0.025, 0.079] | −0.036 [−0.046, −0.028] |
| Test | per class, 95% | spread | 0.051 [0.029, 0.082] | −0.035 [−0.045, −0.026] |
| Test | per chip, 90% | spread | −0.003 [−0.020, 0.009] | 0.003 [0.002, 0.004] |
| Test | per chip, 95% | spread | 0.006 [0.003, 0.009] | 0.001 [0.000, 0.002] |
| Bolivia | pooled, 90% | threshold 0.5 | −0.287 [−0.318, −0.208] | −0.068 [−0.108, −0.039] |
| Bolivia | per class, 90% | threshold 0.5 | 0.165 [0.087, 0.212] | −0.111 [−0.174, −0.066] |
| Bolivia | per class, 95% | temperature | 0.127 [0.075, 0.203] | −0.064 [−0.104, −0.036] |
| Bolivia | per class, 95% | spread | 0.111 [0.059, 0.195] | −0.061 [−0.101, −0.033] |
| Bolivia | per chip, 90% | spread | −0.028 [−0.076, 0.019] | 0.003 [−0.000, 0.007] |
| Bolivia | per chip, 95% | spread | −0.010 [−0.021, 0.014] | 0.001 [0.000, 0.002] |

What this says:

- **Nobody undecided:** the plain threshold beats pooled conformal. It covers 0.812 of test water against 0.679, because pooled calibration at 90% aims below the accuracy the model already has (0.955) and gives 8.0% of pixels an empty set.
- **Per chip equals temperature scaling** at a matched share, as stated in advance. Spread is about as good.
- **Empty sets change that comparison.** Counted as undecided instead of missed, pooled sets cover 0.910 of test water, and are then the same sets as temperature scaling at that share.
- **Per class is different and costs more than it gains in pixels.** Against temperature scaling at the same undecided share (95% target) it loses 5.4 dry pixels for each water pixel gained on the test split and 2.7 on Bolivia. Coverage of all pixels changes by −0.026 [−0.034, −0.019] and −0.034 [−0.057, −0.015]. That can be worth it when missed water is the worse error.
- So the conformal step does not find doubtful pixels better. It ties the cut-off to a coverage target, with a guarantee where one applies. Temperature scaling has a cut-off of its own, with no guarantee; here it is more cautious (more undecided, more water covered).

### Missed water per chip

"Area" is the area where water is in the set, divided by the labelled water area.

| Split | Target | Rule | Calibration chips | Water if P ≥ | Mean missed share | Chips over target | Area ratio | Mean missed, chips with ≥ 5,000 water px |
|---|---|---|---|---|---|---|---|---|
| Test | 10% | threshold 0.5 |  | 0.500 | 0.398 [0.326, 0.468] | 60 of 83, 72% [63%, 82%] | 0.99 [0.86, 1.10] | 0.264 [0.195, 0.339] (n = 45) |
| Test | 10% | pooled |  | 0.907 | 0.582 [0.505, 0.652] | 71 of 83, 86% [77%, 93%] | 0.75 [0.59, 0.87] | 0.449 [0.354, 0.545] (n = 45) |
| Test | 10% | per class |  | 0.150 | 0.280 [0.215, 0.348] | 49 of 83, 59% [48%, 70%] | 1.27 [1.15, 1.43] | 0.151 [0.104, 0.205] (n = 45) |
| Test | 10% | per chip |  | 0.377 | 0.363 [0.292, 0.432] | 59 of 83, 71% [60%, 81%] | 1.05 [0.93, 1.16] | 0.231 [0.168, 0.301] (n = 45) |
| Test | 10% | risk control | 77 | 0.006 | 0.078 [0.046, 0.115] | 17 of 83, 20% [12%, 29%] | 3.24 [2.58, 4.40] | 0.017 [0.007, 0.028] (n = 45) |
| Test | 10% | risk control, dry chips count as zero loss | 86 | 0.007 | 0.090 [0.054, 0.131] | 18 of 83, 22% [13%, 31%] | 3.02 [2.43, 4.07] | 0.021 [0.009, 0.034] (n = 45) |
| Test | 10% | risk control, calibrated on chips with ≥ 5,000 water px | 47 | 0.028 | 0.171 [0.117, 0.229] | 31 of 83, 37% [28%, 48%] | 1.88 [1.62, 2.33] | 0.059 [0.033, 0.090] (n = 45) |
| Test | 5% | threshold 0.5 |  | 0.500 | 0.398 [0.326, 0.468] | 68 of 83, 82% [72%, 90%] | 0.99 [0.86, 1.10] | 0.264 [0.195, 0.339] (n = 45) |
| Test | 5% | pooled |  | 0.614 | 0.433 [0.358, 0.503] | 69 of 83, 83% [73%, 90%] | 0.94 [0.80, 1.05] | 0.296 [0.221, 0.375] (n = 45) |
| Test | 5% | per class |  | 0.039 | 0.194 [0.137, 0.255] | 43 of 83, 52% [41%, 63%] | 1.70 [1.49, 2.05] | 0.074 [0.044, 0.109] (n = 45) |
| Test | 5% | per chip |  | 0.066 | 0.229 [0.167, 0.293] | 50 of 83, 60% [49%, 71%] | 1.49 [1.34, 1.74] | 0.101 [0.065, 0.143] (n = 45) |
| Test | 5% | risk control | 77 | 0.003 | 0.034 [0.017, 0.054] | 14 of 83, 17% [10%, 25%] | 4.61 [3.55, 6.56] | 0.004 [0.002, 0.008] (n = 45) |
| Test | 5% | risk control, dry chips count as zero loss | 86 | 0.003 | 0.037 [0.019, 0.058] | 14 of 83, 17% [10%, 25%] | 4.49 [3.46, 6.37] | 0.005 [0.002, 0.009] (n = 45) |
| Test | 5% | risk control, calibrated on chips with ≥ 5,000 water px | 47 | 0.007 | 0.087 [0.051, 0.127] | 23 of 83, 28% [18%, 37%] | 3.09 [2.48, 4.17] | 0.019 [0.009, 0.032] (n = 45) |
| Bolivia | 10% | threshold 0.5 |  | 0.500 | 0.454 [0.275, 0.641] | 11 of 15, 73% [53%, 93%] | 0.96 [0.83, 1.29] | 0.288 [0.144, 0.459] (n = 11) |
| Bolivia | 10% | pooled |  | 0.907 | 0.655 [0.491, 0.815] | 14 of 15, 93% [80%, 100%] | 0.49 [0.37, 0.69] | 0.532 [0.362, 0.708] (n = 11) |
| Bolivia | 10% | per class |  | 0.150 | 0.323 [0.160, 0.505] | 9 of 15, 60% [33%, 87%] | 1.38 [1.19, 1.89] | 0.149 [0.062, 0.260] (n = 11) |
| Bolivia | 10% | per chip |  | 0.377 | 0.416 [0.243, 0.601] | 11 of 15, 73% [53%, 93%] | 1.07 [0.92, 1.46] | 0.250 [0.120, 0.404] (n = 11) |
| Bolivia | 10% | risk control | 77 | 0.006 | 0.137 [0.008, 0.312] | 3 of 15, 20% [0%, 40%] | 3.23 [2.19, 6.45] | 0.007 [0.001, 0.017] (n = 11) |
| Bolivia | 10% | risk control, dry chips count as zero loss | 86 | 0.007 | 0.143 [0.011, 0.315] | 3 of 15, 20% [0%, 40%] | 3.06 [2.11, 5.99] | 0.009 [0.001, 0.023] (n = 11) |
| Bolivia | 10% | risk control, calibrated on chips with ≥ 5,000 water px | 47 | 0.028 | 0.209 [0.053, 0.394] | 6 of 15, 40% [13%, 67%] | 2.05 [1.59, 3.29] | 0.043 [0.009, 0.093] (n = 11) |
| Bolivia | 5% | threshold 0.5 |  | 0.500 | 0.454 [0.275, 0.641] | 13 of 15, 87% [67%, 100%] | 0.96 [0.83, 1.29] | 0.288 [0.144, 0.459] (n = 11) |
| Bolivia | 5% | pooled |  | 0.614 | 0.502 [0.312, 0.703] | 13 of 15, 87% [67%, 100%] | 0.85 [0.73, 1.10] | 0.326 [0.169, 0.511] (n = 11) |
| Bolivia | 5% | per class |  | 0.039 | 0.229 [0.072, 0.415] | 6 of 15, 40% [13%, 67%] | 1.86 [1.48, 2.84] | 0.057 [0.016, 0.118] (n = 11) |
| Bolivia | 5% | per chip |  | 0.066 | 0.263 [0.104, 0.447] | 10 of 15, 67% [40%, 87%] | 1.64 [1.36, 2.38] | 0.088 [0.032, 0.165] (n = 11) |
| Bolivia | 5% | risk control | 77 | 0.003 | 0.043 [0.000, 0.124] | 1 of 15, 7% [0%, 20%] | 4.34 [2.75, 9.71] | 0.001 [0.000, 0.002] (n = 11) |
| Bolivia | 5% | risk control, dry chips count as zero loss | 86 | 0.003 | 0.056 [0.000, 0.165] | 1 of 15, 7% [0%, 20%] | 4.25 [2.70, 9.39] | 0.001 [0.000, 0.002] (n = 11) |
| Bolivia | 5% | risk control, calibrated on chips with ≥ 5,000 water px | 47 | 0.007 | 0.141 [0.010, 0.314] | 4 of 15, 27% [7%, 47%] | 3.11 [2.13, 6.12] | 0.008 [0.001, 0.021] (n = 11) |

What this says:

- **The test average is below the target, single chips are not all.** Mean missed share 0.078 [0.046, 0.115] at a 10% target; the interval reaches past the target. 17 of 83 chips, 20% [12%, 29%], still miss more than 10% of their water.
- **Chips with little water drive both.** 14 of those 17 chips have fewer than 5,000 water pixels. Among the 45 chips with more, the mean is 0.017 [0.007, 0.028] and 3 exceed the target. The loss gives a small pond the weight of a large flood, and the very low cut-off pays for that.
- **The rules sit on one trade-off.** For water, every row is a cut-off on the same probability. Risk control misses less because it flags more, not because it ranks pixels better.
- **The price is area.** Water is in the set on 40% of the pixels, against 13% labelled water: 3.24 times the labelled area.
- **Bolivia** (15 chips, no guarantee): 0.137 [0.008, 0.312]. Too few chips to say whether the target is held.
- Leaving dry chips out or giving them zero loss changes little here, because most calibration chips contain water.
- The last column and the split by water pixels were added after seeing the results, so that the variant calibrated on large-water chips is also judged on such chips. They are not part of the rules fixed in advance.

**What is and is not new.** Nisfer et al. (arXiv:2611.33235, read in full) already use conformal risk control with a 512 × 512 chip as the unit and the missed share of each chip's water as the loss, averaged over chips. **So the method is not new.** They report predicted area too. Not in their paper: how many single chips still exceed the target, and the comparison with pooled, per-class and per-chip coverage calibration on one model. Ours also differs in keeping only chips with water. It is a weaker test in one way: they hold out whole events, while our test chips come from the training events and only Bolivia is new.

### Area and people as ranges, Sindh box

**Sums over sets, not a 90% or 95% interval for the area or the people.**

| Sets | Target | Lower km² | Upper km² | Lower people | Upper people | Empty sets, km² |
|---|---|---|---|---|---|---|
| threshold 0.5 |  | 2,732 | 2,732 | 1.01 million | 1.01 million | 0 |
| per class | 90% | 3,183 | 3,183 | 1.25 million | 1.25 million | 348 |
| per class | 95% | 3,136 | 3,581 | 1.22 million | 1.51 million | 0 |
| per chip | 90% | 2,615 | 2,857 | 0.94 million | 1.07 million | 0 |
| per chip | 95% | 2,192 | 3,409 | 0.71 million | 1.39 million | 0 |

Mapped land: 4,559 km² with 2.07 million people (WorldPop 2020, a model of where people live, not a count of who was there).

- The two ranges disagree. Per class (95%) gives 3,136–3,581 km², and the plain threshold's 2,732 km² is *below* it. Per chip (95%) gives 2,192–3,409 km². This is why neither may be read as an interval for the truth.
- At 90%, per-class sets are never undecided here, so lower equals upper. That is not certainty: the empty sets hold the doubt.
- "People" means people whose home cell is under that set, not people affected or displaced. Radar misses water under roofs and trees.
- The thresholds come from Sen1Floods11. Nothing here has been checked against Sindh labels.

<!-- end of generated results -->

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
| 4 × 4 cells (repeat) | 14, 11 chips, k = 73 | 14, 9 chips, k = 37 |

So **55 chips are enough for k = 40** with the main blocks, and the repeat then stops at k = 37. But the
labeller sorts by date: the first 55 chips are 23, 23 and 9 from the first three radar dates and none from 5 October. To say
anything about all four dates, label some chips from each, or all 93.

Before any E1 number is quoted:

- Compare the two block sizes. 2 × 2 blocks keep the same ground out of both sides, but neighbours across a block edge can
  still be split. If coverage is lower with 4 × 4 blocks, report that.
- Give the number of blocks next to k (`cal_groups` in the output). Chips in one block are not independent, so the per-chip
  guarantee is only approximate for local chips.
- Results with `finite_share` below 1 are blank in `e1_summary.csv`: those splits include infinite thresholds, which cover
  everything. The figure leaves such points out; its caption must say so.
- About 2,000 pixels in 7 chips have no radar. They have no prediction and are left out.
