# Related work notes

Two lines per paper: what it does, how ours differs. Every DOI or arXiv ID was resolved on 23 Dec 2026 through
Crossref or the arXiv API, and the title and authors matched. "Read" says how much of the paper these notes rest on.

## Flood mapping

**Nisfer et al. 2026**, arXiv 2611.33235 (v2, 13 Dec 2026). *Read: full text. The closest work.*
- Does: conformal risk control on the missed-water rate, one probability threshold, leave-one-event-out over ten
  Sen1Floods11 events, then recalibrates that threshold on 10, 20 or 50 local groups. Most splits meet the 10% target
  only by choosing a zero threshold, which maps every valid pixel as water.
- The details that matter for our missed-water experiment: the unit is a 512 × 512 chip, the loss is the share of the chip's
  water that is missed, averaged over chips; chips without water count as zero loss; the target is 10%. They report the
  predicted area next to the risk.
- Ours differs: our main subject is **coverage of prediction sets** (water, dry, both), not one error rate of a binary map; we
  compare **three calibration units** on the same model and measure the within-chip dependence; our new event is meant
  to be Sindh 2022 with its own hand labels, outside Sen1Floods11. They already treat the chip as the unit and already
  study local recalibration, so **neither of those is new in our paper**.

- Our missed-water experiment uses **their loss and their unit, so it is not a new method**. What we add is how many single
  chips still exceed the target, and the comparison with the three coverage calibrations on one model. We leave out chips
  without water. Our test is weaker in one way: the test chips come from the training events.

Points to be careful about:
- They report that a budget of 5 is infeasible under their rule. Our per-chip method has the same limit: at a 90%
  target it needs at least 9 chips. Per-class and pooled thresholds exist at k = 5, but without a chip-level guarantee.
- Their held-out events include Pakistan (28 chips), not Sindh 2022.
- They retrain per fold, so no target event is in training. Our test events are also in training; only Bolivia is not. The draft says so in its Data section.

**Li, Matgen, Chini 2026**, IEEE TGRS 64, doi 10.1109/TGRS.2026.3661208. *Read: abstract only.*
- Does: a density-aware network flags out-of-distribution inputs and abstains; conformal risk control at a level
  (alpha, delta) builds set-valued predictions for the rest, on several SAR flood scenes.
- Ours differs: no new network and no abstention. We take a standard U-Net and ask what its coverage number hides by
  class and by chip.

**Konidakis et al. 2025**, IGARSS, doi 10.1109/IGARSS55030.2025.11242848. *Read: abstract only.*
- Does: compares inductive conformal prediction with cross-validation conformal (CV+) for a bitemporal Sentinel-2 U-Net,
  and finds CV+ better when calibration data are scarce.
- Ours differs: radar instead of optical, and the question is the calibration unit (pixel, class, chip) and transfer to
  a new event, not how to split the data.

**Bonafilia et al. 2020**, Sen1Floods11, CVPRW, doi 10.1109/CVPRW50498.2020.00113. *Read: abstract; data used here.*
- Does: publishes the hand-labelled Sentinel-1 chips and the train, validation, test and Bolivia splits.
- Ours differs: we use the data and splits as published, with validation as the calibration set.

## Conformal methods

**Angelopoulos & Bates 2023**, gentle introduction, doi 10.1561/2200000101 (arXiv 2107.07511). *Read: abstract.*
- Does: tutorial on split conformal prediction and its extensions.
- Ours: the pooled variant is this recipe with pixels as the units.

**Vovk 2013**, doi 10.1007/s10994-013-5355-6 (arXiv 1209.2673), and **Vovk, Gammerman, Shafer 2022**, book, doi
10.1007/978-3-031-06649-8. *Read: abstract (2013); title only (book).*
- Does: conditional validity, including label-conditional (Mondrian) predictors.
- Ours: the per-class variant is this method with water and dry as the categories.

**Dunn, Wasserman, Ramdas 2023**, doi 10.1080/01621459.2022.2060112 (arXiv 1809.07441). *Read: abstract. Added by me: not in
the brief.*
- Does: conformal sets for two-layer data, where groups are exchangeable but observations across groups are not.
- Ours: chips are the groups. We guarantee a share of a chip's pixels, not one new pixel from a new group.

**Angelopoulos et al. 2022**, conformal risk control, arXiv 2208.02814. *Read: abstract.*
- Does: extends conformal prediction from coverage to the expected value of any monotone loss.
- Ours: cited as the tool behind Li et al. and Nisfer et al. We use it for missed water per chip (E2).

**Angelopoulos et al. 2025**, Learn then Test, doi 10.1214/24-AOAS1998 (arXiv 2110.01052). *Read: abstract.*
- Does: controls several risks at once by treating threshold choice as multiple testing.
- Ours: cited for context. It would be needed for E2's joint cap on misses and false alarms.

**Tibshirani et al. 2019**, arXiv 1904.06019. *Read: abstract.*
- Does: weights calibration scores by a density ratio to keep coverage under covariate shift.
- Ours: cited for context. It assumes the label given the image behaves the same in both places, which is doubtful for
  Sindh (bare, saline flats look like water in radar). Our experiment with it (E5) has not been run.

## Baselines

**Guo et al. 2017**, On calibration of modern neural networks, arXiv 1706.04599. *Read: abstract. Resolved on 25 Dec 2026.*
- Does: shows that modern networks are often overconfident and that one temperature fitted on validation data mostly fixes it.
- Ours: a baseline. It keeps the order of the pixels, so at a matched undecided share it equals the per-chip sets.

**Lakshminarayanan et al. 2017**, deep ensembles, arXiv 1612.01474. *Read: abstract. Resolved on 25 Dec 2026.*
- Does: trains several networks from different seeds and uses their average and disagreement as uncertainty.
- Ours: a baseline, with the spread of three seeds.
