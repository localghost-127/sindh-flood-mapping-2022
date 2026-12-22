# Flood maps that know when they're wrong

*Calibration and conformal prediction for a Sentinel-1 flood map of the 2022 Sindh floods.*

**Headline numbers**

| | |
|---|---|
| **0.900** | share of test pixels covered by the 90% prediction sets: the guarantee, met |
| **0.630** | share of Pakistan water pixels covered by the same kind of 90% sets: the guarantee, broken |
| **64%** | test chips that individually reach 90% coverage when pixels are treated as independent |
| **0.018 → 0.013** | calibration error on the test split before and after temperature scaling |
| **63.6% vs 12.8%** | Sindh pixels marked "uncertain" where my map and UNOSAT disagree on water vs where they agree (chip-level 95% sets) |

## In short

My flood model gives each pixel a probability of water. I tested whether those probabilities mean what they say,
and wrapped the model in conformal prediction so every pixel gets a set of labels with a coverage guarantee:
"water", "dry", or "could be either". The guarantee held on data like the training data, and broke where I most needed
it: on Pakistan, and specifically on water. How I set the guarantee also changed where the map admits doubt.

## The question

A flood map that matches the expert reference with an IoU of 0.82 is still wrong somewhere, and a responder looking at it can't tell where.
Can the map say how sure it is, in a way that can be checked rather than taken on trust? And where does that
confidence stop being honest?

## What I did

- Took the three U-Nets from the previous stage (same recipe, three random seeds, Sentinel-1 VV + VH), reloaded them
  and checked they reproduce their earlier scores exactly.
- Measured **calibration** on the Sen1Floods11 test split, on Bolivia (an event the model never saw) and on the six
  Pakistan chips: reliability curves, expected calibration error, Brier score and log loss. Then fitted
  **temperature scaling** on the validation split only, and compared it with averaging the three seeds.
- Built **conformal prediction sets** at 90% and 95% three ways: pooling all validation pixels; separately for water
  and dry pixels (Mondrian); and per chip, because neighbouring pixels are correlated, so pixels can't be treated as
  independent draws, but whole chips can.
- Ran the ensemble on the Sindh post-event radar image (30 Aug – 11 Sep 2022) and compared its uncertainty with the
  places it disagrees with UNOSAT's map and with classic change detection.
- Wrote the coverage proof out by hand ([derivation](../notes/stage2d_derivation.md)) and put every headline number
  under a test, so the repository fails its checks if the text and the data disagree.

## What I found

![Reliability before and after temperature scaling](figures/stage2d_reliability.png)

1. **The probabilities are nearly honest on familiar data.** The model is slightly overconfident (temperature 1.17).
   Scaling brings test calibration error from 0.018 to 0.013. On the Pakistan chips it stays at 0.066, and the error
   runs one way: the model says "probably dry" about pixels that are water. Temperature scaling can't fix a one-sided
   error.

![Coverage vs target](figures/stage2d_coverage.png)

2. **The guarantee holds where its assumption holds.** The 90% sets cover 0.900 of test pixels. But the average hides
   the class I care about: only 0.679 of water pixels. Setting the threshold per class brings water to 0.892.
3. **Pixels aren't independent, and that matters.** Treating them as independent, only 64% of test chips reach 90%
   coverage on their own. Calibrating on whole chips gets 0.899 of chips there, at the price of bigger "uncertain"
   areas.
4. **Under distribution shift it breaks, on water first.** The per-class 90% sets cover 0.877 of Bolivia's water and
   0.630 of Pakistan's.

![Sindh uncertainty map](figures/stage2d_sindh_uncertainty.png)

5. **On Sindh, the choice of guarantee decides where the doubt goes.** The per-class version marks 9.8% of the land
   uncertain, and none of the pixels where my map and UNOSAT disagree. The chip-level version marks 26.7% uncertain,
   including 63.6% of those disagreements against 12.8% where they agree, and 56.6% of the pixels where only the U-Net, not change
   detection, sees water (the riverbed and foothills zones from Stage 2).

## Limits

- The guarantee only applies to data exchangeable with the calibration chips: the Sen1Floods11 test split.
  Bolivia, Pakistan and Sindh results are measurements, not guarantees.
- Pakistan is six chips from one event; Sindh is one scene. UNOSAT is a reference, not ground truth, and it misses
  some riverbed water.
- I couldn't separate flooded crops: that needs a land-cover layer.
- Uncertainty shows where not to trust the map. It doesn't make the map better.

## What's next

The fix for Pakistan is still data: hand-labelled Pakistan chips. With those I can calibrate the conformal sets on
Sindh-like ground, so the guarantee covers the place the map is for, and then test weighted conformal methods built
for distribution shift.

*Code, data and notes: [github.com/localghost-127/sindh-flood-mapping-2022](https://github.com/localghost-127/sindh-flood-mapping-2022)
(`notes/stage2d.md`).*
