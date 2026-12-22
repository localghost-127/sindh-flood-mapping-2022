# Flood maps that know when they're wrong

*Calibration and conformal prediction for a Sentinel-1 flood map of the 2022 Sindh floods.*

**Headline numbers**

| | |
|---|---|
| **0.900** | share of test pixels covered by the 90% prediction sets (95% interval 0.87–0.92): on target |
| **0.679** | share of test *water* pixels covered by the same sets: the average hides the class that matters |
| **64%** | test chips that individually reach 90% coverage when pixels are treated as independent |
| **0.018 → 0.013** | calibration error on the test split before and after temperature scaling |
| **48% vs 22%** | Sindh land marked "uncertain" in the Kirthar foothills (where the model raised false alarms) vs the Indus riverbed (where it was mostly right) |
| **68% vs 22%** | Sindh pixels marked "uncertain" where my map and UNOSAT disagree vs where they agree |

*Last two rows: chip-level 95% sets.*

## In short

My flood model gives each pixel a probability of water. I tested whether those probabilities mean what they say,
and wrapped the model in conformal prediction so every pixel gets a set of labels with a coverage guarantee:
"water", "dry", or "could be either". The guarantee held for the test data as a whole, but an average over all
pixels hid poor coverage of water, and the guarantee says nothing about any one event, so the six Pakistan chips
can't confirm or rule out a failure there. On the Sindh scene, how I set the guarantee decided where the map admits
doubt. One version put it where the model is known to fail; the other didn't.

## The question

A flood map that matches the expert reference with an IoU of 0.82 is still wrong somewhere, and a responder looking
at it can't tell where. Can the map say how sure it is, in a way that can be checked rather than taken on trust? And
where does that confidence stop being honest?

## What I did

- Took the three U-Nets from the previous stage (same recipe, three random seeds, Sentinel-1 VV + VH), reloaded them
  and checked they reproduce their earlier scores exactly.
- Measured **calibration** on the Sen1Floods11 test split, on Bolivia (an event the model never saw) and on the six
  Pakistan test chips: reliability curves, expected calibration error, Brier score and log loss. Then fitted
  **temperature scaling** on the validation split only, and compared it with averaging the three seeds.
- Built **conformal prediction sets** at 90% and 95% three ways: pooling all validation pixels; separately for water
  and dry pixels; and per chip. Neighbouring pixels are correlated, so pixels can't be treated as exchangeable, but
  whole chips, randomly split between validation and test, can.
- Put a **chip-level bootstrap interval** on every coverage number, because with 6 or 15 chips a single number can
  mislead.
- Ran the ensemble on the Sindh post-event radar image (30 Aug – 11 Sep 2022) and compared its uncertainty with
  three zones from earlier work and with UNOSAT's expert map.
- Wrote the coverage proof out by hand ([derivation](../notes/stage2d_derivation.md)) and put every headline number
  under a test, so the repository fails its checks if the text and the data disagree.

## What I found

![Reliability before and after temperature scaling](figures/stage2d_reliability.png)

1. **The probabilities are nearly honest on familiar data.** The model is slightly overconfident (temperature 1.17).
   Scaling brings test calibration error from 0.018 to 0.013. On the Pakistan chips it stays at 0.066, mostly because
   the model calls water dry. Temperature scaling can't fix a one-sided error.

![Coverage vs target](figures/stage2d_coverage.png)

2. **The guarantee holds for what it promises.** The 90% sets cover 0.900 of test pixels (0.87–0.92). But it is a
   promise about the average, and the average hides water: 0.679. Setting the threshold per class brings water to
   0.892 (0.82–0.94).
3. **Pixels aren't independent, and that matters.** Treating them as independent, only 64% of test chips reach 90%
   coverage on their own. Calibrating on whole chips gets 0.899 of chips there, at the price of bigger "uncertain"
   areas.
4. **Small groups can't be judged.** The Pakistan chips sit in the same pool as the calibration data, so this isn't a
   shift; it's a subgroup the guarantee never covered. Their water coverage is 0.630, but one chip holds 86% of the
   water and the interval runs from 0.45 to 0.95. On Bolivia, a truly new event, the pooled sets clearly fall short
   (0.812, interval 0.72–0.90); the per-class sets' 0.877 is too uncertain to call.

![Sindh uncertainty map](figures/stage2d_sindh_uncertainty.png)

5. **On Sindh, the choice of guarantee decides where the doubt goes.** Chip-level sets mark 26.7% of the land
   uncertain, and the doubt lands where earlier work found the model failing: 47.9% of the Kirthar foothills zone
   (false alarms on bare ground) against 21.9% of the Indus riverbed zone (mostly real water). They also mark 67.5% of
   the pixels where my map and UNOSAT disagree, against 21.8% where they agree. Per-class sets do the opposite: their
   water threshold is so lenient that nothing the model calls water is ever marked uncertain, and they mark
   disagreements less often than agreements (7.0% vs 9.6%).

## Limits

- The guarantee only covers new chips from the same pool of Sen1Floods11 events, and only on average across them:
  not any one event, not any one class (unless calibrated per class), and not Bolivia or Sindh.
- The validation chips that set the thresholds also chose each model's best training epoch, which can make coverage
  slightly optimistic. Test coverage was on target, so the effect looks small; a separate calibration set would
  remove it.
- Pakistan is six chips from one event; Sindh is one scene. UNOSAT is a reference, not ground truth, and it misses
  some riverbed water.
- Every set here is a band of predicted probability; conformal chooses where the band edges go. I couldn't separate
  flooded crops from other land, which needs a land-cover layer.
- Uncertainty shows where not to trust the map. It doesn't make the map better.

## What's next

The fix for Pakistan is still data: hand-labelled Pakistan chips. With enough of them I can keep a separate
calibration set and calibrate per event, so a guarantee can cover Sindh-like ground. Six chips can't support that
(the threshold would be infinite). After that, I'll test weighted conformal methods built for distribution shift.

*Code, data and notes: [github.com/localghost-127/sindh-flood-mapping-2022](https://github.com/localghost-127/sindh-flood-mapping-2022)
(`notes/stage2d.md`).*
