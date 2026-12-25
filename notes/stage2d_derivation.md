# Stage 2d — why split conformal prediction covers what it claims

This is the guarantee behind the `{water}` / `{dry}` / `{water, dry}` sets in `src/floodmap/uncertainty.py`. Every
step is written out; the plain-language version of each line is next to it.

## 1. Setup

- We have a trained model. It is **fixed**: nothing below retrains it.
- A **score** function measures how badly the model fits a labelled example (x, y):

  s(x, y) = 1 − p̂(y | x)

  where p̂(y | x) is the model's probability for the true label y. For a water pixel with P(water) = 0.9, the score
  is 0.1 (good fit); for a dry pixel with P(water) = 0.9, it is 0.9 (bad fit).
  *Plain language: a score is "how surprised the model is by the truth".*
- **Calibration set**: n labelled examples (X₁, Y₁), …, (Xₙ, Yₙ), not used for training *or for choosing the model*.
  Their scores are S₁, …, Sₙ, with Sᵢ = s(Xᵢ, Yᵢ). (In Stage 2d this holds only approximately: the validation
  chips also picked each seed's best epoch. See section 8.)
- **New example**: (Xₙ₊₁, Yₙ₊₁). We see Xₙ₊₁ but not Yₙ₊₁. Its score Sₙ₊₁ = s(Xₙ₊₁, Yₙ₊₁) is unknown to us
  because it depends on the true label.
- Miscoverage level α (0.10 for 90% coverage, 0.05 for 95%).

## 2. The recipe

1. Sort the calibration scores: S₍₁₎ ≤ S₍₂₎ ≤ … ≤ S₍ₙ₎.
2. Let k = ⌈(n + 1)(1 − α)⌉ and q̂ = S₍ₖ₎, the k-th smallest score. (If k > n, set q̂ = ∞: the set is everything.)
3. For the new example, keep every label whose score would be at most q̂:

   C(Xₙ₊₁) = { y : s(Xₙ₊₁, y) ≤ q̂ }.

*Plain language: find the score that (roughly) 90% of calibration examples stay under, then accept any label for the
new pixel that would be no more surprising than that.*

For our binary case, water is in the set if 1 − P(water) ≤ q̂, dry is in the set if P(water) ≤ q̂.
Both in = "uncertain"; neither in = an empty set (possible when q̂ < 0.5 and P(water) is near 0.5).

**The claim:** P( Yₙ₊₁ ∈ C(Xₙ₊₁) ) ≥ 1 − α.

## 3. Key observation: coverage is a statement about one score's rank

By the definition of the set,

  Yₙ₊₁ ∈ C(Xₙ₊₁)  ⇔  s(Xₙ₊₁, Yₙ₊₁) ≤ q̂  ⇔  Sₙ₊₁ ≤ S₍ₖ₎.

*Plain language: the true label is in the set exactly when the new example's own score is no bigger than the
threshold.* So we need P(Sₙ₊₁ ≤ S₍ₖ₎) ≥ 1 − α. We never need to know anything about the model or the data
distribution: only about where Sₙ₊₁ lands among the scores.

## 4. Exchangeability

**Assumption.** The n + 1 pairs (X₁, Y₁), …, (Xₙ₊₁, Yₙ₊₁) are **exchangeable**: their joint distribution doesn't
change if we shuffle their order. Independent draws from one distribution (i.i.d.) are exchangeable; exchangeable is
slightly weaker (it allows, e.g., sampling without replacement from a fixed pool).

Because the score function is fixed (it was trained, and chosen, on *other* data), applying it to each pair keeps
exchangeability: S₁, …, Sₙ₊₁ are exchangeable too. If the calibration data helped choose the model, the model fits
them slightly better than a new point, their scores are slightly too small, and coverage can dip below 1 − α.

*Plain language: nothing distinguishes the new example from the calibration examples. It could have been any of them.*

## 5. The rank of the new score is uniform

Assume for now there are no ties (scores are continuous). Let R be the rank of Sₙ₊₁ among all n + 1 scores
(R = 1 means smallest). Exchangeability says every ordering of the n + 1 scores is equally likely, so the new score
is equally likely to be in any of the n + 1 positions:

  P(R = r) = 1 / (n + 1)  for r = 1, …, n + 1.

*Plain language: if you shuffle n + 1 cards fairly, the card you care about is equally likely to be in any position.*

## 6. From uniform rank to the lower bound

Sₙ₊₁ ≤ S₍ₖ₎ (the k-th smallest of the *n calibration* scores) happens exactly when Sₙ₊₁ is among the k smallest of
all n + 1 scores, i.e. R ≤ k. (Check: if R ≤ k, at most k − 1 calibration scores are below Sₙ₊₁, so the k-th
calibration score is above it. If R > k, at least k calibration scores are below it, so S₍ₖ₎ < Sₙ₊₁.)

So

  P(covered) = P(R ≤ k) = k / (n + 1).

And by the choice of k,

  k = ⌈(n + 1)(1 − α)⌉ ≥ (n + 1)(1 − α)  ⇒  k / (n + 1) ≥ 1 − α.

**That is the guarantee:** P(Yₙ₊₁ ∈ C(Xₙ₊₁)) ≥ 1 − α.

*Plain language: we picked the threshold position so that at least a (1 − α) share of the possible positions of the
new score are "covered" positions.*

**Why n + 1 and not n:** the new point is one of n + 1 exchangeable points, not one of n. Using ⌈n(1 − α)⌉ would be
very slightly too small and lose the guarantee.

**Ties.** If scores can tie, "Sₙ₊₁ ≤ S₍ₖ₎" can only become *easier* (ties count as covered), so the lower bound still
holds. The upper bound below needs no ties (or random tie-breaking). Stage 2d's ensemble probabilities come from
float16 logits and have many ties, so for the pixel and Mondrian versions only the lower bound is guaranteed (the
effect is tiny: validation coverage is 0.9000007).

## 7. The upper bound: it doesn't over-cover by much

Since k is the ceiling of (n + 1)(1 − α), it exceeds that number by less than 1:

  k < (n + 1)(1 − α) + 1  ⇒  k / (n + 1) < 1 − α + 1 / (n + 1).

With no ties: 1 − α ≤ P(covered) < 1 − α + 1/(n + 1), usually written ≤ 1 − α + 1/(n + 1).

*Plain language: for the chip-level version (section 9, n = 86 labelled validation chips, no ties among the chip
scores), the probability that a new chip is ≥ 90% covered is between 90% and 90% + 1/87 ≈ 91.1%. With millions of
calibration pixels, 1/(n + 1) is negligible.*

Both bounds are averages over the random calibration set. One particular calibration set can do better or worse. How
much better or worse depends on what we assume (both answers below need no ties):

- **If the chips were independent draws from one continuous distribution**, the probability of covering a new chip, given
  the calibration set, would be Beta(k, n + 1 − k) distributed across calibration sets. With n = 86 that is Beta(79, 8) at
  α = 0.10 (95% of calibration sets give a value in [0.839, 0.959]) and Beta(83, 4) at α = 0.05 ([0.901, 0.987]). Our chips
  are a random split of a fixed pool, so they are exchangeable but not independent (section 9), and this is only a guide.
- **With exchangeability alone**, there is an exact answer for the *share of a finite test set* that is covered. Every
  ordering of the n + m calibration and test scores is equally likely, so the number of the m test chips with a score at
  most q̂ is beta-binomial with parameters m, k and n + 1 − k. For the m = 89 labelled test chips, at least 95% of random
  splits give a share in [0.809, 0.978] at α = 0.10 and [0.876, 1.000] at α = 0.05. This is wider because it also counts the
  luck of which chips land in the test set. (For our data it is approximate, because the validation chips also chose the
  training epoch.)

Either way, 86 chips pin the covered share of new chips down only to within several percentage points.

## 8. What the guarantee does and doesn't say

- **Marginal, not conditional.** "90% coverage" is an average over new examples *and* over the random calibration
  set. It does not say 90% of *water* pixels are covered, or 90% of pixels in *this chip*. That is why Stage 2d also
  uses:
  - **Mondrian (class-conditional) conformal**: run the recipe separately on water pixels and on dry pixels. The same
    proof, applied within each class (exchangeability within the class), gives ≥ 1 − α coverage for water pixels and
    for dry pixels separately. Caveat: it needs *pixels* within a class to be exchangeable, which fails for the same
    reason as in section 9; read Mondrian's per-class coverage as approximate.
  - **Chip-level conformal** (section 9).
- **One new point at a time.** The probability is over the calibration set *and* the new point. For a single fixed
  calibration set, realised coverage on a big test set fluctuates around a value whose average is ≥ 1 − α. (For
  independent draws, that value has a Beta distribution over calibration sets: see section 7.)
- **Any model.** A bad model gives big sets (many "uncertain"), not broken coverage. Calibration of the
  probabilities is not needed for the guarantee.
- **Exchangeability is the whole assumption.** If the new data come from a different distribution (Bolivia, Sindh),
  step 4 fails and nothing above holds. A subgroup of the same pool (the Pakistan test chips) is a different case:
  exchangeability holds, but marginal coverage says nothing about any one subgroup.

## 9. Pixels are not exchangeable: the chip-level version

Pixels inside one chip share an event, a date, a land cover and a radar geometry. If the model struggles on a chip,
it struggles on many of its pixels at once. Shuffling pixels between chips changes the joint distribution, so pixels
are **not** exchangeable. Treating 23 million validation pixels as n = 23 million independent points overstates how
much information we have: the realised coverage on a new chip can be far from the pixel average.

Chips are a more defensible unit. Sen1Floods11 assigned its chips to validation and test at random, so given the
fixed pool of chips, validation and test chips are **exchangeable** (not independent: chips from one event share a
lot). The guarantee therefore covers new chips drawn from this pool of events, not new events. The chip-level recipe:

1. For each calibration chip j, compute Tⱼ = the smallest threshold that covers at least (1 − α) of its pixels
   (the ⌈(1 − α) mⱼ⌉-th smallest pixel score, mⱼ = labelled pixels in chip j).
2. Run the ordinary recipe on the n chip scores T₁, …, Tₙ at level δ: q̂ = T₍ₖ₎ with k = ⌈(n + 1)(1 − δ)⌉.
3. Use q̂ for every pixel of a new chip.

**Guarantee** (same proof, with chips as the exchangeable units): P(Tₙ₊₁ ≤ q̂) ≥ 1 − δ, and Tₙ₊₁ ≤ q̂ means at least
(1 − α) of the new chip's pixels are covered. So: *with probability ≥ 1 − δ, a new chip is at least (1 − α) covered.*
Stage 2d uses δ = α. This is a stronger, per-chip promise, so it gives bigger sets. With n = 86 labelled validation
chips the upper bound slack is 1/87 ≈ 0.011 (if the chip scores have no ties).

## 10. Study further

- **Exchangeability vs i.i.d.**, and de Finetti's theorem (why exchangeable sequences look like i.i.d. given a hidden
  parameter).
- **The Beta distribution of coverage given a calibration set**: for independent draws with no ties, the coverage you get
  *for a given calibration set* is Beta(k, n + 1 − k) distributed across calibration sets. For a finite test set,
  exchangeability is enough and the distribution is beta-binomial (section 7). The first describes variation between
  calibration sets, the second between random calibration/test splits. They are why 86 chips give a much less precise guarantee than millions of independent examples would.
- **Conditional coverage is impossible in general** (Vovk 2012; Foygel Barber et al. 2021): no method can guarantee
  1 − α for every x without making infinite sets. Mondrian conformal is the practical compromise (coverage per group).
- **Conformal under distribution shift**: weighted conformal (Tibshirani et al. 2019) for covariate shift, and
  adaptive conformal inference (Gibbs & Candès 2021) for drift over time. Both relate to why Bolivia/Pakistan/Sindh
  break the guarantee.
- **Spatial dependence**: block / cluster resampling, and "conformal prediction for dependent data" (e.g. Chernozhukov
  et al. 2018; Oliveira et al. 2022).
- Starting reference: Angelopoulos & Bates, *A Gentle Introduction to Conformal Prediction and Distribution-Free
  Uncertainty Quantification* (2021), sections 1–3 and appendix D (the proof above).
