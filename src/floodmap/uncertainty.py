"""Calibration metrics, temperature scaling and conformal prediction sets for binary water maps (Stage 2d).

NumPy only, and no imports from the rest of the package, so notebooks/stage2d_uncertainty.ipynb can load this file on
its own. Inputs are flat arrays of valid pixels: ``p`` = predicted probability of water, ``y`` = 1 water / 0 dry.
Mask out ignored label pixels before calling.

Prediction sets are coded per pixel as uint8:
    WATER = 1 ({water}), DRY = 2 ({dry}), BOTH = 3 ({water, dry} = "uncertain"), EMPTY = 0 (no label passes).
The derivation of the coverage guarantee is in notes/stage2d_derivation.md.
"""
from __future__ import annotations

import numpy as np

EMPTY, WATER, DRY, BOTH = 0, 1, 2, 3
EPS = 1e-7


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(z, np.float64), -500, 500)))


def logit(p):
    p = np.clip(np.asarray(p, np.float64), EPS, 1 - EPS)
    return np.log(p) - np.log1p(-p)


# ---------- calibration ----------

def reliability(p, y, bins: int = 15) -> dict:
    """Equal-width bins of predicted P(water): pixel count, mean prediction and observed water share per bin."""
    p, y = np.asarray(p, np.float64).ravel(), np.asarray(y).ravel()
    b = np.minimum((p * bins).astype(int), bins - 1)
    n = np.bincount(b, minlength=bins)
    with np.errstate(invalid='ignore', divide='ignore'):
        conf = np.bincount(b, p, bins) / n
        freq = np.bincount(b, y.astype(np.float64), bins) / n
    return dict(edges=np.linspace(0, 1, bins + 1), count=n, mean_p=conf, water_share=freq)


def ece(p, y, bins: int = 15) -> float:
    """Expected calibration error: sum over bins of (bin share) x |observed water share - mean prediction|."""
    r = reliability(p, y, bins)
    ok = r['count'] > 0
    return float(np.sum(r['count'][ok] / r['count'].sum() * np.abs(r['water_share'][ok] - r['mean_p'][ok])))


def brier(p, y) -> float:
    return float(np.mean((np.asarray(p, np.float64) - np.asarray(y)) ** 2))


def log_loss(p, y) -> float:
    p, y = np.clip(np.asarray(p, np.float64), EPS, 1 - EPS), np.asarray(y)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log1p(-p)))


def calibration_report(p, y, bins: int = 15) -> dict:
    return dict(ECE=ece(p, y, bins), Brier=brier(p, y), log_loss=log_loss(p, y))


def fit_temperature(z, y, lo: float = 1e-2, hi: float = 1e2, iters: int = 60) -> float:
    """Temperature T minimising log loss of sigmoid(z / T) on (z, y). ``z`` = water-minus-dry logit.

    Log loss is convex in beta = 1/T, so its derivative mean((sigmoid(beta z) - y) z) is increasing in beta: bisect it.
    """
    z, y = np.asarray(z, np.float64).ravel(), np.asarray(y, np.float64).ravel()
    grad = lambda b: np.mean((sigmoid(b * z) - y) * z)
    a, b = 1 / hi, 1 / lo
    if grad(a) > 0 or grad(b) < 0:
        raise ValueError('optimal temperature outside [lo, hi]')
    for _ in range(iters):
        m = np.sqrt(a * b)                     # bisect on a log scale
        a, b = (m, b) if grad(m) < 0 else (a, m)
    return float(1 / np.sqrt(a * b))


# ---------- conformal prediction ----------

def scores(p, y):
    """Nonconformity score 1 - P(true class): small when the model gave the true label high probability."""
    p = np.asarray(p, np.float64)
    return np.where(np.asarray(y) == 1, 1 - p, p)


def conformal_quantile(s, alpha: float) -> float:
    """The ceil((n + 1)(1 - alpha))-th smallest of n calibration scores; inf if that exceeds n (too few scores)."""
    s = np.asarray(s, np.float64).ravel()
    n = s.size
    k = int(np.ceil(round((n + 1) * (1 - alpha), 9)))   # round first: 20 * (1 - 0.95) is 1.0000000000000009 in floats
    if n == 0 or k > n:
        return float('inf')
    return float(np.partition(s, k - 1)[k - 1])


def calibrate(p, y, alpha: float) -> tuple[float, float]:
    """Split conformal: one threshold for both classes. Returns (q_water, q_dry), equal here."""
    q = conformal_quantile(scores(p, y), alpha)
    return q, q


def calibrate_mondrian(p, y, alpha: float) -> tuple[float, float]:
    """Class-conditional (Mondrian) conformal: a separate threshold from water pixels and from dry pixels."""
    p, y = np.asarray(p).ravel(), np.asarray(y).ravel()
    return (conformal_quantile(1 - p[y == 1].astype(np.float64), alpha),
            conformal_quantile(p[y == 0].astype(np.float64), alpha))


def chip_score(p, y, alpha: float) -> float:
    """Smallest threshold that covers at least a (1 - alpha) share of one chip's pixels."""
    s = np.sort(scores(np.asarray(p).ravel(), np.asarray(y).ravel()))
    if s.size == 0:
        raise ValueError('chip has no labelled pixels')
    return float(s[int(np.ceil((1 - alpha) * s.size)) - 1])


def calibrate_chips(chips, alpha: float, delta: float | None = None) -> tuple[float, float]:
    """Chip-level conformal. ``chips`` = list of (p, y) per calibration chip; chips, not pixels, are exchangeable.

    Guarantee: with probability >= 1 - delta, a new exchangeable chip has >= (1 - alpha) of its pixels covered.
    ``delta`` defaults to ``alpha``.
    """
    q = conformal_quantile([chip_score(p, y, alpha) for p, y in chips], alpha if delta is None else delta)
    return q, q


def prediction_sets(p, q_water: float, q_dry: float):
    """Per-pixel set code: water is in the set if 1 - p <= q_water, dry if p <= q_dry."""
    p = np.asarray(p, np.float64)
    return ((1 - p <= q_water) * WATER + (p <= q_dry) * DRY).astype(np.uint8)


def chip_bootstrap(hits, totals, reps: int = 5000, level: float = 0.95, seed: int = 0) -> tuple[float, float]:
    """Percentile interval for sum(hits) / sum(totals), resampling whole chips with replacement.

    One entry per chip: e.g. hits = covered water pixels, totals = water pixels; or hits = 1 if the chip reached the
    target, totals = 1. Resampling chips (not pixels) keeps the within-chip correlation.
    """
    hits, totals = np.asarray(hits, np.float64), np.asarray(totals, np.float64)
    idx = np.random.default_rng(seed).integers(0, hits.size, (reps, hits.size))
    with np.errstate(invalid='ignore'):
        stat = hits[idx].sum(1) / totals[idx].sum(1)
    stat = stat[np.isfinite(stat)]                     # draws with no water pixels at all carry no information
    return tuple(float(x) for x in np.quantile(stat, [(1 - level) / 2, (1 + level) / 2]))


def icc(hits, totals) -> float:
    """Intraclass correlation of a yes/no pixel outcome within chips (one-way ANOVA estimator, unequal chip sizes).

    0 = pixels in a chip are no more alike than pixels from different chips; 1 = a chip is all hits or all misses.
    One entry per chip: hits = covered pixels, totals = pixels. Chips with no pixels are dropped.
    """
    h, n = np.asarray(hits, np.float64), np.asarray(totals, np.float64)
    h, n = h[n > 0], n[n > 0]
    k, N, p = n.size, n.sum(), h / n
    msb = np.sum(n * (p - h.sum() / N) ** 2) / (k - 1)
    msw = np.sum(n * p * (1 - p)) / (N - k)
    n0 = (N - np.sum(n ** 2) / N) / (k - 1)
    return float((msb - msw) / (msb + (n0 - 1) * msw))


def effective_pixels(totals, rho: float) -> float:
    """Independent pixels carrying the same information as these clustered ones: N / (1 + (sum n^2 / N - 1) rho)."""
    n = np.asarray(totals, np.float64)
    return float(n.sum() / (1 + (np.sum(n ** 2) / n.sum() - 1) * rho))


def set_summary(sets, y=None) -> dict:
    """Shares of each set type, and (if labels given) coverage overall and per true class."""
    sets = np.asarray(sets).ravel()
    out = {k: float(np.mean(sets == v)) for k, v in (('water_only', WATER), ('dry_only', DRY), ('uncertain', BOTH),
                                                      ('empty', EMPTY))}
    if y is not None:
        y = np.asarray(y).ravel()
        hit = np.where(y == 1, (sets & WATER) > 0, (sets & DRY) > 0)
        out.update(coverage=float(hit.mean()),
                   coverage_water=float(hit[y == 1].mean()) if (y == 1).any() else float('nan'),
                   coverage_dry=float(hit[y == 0].mean()) if (y == 0).any() else float('nan'))
    return out
