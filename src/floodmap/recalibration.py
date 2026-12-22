"""How many local labelled chips restore coverage on a new event? (paper experiment E1)

Calibrate the conformal thresholds on k local chips, test on the other local chips, over many random splits, and
compare with thresholds from the source data (Sen1Floods11) on the same test chips.

Probabilities are stored as float16, which has few distinct values in [0, 1], so each chip is reduced to pixel counts
per distinct value. That is exact, not an approximation: tests/test_recalibration.py checks it against uncertainty.py.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import uncertainty as U

METHODS = ('pixel', 'mondrian', 'chip')


def count_chips(chips):
    """``chips`` = list of (p, y) of labelled pixels. Returns values g and count matrices (chips x values) W, D."""
    chips = [(np.asarray(p, np.float16).ravel(), np.asarray(y).ravel()) for p, y in chips]
    if any(p.size == 0 for p, _ in chips):
        raise ValueError('chip has no labelled pixels')
    if any(not np.isfinite(p).all() for p, _ in chips):
        raise ValueError('probabilities must be finite')
    if any(not np.isin(y, (0, 1)).all() for _, y in chips):
        raise ValueError('labels must be 1 (water) or 0 (dry): mask out unsure pixels first')
    g = np.unique(np.concatenate([np.unique(p) for p, _ in chips]))
    W, D = (np.stack([np.bincount(np.searchsorted(g, p[y == c]), minlength=g.size) for p, y in chips]) for c in (1, 0))
    return g.astype(np.float64), W, D


def _kth(scores, counts, k):
    order = np.argsort(scores, kind='stable')
    return float(scores[order][np.searchsorted(np.cumsum(counts[order]), k)])


def _quantile(scores, counts, alpha):
    n = int(counts.sum())
    k = int(np.ceil(round((n + 1) * (1 - alpha), 9)))         # as uncertainty.conformal_quantile
    return float('inf') if n == 0 or k > n else _kth(scores, counts, k)


def chip_scores(g, W, D, alpha):
    """uncertainty.chip_score for every chip."""
    s = np.concatenate([1 - g, g])
    return np.array([_kth(s, c, int(np.ceil((1 - alpha) * c.sum()))) for c in np.hstack([W, D])])


def thresholds(method, g, W, D, alpha, scores=None):
    """(q_water, q_dry) from the calibration chips in W, D. ``scores``: their chip_scores, if already computed."""
    if method == 'mondrian':
        return _quantile(1 - g, W.sum(0), alpha), _quantile(g, D.sum(0), alpha)
    if method == 'pixel':
        q = _quantile(np.concatenate([1 - g, g]), np.concatenate([W.sum(0), D.sum(0)]), alpha)
    elif method == 'chip':
        q = U.conformal_quantile(chip_scores(g, W, D, alpha) if scores is None else scores, alpha)
    else:
        raise ValueError(f'unknown method {method!r}')
    return q, q


def evaluate(g, W, D, q_water, q_dry, alpha) -> dict:
    """Pixel, water-pixel and chip-level coverage, and mean set size (0 to 2 labels), on the test chips in W, D."""
    in_w, in_d = 1 - g <= q_water, g <= q_dry
    hw, hd, nw, n = W @ in_w, D @ in_d, W.sum(1), W.sum(1) + D.sum(1)
    return dict(coverage=(hw + hd).sum() / n.sum(), coverage_water=hw.sum() / nw.sum() if nw.sum() else np.nan,
                chips_reaching_target=float(np.mean((hw + hd) / n >= 1 - alpha)),
                set_size=((W + D) @ (in_w.astype(int) + in_d)).sum() / n.sum())


def recalibration_curve(chips, source, ks=(5, 10, 20, 40), alpha=0.1, reps=200, min_test=10, seed=0) -> pd.DataFrame:
    """One row per split, method and label source ('local' or 'source').

    ``source`` = {method: (q_water, q_dry)} from Sen1Floods11. The largest k is always added: all chips but
    ``min_test``. ``finite`` is False when k is too small for a threshold (chip method: k < 9 at alpha = 0.1); every
    pixel then gets both labels, so coverage is 1 but the map says nothing.
    """
    g, W, D = count_chips(chips)
    n = len(chips)
    if n <= min_test:
        raise ValueError(f'{n} chips: need more than min_test = {min_test}')
    cs = chip_scores(g, W, D, alpha)
    rng, rows = np.random.default_rng(seed), []
    for k in sorted({k for k in ks if k <= n - min_test} | {n - min_test}):
        for rep in range(reps):
            idx = rng.permutation(n)
            cal, test = idx[:k], idx[k:]
            for m in METHODS:
                local = thresholds(m, g, W[cal], D[cal], alpha, cs[cal])
                for lab, q in (('local', local), ('source', source[m])):
                    rows.append(dict(k=k, rep=rep, method=m, labels=lab, finite=bool(np.isfinite(q).all()),
                                     **evaluate(g, W[test], D[test], *q, alpha)))
    return pd.DataFrame(rows)


def summarise(curve: pd.DataFrame) -> pd.DataFrame:
    """Mean and central 95% range across splits. Splits reuse the same chips, so this is split-to-split spread,
    not a confidence interval for new chips."""
    cols = ['coverage', 'coverage_water', 'chips_reaching_target', 'set_size']
    by = curve.groupby(['k', 'method', 'labels'])
    out = [by[cols].mean(), by[cols].quantile(0.025).add_suffix('_lo'), by[cols].quantile(0.975).add_suffix('_hi'),
           by['finite'].mean().rename('finite_share'), by.size().rename('splits')]
    return pd.concat(out, axis=1).reset_index()
