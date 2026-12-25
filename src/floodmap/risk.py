"""Baselines at a matched share of undecided pixels, and conformal risk control of missed water (paper/, items E2 and E3).

NumPy only. Inputs are flat arrays of labelled pixels unless stated otherwise: ``p`` = P(water), ``y`` = 1 water / 0 dry,
``ids`` = chip number of each pixel (0 .. n_chips - 1). Set codes are those of uncertainty.py.
"""
from __future__ import annotations

import numpy as np

from . import uncertainty as U


def abstain(p, undecided) -> np.ndarray:
    """Sets of a plain classifier that may abstain: both labels where ``undecided``, else the more likely label."""
    return np.where(undecided, U.BOTH, np.where(np.asarray(p) > 0.5, U.WATER, U.DRY)).astype(np.uint8)


def most_uncertain(u, k: int) -> np.ndarray:
    """Mask of the k pixels with the largest uncertainty ``u`` (ties at the cut are split arbitrarily)."""
    u = np.asarray(u)
    mask = np.zeros(u.size, bool)
    if k:
        mask[np.argpartition(-u, k - 1)[:k]] = True
    return mask


def chip_counts(ids, y, sets, n_chips: int) -> dict:
    """Pixel counts per chip. ``flagged``: water is in the set; ``hit``: the true label is in the set."""
    y, sets = np.asarray(y), np.asarray(sets)
    water, wet, dry = y == 1, (sets & U.WATER) > 0, (sets & U.DRY) > 0
    count = lambda m: np.bincount(np.asarray(ids)[m], minlength=n_chips)
    return dict(pixels=count(slice(None)), water=count(water), undecided=count(sets == U.BOTH), empty=count(sets == U.EMPTY),
                flagged=count(wet), hit=count(np.where(water, wet, dry)), water_hit=count(water & wet))


def crc_water_threshold(ids, p, y, alpha: float, chips) -> float:
    """Conformal risk control of the share of a chip's water that is missed, with the chip as the unit.

    Water is in the set where 1 - p <= q. The loss of chip i is the share of its water pixels with 1 - p > q, which lies in
    [0, 1] and falls as q grows. Returns the smallest q with (sum of losses + 1) / (n + 1) <= alpha over the n calibration
    chips in ``chips``; inf if none (n < 1 / alpha - 1). If a new chip is exchangeable with those chips, its expected loss is
    at most alpha. A chip in ``chips`` without water pixels has loss 0.
    """
    ids, chips = np.asarray(ids), np.unique(chips)
    n = chips.size
    room = alpha * (n + 1) - 1                                  # largest allowed sum of losses
    if room < -1e-12:
        return float('inf')
    use = (np.asarray(y) == 1) & np.isin(ids, chips)
    s, i = 1 - np.asarray(p, np.float64)[use], ids[use]
    if s.size == 0:
        raise ValueError('no water pixels in the calibration chips')
    weight = 1 / np.bincount(i)[i]                              # a chip's water pixels share a weight of 1
    values, inv = np.unique(s, return_inverse=True)
    losses = weight.sum() - np.cumsum(np.bincount(inv, weight))  # sum of losses at q = each value
    return float(values[np.argmax(losses <= room + 1e-9)])


def km2_and_people(sets, mapped, people, px_km2: float) -> dict:
    """Area and people under each kind of set, over the mapped pixels. ``people`` = people per pixel."""
    out = {}
    for name, code in (('water_only', U.WATER), ('undecided', U.BOTH), ('dry_only', U.DRY), ('empty', U.EMPTY)):
        m = mapped & (sets == code)
        out[f'{name}_km2'], out[f'{name}_people'] = float(m.sum() * px_km2), float(people[m].sum(dtype=np.float64))
    return out
