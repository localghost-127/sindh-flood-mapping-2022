import numpy as np
import pytest

from floodmap import risk as K
from floodmap import uncertainty as U


def chips(rng, n, size=300, dry=0):
    ids = np.repeat(np.arange(n), size)
    y = (rng.random(ids.size) < rng.uniform(0.02, 0.6, n)[ids]).astype(int)
    y[ids < dry] = 0
    p = U.sigmoid(rng.normal(np.where(y == 1, 1.5, -2) + rng.normal(0, 1, n)[ids], 1))
    return ids, p, y


def losses(ids, p, y, q):
    wet = np.unique(ids[y == 1])
    return np.array([np.mean(1 - p[(ids == i) & (y == 1)] > q) for i in wet])


@pytest.mark.parametrize('alpha', [0.05, 0.1, 0.3])
def test_crc_threshold_is_the_smallest_that_meets_the_bound(alpha):
    ids, p, y = chips(np.random.default_rng(0), 40)
    p = np.round(p, 2)                                          # many ties
    q = K.crc_water_threshold(ids, p, y, alpha, np.arange(40))
    bound = lambda q: (losses(ids, p, y, q).sum() + 1) / 41
    values = np.unique(1 - p[y == 1])
    assert q in values and bound(q) <= alpha < bound(values[values < q].max())


def test_crc_controls_the_mean_loss_on_new_chips():
    rng, got = np.random.default_rng(1), []
    for _ in range(300):
        ids, p, y = chips(rng, 60, size=60)
        cal = ids < 30
        q = K.crc_water_threshold(ids[cal], p[cal], y[cal], 0.1, np.unique(ids[cal & (y == 1)]))
        got.append(losses(ids[~cal], p[~cal], y[~cal], q).mean())
    assert 0.06 < np.mean(got) <= 0.1 + 2 * np.std(got) / np.sqrt(300)


def test_dry_chips_make_the_rule_laxer():
    ids, p, y = chips(np.random.default_rng(2), 40, dry=15)
    wet = np.unique(ids[y == 1])
    assert len(wet) == 25
    assert K.crc_water_threshold(ids, p, y, 0.1, np.arange(40)) < K.crc_water_threshold(ids, p, y, 0.1, wet)


def test_too_few_chips_give_no_threshold():
    ids, p, y = chips(np.random.default_rng(3), 9)
    assert K.crc_water_threshold(ids, p, y, 0.1, np.arange(8)) == np.inf
    assert K.crc_water_threshold(ids, p, y, 0.1, np.arange(9)) == (1 - p[y == 1]).max()        # room for no loss at all


def test_chip_counts_agree_with_set_summary():
    ids, p, y = chips(np.random.default_rng(4), 5)
    for q in ((0.8, 0.1), (0.95, 0.4)):                         # empties; undecided
        sets = U.prediction_sets(p, *q)
        c, s = K.chip_counts(ids, y, sets, 6), U.set_summary(sets, y)
        n, w = c['pixels'].sum(), c['water'].sum()
        assert c['pixels'].tolist() == [300] * 5 + [0]
        assert (c['hit'].sum() / n, c['water_hit'].sum() / w) == pytest.approx((s['coverage'], s['coverage_water']))
        assert (c['undecided'].sum() / n, c['empty'].sum() / n) == pytest.approx((s['uncertain'], s['empty']))
        assert c['flagged'].sum() / n == pytest.approx(s['water_only'] + s['uncertain'])


def test_temperature_scaling_at_a_matched_share_is_the_symmetric_conformal_set():
    _, p, _ = chips(np.random.default_rng(5), 20)
    conf = U.prediction_sets(p, 0.9, 0.9)
    pt = U.sigmoid(U.logit(p) / 1.7)
    assert np.array_equal(K.abstain(p, K.most_uncertain(-np.maximum(pt, 1 - pt), (conf == U.BOTH).sum())), conf)
    assert not K.most_uncertain(p, 0).any() and K.most_uncertain(p, 7).sum() == 7


def test_km2_and_people():
    sets = np.array([[1, 3, 3], [2, 0, 1]], np.uint8)
    mapped = np.array([[1, 1, 1], [1, 1, 0]], bool)
    r = K.km2_and_people(sets, mapped, np.array([[1, 2, 4], [8, 16, 32]], float), 0.5)
    assert (r['water_only_km2'], r['undecided_km2'], r['dry_only_km2'], r['empty_km2']) == (0.5, 1, 0.5, 0.5)
    assert (r['water_only_people'], r['undecided_people'], r['dry_only_people'], r['empty_people']) == (1, 6, 8, 16)
