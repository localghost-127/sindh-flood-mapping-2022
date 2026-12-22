import numpy as np
import pytest

from floodmap import recalibration as R
from floodmap import uncertainty as U


def make_chips(rng, k, shift=0.0, size=400):
    """Chips of different difficulty; ``shift`` < 0 pushes P(water) down, i.e. an event where the model misses water."""
    out = []
    for _ in range(k):
        y = (rng.random(size) < rng.uniform(0.1, 0.6)).astype(int)
        z = rng.normal(np.where(y == 1, 1.5 + shift, -1.5) + rng.normal(0, 0.5), 1.0)
        out.append((U.sigmoid(z).astype(np.float16), y))
    return out


@pytest.mark.parametrize('alpha', [0.1, 0.05])
def test_counts_give_exactly_the_pixel_level_results(alpha):
    rng = np.random.default_rng(0)
    cal, test = make_chips(rng, 25), make_chips(rng, 12)
    g, W, D = R.count_chips(cal + test)
    P, Y = (np.concatenate([c[i] for c in cal]) for i in (0, 1))
    P = P.astype(np.float64)
    want = dict(pixel=U.calibrate(P, Y, alpha), mondrian=U.calibrate_mondrian(P, Y, alpha),
                chip=U.calibrate_chips(cal, alpha))
    for m, q in want.items():
        assert R.thresholds(m, g, W[:25], D[:25], alpha) == q
        got = R.evaluate(g, W[25:], D[25:], *q, alpha)
        pt, yt = (np.concatenate([c[i] for c in test]) for i in (0, 1))
        sets = U.prediction_sets(pt, *q)
        s = U.set_summary(sets, yt)
        assert got['coverage'] == pytest.approx(s['coverage'])
        assert got['coverage_water'] == pytest.approx(s['coverage_water'])
        assert got['set_size'] == pytest.approx(np.mean((sets & 1) + (sets >> 1)))
        per = [U.set_summary(U.prediction_sets(p, *q), y)['coverage'] for p, y in test]
        assert got['chips_reaching_target'] == pytest.approx(np.mean(np.array(per) >= 1 - alpha))
        wet = [U.set_summary(U.prediction_sets(p, *q), y)['coverage_water'] for p, y in test if (y == 1).any()]
        assert got['water_chips_reaching_target'] == pytest.approx(np.mean(np.array(wet) >= 1 - alpha))


def test_local_labels_restore_coverage_after_a_shift():
    rng = np.random.default_rng(1)
    src = make_chips(rng, 80)
    g, W, D = R.count_chips(src)
    source = {m: R.thresholds(m, g, W, D, 0.1) for m in R.METHODS}
    c = R.recalibration_curve(make_chips(rng, 60, shift=-1.5), range(60), source, reps=60)
    s = R.summarise(c).set_index(['k', 'method', 'labels'])
    assert s.index.get_level_values('k').unique().tolist() == [5, 10, 20, 40, 50]
    assert s.loc[(40, 'mondrian', 'source'), 'coverage_water'] < 0.75
    assert s.loc[(40, 'mondrian', 'local'), 'coverage_water'] == pytest.approx(0.9, abs=0.02)
    assert s.loc[(40, 'chip', 'local'), 'chips_reaching_target'] > 0.87
    width = lambda k: s.loc[(k, 'pixel', 'local'), 'coverage_hi'] - s.loc[(k, 'pixel', 'local'), 'coverage_lo']
    assert width(5) > width(20)


def test_five_chips_cannot_give_a_chip_level_threshold():
    rng = np.random.default_rng(2)
    source = {m: (0.5, 0.5) for m in R.METHODS}
    s = R.summarise(R.recalibration_curve(make_chips(rng, 30), range(30), source, reps=5)).set_index(['k', 'method', 'labels'])
    r = s.loc[(5, 'chip', 'local')]
    assert (r.finite_share, r.coverage, r.set_size) == (0, 1, 2)          # everything is "uncertain"
    assert s.loc[(10, 'chip', 'local'), 'finite_share'] == 1


def test_bad_input_is_rejected():
    ok = (np.array([0.2, 0.8]), np.array([0, 1]))
    with pytest.raises(ValueError, match='mask out'):
        R.count_chips([ok, (np.array([0.5]), np.array([-1]))])
    with pytest.raises(ValueError, match='no labelled'):
        R.count_chips([ok, (np.array([]), np.array([]))])
    with pytest.raises(ValueError, match='finite'):
        R.count_chips([ok, (np.array([np.nan]), np.array([1]))])
    with pytest.raises(ValueError, match='min_test'):
        R.recalibration_curve([ok] * 10, range(10), {})
    with pytest.raises(ValueError, match='min_test'):
        R.recalibration_curve([ok] * 10, range(10), {}, min_test=0)
    with pytest.raises(ValueError, match='one group id'):
        R.recalibration_curve([ok] * 20, range(3), {})


def test_a_group_is_never_on_both_sides(monkeypatch):
    # chip i has P(water) = i / 64 exactly, so the calibration and test chips can be read back from the counts
    n, groups = 40, np.arange(40) // 4
    chips = [(np.full(8, i / 64), np.array([0, 1] * 4)) for i in range(n)]
    seen = []
    ident = lambda C: set(np.flatnonzero(C.sum(0)))
    real_t, real_e = R.thresholds, R.evaluate
    monkeypatch.setattr(R, 'thresholds', lambda m, g, W, D, a, s: seen.append([ident(W), None]) or real_t(m, g, W, D, a, s))
    monkeypatch.setattr(R, 'evaluate', lambda g, W, D, *a: seen[-1].__setitem__(1, ident(W)) or real_e(g, W, D, *a))
    c = R.recalibration_curve(chips, groups, {m: (0.5, 0.5) for m in R.METHODS}, ks=(5, 10), reps=20)
    assert sorted(c.k.unique()) == [5, 10, 40 - 10 - 3]
    assert c.test_chips.min() >= 10
    for cal, test in seen:
        assert not {groups[i] for i in cal} & {groups[i] for i in test}
    assert {len(cal) for cal, _ in seen} == {5, 10, 27}
