import numpy as np
import pytest

from floodmap import uncertainty as U


def test_brier_and_log_loss_by_hand():
    p, y = np.array([0.9, 0.2]), np.array([1, 0])
    assert U.brier(p, y) == pytest.approx((0.01 + 0.04) / 2)
    assert U.log_loss(p, y) == pytest.approx(-(np.log(0.9) + np.log(0.8)) / 2)


def test_ece_by_hand():
    # two bins: 4 pixels at 0.1 (1 water), 4 pixels at 0.9 (2 water)
    p = np.array([0.1] * 4 + [0.9] * 4)
    y = np.array([1, 0, 0, 0, 1, 1, 0, 0])
    assert U.ece(p, y, bins=10) == pytest.approx(0.5 * abs(0.25 - 0.1) + 0.5 * abs(0.5 - 0.9))


def test_calibrated_model_has_small_ece_overconfident_does_not():
    rng = np.random.default_rng(0)
    z = rng.normal(0, 2, 200_000)
    y = (rng.random(z.size) < U.sigmoid(z)).astype(int)
    assert U.ece(U.sigmoid(z), y) < 0.01
    assert U.ece(U.sigmoid(3 * z), y) > 0.05


def test_temperature_recovers_overconfidence():
    rng = np.random.default_rng(1)
    z = rng.normal(0, 2, 200_000)
    y = (rng.random(z.size) < U.sigmoid(z)).astype(int)
    assert U.fit_temperature(3 * z, y) == pytest.approx(3, rel=0.03)
    assert U.fit_temperature(z, y) == pytest.approx(1, rel=0.03)


def test_temperature_out_of_range_raises():
    with pytest.raises(ValueError):
        U.fit_temperature(np.array([1.0, -1.0]), np.array([1, 0]))     # perfectly separable: T -> 0


def test_conformal_quantile_rank():
    s = np.arange(1, 10) / 10           # 9 scores 0.1..0.9
    assert U.conformal_quantile(s, 0.2) == pytest.approx(0.8)   # ceil(10 * 0.8) = 8th smallest
    assert U.conformal_quantile(s, 0.05) == float('inf')         # ceil(10 * 0.95) = 10 > 9
    assert U.conformal_quantile(np.arange(1, 20), 0.95) == 1     # ceil(20 * 0.05) = 1, not 2 (float rounding)


def test_chip_score_rejects_empty_chip():
    with pytest.raises(ValueError):
        U.chip_score(np.array([]), np.array([]), 0.1)


def test_sets_by_hand():
    p = np.array([0.95, 0.05, 0.5, 0.5])
    assert U.prediction_sets(p, 0.3, 0.3).tolist()[:2] == [U.WATER, U.DRY]
    assert U.prediction_sets(p, 0.6, 0.6)[2] == U.BOTH
    assert U.prediction_sets(p, 0.3, 0.3)[3] == U.EMPTY


def _synthetic(rng, n, water_share=0.3):
    y = (rng.random(n) < water_share).astype(int)
    p = U.sigmoid(rng.normal(np.where(y == 1, 1.0, -1.0), 1.5))     # a noisy, imperfect model
    return p, y


@pytest.mark.parametrize('alpha', [0.1, 0.05])
def test_split_conformal_coverage_hits_target(alpha):
    # Exchangeable synthetic pixels: average coverage over repeats must sit in [1 - a, 1 - a + 1/(n+1)], up to noise.
    rng = np.random.default_rng(2)
    n, cov = 500, []
    for _ in range(400):
        p, y = _synthetic(rng, n + 2000)
        q = U.calibrate(p[:n], y[:n], alpha)
        cov.append(U.set_summary(U.prediction_sets(p[n:], *q), y[n:])['coverage'])
    m = np.mean(cov)
    assert 1 - alpha - 0.005 <= m <= 1 - alpha + 1 / (n + 1) + 0.005


def test_mondrian_covers_the_rare_class_pooled_does_not():
    rng = np.random.default_rng(3)
    y = (rng.random(400_000) < 0.05).astype(int)                       # water is rare
    p = U.sigmoid(rng.normal(np.where(y == 1, 0.5, -2.5), 1.5))        # and harder
    cal, test = slice(0, 200_000), slice(200_000, None)
    pooled = U.set_summary(U.prediction_sets(p[test], *U.calibrate(p[cal], y[cal], 0.1)), y[test])
    mond = U.set_summary(U.prediction_sets(p[test], *U.calibrate_mondrian(p[cal], y[cal], 0.1)), y[test])
    assert pooled['coverage'] == pytest.approx(0.9, abs=0.01)
    assert pooled['coverage_water'] < 0.85
    assert mond['coverage_water'] == pytest.approx(0.9, abs=0.01)
    assert mond['coverage_dry'] == pytest.approx(0.9, abs=0.01)


def _chips(rng, k, size=400):
    out = []
    for _ in range(k):              # each chip has its own difficulty: pixels within a chip are correlated
        y = (rng.random(size) < rng.uniform(0.1, 0.6)).astype(int)
        shift = rng.normal(0, 1.2)
        out.append((U.sigmoid(rng.normal(np.where(y == 1, 1.5, -1.5) + shift, 1.0)), y))
    return out


def test_chip_level_guarantee_holds_where_pixel_pooling_does_not():
    rng = np.random.default_rng(4)
    alpha, reps, ok_chip, ok_pix = 0.1, 100, [], []
    for _ in range(reps):
        cal, test = _chips(rng, 80), _chips(rng, 200)
        qc = U.calibrate_chips(cal, alpha)
        qp = U.calibrate(np.concatenate([p for p, _ in cal]), np.concatenate([y for _, y in cal]), alpha)
        cov = lambda q: np.array([U.set_summary(U.prediction_sets(p, *q), y)['coverage'] for p, y in test])
        ok_chip.append(np.mean(cov(qc) >= 1 - alpha))
        ok_pix.append(np.mean(cov(qp) >= 1 - alpha))
    assert np.mean(ok_chip) >= 1 - alpha - 0.01        # >= 90% of chips are >= 90% covered
    assert np.mean(ok_pix) < 0.8                        # pooled pixels: average is fine, many chips fall short


def test_too_few_chips_gives_infinite_threshold():
    rng = np.random.default_rng(5)
    q = U.calibrate_chips(_chips(rng, 5), 0.1)          # ceil(6 * 0.9) = 6 > 5
    assert q == (float('inf'), float('inf'))
    assert set(np.unique(U.prediction_sets(np.array([0.1, 0.9]), *q))) == {U.BOTH}


def test_temperature_does_not_change_binary_conformal_sets():
    rng = np.random.default_rng(6)
    p, y = _synthetic(rng, 20_000)
    pt = U.sigmoid(U.logit(p) / 2.5)
    a = U.prediction_sets(p[10_000:], *U.calibrate(p[:10_000], y[:10_000], 0.1))
    b = U.prediction_sets(pt[10_000:], *U.calibrate(pt[:10_000], y[:10_000], 0.1))
    assert (a == b).mean() > 0.999


def test_chip_bootstrap_interval():
    # identical chips: no spread; mixed chips: the interval contains the pooled value and widens with fewer chips
    assert U.chip_bootstrap([9] * 10, [10] * 10) == pytest.approx((0.9, 0.9))
    rng = np.random.default_rng(7)
    tot = rng.integers(100, 1000, 60).astype(float)
    hits = tot * rng.uniform(0.5, 1.0, 60)
    lo, hi = U.chip_bootstrap(hits, tot)
    assert lo < hits.sum() / tot.sum() < hi
    lo6, hi6 = U.chip_bootstrap(hits[:6], tot[:6])
    assert hi6 - lo6 > hi - lo


def test_icc_recovers_known_clustering():
    # chip rates ~ Beta(a, b) give a true within-chip correlation of 1 / (a + b + 1)
    rng = np.random.default_rng(8)
    n = rng.integers(200, 2000, 4000)
    assert U.icc(rng.binomial(n, rng.beta(3, 1, n.size)), n) == pytest.approx(0.2, abs=0.015)
    assert U.icc(rng.binomial(n, 0.9), n) == pytest.approx(0, abs=0.001)
    assert U.icc([10, 0, 10, 0, 0], [10, 10, 10, 10, 0]) == pytest.approx(1)          # all-or-nothing chips


def test_effective_pixels_limits():
    assert U.effective_pixels([100] * 10, 0) == pytest.approx(1000)     # no clustering: every pixel counts
    assert U.effective_pixels([100] * 10, 1) == pytest.approx(10)       # full clustering: one per chip


def test_coverage_ranges_quoted_in_the_derivation():
    # section 7: Beta if chips were independent; beta-binomial for a finite test set needs only exchangeability
    from pathlib import Path

    import pandas as pd
    from scipy.stats import beta, betabinom
    root = Path(__file__).resolve().parents[1]
    text = (root / 'notes' / 'stage2d_derivation.md').read_text(encoding='utf8')
    chips = pd.read_csv(root / 'data' / 'stage2d' / 'conformal.csv').set_index(['method', 'alpha', 'split']).chips
    for alpha in (0.10, 0.05):
        n, m = (int(chips['chip', alpha, s]) for s in ('valid', 'test'))
        k = int(np.ceil(round((n + 1) * (1 - alpha), 9)))
        assert f'n = {n}' in text and f'm = {m} labelled' in text and f'Beta({k}, {n + 1 - k})' in text
        for lo, hi in (beta.ppf([.025, .975], k, n + 1 - k), betabinom.ppf([.025, .975], m, k, n + 1 - k) / m):
            assert f'[{lo:.3f}, {hi:.3f}]' in text


def test_finite_test_set_range_needs_only_exchangeability():
    # one fixed pool with strong event effects (chips far from independent), split at random many times
    from scipy.stats import betabinom
    rng = np.random.default_rng(0)
    n, m, k = 86, 89, 79
    pool = 3 * rng.normal(size=11)[rng.integers(0, 11, n + m)] + rng.normal(size=n + m)
    x = pool[np.argsort(rng.random((8000, n + m)), axis=1)]
    q = np.array([U.conformal_quantile(row, 0.10) for row in x[:, :n]])
    covered = (x[:, n:] <= q[:, None]).sum(axis=1)
    cdf = betabinom(m, k, n + 1 - k).cdf
    assert max(abs((covered <= j).mean() - cdf(j)) for j in range(m + 1)) < 0.025
