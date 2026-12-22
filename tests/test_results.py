"""The numbers quoted in README.md and notes/ must match the data files in the repo."""
import pytest

from floodmap import results


@pytest.fixture(scope='module')
def values():
    return results.compute(include_raster=False)


def test_every_quoted_number_matches_the_data(values):
    assert results.check(values) == []


def test_stage4_area_tracks_stage1(values):
    # Known, documented offset (notes/stage4.md): Stage 4 runs 2-4% above Stage 1 from the peak on.
    # If a rerun pushes it past 5%, something changed in the pipeline.
    assert values['stage4_area_vs_stage1_rel_diff_from_peak_max'] < 0.05


def test_flood_receded_after_peak():
    import pandas as pd
    a = pd.read_csv(results.DATA / 'sindh_flood_area_by_window_2022.csv')
    after = a.loc[a.area_km2.idxmax():, 'area_km2'].to_numpy()
    assert (after[1:] <= after[:-1] * 1.01).all(), 'area should not grow again after the peak'


def test_check_reports_a_wrong_number():
    bad = dict(results.compute(include_raster=False), stage1_peak_km2=4000)
    assert any('stage1_peak_km2' in b for b in results.check(bad))


def test_stage2d_models_are_the_stage2b_models():
    # Stage 2d reloads the Stage 2b checkpoints: per-seed IoU must reproduce Stage 2b's published table.
    import pandas as pd
    cal = pd.read_csv(results.DATA / 'stage2d' / 'calibration.csv').query("calibrated == False and model != 'ensemble'")
    b = pd.read_csv(results.DATA / 'stage2b' / 'labelled_scores.csv').query("variant == 'post'")
    for sp in ('test', 'bolivia'):
        d = cal.query('split == @sp').set_index('model').IoU.sort_index()
        # 1e-4: Stage 2d stores logits as float16, which flips a handful of pixels sitting right at p = 0.5
        assert d.to_numpy() == pytest.approx(b.query('split == @sp').sort_values('seed').IoU.to_numpy(), abs=1e-4)
    assert cal.query("split == 'pakistan'").IoU.mean() == pytest.approx(results.EXPECTED['stage2b_pakistan_iou_post'][0], abs=0.0005)


def test_stage2d_test_coverage_consistent_with_target():
    # Pixels within a chip are correlated, so the 1/(n+1) pixel bound doesn't apply; the honest check is that the
    # target lies inside the chip-bootstrap interval for the exchangeable test split.
    ci = results.stage2d_intervals().query("split == 'test' and method != 'chip'")
    for _, r in ci.iterrows():
        assert r.coverage_lo <= 1 - r.alpha <= r.coverage_hi, (r.method, r.alpha)
