"""data/paper: the extra experiments agree with Stage 2d and with the rules fixed in paper/extra_results.md."""
import numpy as np
import pandas as pd
import pytest

from floodmap import results

B = pd.read_csv(results.DATA / 'paper' / 'baselines_chips.csv', keep_default_na=False)
M = pd.read_csv(results.DATA / 'paper' / 'missed_water_chips.csv')
C = pd.read_csv(results.DATA / 'stage2d' / 'conformal_chips.csv').rename(columns={'method': 'rule'})
KEY = ['rule', 'alpha', 'split', 'chip']


def test_same_chips_and_coverage_as_stage2d():
    m = C[C.split.isin(['test', 'bolivia'])].merge(B[B.matched_to == ''], on=KEY, suffixes=('_2d', ''))
    assert len(m) == 6 * (89 + 15)
    assert np.allclose(m.coverage, m.hit / m.pixels) and np.allclose(m.coverage_water.fillna(0), m.water_hit / m.water.clip(lower=1))
    m = C[C.split != 'pakistan'].merge(M, on=KEY, suffixes=('_2d', ''))
    assert len(m) == 6 * (86 + 89 + 15)
    assert np.allclose(1 - m.coverage_water.fillna(1), m.missed / m.water.clip(lower=1))


def test_baselines_are_matched_and_temperature_ties_with_per_chip():
    n = B.groupby(['split', 'alpha', 'rule', 'matched_to']).undecided.sum()
    for (split, a, rule, to), k in n.items():
        assert to == '' or k == n[(split, a, to, '')]
    chip, temp = (B[(B.rule == r) & (B.matched_to == t)].reset_index(drop=True) for r, t in (('chip', ''), ('temperature', 'chip')))
    assert chip.drop(columns=['rule', 'matched_to']).equals(temp.drop(columns=['rule', 'matched_to']))


@pytest.mark.parametrize('rule, kept', [('crc', lambda d: d.water > 0), ('crc_dry_zero', lambda d: d.pixels > 0),
                                        ('crc_big', lambda d: d.water >= 5000)])
def test_risk_control_holds_on_its_own_calibration_chips(rule, kept):
    for a, d in M[(M.rule == rule) & (M.split == 'valid')].groupby('alpha'):
        d = d[kept(d)]
        assert (d.cal_chips == len(d)).all()
        bound = ((d.missed / d.water.clip(lower=1)).sum() + 1) / (len(d) + 1)
        assert a - 0.001 < bound <= a + 1e-9                    # met, and not by a wide margin


def test_ranges():
    r = results.paper_ranges()
    assert (r.lower_km2 <= r.upper_km2).all() and (r.upper_people <= r.mapped_people).all()
    z = pd.read_csv(results.DATA / 'stage2d' / 'sindh_zones.csv').query("zone == 'all mapped land'").set_index(['method', 'alpha'])
    for k in (('mondrian', .1), ('mondrian', .05), ('chip', .1), ('chip', .05)):
        assert r.loc[k, 'upper_km2'] == pytest.approx(z.km2[k] * (z.water_only[k] + z.uncertain[k]), abs=0.01)
