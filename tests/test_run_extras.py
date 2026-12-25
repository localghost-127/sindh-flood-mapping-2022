"""paper/run_extras.py on small invented arrays with the file layout of flood_stage2d/."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from floodmap import uncertainty as U

spec = importlib.util.spec_from_file_location('run_extras', Path(__file__).resolve().parents[1] / 'paper' / 'run_extras.py')
X = importlib.util.module_from_spec(spec)
spec.loader.exec_module(X)
HALF = {'valid': 24, 'test': 12, 'bolivia': 4}


@pytest.fixture(scope='module')
def stage2d(tmp_path_factory):
    d, rng, chips = tmp_path_factory.mktemp('s'), np.random.default_rng(0), []
    for split, n in HALF.items():
        y = (rng.random((n, 32, 32)) < rng.uniform(0.05, 0.5, (n, 1, 1))).astype(np.uint8)
        y[0], y[:, 0, :5] = 0, 255                           # one dry chip; some pixels without a label
        base = np.where(y == 1, 1.5, -2) + rng.normal(0, 0.7, (n, 1, 1)) + rng.normal(0, 1, y.shape)
        for s in X.SEEDS:
            np.save(d / f'logits_seed{s}_{split}.npy', (base + rng.normal(0, 0.4, y.shape)).astype(np.float16))
        np.save(d / f'labels_{split}.npy', y)
        chips += [dict(split=split, idx=i, chip=f'{split}{i}', event='E') for i in range(n)]
    pd.DataFrame(chips).to_csv(d / 'chips.csv', index=False)
    v, Q, rows = X.load_split(d, 'valid'), {}, []
    for a in X.ALPHAS:
        Q[f'pixel_{a}'], Q[f'mondrian_{a}'] = U.calibrate(v['p'], v['y'], a), U.calibrate_mondrian(v['p'], v['y'], a)
        Q[f'chip_{a}'] = U.calibrate_chips([(v['p'][v['ids'] == i], v['y'][v['ids'] == i]) for i in range(HALF['valid'])], a)
        for m in X.METHODS:
            for split in ('test', 'bolivia'):
                s = X.load_split(d, split)
                rows.append(dict(method=m, alpha=a, split=split, **U.set_summary(U.prediction_sets(s['p'], *Q[f'{m}_{a}']), s['y'])))
    pd.DataFrame(rows).to_csv(d / 'conformal.csv', index=False)
    (d / 'thresholds.json').write_text(json.dumps(Q))
    (d / 'temperature.json').write_text(json.dumps({'ensemble': 1.17}))
    return d


def test_baselines_match_the_undecided_share(stage2d, tmp_path):
    X.baselines(stage2d, tmp_path)
    t = pd.read_csv(tmp_path / 'baselines_chips.csv', keep_default_na=False)
    g = t.groupby(['split', 'rule', 'alpha', 'matched_to'])[['pixels', 'undecided', 'empty', 'hit']].sum()
    matched = [k for k in g.index if k[3]]
    assert {k[1] for k in matched} == {'temperature', 'spread'}
    for split, rule, a, to in matched:
        assert g.loc[(split, rule, a, to), 'undecided'] == g.loc[(split, to, a, ''), 'undecided'] > 0
        if rule == 'temperature' and to == 'chip':           # the same sets, by construction
            assert g.loc[(split, rule, a, to), 'hit'] == g.loc[(split, 'chip', a, ''), 'hit']
    assert (g.xs('threshold', level='rule')[['undecided', 'empty']] == 0).all(axis=None)
    assert all(g.loc[k, 'empty'] == 0 for k in g.index if k[1].endswith('_filled'))


def test_missed_water(stage2d, tmp_path):
    X.missed_water(stage2d, tmp_path)
    t = pd.read_csv(tmp_path / 'missed_water_chips.csv')
    wet = t[t.water > 0]
    v = wet[(wet.split == 'valid') & (wet.rule == 'crc')]
    assert set(v.cal_chips) == {HALF['valid'] - 1}
    for a, c in v.groupby('alpha'):
        assert ((c.missed / c.water).sum() + 1) / (len(c) + 1) <= a + 1e-9
    q = t.drop_duplicates(['rule', 'alpha']).set_index(['rule', 'alpha']).q_water
    assert q['crc_dry_zero', 0.1] <= q['crc', 0.1] <= q['crc', 0.05]
    assert (t.missed <= t.water).all() and (t.flagged >= t.water - t.missed).all()


def test_sindh_ranges_and_people_total(stage2d, tmp_path):
    rasterio = pytest.importorskip('rasterio')
    rng, tr = np.random.default_rng(1), rasterio.Affine(10, 0, 350000, 0, -10, 2_960_000)
    b = np.zeros((5, 400, 300), np.int16)
    b[0, :20], b[3, 50:60], b[4, :, 250:] = -32768, 1, 1
    with rasterio.open(tmp_path / 'stack.tif', 'w', driver='GTiff', height=400, width=300, count=5, dtype='int16',
                       crs='EPSG:32642', transform=tr) as f:
        f.write(b)
    step = 1 / 1200
    pop = rng.uniform(0, 20, (120, 120)).astype(np.float32)
    pop[60:, :50] = -99999
    with rasterio.open(tmp_path / 'pop.tif', 'w', driver='GTiff', height=120, width=120, count=1, dtype='float32', nodata=-99999,
                       crs='EPSG:4326', transform=rasterio.Affine(step, 0, 67.47, 0, -step, 26.78)) as f:
        f.write(pop, 1)
    grid, total = X.people_per_pixel(tmp_path / 'pop.tif', 'EPSG:32642', tr, (400, 300))
    assert (grid > 0).any() and (grid == 0).any()
    assert grid.sum(dtype=float) == pytest.approx(total, rel=0.02)

    p = rng.random((400, 300)).astype(np.float16)
    np.save(stage2d / 'sindh_prob_ensemble.npy', p)
    mapped = (b[0] != -32768) & (b[3] != 1) & (b[4] != 1)
    Q = json.loads((stage2d / 'thresholds.json').read_text())
    pd.DataFrame([dict(method=m, alpha=a, zone='all mapped land', km2=mapped.sum() / 1e4,
                       **U.set_summary(U.prediction_sets(p.astype(np.float32), *Q[f'{m}_{a}'])[mapped]))
                  for m in ('mondrian', 'chip') for a in X.ALPHAS]).to_csv(stage2d / 'sindh_zones.csv', index=False)
    X.sindh_ranges(stage2d, tmp_path, tmp_path / 'stack.tif', tmp_path / 'pop.tif')
    t = pd.read_csv(tmp_path / 'sindh_ranges.csv')
    for unit in ('km2', 'people'):
        parts = t[[f'{k}_{unit}' for k in ('water_only', 'undecided', 'dry_only', 'empty')]].sum(axis=1)
        assert np.allclose(parts, t[f'mapped_{unit}'], rtol=1e-6)
