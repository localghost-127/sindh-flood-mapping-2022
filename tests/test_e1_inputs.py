"""paper/run_e1.py from its inputs to its figure: chip windows, and a dry run on fake labels with the real chip layout."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from floodmap import labels, results

PAPER = Path(__file__).resolve().parents[1] / 'paper'


def load(name):
    spec = importlib.util.spec_from_file_location(name, PAPER / f'{name}.py')
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


P = load('predict_sindh_chips')


def test_chip_window():
    assert (P.N, P.CELL) == (labels.N, labels.CELL)
    left, top = 74 * 5120 - 200, 571 * 5120 + 30             # 20 columns left of the chip, 3 rows above it
    assert P.chip_window('74,570', left, top) == (3, 20)
    for bad in ((left + 5, top), (left + 210, top)):          # off the pixel grid; chip starts outside the scene
        with pytest.raises(ValueError, match='pixel grid'):
            P.chip_window('74,570', *bad)


def test_read_chips_takes_the_right_pixels(tmp_path):
    rasterio = pytest.importorskip('rasterio')
    index = pd.read_csv(results.DATA / 'sindh_label_chips_index.csv').query("s1_date == '2022-08-30'").head(3)
    corner = index.cell.str.split(',', expand=True).astype(int) * P.CELL
    left, top = corner[0].min() - 70, corner[1].max() + P.CELL + 40
    h, w = int((top - corner[1].min()) / 10), int((corner[0].max() + P.CELL - left) / 10)
    vv = (np.add.outer(np.arange(h), np.arange(w)) % 30000).astype(np.int16)
    r0, c0 = P.chip_window(index.cell.iloc[0], left, top)
    vv[r0 + 5, c0 + 6] = P.NODATA
    with rasterio.open(tmp_path / 'sindh_label_scene_20220830.tif', 'w', driver='GTiff', height=h, width=w, count=2, dtype='int16',
                       crs='EPSG:32642', transform=rasterio.Affine(10, 0, left, 0, -10, top)) as d:
        d.write(np.stack([vv, np.zeros_like(vv)]))
        d.descriptions = ('VV_x100', 'VH_x100')
    x = P.read_chips(index, tmp_path)
    assert x.shape == (3, 2, 512, 512)
    for xi, cell in zip(x, index.cell):
        r, c = P.chip_window(cell, left, top)
        assert xi[0, 7, 9] == pytest.approx(((r + 7 + c + 9) % 30000) / 100)
    assert np.isnan(x[0, :, 5, 6]).all() and np.isnan(x).sum() == 2         # both bands


def test_normalise_fills_missing_with_the_band_mean():
    norm = dict(lo=[-30, -40, 9], hi=[0, -5, 9], mean=[-10, -20, 9], std=[5, 4, 9])     # further bands are ignored
    x = np.array([[[np.nan, 10, -20]], [[np.nan, -60, -16]]], np.float32)
    assert P.normalise(x, norm).tolist() == [[[0, 2, -2]], [[0, -5, 1]]]


def fake_e1_inputs(folder, chip_ids, labelled=400, seed=0):
    """labels.json and sindh_chip_probs.npz with the real chip positions and invented labels and probabilities."""
    index = pd.read_csv(results.DATA / 'sindh_label_chips_index.csv').set_index('chip_id')
    rng, n2 = np.random.default_rng(seed), labels.N ** 2
    p, recs = np.zeros((len(index), n2), np.float16), []
    for i, (cid, cell) in enumerate(index.cell.items()):
        y = np.full(n2, -1, np.int8)
        y[:labelled] = np.sort(rng.random(labelled) < rng.uniform(0.05, 0.6))
        p[i, :labelled] = 1 / (1 + np.exp(-rng.normal(np.where(y[:labelled] == 1, 1, -2) + rng.normal(0, 0.5), 1)))
        p[i, 0] = np.nan                                     # no radar here
        e, n = (int(v) * labels.CELL for v in cell.split(','))
        rec = dict(chip_id=cid, e=float(e), n=float(n), rle=labels.rle_encode(y))
        recs.append({**rec, 'pass': 'A', 'status': 'done' if cid in chip_ids else 'wip'})
        recs.append({**rec, 'pass': 'B', 'status': 'done'})  # the repeat check must not count as a label
    (folder / 'labels.json').write_text(json.dumps({'labels': recs}), encoding='utf8')
    np.savez(folder / 'p.npz', chip_id=index.index.to_numpy(str), p=p.reshape(-1, labels.N, labels.N))
    return folder / 'labels.json', folder / 'p.npz'


def test_e1_dry_run(tmp_path, monkeypatch):
    pytest.importorskip('matplotlib')
    E, F = load('run_e1'), load('make_figures')
    ids = pd.read_csv(results.DATA / 'sindh_label_chips_index.csv').chip_id
    files = fake_e1_inputs(tmp_path, set(ids[::-1][:60]))
    chips, corners = E.load_chips(*files)
    assert len(chips) == 60 and {len(p) for p, _ in chips} == {399}
    assert all(np.isfinite(p).all() for p, _ in chips)
    curve = E.R.recalibration_curve
    monkeypatch.setattr(E.R, 'recalibration_curve', lambda *a, **k: curve(*a, reps=20, **k))
    E.main(*files, out=tmp_path)
    s = pd.read_csv(tmp_path / 'e1_summary.csv')
    small, large = (E.block_ids(corners, b) for b in E.BLOCKS)
    assert len(set(zip(small, large))) == len(set(small)) > len(set(large))        # large blocks are unions of small ones
    assert {b: d.k.max() for b, d in s.groupby('block_cells')} == {
        b: 60 - 10 - (max(map(i.count, i)) - 1) for b, i in zip(E.BLOCKS, (small, large))}
    bad = s.finite_share < 1
    assert bad[(s.k == 5) & (s.method == 'chip') & (s.labels == 'local')].all()
    assert s.loc[bad, ['coverage', 'set_size_hi']].isna().all(axis=None) and s.loc[~bad, 'coverage'].notna().all()
    F.e1(s.query('block_cells == 2'), tmp_path)
    assert (tmp_path / 'local_labels.pdf').stat().st_size > 0


@pytest.mark.parametrize('n, side, blocks, largest, k', [(93, 2, 41, 5, 79), (55, 2, 31, 4, 42), (93, 4, 14, 11, 73), (55, 4, 14, 9, 37)])
def test_block_table_in_the_notes(n, side, blocks, largest, k):
    ids = sorted(pd.read_csv(results.DATA / 'sindh_label_chips_index.csv').chip_id)[:n]           # the labeller's order
    b = load('run_e1').block_ids([[int(v) * labels.CELL for v in i.split('_')[1].split(',')] for i in ids], side)
    assert (len(set(b)), max(map(b.count, b)), n - 10 - max(map(b.count, b)) + 1) == (blocks, largest, k)
