"""The inputs of paper/run_e1.py: where each labelling chip sits in its radar scene, and how it is read."""
import importlib.util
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
    norm = dict(lo=[-30, -40], hi=[0, -5], mean=[-10, -20], std=[5, 4])
    x = np.array([[[np.nan, 10, -20]], [[np.nan, -60, -16]]], np.float32)
    assert P.normalise(x, norm).tolist() == [[[0, 2, -2]], [[0, -5, 1]]]
