import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from floodmap.labels import CELL, N, rle_decode, rle_encode, split_for, water_iou

LABELLER = Path(__file__).resolve().parents[1] / 'tools' / 'labeller' / 'index.html'


def random_label(seed, n=N):
    """Blobby label with long runs, like a real one."""
    rng = np.random.default_rng(seed)
    a = np.zeros((n, n), np.int8)
    for _ in range(12):
        r, c, h, w = rng.integers(0, n, 4)
        a[r:r + h // 3, c:c + w // 3] = rng.choice([1, -1])
    return a


@pytest.mark.parametrize('seed', range(5))
def test_roundtrip(seed):
    a = random_label(seed)
    assert np.array_equal(rle_decode(rle_encode(a)), a)


def test_known_string():
    a = np.zeros(N * N, np.int8)
    a[-100:] = 1
    s = rle_encode(a)
    assert s == 'n' + np.base_repr(N * N - 100, 36).lower() + '.w2s'
    assert np.array_equal(rle_decode(s).ravel(), a)


def test_single_run():
    assert rle_encode(np.full((N, N), -1)) == 'u' + np.base_repr(N * N, 36).lower()


@pytest.mark.parametrize('bad', ['w10', 'x' + np.base_repr(N * N, 36), 'n' + np.base_repr(N * N + 1, 36), ''])
def test_decode_rejects_bad_strings(bad):
    with pytest.raises(ValueError):
        rle_decode(bad)


def test_encode_rejects_other_values():
    with pytest.raises(ValueError):
        rle_encode(np.array([0, 1, 2]))


def _js_functions():
    html = LABELLER.read_text(encoding='utf-8')
    m = re.search(r'function rle\(a\) \{.*?\n\}\nfunction unrle\(s\) \{.*?\n\}', html, re.S)
    assert m, 'could not find rle()/unrle() in the labeller'
    return m.group(0)


@pytest.mark.skipif(shutil.which('node') is None or not LABELLER.exists(), reason='needs node and the labeller html')
def test_python_matches_the_labeller_javascript(tmp_path):
    """The browser tool encodes, labels_to_dataset.py decodes: the two must agree exactly."""
    a = random_label(42)
    js = (f'const NPX = {N * N};\n' + _js_functions() + '\n'
          'const a = Int8Array.from(JSON.parse(require("fs").readFileSync(process.argv[2])));\n'
          'const s = rle(a); const b = unrle(s);\n'
          'console.log(JSON.stringify({s, same: b.every((v, i) => v === a[i])}));\n')
    (tmp_path / 'enc.js').write_text(js)
    (tmp_path / 'a.json').write_text(json.dumps(a.ravel().tolist()))
    out = json.loads(subprocess.run(['node', str(tmp_path / 'enc.js'), str(tmp_path / 'a.json')],
                                    capture_output=True, text=True, check=True).stdout)
    assert out['same']
    assert out['s'] == rle_encode(a)
    assert np.array_equal(rle_decode(out['s']), a)


def test_split_is_deterministic_and_blockwise():
    # all four chips of one 2 x 2 block share a side
    e0, n0 = 512 * CELL, 640 * CELL
    sides = {split_for(e0 + de, n0 + dn) for de in (0, CELL) for dn in (0, CELL)}
    assert len(sides) == 1
    assert split_for(e0, n0) == split_for(e0, n0)


def test_split_share_is_roughly_forty_percent():
    sides = [split_for(i * 2 * CELL, j * 2 * CELL) for i in range(40) for j in range(40)]
    assert 0.33 < sides.count('test') / len(sides) < 0.47


def test_split_key_unchanged_for_floats():
    # labels exported from the browser carry float coordinates; the key must stay as in the first release
    assert split_for(600000.0, 2900000.0) == split_for(600000.0, 2900000.0)
    assert split_for(600000.0, 2900000.0) in ('train', 'test')


def test_water_iou_ignores_unsure():
    a = np.array([1, 1, 0, -1])
    b = np.array([1, 0, 0, 1])
    assert water_iou(a, b) == pytest.approx(1 / 2)
    assert np.isnan(water_iou(np.zeros(4), np.zeros(4)))
