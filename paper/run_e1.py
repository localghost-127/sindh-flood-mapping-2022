"""E1: how many hand-labelled Sindh chips restore coverage?

    python paper/run_e1.py labels.json sindh_chip_probs.npz

labels.json           "Export labels" from the labeller (tools/labeller); only chips marked done, first pass, are used
sindh_chip_probs.npz  arrays chip_id (n,) and p (n, 512, 512): the 3-seed ensemble's P(water) on each chip's own
                      Sentinel-1 image, float16 (paper/predict_sindh_chips.py; kept in Drive, flood_paper/)
Writes data/paper/e1_splits.csv and e1_summary.csv. The source thresholds are the Stage 2d ones (Sen1Floods11).
"""
import json
import sys

import numpy as np

from floodmap import recalibration as R
from floodmap import results
from floodmap.labels import CELL, rle_decode

ALPHA = 0.1


def load_chips(labels_path, probs_path):
    recs = [r for r in json.loads(open(labels_path, encoding='utf8').read())['labels']
            if r.get('status') == 'done' and r.get('pass', 'A') == 'A']
    z = np.load(probs_path)
    row = {c: i for i, c in enumerate(z['chip_id'].tolist())}
    missing = [r['chip_id'] for r in recs if r['chip_id'] not in row]
    if missing:
        raise SystemExit(f'no probabilities for {len(missing)} labelled chips: {missing[:5]}')
    p, chips, blocks = z['p'], [], []
    for r in recs:
        y, pc = rle_decode(r['rle']), p[row[r['chip_id']]]
        ok = (y >= 0) & np.isfinite(pc)                # -1 = unsure; NaN = no radar
        if ok.any():
            chips.append((pc[ok], y[ok]))
            # 2 x 2 chip blocks, as labels.split_for: some cells were exported on several dates
            blocks.append(f"{int(r['e'] // (2 * CELL))}_{int(r['n'] // (2 * CELL))}")
    print(f'{len(recs)} finished chips, {len(chips)} with labelled pixels, in {len(set(blocks))} blocks')
    return chips, blocks


def main(labels_path, probs_path, out=results.DATA / 'paper'):
    q = json.loads((results.DATA / 'stage2d' / 'thresholds.json').read_text())
    curve = R.recalibration_curve(*load_chips(labels_path, probs_path), {m: q[f'{m}_{ALPHA}'] for m in R.METHODS},
                                  alpha=ALPHA)
    out.mkdir(parents=True, exist_ok=True)
    curve.to_csv(out / 'e1_splits.csv', index=False)
    s = R.summarise(curve)
    s.to_csv(out / 'e1_summary.csv', index=False)
    print(s.round(3).to_string(index=False))


if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
