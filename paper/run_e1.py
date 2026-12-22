"""E1: how many hand-labelled Sindh chips restore coverage?

    python paper/run_e1.py labels.json sindh_chip_probs.npz

labels.json           "Export labels" from the labeller (tools/labeller); only chips marked done, first pass, are used
sindh_chip_probs.npz  arrays chip_id (n,) and p (n, 512, 512): the 3-seed ensemble's P(water) on each chip's own
                      Sentinel-1 image, float16
Writes data/paper/e1_splits.csv and e1_summary.csv. The source thresholds are the Stage 2d ones (Sen1Floods11).
"""
import json
import sys

import numpy as np

from floodmap import recalibration as R
from floodmap import results
from floodmap.labels import rle_decode

ALPHA = 0.1


def load_chips(labels_path, probs_path):
    recs = [r for r in json.loads(open(labels_path, encoding='utf8').read())['labels']
            if r.get('status') == 'done' and r.get('pass', 'A') == 'A']
    z = np.load(probs_path)
    row = {c: i for i, c in enumerate(z['chip_id'].tolist())}
    missing = [r['chip_id'] for r in recs if r['chip_id'] not in row]
    if missing:
        raise SystemExit(f'no probabilities for {len(missing)} labelled chips: {missing[:5]}')
    p, chips = z['p'], []
    for r in recs:
        y = rle_decode(r['rle'])
        ok = y >= 0                                    # -1 = unsure
        if ok.any():
            chips.append((p[row[r['chip_id']]][ok], y[ok]))
    print(f'{len(recs)} finished chips, {len(chips)} with labelled pixels')
    return chips


def main(labels_path, probs_path, out=results.DATA / 'paper'):
    q = json.loads((results.DATA / 'stage2d' / 'thresholds.json').read_text())
    curve = R.recalibration_curve(load_chips(labels_path, probs_path), {m: q[f'{m}_{ALPHA}'] for m in R.METHODS},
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
