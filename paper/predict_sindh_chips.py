"""P(water) for the 93 hand-labelling chips, for paper/run_e1.py. Runs in Colab (GPU) with Google Drive mounted.

    python predict_sindh_chips.py /content/drive/MyDrive

Runs the three Stage 2b `post` checkpoints on each chip's own Sentinel-1 image (flood_labelling/), averages P(water) as in
Stage 2d, and writes flood_paper/sindh_chip_probs.npz: chip_id (93,) and p (93, 512, 512) float16. Pixels without radar
are NaN.

BLIND: the chips are still being labelled by hand. This script must never print, plot or score the predictions. It prints
file facts only, and its checks say "ok" or stop.
"""
import hashlib
import io
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

N, CELL, NODATA = 512, 5120, -32768          # as floodmap.labels; repeated so that this file runs on its own in Colab
SEEDS = (0, 1, 2)
S1 = 'https://storage.googleapis.com/sen1floods11/v1.1/data/flood_events/HandLabeled/S1Hand/'


def chip_window(cell, left, top):
    """(row, col) of a chip's upper-left pixel in a 10 m scene whose upper-left corner is (left, top).

    ``cell`` = 'i,j' of the Earth Engine grid: the chip's lower-left corner is (i, j) x 5,120 m.
    """
    e, n = (int(v) * CELL for v in cell.split(','))
    row, col = (top - (n + CELL)) / 10, (e - left) / 10
    if row % 1 or col % 1 or row < 0 or col < 0:
        raise ValueError(f'cell {cell} is not on the pixel grid of the scene')
    return int(row), int(col)


def normalise(x, norm):
    """As in notebooks/stage2d_uncertainty.ipynb: clip, standardise per band, missing pixels to the band mean.

    The checkpoints store four bands (VV, VH after the flood, then before); the `post` models use the first two.
    """
    lo, hi, mean, std = (np.asarray(norm[k], np.float32)[:x.shape[-3]].reshape(-1, 1, 1) for k in ('lo', 'hi', 'mean', 'std'))
    return np.nan_to_num((np.clip(x, lo, hi) - mean) / np.maximum(std, 1e-6), nan=0.0).astype(np.float32)


def read_chips(index, folder):
    """VV and VH in dB, (chips, 2, 512, 512), NaN where the scene has no data."""
    import rasterio
    from rasterio.windows import Window

    def scene(date):
        out = {}
        with rasterio.open(Path(folder) / f'sindh_label_scene_{date.replace("-", "")}.tif') as src:
            assert src.descriptions[:2] == ('VV_x100', 'VH_x100') and src.res == (10, 10)
            for c in index[index.s1_date == date].itertuples():
                row, col = chip_window(c.cell, src.transform.c, src.transform.f)
                a = src.read([1, 2], window=Window(col, row, N, N))
                assert a.shape == (2, N, N), c.chip_id
                out[c.chip_id] = np.where((a == NODATA).any(0), np.nan, a / 100.0).astype(np.float32)
        return out

    with ThreadPoolExecutor(4) as ex:
        chips = {k: v for d in ex.map(scene, sorted(index.s1_date.unique())) for k, v in d.items()}
    return np.stack([chips[c] for c in index.chip_id])


def main(drive):
    import rasterio
    import segmentation_models_pytorch as smp
    import torch
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    drive = Path(drive)

    @torch.no_grad()
    def logits(model, x, batch=8):               # water minus dry, as Stage 2d
        out = []
        for i in range(0, len(x), batch):
            with torch.autocast(dev.type, enabled=dev.type == 'cuda'):
                z = model(torch.from_numpy(x[i:i + batch]).to(dev)).float()
            out.append((z[:, 1] - z[:, 0]).cpu().numpy())
        return np.concatenate(out)

    def fetch(name):
        with urllib.request.urlopen(S1 + name, timeout=120) as r, rasterio.open(io.BytesIO(r.read())) as src:
            return src.read().astype(np.float32)

    index = pd.read_csv(drive / 'flood_labelling' / 'sindh_label_chips_index.csv')
    assert index.chip_id.is_unique and len(index) == 93
    x = read_chips(index, drive / 'flood_labelling')
    names = pd.read_csv(drive / 'flood_stage2d' / 'chips.csv').query("split == 'bolivia'").sort_values('idx').chip
    with ThreadPoolExecutor(8) as ex:
        bolivia = np.stack(list(ex.map(fetch, names)))

    p = np.zeros(x.shape[:1] + x.shape[2:], np.float64)
    for s in SEEDS:
        ck = torch.load(drive / 'flood_stage2b' / f'unet_post_seed{s}.pt', map_location=dev, weights_only=False)
        model = smp.Unet('resnet34', encoder_weights=None, in_channels=2, classes=2).to(dev)
        model.load_state_dict(ck['model'])
        model.eval()
        # the same code on Bolivia must give the logits Stage 2d saved
        gap = np.abs(logits(model, normalise(bolivia, ck['norm'])) - np.load(drive / 'flood_stage2d' / f'logits_seed{s}_bolivia.npy'))
        assert np.quantile(gap, 0.999) < 0.05, f'seed {s} does not reproduce its Stage 2d Bolivia logits'
        p += 1 / (1 + np.exp(-logits(model, normalise(x, ck['norm'])).astype(np.float64))) / len(SEEDS)
        print(f'seed {s}: reproduces the Stage 2d Bolivia logits, Sindh chips done')

    p[np.isnan(x).any(1)] = np.nan
    assert (np.isfinite(p).mean((1, 2)) > 0.99).all() and np.nanmin(p) >= 0 and np.nanmax(p) <= 1
    out = drive / 'flood_paper' / 'sindh_chip_probs.npz'
    out.parent.mkdir(exist_ok=True)
    np.savez_compressed(out, chip_id=index.chip_id.to_numpy(str), p=p.astype(np.float16))
    z = np.load(out)
    assert z['chip_id'].tolist() == index.chip_id.tolist() and z['p'].dtype == np.float16
    print(out, z['p'].shape, f'{out.stat().st_size / 1e6:.0f} MB, sha256', hashlib.sha256(out.read_bytes()).hexdigest()[:16])


if __name__ == '__main__':
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
