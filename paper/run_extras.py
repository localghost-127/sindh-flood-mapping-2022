"""Per-pixel work for the extra experiments (paper/extra_results.md). Runs in Colab (CPU is enough) with Drive mounted.

    python run_extras.py /content/drive/MyDrive baselines missed_water sindh_ranges

Reads the arrays that Stage 2d left in flood_stage2d/ and writes small tables to flood_paper/, which go to data/paper/:
    baselines_chips.csv      item 3: pixel counts per chip for the conformal sets and the baselines
    missed_water_chips.csv   item 4: missed and flagged pixels per chip under each water threshold
    sindh_ranges.csv         item 5: km2 and people under each kind of set, Sindh box
Uses no Sindh label and no prediction for the hand-labelling chips. Rules fixed in advance: paper/extra_results.md.
"""
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from floodmap import risk as K
from floodmap import uncertainty as U

SEEDS, SPLITS, ALPHAS, METHODS = (0, 1, 2), ('valid', 'test', 'bolivia'), (0.1, 0.05), ('pixel', 'mondrian', 'chip')
MIN_WATER = 5000                         # pixels, as results.stage2d_dependence
WORLDPOP = 'https://data.worldpop.org/GIS/Population/Global_2000_2020/2020/PAK/pak_ppp_2020.tif'


def load_split(d, split):
    """Labelled pixels of one split: chip number, P(water) of the ensemble, spread of the 3 seeds' P(water), label."""
    y = np.load(d / f'labels_{split}.npy')
    ok = y != 255
    seeds = np.stack([U.sigmoid(np.load(d / f'logits_seed{s}_{split}.npy')[ok].astype(np.float32)) for s in SEEDS])
    return dict(ids=np.nonzero(ok)[0], p=seeds.mean(0), spread=seeds.std(0), y=y[ok], n=len(y))


def names(d):
    return {k: g.sort_values('idx').chip.to_numpy() for k, g in pd.read_csv(d / 'chips.csv').groupby('split')}


def tidy(rows, out):
    t = pd.concat(rows, ignore_index=True)
    t[t.pixels > 0].to_csv(out, index=False)
    print(out.name, len(t), 'rows')


def baselines(d, out):
    Q, T = json.loads((d / 'thresholds.json').read_text()), json.loads((d / 'temperature.json').read_text())['ensemble']
    known, chip, rows = pd.read_csv(d / 'conformal.csv').set_index(['method', 'alpha', 'split']), names(d), []
    for split in SPLITS[1:]:
        s = load_split(d, split)
        pt = U.sigmoid(U.logit(s['p']) / T)
        doubt = {'temperature': -np.maximum(pt, 1 - pt), 'spread': s['spread']}        # larger = less certain

        def add(sets, rule, alpha, matched_to=''):
            rows.append(pd.DataFrame(dict(split=split, rule=rule, alpha=alpha, matched_to=matched_to, chip=chip[split],
                                          **K.chip_counts(s['ids'], s['y'], sets, s['n']))))

        for a in ALPHAS:
            add(K.abstain(s['p'], False), 'threshold', a)
            add(K.abstain(s['p'], doubt['temperature'] > -(1 - a)), 'temperature', a)
            for m in METHODS:
                sets = U.prediction_sets(s['p'], *Q[f'{m}_{a}'])
                assert abs(U.set_summary(sets, s['y'])['coverage'] - known.loc[(m, a, split), 'coverage']) < 1e-9, 'not Stage 2d'
                for name, z in ((m, sets), (f'{m}_filled', np.where(sets == U.EMPTY, U.BOTH, sets).astype(np.uint8))):
                    if name != m and not (sets == U.EMPTY).any():
                        continue
                    add(z, name, a)
                    k = int((z == U.BOTH).sum())
                    if k:
                        for b, u in doubt.items():
                            add(K.abstain(s['p'], K.most_uncertain(u, k)), b, a, name)
    tidy(rows, out / 'baselines_chips.csv')


def missed_water(d, out):
    Q, chip, rows = json.loads((d / 'thresholds.json').read_text()), names(d), []
    data = {k: load_split(d, k) for k in SPLITS}
    v = data['valid']
    labelled, water = (np.bincount(v['ids'][m], minlength=v['n']) for m in (slice(None), v['y'] == 1))
    use = {'crc': water > 0, 'crc_dry_zero': labelled > 0, 'crc_big': water >= MIN_WATER}
    for a in ALPHAS:
        q = {k: K.crc_water_threshold(v['ids'], v['p'], v['y'], a, np.flatnonzero(c)) for k, c in use.items()}
        q |= {m: Q[f'{m}_{a}'][0] for m in METHODS}
        q['threshold'] = 0.5
        for (rule, qw), split in ((r, k) for r in q.items() for k in SPLITS):
            s = data[split]
            c = K.chip_counts(s['ids'], s['y'], U.prediction_sets(s['p'], qw, -1), s['n'])        # -1: water or nothing
            rows.append(pd.DataFrame(dict(split=split, rule=rule, alpha=a, q_water=qw, cal_chips=int(use[rule].sum()) if rule in use else 0,
                                          chip=chip[split], pixels=c['pixels'], water=c['water'], missed=c['water'] - c['water_hit'],
                                          flagged=c['flagged'])))
    tidy(rows, out / 'missed_water_chips.csv')


def people_per_pixel(source, crs, transform, shape):
    """WorldPop people on a 10 m grid: each pixel gets its 100 m cell's people x (pixel area / cell area).

    Returns the grid and the people in the WorldPop cells whose centre is inside the grid (as a check on the total).
    """
    import rasterio
    from rasterio.warp import Resampling, reproject, transform as move, transform_bounds
    from rasterio.windows import from_bounds
    h, w = shape
    left, top, px = transform.c, transform.f, transform.a
    box = transform_bounds(crs, 'EPSG:4326', left, top - h * px, left + w * px, top)
    with rasterio.open(source) as src:
        assert src.crs.to_epsg() == 4326
        win = from_bounds(*box, src.transform).round_offsets().round_lengths()
        win = rasterio.windows.Window(win.col_off - 2, win.row_off - 2, win.width + 4, win.height + 4)
        pop, t = src.read(1, window=win).astype(np.float64), src.window_transform(win)
        pop[(pop == src.nodata) | ~np.isfinite(pop) | (pop < 0)] = 0
    lon, lat = t.c + t.a * (np.arange(pop.shape[1]) + 0.5), t.f + t.e * (np.arange(pop.shape[0]) + 0.5)
    f = np.radians(lat)                                                          # metres per degree, WGS84 series
    cell = ((111132.954 - 559.822 * np.cos(2 * f) + 1.175 * np.cos(4 * f)) * abs(t.e)
            * (111412.84 * np.cos(f) - 93.5 * np.cos(3 * f)) * t.a)
    grid = np.zeros(shape, np.float32)
    reproject((pop / cell[:, None] * px * abs(transform.e)).astype(np.float32), grid, src_transform=t, src_crs='EPSG:4326',
              dst_transform=transform, dst_crs=crs, resampling=Resampling.nearest)
    e, n = move('EPSG:4326', crs, *(a.ravel() for a in np.meshgrid(lon, lat)))
    e, n = np.asarray(e), np.asarray(n)
    inside = (e > left) & (e < left + w * px) & (n < top) & (n > top - h * px)
    return grid, float(pop.ravel()[inside].sum())


def sindh_ranges(d, out, stack=None, worldpop=None):
    import rasterio
    if worldpop is None:                                                        # the server allows whole-file downloads only
        worldpop = Path('pak_ppp_2020.tif')
        if not worldpop.exists():
            urllib.request.urlretrieve(WORLDPOP, 'pak_ppp_2020.part')
            Path('pak_ppp_2020.part').rename(worldpop)
    with rasterio.open(stack or d.parent / 'flood_stage2' / 'sindh_unet_input_2022.tif') as src:
        b, crs, tr = src.read([1, 4, 5]), src.crs, src.transform
    valid = b[0] != -32768
    mapped = valid & (b[1] != 1) & (b[2] != 1)                                  # as Stage 2d: no permanent water, no slopes
    px_km2 = abs(tr.a * tr.e) / 1e6
    p = np.load(d / 'sindh_prob_ensemble.npy').astype(np.float32)
    people, total = people_per_pixel(worldpop, crs, tr, valid.shape)
    assert abs(people.sum(dtype=np.float64) / total - 1) < 0.01, 'people lost in regridding'
    Q, zones = json.loads((d / 'thresholds.json').read_text()), pd.read_csv(d / 'sindh_zones.csv').set_index(['method', 'alpha', 'zone'])
    rows = [dict(rule='threshold', alpha=np.nan, **K.km2_and_people(K.abstain(p, False), mapped, people, px_km2))]
    for m in ('mondrian', 'chip'):
        for a in ALPHAS:
            r = K.km2_and_people(U.prediction_sets(p, *Q[f'{m}_{a}']), mapped, people, px_km2)
            z = zones.loc[(m, a, 'all mapped land')]
            assert abs(r['undecided_km2'] - z.uncertain * z.km2) < 0.01 and abs(r['water_only_km2'] - z.water_only * z.km2) < 0.01
            rows.append(dict(rule=m, alpha=a, **r))
    t = pd.DataFrame(rows).assign(mapped_km2=mapped.sum() * px_km2, mapped_people=people[mapped].sum(dtype=np.float64),
                                  box_people=people[valid].sum(dtype=np.float64))
    t.to_csv(out / 'sindh_ranges.csv', index=False)
    print('sindh_ranges.csv', len(t), 'rows')


if __name__ == '__main__':
    if len(sys.argv) < 3 or not set(sys.argv[2:]) <= {'baselines', 'missed_water', 'sindh_ranges'}:
        sys.exit(__doc__)
    drive = Path(sys.argv[1])
    (drive / 'flood_paper').mkdir(exist_ok=True)
    for step in sys.argv[2:]:
        globals()[step](drive / 'flood_stage2d', drive / 'flood_paper')
