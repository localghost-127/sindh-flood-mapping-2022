"""Recompute every headline number that can be derived from the files in data/, and check it against the README.

    python -m floodmap.results          # print the numbers and check them
    python -m floodmap.results --json   # machine-readable

Numbers that need a GPU or Earth Engine (U-Net training, scoring against UNOSAT in Earth Engine) can't be recomputed
here; their result tables are checked instead (data/stage2b/*.csv, data/stage2d/*). The expected values live in EXPECTED below and are
the ones quoted in README.md and notes/.
"""
from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[2] / 'data'

# value quoted in README/notes, tolerance. Keep in sync with the text.
EXPECTED = {
    'stage1_peak_km2': (3863, 1),
    'stage1_peak_window_start': ('2022-08-30', None),
    'stage1_last_window_km2': (967, 1),
    'stage1_last_share_of_peak': (0.25, 0.01),
    'stage2b_test_iou_post': (0.676, 0.001),
    'stage2b_test_iou_postpre': (0.683, 0.001),
    'stage2b_bolivia_iou_post': (0.564, 0.001),
    'stage2b_bolivia_iou_postpre': (0.631, 0.001),
    'stage2b_pakistan_iou_post': (0.382, 0.001),
    'stage2b_pakistan_iou_postpre': (0.291, 0.001),
    'stage2b_sindh_iou_post': (0.823, 0.001),
    'stage2b_sindh_iou_postpre': (0.807, 0.001),
    # Stage 2d: calibration and conformal (data/stage2d, notes/stage2d.md)
    'stage2d_temperature_ensemble': (1.17, 0.001),
    'stage2d_ensemble_test_iou': (0.691, 0.001),
    'stage2d_ece_test_raw': (0.018, 0.001),
    'stage2d_ece_test_scaled': (0.013, 0.001),
    'stage2d_ece_bolivia_raw': (0.032, 0.001),
    'stage2d_ece_bolivia_scaled': (0.025, 0.001),
    'stage2d_ece_pakistan_raw': (0.076, 0.001),
    'stage2d_ece_pakistan_scaled': (0.066, 0.001),
    'stage2d_pixel90_test_coverage': (0.9, 0.001),
    'stage2d_pixel90_test_water_coverage': (0.679, 0.001),
    'stage2d_pixel90_test_chips_reaching': (0.64, 0.001),
    'stage2d_mondrian90_test_water_coverage': (0.892, 0.001),
    'stage2d_mondrian90_bolivia_water_coverage': (0.877, 0.001),
    'stage2d_mondrian90_pakistan_water_coverage': (0.63, 0.001),
    'stage2d_chip90_test_chips_reaching': (0.899, 0.001),
    'stage2d_chip90_bolivia_chips_reaching': (0.733, 0.001),
    'stage2d_mondrian95_test_water_coverage': (0.94, 0.001),
    'stage2d_mondrian95_pakistan_water_coverage': (0.773, 0.001),
    'stage2d_mondrian95_test_uncertain': (0.06, 0.001),
    'stage2d_mondrian95_pakistan_uncertain': (0.126, 0.001),
    'stage2d_sindh_mondrian95_land_uncertain': (0.098, 0.001),
    'stage2d_sindh_mondrian95_unet_only_uncertain': (0.0, 0.001),
    'stage2d_sindh_mondrian95_dry_coverage': (0.609, 0.001),
    'stage2d_sindh_chip95_land_uncertain': (0.267, 0.001),
    'stage2d_sindh_chip95_unet_only_uncertain': (0.636, 0.001),
    'stage2d_sindh_chip95_agree_water_uncertain': (0.128, 0.001),
    'stage2d_sindh_chip95_unet_not_cd_uncertain': (0.566, 0.001),
    'stage2d_sindh_chip95_coverage': (0.96, 0.001),
    # Stage 2d: chip-level bootstrap intervals (Monte Carlo, so ± 0.01) and Stage 2 zones on the Sindh map
    'stage2d_mondrian90_pakistan_water_ci_lo': (0.45, 0.01),
    'stage2d_mondrian90_pakistan_water_ci_hi': (0.95, 0.01),
    'stage2d_mondrian90_bolivia_water_ci_lo': (0.76, 0.01),
    'stage2d_mondrian90_bolivia_water_ci_hi': (0.94, 0.01),
    'stage2d_pixel90_test_water_ci_lo': (0.53, 0.01),
    'stage2d_pixel90_test_water_ci_hi': (0.8, 0.01),
    'stage2d_pixel90_bolivia_ci_lo': (0.72, 0.01),
    'stage2d_pixel90_bolivia_ci_hi': (0.9, 0.01),
    'stage2d_chip90_test_reach_ci_lo': (0.83, 0.01),
    'stage2d_chip90_test_reach_ci_hi': (0.96, 0.01),
    'stage2d_sindh_mondrian95_whole_box_uncertain': (0.098, 0.001),
    'stage2d_sindh_mondrian95_riverbed_uncertain': (0.094, 0.001),
    'stage2d_sindh_mondrian95_foothills_uncertain': (0.161, 0.001),
    'stage2d_sindh_mondrian95_centre_uncertain': (0.102, 0.001),
    'stage2d_sindh_chip95_whole_box_uncertain': (0.267, 0.001),
    'stage2d_sindh_chip95_riverbed_uncertain': (0.219, 0.001),
    'stage2d_sindh_chip95_foothills_uncertain': (0.479, 0.001),
    'stage2d_sindh_chip95_centre_uncertain': (0.372, 0.001),
    'stage2d_pixel90_test_ci_lo': (0.87, 0.01),
    'stage2d_pixel90_test_ci_hi': (0.92, 0.01),
    'stage2d_mondrian90_test_water_ci_lo': (0.82, 0.01),
    'stage2d_mondrian90_test_water_ci_hi': (0.94, 0.01),
    'stage2d_sindh_mondrian95_disagree_uncertain': (0.07, 0.001),
    'stage2d_sindh_mondrian95_agree_uncertain': (0.096, 0.001),
    'stage2d_sindh_chip95_disagree_uncertain': (0.675, 0.001),
    'stage2d_sindh_chip95_agree_uncertain': (0.218, 0.001),
    'stage2d_sindh_mondrian90_land_empty': (0.076, 0.001),
    'stage2d_pakistan_largest_chip_water_share': (0.864, 0.001),
    # Stage 2d: dependence between pixels of one chip (paper/)
    'stage2d_pixel90_test_icc': (0.181, 0.001),
    'stage2d_pixel90_test_icc_water': (0.539, 0.001),
    'stage2d_pixel90_test_effective_pixels': (466, 1),
    'stage2d_pixel90_test_effective_water_pixels': (41, 1),
    'stage2d_chip_minus_pixel90_test_water': (0.156, 0.001),
    'stage2d_mondrian_minus_chip90_test_water': (0.057, 0.001),
    'stage2d_pixel90_test_water_chips_reaching': (0.145, 0.001),
    'stage2d_mondrian90_test_water_chips_reaching': (0.41, 0.001),
    'stage2d_chip90_test_water_chips_reaching': (0.289, 0.001),
    # Extra experiments of the paper (data/paper, paper/extra_results.md)
    'paper_threshold_test_water_coverage': (0.812, 0.001),
    'paper_threshold90_test_mean_missed': (0.398, 0.001),
    'paper_threshold90_test_chips_over': (60, 0),
    'paper_threshold90_test_area_ratio': (0.987, 0.001),
    'paper_crc90_test_mean_missed': (0.078, 0.001),
    'paper_crc90_test_chips_over': (17, 0),
    'paper_crc90_test_area_ratio': (3.237, 0.001),
    'paper_pixel90_minus_threshold_test_water': (-0.133, 0.001),
    'paper_mondrian95_minus_temperature_test_water': (0.048, 0.001),
    'paper_mondrian95_minus_temperature_test_dry': (-0.036, 0.001),
    'paper_chip95_minus_spread_test_water': (0.006, 0.001),
    'paper_threshold_bolivia_water_coverage': (0.712, 0.001),
    'paper_threshold90_bolivia_mean_missed': (0.454, 0.001),
    'paper_threshold90_bolivia_chips_over': (11, 0),
    'paper_threshold90_bolivia_area_ratio': (0.964, 0.001),
    'paper_crc90_bolivia_mean_missed': (0.137, 0.001),
    'paper_crc90_bolivia_chips_over': (3, 0),
    'paper_crc90_bolivia_area_ratio': (3.229, 0.001),
    'paper_pixel90_minus_threshold_bolivia_water': (-0.287, 0.001),
    'paper_mondrian95_minus_temperature_bolivia_water': (0.127, 0.001),
    'paper_mondrian95_minus_temperature_bolivia_dry': (-0.064, 0.001),
    'paper_chip95_minus_spread_bolivia_water': (-0.01, 0.001),
    'paper_sindh_mondrian95_lower_km2': (3136, 1),
    'paper_sindh_mondrian95_lower_people_millions': (1.22, 0.01),
    'paper_sindh_mondrian95_upper_km2': (3581, 1),
    'paper_sindh_mondrian95_upper_people_millions': (1.51, 0.01),
    'paper_sindh_chip95_lower_km2': (2192, 1),
    'paper_sindh_chip95_lower_people_millions': (0.71, 0.01),
    'paper_sindh_chip95_upper_km2': (3409, 1),
    'paper_sindh_chip95_upper_people_millions': (1.39, 0.01),
    'paper_sindh_threshold_km2': (2732, 1),
    'stage4_peak_people_millions': (1.20, 0.005),
    'stage4_peak_window_start': ('2022-09-11', None),
    'stage4_people_ge8_windows_thousands': (429, 1),
    'stage4_dadu_ge8_windows_thousands': (265, 1),
    # Stage 4 area runs consistently above Stage 1 (Stage 1 measured at 30 m; see notes/stage4.md)
    'stage4_area_vs_stage1_rel_diff_from_peak_max': (0.040, 0.001),
    'stage4_area_vs_stage1_rel_diff_all_max': (0.107, 0.001),
    'stage4_area_vs_stage1_always_higher': (True, None),
}


def stage1() -> dict:
    a = pd.read_csv(DATA / 'sindh_flood_area_by_window_2022.csv')
    pk = a.loc[a.area_km2.idxmax()]
    last = a.iloc[-1]
    return dict(stage1_peak_km2=round(float(pk.area_km2)), stage1_peak_window_start=pk.start,
                stage1_last_window_km2=round(float(last.area_km2)),
                stage1_last_share_of_peak=round(float(last.area_km2 / pk.area_km2), 3))


def stage2b() -> dict:
    r = pd.read_csv(DATA / 'stage2b' / 'labelled_scores.csv')
    m = r.groupby(['split', 'variant']).IoU.mean()
    ev = pd.read_csv(DATA / 'stage2b' / 'per_event.csv').set_index('event')
    sd = pd.read_csv(DATA / 'stage2b' / 'sindh_vs_unosat.csv').set_index('method')
    return dict(stage2b_test_iou_post=round(m['test', 'post'], 3), stage2b_test_iou_postpre=round(m['test', 'post+pre'], 3),
                stage2b_bolivia_iou_post=round(m['bolivia', 'post'], 3),
                stage2b_bolivia_iou_postpre=round(m['bolivia', 'post+pre'], 3),
                stage2b_pakistan_iou_post=float(ev.loc['Pakistan', 'IoU_post']),
                stage2b_pakistan_iou_postpre=float(ev.loc['Pakistan', 'IoU_post+pre']),
                stage2b_sindh_iou_post=float(sd.loc['U-Net post', 'IoU']),
                stage2b_sindh_iou_postpre=float(sd.loc['U-Net post+pre', 'IoU']))


def stage2d() -> dict:
    d = DATA / 'stage2d'
    cal = pd.read_csv(d / 'calibration.csv').query("model == 'ensemble'").set_index(['split', 'calibrated'])
    cf = pd.read_csv(d / 'conformal.csv').set_index(['method', 'alpha', 'split'])
    zn = pd.read_csv(d / 'sindh_zones.csv').set_index(['method', 'alpha', 'zone'])
    sv = pd.read_csv(d / 'sindh_vs_unosat.csv').query("what == 'conformal vs UNOSAT'").set_index(['method', 'alpha'])
    T = json.loads((d / 'temperature.json').read_text())
    r = lambda x: round(float(x), 3)
    out = dict(stage2d_temperature_ensemble=r(T['ensemble']), stage2d_ensemble_test_iou=r(cal.loc[('test', False), 'IoU']))
    for sp in ('test', 'bolivia', 'pakistan'):
        out[f'stage2d_ece_{sp}_raw'] = r(cal.loc[(sp, False), 'ECE'])
        out[f'stage2d_ece_{sp}_scaled'] = r(cal.loc[(sp, True), 'ECE'])
    out.update(
        stage2d_pixel90_test_coverage=r(cf.loc[('pixel', 0.1, 'test'), 'coverage']),
        stage2d_pixel90_test_water_coverage=r(cf.loc[('pixel', 0.1, 'test'), 'coverage_water']),
        stage2d_pixel90_test_chips_reaching=r(cf.loc[('pixel', 0.1, 'test'), 'chips_reaching_target']),
        stage2d_mondrian90_test_water_coverage=r(cf.loc[('mondrian', 0.1, 'test'), 'coverage_water']),
        stage2d_mondrian90_bolivia_water_coverage=r(cf.loc[('mondrian', 0.1, 'bolivia'), 'coverage_water']),
        stage2d_mondrian90_pakistan_water_coverage=r(cf.loc[('mondrian', 0.1, 'pakistan'), 'coverage_water']),
        stage2d_chip90_test_chips_reaching=r(cf.loc[('chip', 0.1, 'test'), 'chips_reaching_target']),
        stage2d_chip90_bolivia_chips_reaching=r(cf.loc[('chip', 0.1, 'bolivia'), 'chips_reaching_target']),
        stage2d_mondrian95_test_water_coverage=r(cf.loc[('mondrian', 0.05, 'test'), 'coverage_water']),
        stage2d_mondrian95_pakistan_water_coverage=r(cf.loc[('mondrian', 0.05, 'pakistan'), 'coverage_water']),
        stage2d_mondrian95_test_uncertain=r(cf.loc[('mondrian', 0.05, 'test'), 'uncertain']),
        stage2d_mondrian95_pakistan_uncertain=r(cf.loc[('mondrian', 0.05, 'pakistan'), 'uncertain']),
        stage2d_sindh_mondrian95_land_uncertain=r(zn.loc[('mondrian', 0.05, 'all mapped land'), 'uncertain']),
        stage2d_sindh_mondrian95_unet_only_uncertain=r(zn.loc[('mondrian', 0.05, 'vs UNOSAT: U-Net only (false alarm?)'), 'uncertain']),
        stage2d_sindh_mondrian95_dry_coverage=r(sv.loc[('mondrian', 0.05), 'coverage_dry']),
        stage2d_sindh_chip95_land_uncertain=r(zn.loc[('chip', 0.05, 'all mapped land'), 'uncertain']),
        stage2d_sindh_chip95_unet_only_uncertain=r(zn.loc[('chip', 0.05, 'vs UNOSAT: U-Net only (false alarm?)'), 'uncertain']),
        stage2d_sindh_chip95_agree_water_uncertain=r(zn.loc[('chip', 0.05, 'vs UNOSAT: agree water'), 'uncertain']),
        stage2d_sindh_chip95_unet_not_cd_uncertain=r(zn.loc[('chip', 0.05, 'U-Net water, change detection dry'), 'uncertain']),
        stage2d_sindh_chip95_coverage=r(sv.loc[('chip', 0.05), 'coverage']),
    )
    return out


@lru_cache          # bootstraps: compute once per run; callers must not change the table
def stage2d_intervals() -> pd.DataFrame:
    """Chip-level bootstrap 95% intervals for coverage, water coverage and share of chips reaching the target."""
    from .uncertainty import chip_bootstrap
    c = pd.read_csv(DATA / 'stage2d' / 'conformal_chips.csv').query("split != 'valid'")
    c = c.assign(water_px=c.pixels * c.water_share)
    c = c.assign(water_hit=c.coverage_water.fillna(0) * c.water_px, hit=c.coverage * c.pixels)
    rows = []
    for (m, a, sp), d in c.groupby(['method', 'alpha', 'split']):
        reach = (d.coverage >= 1 - a).astype(float)
        row = dict(method=m, alpha=a, split=sp, chips=len(d))
        for name, h, t in (('coverage', d.hit, d.pixels), ('coverage_water', d.water_hit, d.water_px),
                           ('chips_reaching_target', reach, np.ones(len(d)))):
            row[name] = float(h.sum() / t.sum())
            row[f'{name}_lo'], row[f'{name}_hi'] = chip_bootstrap(h, t)
        rows.append(row)
    return pd.DataFrame(rows)


def stage2d_zones() -> pd.DataFrame:
    """Set shares inside the three Stage 2 zones (gee/measure_sentinel2_agreement.js), on the downsampled Sindh grid."""
    d = DATA / 'stage2d'
    z = np.load(d / 'sindh_sets_small.npz')
    win = json.loads((d / 'sindh_zone_windows.json').read_text())['zones']
    rows = []
    for key in (k for k in z.files if k != 'step'):
        m, a = key.rsplit('_', 1)
        for zone, w in [('whole box', None), *win.items()]:
            g = z[key] if w is None else z[key][w['rows'][0]:w['rows'][1], w['cols'][0]:w['cols'][1]]
            land = g[g <= 3]                              # 4 permanent water, 5 steep, 255 outside: not mapped
            rows.append(dict(method=m, alpha=float(a), zone=zone, pixels=land.size,
                             **{k: float((land == v).mean()) for k, v in (('water_only', 1), ('dry_only', 2),
                                                                          ('uncertain', 3), ('empty', 0))}))
    return pd.DataFrame(rows)


def stage2d_extra() -> dict:
    ci = stage2d_intervals().set_index(['method', 'alpha', 'split'])
    zn = stage2d_zones().set_index(['method', 'alpha', 'zone'])
    r2 = lambda x: round(float(x), 2)
    out = {}
    for (m, a, sp, col, name) in (('mondrian', 0.1, 'pakistan', 'coverage_water', 'mondrian90_pakistan_water'),
                                  ('mondrian', 0.1, 'bolivia', 'coverage_water', 'mondrian90_bolivia_water'),
                                  ('pixel', 0.1, 'test', 'coverage_water', 'pixel90_test_water'),
                                  ('pixel', 0.1, 'bolivia', 'coverage', 'pixel90_bolivia'),
                                  ('chip', 0.1, 'test', 'chips_reaching_target', 'chip90_test_reach')):
        out[f'stage2d_{name}_ci_lo'] = r2(ci.loc[(m, a, sp), f'{col}_lo'])
        out[f'stage2d_{name}_ci_hi'] = r2(ci.loc[(m, a, sp), f'{col}_hi'])
    for m, a, sp, col, name in (('pixel', 0.1, 'test', 'coverage', 'pixel90_test'),
                                ('mondrian', 0.1, 'test', 'coverage_water', 'mondrian90_test_water')):
        out[f'stage2d_{name}_ci_lo'] = r2(ci.loc[(m, a, sp), f'{col}_lo'])
        out[f'stage2d_{name}_ci_hi'] = r2(ci.loc[(m, a, sp), f'{col}_hi'])
    # Sindh: share uncertain where the U-Net disagrees with UNOSAT (either way) vs where they agree (water or dry)
    sz = pd.read_csv(DATA / 'stage2d' / 'sindh_zones.csv').set_index(['method', 'alpha', 'zone'])
    pool = lambda m, zs: float(sum(sz.loc[(m, 0.05, z), 'km2'] * sz.loc[(m, 0.05, z), 'uncertain'] for z in zs)
                               / sum(sz.loc[(m, 0.05, z), 'km2'] for z in zs))
    dis = ('vs UNOSAT: U-Net only (false alarm?)', 'vs UNOSAT: UNOSAT only (miss?)')
    agr = ('vs UNOSAT: agree water', 'vs UNOSAT: agree dry')
    for m in ('mondrian', 'chip'):
        out[f'stage2d_sindh_{m}95_disagree_uncertain'] = round(pool(m, dis), 3)
        out[f'stage2d_sindh_{m}95_agree_uncertain'] = round(pool(m, agr), 3)
    out['stage2d_sindh_mondrian90_land_empty'] = round(float(sz.loc[('mondrian', 0.1, 'all mapped land'), 'empty']), 3)
    c = pd.read_csv(DATA / 'stage2d' / 'conformal_chips.csv').query("split == 'pakistan' and method == 'pixel' and alpha == 0.1")
    w = c.pixels * c.water_share
    out['stage2d_pakistan_largest_chip_water_share'] = round(float(w.max() / w.sum()), 3)
    for m in ('mondrian', 'chip'):
        for zone in ('whole box', 'riverbed', 'foothills', 'centre'):
            out[f'stage2d_sindh_{m}95_{zone.replace(" ", "_")}_uncertain'] = round(float(zn.loc[(m, 0.05, zone), 'uncertain']), 3)
    return out


@lru_cache
def stage2d_dependence(reps: int = 2000, seed: int = 0, min_water: int = 5000) -> pd.DataFrame:
    """How alike pixels of one chip are in being covered or not: intraclass correlation and the number of independent
    pixels with the same information (95% chip bootstrap), for all pixels and for water; and the share of chips whose
    *water* pixels reach target, over chips with any water and over chips with at least ``min_water`` water pixels."""
    from .uncertainty import chip_bootstrap, effective_pixels, icc
    c = pd.read_csv(DATA / 'stage2d' / 'conformal_chips.csv').query("split in ('test', 'bolivia')")
    rows = []
    for (m, a, sp), d in c.groupby(['method', 'alpha', 'split']):
        n, w = d.pixels.to_numpy(float), (d.pixels * d.water_share).to_numpy()
        hit, whit = d.coverage.to_numpy() * n, d.coverage_water.fillna(0).to_numpy() * w
        row = dict(method=m, alpha=a, split=sp)
        for name, h, t in (('icc', hit, n), ('icc_water', whit, w)):
            idx = np.random.default_rng(seed).integers(0, len(d), (reps, len(d)))
            row[name] = icc(h, t)
            boot = np.array([icc(h[i], t[i]) for i in idx])
            row[f'{name}_lo'], row[f'{name}_hi'] = np.quantile(boot, [0.025, 0.975])
            eff = name.replace('icc', 'effective_pixels')
            row[eff] = effective_pixels(t, row[name])
            row[f'{eff}_lo'], row[f'{eff}_hi'] = np.quantile([effective_pixels(t[i], r) for i, r in zip(idx, boot)],
                                                             [0.025, 0.975])
        has = w > 0
        reach = (d.coverage_water[has] >= 1 - a).astype(float)
        row['water_chips'], row['water_chips_reaching'] = int(has.sum()), float(reach.mean())
        row['water_chips_reaching_lo'], row['water_chips_reaching_hi'] = chip_bootstrap(reach, np.ones(len(reach)))
        big = w[has] >= min_water
        row['big_water_chips'], row['big_water_chips_reaching'] = int(big.sum()), float(reach[big].mean())
        row['big_water_chips_reaching_lo'], row['big_water_chips_reaching_hi'] = chip_bootstrap(reach[big], np.ones(big.sum()))
        rows.append(row)
    return pd.DataFrame(rows)


def stage2d_paired(better: str, worse: str, alpha: float = 0.1, split: str = 'test', reps: int = 5000, seed: int = 0):
    """Water coverage of one calibration minus another on the same chips: (difference, lo, hi), paired chip bootstrap."""
    c = pd.read_csv(DATA / 'stage2d' / 'conformal_chips.csv').query('split == @split and alpha == @alpha')
    a, b = (c[c.method == m].set_index('chip') for m in (better, worse))
    b = b.loc[a.index]
    w = (a.pixels * a.water_share).to_numpy()
    d = (a.coverage_water.fillna(0) - b.coverage_water.fillna(0)).to_numpy() * w
    idx = np.random.default_rng(seed).integers(0, len(w), (reps, len(w)))
    lo, hi = np.quantile(d[idx].sum(1) / w[idx].sum(1), [0.025, 0.975])
    return float(d.sum() / w.sum()), float(lo), float(hi)


def stage2d_dependence_headline() -> dict:
    r = stage2d_dependence().set_index(['method', 'alpha', 'split'])
    p = r.loc[('pixel', 0.1, 'test')]
    out = dict(stage2d_pixel90_test_icc=round(float(p.icc), 3), stage2d_pixel90_test_icc_ci_lo=round(float(p.icc_lo), 2),
               stage2d_pixel90_test_icc_ci_hi=round(float(p.icc_hi), 2),
               stage2d_pixel90_test_icc_water=round(float(p.icc_water), 3),
               stage2d_pixel90_test_effective_pixels=round(float(p.effective_pixels)),
               stage2d_pixel90_test_effective_water_pixels=round(float(p.effective_pixels_water)),
               stage2d_chip_minus_pixel90_test_water=round(stage2d_paired('chip', 'pixel')[0], 3),
               stage2d_mondrian_minus_chip90_test_water=round(stage2d_paired('mondrian', 'chip')[0], 3))
    for m in ('pixel', 'mondrian', 'chip'):
        out[f'stage2d_{m}90_test_water_chips_reaching'] = round(float(r.loc[(m, 0.1, 'test'), 'water_chips_reaching']), 3)
    return out


@lru_cache
def paper_baselines() -> pd.DataFrame:
    """Conformal sets and baselines (data/paper/baselines_chips.csv): shares and coverage with 95% chip-bootstrap intervals.

    Index: split, alpha, rule, matched_to ('' or the conformal version whose number of undecided pixels was copied).
    ``chips_reaching`` and ``water_chips_reaching``: share of chips (of chips with water) with coverage >= 1 - alpha.
    """
    from .uncertainty import chip_bootstrap
    c = pd.read_csv(DATA / 'paper' / 'baselines_chips.csv', keep_default_na=False)
    rows = []
    for (sp, a, rule, to), d in c.groupby(['split', 'alpha', 'rule', 'matched_to']):
        w, one = d[d.water > 0], lambda x: np.ones(len(x))
        row = dict(split=sp, alpha=a, rule=rule, matched_to=to, chips=len(d), water_chips=len(w),
                   undecided=d.undecided.sum() / d.pixels.sum(), empty=d['empty'].sum() / d.pixels.sum())
        for name, h, t in (('coverage', d.hit, d.pixels), ('coverage_water', d.water_hit, d.water),
                           ('coverage_dry', d.hit - d.water_hit, d.pixels - d.water),
                           ('chips_reaching', d.hit / d.pixels >= 1 - a, one(d)),
                           ('water_chips_reaching', w.water_hit / w.water >= 1 - a, one(w))):
            row[name] = float(h.sum() / t.sum())
            row[f'{name}_lo'], row[f'{name}_hi'] = chip_bootstrap(h, t)
        rows.append(row)
    return pd.DataFrame(rows).set_index(['split', 'alpha', 'rule', 'matched_to']).sort_index()


def paper_baseline_gain(rule: str, baseline: str, alpha: float, split: str = 'test', what: str = 'water', reps: int = 5000,
                        seed: int = 0):
    """Coverage of a conformal version minus a baseline, on the same chips: (difference, lo, hi), paired chip bootstrap.

    The baseline is the one matched to ``rule``, or the plain threshold. ``what``: 'water', 'dry' or 'all' pixels.
    """
    c = pd.read_csv(DATA / 'paper' / 'baselines_chips.csv', keep_default_na=False).query('split == @split and alpha == @alpha')
    a = c[(c.rule == rule) & (c.matched_to == '')].set_index('chip')
    b = c[(c.rule == baseline) & (c.matched_to == ('' if baseline == 'threshold' else rule))].set_index('chip').loc[a.index]
    pick = {'water': lambda d: d.water_hit, 'dry': lambda d: d.hit - d.water_hit, 'all': lambda d: d.hit}[what]
    n = {'water': a.water, 'dry': a.pixels - a.water, 'all': a.pixels}[what].to_numpy()
    d = (pick(a) - pick(b)).to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(n), (reps, len(n)))
    lo, hi = np.quantile(d[idx].sum(1) / n[idx].sum(1), [0.025, 0.975])
    return float(d.sum() / n.sum()), float(lo), float(hi)


@lru_cache
def paper_missed_water(min_water: int = 5000) -> pd.DataFrame:
    """Share of a chip's water that is missed, over chips with water (data/paper/missed_water_chips.csv).

    ``mean_missed``: mean over chips, the quantity conformal risk control targets, with a 95% chip-bootstrap interval.
    ``over``: chips whose own missed share exceeds alpha. ``area_ratio``: area with water in the set / labelled water area,
    over all chips of the split, chips without water included. ``_big``: chips with at least ``min_water`` water pixels.
    """
    from .uncertainty import chip_bootstrap
    c = pd.read_csv(DATA / 'paper' / 'missed_water_chips.csv')
    rows = []
    for (sp, a, rule), d in c.groupby(['split', 'alpha', 'rule']):
        w = d[d.water > 0]
        loss = (w.missed / w.water).to_numpy()
        over = (loss > a + 1e-12).astype(float)
        big = w.water.to_numpy() >= min_water
        row = dict(split=sp, alpha=a, rule=rule, q_water=d.q_water.iloc[0], cal_chips=int(d.cal_chips.iloc[0]), chips=len(d),
                   water_chips=len(w), mean_missed=loss.mean(), over=int(over.sum()), over_share=over.mean(),
                   pooled_missed=w.missed.sum() / w.water.sum(), area_share=d.flagged.sum() / d.pixels.sum(),
                   water_share=d.water.sum() / d.pixels.sum(), area_ratio=d.flagged.sum() / d.water.sum())
        row.update(big_chips=int(big.sum()), mean_missed_big=loss[big].mean(), over_big=int(over[big].sum()))
        for name, h, t in (('mean_missed', loss, np.ones(len(w))), ('over_share', over, np.ones(len(w))),
                           ('mean_missed_big', loss[big], np.ones(big.sum())), ('over_share_big', over[big], np.ones(big.sum())), ('area_ratio', d.flagged, d.water)):
            row[f'{name}_lo'], row[f'{name}_hi'] = chip_bootstrap(h, t)
        rows.append(row)
    return pd.DataFrame(rows).set_index(['split', 'alpha', 'rule']).sort_index()


@lru_cache
def paper_ranges() -> pd.DataFrame:
    """Sindh box: km2 and people where the set is {water} (lower) and {water} or undecided (upper). Sums over sets, not an
    interval for the area. The plain threshold has one value. Index: rule, alpha (0 for the threshold)."""
    r = pd.read_csv(DATA / 'paper' / 'sindh_ranges.csv').fillna({'alpha': 0}).set_index(['rule', 'alpha'])
    out = pd.DataFrame({f'{side}_{u}': r[f'water_only_{u}'] + (r[f'undecided_{u}'] if side == 'upper' else 0)
                        for u in ('km2', 'people') for side in ('lower', 'upper')})
    return out.join(r[['empty_km2', 'empty_people', 'mapped_km2', 'mapped_people']])


def paper_headline() -> dict:
    b, m, g, out = paper_baselines(), paper_missed_water(), paper_ranges(), {}
    r = lambda x: round(float(x), 3)
    for sp in ('test', 'bolivia'):
        out[f'paper_threshold_{sp}_water_coverage'] = r(b.loc[(sp, .1, 'threshold', ''), 'coverage_water'])
        for rule in ('threshold', 'crc'):
            k = m.loc[(sp, .1, rule)]
            out[f'paper_{rule}90_{sp}_mean_missed'], out[f'paper_{rule}90_{sp}_chips_over'] = r(k.mean_missed), int(k.over)
            out[f'paper_{rule}90_{sp}_area_ratio'] = r(k.area_ratio)
        out[f'paper_pixel90_minus_threshold_{sp}_water'] = r(paper_baseline_gain('pixel', 'threshold', .1, sp)[0])
        for what in ('water', 'dry'):
            out[f'paper_mondrian95_minus_temperature_{sp}_{what}'] = r(paper_baseline_gain('mondrian', 'temperature', .05, sp, what)[0])
        out[f'paper_chip95_minus_spread_{sp}_water'] = r(paper_baseline_gain('chip', 'spread', .05, sp)[0])
    for rule in ('mondrian', 'chip'):
        for side in ('lower', 'upper'):
            out[f'paper_sindh_{rule}95_{side}_km2'] = round(float(g.loc[(rule, .05), f'{side}_km2']))
            out[f'paper_sindh_{rule}95_{side}_people_millions'] = round(float(g.loc[(rule, .05), f'{side}_people']) / 1e6, 2)
    out['paper_sindh_threshold_km2'] = round(float(g.loc[('threshold', 0), 'lower_km2']))
    return out


def stage4() -> dict:
    w = pd.read_csv(DATA / 'exposure_by_window_2022.csv')
    d = pd.read_csv(DATA / 'exposure_by_duration_2022.csv')
    t = w.groupby('start')[['people', 'flood_km2']].sum()
    s1 = pd.read_csv(DATA / 'sindh_flood_area_by_window_2022.csv').set_index('start')
    rel = t.flood_km2 / s1.area_km2 - 1
    from_peak = rel.loc[s1.area_km2.idxmax():]
    dadu = d.loc[d.district.str.startswith('Dadu'), 'people_ge8_windows'].sum()
    return dict(stage4_peak_people_millions=round(float(t.people.max()) / 1e6, 3),
                stage4_peak_window_start=t.people.idxmax(),
                stage4_people_ge8_windows_thousands=round(float(d.people_ge8_windows.sum()) / 1e3),
                stage4_dadu_ge8_windows_thousands=round(float(dadu) / 1e3),
                stage4_area_vs_stage1_rel_diff_from_peak_max=round(float(from_peak.max()), 3),
                stage4_area_vs_stage1_rel_diff_all_max=round(float(rel.max()), 3),
                stage4_area_vs_stage1_always_higher=bool((rel > 0).all()))


def unosat_raster() -> dict:
    """Summary of the UNOSAT reference raster (needs rasterio). 0 dry, 1 flood, 254 not analysed, 255 outside box."""
    import rasterio
    with rasterio.open(DATA / 'UNOSAT_S2_20220831_flood_10m.tif') as src:
        a = src.read(1)
        px_km2 = abs(src.transform.a * src.transform.e) / 1e6
    analysed = np.isin(a, (0, 1))
    return dict(unosat_analysed_km2=round(float(analysed.sum() * px_km2)),
                unosat_flood_km2=round(float((a == 1).sum() * px_km2)))


def compute(include_raster: bool = True) -> dict:
    out = {**stage1(), **stage2b(), **stage2d(), **stage2d_extra(), **stage2d_dependence_headline(), **paper_headline(),
           **stage4()}
    if include_raster:
        try:
            out.update(unosat_raster())
        except ImportError:
            pass
    return out


def check(values: dict) -> list[str]:
    """Return a list of human-readable failures (empty = everything matches the quoted numbers)."""
    bad = []
    for k, (want, tol) in EXPECTED.items():
        got = values.get(k)
        if got is None:
            bad.append(f'{k}: missing')
        elif tol is None:
            if got != want:
                bad.append(f'{k}: got {got!r}, README says {want!r}')
        elif abs(float(got) - want) > tol + 1e-12:
            bad.append(f'{k}: got {got}, README says {want} (± {tol})')
    return bad


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    vals = compute()
    if '--json' in argv:
        print(json.dumps(vals, indent=2, default=str))
    else:
        w = max(map(len, vals))
        for k, v in vals.items():
            print(f'{k:<{w}}  {v}')
    bad = check(vals)
    if bad:
        print('\nMISMATCH with the quoted numbers:\n  ' + '\n  '.join(bad), file=sys.stderr)
        return 1
    print(f'\nAll {len(EXPECTED)} quoted numbers match the data.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
