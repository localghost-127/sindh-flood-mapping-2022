"""Stage 2d figures: reliability before/after temperature scaling, conformal coverage vs target, Sindh uncertainty map.

Built from data/stage2d/ (outputs of notebooks/stage2d_uncertainty.ipynb).
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch, Rectangle

from floodmap.results import stage2d_intervals

BG, TXT, TXT2, GRID = '#0d1117', '#e6edf3', '#8b949e', '#21262d'
CYAN, GREY, AMBER = '#38c5ec', '#8b949e', '#f0a830'
D = '../../data/stage2d'
FOOT = 'github.com/localghost-127/sindh-flood-mapping-2022'


def style(ax):
    ax.set_facecolor(BG)
    ax.tick_params(colors=TXT2, labelsize=9, length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.grid(color=GRID, lw=1)
    ax.set_axisbelow(True)


# ---------- 1. reliability ----------
rel = pd.read_csv(f'{D}/reliability.csv').query("model == 'ensemble'")
cal = pd.read_csv(f'{D}/calibration.csv').query("model == 'ensemble'").set_index(['split', 'calibrated'])
T = json.load(open(f'{D}/temperature.json'))['ensemble']
fig = plt.figure(figsize=(12.8, 5.6), dpi=150, facecolor=BG)
fig.text(0.035, 0.92, 'When the U-Net says 70% water, is it water 70% of the time?', fontsize=18, fontweight='bold', color=TXT)
fig.text(0.035, 0.875, f'Reliability of the 3-seed ensemble, before and after temperature scaling (T = {T:.2f}, fitted on '
         'validation only). On the diagonal = calibrated.', fontsize=10.5, color=TXT2)
for i, (sp, title) in enumerate([('test', 'Sen1Floods11 test (89 labelled chips)'), ('bolivia', 'Bolivia (15 chips, unseen)'),
                                 ('pakistan', 'Pakistan test chips (6)')]):
    ax = fig.add_axes([0.06 + i * 0.315, 0.14, 0.255, 0.62])
    style(ax)
    ax.plot([0, 1], [0, 1], color=TXT2, lw=1, ls=':')
    for c_, col, lab in ((False, GREY, 'raw'), (True, CYAN, 'temperature-scaled')):
        r = rel.query('split == @sp and calibrated == @c_ and count > 0')
        ax.plot(r.mean_p, r.water_share, '-o', color=col, ms=4, lw=1.8,
                label=f'{lab}: ECE {cal.loc[(sp, c_), "ECE"]:.3f}')
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect('equal')
    ax.set_title(title, color=TXT, fontsize=11, loc='left')
    ax.set_xlabel('predicted P(water)', color=TXT2, fontsize=9.5)
    if i == 0:
        ax.set_ylabel('observed share of water', color=TXT2, fontsize=9.5)
    ax.legend(loc='upper left', fontsize=8.5, frameon=False, labelcolor=TXT)
fig.text(0.035, 0.035, 'Bins of 1/15. ECE = average gap to the diagonal, weighted by pixels. Temperature scaling helps '
         'everywhere, but Pakistan stays far worse calibrated than test.', fontsize=9, color=TXT2)
fig.text(0.97, 0.012, FOOT, fontsize=9, color=TXT2, ha='right')
fig.savefig('../figures/stage2d_reliability.png', facecolor=BG)
plt.close(fig)

# ---------- 2. coverage vs target ----------
conf = pd.read_csv(f'{D}/conformal.csv')
sv = pd.read_csv(f'{D}/sindh_vs_unosat.csv').query("what == 'conformal vs UNOSAT'")
sv = sv.assign(split='sindh')
allc = pd.concat([conf, sv], ignore_index=True)
ci = stage2d_intervals().set_index(['method', 'alpha', 'split'])
SPL = [('test', 'Test\n(same events)'), ('bolivia', 'Bolivia\n(new event)'), ('pakistan', 'Pakistan chips\n(subgroup of test)'),
       ('sindh', 'Sindh 2022\nvs UNOSAT')]
MC = {'pixel': GREY, 'mondrian': CYAN, 'chip': AMBER}
ML = {'pixel': 'pixel (pooled)', 'mondrian': 'per class (Mondrian)', 'chip': 'per chip'}
fig = plt.figure(figsize=(12.8, 6.2), dpi=150, facecolor=BG)
fig.text(0.035, 0.93, 'Conformal coverage: on target for test overall, short for water and small groups', fontsize=18, fontweight='bold', color=TXT)
fig.text(0.035, 0.885, 'Share of pixels whose true label is in the prediction set. Filled: all pixels. Hollow: water pixels only. '
         'Bars: 95% chip bootstrap.', fontsize=10.5, color=TXT2)
for j, a in enumerate([0.10, 0.05]):
    ax = fig.add_axes([0.07 + j * 0.47, 0.17, 0.41, 0.6])
    style(ax)
    ax.axhline(1 - a, color=TXT, lw=1.2, ls='--')
    ax.text(-0.45, 1 - a + 0.005, f'target {1 - a:.0%}', color=TXT, fontsize=9, va='bottom', ha='left')
    for k, (sp, _) in enumerate(SPL):
        for m_i, m in enumerate(MC):
            r = allc.query('split == @sp and method == @m and alpha == @a').iloc[0]
            x = k + (m_i - 1) * 0.24
            for dx, col, filled in ((-0.045, 'coverage', True), (0.045, 'coverage_water', False)):
                if sp != 'sindh':        # one scene, no chips to resample
                    lo, hi = ci.loc[(m, a, sp), [f'{col}_lo', f'{col}_hi']]
                    ax.plot([x + dx] * 2, [lo, hi], color=MC[m], lw=1.4, alpha=0.7)
                ax.scatter([x + dx], [r[col]], s=50, zorder=3, lw=1.6, edgecolor=MC[m],
                           facecolor=MC[m] if filled else BG, label=ML[m] if (k == 0 and filled) else None)
    ax.set_xticks(range(len(SPL)), [s[1] for s in SPL], color=TXT, fontsize=9.5)
    ax.set_ylim(0.1, 1.02); ax.set_xlim(-0.5, 3.5)
    ax.set_title(f'target {1 - a:.0%} coverage', color=TXT, fontsize=11.5, loc='left')
    if j == 0:
        ax.set_ylabel('coverage', color=TXT2, fontsize=10)
        ax.legend(loc='lower left', fontsize=9, frameon=False, labelcolor=TXT)
fig.text(0.035, 0.04, 'Test chips come from the same events as the validation chips (Pakistan included), so the guarantee covers '
         'test as a whole, not any one event or class. Bolivia and\nSindh are new places: no guarantee. Pakistan: 6 chips, '
         'one holding 86% of the water. Sindh is scored against UNOSAT, itself an estimate (Sentinel-2, 31 Aug 2022).',
         fontsize=9, color=TXT2)
fig.text(0.97, 0.012, FOOT, fontsize=9, color=TXT2, ha='right')
fig.savefig('../figures/stage2d_coverage.png', facecolor=BG)
plt.close(fig)

# ---------- 3. Sindh uncertainty map ----------
z = np.load(f'{D}/sindh_sets_small.npz')
from floodmap.results import stage2d_extra, stage2d_zones
X = stage2d_extra()
zs = stage2d_zones().set_index(['method', 'alpha', 'zone'])
WIN = json.load(open(f'{D}/sindh_zone_windows.json'))['zones']
# set codes: 0 empty, 1 water, 2 dry, 3 both (uncertain), 4 permanent water, 5 steep, 255 outside
cmap = ListedColormap(['#e05d5d', CYAN, '#3a3f47', AMBER, '#1f4e9c', '#161b22'])
fig = plt.figure(figsize=(11.5, 10.8), dpi=150, facecolor=BG)
fig.text(0.035, 0.955, 'Where the Sindh flood map is unsure (95% sets)', fontsize=18, fontweight='bold', color=TXT)
fig.text(0.035, 0.93, 'U-Net 3-seed ensemble on Sentinel-1, 30 Aug – 11 Sep 2022, Dadu district. Two ways to set the '
         'threshold on validation chips.', fontsize=10.5, color=TXT2)
for i, (key, title) in enumerate([('mondrian_0.05', 'Per class (Mondrian)'), ('chip_0.05', 'Per chip')]):
    a = z[key].astype(float)
    a[a == 255] = np.nan
    ax = fig.add_axes([0.03 + i * 0.48, 0.2, 0.46, 0.69])
    ax.imshow(a, cmap=cmap, vmin=-0.5, vmax=5.5, interpolation='nearest')
    ax.set_facecolor(BG); ax.axis('off')
    m = key.split('_')[0]
    u = lambda zn: zs.loc[(m, 0.05, zn), 'uncertain']
    for zn, w in WIN.items():
        (r0, r1), (c0, c1) = w['rows'], w['cols']
        ax.add_patch(Rectangle((c0, r0), c1 - c0, r1 - r0, fill=False, ec=TXT, lw=1.2, ls='--'))
        ax.text(c0 + 4, r0 + 4, f'{zn} {u(zn):.0%}', color=TXT, fontsize=8.5, va='top', fontweight='bold',
                bbox=dict(fc=BG, ec='none', alpha=0.8, pad=1.5))
    ax.set_title(f'{title}: {u("whole box"):.0%} of land uncertain', color=TXT, fontsize=12, loc='left')
    ax.text(0, -0.02, f'Uncertain where U-Net and UNOSAT disagree: {X[f"stage2d_sindh_{m}95_disagree_uncertain"]:.0%}'
            f'\nUncertain where they agree: {X[f"stage2d_sindh_{m}95_agree_uncertain"]:.0%}'
            '\nDashed boxes: the Stage 2 zones, with their uncertain share',
            transform=ax.transAxes, color=TXT2, fontsize=9, va='top')
fig.legend(handles=[Patch(color=CYAN, label='set = {water}'), Patch(color='#3a3f47', label='set = {dry}'),
                    Patch(color=AMBER, label='uncertain {water, dry}'), Patch(color='#1f4e9c', label='permanent water (excluded)'),
                    Patch(color='#161b22', label='slope > 5° (excluded)')],
           loc='lower left', bbox_to_anchor=(0.03, 0.035), ncol=3, frameon=False, labelcolor=TXT, fontsize=9.5)
fig.text(0.97, 0.012, FOOT, fontsize=9, color=TXT2, ha='right')
fig.savefig('../figures/stage2d_sindh_uncertainty.png', facecolor=BG)
print('saved')
