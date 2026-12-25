"""Print figures for the paper: white background, colour-blind-safe (Okabe-Ito), sized for one IEEE column (3.5 in).

    python paper/make_figures.py

The E1 figure is drawn only once data/paper/e1_summary.csv exists (paper/run_e1.py writes it).
"""
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from floodmap import results

OUT = Path(__file__).resolve().parent / 'figures'
D = results.DATA / 'stage2d'
COL = {'pixel': '#0072B2', 'mondrian': '#D55E00', 'chip': '#009E73'}
LS = {'pixel': '-', 'mondrian': '--', 'chip': '-.'}
MK = {'pixel': 'o', 'mondrian': 's', 'chip': '^'}
NAME = {'pixel': 'pooled', 'mondrian': 'per class', 'chip': 'per chip'}
plt.rcParams.update({'font.family': 'serif', 'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'pdf.fonttype': 42,
                     'axes.grid': True, 'grid.color': '#e5e5e5', 'grid.linewidth': 0.5, 'axes.axisbelow': True})


def save(fig, name, out=OUT):
    fig.savefig(out / f'{name}.pdf', bbox_inches='tight', pad_inches=0.02, metadata={'CreationDate': None})
    plt.close(fig)


def chip_coverage():
    """Share of test chips whose own coverage is at most x, over all pixels and over water pixels."""
    c = pd.read_csv(D / 'conformal_chips.csv').query("split == 'test' and alpha == 0.1")
    fig, axs = plt.subplots(1, 2, figsize=(3.5, 1.9), sharey=True, constrained_layout=True)
    for ax, col, title in zip(axs, ('coverage', 'coverage_water'), ('(a) all pixels', '(b) water pixels')):
        for m in COL:
            x = np.sort(c.loc[c.method == m, col].dropna())
            ax.step(np.r_[0, x, 1], np.r_[0, np.arange(1, x.size + 1) / x.size, 1], where='post', color=COL[m],
                    ls=LS[m], lw=1.3, label=NAME[m])
        ax.axvline(0.9, color='#444444', lw=0.8, ls=':')
        ax.set(xlim=(0, 1), ylim=(0, 1), title=title, xlabel='coverage within a chip')
        ax.title.set_fontsize(8)
    axs[0].set_ylabel('share of test chips')
    axs[0].legend(frameon=False, loc='upper left', fontsize=7, handlelength=2.4)
    save(fig, 'chip_coverage')


def sindh_map():
    z = np.load(D / 'sindh_sets_small.npz')
    # 0 empty, 1 {water}, 2 {dry}, 3 both, 4 permanent water, 5 steep; 255 outside. Neither 95% set has empties.
    cols = ['#ffffff', '#56B4E9', '#e8e8e8', '#D55E00', '#00406b', '#a8a8a8']
    fig, axs = plt.subplots(1, 2, figsize=(3.5, 3.65))
    for ax, key, title in zip(axs, ('mondrian_0.05', 'chip_0.05'), ('(a) per class', '(b) per chip')):
        a = z[key].astype(float)
        assert not (a == 0).any(), 'empty sets need a legend entry'
        a[a == 255] = np.nan
        ax.imshow(a, cmap=ListedColormap(cols), vmin=-0.5, vmax=5.5, interpolation='nearest')
        ax.axis('off')
        ax.set_title(title, fontsize=8)
    km = 10_000 / (10 * int(z['step']))                      # pixels per 10 km
    h = a.shape[0]
    lims = axs[0].axis()
    axs[0].plot([40, 40 + km], [h + 25] * 2, color='k', lw=1.5, clip_on=False)
    axs[0].text(40 + km / 2, h + 45, '10 km', ha='center', va='top', fontsize=7)
    axs[0].axis(lims)                                        # the bar sits below the map: keep both panels the same size
    fig.legend(handles=[Patch(fc=c, ec='#777777', lw=0.4, label=t) for c, t in (
        (cols[1], '{water}'), (cols[2], '{dry}'), (cols[3], '{water, dry}'), (cols[4], 'permanent water'),
        (cols[5], 'slope ≥ 5°'))], loc='lower center', ncol=3, frameon=False, fontsize=7, handlelength=1.2)
    fig.subplots_adjust(left=0, right=1, top=0.94, bottom=0.16, wspace=0.04)
    save(fig, 'sindh_sets')


def e1(summary: pd.DataFrame, out=OUT, alpha=0.1):
    """Coverage against the number of local chips: local calibration (lines) and Sen1Floods11 thresholds (hollow)."""
    panels = (('coverage', 'pixel coverage'), ('coverage_water', 'water-pixel coverage'),
              ('chips_reaching_target', 'chips reaching target'), ('set_size', 'mean set size'))
    ks = sorted(summary.k.unique())
    fig, axs = plt.subplots(2, 2, figsize=(3.5, 3.6), sharex=True, constrained_layout=True)
    for ax, (col, title) in zip(axs.flat, panels):
        for i, m in enumerate(COL):
            for lab in ('local', 'source'):
                d = summary.query('method == @m and labels == @lab').set_index('k').loc[ks]
                d = d.where(d.finite_share == 1)       # infinite thresholds cover everything: not a result, so not drawn
                x = np.arange(len(ks)) + (i - 1) * 0.22 + (0.07 if lab == 'source' else -0.03)
                ax.errorbar(x, d[col], [d[col] - d[f'{col}_lo'], d[f'{col}_hi'] - d[col]], color=COL[m], lw=0.8,
                            ls=LS[m] if lab == 'local' else 'none', marker=MK[m], ms=3.2, elinewidth=0.7,
                            mfc=COL[m] if lab == 'local' else 'white', label=NAME[m] if lab == 'local' else None)
        if col != 'set_size':
            ax.axhline(1 - alpha, color='#444444', lw=0.8, ls=':')
        ax.set_title(title, fontsize=8)
        ax.set_xticks(range(len(ks)), ks)
    for ax in axs[1]:
        ax.set_xlabel('local calibration chips, k')
    fig.legend(*axs[0, 0].get_legend_handles_labels(), loc='outside upper center', ncol=3, frameon=False, fontsize=7)
    save(fig, 'local_labels', out)


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    chip_coverage()
    sindh_map()
    f = results.DATA / 'paper' / 'e1_summary.csv'
    if f.exists():
        e1(pd.read_csv(f).query('block_cells == 2'))
    else:
        print('E1 figure skipped: no', f.relative_to(results.DATA.parent))
    print('figures in', OUT)
