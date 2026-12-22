"""Stage 2b figure: does adding the pre-event Sentinel-1 image help the U-Net? (notebooks/stage2b_bitemporal_unet.ipynb)"""
import matplotlib.pyplot as plt
import pandas as pd

BG, TXT, TXT2, GRID = '#0d1117', '#e6edf3', '#8b949e', '#21262d'
C = {'post': '#8b949e', 'post+pre': '#1aa3c2'}

r = pd.read_csv('../../data/stage2b/labelled_scores.csv')
ev = pd.read_csv('../../data/stage2b/per_event.csv')
sd = pd.read_csv('../../data/stage2b/sindh_vs_unosat.csv').set_index('method')

rows = [  # (label, post values, post+pre values, note)
    ('Sen1Floods11 test\n(90 chips, 11 events)', r.query("split=='test' and variant=='post'").IoU.tolist(),
     r.query("split=='test' and variant=='post+pre'").IoU.tolist(), 'mean of 3 seeds'),
    ('Bolivia\n(15 chips, never seen)', r.query("split=='bolivia' and variant=='post'").IoU.tolist(),
     r.query("split=='bolivia' and variant=='post+pre'").IoU.tolist(), 'mean of 3 seeds'),
    ('Pakistan test chips\n(6 chips)', [ev.set_index('event').loc['Pakistan', 'IoU_post']],
     [ev.set_index('event').loc['Pakistan', 'IoU_post+pre']], 'mean of 3 seeds'),
    ('Sindh 2022 vs UNOSAT\n(2,118 km²)', [sd.loc['U-Net post', 'IoU']], [sd.loc['U-Net post+pre', 'IoU']], '3-seed ensemble'),
]

fig = plt.figure(figsize=(12.8, 6.4), dpi=150, facecolor=BG)
fig.text(0.035, 0.93, 'Does showing the U-Net the before-flood image help?', fontsize=19, fontweight='bold', color=TXT)
fig.text(0.035, 0.885, 'IoU of a ResNet-34 U-Net trained on Sen1Floods11 with post-event VV/VH only, vs post + pre-event VV/VH '
         '(3 seeds each, 40 epochs)', fontsize=10.5, color=TXT2)
ax = fig.add_axes([0.2, 0.2, 0.62, 0.6], facecolor=BG)
for i, (lab, a, b, note) in enumerate(rows):
    y = len(rows) - 1 - i
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    ax.plot([ma, mb], [y, y], color=GRID, lw=3, zorder=1)
    for vals, k, dy in ((a, 'post', 0.13), (b, 'post+pre', -0.13)):
        if len(vals) > 1:
            ax.scatter(vals, [y + dy] * len(vals), s=22, color=C[k], alpha=0.55, zorder=2, edgecolor=BG, linewidth=0.8)
    ax.scatter([ma], [y], s=110, color=C['post'], zorder=3, edgecolor=BG, linewidth=2)
    ax.scatter([mb], [y], s=110, color=C['post+pre'], zorder=3, edgecolor=BG, linewidth=2)
    d = mb - ma
    ax.text(1.04, y, f'{d:+.3f}', transform=ax.get_yaxis_transform(), ha='left', va='center', fontsize=12,
            color=TXT, fontweight='bold', clip_on=False)
    ax.text(1.04, y - 0.22, note, transform=ax.get_yaxis_transform(), ha='left', va='center', fontsize=8.5, color=TXT2, clip_on=False)
ax.set_yticks(range(len(rows)), [x[0] for x in rows][::-1], fontsize=10.5, color=TXT)
ax.set_xlim(0.2, 1.0); ax.set_ylim(-0.6, len(rows) - 0.4)
ax.set_xlabel('IoU (higher is better)', color=TXT2, fontsize=10)
ax.tick_params(colors=TXT2, labelsize=9.5, length=0)
ax.tick_params(axis='y', colors=TXT)
for s in ax.spines.values():
    s.set_visible(False)
ax.grid(axis='x', color=GRID, lw=1); ax.set_axisbelow(True)
fig.text(0.845, 0.835, 'change in IoU', fontsize=9.5, color=TXT2, ha='left')
for j, (k, lab) in enumerate((('post', 'post-event only (2 bands)'), ('post+pre', 'post + pre-event (4 bands)'))):
    fig.text(0.2 + j * 0.24, 0.835, '●', color=C[k], fontsize=14, va='center')
    fig.text(0.215 + j * 0.24, 0.835, lab, color=TXT, fontsize=10.5, va='center')
fig.text(0.035, 0.04, 'Small dots: individual seeds. Big dots: means. The pre-event image helps on unseen Bolivia but not on '
         'Pakistan, which points at missing Pakistan-like training data,\nnot missing context. Pakistan and Sindh rows have '
         'few chips / one scene, so treat their differences as indicative.', fontsize=9, color=TXT2)
fig.text(0.97, 0.012, 'github.com/localghost-127/sindh-flood-mapping-2022', fontsize=9, color=TXT2, ha='right')
fig.savefig('../figures/stage2b_pre_event.png', facecolor=BG)
print('saved')
