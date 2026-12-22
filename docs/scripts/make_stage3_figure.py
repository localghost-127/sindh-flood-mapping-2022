"""Stage 3 figure: high-mountain lakes in the northern Pakistan box, late-summer water area 2019-2025."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from floodmap import lakes  # noqa: E402

BG, TXT, TXT2, GRID = '#0d1117', '#e6edf3', '#8b949e', '#21262d'
BLUE, ORANGE = '#1aa3c2', '#cc7f0a'

t = lakes.fit_trends(lakes.load())
t['trend_class'] = lakes.classify(t)
ctx = Path(__file__).resolve().parents[2] / 'data' / 'stage3_lakes_analysed.csv'
if ctx.exists():
    c = pd.read_csv(ctx)
    if 'dist_to_glacier_m' in c:
        # same lakes in the same order (lakes.main writes them that way); check before trusting it
        assert len(c) == len(t) and (abs(c.lon.values - t.lon.values) < 1e-3).all()
        t['dist_to_glacier_m'] = c['dist_to_glacier_m'].values
tot = t[lakes.COLS].sum()
trend = t[t.trend_class.isin(['growing', 'shrinking'])].sort_values('slope_m2_per_yr', ascending=False)

fig = plt.figure(figsize=(12.8, 6.4), dpi=150, facecolor=BG)
fig.text(0.035, 0.93, 'High-mountain lakes, northern Pakistan box, 2019–2025', fontsize=19, fontweight='bold', color=TXT)
fig.text(0.035, 0.885, f'Sentinel-2 late-summer water (1 Aug – 15 Oct), lakes ≥ 2,500 m. {len(t):,} water bodies; '
         f'{(t.trend_class != "not analysed").sum()} large enough (≥ 0.05 km², seen ≥ 6 years) to test for a trend',
         fontsize=10.5, color=TXT2)

ax = fig.add_axes([0.06, 0.24, 0.3, 0.53], facecolor=BG)
yrs = lakes.YEARS
ax.bar(yrs, tot.values, color=BLUE, width=0.7, edgecolor=BG, linewidth=1.5)
for x, v in zip(yrs, tot.values):
    ax.text(x, v + 1.2, f'{v:.0f}', ha='center', fontsize=9.5, color=TXT)
ax.set_title('Total lake area, km²', color=TXT2, fontsize=10.5, loc='left', pad=10)
ax.set_ylim(0, 100)
ax.tick_params(colors=TXT2, labelsize=9.5, length=0)
for sp in ax.spines.values():
    sp.set_visible(False)
ax.grid(axis='y', color=GRID, lw=1); ax.set_axisbelow(True)
ax.set_xticks(yrs, [str(y) for y in yrs])
ax.text(0.0, -0.1, 'No overall trend (p = 0.32). Swings of ±12% between years\nare mostly snow, ice and cloud in the composites.',
        transform=ax.transAxes, fontsize=9, color=TXT2, va='top')

n = len(trend)
cols = 4
rows = (n + cols - 1) // cols
x0, y0, w, h, gx, gy = 0.45, 0.19, 0.11, 0.2, 0.03, 0.13
fig.text(x0 - 0.03, 0.815, f'The {n} lakes with a clear trend (false-discovery rate 10%), km²', color=TXT2, fontsize=10.5)
for k, (_, r) in enumerate(trend.iterrows()):
    i, j = divmod(k, cols)
    a = fig.add_axes([x0 + j * (w + gx), y0 + (rows - 1 - i) * (h + gy), w, h], facecolor=BG)
    col = BLUE if r.slope_m2_per_yr > 0 else ORANGE
    a.plot(yrs, r[lakes.COLS].values.astype(float), color=col, lw=2, marker='o', ms=3.5)
    a.set_ylim(0, max(r[lakes.COLS].max() * 1.25, 0.01))
    a.set_xticks([2019, 2025], ['19', '25'])
    a.tick_params(colors=TXT2, labelsize=7.5, length=0, pad=2)
    a.yaxis.set_major_locator(plt.MaxNLocator(3))
    for s in a.spines.values():
        s.set_visible(False)
    a.grid(axis='y', color=GRID, lw=0.8)
    where = f"{r.lat:.2f}°N {r.lon:.2f}°E"
    sub = f"{r.elev:,.0f} m"
    if 'dist_to_glacier_m' in r and r.dist_to_glacier_m == r.dist_to_glacier_m:
        d = r.dist_to_glacier_m
        sub += ' · on a glacier' if d == 0 else f' · glacier {d / 1000:.1f} km'
    a.set_title(f'{where}\n{sub}', fontsize=7.8, color=TXT, loc='left', pad=4)
    a.text(0.98, 0.06, f'{r.slope_m2_per_yr / 1e4:+.2f} ha/yr', transform=a.transAxes, ha='right', fontsize=8,
           color=TXT)

fig.text(0.035, 0.03, 'All mapped water bodies, incl. non-glacial ones (Satpara reservoir); 58% lie within 2 km of a GLIMS glacier, and that '
         'subset has no overall trend either (p = 0.46).\nThe box also covers areas outside Gilgit-Baltistan. ha = hectare '
         '(0.01 km²). Trends are least-squares slopes over all 7 years.', fontsize=8.8, color=TXT2)
fig.text(0.97, 0.012, 'github.com/localghost-127/sindh-flood-mapping-2022', fontsize=9, color=TXT2, ha='right')
fig.savefig(Path(__file__).resolve().parents[1] / 'figures' / 'stage3_lakes.png', facecolor=BG)
print('saved')
