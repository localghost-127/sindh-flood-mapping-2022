"""Stage 4 figure: people living in flood water, 2022 (from gee/stage4_exposure_2022.js exports)."""
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FuncFormatter

BG, TXT, TXT2, GRID = '#0d1117', '#e6edf3', '#8b949e', '#21262d'
# validated categorical steps for the dark surface (dataviz validate_palette.js: all checks pass)
COLS = {'Dadu': '#1aa3c2', 'Larkana': '#cc7f0a', 'Naushahro Feroze': '#a66bf0', 'Nawabshah': '#25a85a', 'Other': '#4b5563'}

w = pd.read_csv('../../data/exposure_by_window_2022.csv')
d = pd.read_csv('../../data/exposure_by_duration_2022.csv')
w['district'] = w['district'].str.replace(' District', '')
d['district'] = d['district'].str.replace(' District', '')
w['group'] = w['district'].where(w['district'].isin(COLS), 'Other')
pv = w.pivot_table(index='start', columns='group', values='people', aggfunc='sum')[list(COLS)] / 1e6
dates = pd.to_datetime(pv.index)

plt.rcParams.update({'font.family': 'DejaVu Sans', 'text.color': TXT, 'axes.labelcolor': TXT2})
fig = plt.figure(figsize=(12.8, 6.4), dpi=150, facecolor=BG)
fig.text(0.035, 0.93, 'People living in flood water, Sindh 2022', fontsize=19, fontweight='bold')
fig.text(0.035, 0.885, 'WorldPop 2020 population in 100 m cells, weighted by the share of each cell under Sentinel-1 flood water, '
         '8 districts in the Stage 1 study box', fontsize=10.5, color=TXT2)

# left: people in water per 12-day window, stacked by district
ax = fig.add_axes([0.06, 0.17, 0.52, 0.62], facecolor=BG)
ax.stackplot(dates, pv.T.values, colors=list(COLS.values()), edgecolor=BG, linewidth=1.2, labels=list(COLS))
tot = pv.sum(axis=1)
pk = tot.idxmax()
ax.annotate(f'{tot.max():.2f} M people\nwindow starting {pd.to_datetime(pk):%d %b}', (pd.to_datetime(pk), tot.max()),
            xytext=(pd.to_datetime('2022-10-10'), tot.max() * 0.97), color=TXT, fontsize=10.5, va='center',
            arrowprops=dict(arrowstyle='-', color=TXT2, lw=0.8))
ax.set_title('Millions of people in flooded cells, per 12-day window', color=TXT2, fontsize=10.5, loc='left', pad=10)
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:.1f}'))
ax.set_ylim(0, 1.35)
leg = ax.legend(loc='upper left', ncol=5, frameon=False, fontsize=9.5, bbox_to_anchor=(0, 1.0), handlelength=1.2, columnspacing=1.2)
for t in leg.get_texts():
    t.set_color(TXT)

# right: how long people stayed in water
ax2 = fig.add_axes([0.69, 0.17, 0.28, 0.62], facecolor=BG)
keys = [('people_ge1_windows', '≥ 1 window\n(any flooding)'), ('people_ge3_windows', '≥ 3 windows\n(~5 weeks)'),
        ('people_ge5_windows', '≥ 5 windows\n(~2 months)'), ('people_ge8_windows', '≥ 8 windows\n(~3 months)')]
vals = [d[k].sum() / 1e6 for k, _ in keys]
dadu = [d.loc[d['district'] == 'Dadu', k].sum() / 1e6 for k, _ in keys]
y = range(len(keys))[::-1]
ax2.barh(list(y), vals, color='#4b5563', height=0.62, edgecolor=BG, linewidth=1.2)
ax2.barh(list(y), dadu, color=COLS['Dadu'], height=0.62, edgecolor=BG, linewidth=1.2)
for yi, v, dv in zip(y, vals, dadu):
    ax2.text(v + 0.03, yi, f'{v:.2f} M', va='center', fontsize=10.5, color=TXT)
    ax2.text(dv / 2, yi, 'Dadu', va='center', ha='center', fontsize=8.5, color=BG, fontweight='bold')
ax2.set_yticks(list(y), [lab for _, lab in keys], fontsize=9.5)
ax2.set_xlim(0, 2.0)
ax2.set_title('Millions of people, by time under water\n(blue = Dadu, grey = other 7 districts)', color=TXT2, fontsize=10.5, loc='left', pad=10)

for a in (ax, ax2):
    a.tick_params(colors=TXT2, labelsize=9.5, length=0)
    for s in a.spines.values():
        s.set_visible(False)
ax.grid(axis='y', color=GRID, lw=1); ax.set_axisbelow(True)
ax2.grid(axis='x', color=GRID, lw=1); ax2.set_axisbelow(True)
ax.set_xlim(dates.min(), dates.max())
import matplotlib.dates as mdates
ax.xaxis.set_major_formatter(mdates.DateFormatter('%b'))

fig.text(0.035, 0.03, 'Caveats: population is a 2020 model estimate, not a census of who was there. Radar misses water under houses and trees,\n'
         'so flooded villages are likely undercounted. "In a flooded cell" is not the same as displaced.',
         fontsize=9, color=TXT2)
fig.text(0.97, 0.015, 'github.com/localghost-127/sindh-flood-mapping-2022', fontsize=9, color=TXT2, ha='right')
fig.savefig('../figures/exposure_2022.png', facecolor=BG)
print('saved')
