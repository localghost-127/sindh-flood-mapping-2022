"""Animated flood extent, Sindh 2022: 15 x 12-day Sentinel-1 windows.
Usage: python3 make_anim.py test   -> a few PNG frames
       python3 make_anim.py video  -> flood_2022_sindh.mp4
"""
import sys, os, subprocess, datetime as dt
import numpy as np, pandas as pd, rasterio
from PIL import Image
from pyproj import Transformer
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

TIF = 'sindh_flood_timeseries_2022.tif'   # export of gee/export_flood_timeseries.js
CSV = '../../data/sindh_flood_area_by_window_2022.csv'
W = H = 1080; DPI = 100; FPS = 30
HOLD, FADE, END_HOLD = 24, 14, 75          # frames

BG, TXT, TXT2, GRID = '#0d1117', '#e6edf3', '#8b949e', '#21262d'
CYAN = np.array([0x2b, 0xd4, 0xf5]) / 255
PERM = np.array([0x2f, 0x4a, 0x66]) / 255
BGRGB = np.array([0x0d, 0x11, 0x17]) / 255

src = rasterio.open(TIF)
bands = src.read()
pre, perm, flood = bands[0], bands[1], bands[2:]
nodata = pre == 255

# ---- display-size layers (area-averaged so edges stay soft) ----
MAP_H = 790; MAP_W = round(MAP_H * src.width / src.height)
scale = MAP_W / src.width
def shrink(a):
    return np.asarray(Image.fromarray(a.astype(np.float32)).resize((MAP_W, MAP_H), Image.BOX))

g = np.clip(np.where(nodata, 0, pre) / 250.0, 0, 1) ** 1.25
grey = 0.08 + 0.62 * shrink(g)
valid = shrink((~nodata).astype(float))
base = grey[..., None] * np.ones(3)
base = base * valid[..., None] + BGRGB * (1 - valid[..., None])
permf = shrink((perm == 1).astype(float))
base = base * (1 - 0.85 * permf[..., None]) + PERM * 0.85 * permf[..., None]

def window_rgb(k):
    f = shrink((flood[k] == 1).astype(float))
    a = np.clip(f * 1.15, 0, 1)[..., None] * 0.92
    return base * (1 - a) + CYAN * a
frames_rgb = [window_rgb(k) for k in range(flood.shape[0])]

df = pd.read_csv(CSV)
starts = [dt.date.fromisoformat(s) for s in df['start']]
area = df['area_km2'].to_numpy()
N = len(area)
peak = int(np.argmax(area))
def label(k):
    a, b = starts[k], starts[k] + dt.timedelta(days=11)
    return f"{a.day} {a:%b} – {b.day} {b:%b} 2022"

# ---- town labels ----
tr = Transformer.from_crs(4326, 32642, always_xy=True)
towns = [('Manchar Lake', 67.67, 26.42, (-8, -32)), ('Dadu', 67.78, 26.73, (10, 0)),
         ('Johi', 67.61, 26.69, (-10, 0)), ('Mehar', 67.82, 27.18, (10, 0))]

# ---- figure ----
fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI, facecolor=BG)
def ax_px(x, y, w, h): return fig.add_axes([x / W, y / H, w / W, h / H])

fig.text(30 / W, 1030 / H, '2022 Sindh floods: flood extent every 12 days', color=TXT, fontsize=24, fontweight='bold', va='center')
fig.text(30 / W, 994 / H, 'Sentinel-1 radar change detection · Dadu district, Pakistan · 18,500 km² study area',
         color=TXT2, fontsize=13, va='center')

mx, my = 30, 165
am = ax_px(mx, my, MAP_W, MAP_H); am.set_axis_off()
img = am.imshow(frames_rgb[0], interpolation='bilinear')
for name, lon, lat, (dx, dy) in towns:
    x, y = tr.transform(lon, lat); r, c = src.index(x, y); r, c = r * scale, c * scale
    am.plot(c, r, 'o', ms=4.5, mfc=TXT, mec=BG, mew=1)
    am.annotate(name, (c, r), xytext=(dx, dy), textcoords='offset points', color=TXT, fontsize=11,
                ha='right' if dx < 0 else 'left', va='center')
sb = 20000 / 50 * scale                              # 20 km in display px
am.add_patch(Rectangle((18, MAP_H - 30), sb, 5, color=TXT))
am.text(18, MAP_H - 42, '20 km', color=TXT, fontsize=10)
am.text(MAP_W - 20, 34, 'N\n↑', color=TXT, fontsize=12, ha='center', va='center', fontweight='bold')

rx = mx + MAP_W + 50; rw = W - rx - 30
date_t = fig.text(rx / W, 900 / H, label(0), color=TXT, fontsize=21, fontweight='bold', va='center')
fig.text(rx / W, 845 / H, 'Flooded area (new water)', color=TXT2, fontsize=12, va='center')
area_t = fig.text(rx / W, 800 / H, '', color=CYAN, fontsize=40, fontweight='bold', va='center')

ac = ax_px(rx + 46, 400, rw - 56, 300); ac.set_facecolor(BG)
ac.set_xlim(-0.3, N - 0.7); ac.set_ylim(0, 4700)
ac.set_yticks([0, 1000, 2000, 3000, 4000]); ac.set_yticklabels(['0', '1,000', '2,000', '3,000', '4,000'])
TK = [0, 5, 8, 11, 14]
ac.set_xticks(TK)
ac.set_xticklabels([f'{starts[k].day} {starts[k]:%b}' for k in TK], rotation=0)
ac.tick_params(colors=TXT2, labelsize=9.5, length=0)
for s in ac.spines.values(): s.set_visible(False)
ac.grid(axis='y', color=GRID, lw=1)
ac.set_title('km², per 12-day window', color=TXT2, fontsize=10.5, loc='left', pad=14)
xs_all = np.arange(N)
ghost, = ac.plot(xs_all, area, color=GRID, lw=2)
line, = ac.plot([], [], color=CYAN, lw=2.6, solid_capstyle='round')
fill = [None]
dot, = ac.plot([], [], 'o', ms=9, mfc=CYAN, mec=BG, mew=2)
peak_t = ac.annotate('', (peak, area[peak]), xytext=(peak + 1.3, 4150), color=TXT, fontsize=10,
                     va='bottom', arrowprops=dict(arrowstyle='-', color=TXT2, lw=0.8))

ly = 330
def legend_item(y, colour, text, edge=None):
    fig.patches.append(Rectangle((rx / W, (y - 8) / H), 18 / W, 16 / H, transform=fig.transFigure,
                                 color=colour, ec=edge))
    fig.text((rx + 28) / W, y / H, text, color=TXT, fontsize=11, va='center')
legend_item(ly, CYAN, 'Flood water (new)')
legend_item(ly - 32, PERM, 'Permanent water (JRC)')
legend_item(ly - 64, (0.45, 0.45, 0.45), 'Land, pre-flood radar (May–Jun)')

fig.text(30 / W, 108 / H, 'Method: flooded if VV backscatter fell > 3 dB versus May–Jun 2022 and is below −16 dB (descending passes, 50 m smoothing).',
         color=TXT2, fontsize=9.5, va='center')
fig.text(30 / W, 86 / H, 'Permanent water (JRC GSW, ≥ 10 months) and slopes ≥ 5° excluded; 8-pixel minimum mapping unit. Areas from 30 m sums.',
         color=TXT2, fontsize=9.5, va='center')
fig.text(30 / W, 52 / H, 'Contains modified Copernicus Sentinel-1 data (2022), processed in Google Earth Engine.',
         color=TXT2, fontsize=9.5, va='center')
fig.text((W - 30) / W, 52 / H, 'github.com/localghost-127/sindh-flood-mapping-2022', color=TXT2, fontsize=9.5, va='center', ha='right')

def smooth(u): return u * u * (3 - 2 * u)

def draw(pos):
    """pos: fractional window index, 0 .. N-1."""
    k = int(np.floor(pos)); u = pos - k
    if k >= N - 1: k, u = N - 1, 0.0
    rgb = frames_rgb[k] if u == 0 else frames_rgb[k] * (1 - u) + frames_rgb[k + 1] * u
    img.set_data(np.clip(rgb, 0, 1))
    shown = k + (1 if u >= 0.5 else 0)
    date_t.set_text(label(shown))
    a_now = area[k] if u == 0 else area[k] * (1 - u) + area[k + 1] * u
    area_t.set_text(f'{a_now:,.0f} km²')
    xs = list(range(k + 1)) + ([pos] if u > 0 else [])
    ys = list(area[:k + 1]) + ([a_now] if u > 0 else [])
    line.set_data(xs, ys); dot.set_data([pos], [a_now])
    if fill[0] is not None: fill[0].remove()
    fill[0] = ac.fill_between(xs, ys, color=CYAN, alpha=0.12, lw=0)
    if pos >= peak:
        peak_t.set_text(f'Peak {area[peak]:,.0f} km²\n{label(peak)}')
    else:
        peak_t.set_text('')
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba())[..., :3]

def timeline():
    seq = []
    for k in range(N - 1):
        seq += [float(k)] * HOLD
        seq += [k + smooth((i + 1) / FADE) for i in range(FADE)]
    seq += [float(N - 1)] * END_HOLD
    return seq

if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'test'
    if mode == 'test':
        for p in [0.0, 5.0, 5.5, 14.0]:
            Image.fromarray(draw(p)).save(f'test_{p:04.1f}.png')
        print('test frames written')
    else:
        seq = timeline()
        tmp = 'flood_2022_sindh.tmp.mp4'
        ff = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                               '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-crf', '18',
                               '-preset', 'veryfast', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', tmp],
                              stdin=subprocess.PIPE)
        for p in seq:
            ff.stdin.write(draw(p).tobytes())
        ff.stdin.close()
        if ff.wait() == 0:
            os.replace(tmp, 'flood_2022_sindh.mp4')
            print(f'{len(seq)} frames, {len(seq) / FPS:.1f} s')
