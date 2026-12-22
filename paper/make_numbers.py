"""Write paper/numbers.tex (one macro per number) and paper/table_coverage.tex from the data in the repo.

    python paper/make_numbers.py

Everything under RESULTS is computed by floodmap.results or read from data/stage2d. SETTINGS are design choices of the
experiments, not results; each names where it is set.
"""
from pathlib import Path

import pandas as pd

from floodmap import labels, results

HERE = Path(__file__).resolve().parent
D = results.DATA / 'stage2d'
METHODS = {'pixel': 'Pooled', 'mondrian': 'Per class', 'chip': 'Per chip'}
SPLITS = {'test': 'Test', 'bolivia': 'Bolivia'}

SETTINGS = {
    'ChipSize': labels.N,                        # floodmap.labels
    'PixelSize': labels.CELL // labels.N,        # metres
    'TrainChips': 252,                           # Sen1Floods11 split, notes/stage2b.md
    'Epochs': 40,                                # notes/stage2b.md
    'BootDraws': '5{,}000',                      # uncertainty.chip_bootstrap default
    'SlopeMax': 5,                               # degrees, gee/export_sindh_for_unet.js
    'SindhStart': r'30~August', 'SindhEnd': r'11~September', 'SindhYear': 2022, 'UnosatDate': r'31~August',
    'SindhChipsPlanned': 93,                     # docs/labelling_protocol.md
    'SplitsPerK': 200, 'MinTest': 10,            # recalibration.recalibration_curve defaults
    'Ks': r'5, 10, 20, 40',
}


def pct(x, d=1):
    return f'{100 * float(x):.{d}f}\\%'


def thousands(x):
    return f'{round(float(x)):,}'.replace(',', '{,}')


def f3(x):
    return f'{float(x):.3f}'


def ci(r, col, pick='{:.2f}'.format):
    return f'[{pick(r[col + "_lo"])}, {pick(r[col + "_hi"])}]'


def numbers() -> dict:
    v = results.compute(include_raster=False)
    iv = results.stage2d_intervals().set_index(['method', 'alpha', 'split'])
    dep = results.stage2d_dependence().set_index(['method', 'alpha', 'split'])
    cf = pd.read_csv(D / 'conformal.csv').set_index(['method', 'alpha', 'split'])
    cal = pd.read_csv(D / 'calibration.csv').query("model == 'ensemble' and calibrated == False").set_index('split')
    chips = pd.read_csv(D / 'chips.csv')
    sv = pd.read_csv(D / 'sindh_vs_unosat.csv').query("what == 'conformal vs UNOSAT'").set_index(['method', 'alpha'])
    zones = pd.read_csv(D / 'sindh_zones.csv').query("method == 'chip' and alpha == 0.05").set_index('zone')
    n = chips.groupby('split').size()
    out = dict(SETTINGS)
    out.update(
        ValidChips=n['valid'], TestChips=n['test'], BoliviaChips=n['bolivia'],
        ValidLabelled=cf.loc[('pixel', .1, 'valid'), 'chips'], TestLabelled=cf.loc[('pixel', .1, 'test'), 'chips'],
        Events=chips.query("split == 'test'").event.nunique(),
        TestPixelsMillion=f"{cal.loc['test', 'pixels'] / 1e6:.1f}", TestWaterShare=pct(cal.loc['test', 'water_share']),
        TestIoU=f3(cal.loc['test', 'IoU']), BoliviaIoU=f3(cal.loc['bolivia', 'IoU']),
        EffectivePixels=thousands(dep.loc[('pixel', .1, 'test'), 'effective_pixels']),
        ICC=f"{dep.loc[('pixel', .1, 'test'), 'icc']:.2f}", ICCci=ci(dep.loc[('pixel', .1, 'test')], 'icc'),
        ICCWater=f"{dep.loc[('pixel', .1, 'test'), 'icc_water']:.2f}",
        ICCWaterci=ci(dep.loc[('pixel', .1, 'test')], 'icc_water'),
        WaterChips=dep.loc[('pixel', .1, 'test'), 'water_chips'],
        CompareKm=thousands(sum(zones.loc[z, 'km2'] for z in zones.index if z.startswith('vs UNOSAT'))),
    )
    P = {'pixel': 'Pix', 'mondrian': 'Cls', 'chip': 'Chp'}
    A = {.1: 'Ninety', .05: 'NinetyFive'}
    for (m, a, sp), r in iv.iterrows():
        if sp not in SPLITS:
            continue
        key = P[m] + A[a] + SPLITS[sp]
        for col, name in (('coverage', 'Cov'), ('coverage_water', 'Water')):
            out[key + name], out[key + name + 'ci'] = f3(r[col]), ci(r, col)
        out[key + 'Reach'] = pct(r.chips_reaching_target, 0)
        out[key + 'Reachci'] = ci(r, 'chips_reaching_target', lambda x: pct(x, 0))
        out[key + 'WaterReach'] = pct(dep.loc[(m, a, sp), 'water_chips_reaching'], 0)
        out[key + 'WaterReachci'] = ci(dep.loc[(m, a, sp)], 'water_chips_reaching', lambda x: pct(x, 0))
        out[key + 'Uncertain'] = pct(cf.loc[(m, a, sp), 'uncertain'])
        out[key + 'Empty'] = pct(cf.loc[(m, a, sp), 'empty'])
        out[key + 'QWater'], out[key + 'QDry'] = (f3(cf.loc[(m, a, sp), q]) for q in ('q_water', 'q_dry'))
    for m in ('mondrian', 'chip'):
        for z, name in (('whole_box', 'Box'), ('riverbed', 'River'), ('foothills', 'Foot'), ('centre', 'Centre'),
                        ('disagree', 'Disagree'), ('agree', 'Agree')):
            out[f'Sindh{P[m]}{name}'] = pct(v[f'stage2d_sindh_{m}95_{z}_uncertain'])
        for col, name in (('coverage', 'Cov'), ('coverage_water', 'Water'), ('coverage_dry', 'Dry')):
            out[f'Sindh{P[m]}{name}'] = f3(sv.loc[(m, .05), col])
    return out


def table() -> str:
    iv = results.stage2d_intervals().set_index(['method', 'alpha', 'split'])
    dep = results.stage2d_dependence().set_index(['method', 'alpha', 'split'])
    cf = pd.read_csv(D / 'conformal.csv').set_index(['method', 'alpha', 'split'])
    rows = []
    for sp, sname in SPLITS.items():
        for a in (.1, .05):
            for i, (m, mname) in enumerate(METHODS.items()):
                k = (m, a, sp)
                r, c = iv.loc[k], cf.loc[k]
                p0 = lambda x: pct(x, 0)
                rows.append(' & '.join([
                    f'{sname} ({int(r.chips)})' if i == 0 and a == .1 else '', pct(1 - a, 0) if i == 0 else '', mname,
                    f"{f3(r.coverage)} {ci(r, 'coverage')}", f"{f3(r.coverage_water)} {ci(r, 'coverage_water')}",
                    f"{p0(r.chips_reaching_target)} {ci(r, 'chips_reaching_target', p0)}",
                    f"{p0(dep.loc[k, 'water_chips_reaching'])} {ci(dep.loc[k], 'water_chips_reaching', p0)}",
                    f'{c.water_only + c.dry_only + 2 * c.uncertain:.2f}']) + r' \\')
            rows.append(r'\addlinespace' if a == .1 else r'\midrule')
    return '\n'.join(rows[:-1]) + '\n\\bottomrule\n'       # \input before \bottomrule breaks LaTeX


def render() -> dict:
    head = '% Written by paper/make_numbers.py from data/. Do not edit.\n'
    return {'numbers.tex': head + ''.join(f'\\newcommand{{\\{k}}}{{{v}}}\n' for k, v in numbers().items()),
            'table_coverage.tex': head + table()}


if __name__ == '__main__':
    for name, text in render().items():
        (HERE / name).write_text(text, encoding='utf8', newline='\n')
        print('wrote', name, text.count('\n'), 'lines')
