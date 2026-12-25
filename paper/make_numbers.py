"""Write the numbers of the paper from the data in the repo: numbers.tex (one macro per number), the three tables, and the
results section of extra_results.md (between its two marker comments).

    python paper/make_numbers.py

Everything under RESULTS is computed by floodmap.results or read from data/stage2d and data/paper. SETTINGS are design choices of the
experiments, not results; each names where it is set.
"""
import json
import math
from pathlib import Path

import pandas as pd
from scipy.stats import beta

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
    'BootDrawsDep': '2{,}000',                   # results.stage2d_dependence default
    'SlopeMax': 5,                               # degrees, gee/export_sindh_for_unet.js
    'SindhStart': r'30~August', 'SindhEnd': r'11~September', 'SindhYear': 2022, 'UnosatDate': r'31~August',
    'BoxLon': '67.5--68.0', 'BoxLat': '26.35--27.2',   # degrees, gee/export_label_chips.js
    'LabelFirst': r'30~August', 'LabelLast': r'5~October',
    'MinWater': '5{,}000',                       # results.stage2d_dependence default, pixels
    'SplitsPerK': 200, 'MinTest': 10,            # recalibration.recalibration_curve defaults
    'Ks': r'5, 10, 20, 40',
}


def pct(x, d=1):
    return f'{100 * float(x):.{d}f}\\%'


def thousands(x):
    return f'{round(float(x)):,}'.replace(',', '{,}')


def tens(x):
    return thousands(round(float(x), -1))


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
    lab = pd.read_csv(results.DATA / 'sindh_label_chips_index.csv')
    n = chips.groupby('split').size()
    p90 = dep.loc[('pixel', .1, 'test')]
    other = dep.query("split == 'test'").drop(index=('pixel', .1, 'test'))
    n_cal = int(cf.loc[('chip', .1, 'valid'), 'chips'])

    def paired(a, b):
        d, lo, hi = results.stage2d_paired(a, b)
        return f'{d:.2f} [{lo:.2f}, {hi:.2f}]'

    def calibration_range(alpha):          # Beta(k, n + 1 - k) if chips were independent draws; only a guide
        k = math.ceil(round((n_cal + 1) * (1 - alpha), 9))
        return '--'.join(pct(q, 0) for q in beta.ppf([.025, .975], k, n_cal + 1 - k))

    out = dict(SETTINGS)
    out.update(
        ValidChips=n['valid'], TestChips=n['test'], BoliviaChips=n['bolivia'],
        ValidLabelled=cf.loc[('pixel', .1, 'valid'), 'chips'], TestLabelled=cf.loc[('pixel', .1, 'test'), 'chips'],
        Events=chips.query("split == 'test'").event.nunique(),
        TestPixelsMillion=f"{cal.loc['test', 'pixels'] / 1e6:.1f}", TestWaterShare=pct(cal.loc['test', 'water_share']),
        TestIoU=f3(cal.loc['test', 'IoU']), BoliviaIoU=f3(cal.loc['bolivia', 'IoU']),
        EffectivePixels=tens(p90.effective_pixels), EffectivePixelsci=ci(p90, 'effective_pixels', tens),
        EffectiveWater=tens(p90.effective_pixels_water), EffectiveWaterci=ci(p90, 'effective_pixels_water', tens),
        ICC=f'{p90.icc:.2f}', ICCci=ci(p90, 'icc'), ICCWater=f'{p90.icc_water:.2f}', ICCWaterci=ci(p90, 'icc_water'),
        ICCOther=f'{other.icc.min():.2f}--{other.icc.max():.2f}',
        ICCWaterOther=f'{other.icc_water.min():.2f}--{other.icc_water.max():.2f}',
        WaterChips=int(p90.water_chips), BigWaterChips=int(p90.big_water_chips),
        ChipMinusPooled=paired('chip', 'pixel'), ClassMinusChip=paired('mondrian', 'chip'),
        ChipRateRange=calibration_range(.1),
        LabelChips=len(lab), LabelCells=lab.cell.nunique(), LabelDates=lab.s1_date.nunique(),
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
        out[key + 'BigWaterReach'] = pct(dep.loc[(m, a, sp), 'big_water_chips_reaching'], 0)
        out[key + 'BigWaterReachci'] = ci(dep.loc[(m, a, sp)], 'big_water_chips_reaching', lambda x: pct(x, 0))
        out[key + 'Uncertain'] = pct(cf.loc[(m, a, sp), 'uncertain'])
        out[key + 'Empty'] = pct(cf.loc[(m, a, sp), 'empty'])
        out[key + 'QWater'], out[key + 'QDry'] = (f3(cf.loc[(m, a, sp), q]) for q in ('q_water', 'q_dry'))
    for m in ('mondrian', 'chip'):
        for z, name in (('whole_box', 'Box'), ('riverbed', 'River'), ('foothills', 'Foot'), ('centre', 'Centre'),
                        ('disagree', 'Disagree'), ('agree', 'Agree')):
            out[f'Sindh{P[m]}{name}'] = pct(v[f'stage2d_sindh_{m}95_{z}_uncertain'])
        for col, name in (('coverage', 'Cov'), ('coverage_water', 'Water'), ('coverage_dry', 'Dry')):
            out[f'Sindh{P[m]}{name}'] = f3(sv.loc[(m, .05), col])
    out.update(extra_numbers())
    return out


def gain(rule, baseline, alpha, split, what='water', d=2):
    return '{:.{d}f} [{:.{d}f}, {:.{d}f}]'.format(*results.paper_baseline_gain(rule, baseline, alpha, split, what), d=d)


def dry_per_water(split):
    """Dry pixels per-class sets lose for each water pixel they gain over temperature scaling (95%, same undecided share)."""
    b = pd.read_csv(results.DATA / 'paper' / 'baselines_chips.csv', keep_default_na=False)
    b = b[(b.split == split) & (b.alpha == .05)]
    c, t = (b[(b.rule == r) & (b.matched_to == to)][['hit', 'water_hit']].sum() for r, to in (('mondrian', ''), ('temperature', 'mondrian')))
    return ((t.hit - t.water_hit) - (c.hit - c.water_hit)) / (c.water_hit - t.water_hit)


def extra_numbers() -> dict:
    """Baselines and missed water (data/paper)."""
    b, m = results.paper_baselines(), results.paper_missed_water()
    out = dict(Temperature=f"{json.loads((D / 'temperature.json').read_text())['ensemble']:.2f}",
               CrcCalChips=int(m.loc[('test', .1, 'crc'), 'cal_chips']))
    for sp, name in SPLITS.items():
        t = b.loc[(sp, .1, 'threshold', '')]
        out[f'Base{name}ThrCov'], out[f'Base{name}ThrWater'] = f3(t.coverage), f3(t.coverage_water)
        out[f'Base{name}ThrWaterci'] = ci(t, 'coverage_water')
        out[f'Base{name}PixMinusThr'] = gain('pixel', 'threshold', .1, sp).replace('-', '$-$')
        out[f'Base{name}ClsMinusTempWater'] = gain('mondrian', 'temperature', .05, sp).replace('-', '$-$')
        out[f'Base{name}ClsMinusTempDry'] = gain('mondrian', 'temperature', .05, sp, 'dry').replace('-', '$-$')
        out[f'Base{name}ChpMinusSpread'] = gain('chip', 'spread', .05, sp, d=3).replace('-', '$-$')
        out[f'Base{name}ClsMinusTempAll'] = gain('mondrian', 'temperature', .05, sp, 'all', 3).replace('-', '$-$')
        out[f'Base{name}DryPerWater'] = f'{dry_per_water(sp):.1f}'
        t = b.loc[(sp, .1, 'temperature', '')]
        out[f'Base{name}TempUncertain'], out[f'Base{name}TempWater'] = pct(t.undecided), f3(t.coverage_water)
        out[f'Base{name}TempWaterci'], out[f'Base{name}TempReach'] = ci(t, 'coverage_water'), pct(t.chips_reaching, 0)
        out[f'Base{name}TempReachci'] = ci(t, 'chips_reaching', lambda v: pct(v, 0))
        t, k = b.loc[(sp, .1, 'pixel_filled', '')], b.loc[(sp, .1, 'temperature', 'pixel_filled')]
        assert t.equals(k), 'the paper says these are the same sets'
        out[f'Base{name}PixFilledWater'], out[f'Base{name}PixFilledWaterci'] = f3(t.coverage_water), ci(t, 'coverage_water')
        out[f'Crc{name}WaterChips'] = int(m.loc[(sp, .1, 'crc'), 'water_chips'])
        for rule, r in (('crc', 'Crc'), ('threshold', 'Thr')):
            k = m.loc[(sp, .1, rule)]
            out[f'Crc{name}{r}Missed'], out[f'Crc{name}{r}Missedci'] = f3(k.mean_missed), ci(k, 'mean_missed')
            out[f'Crc{name}{r}Over'], out[f'Crc{name}{r}Area'] = int(k.over), f'{k.area_ratio:.1f}'
            out[f'Crc{name}{r}Areaci'] = ci(k, 'area_ratio', '{:.1f}'.format)
            out[f'Crc{name}{r}Flagged'] = pct(k.area_share, 0)
        k = m.loc[(sp, .1, 'crc')]
        out[f'Crc{name}CrcOverci'] = ci(k, 'over_share', lambda v: pct(v, 0))
        out[f'Crc{name}CrcOverShare'] = pct(k.over_share, 0)
    sign = [results.paper_baseline_gain('chip', 'spread', a, sp)[0] > 0 for a, sp in ((.05, 'test'), (.1, 'test'), (.05, 'bolivia'), (.1, 'bolivia'))]
    assert sign == [True, False, False, False], 'the paper says the sign is reversed at 90% and on Bolivia'
    k, big = m.loc[('test', .1, 'crc')], m.loc[('test', .1, 'crc_big')]
    out.update(CrcTestCrcOverSmall=int(k.over - k.over_big), CrcTestCrcOverBig=int(k.over_big), CrcTestCrcMissedBig=f3(k.mean_missed_big),
               CrcTestCrcMissedBigci=ci(k, 'mean_missed_big'), CrcTestBigMissed=f3(big.mean_missed), CrcTestBigMissedci=ci(big, 'mean_missed'),
               CrcTestBigArea=f'{big.area_ratio:.1f}')
    out['CrcMinP'] = f"{1 - m.loc[('test', .1, 'crc'), 'q_water']:.3f}"
    return out


# (alpha, rule, matched to, name); None = a gap between groups with the same share of undecided pixels
BASELINES = [(.1, 'threshold', '', 'Threshold at one half'), (.1, 'pixel', '', 'Pooled, 90\\%'), (.1, 'mondrian', '', 'Per class, 90\\%'), None,
             (.1, 'chip', '', 'Per chip, 90\\% = temperature'), (.1, 'spread', 'chip', 'Ensemble spread'), None,
             (.05, 'mondrian', '', 'Per class, 95\\%'), (.05, 'temperature', 'mondrian', 'Temperature'),
             (.05, 'spread', 'mondrian', 'Ensemble spread'), None,
             (.05, 'chip', '', 'Per chip, 95\\% = temperature'), (.05, 'spread', 'chip', 'Ensemble spread')]
MISSED = {'threshold': 'Threshold', 'pixel': 'Pooled', 'mondrian': 'Per class', 'chip': 'Per chip', 'crc': 'Risk control'}


def table_baselines() -> str:
    b, rows = results.paper_baselines(), []
    for row in BASELINES:
        if row is None:
            rows.append(r'\addlinespace')
            continue
        a, rule, to, name = row
        cells = [name]
        for sp in SPLITS:
            r = b.loc[(sp, a, rule, to)]
            cells += [pct(r.undecided), pct(r['empty']), f"{f3(r.coverage_water)} {ci(r, 'coverage_water')}",
                      f"{f3(r.coverage_dry)} {ci(r, 'coverage_dry')}"]
        rows.append(' & '.join(cells) + r' \\')
    return '\n'.join(rows) + '\n\\bottomrule\n'


def table_missed() -> str:
    m, rows = results.paper_missed_water(), []
    for sp, sname in SPLITS.items():
        for i, (rule, name) in enumerate(MISSED.items()):
            r = m.loc[(sp, .1, rule)]
            rows.append(' & '.join([sname if i == 0 else '', name, f"{f3(r.mean_missed)} {ci(r, 'mean_missed')}",
                                    f"{int(r.over)}/{int(r.water_chips)} {ci(r, 'over_share')}",
                                    f"{r.area_ratio:.1f} {ci(r, 'area_ratio', '{:.1f}'.format)}"]) + r' \\')
        rows.append(r'\addlinespace')
    return '\n'.join(rows[:-1]) + '\n\\bottomrule\n'


START, END = '<!-- results: written by paper/make_numbers.py, do not edit -->', '<!-- end of generated results -->'


def extra_results() -> str:
    """The results section of extra_results.md."""
    b, m, g = results.paper_baselines(), results.paper_missed_water(), results.paper_ranges()
    p1 = lambda x: f'{100 * x:.1f}%'
    p0 = lambda x: f'{100 * x:.0f}%'
    rng = lambda r, c, f: f'{f(r[c])} [{f(r[c + "_lo"])}, {f(r[c + "_hi"])}]'
    f2 = '{:.2f}'.format
    names = {'threshold': 'threshold 0.5', 'pixel': 'pooled', 'mondrian': 'per class', 'chip': 'per chip', 'temperature': 'temperature',
             'spread': 'spread', 'pixel_filled': 'pooled, empty as undecided', 'mondrian_filled': 'per class, empty as undecided',
             'crc': 'risk control', 'crc_dry_zero': 'risk control, dry chips count as zero loss', 'crc_big': 'risk control, calibrated on chips with ≥ 5,000 water px'}
    out = ['### Baselines', '']
    for sp, sname in (('test', 'Test split, 89 chips (83 with water)'), ('bolivia', 'Bolivia, 15 chips (all with water), one event')):
        n = b.loc[sp].iloc[0]
        assert f'{int(n.chips)} chips' in sname and (sp == 'bolivia' or f'{int(n.water_chips)} with water' in sname)
        out += [f'**{sname}.** 95% chip-bootstrap intervals in brackets.', '',
                '| Target | Rule | Matched to | Undecided | Empty | Coverage | Water | Dry | Chips at target | Chips at target on water |',
                '|---|---|---|---|---|---|---|---|---|---|']
        for a in (.1, .05):
            order = ['threshold', 'temperature', *METHODS, 'pixel_filled', 'mondrian_filled']
            keys = [(k, '') for k in order] + [(k, t) for t in order for k in ('temperature', 'spread')]
            for k in keys:
                if (sp, a, *k) in b.index:
                    r = b.loc[(sp, a, *k)]
                    own = ' (own cut-off)' if k == ('temperature', '') else ''
                    out.append(f"| {p0(1 - a)} | {names[k[0]]}{own} | {names.get(k[1], '')} | {p1(r.undecided)} | {p1(r['empty'])} | "
                               + ' | '.join(rng(r, c, f3) for c in ('coverage', 'coverage_water', 'coverage_dry')) + ' | '
                               + ' | '.join(rng(r, c, p0) for c in ('chips_reaching', 'water_chips_reaching')) + ' |')
        out.append('')
    out += ['Differences in coverage at the same undecided share, conformal minus baseline, on the same chips:', '',
            '| Split | Conformal version | Baseline | Water | Dry |', '|---|---|---|---|---|']
    for sp in SPLITS:
        for rule, base, a in (('pixel', 'threshold', .1), ('mondrian', 'threshold', .1), ('mondrian', 'temperature', .05),
                              ('mondrian', 'spread', .05), ('chip', 'spread', .1), ('chip', 'spread', .05)):
            out.append(f"| {SPLITS[sp]} | {names[rule]}, {p0(1 - a)} | {names[base]} | {gain(rule, base, a, sp, d=3).replace('-', '−')} | {gain(rule, base, a, sp, 'dry', 3).replace('-', '−')} |")
    t, q = b.loc[('test', .1, 'threshold', '')], b.loc[('test', .1, 'pixel', '')]
    out += ['', 'What this says:', '',
            f"- **Nobody undecided:** the plain threshold beats pooled conformal. It covers {f3(t.coverage_water)} of test water against "
            f"{f3(q.coverage_water)}, because pooled calibration at 90% aims below the accuracy the model already has "
            f"({f3(t.coverage)}) and gives {p1(q['empty'])} of pixels an empty set.",
            '- **Per chip equals temperature scaling** at a matched share, as stated in advance. Spread is about as good.',
            f"- **Empty sets change that comparison.** Counted as undecided instead of missed, pooled sets cover "
            f"{f3(b.loc[('test', .1, 'pixel_filled', ''), 'coverage_water'])} of test water, and are then the same sets as temperature scaling at that share.",
            '- **Per class is different and costs more than it gains in pixels.** Against temperature scaling at the same undecided share '
            f"(95% target) it loses {dry_per_water('test'):.1f} dry pixels for each water pixel gained on the test split and "
            f"{dry_per_water('bolivia'):.1f} on Bolivia. Coverage of all pixels changes by {gain('mondrian', 'temperature', .05, 'test', 'all', 3).replace('-', '−')} "
            f"and {gain('mondrian', 'temperature', .05, 'bolivia', 'all', 3).replace('-', '−')}. That can be worth it when missed water is the worse error.",
            '- So the conformal step does not find doubtful pixels better. It ties the cut-off to a coverage target, with a guarantee where '
            'one applies. Temperature scaling has a cut-off of its own, with no guarantee; here it is more cautious (more undecided, more water covered).',
            '', '### Missed water per chip', '',
            '"Area" is the area where water is in the set, divided by the labelled water area.', '',
            '| Split | Target | Rule | Calibration chips | Water if P ≥ | Mean missed share | Chips over target | Area ratio | Mean missed, chips with ≥ 5,000 water px |',
            '|---|---|---|---|---|---|---|---|---|']
    for sp in SPLITS:
        for a in (.1, .05):
            for rule in ('threshold', *METHODS, 'crc', 'crc_dry_zero', 'crc_big'):
                r = m.loc[(sp, a, rule)]
                out.append(f"| {SPLITS[sp]} | {p0(a)} | {names[rule]} | {int(r.cal_chips) or ''} | {1 - r.q_water:.3f} | {rng(r, 'mean_missed', f3)} | "
                           f"{int(r.over)} of {int(r.water_chips)}, {rng(r, 'over_share', p0)} | {rng(r, 'area_ratio', f2)} | {rng(r, 'mean_missed_big', f3)} (n = {int(r.big_chips)}) |")
    r, bo = m.loc[('test', .1, 'crc')], m.loc[('bolivia', .1, 'crc')]
    out += ['', 'What this says:', '',
            f"- **The test average is below the target, single chips are not all.** Mean missed share {rng(r, 'mean_missed', f3)} at a 10% "
            f"target; the interval reaches past the target. {int(r.over)} of {int(r.water_chips)} chips, {rng(r, 'over_share', p0)}, still miss more than 10% of their water.",
            f"- **Chips with little water drive both.** {int(r.over - r.over_big)} of those {int(r.over)} chips have fewer than 5,000 water pixels. Among the "
            f"{int(r.big_chips)} chips with more, the mean is {rng(r, 'mean_missed_big', f3)} and {int(r.over_big)} exceed the target. The loss gives a "
            'small pond the weight of a large flood, and the very low cut-off pays for that.',
            '- **The rules sit on one trade-off.** For water, every row is a cut-off on the same probability. Risk control misses less because it '
            'flags more, not because it ranks pixels better.',
            f"- **The price is area.** Water is in the set on {p0(r.area_share)} of the pixels, against {p0(r.water_share)} labelled water: "
            f"{f2(r.area_ratio)} times the labelled area.",
            f"- **Bolivia** ({int(bo.water_chips)} chips, no guarantee): {rng(bo, 'mean_missed', f3)}. Too few chips to say whether the target is held.",
            '- Leaving dry chips out or giving them zero loss changes little here, because most calibration chips contain water.',
            '- The last column and the split by water pixels were added after seeing the results, so that the variant calibrated on large-water chips is also judged on '
            'such chips. They are not part of the rules fixed in advance.', '',
            '**What is and is not new.** Nisfer et al. (arXiv:2611.33235, read in full) already use conformal risk control with a 512 × 512 '
            'chip as the unit and the missed share of each chip\'s water as the loss, averaged over chips. **So the method is not new.** They '
            'report predicted area too. Not in their paper: how many single chips still exceed the target, and the comparison with pooled, '
            'per-class and per-chip coverage calibration on one model. Ours also differs in keeping only chips with water. It is a weaker test '
            'in one way: they hold out whole events, while our test chips come from the training events and only Bolivia is new.', '',
            '### Area and people as ranges, Sindh box', '',
            '**Sums over sets, not a 90% or 95% interval for the area or the people.**', '',
            '| Sets | Target | Lower km² | Upper km² | Lower people | Upper people | Empty sets, km² |', '|---|---|---|---|---|---|---|']
    n = lambda x: f'{round(x):,}'
    mil = lambda x: f'{x / 1e6:.2f} million'
    for (rule, a) in (('threshold', 0), ('mondrian', .1), ('mondrian', .05), ('chip', .1), ('chip', .05)):
        r = g.loc[(rule, a)]
        out.append(f"| {names[rule]} | {p0(1 - a) if a else ''} | {n(r.lower_km2)} | {n(r.upper_km2)} | {mil(r.lower_people)} | {mil(r.upper_people)} | {n(r.empty_km2)} |")
    t, c, k = g.loc[('threshold', 0)], g.loc[('mondrian', .05)], g.loc[('chip', .05)]
    assert t.lower_km2 < c.lower_km2 and k.lower_km2 < t.lower_km2 < k.upper_km2
    out += ['', f"Mapped land: {n(t.mapped_km2)} km² with {mil(t.mapped_people)} people (WorldPop 2020, a model of where people live, not a count of "
            'who was there).', '',
            f"- The two ranges disagree. Per class (95%) gives {n(c.lower_km2)}–{n(c.upper_km2)} km², and the plain threshold's {n(t.lower_km2)} km² "
            f"is *below* it. Per chip (95%) gives {n(k.lower_km2)}–{n(k.upper_km2)} km². This is why neither may be read as an interval for the truth.",
            '- At 90%, per-class sets are never undecided here, so lower equals upper. That is not certainty: the empty sets hold the doubt.',
            '- "People" means people whose home cell is under that set, not people affected or displaced. Radar misses water under roofs and trees.',
            '- The thresholds come from Sen1Floods11. Nothing here has been checked against Sindh labels.']
    return '\n'.join(out)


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


def notes() -> str:
    text = (HERE / 'extra_results.md').read_text(encoding='utf8')
    before, rest = text.split(START)
    return f'{before}{START}\n\n{extra_results()}\n\n{END}{rest.split(END)[1]}'


def render() -> dict:
    head = '% Written by paper/make_numbers.py from data/. Do not edit.\n'
    return {'numbers.tex': head + ''.join(f'\\newcommand{{\\{k}}}{{{v}}}\n' for k, v in numbers().items()),
            'table_coverage.tex': head + table(), 'table_baselines.tex': head + table_baselines(),
            'table_missed.tex': head + table_missed(), 'extra_results.md': notes()}


if __name__ == '__main__':
    for name, text in render().items():
        (HERE / name).write_text(text, encoding='utf8', newline='\n')
        print('wrote', name, text.count('\n'), 'lines')
