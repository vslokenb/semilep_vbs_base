#!/usr/bin/env python3
"""
validate_merged_cards.py -- check that a year-merged Run-2 card
(make_run2_merged_cards.py) carries the same systematic variations as the
unmerged combineCards card it was built from.

  python3 python/validate_merged_cards.py \
      --unmerged cards_run2_crdata_srasimov_flat_r12_b10/combined/datacard.txt \
      --merged   cards_run2_crdata_srasimov_flat_r12_b10_merged/combined/datacard.txt

The expectation is computed here directly from the UNMERGED card and its
per-year template files, independently of the builder's merge code (only the
card parser and the file reader are shared):

  shape nuisance   delta(bin) = sum over the year-eras it acts on of
                   (Up_y - nominal_y), same for Down
  lnN nuisance     delta = sum over the year-eras it acts on of
                   (kappa_y - 1) * N_y

and compared with what the merged card + histograms_merged.root say, for every
(channel, process, nuisance):

  yield effect     sum(delta) / N, with N = the Run-2 yield of that process
                   in that channel -- the "relative contribution on the total
                   yield" a year-specific nuisance must keep
  shape            max over BDT bins of |delta_merged - delta_unmerged| / N
                   (shape nuisances only; an lnN has no shape)

Also checked: merged nominal and data_obs = sum of the years, bin by bin;
nuisances or entries present on one side only.

Three tables are printed:
  1. year-specific nuisances: the effect inside the nuisance's own year(s),
     the same absolute shift expressed on the Run-2 yield (what the merged
     card must show), and what the merged card actually has
  2. per nuisance, the effect on the TOTAL channel yield (all processes),
     worst channel
  3. every (channel, process, nuisance) beyond tolerance, worst first

Exit status 1 if anything is beyond --tol (default 1e-3, absolute, on the
fractional effects above; lnN kappas are written with 4 decimals, so
differences up to ~5e-5 are rounding).
"""
import argparse
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_run2_merged_cards import (YEAR_BIN_RE, Source, applies, kappa_pair,
                                    parse_card, shape_source)

VARS = ('Up', 'Down')


def read(card, src, b, name):
    fpath, d = shape_source(card, b)
    return src.get(fpath, f'{d}/{name}'), f'{fpath}:{d}/{name}'


def collect(card, src, merged):
    """Nominals and nuisance deltas of one card, keyed by merged channel.

    Returns (nom, data, delta, years, problems):
      nom[(ch, p)]            summed nominal values per bin
      data[ch]                summed data_obs per bin
      delta[(name, ch, p)]    {'type', 'Up': array, 'Down': array,
                               'own_N': yield of the year-eras it acts on,
                               'acts': set(years), 'all': set(years)}
    """
    nom, data, delta, problems = {}, {}, {}, []
    seen_bins = []
    for col, (b, p) in enumerate(card.columns):
        if merged:
            year, ch = 'Run2', b
        else:
            m = YEAR_BIN_RE.match(b)
            if not m:
                sys.exit(f'--unmerged: bin {b!r} is not Y<year>_<channel>')
            year, ch = m.groups()
        t, where = read(card, src, b, p)
        if t is None:
            problems.append(f'missing nominal template {where}')
            continue
        v = t[0]
        nom[(ch, p)] = v.copy() if (ch, p) not in nom else nom[(ch, p)] + v
        if b not in seen_bins:
            seen_bins.append(b)
            d, where = read(card, src, b, 'data_obs')
            if d is None:
                problems.append(f'missing {where}')
            else:
                data[ch] = d[0].copy() if ch not in data else data[ch] + d[0]
        n_y = float(v.sum())
        for name, typ, vals in card.nuisances:
            rec = delta.setdefault((name, ch, p), {
                'type': typ, 'Up': np.zeros_like(v), 'Down': np.zeros_like(v),
                'own_N': 0.0, 'acts': set(), 'all': set()})
            rec['all'].add(year)
            if not applies(vals[col]):
                continue
            rec['acts'].add(year)
            rec['own_N'] += n_y
            if typ == 'lnN':
                kd, ku = kappa_pair(vals[col])
                # an lnN has no shape: spread it like the nominal
                rec['Up'] = rec['Up'] + (ku - 1.0) * v
                rec['Down'] = rec['Down'] + (kd - 1.0) * v
            else:
                for var in VARS:
                    s, where = read(card, src, b, f'{p}_{name}{var}')
                    if s is None:
                        problems.append(f'missing shape template {where}')
                        continue
                    rec[var] = rec[var] + (s[0] - v)
    # entries that act nowhere are not entries
    delta = {k: r for k, r in delta.items() if r['acts']}
    return nom, data, delta, problems


def frac(x, n):
    return float(np.sum(x)) / n if n else 0.0


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--unmerged', required=True)
    ap.add_argument('--merged', required=True)
    ap.add_argument('--tol', type=float, default=1e-3,
                    help='absolute tolerance on the fractional effects')
    ap.add_argument('--top', type=int, default=30,
                    help='rows shown in each table')
    ap.add_argument('--csv', default=None,
                    help='write every (channel, process, nuisance) comparison here')
    args = ap.parse_args()

    src = Source()
    nomU, dataU, dU, probU = collect(parse_card(args.unmerged), src, False)
    nomM, dataM, dM, probM = collect(parse_card(args.merged), src, True)
    n_fail = 0

    print('\n== input problems ==')
    for tag, probs in (('unmerged', probU), ('merged', probM)):
        for pr in probs[:args.top]:
            print(f'  [{tag}] {pr}')
        if len(probs) > args.top:
            print(f'  [{tag}] ... {len(probs) - args.top} more')
        n_fail += len(probs)
    if not probU and not probM:
        print('  none')

    # ---- nominal + data -------------------------------------------------
    print('\n== nominal templates and data_obs (merged vs sum of years) ==')
    worst = []
    for key in sorted(set(nomU) | set(nomM)):
        if key not in nomM:
            n = float(nomU[key].sum())
            # the builder drops a process whose Run-2 yield is <= 0
            if n > 0:
                worst.append((1.0, f'{key[0]}/{key[1]}: missing in merged (yield {n:.4g})'))
            continue
        if key not in nomU:
            worst.append((1.0, f'{key[0]}/{key[1]}: only in merged'))
            continue
        n = float(np.maximum(nomU[key], 0).sum()) or 1.0
        # the builder clips negative bins at 0 when writing
        d = float(np.max(np.abs(nomM[key] - np.maximum(nomU[key], 0)))) / n
        worst.append((d, f'{key[0]}/{key[1]}: max bin diff / yield = {d:.2e}'))
    for ch in sorted(set(dataU) | set(dataM)):
        if ch not in dataU or ch not in dataM:
            worst.append((1.0, f'{ch}/data_obs: on one side only'))
            continue
        n = float(dataU[ch].sum()) or 1.0
        d = float(np.max(np.abs(dataM[ch] - dataU[ch]))) / n
        worst.append((d, f'{ch}/data_obs: max bin diff / yield = {d:.2e}'))
    bad = sorted((w for w in worst if w[0] > args.tol), reverse=True)
    n_fail += len(bad)
    print(f'  {len(worst)} compared, {len(bad)} beyond tol; '
          f'largest difference {max((w[0] for w in worst), default=0):.2e}')
    for _, msg in bad[:args.top]:
        print('  [FAIL] ' + msg)

    # ---- per (channel, process, nuisance) -------------------------------
    rows = []
    for key in sorted(set(dU) | set(dM)):
        name, ch, p = key
        u, m = dU.get(key), dM.get(key)
        if (ch, p) not in nomM:
            continue                      # process dropped; reported above
        n = float(nomU[(ch, p)].sum()) if (ch, p) in nomU else 0.0
        if n <= 0:
            continue
        zero = np.zeros_like(nomU[(ch, p)])
        r = {'nuisance': name, 'channel': ch, 'process': p,
             'type': (u or m)['type'], 'yield': n,
             'years': '+'.join(sorted(u['acts'])) if u else '-',
             'year_specific': bool(u and u['acts'] != u['all']),
             'own_N': u['own_N'] if u else 0.0,
             'status': 'ok' if (u and m) else
                       ('missing in merged' if u else 'only in merged')}
        dev = 0.0
        for var in VARS:
            au = u[var] if u else zero
            am = m[var] if m else zero
            r[f'u{var}'] = frac(au, n)
            r[f'm{var}'] = frac(am, n)
            r[f'own{var}'] = frac(au, r['own_N'])
            dev = max(dev, abs(r[f'm{var}'] - r[f'u{var}']))
            r[f'shape{var}'] = (float(np.max(np.abs(am - au))) / n
                                if r['type'] != 'lnN' else 0.0)
            dev = max(dev, r[f'shape{var}'])
        r['dev'] = dev
        rows.append(r)

    # ---- table 1: year-specific nuisances -------------------------------
    print('\n== 1. year-specific nuisances: effect on the yield ==')
    print('   own-year  = shift / yield of the year-era(s) the nuisance acts on')
    print('   on Run 2  = the same shift / Run-2 yield (what the merged card must carry)')
    print('   merged    = what the merged card has')
    print(f'   {"nuisance":<44} {"years":<22} {"own-year up/dn":>17} '
          f'{"on Run 2 up/dn":>17} {"merged up/dn":>17}')
    agg = {}
    for r in rows:
        if not r['year_specific']:
            continue
        a = agg.setdefault(r['nuisance'], {'years': set(), 'N': 0.0, 'own': 0.0,
                                           'uUp': 0.0, 'uDown': 0.0,
                                           'mUp': 0.0, 'mDown': 0.0})
        a['years'].update(r['years'].split('+'))
        a['N'] += r['yield']
        a['own'] += r['own_N']
        for var in VARS:
            a['u' + var] += r['u' + var] * r['yield']
            a['m' + var] += r['m' + var] * r['yield']
    order = sorted(agg, key=lambda k: -max(abs(agg[k]['uUp']), abs(agg[k]['uDown'])) / agg[k]['N'])
    pct = lambda x: f'{100 * x:+.3f}'
    for name in order[:args.top]:
        a = agg[name]
        own = '/'.join(pct(a['u' + v] / a['own']) if a['own'] else 'n/a' for v in VARS)
        exp = '/'.join(pct(a['u' + v] / a['N']) for v in VARS)
        got = '/'.join(pct(a['m' + v] / a['N']) for v in VARS)
        print(f'   {name:<44} {"+".join(sorted(a["years"])):<22} {own:>17} {exp:>17} {got:>17}')
    if not agg:
        print('   (the unmerged card has no nuisance acting on a subset of year-eras)')
    elif len(order) > args.top:
        print(f'   ... {len(order) - args.top} more (sorted by size; --top to show)')
    print('   (percent; summed over every channel and process the nuisance touches)')

    # ---- table 2: effect on the total channel yield ---------------------
    print('\n== 2. effect on the TOTAL channel yield, worst channel per nuisance ==')
    ctot = {}
    for (ch, p), v in nomU.items():
        if (ch, p) in nomM:
            ctot[ch] = ctot.get(ch, 0.0) + float(v.sum())
    cagg = {}
    for r in rows:
        a = cagg.setdefault((r['nuisance'], r['channel']), [0.0, 0.0, 0.0, 0.0])
        for i, k in enumerate(('uUp', 'uDown', 'mUp', 'mDown')):
            a[i] += r[k] * r['yield']
    per_nuis = {}
    for (name, ch), a in cagg.items():
        t = ctot.get(ch, 0.0)
        if t <= 0:
            continue
        f = [x / t for x in a]
        d = max(abs(f[2] - f[0]), abs(f[3] - f[1]))
        if name not in per_nuis or d > per_nuis[name][0]:
            per_nuis[name] = (d, ch, f)
    ranked = sorted(per_nuis.items(), key=lambda kv: -kv[1][0])
    nbad2 = sum(1 for _, v in ranked if v[0] > args.tol)
    n_fail += nbad2
    print(f'   {len(ranked)} nuisances, {nbad2} beyond tol; showing the {min(args.top, len(ranked))} largest differences')
    print(f'   {"nuisance":<44} {"channel":<24} {"unmerged up/dn":>17} {"merged up/dn":>17} {"|diff|":>9}')
    for name, (d, ch, f) in ranked[:args.top]:
        print(f'   {name:<44} {ch:<24} {pct(f[0]) + "/" + pct(f[1]):>17} '
              f'{pct(f[2]) + "/" + pct(f[3]):>17} {100 * d:9.4f}')

    # ---- table 3: offenders ---------------------------------------------
    bad = sorted((r for r in rows if r['dev'] > args.tol), key=lambda r: -r['dev'])
    n_fail += len(bad)
    print(f'\n== 3. (channel, process, nuisance) beyond tol={args.tol:g} ==')
    print(f'   {len(rows)} compared, {len(bad)} beyond tol; '
          f'largest deviation {max((r["dev"] for r in rows), default=0):.2e}')
    if bad:
        print(f'   {"nuisance":<40} {"channel/process":<40} {"unmerged up/dn":>17} '
              f'{"merged up/dn":>17} {"shape dev":>10}  status')
        for r in bad[:args.top]:
            print(f'   {r["nuisance"]:<40} {r["channel"] + "/" + r["process"]:<40} '
                  f'{pct(r["uUp"]) + "/" + pct(r["uDown"]):>17} '
                  f'{pct(r["mUp"]) + "/" + pct(r["mDown"]):>17} '
                  f'{100 * max(r["shapeUp"], r["shapeDown"]):10.4f}  {r["status"]}')
        if len(bad) > args.top:
            print(f'   ... {len(bad) - args.top} more (--csv for all)')
    only = {}
    for r in rows:
        if r['status'] != 'ok':
            only.setdefault(r['status'], set()).add(r['nuisance'])
    for st, names in only.items():
        print(f'   {st}: {len(names)} nuisance(s) in at least one entry, e.g. '
              + ', '.join(sorted(names)[:6]))

    if args.csv:
        cols = ['nuisance', 'type', 'channel', 'process', 'years', 'year_specific',
                'yield', 'own_N', 'ownUp', 'ownDown', 'uUp', 'uDown', 'mUp', 'mDown',
                'shapeUp', 'shapeDown', 'dev', 'status']
        with open(args.csv, 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            for r in sorted(rows, key=lambda r: -r['dev']):
                w.writerow({c: r[c] for c in cols})
        print(f'\nwrote {args.csv}')

    print('\n' + ('VALIDATION PASSED' if n_fail == 0
                  else f'VALIDATION FAILED: {n_fail} item(s) beyond tolerance'))
    sys.exit(0 if n_fail == 0 else 1)


if __name__ == '__main__':
    main()
