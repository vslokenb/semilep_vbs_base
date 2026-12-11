#!/usr/bin/env python3
"""
validate_datacards.py -- check that a produced datacard and the histogram file
it points at are mutually consistent, template by template.

Run it after make_datacards.py (needs uproot, so the apptainer env):

  python3 python/validate_datacards.py cards_cr_2017/*/datacard.txt \
      --year 2017 \
      --source-histfile histograms/histograms_cr_2017.root

WHAT IT CHECKS
  1. No duplicate nuisance names in the card (duplicates silently merge in
     combine's parser).
  2. Every '1' in a shape row has BOTH Up and Down templates in the shapes
     file, with signed integrals > 0 (combine's "Bogus norm" criterion) and
     normalization kappas inside [1e-4, 100] (outside that the template is
     cancellation noise or a broken variation).
  3. Every process column's nominal template exists, has a positive signed
     integral (combine's "Null norm" criterion), and its clipped integral
     matches the card's rate column.
  4. data_obs exists per bin and matches the observation row.
  5. Every rateParam's bin pattern matches at least one bin and its process
     exists in those bins; with --year, the parameter name must carry the
     year suffix (the cross-year decorrelation contract).
  6. With --source-histfile: every template in the shapes file whose key does
     NOT exist in the source file must be a faithful copy (bin values AND
     bin errors) of the source template its name was derived from by the
     decorrelation renaming (year tag, _yr tag, MC-group tag). This is the
     direct check that the renaming preserved every template's content --
     the failure mode behind the Regrouped-JES collision, where an alias
     silently REPLACED a different nuisance's template.

Exit status: 0 only if every card passes.
"""
import argparse
import fnmatch
import os
import re
import sys

import numpy as np

YEAR_TAG_RE = re.compile(r'_(yr)?20\d{2}(_(Pre|Post)VFP)?$')
GROUP_TAG_RE = re.compile(r'_(signal|TTbar|WJets|DY|SingleTop|Nonprompt|Diboson)$')

KAPPA_MIN, KAPPA_MAX = 1e-4, 100.0
RATE_RTOL = 5e-4


class RootDict(dict):
    """{key: (values, variances)} view of a ROOT file, injectable in tests."""

    @classmethod
    def from_file(cls, path):
        import uproot
        out = cls()
        with uproot.open(path) as f:
            for key, classname in f.classnames(cycle=False).items():
                if classname.startswith('TDirectory'):
                    continue
                h = f[key]
                out[key] = (np.asarray(h.values(), dtype=np.float64),
                            np.asarray(h.variances(), dtype=np.float64))
        return out


def parse_card(path):
    """Minimal datacard parser for the layout make_datacards.py writes."""
    card = {'shapes': [], 'bins_obs': [], 'columns': [], 'shape_rows': [],
            'lnn_rows': [], 'rate_params': []}
    bin_rows, proc_rows, rate_row = [], [], None
    for raw in open(path):
        line = raw.strip()
        if not line or line.startswith(('#', '-')):
            continue
        tok = line.split()
        if tok[0] == 'shapes':
            card['shapes'].append(tok[1:])
        elif tok[0] == 'bin':
            bin_rows.append(tok[1:])
        elif tok[0] == 'observation':
            card['bins_obs'] = [float(x) for x in tok[1:]]
        elif tok[0] == 'process':
            proc_rows.append(tok[1:])
        elif tok[0] == 'rate':
            rate_row = [float(x) for x in tok[1:]]
        elif len(tok) > 2 and tok[1] == 'shape':
            card['shape_rows'].append((tok[0], tok[2:]))
        elif len(tok) > 2 and tok[1] == 'lnN':
            card['lnn_rows'].append((tok[0], tok[2:]))
        elif len(tok) > 2 and tok[1] == 'rateParam':
            card['rate_params'].append((tok[0], tok[2], tok[3], tok[4:]))
    if len(bin_rows) != 2 or len(proc_rows) != 2 or rate_row is None:
        raise SystemExit(f'{path}: unexpected card layout '
                         f'({len(bin_rows)} bin rows, {len(proc_rows)} '
                         f'process rows)')
    card['obs_bins'] = bin_rows[0]
    names, indices = proc_rows
    card['columns'] = list(zip(bin_rows[1], names,
                               [int(i) for i in indices], rate_row))
    return card


def strip_candidates(syst):
    """Raw template names a renamed nuisance could have come from, in the
    reverse order of how make_datacards.py applies its tags."""
    out, cand = [], syst
    for _ in range(4):
        stripped = YEAR_TAG_RE.sub('', cand)
        if stripped != cand:
            cand = stripped
            out.append(cand)
            continue
        m = GROUP_TAG_RE.search(cand)
        if m:
            cand = cand[: m.start()]
            out.append(cand)
        else:
            break
    return out


def validate_card(path, hists, source=None, year=None):
    errors, warnings = [], []
    card = parse_card(path)
    cols = card['columns']

    # 1. duplicate nuisance names
    seen = {}
    for name, _ in card['shape_rows'] + card['lnn_rows']:
        seen[name] = seen.get(name, 0) + 1
    for name, n in seen.items():
        if n > 1:
            errors.append(f'duplicate nuisance name in card: {name} (x{n})')

    # 3./4. nominals, rates, data_obs
    for b, obs in zip(card['obs_bins'], card['bins_obs']):
        key = f'{b}/data_obs'
        if key not in hists:
            errors.append(f'missing {key}')
        else:
            tot = float(np.sum(hists[key][0]))
            if abs(tot - obs) > max(RATE_RTOL * max(abs(obs), 1.0), 1e-3):
                errors.append(f'{key}: integral {tot:.4f} != observation {obs:.4f}')
    for b, p, _idx, rate in cols:
        key = f'{b}/{p}'
        if key not in hists:
            errors.append(f'missing nominal {key}')
            continue
        v = hists[key][0]
        raw, clip = float(np.sum(v)), float(np.sum(np.maximum(v, 0.0)))
        if raw <= 0:
            errors.append(f'{key}: signed nominal integral {raw:.3g} <= 0 '
                          f'("Null norm" in combine)')
        if abs(clip - rate) > RATE_RTOL * max(abs(rate), 1.0):
            errors.append(f'{key}: clipped integral {clip:.6f} != card rate {rate:.6f}')

    # 2. shape rows
    n_active = 0
    for syst, entries in card['shape_rows']:
        if len(entries) != len(cols):
            errors.append(f'{syst}: {len(entries)} columns for {len(cols)} processes')
            continue
        for (b, p, _i, _r), e in zip(cols, entries):
            if e == '-':
                continue
            n_active += 1
            nom_key = f'{b}/{p}'
            nom = float(np.sum(hists[nom_key][0])) if nom_key in hists else 0.0
            for d in ('Up', 'Down'):
                key = f'{b}/{p}_{syst}{d}'
                if key not in hists:
                    errors.append(f'active nuisance {syst} ({b},{p}): '
                                  f'missing template {key}')
                    continue
                integ = float(np.sum(hists[key][0]))
                if integ <= 0:
                    errors.append(f'{key}: signed integral {integ:.3g} <= 0 '
                                  f'("Bogus norm" in combine)')
                elif nom > 0:
                    kappa = integ / nom
                    if not (KAPPA_MIN < kappa < KAPPA_MAX):
                        errors.append(f'{key}: kappa {kappa:.3g} outside '
                                      f'({KAPPA_MIN:g}, {KAPPA_MAX:g})')
                    elif not (0.1 < kappa < 10.0):
                        warnings.append(f'{key}: large normalization effect '
                                        f'kappa={kappa:.3g}')

    # 5. rateParams
    bins = [b for b, *_ in cols]
    for name, bin_pat, proc_pat, _rest in card['rate_params']:
        hit_bins = [b for b in bins if fnmatch.fnmatchcase(b, bin_pat)]
        if not hit_bins:
            errors.append(f'rateParam {name}: bin pattern {bin_pat!r} matches '
                          f'no bin in this card')
            continue
        if not any(fnmatch.fnmatchcase(p, proc_pat)
                   for b, p, *_ in cols if b in hit_bins):
            errors.append(f'rateParam {name}: process {proc_pat!r} absent '
                          f'from its matched bins')
        if year and not re.search(r'_(yr)?%s$' % re.escape(year), name):
            errors.append(f'rateParam {name}: missing the _{year} suffix '
                          f'(cross-year decorrelation contract)')
    if year:
        for name, _ in card['lnn_rows']:
            if name.startswith('lumi') and not name.endswith(f'_{year}'):
                errors.append(f'lnN {name}: expected lumi_{year}')

    # 6. every non-source template must be a faithful alias of a source one
    n_alias = 0
    if source is not None:
        for key in hists:
            if key in source:
                continue
            ch_proc, _, tail = key.rpartition('_')
            # tail carries the direction; find the matching source by
            # progressively stripping decorrelation tags from the syst part
            mdir = re.search(r'(Up|Down)$', key)
            if not mdir:
                continue
            body, d = key[: mdir.start()], mdir.group(1)
            found = None
            for cand in strip_candidates(body):
                if f'{cand}{d}' in source:
                    found = f'{cand}{d}'
                    break
            if found is None:
                errors.append(f'{key}: not in the source file and no source '
                              f'template found by un-tagging its name')
                continue
            n_alias += 1
            av, avar = hists[key]
            sv, svar = source[found]
            if not (np.allclose(av, sv, rtol=0, atol=1e-9)
                    and np.allclose(avar, svar, rtol=0, atol=1e-9)):
                errors.append(f'{key}: content differs from its source '
                              f'{found} (renaming corrupted this template)')

    tag = 'PASS' if not errors else 'FAIL'
    print(f'[{tag}] {path}')
    print(f'       {len(cols)} columns, {len(card["shape_rows"])} shape rows, '
          f'{n_active} active (bin,proc,syst) entries'
          + (f', {n_alias} alias templates verified' if source is not None else ''))
    for w in warnings[:8]:
        print(f'       [warn] {w}')
    if len(warnings) > 8:
        print(f'       [warn] ... and {len(warnings) - 8} more')
    for e in errors[:20]:
        print(f'       [ERR]  {e}')
    if len(errors) > 20:
        print(f'       [ERR]  ... and {len(errors) - 20} more')
    return not errors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cards', nargs='+', help='datacard.txt paths')
    ap.add_argument('--year', default=None,
                    help='enforce the _<year> suffix contract on rateParams '
                         'and the lumi lnN')
    ap.add_argument('--source-histfile', default=None,
                    help='the ORIGINAL (pre-renaming) histogram file; enables '
                         'the alias-content check')
    args = ap.parse_args()

    source = (RootDict.from_file(args.source_histfile)
              if args.source_histfile else None)

    ok, cache = True, {}
    for cardpath in args.cards:
        card = parse_card(cardpath)
        generic = next((s for s in card['shapes'] if s[0] == '*'), None)
        if generic is None:
            print(f'[FAIL] {cardpath}: no generic shapes line')
            ok = False
            continue
        rootpath = os.path.normpath(
            os.path.join(os.path.dirname(cardpath), generic[2]))
        if rootpath not in cache:
            cache[rootpath] = RootDict.from_file(rootpath)
        if not validate_card(cardpath, cache[rootpath], source, args.year):
            ok = False

    print('\nAll cards PASS.' if ok else '\nFAILURES above.')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
