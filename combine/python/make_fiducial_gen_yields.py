#!/usr/bin/env python3
"""
make_fiducial_gen_yields.py -- gen-level fiducial yields of the signal, per
theory variation, from the gen-workflow coffea output (workflow_gen.py /
config_fiducial_v4.py).

Gives the two gen-level inputs of the fiducial cross section fit:

  sigma_fid(predicted)   the nominal yield in the fiducial categories divided
                         by the luminosity -- the number r is multiplied by;
  variations             N_fid(variation) / N_fid(nominal) for every Up/Down
                         weight variation, summed over the signal samples --
                         the acceptance-side effect that
                         make_fiducial_cards.py --signal-theory gen divides
                         out of the reco templates.

The yield of a category is the integral (flow included) of ONE histogram
variable over that category, per entry of its 'variation' axis. Pass the
fiducial categories with --categories; they are SUMMED, so they must be
mutually exclusive (e.g. the four boosted/resolved x e/mu fiducial
categories -- not an inclusive one together with its sub-categories).

The histograms carry whatever weights AND skim the config applied. Use the
output of config_fiducial_v4_genonly.py (no reco skim, generator-side weights
only, unskimmed NanoAOD). The fid_* categories of config_fiducial_v4.py sit
behind the reco skim and trigger and carry the reco scale factors, so their
yields are NOT the fiducial cross section. --total-category (a category with no selection)
prints the acceptance, to be compared with the number from the acceptance
study.

  python3 python/make_fiducial_gen_yields.py \
      --coffea <output of config_fiducial_v4_genonly.py>/output_all.coffea \
      --categories fid_boo_mu,fid_boo_e,fid_res_mu,fid_res_e \
      --total-category baseline \
      --lumi-fb 59.83 --output config/fiducial_v4_gen_yields_2018.yaml
  (--list prints the categories, variables and signal samples in the file.)
"""
import argparse
import fnmatch
import sys
from collections import defaultdict

import coffea.util
import yaml


def _val(x):
    return float(getattr(x, 'value', x))


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--coffea', nargs='+', required=True)
    ap.add_argument('--categories', default=None,
                    help='comma-separated, mutually exclusive fiducial '
                         'categories (summed)')
    ap.add_argument('--variable', default=None,
                    help='histogram to integrate (default: the first one '
                         'that has all the categories)')
    ap.add_argument('--signal-pattern', default='*dipoleRecoil*')
    ap.add_argument('--total-category', default=None)
    ap.add_argument('--lumi-fb', type=float, default=None)
    ap.add_argument('--output', default=None)
    ap.add_argument('--list', action='store_true')
    args = ap.parse_args()

    outs = [coffea.util.load(p) for p in args.coffea]

    def signal_hists(var):
        for out in outs:
            for sample, by_ds in out.get('variables', {}).get(var, {}).items():
                if fnmatch.fnmatchcase(sample, args.signal_pattern):
                    for ds, h in by_ds.items():
                        yield sample, ds, h

    all_vars = sorted({v for out in outs for v in out.get('variables', {})})
    if args.list or not args.categories:
        cats, samples = set(), set()
        for var in all_vars:
            for sample, _ds, h in signal_hists(var):
                samples.add(sample)
                cats.update(list(h.axes['cat']))
        print('signal samples:', *sorted(samples), sep='\n  ')
        print('categories:', *sorted(cats), sep='\n  ')
        print('variables:', *all_vars, sep='\n  ')
        if not args.list:
            sys.exit('\nERROR: pass --categories')
        return

    cats = [c.strip() for c in args.categories.split(',') if c.strip()]
    need = cats + ([args.total_category] if args.total_category else [])

    var = args.variable
    if var is None:
        for cand in all_vars:
            hs = list(signal_hists(cand))
            if hs and all(set(need) <= set(h.axes['cat']) for _s, _d, h in hs):
                var = cand
                break
        if var is None:
            sys.exit(f'ERROR: no variable has all of {need} for the signal '
                     f'samples; run with --list')
    hs = list(signal_hists(var))
    if not hs:
        sys.exit(f'ERROR: no signal sample matching {args.signal_pattern!r} '
                 f'for variable {var!r}')

    nominal = defaultdict(float)          # sample -> fiducial nominal yield
    varied = defaultdict(lambda: defaultdict(float))   # variation -> sample -> yield
    total = defaultdict(float)
    for sample, ds, h in hs:
        have = set(h.axes['cat'])
        if not set(need) <= have:
            sys.exit(f'ERROR: {sample}/{ds} lacks categories '
                     f'{sorted(set(need) - have)}; present: {sorted(have)}')
        for v in list(h.axes['variation']):
            y = sum(_val(h[{'cat': c, 'variation': v}].sum(flow=True))
                    for c in cats)
            if v == 'nominal':
                nominal[sample] += y
            else:
                varied[v][sample] += y
        if args.total_category:
            total[sample] += _val(h[{'cat': args.total_category,
                                     'variation': 'nominal'}].sum(flow=True))

    n_nom = sum(nominal.values())
    if n_nom <= 0:
        sys.exit('ERROR: nominal fiducial yield is not positive')

    def summed(v):
        # a sample without this variation contributes its nominal
        return sum(varied[v].get(s, nominal[s]) for s in nominal)

    variations, one_sided = {}, []
    for v in sorted(varied):
        if not v.endswith('Up'):
            continue
        base = v[:-2]
        if base + 'Down' not in varied:
            one_sided.append(base)
            continue
        variations[base] = {'Up': summed(v) / n_nom,
                            'Down': summed(base + 'Down') / n_nom}

    print(f'variable: {var}   fiducial categories: {", ".join(cats)}')
    print(f'{"signal sample":80s} {"N_fid":>12s}' +
          (f' {"acceptance":>11s}' if args.total_category else ''))
    for s in sorted(nominal):
        acc = (f' {nominal[s] / total[s]:11.5f}'
               if args.total_category and total[s] > 0 else '')
        print(f'{s[:80]:80s} {nominal[s]:12.4f}{acc}')
    print(f'{"TOTAL":80s} {n_nom:12.4f}' +
          (f' {n_nom / sum(total.values()):11.5f}'
           if args.total_category and sum(total.values()) > 0 else ''))
    if args.lumi_fb:
        print(f'sigma_fid(predicted) = {n_nom / args.lumi_fb:.4f} fb '
              f'(at {args.lumi_fb} fb^-1)')
    print(f'\n{len(variations)} Up/Down variation(s); effect on the fiducial '
          f'yield (non-PDF shown):')
    for b, r in variations.items():
        if not b.startswith('LHEPdfWeight'):
            print(f'  {b:<50s} Up {100 * (r["Up"] - 1):+7.2f}%  '
                  f'Down {100 * (r["Down"] - 1):+7.2f}%')
    pdf = [0.5 * abs(r['Up'] - r['Down']) for b, r in variations.items()
           if b.startswith('LHEPdfWeight')]
    if pdf:
        print(f'  PDF: {len(pdf)} eigenvariations, quadrature sum '
              f'{100 * sum(x * x for x in pdf) ** 0.5:.2f}%')
    if one_sided:
        print(f'  [note] {len(one_sided)} variation(s) with no Down partner '
              f'skipped: {", ".join(one_sided[:5])}')

    if args.output:
        doc = {
            'files': list(args.coffea),
            'variable': var,
            'categories': cats,
            'nominal': {s: float(y) for s, y in sorted(nominal.items())},
            'total_nominal': float(n_nom),
            'variations': variations,
        }
        if args.lumi_fb:
            doc['lumi_fb'] = args.lumi_fb
            doc['sigma_fid_fb'] = float(n_nom / args.lumi_fb)
        with open(args.output, 'w') as fh:
            yaml.safe_dump(doc, fh, sort_keys=False)
        print(f'\nwritten: {args.output}')


if __name__ == '__main__':
    main()
