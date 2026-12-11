#!/usr/bin/env python3
"""
check_inputs_config.py -- preflight an inputs_<year>.yaml before any
histogramming: every process entry must actually load.

make_histograms.py SILENTLY skips a process whose file holds no sample key
equal to the YAML process name, and silently drops every dataset whose key
fails the dataset-year guard (_dataset_matches_year). Either way the process
just vanishes from the templates. This reports, per process:
  file exists | sample key found | datasets passing the year guard
and exits nonzero if any process would contribute nothing.

Run inside the pocketcoffea apptainer, cwd = VBSfit:
  python3 python/check_inputs_config.py --config config/inputs_2016_PreVFP.yaml
"""
import argparse
import os
import sys

import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_histograms import _dataset_matches_year, load_coffea_cached


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', required=True)
    ap.add_argument('--variable', default='bdt_resolved_mu',
                    help='a variable every file should carry (default %(default)s)')
    args = ap.parse_args()

    with open(args.config) as fh:
        config = yaml.safe_load(fh)
    years = list(config['years'].keys())
    if len(years) != 1:
        print(f'[note] {len(years)} years in {args.config}; the loaders use '
              f'the first: {years[0]!r}')
    year = years[0]
    yc = config['years'][year]

    bad = []
    print(f'{args.config}: year {year!r} (YAML type {type(year).__name__})')
    for kind in ('signal', 'background', 'data'):
        for proc, pcfg in (yc.get(kind) or {}).items():
            flist = pcfg.get('files', [pcfg.get('file')])
            n_ds = n_ok = 0
            status = []
            for fpath in flist:
                if not fpath or not os.path.exists(fpath):
                    status.append(f'MISSING {fpath}')
                    continue
                f = load_coffea_cached(fpath)
                variables = f.get('variables', {})
                if args.variable not in variables:
                    status.append(f'no variable {args.variable}')
                    continue
                if proc not in variables[args.variable]:
                    keys = sorted(variables[args.variable])[:4]
                    status.append(f'sample key {proc!r} NOT in file '
                                  f'(file has: {", ".join(keys)}...)')
                    continue
                for ds in variables[args.variable][proc]:
                    n_ds += 1
                    if _dataset_matches_year(ds, proc, year):
                        n_ok += 1
                    else:
                        status.append(f'dataset {ds!r} fails the {year} guard')
            ok = n_ok > 0
            if not ok:
                bad.append(proc)
            print(f'  [{"ok" if ok else "FAIL"}] {kind:<10} {proc:<60} '
                  f'datasets {n_ok}/{n_ds}' + ('' if not status else
                                               '  -- ' + '; '.join(status[:2])))
    if bad:
        print(f'\n{len(bad)} process(es) would contribute NOTHING: '
              + ', '.join(bad))
        sys.exit(1)
    print('\nAll processes load.')


if __name__ == '__main__':
    main()
