#!/usr/bin/env python3
"""
make_run2_plot_histfile.py -- build a Run-2 plot-only histogram file FROM A
DATACARD, for the existing plot_stacked.py.

Everything is taken from the card, not assumed: the shapes lines say which
file and which directory each bin reads (combineCards.py bakes the original
channel into per-bin shapes lines), and the process columns say which
templates are actually in the fit -- a process dropped at card-building time
is excluded here too. Bins of different years that point at the same original
channel name (resolved_mu, ttbar_cr_boosted_e, ...) are summed bin-by-bin
into one channel of that name, which is exactly the layout plot_stacked.py
expects.

  python3 python/make_run2_plot_histfile.py \
      --card cards_run2/combined/datacard.txt \
      --output plots_run2/histograms_run2_plotonly.root

  python3 python/plot_stacked.py \
      --rootfile plots_run2/histograms_run2_plotonly.root \
      --outdir plots_run2/stacked --blind-above 0

PLOT-ONLY, NOT FOR FITS: systematic variations are deliberately left out --
their names are year-decorrelated, so a cross-year sum of same-named
variations does not exist by construction. Nominal templates (card processes
only) and data_obs are summed; bin edges must agree across years (same
binning config everywhere) and the script aborts if they do not; variances
(sumw2) are summed so MC-stat hatching stays correct.
"""
import argparse
import io
import os
import sys

import numpy as np
import uproot

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_histograms import make_bh


def parse_card(card_path):
    """(shapes, bin_procs): per-bin template source and process content.

    shapes: {bin: (abs_file, channel_dir)} from the per-bin generic shapes
    lines ('shapes * <bin> <file> <dir>/$PROCESS ...'); a '*'-bin generic
    line, as in the single-year cards, applies to every bin.
    bin_procs: {bin: set(process names in the card's columns)}.
    """
    base = os.path.dirname(os.path.abspath(card_path))
    generic = None            # (file, dir) from a 'shapes * * ...' line
    shapes = {}
    bin_row, proc_row = None, None
    bin_rows_seen = 0
    for raw in open(card_path):
        tok = raw.split()
        if not tok or raw.lstrip().startswith(('#', '-')):
            continue
        if tok[0] == 'shapes' and len(tok) >= 5 and tok[1] != 'data_obs':
            fpath = os.path.normpath(os.path.join(base, tok[3]))
            pat = tok[4]
            if not pat.endswith('$PROCESS'):
                continue
            chdir = pat[: -len('$PROCESS')].rstrip('/')
            if '$CHANNEL' in chdir:
                chdir = None          # resolved per bin below
            if tok[2] == '*':
                generic = (fpath, chdir)
            else:
                shapes[tok[2]] = (fpath, chdir)
        elif tok[0] == 'bin':
            bin_rows_seen += 1
            if bin_rows_seen == 2:    # the process-table bin row
                bin_row = tok[1:]
        elif tok[0] == 'process' and bin_row is not None and proc_row is None:
            proc_row = tok[1:]

    if bin_row is None or proc_row is None:
        raise SystemExit(f'{card_path}: could not parse the process table')
    bin_procs = {}
    for b, p in zip(bin_row, proc_row):
        bin_procs.setdefault(b, set()).add(p)

    out = {}
    for b in bin_procs:
        fpath, chdir = shapes.get(b, generic or (None, None))
        if fpath is None:
            raise SystemExit(f'{card_path}: no shapes line covers bin {b!r}')
        out[b] = (fpath, chdir if chdir is not None else b)
    return out, bin_procs


def read_file_once(cache, path):
    if path not in cache:
        with open(path, 'rb') as fh:           # plain read: EOS mmap quirk
            f = uproot.open(io.BytesIO(fh.read()))
        d = {}
        for key, cls in f.classnames(cycle=False).items():
            if cls.startswith('TDirectory'):
                continue
            ch, _, name = key.partition('/')
            if not name or name.endswith(('Up', 'Down')):
                continue
            h = f[key]
            vals, edges = h.to_numpy(flow=False)
            d[key] = (np.asarray(vals, dtype=np.float64),
                      np.asarray(h.variances(), dtype=np.float64),
                      np.asarray(edges, dtype=np.float64))
        cache[path] = d
        print(f'  read {path}: {len(d)} nominal/data templates')
    return cache[path]


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--card', required=True,
                    help='the datacard to plot, e.g. '
                         'cards_run2/combined/datacard.txt')
    ap.add_argument('--output', required=True)
    args = ap.parse_args()

    shapes, bin_procs = parse_card(args.card)
    print(f'{args.card}: {len(bin_procs)} bins')

    cache, total, contrib = {}, {}, {}
    for b, (fpath, chdir) in sorted(shapes.items()):
        hists = read_file_once(cache, fpath)
        wanted = bin_procs[b] | {'data_obs'}
        found = 0
        for proc in sorted(wanted):
            key = f'{chdir}/{proc}'
            if key not in hists:
                if proc != 'data_obs':
                    print(f'  [warn] {b}: card process {proc!r} has no '
                          f'template {key} in {os.path.basename(fpath)}')
                continue
            found += 1
            v, var, e = hists[key]
            out_key = key               # grouped by the ORIGINAL channel name
            if out_key not in total:
                total[out_key] = [v.copy(), var.copy(), e.copy()]
            else:
                tv, tvar, te = total[out_key]
                if len(te) != len(e) or np.max(np.abs(te - e)) > 1e-9:
                    raise SystemExit(
                        f'ERROR: bin edges of {out_key} differ between the '
                        f'years feeding it -- refusing to sum.')
                total[out_key] = [tv + v, tvar + var, te]
            contrib[out_key] = contrib.get(out_key, 0) + 1
        if found == 0:
            print(f'  [warn] bin {b}: nothing read (directory {chdir!r})')

    n_years = max(contrib.values()) if contrib else 0
    partial = sorted(k for k, n in contrib.items() if n != n_years)
    if partial:
        print(f'  [note] {len(partial)} template(s) present in only some of '
              f'the {n_years} year(s) feeding each channel:')
        for k in partial[:8]:
            print(f'      {k}')
        if len(partial) > 8:
            print(f'      ... and {len(partial) - 8} more')

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with uproot.recreate(args.output) as fout:
        for key in sorted(total):
            v, var, e = total[key]
            fout[key] = make_bh(v, var, e)
    chans = sorted({k.split('/', 1)[0] for k in total})
    print(f'Wrote {args.output}: {len(total)} templates in '
          f'{len(chans)} channels ({", ".join(chans)})')


if __name__ == '__main__':
    main()
