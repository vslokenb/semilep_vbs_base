#!/usr/bin/env python3
"""
make_run2_merged_cards.py -- rebuild a Run-2 combination card with the YEARS
MERGED BIN-BY-BIN inside each channel, so the fit sees one set of bins per
channel instead of one per year-era (4x fewer bins and prop_bin parameters).

Card-driven, like make_run2_plot_histfile.py: everything is read from an
existing combineCards output (cards_run2/<cat>/datacard.txt), whose bins are
named Y<year>_<channel> and whose shapes lines name each year's file and
directory. Nothing about the nuisance model is assumed -- the rows and their
per-column '1'/'-' entries of the input card decide what each nuisance acts on.

  python3 python/make_run2_merged_cards.py \
      --card cards_run2/combined/datacard.txt \
      --outdir cards_run2_merged/combined

writes <outdir>/datacard.txt and <outdir>/histograms_merged.root.

HOW EACH PIECE IS MERGED (y runs over the year-eras feeding one channel)

  nominal, data_obs    sum over y, bin by bin; sumw2 summed, so autoMCStats
                       on the merged bin sees the combined MC statistics.

  shape nuisance X     Up_new = sum_y ( Up_y   where X acts on year y,
                                        nom_y  where it does not )
                       and the same for Down. A year-specific nuisance
                       (X acts on 2017 only) therefore becomes
                           X_up(2017) + nom(2016) + nom(2018),
                       i.e. it carries its ABSOLUTE variation onto the summed
                       yield; a year-correlated one is the plain sum of the
                       per-year variations. The nuisance keeps its name, so
                       the number of nuisances is unchanged -- only bins and
                       prop_bin parameters are reduced.

  lnN nuisance         yield-weighted kappa per (channel, process):
                           kappa_new = sum_y kappa_y * N_y / sum_y N_y
                       with kappa_y = 1 where the row has '-'. Same logic as
                       the shapes (the absolute yield change is preserved);
                       asymmetric 'down/up' entries are merged side by side.

  rateParam            kept, re-bound to the merged channel. Only possible if
                       the parameter acts on EVERY year of the channel (norms
                       correlated across years): a year-specific rateParam
                       would have to scale part of a summed template, which a
                       card cannot express -- the script aborts on that.

  autoMCStats          one line per merged channel (settings must agree).

A (channel, process, nuisance) whose merged Up or Down integral is not
positive is dropped from that nuisance with a warning, as make_datacards.py
does (combine aborts with "Bogus norm" otherwise).
"""
import argparse
import fnmatch
import io
import os
import re
import sys

import numpy as np

KAPPA_MIN = 1e-4
MERGED_HISTFILE = 'histograms_merged.root'
YEAR_BIN_RE = re.compile(r'^Y(20\d{2}(?:_(?:Pre|Post)VFP)?)_(.+)$')


# ---------------------------------------------------------------------------
# Card parsing
# ---------------------------------------------------------------------------

class Card:
    pass


def parse_card(path):
    base = os.path.dirname(os.path.abspath(path))
    lines = [ln.rstrip('\n') for ln in open(path)]
    toks = [ln.split() for ln in lines]

    def is_sep(t):
        return not t or t[0].startswith('#') or set(t[0]) == {'-'}

    c = Card()
    c.shapes, c.generic = {}, None
    rate_i = next((i for i, t in enumerate(toks) if t and t[0] == 'rate'), None)
    if rate_i is None:
        sys.exit(f'{path}: no rate line -- not a datacard')
    table = [i for i in range(rate_i - 1, -1, -1) if not is_sep(toks[i])][:3]
    proc_idx_i, proc_i, bin_i = table
    if toks[bin_i][0] != 'bin' or toks[proc_i][0] != 'process':
        sys.exit(f'{path}: could not locate the process table')
    names, idx = toks[proc_i][1:], toks[proc_idx_i][1:]
    if not re.fullmatch(r'-?\d+', idx[0]):
        names, idx = idx, names
    c.columns = list(zip(toks[bin_i][1:], names))
    c.proc_index = {}
    for p, i in zip(names, idx):
        c.proc_index[p] = int(i)

    for t in toks[:bin_i]:
        if is_sep(t):
            continue
        if t[0] == 'shapes' and len(t) >= 5 and t[1] != 'data_obs':
            if not t[4].endswith('$PROCESS'):
                continue
            d = t[4][:-len('$PROCESS')].rstrip('/')
            entry = (os.path.normpath(os.path.join(base, t[3])),
                     None if '$CHANNEL' in d else d)
            if t[2] == '*':
                c.generic = entry
            else:
                c.shapes[t[2]] = entry

    c.nuisances, c.rateparams, c.automc, c.passthrough = [], [], {}, []
    ncol = len(c.columns)
    for i in range(rate_i + 1, len(toks)):
        t = toks[i]
        if is_sep(t):
            continue
        if len(t) >= 2 and t[1] == 'rateParam':
            if len(t) < 5:
                sys.exit(f'{path}: malformed rateParam line: {lines[i]}')
            rest = t[4:]
            if not re.fullmatch(r'[-+0-9.eE]+', rest[0]):
                sys.exit(f'{path}: formula rateParam {t[0]!r} is not '
                         f'supported by the year merge: {lines[i]}')
            c.rateparams.append((t[0], t[2], t[3], tuple(rest)))
        elif len(t) >= 2 and t[1] == 'autoMCStats':
            c.automc[t[0]] = tuple(t[2:])
        elif len(t) >= 2 and t[1] in ('param', 'extArg', 'group', 'flatParam'):
            c.passthrough.append(lines[i])
        elif len(t) >= 2 and (t[1] == 'lnN' or t[1].startswith('shape')):
            if t[1] not in ('lnN', 'shape'):
                sys.exit(f'{path}: nuisance type {t[1]!r} ({t[0]}) is not '
                         f'supported by the year merge')
            if len(t) - 2 != ncol:
                sys.exit(f'{path}: row {t[0]} has {len(t) - 2} entries for '
                         f'{ncol} columns')
            c.nuisances.append((t[0], t[1], t[2:]))
        else:
            sys.exit(f'{path}: line not understood by the year merge:\n  '
                     f'{lines[i]}')
    return c


def shape_source(card, b):
    fpath, d = card.shapes.get(b, card.generic or (None, None))
    if fpath is None:
        sys.exit(f'no shapes line covers bin {b!r}')
    return fpath, (d if d is not None else b)


# ---------------------------------------------------------------------------
# Template I/O (plain read + BytesIO: EOS FUSE mmap returns zero pages)
# ---------------------------------------------------------------------------

class Source:
    def __init__(self):
        self.files, self.cache = {}, {}

    def get(self, fpath, key):
        """(values, variances, edges) as float64, or None if absent."""
        ck = (fpath, key)
        if ck not in self.cache:
            if fpath not in self.files:
                import uproot
                with open(fpath, 'rb') as fh:
                    f = uproot.open(io.BytesIO(fh.read()))
                self.files[fpath] = (f, set(f.keys(cycle=False)))
                print(f'  opened {fpath}')
            f, keys = self.files[fpath]
            if key not in keys:
                self.cache[ck] = None
            else:
                h = f[key]
                vals, edges = h.to_numpy(flow=False)
                self.cache[ck] = (np.asarray(vals, dtype=np.float64),
                                  np.asarray(h.variances(), dtype=np.float64),
                                  np.asarray(edges, dtype=np.float64))
        return self.cache[ck]


def write_histfile(path, templates):
    import uproot
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from make_histograms import make_bh
    with uproot.recreate(path) as fout:
        for key in sorted(templates):
            v, var, e = templates[key]
            fout[key] = make_bh(v, var, e)


# ---------------------------------------------------------------------------
# Merge
# ---------------------------------------------------------------------------

def applies(val):
    return val != '-' and float(val.split('/')[0]) != 0.0


def kappa_pair(val):
    """(down, up) kappas of an lnN entry; a symmetric k is (1/k, k)."""
    if '/' in val:
        d, u = val.split('/')
        return float(d), float(u)
    k = float(val)
    return 1.0 / k, k


def merge(card, src):
    """Returns (templates, channels, rows, rateparams, automc, notes)."""
    # channel -> [(year, bin)], in card order
    chan_bins, order = {}, []
    for b, _ in card.columns:
        m = YEAR_BIN_RE.match(b)
        if not m:
            sys.exit(f'bin {b!r} is not of the form Y<year>_<channel> -- '
                     f'this script merges combineCards "Y<year>=" outputs')
        year, ch = m.groups()
        if ch not in chan_bins:
            chan_bins[ch] = []
            order.append(ch)
        if (year, b) not in chan_bins[ch]:
            chan_bins[ch].append((year, b))
    col_of = {bp: i for i, bp in enumerate(card.columns)}
    bin_procs = {}
    for b, p in card.columns:
        bin_procs.setdefault(b, []).append(p)

    def tmpl(b, name):
        fpath, d = shape_source(card, b)
        return src.get(fpath, f'{d}/{name}'), f'{fpath}:{d}/{name}'

    templates, notes = {}, []
    channels = []          # (channel, [procs], {proc: rate}, obs)
    nom = {}               # (bin, proc) -> (v, var, e)
    for ch in order:
        procs = []
        for _, b in chan_bins[ch]:
            for p in bin_procs[b]:
                if p not in procs:
                    procs.append(p)
        edges = None
        rates = {}
        for p in procs + ['data_obs']:
            tot_v = tot_var = None
            for year, b in chan_bins[ch]:
                if p != 'data_obs' and p not in bin_procs[b]:
                    continue
                t, where = tmpl(b, p)
                if t is None:
                    sys.exit(f'ERROR: template missing: {where}')
                v, var, e = t
                if edges is None:
                    edges = e
                elif len(e) != len(edges) or np.max(np.abs(e - edges)) > 1e-9:
                    sys.exit(f'ERROR: bin edges of {ch} differ between '
                             f'year-eras ({where}) -- cannot merge.')
                nom[(b, p)] = t
                tot_v = v.copy() if tot_v is None else tot_v + v
                tot_var = var.copy() if tot_var is None else tot_var + var
            templates[f'{ch}/{p}'] = (tot_v, tot_var, edges)
            rates[p] = float(np.maximum(tot_v, 0.0).sum())
        obs = rates.pop('data_obs')
        dead = [p for p in procs if rates[p] <= 0.0]
        for p in dead:
            notes.append(f'[drop] {ch}/{p}: merged nominal yield <= 0')
            del templates[f'{ch}/{p}']
        procs = [p for p in procs if p not in dead]
        channels.append((ch, procs, rates, obs))

    rows = []              # (name, type, {(ch, proc): entry})
    n_partial = 0
    for name, typ, vals in card.nuisances:
        entries = {}
        partial = False
        for ch, procs, rates, _ in channels:
            for p in procs:
                ybins = [b for _, b in chan_bins[ch] if p in bin_procs[b]]
                act = [b for b in ybins if applies(vals[col_of[(b, p)]])]
                if not act:
                    continue
                if len(act) < len(ybins):
                    partial = True
                if typ == 'lnN':
                    n_tot = sum(np.maximum(nom[(b, p)][0], 0.0).sum()
                                for b in ybins)
                    kd = ku = 0.0
                    for b in ybins:
                        n_y = np.maximum(nom[(b, p)][0], 0.0).sum()
                        d, u = ((1.0, 1.0) if b not in act
                                else kappa_pair(vals[col_of[(b, p)]]))
                        kd += d * n_y
                        ku += u * n_y
                    kd, ku = kd / n_tot, ku / n_tot
                    if abs(ku - 1.0) < 5e-5 and abs(kd - 1.0) < 5e-5:
                        continue
                    sym = all('/' not in vals[col_of[(b, p)]] for b in act)
                    entries[(ch, p)] = (f'{ku:.4f}' if sym
                                        else f'{kd:.4f}/{ku:.4f}')
                    continue
                for b in act:
                    if float(vals[col_of[(b, p)]]) != 1.0:
                        sys.exit(f'ERROR: {name} has a non-unit shape scale '
                                 f'on {b}/{p} -- not supported by the merge')
                out = {}
                for var_name in ('Up', 'Down'):
                    tot = np.zeros_like(templates[f'{ch}/{p}'][0])
                    for b in ybins:
                        if b in act:
                            t, where = tmpl(b, f'{p}_{name}{var_name}')
                            if t is None:
                                sys.exit(f'ERROR: the card applies {name} to '
                                         f'{b}/{p} but {where} is missing')
                            tot = tot + t[0]
                        else:
                            tot = tot + nom[(b, p)][0]
                    out[var_name] = tot
                floor = KAPPA_MIN * rates[p]
                if (np.maximum(out['Up'], 0.0).sum() <= floor
                        or np.maximum(out['Down'], 0.0).sum() <= floor):
                    notes.append(f'[drop] {name} on {ch}/{p}: merged '
                                 f'variation integral not positive')
                    continue
                e = templates[f'{ch}/{p}'][2]
                for var_name in ('Up', 'Down'):
                    templates[f'{ch}/{p}_{name}{var_name}'] = (
                        out[var_name], np.zeros_like(out[var_name]), e)
                entries[(ch, p)] = '1'
        if entries:
            rows.append((name, typ, entries))
            n_partial += partial
        else:
            notes.append(f'[drop] {name}: no surviving entry after the merge')

    # rateParams: must act on every year of the channel
    all_bins = list(bin_procs)
    rps, seen = [], {}
    for name, bpat, ppat, rest in card.rateparams:
        hit = [b for b in all_bins if fnmatch.fnmatchcase(b, bpat)]
        for ch, procs, _, _ in channels:
            ybins = [b for _, b in chan_bins[ch]
                     if any(fnmatch.fnmatchcase(p, ppat) for p in bin_procs[b])]
            got = [b for b in ybins if b in hit]
            if not got:
                continue
            seen.setdefault((name, ch, ppat), set()).update(got)
            key = (name, ch, ppat)
            prev = next((r for r in rps if r[:3] == key), None)
            if prev is None:
                rps.append((name, ch, ppat, rest))
            elif prev[3] != rest:
                sys.exit(f'ERROR: rateParam {name} on {ch}/{ppat} has '
                         f'different settings between year-eras')
    for (name, ch, ppat), got in seen.items():
        ybins = [b for _, b in chan_bins[ch]
                 if any(fnmatch.fnmatchcase(p, ppat) for p in bin_procs[b])]
        missing = [b for b in ybins if b not in got]
        if missing:
            sys.exit(
                f'ERROR: rateParam {name} acts on {ch}/{ppat} in only some '
                f'year-eras (not on: {", ".join(missing)}).\n'
                f'       A year-specific rateParam cannot be expressed on a '
                f'year-merged template; the norms must be correlated across '
                f'years in the input card.')

    automc = {}
    for ch in order:
        sets = {card.automc[b] for _, b in chan_bins[ch] if b in card.automc}
        star = card.automc.get('*')
        if star:
            sets.add(star)
        if len(sets) > 1:
            sys.exit(f'ERROR: autoMCStats settings differ between the '
                     f'year-eras of {ch}: {sorted(sets)}')
        if sets:
            automc[ch] = sets.pop()

    n_in = sum(len(nom[(b, 'data_obs')][0]) for b in all_bins)
    n_out = sum(len(templates[f'{ch}/data_obs'][0]) for ch in order)
    notes.insert(0, f'bins: {n_in} -> {n_out}   channels: {len(all_bins)} -> '
                    f'{len(order)}   nuisance rows: {len(rows)} '
                    f'({n_partial} act on a subset of year-eras)')
    return templates, channels, rows, rps, automc, notes


# ---------------------------------------------------------------------------
# Card writer
# ---------------------------------------------------------------------------

def write_card(path, card, channels, rows, rps, automc, source_card):
    cols = [(ch, p) for ch, procs, _, _ in channels for p in procs]
    rate = {(ch, p): rates[p] for ch, procs, rates, _ in channels
            for p in procs}
    w = max(18, max(len(x) for cp in cols for x in cp) + 2)
    nw = max([len(r[0]) for r in rows] + [20]) + 2

    def line(head, kind, cells):
        return (f'{head:<{nw}}{kind:<8}'
                + ''.join(f'{c:<{w}}' for c in cells) + '\n')

    with open(path, 'w') as f:
        f.write(f'# Year-merged Run-2 card built by make_run2_merged_cards.py\n'
                f'# from {source_card}\n')
        f.write('imax *\njmax *\nkmax *\n' + '-' * 80 + '\n')
        f.write(f'shapes * * {MERGED_HISTFILE} $CHANNEL/$PROCESS '
                f'$CHANNEL/$PROCESS_$SYSTEMATIC\n' + '-' * 80 + '\n')
        f.write(line('bin', '', [ch for ch, _, _, _ in channels]))
        f.write(line('observation', '',
                     [f'{obs:.4f}' for _, _, _, obs in channels]))
        f.write('-' * 80 + '\n')
        f.write(line('bin', '', [ch for ch, _ in cols]))
        f.write(line('process', '', [p for _, p in cols]))
        f.write(line('process', '', [str(card.proc_index[p]) for _, p in cols]))
        f.write(line('rate', '', [f'{rate[cp]:.6f}' for cp in cols]))
        f.write('-' * 80 + '\n')
        for name, typ, entries in rows:
            f.write(line(name, typ, [entries.get(cp, '-') for cp in cols]))
        for name, ch, ppat, rest in rps:
            f.write(f'{name} rateParam {ch} {ppat} {" ".join(rest)}\n')
        for ln in card.passthrough:
            f.write(ln + '\n')
        for ch, settings in automc.items():
            f.write(f'{ch} autoMCStats {" ".join(settings)}\n')


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--card', required=True,
                    help='combineCards output with Y<year>_<channel> bins, '
                         'e.g. cards_run2/combined/datacard.txt')
    ap.add_argument('--outdir', required=True)
    args = ap.parse_args()

    card = parse_card(args.card)
    templates, channels, rows, rps, automc, notes = merge(card, Source())
    os.makedirs(args.outdir, exist_ok=True)
    write_histfile(os.path.join(args.outdir, MERGED_HISTFILE), templates)
    out_card = os.path.join(args.outdir, 'datacard.txt')
    write_card(out_card, card, channels, rows, rps, automc,
               os.path.abspath(args.card))
    for n in notes:
        print('  ' + n)
    print(f'Wrote {out_card} and {MERGED_HISTFILE} '
          f'({len(templates)} templates)')


if __name__ == '__main__':
    main()
