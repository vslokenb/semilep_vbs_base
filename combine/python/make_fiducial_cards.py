#!/usr/bin/env python3
"""
make_fiducial_cards.py -- turn an existing datacard into the card for the
FIDUCIAL CROSS SECTION measurement.

WHAT CHANGES, AND WHY
---------------------
In the signal-strength fit, a signal theory nuisance (QCD scales, PDF, parton
shower) moves the predicted signal yield through three things at once:

    N_reco = L * sigma_tot * A * eps          A   = fiducial acceptance (gen)
                                              eps = reco efficiency given fid.

The fiducial cross section sigma_fid = sigma_tot * A is the quantity being
MEASURED, so the theory uncertainty on sigma_tot and on A must not enter the
fit: it belongs to the PREDICTION the result is compared with. What is left
for the measurement is only how the theory variation changes the
reconstruction of fiducial events (eps and the BDT shape).

Card-driven: the signal is every process with index <= 0, the theory
nuisances are the rows matching --theory-patterns that act on a signal
column, and the templates are found through the card's own shapes lines.
Background columns of the same rows are never touched, and nothing else in
the card changes, so r in the output card is

    r = sigma_fid / sigma_fid(predicted)

--signal-theory selects the treatment of those rows on the signal:

  shape  (default)  rescale the Up/Down signal templates of each nuisance by
                    one factor so the TOTAL signal yield of the card stays at
                    nominal. Removes sigma_tot * A * <eps>; keeps the BDT
                    shape and the migration between the card's channels.
                    Needs no extra input.
  gen               rescale by the GEN-LEVEL fiducial yield ratio instead,
                    k = N_fid(nominal) / N_fid(variation), read from
                    --gen-yields (make_fiducial_gen_yields.py). Removes
                    exactly sigma_tot * A and keeps the full effect on eps,
                    including the out-of-fiducial fraction.
  drop              remove the nuisances from the signal altogether.

lnN theory rows on the signal are pure normalization and are removed from
the signal columns in every mode.

OUT-OF-FIDUCIAL SIGNAL: the card decides. Whatever is listed as signal scales
with r. With the present templates (no fid/out-of-fid split) the
out-of-fiducial part of the reco signal therefore scales with the fiducial
signal at the predicted ratio.

  python3 python/make_fiducial_cards.py \
      --card cards_crdata_srasimov_2018/combined/datacard.txt \
      --outdir cards_crdata_srasimov_2018_fid_shape/combined

writes <outdir>/datacard.txt, the rescaled shapes file(s) next to it (only
the directories this card uses), fiducial_theory_treatment.txt (the removed
normalization effect per nuisance = the acceptance x efficiency uncertainty
that moves to the prediction) and signal_theory_nuisances[_input].txt.
"""
import argparse
import fnmatch
import os
import re
import sys

import numpy as np
import uproot
import yaml

THEORY_PATTERNS = ['LHEScaleWeight_*', 'LHEPdfWeight_*', 'sf_partonshower_*']
_YEAR_TAG_RE = re.compile(r'_(yr)?20\d{2}(_(Pre|Post)VFP)?$')


# ---------------------------------------------------------------------------
# Card parsing
# ---------------------------------------------------------------------------
class Card:
    pass


def parse_card(path):
    c = Card()
    c.path = os.path.abspath(path)
    c.base = os.path.dirname(c.path)
    c.lines = [ln.rstrip('\n') for ln in open(path)]
    toks = [ln.split() for ln in c.lines]

    c.shapes = []       # (line index, process, channel, file_abs, nominal, syst)
    proc_lines = [i for i, t in enumerate(toks) if t and t[0] == 'process']
    if len(proc_lines) != 2:
        sys.exit(f'ERROR: expected 2 "process" lines in {path}, '
                 f'found {len(proc_lines)}')
    i_bin = max(i for i, t in enumerate(toks[:proc_lines[0]])
                if t and t[0] == 'bin')
    c.bins = toks[i_bin][1:]
    a, b = toks[proc_lines[0]][1:], toks[proc_lines[1]][1:]
    try:
        c.ids, c.procs = [int(x) for x in b], a
    except ValueError:
        c.ids, c.procs = [int(x) for x in a], b
    i_rate = next(i for i in range(proc_lines[1] + 1, len(toks))
                  if toks[i] and toks[i][0] == 'rate')
    n = len(c.bins)
    if not (len(c.procs) == len(c.ids) == n):
        sys.exit(f'ERROR: bin/process rows of {path} disagree in length')

    for i, t in enumerate(toks):
        if t and t[0] == 'shapes' and len(t) >= 5:
            f = t[3] if os.path.isabs(t[3]) else os.path.normpath(
                os.path.join(c.base, t[3]))
            c.shapes.append((i, t[1], t[2], f, t[4],
                             t[5] if len(t) > 5 else None))

    c.rows = []         # (line index, name, type, [entries])
    for i in range(i_rate + 1, len(toks)):
        t = toks[i]
        if len(t) == n + 2 and (t[1].startswith('shape') or t[1] == 'lnN'):
            c.rows.append((i, t[0], t[1], t[2:]))
    return c


def shapes_for(card, proc, chan):
    """The shapes entry combine would use, most specific first."""
    for want_c, want_p in ((chan, proc), (chan, '*'), ('*', proc), ('*', '*')):
        for ent in card.shapes:
            if ent[2] == want_c and ent[1] == want_p:
                return ent
    sys.exit(f'ERROR: no shapes line covers process={proc} bin={chan}')


def subst(pattern, chan, proc, syst=None):
    out = pattern.replace('$CHANNEL', chan).replace('$PROCESS', proc)
    if syst is not None:
        out = out.replace('$SYSTEMATIC', syst)
    return out


def acts(entry):
    if entry == '-':
        return False
    try:
        return float(entry) != 0.0
    except ValueError:
        return True


# ---------------------------------------------------------------------------
class Shapes:
    """Lazy uproot readers keyed by file."""

    def __init__(self):
        self._f = {}

    def integral(self, path, key):
        if path not in self._f:
            if not os.path.exists(path):
                sys.exit(f'ERROR: shapes file not found: {path}')
            self._f[path] = uproot.open(path)
        try:
            h = self._f[path][key]
        except Exception:
            sys.exit(f'ERROR: template {key!r} not found in {path}')
        return float(np.sum(np.asarray(h.values(), dtype=np.float64)))

    def close(self):
        for f in self._f.values():
            f.close()
        self._f = {}


def gen_ratio(name, gen_vars):
    """(G_up/G_nom, G_down/G_nom) for a card nuisance name: exact, then with
    the year tag and the '_signal' group tag peeled."""
    cands = [name]
    s = _YEAR_TAG_RE.sub('', name)
    cands.append(s)
    if s.endswith('_signal'):
        s = s[:-len('_signal')]
        cands += [s, _YEAR_TAG_RE.sub('', s)]
    for cnd in cands:
        if cnd in gen_vars:
            v = gen_vars[cnd]
            return float(v['Up']), float(v['Down'])
    return None


def scale_hist(h, k):
    v = h.view(flow=True)
    if v.dtype.names:
        v['value'] *= k
        v['variance'] *= k * k
    else:
        v *= k
    return h


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--card', required=True)
    ap.add_argument('--outdir', required=True)
    ap.add_argument('--signal-theory', choices=['shape', 'gen', 'drop'],
                    default='shape')
    ap.add_argument('--gen-yields', default=None,
                    help='YAML from make_fiducial_gen_yields.py '
                         '(required for --signal-theory gen)')
    ap.add_argument('--theory-patterns', default=','.join(THEORY_PATTERNS),
                    help='comma-separated fnmatch patterns for the theory '
                         'nuisance names (default: %(default)s)')
    args = ap.parse_args()

    patterns = [p.strip() for p in args.theory_patterns.split(',') if p.strip()]
    mode = args.signal_theory
    gen_vars = None
    if mode == 'gen':
        if not args.gen_yields:
            sys.exit('ERROR: --signal-theory gen needs --gen-yields')
        gen_vars = (yaml.safe_load(open(args.gen_yields)) or {}).get('variations')
        if not gen_vars:
            sys.exit(f'ERROR: no "variations" block in {args.gen_yields}')

    card = parse_card(args.card)
    outdir = os.path.abspath(args.outdir)
    if outdir == card.base:
        sys.exit('ERROR: --outdir must differ from the input card directory')
    os.makedirs(outdir, exist_ok=True)

    sig_cols = [i for i, pid in enumerate(card.ids) if pid <= 0]
    if not sig_cols:
        sys.exit('ERROR: the card has no signal process (index <= 0)')
    sig_procs = sorted({card.procs[i] for i in sig_cols})
    print(f'card: {card.path}')
    print(f'  {len(sig_procs)} signal process(es) in '
          f'{len({card.bins[i] for i in sig_cols})} bin(s); mode = {mode}')

    shp = Shapes()
    scale = {}          # (file, key) -> k
    row_edit = {}       # line index -> new entries
    report, theory_names, input_names, missing_gen = [], [], [], []

    for li, name, typ, entries in card.rows:
        if not any(fnmatch.fnmatchcase(name, p) for p in patterns):
            continue
        cols = [i for i in sig_cols if acts(entries[i])]
        if not cols:
            continue

        if typ != 'lnN':
            input_names.append(name)
        if typ == 'lnN' or mode == 'drop':
            new = list(entries)
            for i in cols:
                new[i] = '-'
            row_edit[li] = new
            report.append(f'{name:<58s} {typ:<6s} removed from '
                          f'{len(cols)} signal column(s)')
            continue

        theory_names.append(name)
        n_nom = n_up = n_dn = 0.0
        keys = []
        for i in cols:
            ch, pr = card.bins[i], card.procs[i]
            _li, _p, _c, f, nom_pat, syst_pat = shapes_for(card, pr, ch)
            if syst_pat is None:
                sys.exit(f'ERROR: shape nuisance {name} on {ch}/{pr} but its '
                         f'shapes line has no systematic pattern')
            ku = subst(syst_pat, ch, pr, name + 'Up')
            kd = subst(syst_pat, ch, pr, name + 'Down')
            n_nom += shp.integral(f, subst(nom_pat, ch, pr))
            n_up += shp.integral(f, ku)
            n_dn += shp.integral(f, kd)
            keys.append((f, ku, kd))
        if n_nom <= 0 or n_up <= 0 or n_dn <= 0:
            sys.exit(f'ERROR: non-positive signal sum for {name}: nominal '
                     f'{n_nom:.4g}, Up {n_up:.4g}, Down {n_dn:.4g}')

        if mode == 'gen':
            g = gen_ratio(name, gen_vars)
            if g is None:
                missing_gen.append(name)
                continue
            if g[0] <= 0 or g[1] <= 0:
                sys.exit(f'ERROR: non-positive gen-level ratio for {name}: {g}')
            k_up, k_dn = 1.0 / g[0], 1.0 / g[1]
        else:
            k_up, k_dn = n_nom / n_up, n_nom / n_dn

        for f, ku, kd in keys:
            for key, k in ((ku, k_up), (kd, k_dn)):
                if scale.get((f, key), k) != k:
                    sys.exit(f'ERROR: template {key} is claimed by two '
                             f'nuisances with different factors')
                scale[(f, key)] = k
        report.append(
            f'{name:<58s} reco norm Up {100 * (n_up / n_nom - 1):+7.2f}% '
            f'Down {100 * (n_dn / n_nom - 1):+7.2f}%   removed: '
            f'Up {100 * (1 / k_up - 1):+7.2f}% Down {100 * (1 / k_dn - 1):+7.2f}%'
            f'   left: Up {100 * (k_up * n_up / n_nom - 1):+6.2f}% '
            f'Down {100 * (k_dn * n_dn / n_nom - 1):+6.2f}%')
    shp.close()

    if missing_gen:
        sys.exit('ERROR: --gen-yields has no variation for these signal '
                 'theory nuisances (every one must be covered, or the card '
                 'would mix treatments):\n    ' + '\n    '.join(missing_gen[:20])
                 + (f'\n    ... and {len(missing_gen) - 20} more'
                    if len(missing_gen) > 20 else ''))
    if not report:
        sys.exit('ERROR: no theory nuisance acting on the signal matched '
                 f'{patterns} -- nothing to do. Check --theory-patterns.')

    # ---- shapes files: copy the directories this card uses, rescaled ------
    file_map = {}
    if scale:
        dirs = {}       # source file -> set of top-level dirs, or None = all
        for _li, _p, chan_pat, f, nom_pat, _s in card.shapes:
            chans = sorted(set(card.bins)) if chan_pat == '*' else [chan_pat]
            for ch in chans:
                d = subst(nom_pat, ch, 'X')
                if '/' not in d:
                    dirs[f] = None
                elif dirs.get(f, set()) is not None:
                    dirs.setdefault(f, set()).add(d.split('/')[0])
        total_scaled = 0
        for n, f in enumerate(sorted(dirs)):
            dst = os.path.join(outdir, f'fid_shapes_{n}.root'
                               if len(dirs) > 1 else 'fid_shapes.root')
            file_map[f] = dst
            want, n_scaled, n_copied = dirs[f], 0, 0
            tmp = dst + '.tmp'
            with uproot.open(f) as fin, uproot.recreate(tmp) as fout:
                for key, cls in fin.classnames(cycle=False).items():
                    if cls.startswith('TDirectory'):
                        continue
                    if want is not None and key.split('/')[0] not in want:
                        continue
                    h = fin[key].to_hist()
                    k = scale.get((f, key))
                    if k is not None:
                        h = scale_hist(h, k)
                        n_scaled += 1
                    fout[key] = h
                    n_copied += 1
            os.replace(tmp, dst)
            total_scaled += n_scaled
            print(f'  wrote {dst}: {n_copied} histograms, {n_scaled} rescaled')
        if total_scaled != len(scale):
            sys.exit(f'ERROR: {len(scale)} templates were to be rescaled but '
                     f'{total_scaled} were written -- the output is incomplete')

    # ---- datacard ----------------------------------------------------------
    out_lines = list(card.lines)
    for li, _p, _c, f, _n, _s in card.shapes:
        t = card.lines[li].split()
        t[3] = file_map.get(f, f)
        out_lines[li] = ' '.join(t)
    dropped_rows = 0
    for li, new in row_edit.items():
        t = card.lines[li].split()
        if not any(acts(e) for e in new):
            out_lines[li] = None
            dropped_rows += 1
        else:
            out_lines[li] = f'{t[0]}  {t[1]}  ' + '  '.join(f'{e:<42}' for e in new)
    header = [
        '# FIDUCIAL CROSS SECTION card (make_fiducial_cards.py, '
        f'--signal-theory {mode})',
        '#   r = sigma_fid / sigma_fid(predicted); signal theory nuisances '
        'carry no acceptance effect',
        f'#   source card: {card.path}',
    ]
    card_out = os.path.join(outdir, 'datacard.txt')
    with open(card_out, 'w') as fh:
        fh.write('\n'.join(header + [ln for ln in out_lines if ln is not None])
                 + '\n')

    with open(os.path.join(outdir, 'signal_theory_nuisances.txt'), 'w') as fh:
        fh.write('\n'.join(theory_names) + ('\n' if theory_names else ''))
    # the same nuisances as named in the INPUT card (also filled in drop
    # mode), for freezing them in a reference fit of the unchanged card
    with open(os.path.join(outdir, 'signal_theory_nuisances_input.txt'), 'w') as fh:
        fh.write('\n'.join(input_names) + ('\n' if input_names else ''))
    with open(os.path.join(outdir, 'fiducial_theory_treatment.txt'), 'w') as fh:
        fh.write(f'# {card.path}\n# --signal-theory {mode}\n'
                 '# "removed" = normalization effect taken out of the signal '
                 'templates (acceptance side);\n# "left" = total-yield effect '
                 'that remains in the fit (0 by construction in shape mode)\n')
        fh.write('\n'.join(report) + '\n')

    print(f'  {len(report)} signal theory nuisance(s) treated'
          + (f', {dropped_rows} row(s) left with no column and removed'
             if dropped_rows else ''))
    shown = [r for r in report if not r.split()[0].startswith('LHEPdfWeight')]
    for r in shown[:12]:
        print('    ' + r)
    if len(report) > len(shown[:12]):
        print(f'    ... full list: {outdir}/fiducial_theory_treatment.txt')
    print(f'  written: {card_out}')


if __name__ == '__main__':
    main()
