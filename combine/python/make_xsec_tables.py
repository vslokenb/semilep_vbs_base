#!/usr/bin/env python3
"""
make_xsec_tables.py -- uncertainty breakdown tables for the signal strength,
the inclusive cross section and the fiducial cross section, from two
uncertainty_breakdown.py runs (their .json outputs):

  --mu-json    breakdown of the STANDARD card (signal strength fit, full
               signal theory), run with --signal-nuisances
  --fid-json   breakdown of the FIDUCIAL card (make_fiducial_cards.py: the
               signal theory nuisances keep only their shape effect), run
               with --signal-nuisances

  python3 python/make_xsec_tables.py \
      --mu-json  .../mu/uncertainty_breakdown.json \
      --fid-json .../fid/uncertainty_breakdown.json \
      --card cards_run2_crdata_srasimov_flat_r20_b12_merged/combined/datacard.txt \
      --sigma-incl-pred 1234.5 --sigma-fid-pred 15.6 --out xsec_tables.txt

THE THREE TABLES
  1. signal strength mu            the standard fit, as is
  2. inclusive cross section       sigma = mu x sigma_pred, i.e. the standard
                                   fit read through N_reco = L x sigma x eps:
                                   eps = N_reco(MC) / (L x sigma_pred) is the
                                   full acceptance x reconstruction efficiency
                                   of the signal MC, so every row of table 1
                                   scales by sigma_pred
  3. fiducial cross section        sigma_fid = r_fid x sigma_fid(pred), from
                                   the fiducial card

SIGNAL THEORY: SHAPE vs NORMALISATION
  total          'Signal theory' row of the standard fit (shape + norm)
  shape          'Signal theory' row of the fiducial card, where the same
                 nuisances are rescaled to leave the total signal yield
                 unchanged -- only the BDT shape and the migration between
                 channels are left
  normalisation  sqrt(total^2 - shape^2): the effect on acceptance x
                 efficiency (and on the cross section itself, if the
                 templates carry it)
  Tables 1 and 2 contain both; table 3 contains the shape part only and lists
  the normalisation part as NOT included (it belongs to the prediction).

NORMALISATION PARAMETERS (norm_*): unconstrained, fixed by the CR data, so
their contribution is the CR-statistics part of 'Data statistical'. It is
shown as its own sub-row there (see uncertainty_breakdown.py for why freezing
them in the full fit reads zero).
"""
import argparse
import json
import math
import re
import sys

CR_PREFIXES = ('ttbar_cr_', 'w_cr_')
W = 54


def load(path):
    with open(path) as fh:
        return json.load(fh)


def qdiff(a, b):
    if a is None or b is None:
        return None
    return [math.sqrt(max(x * x - y * y, 0.0)) for x, y in zip(a, b)]


def qsum(pairs):
    pairs = [p for p in pairs if p is not None]
    if not pairs:
        return None
    return [math.sqrt(sum(p[i] ** 2 for p in pairs)) for i in (0, 1)]


def scaled(p, k):
    return None if p is None else [p[0] * k, p[1] * k]


def acceptance_unc(spec, gen_yields):
    """(rel_down, rel_up, source) of the predicted fiducial cross section."""
    if spec:
        parts = [abs(float(x)) for x in str(spec).split(',')]
        if len(parts) == 1:
            parts = parts * 2
        return parts[0], parts[1], 'given (--acceptance-unc)'
    if gen_yields:
        import yaml
        var = (yaml.safe_load(open(gen_yields)) or {}).get('variations') or {}
        up2 = dn2 = 0.0
        for v in var.values():
            for shift in (float(v['Up']) - 1.0, float(v['Down']) - 1.0):
                if shift > 0:
                    up2 += shift * shift
                else:
                    dn2 += shift * shift
        if var:
            return (math.sqrt(dn2), math.sqrt(up2),
                    f'{len(var)} gen-level variations of the fiducial yield '
                    f'({gen_yields})')
    return None


def card_info(path):
    """Signal yields and which nuisance rows act on signal / background."""
    toks = [ln.split() for ln in open(path)]
    rate_i = next((i for i, t in enumerate(toks) if t and t[0] == 'rate'), None)
    if rate_i is None:
        sys.exit(f'{path}: no rate line')
    table = [i for i in range(rate_i - 1, -1, -1)
             if toks[i] and toks[i][0] in ('bin', 'process')][:3]
    procs_a, procs_b = [toks[i][1:] for i in table if toks[i][0] == 'process']
    bins = next(toks[i][1:] for i in table if toks[i][0] == 'bin')
    if re.fullmatch(r'-?\d+', procs_a[0]):
        ids, names = procs_a, procs_b
    else:
        ids, names = procs_b, procs_a
    ids = [int(x) for x in ids]
    rates = [float(x) for x in toks[rate_i][1:]]
    sig = [i for i, k in enumerate(ids) if k <= 0]
    is_cr = lambda b: b.startswith(CR_PREFIXES) or any(
        ('_' + p) in b for p in CR_PREFIXES)
    info = {'n_sig_sr': None, 'n_sig_all': None, 'sr_bins': [], 'rows': {}}
    if all(rates[i] >= 0 for i in sig):
        info['n_sig_all'] = sum(rates[i] for i in sig)
        info['n_sig_sr'] = sum(rates[i] for i in sig if not is_cr(bins[i]))
    info['sr_bins'] = sorted({bins[i] for i in sig if not is_cr(bins[i])})
    info['sig_procs'] = sorted({names[i] for i in sig})
    acts = lambda e: e != '-' and e.split('/')[0] not in ('0', '0.0')
    for t in toks[rate_i + 1:]:
        if len(t) == len(bins) + 2 and (t[1] == 'lnN' or t[1].startswith('shape')):
            on_sig = any(acts(t[2 + i]) for i in sig)
            on_bkg = any(acts(t[2 + i]) for i in range(len(bins)) if i not in sig)
            info['rows'][t[0]] = (t[1], on_sig, on_bkg)
    return info


def table(title, head, best, unit, k, d, sig_rows, extra_notes, dec):
    """One formatted table. d = breakdown json, k = scale to `unit`."""
    out = []
    num = lambda v, s: '   N/A' if v is None else f'{s}{v * k:.{dec}f}'
    pct = lambda p: '   N/A' if p is None or not best else \
        f'{50.0 * (p[0] + p[1]) / abs(best):6.1f}'
    hdr = f'{"Source":<{W}} {"down":>10} {"up":>10} {"% of value":>11}'
    sep = '-' * len(hdr)

    def row(label, p):
        lo, hi = (None, None) if p is None else p
        return f'{label:<{W}} {num(lo, "-"):>10} {num(hi, "+"):>10} {pct(p):>11}'

    tot = d['total']
    out.append('=' * len(hdr))
    out.append(title)
    for h in head:
        out.append('  ' + h)
    out.append(f'  result: {best * k:.{dec}f}  -{tot[0] * k:.{dec}f}/+{tot[1] * k:.{dec}f} {unit}')
    out += ['', sep, hdr, sep]
    out.append(row('Total', tot))
    out.append(row('  Data statistical', d['stat']))
    out.append(row('    SR data statistics (norm_* fixed)', d['sr_stat']))
    out.append(row('    Normalisation parameters norm_* (CR data stat.)', d['norm']))
    out.append(row('  MC statistical', d['mc_stat']))
    out.append(row('  Systematic (total)', d['syst']))
    out.append(sep)
    if 'norm_full' in d:
        out.append(row('  Background normalisation norm_*, frozen in full fit'[:W],
                       d['norm_full'])
                   + ('   BROKEN (scan wider than total)' if d.get('norm_full_broken')
                      else '   [overlaps the rows below; in no sum]'))
        out.append(sep)
    siglab = d.get('signal_label', 'Signal theory')
    others = [(lab, p) for lab, p in d['groups'] if not lab.startswith(siglab)]
    for lab, p in others:
        out.append(row('  ' + lab, p))
    out.append(sep)
    for lab, p, note in sig_rows:
        out.append(row(lab, p) + (f'   {note}' if note else ''))
    out.append(sep)
    in_fit = [p for lab, p in d['groups']]
    out.append(row('  [check] quadrature sum of the systematic rows', qsum(in_fit)))
    out.append(sep)
    out += extra_notes
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--mu-json', required=True)
    ap.add_argument('--fid-json', required=True)
    ap.add_argument('--card', required=True,
                    help='the standard (signal strength) datacard')
    ap.add_argument('--sigma-incl-pred', type=float, default=None,
                    help='predicted inclusive signal cross section [fb]: the '
                         'cross section (x BR) the signal MC is normalised to')
    ap.add_argument('--sigma-fid-pred', type=float, default=None,
                    help='predicted fiducial cross section [fb]')
    ap.add_argument('--acceptance-unc', default=None,
                    help='relative uncertainty of the gen-level fiducial '
                         'acceptance, i.e. of sigma_fid(pred): one number '
                         '(0.10 = +-10%%) or DOWN,UP (0.08,0.12)')
    ap.add_argument('--gen-yields', default=None,
                    help='YAML from make_fiducial_gen_yields.py: without '
                         '--acceptance-unc, the uncertainty of sigma_fid(pred) '
                         'is taken from its Up/Down variations (quadrature '
                         'sum of the upward and of the downward shifts)')
    ap.add_argument('--lumi', type=float, default=138.0, help='fb^-1')
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    mu, fid = load(args.mu_json), load(args.fid_json)
    info = card_info(args.card)
    siglab = mu.get('signal_label', 'Signal theory')

    def sig_group(d):
        return next((p for lab, p in d['groups'] if lab.startswith(siglab)), None)

    s_tot = sig_group(mu)                       # shape + norm, units of mu
    s_shape_fid = sig_group(fid)                # shape only, units of r_fid
    # the same relative shape effect, expressed on mu
    s_shape_mu = (scaled(s_shape_fid, mu['best'] / fid['best'])
                  if s_shape_fid and fid['best'] else None)
    s_norm_mu = qdiff(s_tot, s_shape_mu)
    shape_exceeds = bool(s_tot and s_shape_mu and
                         any(s > t * 1.02 for s, t in zip(s_shape_mu, s_tot)))
    # the normalisation part expressed on r_fid (for the 'not included' row)
    s_norm_fid = (scaled(s_norm_mu, fid['best'] / mu['best'])
                  if s_norm_mu and mu['best'] else None)

    shared = sorted(n for n in mu.get('signal_nuisances', [])
                    if info['rows'].get(n, ('', False, False))[2])
    common = []
    common.append(f'Signal theory = {len(mu.get("signal_nuisances", []))} nuisance(s): '
                  + ', '.join(mu.get('signal_nuisances', [])[:8])
                  + (' ...' if len(mu.get('signal_nuisances', [])) > 8 else ''))
    if shared:
        common.append(f'  NOTE: {len(shared)} of them also act on a background in the card, so')
        common.append('  the signal theory rows include that background effect: '
                      + ', '.join(shared[:6]) + (' ...' if len(shared) > 6 else ''))
    if shape_exceeds:
        common.append('  WARNING: the shape part (fiducial card) came out LARGER than the total')
        common.append('  (standard card); the normalisation row is clamped to 0 -- check both scans.')
    common.append('norm_*: unconstrained normalisation parameters fixed by the CR data. Two rows:')
    common.append(f'  "CR data stat." is the CR statistical precision alone '
                  f'(method: {mu.get("norm_method", "?")}).')
    common.append('  "frozen in full fit" is how much the total shrinks if the normalisations were')
    common.append('  known exactly with all systematics floating -- the quantity the impact plot')
    common.append('  shows. It is shared with every systematic that changes the CR yield, so it')
    common.append('  overlaps the systematic rows and is not added to them.')
    common.append('Rows are quadrature differences of likelihood scans; they need not add up')
    common.append('  exactly to the total (correlations between groups).')
    for d, name in ((mu, 'standard'), (fid, 'fiducial')):
        if d.get('broken'):
            common.append(f'  BROKEN rows in the {name} breakdown (frozen scan wider than total): '
                          + ', '.join(d['broken']))

    sig_rows_mu = [
        ('  Signal theory (total)', s_tot, ''),
        ('    shape (BDT shape, channel migration)', s_shape_mu, '[from the fiducial card]'),
        ('    normalisation (acceptance x efficiency)', s_norm_mu, '[sqrt(total^2 - shape^2)]'),
    ]
    sig_rows_fid = [
        ('  Signal theory: shape (in the measurement)', s_shape_fid, ''),
        ('  Signal theory: normalisation -- NOT INCLUDED', s_norm_fid,
         '[removed from the fit; shown for reference]'),
    ]

    # ---- acceptance uncertainty of the fiducial prediction --------------
    acc = acceptance_unc(args.acceptance_unc, args.gen_yields)
    acc_head, acc_notes = [], []
    if acc:
        a_dn, a_up, a_src = acc
        acc_pair = [a_dn * fid['best'], a_up * fid['best']]       # on r_fid
        tot_acc = qsum([fid['total'], acc_pair])
        sig_rows_fid += [
            ('  Acceptance (prediction): gen-level fiducial', acc_pair,
             '[not in the fit; on sigma_fid(pred)]'),
            ('  TOTAL incl. acceptance', tot_acc,
             '[fit total (+) acceptance, in quadrature]'),
        ]
        acc_notes = [
            f'Acceptance: -{100 * a_dn:.1f}%/+{100 * a_up:.1f}% on sigma_fid(pred) = '
            f'sigma_incl x A; source: {a_src}.',
            '  The fit total above does not contain it. "TOTAL incl. acceptance" is the',
            '  uncertainty on measured/predicted, expressed on the measured value. It',
            '  replaces, and must not be added to, the "normalisation -- NOT INCLUDED"',
            '  row, which is the reco-level view of the same theory variations.']
        if args.sigma_fid_pred:
            sp = args.sigma_fid_pred
            acc_head = [
                f'prediction     : {sp:.3f}  -{a_dn * sp:.3f}/+{a_up * sp:.3f} fb (acceptance)',
                f'meas. / pred.  : {fid["best"]:.4f}  -{fid["total"][0]:.4f}/+{fid["total"][1]:.4f} (fit)'
                f'  -{a_up * fid["best"]:.4f}/+{a_dn * fid["best"]:.4f} (acceptance)',
            ]
    else:
        acc_notes = ['Acceptance uncertainty of sigma_fid(pred) not given: pass --acceptance-unc',
                     '  (relative) or --gen-yields to include it.']

    lines = []
    # ---- 1. signal strength ---------------------------------------------
    lines += table('1. SIGNAL STRENGTH  mu = sigma / sigma_pred  (standard fit)',
                   [f'card   : {mu["datacard"]}',
                    f'dataset: {mu["dataset"] or "the one stored in the card"}'],
                   mu['best'], '', 1.0, mu, sig_rows_mu, common, 4)
    lines.append('')

    # ---- 2. inclusive cross section -------------------------------------
    if args.sigma_incl_pred:
        sp, L = args.sigma_incl_pred, args.lumi
        head = [f'N_reco = L x sigma x eps   (standard fit; sigma = mu x sigma_pred)',
                f'L          = {L:g} fb^-1',
                f'sigma_pred = {sp:g} fb   (inclusive, what the signal MC is normalised to)']
        if info['n_sig_sr'] is not None:
            n_sr, n_all = info['n_sig_sr'], info['n_sig_all']
            eps = n_sr / (L * sp)
            head += [
                f'N_reco(MC) = {n_sr:.1f} signal events in the signal regions '
                f'({", ".join(info["sr_bins"])})',
                f'             [{n_all:.1f} including the control regions]',
                f'eps        = N_reco(MC) / (L x sigma_pred) = {eps:.3e}   '
                f'(acceptance x reconstruction efficiency)',
                f'N_reco(fit)= mu x N_reco(MC) = {mu["best"] * n_sr:.1f}   ->   '
                f'sigma = N_reco(fit) / (L x eps) = {mu["best"] * n_sr / (L * eps):.2f} fb',
            ]
        else:
            head.append('(signal rates are not written in the card: N_reco and eps not shown)')
        notes = common + [
            'Every row is the signal strength row x sigma_pred. The signal theory',
            '  normalisation row is the theory uncertainty on eps; it also contains the',
            '  uncertainty on sigma_pred itself if the scale/PDF templates are not',
            '  normalised to the varied total cross section.']
        lines += table('2. INCLUSIVE CROSS SECTION  [fb]', head, mu['best'], 'fb',
                       sp, mu, sig_rows_mu, notes, 2)
    else:
        lines.append('2. INCLUSIVE CROSS SECTION: pass --sigma-incl-pred=<fb> '
                     '(= mu x sigma_pred; table 1 scales by it).')
    lines.append('')

    # ---- 3. fiducial cross section --------------------------------------
    notes = common + [
        'Fiducial card: the signal theory nuisances are rescaled so the total signal',
        '  yield stays fixed; their normalisation effect (acceptance x efficiency)',
        '  belongs to the predicted sigma_fid and is NOT in the total above.'] + acc_notes
    if args.sigma_fid_pred:
        lines += table('3. FIDUCIAL CROSS SECTION  [fb]',
                       [f'card           : {fid["datacard"]}',
                        f'sigma_fid(pred): {args.sigma_fid_pred:g} fb',
                        f'r_fid          : {fid["best"]:.4f}'] + acc_head,
                       fid['best'], 'fb', args.sigma_fid_pred, fid, sig_rows_fid, notes, 3)
    else:
        lines += table('3. FIDUCIAL CROSS SECTION, in units of the prediction '
                       '(r_fid = sigma_fid / sigma_fid(pred))',
                       [f'card: {fid["datacard"]}',
                        'pass --sigma-fid-pred=<fb> for the table in fb'],
                       fid['best'], '', 1.0, fid, sig_rows_fid, notes, 4)

    text = '\n'.join(lines)
    print(text)
    if args.out:
        with open(args.out, 'w') as fh:
            fh.write(text + '\n')
        print(f'\nwritten to {args.out}')


if __name__ == '__main__':
    main()
