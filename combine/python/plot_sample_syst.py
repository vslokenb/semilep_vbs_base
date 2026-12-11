#!/usr/bin/env python3
"""
plot_sample_syst.py -- BDT distribution of EVERY MC sample, individually,
under one (or a few) pre-fit systematic variations picked with --syst.

Per (channel, bdt variable, MC sample that carries the variation) one figure:

  top    : nominal (grey fill + black line, MC-stat band) and the Up (solid) /
           Down (dashed) templates
  bottom : Up/nominal and Down/nominal, nominal MC-stat band around 1

so you can see WHICH samples a nuisance moves and by how much, instead of the
diluted sum over the stack. A per-sample summary table (integral shift of
Up/Down, largest per-bin deviation) is printed per (channel, variable), sorted
by effect size, and written to <outdir>/<syst>/summary_<channel>__<var>.txt.

Raw (signed) template values are used -- no clipping of negative bins. Samples
with no template for the variation are skipped (and listed).

  --syst     required; comma-separated. A raw template name
             ('sf_partonshower_fsr'), a fitted name
             ('sf_partonshower_fsr_TTbar_2018',
             'AK4PFchs_JES_Regrouped_BBEC1_yr2018') resolved with the same
             year/group-tag peeling the fit plots use, or a regex. Several
             variations are overlaid on each sample's figure.
             A GROUP-tagged fitted name (..._TTbar_2018) only moves that
             group in the fit, so only that group's samples are plotted
             (override with --ignore-group).
  --sample   optional filter: comma-separated process names, group tags
             (TTbar, WJets, DY, SingleTop, Nonprompt, Diboson, signal),
             fnmatch patterns ('WJetsToLNu_HT-*') or name prefixes. Default:
             every MC process, each plotted on its own.

The bdt_* variables are merged onto the fit edges from --binning (same as
plot_syst_ratios.py / quick_syst_prepost.py).

  python3 python/plot_sample_syst.py \
      --rootfile histograms/histograms_kinematics_cr_2018.root \
      --syst AK4PFchs_JER_2018 \
      --channels resolved_mu --outdir plots_cr_2018/sample_syst
"""
import argparse
import fnmatch
import os
import re

import numpy as np
import yaml
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mplhep as hep

from plot_syst_ratios import (
    read_root, apply_bdt_rebinning, BDT_REBIN_EDGES, SIGNAL_PROCS_RE,
    SIGNAL_REGIONS, SR_LABELS, LUMI_LABEL, GROUP_PROCS, short_syst,
    resolve_template_syst, group_proc_list, _YEAR_TAG_RE, _ratio,
)

hep.style.use("CMS")

COLORS = ['#e42536', '#1f77b4', '#2ca02c', '#ff7f0e', '#9467bd', '#8c564b']


def _safe(s, n=60):
    return re.sub(r'[^A-Za-z0-9_.-]+', '_', s)[:n]


def select_procs(tokens, procs):
    """Process names matched by the --sample tokens (order-preserving union)."""
    out = []

    def add(ps):
        for p in ps:
            if p not in out:
                out.append(p)

    for tok in tokens:
        if tok == 'signal':
            add([p for p in procs if any(p.startswith(s) for s in SIGNAL_PROCS_RE)])
        elif tok in GROUP_PROCS:
            add([p for p in procs if p in set(GROUP_PROCS[tok])])
        elif tok in procs:
            add([tok])
        elif any(c in tok for c in '*?['):
            add([p for p in procs if fnmatch.fnmatchcase(p, tok)])
        else:
            add([p for p in procs if p.startswith(tok)])
    return out


def resolve_systs(tokens, raw_names):
    """[(requested token, raw template name, group tag or None)], unresolved."""
    out, missing = [], []
    for tok in tokens:
        res = resolve_template_syst(tok, raw_names)
        if res is not None:
            out.append((tok, res[0], res[1]))
            continue
        try:
            pat = re.compile(tok + r'\Z')
            hits = sorted(n for n in raw_names if pat.match(n))
        except re.error:
            hits = []
        if not hits:
            canon = _YEAR_TAG_RE.sub('', tok)
            hits = sorted(n for n in raw_names
                          if _YEAR_TAG_RE.sub('', n) == canon)
        if hits:
            out.extend((tok, h, None) for h in hits)
        else:
            missing.append(tok)
    return out, missing


def make_figure(channel, var_name, proc, pvars, raw_systs, log, norm_to_nom):
    """One sample's figure. raw_systs: [(raw, label)] already filtered to
    those the sample carries. Returns (fig, stats) or (None, [])."""
    nom, nvar, edges = (np.asarray(pvars['nominal'][0], dtype=float),
                        np.asarray(pvars['nominal'][1], dtype=float),
                        pvars['nominal'][2])
    if not np.any(nom != 0):
        return None, []
    err = np.sqrt(np.maximum(nvar, 0.0))
    rel_err = _ratio(err, np.abs(nom))
    fig, (ax, axr) = plt.subplots(
        2, 1, figsize=(7.5, 7), sharex=True,
        gridspec_kw={'height_ratios': [3, 1.6], 'hspace': 0.06})

    def stepline(a):
        return np.append(a, a[-1])

    ax.fill_between(edges, stepline(nom - err), stepline(nom + err),
                    step='post', color='gray', alpha=0.35, linewidth=0,
                    label='nominal $\\pm$ MC stat')
    ax.step(edges, stepline(nom), where='post', color='black', lw=1.8,
            label=f'nominal  ({nom.sum():.4g})')
    axr.fill_between(edges, stepline(1 - rel_err), stepline(1 + rel_err),
                     step='post', color='gray', alpha=0.35, linewidth=0)
    axr.axhline(1.0, color='black', lw=0.8)

    stats, drawn = [], []
    for k, (raw, lab) in enumerate(raw_systs):
        col = COLORS[k % len(COLORS)]
        up = np.asarray(pvars[f'{raw}Up'][0], dtype=float) \
            if f'{raw}Up' in pvars else nom.copy()
        dn = np.asarray(pvars[f'{raw}Down'][0], dtype=float) \
            if f'{raw}Down' in pvars else nom.copy()
        d_int_up = 100 * (up.sum() / nom.sum() - 1) if nom.sum() else float('nan')
        d_int_dn = 100 * (dn.sum() / nom.sum() - 1) if nom.sum() else float('nan')
        if norm_to_nom:
            if up.sum() != 0:
                up = up * nom.sum() / up.sum()
            if dn.sum() != 0:
                dn = dn * nom.sum() / dn.sum()
        rup, rdn = _ratio(up, nom), _ratio(dn, nom)
        for arr, r, ls, d in ((up, rup, '-', 'Up'), (dn, rdn, '--', 'Down')):
            ax.step(edges, stepline(arr), where='post', color=col, lw=1.4,
                    ls=ls, label=f'{short_syst(lab)} {d}')
            axr.step(edges, stepline(r), where='post', color=col, lw=1.4, ls=ls)
            drawn.append(r)
        stats.append({
            'syst': raw, 'up_pct': d_int_up, 'dn_pct': d_int_dn,
            'maxdev': float(max(np.max(np.abs(rup - 1)), np.max(np.abs(rdn - 1)))),
            'half_template': (f'{raw}Up' not in pvars) != (f'{raw}Down' not in pvars),
        })

    lo, hi = 0.95, 1.05
    st = np.concatenate(drawn)
    st = st[np.isfinite(st)]
    if st.size:
        lo = min(lo, max(0.3, float(st.min()) - 0.02))
        hi = max(hi, min(1.7, float(st.max()) + 0.02))
    axr.set_ylim(lo, hi)
    axr.set_ylabel('variation / nominal', fontsize=10)
    axr.set_xlim(edges[0], edges[-1])
    axr.set_xlabel('BDT score' if var_name.startswith('bdt_') else var_name,
                   fontsize=12)
    ax.set_ylabel('Events / bin', fontsize=12)
    if log:
        ax.set_yscale('log')
    else:
        ax.set_ylim(0, None)
    ax.legend(fontsize=8, loc='upper right', framealpha=0.8)
    ax.set_title(f'{SR_LABELS.get(channel, channel)}   |   {proc}',
                 fontsize=10, loc='left', pad=28)
    hep.cms.label('Work in Progress', data=False, rlabel=LUMI_LABEL, ax=ax,
                  fontsize=10)
    return fig, stats


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--rootfile', required=True)
    ap.add_argument('--syst', required=True,
                    help='raw or fitted variation name(s) or regex, '
                         'comma-separated (overlaid per sample)')
    ap.add_argument('--sample', default=None,
                    help='optional filter: process names / group tags / '
                         'fnmatch / prefixes, comma-separated. Default: every '
                         'MC process, each on its own figure')
    ap.add_argument('--channels', default=','.join(SIGNAL_REGIONS))
    ap.add_argument('--vars', default='bdt_*',
                    help='fnmatch pattern(s), comma-separated')
    ap.add_argument('--binning', default='config/binning_example.yaml',
                    help='fit binning YAML ({region: [edges...]}); '
                         'bdt_* variables are merged onto these edges')
    ap.add_argument('--outdir', default='plots/sample_syst')
    ap.add_argument('--log', action='store_true', help='log y axis')
    ap.add_argument('--norm-to-nominal', action='store_true',
                    help='rescale each variation to the nominal integral, '
                         'isolating its SHAPE effect (the summary integral '
                         'shifts are of the unscaled templates)')
    ap.add_argument('--ignore-group', action='store_true',
                    help='for a group-tagged fitted name, plot every sample '
                         'that has the template, not just the tagged group')
    args = ap.parse_args()

    syst_toks = [t.strip() for t in args.syst.split(',') if t.strip()]
    sample_toks = ([t.strip() for t in args.sample.split(',') if t.strip()]
                   if args.sample else None)
    channels = [c.strip() for c in args.channels.split(',') if c.strip()]
    var_pats = [p.strip() for p in args.vars.split(',')]

    data = read_root(args.rootfile)

    edges_map = None
    if args.binning and os.path.exists(args.binning):
        reg_edges = yaml.safe_load(open(args.binning)) or {}
        edges_map = {f'{c}/{v}': reg_edges[c]
                     for c, by_var in data.items() if c in reg_edges
                     for v in by_var if v.startswith('bdt_')}
        print(f'binning: {args.binning} -> {len(edges_map)} (region, variable) '
              f'group(s) merged onto the fit edges')
    elif args.binning:
        print(f'  [warn] binning config not found: {args.binning} -- '
              f'falling back to BDT_REBIN_EDGES')
    apply_bdt_rebinning(data, edges_map if edges_map else BDT_REBIN_EDGES)

    syst_stem = _safe(syst_toks[0]) + (f'_plus{len(syst_toks) - 1}'
                                       if len(syst_toks) > 1 else '')
    outdir = os.path.join(args.outdir, syst_stem)
    os.makedirs(outdir, exist_ok=True)

    for channel in channels:
        if channel not in data:
            print(f'[skip] {channel} not in ROOT file')
            continue
        for var_name in sorted(data[channel]):
            if not any(fnmatch.fnmatchcase(var_name, p) for p in var_pats):
                continue
            sv = data[channel][var_name]
            mc = [p for p in sv if p != 'data_obs' and 'nominal' in sv[p]]
            procs = select_procs(sample_toks, mc) if sample_toks else mc
            if not procs:
                print(f'[skip] {channel}/{var_name}: no MC sample selected. '
                      f'Available: {sorted(mc)}')
                continue

            rows, no_template, group_skipped = [], [], []
            n_saved = 0
            unresolved_everywhere = set(syst_toks)
            for proc in procs:
                pvars = sv[proc]
                raw_names = {k[:-2] for k in pvars if k.endswith('Up')} | \
                            {k[:-4] for k in pvars if k.endswith('Down')}
                systs, missing = resolve_systs(syst_toks, raw_names)
                unresolved_everywhere &= set(missing)
                use = []
                for tok, raw, group in systs:
                    if (group is not None and not args.ignore_group
                            and proc not in set(group_proc_list(group, sv))):
                        group_skipped.append((proc, tok, group))
                        continue
                    use.append((raw, tok if raw == tok else raw))
                if not use:
                    if not systs:
                        no_template.append(proc)
                    continue
                fig, stats = make_figure(channel, var_name, proc, pvars, use,
                                         args.log, args.norm_to_nominal)
                if fig is None:
                    continue
                stem = f'sample_{channel}__{var_name}__{_safe(proc, 80)}__{syst_stem}'
                for ext in ('pdf', 'png'):
                    fig.savefig(os.path.join(outdir, f'{stem}.{ext}'),
                                bbox_inches='tight', dpi=150)
                plt.close(fig)
                n_saved += 1
                nom_int = float(np.sum(pvars['nominal'][0]))
                for s in stats:
                    rows.append((proc, nom_int, s))

            # ---- per-sample summary, largest effect first ----
            lines = [f'=== {channel}/{var_name}: effect of '
                     f'{",".join(syst_toks)} per MC sample ===',
                     f'{"sample":70s} {"nominal":>11s} {"syst":>34s} '
                     f'{"Up%":>8s} {"Down%":>8s} {"max|bin dev|":>12s}']
            for proc, nom_int, s in sorted(
                    rows, key=lambda r: -max(abs(r[2]['up_pct']),
                                             abs(r[2]['dn_pct']))):
                lines.append(f'{proc[:70]:70s} {nom_int:11.4g} {s["syst"][:34]:>34s} '
                             f'{s["up_pct"]:+8.2f} {s["dn_pct"]:+8.2f} '
                             f'{100 * s["maxdev"]:11.1f}%'
                             + ('  [one direction only]' if s['half_template'] else ''))
            if not rows:
                lines.append('  (no sample carries a matching variation)')
            if group_skipped:
                gs = sorted({(t, g) for _p, t, g in group_skipped})
                lines.append('  [note] group-tagged ' +
                             ', '.join(f'{t} (group {g})' for t, g in gs) +
                             f': {len(group_skipped)} sample(s) outside the '
                             f'group not plotted (--ignore-group to include)')
            if unresolved_everywhere:
                lines.append('  [warn] no sample has a template matching: ' +
                             ', '.join(sorted(unresolved_everywhere)))
            lines.append(f'  {n_saved} figure(s) saved; '
                         f'{len(no_template)} sample(s) lack the variation')
            text = '\n'.join(lines)
            print('\n' + text)
            with open(os.path.join(outdir, f'summary_{channel}__{var_name}.txt'),
                      'w') as fh:
                fh.write(text + '\n')
    print('\nDone.')


if __name__ == '__main__':
    main()
