#!/usr/bin/env python3
"""
quick_syst_prepost.py -- pre-fit vs post-fit effect of chosen nuisances.

For each requested FITTED nuisance name (year-tagged / group-tagged, exactly
as they appear in the fit and in extract_postfit_params.py's JSON), one
ratio panel per (channel, BDT variable):

  prefit   : the +-1 sigma template variations, (nom +- Delta)/nom
  postfit  : the same linear morph evaluated at theta-hat +- sigma-hat,
             with theta-hat from the JSON and sigma-hat from the diagonal
             of its covariance block; the theta-hat central shift is drawn
             too. This is "what the fit actually allows this nuisance to do",
             next to "what it was given".

Fitted names are mapped back to raw template names the same way
plot_cr_closure.py does (strip _2018 / _2016_PreVFP / _yr2018, then a
per-MC-group tag). A group-tagged nuisance (sf_partonshower_fsr_TTbar_2018)
is shown as its effect on THAT GROUP's summed templates; everything else is
shown on the summed background.

Run in the same directory layout as plot_syst_ratios.py (python/ on EOS):

  python3 python/quick_syst_prepost.py \
      --rootfile histograms/histograms_kinematics_cr_2018.root \
      --postfit-json plots_cr_2018/crdata_srasimov/cr_closure/postfit_params_resolved_mu.json \
      --binning config/binning_example.yaml \
      --outdir plots_cr_2018/syst_study

--binning mirrors the fit: each region's bdt_* variables are merged onto the
SAME edges the datacards use ({region: [edges...]} YAML -- binning_example or
a binning-scan variant), so the panels show the nuisance on the fit's bins,
not the native fine binning. Without it (or if the file is missing) the
plot_syst_ratios BDT_REBIN_EDGES fallback applies.
"""
import argparse
import fnmatch
import json
import os
import re
from collections import defaultdict

import numpy as np
import yaml
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mplhep as hep

from plot_syst_ratios import (
    read_root, merge_group, apply_bdt_rebinning, short_syst,
    BDT_REBIN_EDGES, SIGNAL_PROCS_RE, SIGNAL_REGIONS, SR_LABELS,
    LUMI_LABEL, ALL_BKG_PROCS, group_proc_list, _ratio,
    resolve_template_syst, _YEAR_TAG_RE,
)

hep.style.use("CMS")

# The nuisances under study (fitted names; override with --nuisances)
DEFAULT_NUISANCES = [
    'AK4PFchs_JES_Regrouped_BBEC1_yr2018',
    'sf_partonshower_fsr_TTbar_2018',
    'AK4PFchs_JES_Regrouped_HF_yr2018',
    'LHEScaleWeight_renorm_scale_DY_2018',
    'AK8PFPuppi_JES_Regrouped_RelativeSample_2018',
    'AK8PFPuppi_JES_Regrouped_RelativeBal_2018',
    'AK8PFPuppi_JES_Regrouped_FlavorQCD_2018',
    'AK8PFPuppi_JES_Regrouped_BBEC1_2018',
    'AK4PFchs_JES_Regrouped_Absolute_yr2018',
    'AK4PFchs_JER_2018',
    'AK4PFchs_JES_Regrouped_RelativeBal_2018',
    'electron_inverttight_to_fake_2018',
]

# _YEAR_TAG_RE, GROUP_PROCS, ALL_BKG_PROCS, group_proc_list, _ratio and
# resolve_template_syst live in plot_syst_ratios.py (its RATIO_PANELS are
# keyed by fitted names and need the same resolution); imported above.


def expand_nuisances(requested, theta_names):
    """Match each requested nuisance against the fitted names, tolerantly.

    Per token, in order: (1) treat it as a REGEX (full match) against the
    JSON's nuisance names -- 'AK8.*RelativeBal.*' studies every match;
    (2) year-tag-insensitive comparison, so a request tagged _2018/_yr2018
    finds a bare fitted name and a bare request finds a tagged one (fit
    vintages differ in tagging); (3) keep the token as a prefit-only entry.
    Multiple hits fan out into one study entry each.
    """
    out, notes = [], []
    for tok in requested:
        try:
            pat = re.compile(tok + r'\Z')
            hits = sorted(n for n in theta_names if pat.match(n))
        except re.error:
            hits = [n for n in theta_names if n == tok]
        if not hits:
            canon = _YEAR_TAG_RE.sub('', tok)
            hits = sorted(n for n in theta_names
                          if _YEAR_TAG_RE.sub('', n) == canon)
        if not hits:
            out.append(tok)
            notes.append(f'{tok}: NO postfit match (prefit-only panel)')
        else:
            out.extend(hits)
            if hits != [tok]:
                notes.append(f'{tok} -> ' + ', '.join(hits))
    seen, final = set(), []
    for n in out:
        if n not in seen:
            seen.add(n)
            final.append(n)
    return final, notes


def read_postfit(path):
    """{fitted name: (theta_hat, sigma_hat or None)} from the JSON."""
    with open(path) as fh:
        d = json.load(fh)
    theta = d.get('theta', {})
    sig = {}
    names, cov = d.get('cov_names'), d.get('cov')
    if names and cov:
        for i, n in enumerate(names):
            try:
                sig[n] = float(cov[i][i]) ** 0.5
            except Exception:
                pass
    return {n: (v, sig.get(n)) for n, v in theta.items()}


def morph_ratio(nom, d_up, d_dn, s):
    """Linear chord morph of the component at pull value s, as a ratio.

    merge_group stores d_up = up - nom and d_dn = nom - down, so the morph
    is (nom + s*d_up)/nom for s >= 0 and (nom + s*d_dn)/nom for s < 0
    (s = -1 reproduces the down template exactly). When one direction's
    template is missing, the other is mirrored.
    """
    if s >= 0:
        delta = d_up if d_up is not None else d_dn
    else:
        delta = d_dn if d_dn is not None else d_up
    if delta is None:
        return None
    return _ratio(nom + s * delta, nom)


def make_figure(channel, var_name, structured_var, entries, postfit):
    """One figure: a ratio panel per requested nuisance."""
    n = len(entries)
    fig, axes = plt.subplots(n, 1, figsize=(8, 1.9 * n + 1.2),
                             sharex=True,
                             gridspec_kw={'hspace': 0.10})
    if n == 1:
        axes = [axes]
    edges = None
    for ax, (fit_name, raw, group) in zip(axes, entries):
        procs = (group_proc_list(group, structured_var) if group
                 else ALL_BKG_PROCS)
        nom, _v, e, syst_d = merge_group(structured_var, procs)
        comp = group if group else 'bkg'
        if nom is None or raw is None:
            ax.text(0.5, 0.5, f'{fit_name}: no templates here',
                    transform=ax.transAxes, ha='center', fontsize=8)
            continue
        if edges is None:
            edges = e
        d_up, d_dn = syst_d.get(raw, (None, None))
        if d_up is None and d_dn is None:
            ax.text(0.5, 0.5, f'{fit_name}: variation absent for {comp}',
                    transform=ax.transAxes, ha='center', fontsize=8)
            continue

        drawn = []
        # prefit +-1 sigma templates
        if d_up is not None:
            r = _ratio(nom + d_up, nom)
            ax.step(e, np.append(r, r[-1]), where='post', color='#1f77b4',
                    lw=1.3, ls='-', label='prefit $+1\\sigma$')
            drawn.append(r)
        if d_dn is not None:
            r = _ratio(nom - d_dn, nom)
            ax.step(e, np.append(r, r[-1]), where='post', color='#1f77b4',
                    lw=1.3, ls='--', label='prefit $-1\\sigma$')
            drawn.append(r)

        # postfit: theta-hat and theta-hat +- sigma-hat along the same morph
        th, sg = postfit.get(fit_name, (None, None))
        title = f'{short_syst(fit_name)}  [{comp}]'
        if th is not None:
            title += f'   $\\hat\\theta$ = {th:+.2f}'
            if sg is not None:
                title += f', $\\hat\\sigma$ = {sg:.2f}'
            rc = morph_ratio(nom, d_up, d_dn, th)
            if rc is not None:
                ax.step(e, np.append(rc, rc[-1]), where='post', color='black',
                        lw=1.1, ls=':', label='postfit $\\hat\\theta$')
                drawn.append(rc)
            if sg is not None:
                for s, ls, lab in ((th + sg, '-', 'postfit $\\hat\\theta+\\hat\\sigma$'),
                                   (th - sg, '--', 'postfit $\\hat\\theta-\\hat\\sigma$')):
                    r = morph_ratio(nom, d_up, d_dn, s)
                    if r is not None:
                        ax.step(e, np.append(r, r[-1]), where='post',
                                color='#e42536', lw=1.3, ls=ls, label=lab)
                        drawn.append(r)
        else:
            title += '   [not in postfit JSON]'

        ax.axhline(1.0, color='black', lw=0.8)
        for yy in (0.9, 1.1):
            ax.axhline(yy, color='gray', lw=0.4, ls=':')
        lo, hi = 0.85, 1.15
        if drawn:
            st = np.concatenate(drawn)
            st = st[np.isfinite(st)]
            if st.size:
                lo = min(lo, max(0.3, float(st.min()) - 0.02))
                hi = max(hi, min(1.7, float(st.max()) + 0.02))
        ax.set_ylim(lo, hi)
        ax.set_xlim(e[0], e[-1])
        ax.set_ylabel('Ratio', fontsize=8)
        ax.tick_params(labelsize=8)
        ax.legend(fontsize=6, ncol=5, loc='upper left', framealpha=0.7,
                  title=title, title_fontsize=7, handlelength=1.6,
                  borderpad=0.3, labelspacing=0.2, columnspacing=0.8)

    if edges is None:
        plt.close(fig)
        return None
    axes[-1].set_xlabel('BDT score' if var_name.startswith('bdt_') else var_name,
                        fontsize=11)
    hep.cms.label('Work in Progress', data=False, rlabel=LUMI_LABEL,
                  ax=axes[0], fontsize=10)
    axes[0].set_title(SR_LABELS.get(channel, channel), fontsize=10, loc='left',
                      pad=24)
    return fig


def make_six_panel(channel, var_name, structured_var, fit_name, raw, group,
                   postfit):
    """One figure per nuisance: (up/nominal, down/nominal) x
    (signal, background, sig+bkg), prefit and postfit overlaid.

    The postfit pull is a property of the NUISANCE, not of the stack, so the
    same theta-hat +- sigma-hat morph applies to every sub-component. For a
    group-tagged nuisance only its MC group's templates move in the fit, so
    the variation deltas are restricted to that group while the denominator
    stays the full component -- the stack-level effect of that nuisance.
    """
    comps = [('signal', [p for p in structured_var
                         if any(p.startswith(s) for s in SIGNAL_PROCS_RE)]),
             ('background', list(ALL_BKG_PROCS))]
    comps.append(('sig+bkg', comps[0][1] + comps[1][1]))

    th, sg = postfit.get(fit_name, (None, None))
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 6.8), sharex=True,
                             gridspec_kw={'hspace': 0.08, 'wspace': 0.22})
    edges = None
    for j, (clabel, procs) in enumerate(comps):
        nom, _v, e, _sd = merge_group(structured_var, procs)
        if group is not None:
            allowed = set(group_proc_list(group, structured_var))
            dprocs = [p for p in procs if p in allowed]
        else:
            dprocs = procs
        _n2, _v2, _e2, syst_d = merge_group(structured_var, dprocs)
        d_up, d_dn = (syst_d or {}).get(raw, (None, None))

        for i, direction in enumerate(('up', 'down')):
            ax = axes[i][j]
            if nom is None:
                ax.text(0.5, 0.5, f'no {clabel} templates',
                        transform=ax.transAxes, ha='center', fontsize=9)
                continue
            if edges is None:
                edges = e
            if d_up is None and d_dn is None:
                note = (f'no effect (group: {group})' if group is not None
                        else 'variation absent')
                ax.text(0.5, 0.5, note, transform=ax.transAxes, ha='center',
                        fontsize=9)
                ax.axhline(1.0, color='black', lw=0.8)
                continue

            drawn = []
            # prefit +-1 sigma template, this direction only
            if direction == 'up' and d_up is not None:
                r = _ratio(nom + d_up, nom)
            elif direction == 'down' and d_dn is not None:
                r = _ratio(nom - d_dn, nom)
            else:
                r = None
            if r is not None:
                ax.step(e, np.append(r, r[-1]), where='post', color='#1f77b4',
                        lw=1.4, ls='-',
                        label=f'prefit {"+" if direction == "up" else "-"}1$\sigma$')
                drawn.append(r)

            if th is not None:
                rc = morph_ratio(nom, d_up, d_dn, th)
                if rc is not None:
                    ax.step(e, np.append(rc, rc[-1]), where='post',
                            color='black', lw=1.0, ls=':',
                            label='postfit $\hat\theta$')
                    drawn.append(rc)
                if sg is not None:
                    s = th + sg if direction == 'up' else th - sg
                    rp = morph_ratio(nom, d_up, d_dn, s)
                    if rp is not None:
                        ax.step(e, np.append(rp, rp[-1]), where='post',
                                color='#e42536', lw=1.4, ls='-',
                                label='postfit $\hat\theta'
                                      f'{"+" if direction == "up" else "-"}\hat\sigma$')
                        drawn.append(rp)

            ax.axhline(1.0, color='black', lw=0.8)
            for yy in (0.9, 1.1):
                ax.axhline(yy, color='gray', lw=0.4, ls=':')
            lo, hi = 0.85, 1.15
            if drawn:
                st = np.concatenate(drawn)
                st = st[np.isfinite(st)]
                if st.size:
                    lo = min(lo, max(0.3, float(st.min()) - 0.02))
                    hi = max(hi, min(1.7, float(st.max()) + 0.02))
            ax.set_ylim(lo, hi)
            ax.set_xlim(e[0], e[-1])
            ax.tick_params(labelsize=8)
            if i == 0:
                ax.set_title(clabel, fontsize=10)
            if j == 0:
                ax.set_ylabel(f'{direction} / nominal', fontsize=9)
            ax.legend(fontsize=7, loc='upper left', framealpha=0.7,
                      handlelength=1.6, borderpad=0.3, labelspacing=0.2)

    if edges is None:
        plt.close(fig)
        return None
    for j in range(3):
        axes[-1][j].set_xlabel(
            'BDT score' if var_name.startswith('bdt_') else var_name,
            fontsize=10)
    title = f'{SR_LABELS.get(channel, channel)}   {short_syst(fit_name)}'
    if th is not None:
        title += f'   $\hat\theta$ = {th:+.2f}'
        if sg is not None:
            title += f', $\hat\sigma$ = {sg:.2f}'
    fig.suptitle(title, fontsize=12)
    hep.cms.label('Work in Progress', data=False, rlabel=LUMI_LABEL,
                  ax=axes[0][0], fontsize=9)
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--rootfile', required=True,
                    help='histograms_kinematics_cr_<year>.root')
    ap.add_argument('--postfit-json', required=True,
                    help='extract_postfit_params.py output (theta + cov). '
                         'A {region} placeholder loads one JSON per channel '
                         '(for per-category fits); without it the single '
                         'file is used for every channel -- correct for the '
                         'combined-fit JSONs, whose theta/sigma are '
                         'identical across regions.')
    ap.add_argument('--outdir', default='plots/syst_study')
    ap.add_argument('--nuisances', default=None,
                    help='comma-separated fitted names OR regexes, matched '
                         'against the postfit JSON year-tag-insensitively '
                         '(default: the 12 under study)')
    ap.add_argument('--binning', default='config/binning_example.yaml',
                    help='fit binning YAML ({region: [edges...]}); the '
                         'bdt_* variables are merged onto these edges per '
                         'region, mirroring the datacards. Pass a '
                         'binning-scan variant to study that setup.')
    ap.add_argument('--no-six-panel', action='store_true',
                    help='skip the per-nuisance 6-panel batch '
                         '((up, down)/nominal x (signal, background, '
                         'sig+bkg)); the summary figures are always made.')
    ap.add_argument('--vars', default='bdt_*',
                    help='fnmatch pattern(s), comma-separated, for which '
                         'variables to plot')
    args = ap.parse_args()

    nuisances = ([n.strip() for n in args.nuisances.split(',') if n.strip()]
                 if args.nuisances else DEFAULT_NUISANCES)
    var_pats = [p.strip() for p in args.vars.split(',')]

    requested = nuisances
    pf_cache = {}

    # Use each channel's own JSON: a path ending in _<region>.json is
    # generalized to the {region} pattern automatically, so passing any one
    # of the per-region files loads all four. (Identical by construction
    # when they come from the combined fit; different when extracted from
    # the per-category fits.)
    pf_path = args.postfit_json
    if '{region}' not in pf_path:
        for r in SIGNAL_REGIONS:
            tok = f'_{r}.json'
            if pf_path.endswith(tok):
                pf_path = pf_path[: -len(tok)] + '_{region}.json'
                print(f'per-channel postfit JSONs: {pf_path}')
                break

    def postfit_for(channel):
        path = (pf_path.format(region=channel)
                if '{region}' in pf_path else pf_path)
        if path not in pf_cache:
            if not os.path.exists(path):
                print(f'  [warn] no postfit JSON at {path} -- '
                      f'prefit-only panels for its channel(s)')
                pf, names = {}, list(requested)
            else:
                pf = read_postfit(path)
                names, notes = expand_nuisances(requested, set(pf))
                print(f'postfit {path}: {len(pf)} nuisances; '
                      f'studying {len(names)}')
                for note in notes:
                    print(f'  [match] {note}')
                for n in names:
                    th, sg = pf.get(n, (None, None))
                    if th is None:
                        print(f'  [warn] {n}: not in postfit JSON '
                              f'(prefit-only panel)')
                    else:
                        print(f'  {n}: theta={th:+.3f}'
                              + (f' sigma={sg:.3f}' if sg is not None
                                 else ' (no cov)'))
            pf_cache[path] = (pf, names)
        return pf_cache[path]

    os.makedirs(args.outdir, exist_ok=True)
    data = read_root(args.rootfile)

    # Merge bins exactly as the fit does: the binning YAML is keyed by
    # region, so point every bdt_* variable of that region at its edges
    # (apply_bdt_rebinning looks up "channel/var" keys).
    edges_map = None
    if args.binning and os.path.exists(args.binning):
        reg_edges = yaml.safe_load(open(args.binning)) or {}
        edges_map = {}
        for channel, by_var in data.items():
            if channel not in reg_edges:
                continue
            for var_name in by_var:
                if var_name.startswith('bdt_'):
                    edges_map[f'{channel}/{var_name}'] = reg_edges[channel]
        print(f'binning: {args.binning} -> '
              f'{len(edges_map)} (region, variable) group(s) merged onto '
              f'the fit edges')
    elif args.binning:
        print(f'  [warn] binning config not found: {args.binning} -- '
              f'falling back to BDT_REBIN_EDGES')
    apply_bdt_rebinning(data, edges_map if edges_map else BDT_REBIN_EDGES)

    for channel in SIGNAL_REGIONS:
        if channel not in data:
            print(f'[skip] {channel} not in ROOT file')
            continue
        postfit, study_list = postfit_for(channel)
        for var_name in sorted(data[channel]):
            if not any(fnmatch.fnmatchcase(var_name, p) for p in var_pats):
                continue
            structured_var = data[channel][var_name]
            raw_names = set()
            for pvars in structured_var.values():
                for k in pvars:
                    if k.endswith('Up'):
                        raw_names.add(k[:-2])
            entries = []
            for fit_name in study_list:
                res = resolve_template_syst(fit_name, raw_names)
                if res is None:
                    entries.append((fit_name, None, None))
                else:
                    entries.append((fit_name, res[0], res[1]))
            fig = make_figure(channel, var_name, structured_var, entries,
                              postfit)
            if fig is None:
                print(f'[skip] {channel}/{var_name}: nothing to draw')
                continue
            stem = f'prepost_{channel}__{var_name}'
            for ext in ('pdf', 'png'):
                fig.savefig(os.path.join(args.outdir, f'{stem}.{ext}'),
                            bbox_inches='tight', dpi=150)
            plt.close(fig)
            print(f'Saved: {stem}.pdf/png')

            if not args.no_six_panel:
                for fit_name, raw, group in entries:
                    if raw is None:
                        continue
                    fig6 = make_six_panel(channel, var_name, structured_var,
                                          fit_name, raw, group, postfit)
                    if fig6 is None:
                        continue
                    stem6 = f'panels6_{channel}__{var_name}__{fit_name}'
                    for ext in ('pdf', 'png'):
                        fig6.savefig(os.path.join(args.outdir,
                                                  f'{stem6}.{ext}'),
                                     bbox_inches='tight', dpi=150)
                    plt.close(fig6)
                    print(f'Saved: {stem6}.pdf/png')

    print('Done.')


if __name__ == '__main__':
    main()
