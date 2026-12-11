#!/usr/bin/env python3
"""
plot_pulls_summary.py -- summary pull plots from the combineTool impacts JSONs
that run_run2_stats.sh / run_impacts_one_cr.sh write
(<base>/impacts_run2_<target>/impacts.json). No extra fit: every parameter
entry already carries its prefit [lo, c, hi] and its postfit [lo, c, hi].

DEFINITIONS -- the standard Combine ones, as in plotImpacts.py /
python/calculate_pulls.py of HiggsAnalysis-CombinedLimit:

  pull (plotImpacts' blue x)   CP.diffPullAsym:
        pull = (theta_hat - theta_0) / sqrt(sigma_pre^2 - sigma_post^2)
        with the DOWN errors when theta_hat > theta_0, the UP errors
        otherwise. UNDEFINED (not drawn, as in plotImpacts) when
        |sigma_post^2 - sigma_pre^2| / sigma_pre^2 < 0.001 (the data do not
        constrain the parameter) or sigma_post > sigma_pre.
        This is the quantity that is N(0,1) under the model, so the
        distributions and the ranking use it.

  scaled fit (plotImpacts' black point + bars)
        (theta_hat - theta_0) / sigma_pre_hi   (or _lo below theta_0),
        bars = postfit errors / prefit errors. Drawn in grey for reference;
        it is the only marker of a parameter whose pull is undefined.

  Unconstrained parameters (the norm_* rateParams): no pull; their fitted
  value is listed, as plotImpacts prints it as text.

Outputs (in --outdir):
  pulls_<target>.png/.pdf   top-N nuisances by |pull| (autoMCStats excluded),
                            distribution of all defined pulls vs N(0,1),
                            postfit/prefit width distribution
  pulls_overlay.png/.pdf    top-N of the first target, every target's pull
  pulls_all_<target>.pdf    EVERY parameter, multi-page: page 1 lists every
                            parameter whose fit looks broken (FLAGS), then all
                            of them in name order, --rows-per-page per page
  pulls_all_overlay.pdf     every systematic (union over targets), all targets
  pulls_<target>.txt        every parameter, pull, scaled fit, flags
  pulls_undefined_<target>.txt/.png
                            every constrained parameter with NO pull: why
                            (UNCONSTRAINED / NOISE / MILD / WIDER / NOFIT),
                            on which side, both width ratios, its impact,
                            counts per nuisance family; plus the
                            sigma_post/sigma_pre distribution that decides it

FLAGS (a broken fit must show up, not vanish from a top-N ranking):
  NOFIT       no usable postfit [lo, c, hi] (missing or non-finite)
  ZEROERR     postfit lo == c == hi: the parameter did not move / was frozen
  WIDER       postfit width > 1.05x prefit: failed HESSE / bad minimum
  OFFSCALE    |pull| > 3
  RFIT        the per-nuisance r fit of the impacts is non-finite or flat
              (r lo == c == hi), i.e. that impact fit failed
(An undefined pull from a parameter the data simply do not constrain is
normal and NOT flagged.)

Usage (cwd = VBSfit; needs matplotlib -- the pocketcoffea apptainer has it):
  python3 python/plot_pulls_summary.py --base plots_run2/crdata_srasimov
  python3 python/plot_pulls_summary.py --base plots_run2_flat_r6_b10/crdata_srasimov \\
      --label "Run 2, CR data + SR Asimov, flat_r6_b10"
"""
import argparse
import json
import math
import os
import re
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DEFAULT_TARGETS = ['combined', 'resolved_mu', 'resolved_e', 'boosted_mu', 'boosted_e']
CONSTRAINED_TYPES = {'Gaussian', 'Poisson'}
COLORS = ['#000000', '#d62728', '#1f77b4', '#2ca02c', '#ff7f0e', '#9467bd']
PULL_COLOR = '#0000ff'      # ROOT color 4, plotImpacts' pull marker
WIDER_TOL = 1.05
OFFSCALE = 3.0


# ---------------------------------------------------------------------------
# Standard Combine pull (python/calculate_pulls.py)
# ---------------------------------------------------------------------------

def diff_pull(x, x0, sx, sx0):
    """CP.diffPull: [value, flag]; flag 999 = undefined."""
    if abs((sx * sx - sx0 * sx0) / (sx0 * sx0)) < 0.001:
        return [0, 999]
    elif sx > sx0:
        return [0, 999]
    return [(x - x0) / (sx0 * sx0 - sx * sx) ** 0.5, 0]


def diff_pull_asym(x, x0, sxu, sxu0, sxd, sxd0):
    """CP.diffPullAsym: [value, flag, flag]."""
    if x > x0:
        ret = diff_pull(x, x0, sxd, sxd0)
    else:
        ret = diff_pull(x, x0, sxu, sxu0)
    ret.append(ret[-1])
    return ret


# Why Combine's diffPullAsym is undefined, from sigma_post/sigma_pre on the
# side it uses (r):
#   UNCONSTRAINED  |r^2 - 1| < 0.001: the data carry no information on it.
#                  Expected for nuisances acting only on blinded/Asimov SR
#                  bins or with tiny templates. Benign.
#   NOISE          1.0005 < r <= 1.01: unconstrained, and HESSE/the singles
#                  scan returned a hair more than the prior. Numerical, benign
#                  -- the same parameter as UNCONSTRAINED.
#   MILD           1.01 < r <= 1.05: wider than the prior by more than
#                  rounding. Usually a non-parabolic NLL (lnN/shape
#                  interpolation, a template that changes sign), worth a look.
#   WIDER          r > 1.05: the fit did not converge on that parameter (also
#                  flagged WIDER) -- check the impacts' initial fit log.
#   NOFIT          no postfit values at all.
UNDEF_ORDER = ['NOFIT', 'WIDER', 'MILD', 'NOISE', 'UNCONSTRAINED']


def undefined_reason(r):
    if abs(r * r - 1.0) < 0.001:
        return 'UNCONSTRAINED'
    if r <= 1.01:
        return 'NOISE'
    if r <= WIDER_TOL:
        return 'MILD'
    return 'WIDER'


def _finite3(v):
    if not v or len(v) != 3:
        return None
    try:
        t = tuple(float(x) for x in v)
    except (TypeError, ValueError):
        return None
    return t if all(math.isfinite(x) for x in t) else None


def load_impacts(path):
    """[dict] -- one per parameter in the JSON, none dropped.

    name, kind ('syst' | 'mcstat' | 'free'),
    pull (diffPullAsym, None if undefined), pull_ok,
    sfit, sflo, sfhi (scaled fit and its bars, prefit units; None if no fit),
    cons (mean postfit/prefit width), value, vlo, vhi (raw), flags.
    """
    with open(path) as fh:
        data = json.load(fh)
    pois = data.get('POIs') or [{}]
    poi = pois[0].get('name', 'r')
    out = []
    for p in data.get('params', []):
        name = p.get('name', '?')
        typ = p.get('type', 'Gaussian')
        fit = _finite3(p.get('fit'))
        pre = _finite3(p.get('prefit'))
        d = dict(name=name, pull=None, pull_ok=False, sfit=None, sflo=None,
                 sfhi=None, cons=None, value=None, vlo=None, vhi=None,
                 flags=[], side=None, ratio=None, ratio_other=None,
                 why=None, impact=None)
        try:
            imp = float(p.get(f'impact_{poi}'))
            d['impact'] = imp if math.isfinite(imp) else None
        except (TypeError, ValueError):
            pass
        constrained = (typ in CONSTRAINED_TYPES and pre is not None
                       and pre[2] - pre[1] > 0 and pre[1] - pre[0] > 0)
        if constrained:
            d['kind'] = 'mcstat' if name.startswith('prop_bin') else 'syst'
        else:
            d['kind'] = 'free'
        if fit is None:
            d['flags'].append('NOFIT')
        else:
            lo, c, hi = fit
            d.update(value=c, vlo=c - lo, vhi=hi - c)
            if lo == c == hi:
                d['flags'].append('ZEROERR')
            if constrained:
                pre_hi, pre_lo = pre[2] - pre[1], pre[1] - pre[0]
                fit_hi, fit_lo = hi - c, c - lo
                pv, flag, _ = diff_pull_asym(c, pre[1], fit_hi, pre_hi,
                                             fit_lo, pre_lo)
                if flag == 0:
                    d.update(pull=pv, pull_ok=True)
                # the side diffPullAsym uses: DOWN errors above theta_0
                if c > pre[1]:
                    d['side'] = 'down'
                    d['ratio'], d['ratio_other'] = fit_lo / pre_lo, fit_hi / pre_hi
                else:
                    d['side'] = 'up'
                    d['ratio'], d['ratio_other'] = fit_hi / pre_hi, fit_lo / pre_lo
                if flag != 0:
                    d['why'] = undefined_reason(d['ratio'])
                sf = c - pre[1]
                d['sfit'] = sf / pre_hi if sf >= 0 else sf / pre_lo
                d['sfhi'] = fit_hi / pre_hi
                d['sflo'] = fit_lo / pre_lo
                d['cons'] = 0.5 * (d['sfhi'] + d['sflo'])
                if d['cons'] > WIDER_TOL:
                    d['flags'].append('WIDER')
                if d['pull_ok'] and abs(pv) > OFFSCALE:
                    d['flags'].append('OFFSCALE')
        if constrained and fit is None:
            d['why'] = 'NOFIT'
        r = p.get(poi)
        if r is not None:
            rf = _finite3(r)
            if rf is None or rf[0] == rf[1] == rf[2]:
                d['flags'].append('RFIT')
        out.append(d)
    return out


def _rank_key(d):
    # plotImpacts sorts an undefined pull as 0
    return -abs(d['pull']) if d['pull_ok'] else 0.0


def stats(vals):
    if not vals:
        return 0.0, 0.0
    m = sum(vals) / len(vals)
    rms = math.sqrt(sum((x - m) ** 2 for x in vals) / len(vals))
    return m, rms


def cms_label(ax, label, lumi):
    ax.text(0.0, 1.01, r'$\bf{CMS}$ $\it{Preliminary}$', transform=ax.transAxes,
            ha='left', va='bottom', fontsize=11)
    ax.text(1.0, 1.01, lumi, transform=ax.transAxes, ha='right', va='bottom',
            fontsize=10)
    if label:
        ax.set_title(label, fontsize=9, pad=18)


def pull_rows(ax, rows, ylabels, series, lumi, label):
    """series: [(legend, color, {name: param dict})].

    One series: grey scaled-fit point + postfit bars and the blue-x pull,
    exactly the two markers of plotImpacts. Several series: each target's
    pull as an x in its colour, its scaled-fit bar faint behind it.
    """
    n = len(rows)
    ax.axvspan(-2, 2, color='#fff2b3', zorder=0)
    ax.axvspan(-1, 1, color='#b8e3b8', zorder=0)
    ax.axvline(0, color='0.4', lw=0.8, zorder=1)
    k = len(series)
    width = 0.7
    xmax = 3.0
    pts = []
    for j, (leg, col, vals) in enumerate(series):
        off = (j - (k - 1) / 2.0) * (width / k) if k > 1 else 0.0
        fy, fx, fl, fh, py, px = [], [], [], [], [], []
        for i, name in enumerate(rows):
            d = vals.get(name)
            if d is None:
                continue
            y = n - 1 - i + off
            if d['sfit'] is not None:
                fy.append(y)
                fx.append(d['sfit'])
                fl.append(d['sflo'])
                fh.append(d['sfhi'])
                xmax = max(xmax, abs(d['sfit']) + max(d['sflo'], d['sfhi']) + 0.3)
            if d['pull_ok']:
                py.append(y)
                px.append(d['pull'])
                xmax = max(xmax, abs(d['pull']) + 0.3)
        pts.append((leg, col, fy, fx, fl, fh, py, px))
    xmax = min(xmax, 6.0)
    edge = xmax - 0.15
    for leg, col, fy, fx, fl, fh, py, px in pts:
        # off-axis pulls are drawn at the edge as an arrow with their value,
        # never silently cut away
        inx = [(x, y) for x, y in zip(px, py) if abs(x) <= edge]
        outx = [(x, y) for x, y in zip(px, py) if abs(x) > edge]
        pcol = PULL_COLOR if k == 1 else col
        if k == 1:
            ax.errorbar(fx, fy, xerr=[fl, fh], fmt='o', color='0.45', ms=3,
                        elinewidth=1.2, capsize=0, zorder=2,
                        label=r'$(\hat{\theta}-\theta_0)/\sigma_{pre}$, '
                              r'$\pm\sigma_{post}/\sigma_{pre}$')
            lab = (r'pull $(\hat{\theta}-\theta_0)/'
                   r'\sqrt{\sigma_{pre}^2-\sigma_{post}^2}$')
        else:
            ax.errorbar(fx, fy, xerr=[fl, fh], fmt='none', ecolor=col,
                        alpha=0.3, elinewidth=1.0, zorder=2)
            lab = leg
        ax.plot([x for x, _ in inx], [y for _, y in inx], 'x', color=pcol,
                ms=6 if k == 1 else 5, mew=1.6 if k == 1 else 1.4, zorder=3,
                label=lab)
        for x, y in outx:
            sgn = 1 if x > 0 else -1
            ax.plot(sgn * edge, y, '>' if sgn > 0 else '<', color=pcol, ms=6,
                    zorder=3, clip_on=False)
            ax.text(sgn * (edge - 0.25), y, f'{x:+.1f}', color=pcol,
                    fontsize=6, ha='right' if sgn > 0 else 'left',
                    va='center', zorder=3)
    ax.set_yticks(range(n))
    ax.set_yticklabels(list(reversed(ylabels)), fontsize=7)
    ax.set_ylim(-0.7, n - 0.3)
    ax.set_xlim(-xmax, xmax)
    ax.set_xlabel('pull (x)  /  scaled fit (bars)')
    ax.grid(axis='y', color='0.9', lw=0.5)
    cms_label(ax, label, lumi)
    # below the axis: inside it would hide the bottom rows' markers and notes
    ax.legend(fontsize=7, loc='upper center', bbox_to_anchor=(0.5, -0.07),
              ncol=min(len(series) + 1, 6), frameon=False)


def gauss_overlay(ax, lo, hi):
    xs = [lo + (hi - lo) * t / 200.0 for t in range(201)]
    ys = [math.exp(-0.5 * x * x) / math.sqrt(2 * math.pi) for x in xs]
    ax.plot(xs, ys, color='0.3', lw=1.2, ls='--', label='N(0,1)')


def plot_target(target, params, outdir, top, label, lumi):
    syst = [d for d in params if d['kind'] == 'syst']
    mcst = [d for d in params if d['kind'] == 'mcstat']
    free = [d for d in params if d['kind'] == 'free']
    flagged = [d for d in params if d['flags']]
    sp_ok = [d['pull'] for d in syst if d['pull_ok']]
    mp_ok = [d['pull'] for d in mcst if d['pull_ok']]
    ranked = sorted((d for d in syst if d['pull_ok']), key=_rank_key)[:top]
    rows = [d['name'] for d in ranked]
    vals = {d['name']: d for d in syst}

    fig = plt.figure(figsize=(12, max(6.0, 0.22 * len(rows) + 2.5)))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.6, 1.0],
                          height_ratios=[1.0, 0.55], hspace=0.35, wspace=0.45)
    ax = fig.add_subplot(gs[:, 0])
    if rows:
        pull_rows(ax, rows, rows, [(target, 'k', vals)], lumi,
                  f'{label} -- {target}: top {len(rows)} of {len(sp_ok)} '
                  f'defined pulls (autoMCStats excluded)')
    else:
        ax.text(0.5, 0.5, 'no defined pulls', ha='center')

    # distribution of all defined pulls
    axh = fig.add_subplot(gs[0, 1])
    lo, hi, nb = -4.0, 4.0, 32
    binw = (hi - lo) / nb
    bins = [lo + binw * i for i in range(nb + 1)]
    clip = lambda v: max(lo, min(hi - 1e-9, v))
    # unit-area shapes: hundreds of autoMCStats params would otherwise bury
    # the systematics, and the N(0,1) density is then directly comparable
    if sp_ok:
        axh.hist([clip(v) for v in sp_ok], bins=bins, density=True,
                 histtype='stepfilled', color='#1f77b4', alpha=0.55,
                 label=f'systematics ({len(sp_ok)})')
    if mp_ok:
        axh.hist([clip(v) for v in mp_ok], bins=bins, density=True,
                 histtype='step', color='#d62728', lw=1.2,
                 label=f'autoMCStats ({len(mp_ok)})')
    gauss_overlay(axh, lo, hi)
    ms, rs = stats(sp_ok)
    mm, rm = stats(mp_ok)
    n2 = sum(1 for v in sp_ok if abs(v) > 2)
    nund_s = len(syst) - len(sp_ok)
    nund_m = len(mcst) - len(mp_ok)
    txt = (f'syst pulls: mean {ms:+.2f}, RMS {rs:.2f}, |pull|>2: {n2}, '
           f'undefined: {nund_s}'
           + (f'\nautoMCStats: mean {mm:+.2f}, RMS {rm:.2f}, undefined: '
              f'{nund_m}' if mcst else '')
           + (f'\nFLAGGED (possible broken fits): {len(flagged)} '
              f'-- see pulls_all_{target}.pdf p.1' if flagged else ''))
    axh.set_title(txt, fontsize=7, loc='left')
    axh.set_xlabel(r'pull $(\hat{\theta}-\theta_0)/'
                   r'\sqrt{\sigma_{pre}^2-\sigma_{post}^2}$')
    axh.set_ylabel('fraction / unit pull')
    axh.legend(fontsize=7, loc='upper right')

    # constraint distribution (postfit width / prefit width)
    axc = fig.add_subplot(gs[1, 1])
    cons = [d['cons'] for d in syst if d['cons'] is not None]
    if cons:
        axc.hist([min(c, 1.5) for c in cons], bins=[i * 0.05 for i in range(31)],
                 color='#2ca02c', alpha=0.6)
        nc = sum(1 for c in cons if c < 0.5)
        axc.text(0.02, 0.95, f'constrained below 0.5x prefit: {nc}',
                 transform=axc.transAxes, va='top', fontsize=7)
    axc.set_xlabel(r'postfit $\sigma$ / prefit $\sigma$ (syst.)')
    axc.set_ylabel('nuisances')

    if free:
        lines = ['Unconstrained (fitted value):'] + [
            (f'  {d["name"]} = {d["value"]:.3f} -{d["vlo"]:.3f}/+{d["vhi"]:.3f}'
             if d['value'] is not None else f'  {d["name"]} = NO FIT')
            for d in free]
        fig.text(0.565, 0.005, '\n'.join(lines), fontsize=7, va='bottom',
                 family='monospace')

    base = os.path.join(outdir, f'pulls_{target}')
    for ext in ('png', 'pdf'):
        fig.savefig(f'{base}.{ext}', dpi=150, bbox_inches='tight')
    plt.close(fig)

    with open(f'{base}.txt', 'w') as fh:
        fh.write(f'# {label} -- {target}\n')
        fh.write('# pull = Combine diffPullAsym (theta_hat-theta_0)/sqrt(sig_pre^2'
                 '-sig_post^2), "undef" where Combine leaves it undefined\n')
        fh.write('# sfit = (theta_hat-theta_0)/sig_pre, bars = sig_post/sig_pre\n')
        fh.write(f'# systematics: N={len(syst)} defined={len(sp_ok)} '
                 f'mean={ms:+.3f} RMS={rs:.3f} |pull|>2: {n2}\n')
        if mcst:
            fh.write(f'# autoMCStats: N={len(mcst)} defined={len(mp_ok)} '
                     f'mean={mm:+.3f} RMS={rm:.3f}\n')
        fh.write(f'# flagged: {len(flagged)}\n')
        for d in flagged:
            fh.write(f'FLAG {d["name"]:<55} {",".join(d["flags"])}\n')
        for d in free:
            v = (f'{d["value"]:.4f} -{d["vlo"]:.4f}/+{d["vhi"]:.4f}'
                 if d['value'] is not None else 'NO FIT')
            fh.write(f'{d["name"]:<55} UNCONSTRAINED  {v}  '
                     f'{",".join(d["flags"])}\n')
        for d in sorted(syst + mcst, key=lambda q: (_rank_key(q), q['name'])):
            pv = f'{d["pull"]:+.3f}' if d['pull_ok'] else ' undef'
            sv = (f'{d["sfit"]:+.3f} -{d["sflo"]:.3f}/+{d["sfhi"]:.3f}'
                  if d['sfit'] is not None else 'NO FIT')
            fh.write(f'{d["name"]:<55} {d["kind"]:<7} pull {pv}  sfit {sv}  '
                     f'{",".join(d["flags"])}\n')
    print(f'  {target}: {len(syst)} syst ({len(sp_ok)} defined pulls, mean '
          f'{ms:+.2f}, RMS {rs:.2f}, {n2} beyond 2), {len(mcst)} autoMCStats, '
          f'{len(free)} unconstrained, {len(flagged)} FLAGGED -> {base}.png')


_YEAR_SFX = re.compile(r'_(?:yr)?20\d{2}(?:_(?:Pre|Post)VFP)?$')
_BIN_SFX = re.compile(r'_bin\d+$')
_IDX_SFX = re.compile(r'_\d{1,3}$')


def family(name):
    """prop_binY2018_boosted_e_bin7 -> prop_binY2018_boosted_e;
    sf_btag_hf_2017 -> sf_btag_hf; LHEPdfWeight_37 -> LHEPdfWeight."""
    n = _YEAR_SFX.sub('', _BIN_SFX.sub('', name))
    return _YEAR_SFX.sub('', _IDX_SFX.sub('', n))


def diagnose_undefined(target, params, outdir, label):
    """Report every constrained parameter whose diffPullAsym is undefined:
    why (UNDEF_ORDER), which side, both width ratios, its impact on the POI,
    grouped by family; plus the width-ratio distribution that decides it."""
    cons = [d for d in params if d['kind'] in ('syst', 'mcstat')]
    und = [d for d in cons if not d['pull_ok']]
    base = os.path.join(outdir, f'pulls_undefined_{target}')
    imps = [abs(d['impact']) for d in cons if d['impact'] is not None]
    imp_max = max(imps) if imps else 0.0

    def dead(d):
        return d['impact'] is not None and abs(d['impact']) <= 1e-6 * max(imp_max, 1e-12)

    by_reason = {}
    for d in und:
        by_reason.setdefault(d['why'], []).append(d)
    fams = {}
    for d in und:
        f = fams.setdefault(family(d['name']), {})
        f[d['why']] = f.get(d['why'], 0) + 1
    fam_tot = {}
    for d in cons:
        k = family(d['name'])
        fam_tot[k] = fam_tot.get(k, 0) + 1

    with open(f'{base}.txt', 'w') as fh:
        fh.write(f'# {label} -- {target}: {len(und)} of {len(cons)} constrained '
                 f'parameters have no diffPullAsym (no blue x)\n')
        fh.write('# ratio = sigma_post/sigma_pre on the side diffPullAsym uses '
                 '(down above theta_0, up below); other = the opposite side\n')
        fh.write('# DEAD = |impact on POI| ~ 0: the parameter does nothing in '
                 'this model (empty/identical templates, masked bins)\n#\n')
        for why in UNDEF_ORDER:
            ds = by_reason.get(why, [])
            if ds:
                nd = sum(1 for d in ds if dead(d))
                fh.write(f'# {why:<14} {len(ds):>5}' +
                         (f'   ({nd} DEAD)' if nd else '') + '\n')
        fh.write('#\n# by family (undefined / total): reason counts\n')
        for f in sorted(fams, key=lambda k: -sum(fams[k].values())):
            n = sum(fams[f].values())
            rs = ', '.join(f'{w} {fams[f][w]}' for w in UNDEF_ORDER if w in fams[f])
            fh.write(f'#   {f:<50} {n:>4}/{fam_tot[f]:<4} {rs}\n')
        fh.write('#\n# name  kind  reason  side  ratio  other  sfit  impact\n')
        for why in UNDEF_ORDER:
            for d in sorted(by_reason.get(why, []),
                            key=lambda q: -(q['ratio'] or 0)):
                rt = f'{d["ratio"]:.5f}' if d['ratio'] is not None else '-'
                ot = (f'{d["ratio_other"]:.5f}'
                      if d['ratio_other'] is not None else '-')
                sf = f'{d["sfit"]:+.3f}' if d['sfit'] is not None else '-'
                im = f'{d["impact"]:.2e}' if d['impact'] is not None else '-'
                tags = []
                if dead(d):
                    tags.append('DEAD')
                if (d['ratio_other'] is not None and why in ('NOISE', 'MILD', 'WIDER')
                        and d['ratio_other'] < 0.9995):
                    tags.append('ONESIDED')
                fh.write(f'{d["name"]:<55} {d["kind"]:<7} {why:<13} '
                         f'{d["side"] or "-":<5} {rt:>8} {ot:>8} {sf:>7} '
                         f'{im:>9} {" ".join(tags)}\n')

    # width ratio on the diffPullAsym side, every constrained parameter
    ok = [d for d in cons if d['ratio'] is not None]
    if ok:
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.5))
        clip = lambda v: max(0.0, min(1.2, v))
        bins = [i * 0.01 for i in range(121)]
        a1.hist([clip(d['ratio']) for d in ok if d['pull_ok']], bins=bins,
                color='#1f77b4', alpha=0.6, label='pull defined')
        a1.hist([clip(d['ratio']) for d in ok if not d['pull_ok']], bins=bins,
                color='#d62728', alpha=0.7, label='pull undefined')
        for x, ls in ((0.9995, ':'), (1.0, '-'), (1.01, '--'), (WIDER_TOL, '--')):
            a1.axvline(x, color='0.3', ls=ls, lw=0.8)
        a1.set_yscale('log')
        a1.set_xlabel(r'$\sigma_{post}/\sigma_{pre}$ (side used by diffPullAsym)')
        a1.set_ylabel('parameters')
        a1.legend(fontsize=8)
        a1.set_title(f'{target}: {len(und)}/{len(cons)} undefined -- ' +
                     ', '.join(f'{w} {len(by_reason[w])}' for w in UNDEF_ORDER
                               if w in by_reason), fontsize=8, loc='left')
        # zoom on the threshold region, where NOISE vs UNCONSTRAINED is decided
        near = [d['ratio'] for d in ok if 0.99 <= d['ratio'] <= 1.02]
        zb = [0.99 + i * 0.0005 for i in range(61)]
        a2.hist([d['ratio'] for d in ok if d['pull_ok'] and 0.99 <= d['ratio'] <= 1.02],
                bins=zb, color='#1f77b4', alpha=0.6, label='pull defined')
        a2.hist([d['ratio'] for d in ok if not d['pull_ok'] and 0.99 <= d['ratio'] <= 1.02],
                bins=zb, color='#d62728', alpha=0.7, label='pull undefined')
        a2.axvspan(0.9995, 1.0005, color='0.85', zorder=0,
                   label='Combine cut |r$^2$-1|<0.001')
        a2.axvline(1.01, color='0.3', ls='--', lw=0.8)
        a2.set_xlabel(r'$\sigma_{post}/\sigma_{pre}$ near 1 (zoom)')
        a2.set_title(f'{len(near)} parameters within [0.99, 1.02]', fontsize=8,
                     loc='left')
        a2.legend(fontsize=7)
        fig.tight_layout()
        for ext in ('png', 'pdf'):
            fig.savefig(f'{base}.{ext}', dpi=130)
        plt.close(fig)
    summ = ', '.join(f'{w} {len(by_reason[w])}' for w in UNDEF_ORDER
                     if w in by_reason) or 'none'
    print(f'  {target}: {len(und)}/{len(cons)} pulls undefined ({summ}) '
          f'-> {base}.txt')


def _series(per_target):
    out = []
    for j, (t, params) in enumerate(per_target.items()):
        vals = {d['name']: d for d in params if d['kind'] in ('syst', 'mcstat')}
        out.append((t, COLORS[j % len(COLORS)], vals))
    return out


def plot_overlay(per_target, outdir, top, label, lumi):
    ref = next(iter(per_target))
    syst_ref = [d for d in per_target[ref] if d['kind'] == 'syst' and d['pull_ok']]
    rows = [d['name'] for d in sorted(syst_ref, key=_rank_key)[:top]]
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(9, max(6.0, 0.3 * len(rows) + 2.0)))
    pull_rows(ax, rows, rows, _series(per_target), lumi,
              f'{label}: top {len(rows)} pulls of "{ref}", all targets')
    base = os.path.join(outdir, 'pulls_overlay')
    for ext in ('png', 'pdf'):
        fig.savefig(f'{base}.{ext}', dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  overlay of {len(per_target)} targets -> {base}.png')


def _pages(names, per_page):
    return [names[i:i + per_page] for i in range(0, len(names), per_page)]


def all_pull_page(pdf, rows, series, flags, lumi, title):
    """One page of pull_rows; broken parameters get a red label with their
    flags, and a parameter with no postfit values an explicit 'NO FIT'."""
    fig, ax = plt.subplots(figsize=(9, 0.22 * len(rows) + 2.0))
    ylabels = [n + (f'  [{",".join(flags[n])}]' if flags.get(n) else '')
               for n in rows]
    pull_rows(ax, rows, ylabels, series, lumi, title)
    for tick, n in zip(reversed(ax.get_yticklabels()), rows):
        if flags.get(n):
            tick.set_color('#d62728')
    n_rows = len(rows)
    for i, n in enumerate(rows):
        if not any(vals.get(n) and vals[n]['sfit'] is not None
                   for _, _, vals in series):
            ax.text(0, n_rows - 1 - i, 'NO FIT', color='#d62728', fontsize=7,
                    ha='center', va='center', weight='bold')
    if len(series) == 1:
        # say on the row WHY there is no blue x (see undefined_reason)
        vals = series[0][2]
        xr = ax.get_xlim()[1]
        for i, n in enumerate(rows):
            d = vals.get(n)
            if d is None or d['pull_ok'] or d['ratio'] is None:
                continue
            arrow = r'$\downarrow$' if d['side'] == 'down' else r'$\uparrow$'
            ax.text(xr - 0.05, n_rows - 1 - i,
                    f'no pull: {d["why"]}, '
                    rf'$\sigma_{{post}}/\sigma_{{pre}}${arrow} = {d["ratio"]:.4f}',
                    color='0.35', fontsize=6, ha='right', va='center',
                    zorder=4)
    pdf.savefig(fig, bbox_inches='tight')
    plt.close(fig)


def _detail(d):
    if d['sfit'] is not None:
        pv = f'{d["pull"]:+.2f}' if d['pull_ok'] else 'undef'
        return (f'pull {pv}, sfit {d["sfit"]:+.2f} '
                f'(-{d["sflo"]:.2f}/+{d["sfhi"]:.2f})')
    if d['value'] is not None:
        return f'value {d["value"]:.3f} (-{d["vlo"]:.3f}/+{d["vhi"]:.3f})'
    return 'no postfit values'


def flag_page(pdf, title, rows):
    """rows: [(target, name, kind, flags, detail)]"""
    chunks = _pages(rows, 70) or [[]]
    for k, chunk in enumerate(chunks):
        fig = plt.figure(figsize=(11, 0.17 * max(len(chunk), 8) + 1.5))
        if rows:
            head = (f'{title}: {len(rows)} flagged parameter(s)'
                    + (f' (page {k + 1}/{len(chunks)})' if len(chunks) > 1 else ''))
        else:
            head = (f'{title}: no parameter flagged '
                    f'(NOFIT/ZEROERR/WIDER/OFFSCALE/RFIT)')
        txt = [head, ''] + [f'{t:<12} {n:<55} {kd:<7} {",".join(fl):<22} {det}'
                            for t, n, kd, fl, det in chunk]
        fig.text(0.01, 0.99, '\n'.join(txt), va='top', ha='left',
                 family='monospace', fontsize=7)
        pdf.savefig(fig)
        plt.close(fig)


def plot_all_target(target, params, outdir, per_page, skip_mcstat, label, lumi):
    from matplotlib.backends.backend_pdf import PdfPages
    flags = {d['name']: d['flags'] for d in params}
    order = {'syst': 0, 'mcstat': 1}
    show = [d for d in params if d['kind'] != 'free'
            and not (skip_mcstat and d['kind'] == 'mcstat')]
    show.sort(key=lambda d: (order[d['kind']], d['name']))
    names = [d['name'] for d in show]
    series = _series({target: params})
    path = os.path.join(outdir, f'pulls_all_{target}.pdf')
    pages = _pages(names, per_page)
    with PdfPages(path) as pdf:
        flag_page(pdf, f'{label} -- {target}',
                  [(target, d['name'], d['kind'], d['flags'], _detail(d))
                   for d in params if d['flags']])
        for k, rows in enumerate(pages):
            all_pull_page(pdf, rows, series, flags, lumi,
                          f'{label} -- {target}: all parameters, page {k + 1}/'
                          f'{len(pages)} (name order; norms in pulls_{target}.txt)')
    print(f'  {target}: {len(names)} parameters on {len(pages)} page(s) -> {path}')


def plot_all_overlay(per_target, outdir, per_page, label, lumi):
    from matplotlib.backends.backend_pdf import PdfPages
    names = sorted({d['name'] for params in per_target.values()
                    for d in params if d['kind'] == 'syst'})
    if not names:
        return
    flags = {}
    for t, params in per_target.items():
        for d in params:
            if d['flags'] and d['kind'] == 'syst':
                flags.setdefault(d['name'], []).extend(
                    f'{t}:{f}' for f in d['flags'])
    series = _series(per_target)
    pages = _pages(names, per_page)
    path = os.path.join(outdir, 'pulls_all_overlay.pdf')
    with PdfPages(path) as pdf:
        for k, rows in enumerate(pages):
            all_pull_page(pdf, rows, series, flags, lumi,
                          f'{label}: every systematic, all targets, page '
                          f'{k + 1}/{len(pages)}')
    print(f'  all-systematics overlay, {len(names)} rows -> {path}')


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--base', default='plots_run2/crdata_srasimov',
                    help='directory holding impacts_run2_<target>/impacts.json')
    ap.add_argument('--targets', nargs='+', default=DEFAULT_TARGETS)
    ap.add_argument('--outdir', default=None, help='default: <base>/pulls')
    ap.add_argument('--top', type=int, default=40)
    ap.add_argument('--rows-per-page', type=int, default=50,
                    help='rows per page of the pulls_all_* PDFs')
    ap.add_argument('--all-skip-mcstat', action='store_true',
                    help='leave the autoMCStats prop_bin* out of '
                         'pulls_all_<target>.pdf (they can run to thousands)')
    ap.add_argument('--label', default='Run 2, CR data + SR Asimov')
    ap.add_argument('--lumi-label', default=r'138 fb$^{-1}$ (13 TeV)')
    args = ap.parse_args()

    outdir = args.outdir or os.path.join(args.base, 'pulls')
    os.makedirs(outdir, exist_ok=True)
    per_target = {}
    for t in args.targets:
        path = os.path.join(args.base, f'impacts_run2_{t}', 'impacts.json')
        if not os.path.exists(path):
            print(f'  [skip] {t}: no {path}')
            continue
        per_target[t] = load_impacts(path)
    if not per_target:
        sys.exit(f'ERROR: no impacts.json under {args.base}/impacts_run2_<target>/ '
                 f'-- run ./run_run2_stats.sh --impacts-only (with --crdata for '
                 f'the hybrid) first.')
    for t, params in per_target.items():
        plot_target(t, params, outdir, args.top, args.label, args.lumi_label)
        diagnose_undefined(t, params, outdir, args.label)
        plot_all_target(t, params, outdir, args.rows_per_page,
                        args.all_skip_mcstat, args.label, args.lumi_label)
    if len(per_target) > 1:
        plot_overlay(per_target, outdir, args.top, args.label, args.lumi_label)
        plot_all_overlay(per_target, outdir, args.rows_per_page, args.label,
                         args.lumi_label)
    print(f'Pull plots in {outdir}/')


if __name__ == '__main__':
    main()
