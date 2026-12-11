#!/usr/bin/env python3
"""
rabbit_uncertainty_breakdown.py -- FAST (Hessian) Combine-style uncertainty
breakdown on r from ONE rabbit fit result. Same rows, same groups and the same
JSON format as the Combine workflow's python/uncertainty_breakdown.py, so
rabbit_make_xsec_tables.py reads either. The scan-based (slow, asymmetric)
equivalent is rabbit_breakdown_full.py.

Combine freezes each group at the post-fit snapshot and quotes
sqrt(sigma_tot^2 - sigma_frozen^2). For a Gaussian likelihood that is exactly

    sigma_tot^2 - sigma_{G frozen}^2 = C_rG C_GG^-1 C_Gr

so every row comes from the covariance matrix the fit already stored (no
refits). Rows are symmetric (down = up). With --scan r in the fit, the header
also shows the asymmetric scan interval and Z.

Rows, with Combine's definitions:
  Total                     Hessian sigma(r)
  Data statistical          constrained nuisances frozen, norm_* floating, MC stat off
    SR data statistics      ... and norm_* frozen too
    norm_* (CR data stat.)  sqrt(stat^2 - SR stat^2)   [= Combine's covariance method]
  MC statistical            rabbit's grouped 'binByBinStat' impact
  Systematic (total)        Total (-) Data statistical
  norm_* frozen in full fit C_rN C_NN^-1 C_Nr -- overlaps the systematic rows, in no sum
  <groups>                  Combine's GROUPS; with --signal-nuisances the listed
                            nuisances are taken out of their groups (which become
                            "<label> (backgrounds)") into one 'Signal theory' row,
                            exactly as uncertainty_breakdown.py --signal-nuisances
  [check] quadrature sum of the groups

Usage (rabbit env):
  python3 rabbit_uncertainty_breakdown.py results/X/fitresults.hdf5 --result asimov \
      --label "cr_2018 resolved_mu" --out results/X/uncertainty_breakdown.txt \
      [--signal-nuisances signal_theory_nuisances.txt] [--datacard card.txt]
--out also writes <out>.json. The last stdout line starts with 'SUMMARY'.
"""
import argparse
import json
import math
import os
import re
import sys

import numpy as np

SIGNAL_LABEL = "Signal theory"
NORM_LABEL = "Rate params (norm_*)"
NORM_PATTERNS = [r"norm_top_resolved(_.+)?", r"norm_top_boosted(_.+)?",
                 r"norm_wjet_resolved(_.+)?", r"norm_wjet_boosted(_.+)?"]

# Combine's GROUPS (python/uncertainty_breakdown.py) as python regexes, matched with
# re.fullmatch (Combine's rgx{} is a full match). As there, norm_* is NOT a group: it
# has its own rows (CR statistics, and frozen in the full fit).
# Two additions Combine's list does not have (it leaves them out of every row):
# sf_L1prefiring (in "Other experimental") and top_pt_reweight (own row).
GROUPS = [
    ("AK4 jet energy scale and corrections", [r"AK4PF.*"]),
    ("AK8 jet energy scale and corrections", [r"AK8PF.*"]),
    ("QvG", [r"sf_qgtagging.*"]),
    ("FatJet", [r"sf_fj.*"]),
    ("Parton shower", [r"sf_partonshower.*"]),
    ("Btagging", [r"sf_btag.*"]),
    ("PDF", [r"LHEPdfWeight.*"]),
    ("Scale weights", [r"LHEScaleWeight.*"]),
    ("Integrated luminosity", [r"lumi_.*"]),
    ("Lepton ID", [r"ele.*", r"muon.*", r"sf_ele.*", r"sf_mu.*"]),
    ("Other experimental uncertainties", [r"PileupWeight.*", r"sf_jet_puId.*",
                                          r"sf_L1prefiring(_.+)?"]),
    ("Top pT reweighting", [r"top_pt_reweight(_.+)?"]),
]

# Without --signal-nuisances: the per-MC-group shower and ME-scale nuisances of the
# 'signal' group (make_datacards.py DECORRELATE_PER_GROUP, *dipoleRecoil* -> signal).
SIGNAL_NAME_PATTERNS = [r"sf_partonshower_(isr|fsr)_signal(_.+)?",
                        r"LHEScaleWeight_(fact|renorm)_scale_signal(_.+)?"]


# ---------------------------------------------------------------------------
# helpers shared with rabbit_breakdown_full.py
# ---------------------------------------------------------------------------
def get_fitresult(path, result):
    from rabbit import io_tools
    return io_tools.get_fitresult(path, result or None)


def hist(fr, key):
    if key not in fr:
        sys.exit(f"'{key}' not in the fit result; keys: {sorted(fr.keys())}")
    obj = fr[key]
    return obj.get() if hasattr(obj, "get") and not isinstance(obj, dict) else obj


def labels(axis):
    return [v.decode() if isinstance(v, bytes) else str(v) for v in axis]


def matches(name, pats):
    return any(re.fullmatch(p, name) for p in pats)


def read_list(path):
    return [ln.strip() for ln in open(path) if ln.strip() and not ln.startswith("#")]


def build_groups(nuis_names, signal_list=None):
    """[(label, [names])], disjoint, + the signal theory group, + diagnostics.

    signal_list given: Combine's split_signal_groups -- every group holding a listed
    nuisance keeps only the rest, relabelled '<label> (backgrounds)', and one
    SIGNAL_LABEL group holds exactly the listed nuisances present in the fit.
    Otherwise the signal group is found by SIGNAL_NAME_PATTERNS.
    """
    nuis_names = list(nuis_names)
    notes = []
    if signal_list is not None:
        sig = [n for n in signal_list if n in nuis_names]
        absent = [n for n in signal_list if n not in nuis_names]
        if absent:
            notes.append(f"{len(absent)} listed signal nuisance(s) not in this fit, ignored: "
                         + ", ".join(absent[:4]) + (" ..." if len(absent) > 4 else ""))
    else:
        sig = [n for n in nuis_names if matches(n, SIGNAL_NAME_PATTERNS)]
    sigset = set(sig)
    out = []
    for label, pats in GROUPS:
        hits = [n for n in nuis_names if matches(n, pats)]
        if hits and sigset & set(hits):
            rest = [n for n in hits if n not in sigset]
            if rest:
                out.append((label + " (backgrounds)", rest))
        else:
            out.append((label, hits))
    out.append((SIGNAL_LABEL, sig))
    claimed = {}
    for label, names in out:
        for n in names:
            claimed.setdefault(n, []).append(label)
    overlap = {n: ls for n, ls in claimed.items() if len(ls) > 1}
    return out, sig, overlap, notes


def scan_interval(fr, poi):
    """r scan stored in a rabbit fit result: best, -lo/+hi (2dNLL = 1), Z."""
    key = f"nll_scan_{poi}"
    if key not in fr:
        return None
    h = hist(fr, key)
    try:
        x = np.array([float(v) for v in h.axes[0]])   # category labels = scanned values
    except (TypeError, ValueError):
        x = np.asarray(h.axes[0].centers, float)
    y = 2.0 * np.asarray(h.values(), float)            # rabbit stores dNLL
    ok = np.isfinite(y)
    if ok.sum() < 3:
        return None
    o = np.argsort(x[ok])
    x, y = x[ok][o], y[ok][o]
    y = y - y.min()
    i0 = int(np.argmin(y))

    def cross(xs, ys):
        for j in range(1, len(ys)):
            if ys[j - 1] <= 1.0 <= ys[j]:
                # interpolate in t = sqrt(2dNLL), linear in r for a parabola
                t0, t1 = math.sqrt(ys[j - 1]), math.sqrt(ys[j])
                return xs[j - 1] + (1.0 - t0) * (xs[j] - xs[j - 1]) / (t1 - t0)
        return float("nan")

    lo = cross(x[:i0 + 1][::-1], y[:i0 + 1][::-1])
    hi = cross(x[i0:], y[i0:])
    z = (math.sqrt(max(float(np.interp(0.0, x, y)), 0.0))
         if x.min() <= 0.0 <= x.max() else float("nan"))
    bumps = int(np.sum(np.diff(y[:i0 + 1]) > 1e-4) + np.sum(np.diff(y[i0:]) < -1e-4))
    return {"best": float(x[i0]), "lo": float(x[i0] - lo), "hi": float(hi - x[i0]),
            "Z": z, "bumps": bumps, "range": [float(x.min()), float(x.max())]}


def cond_var(C, i, idx):
    """C_iG C_GG^-1 C_Gi: the variance of parameter i removed by freezing G."""
    if len(idx) == 0:
        return 0.0, True
    cgg = C[np.ix_(idx, idx)]
    cig = C[i, idx]
    try:
        np.linalg.cholesky(cgg)
        return float(cig @ np.linalg.solve(cgg, cig)), True
    except np.linalg.LinAlgError:
        return float(cig @ np.linalg.pinv(cgg) @ cig), False


def grouped_impacts(fr, poi):
    """rabbit's grouped traditional impacts on poi: {group: value}."""
    if "impacts_grouped" not in fr:
        return {}
    hg = hist(fr, "impacts_grouped")
    ax = [labels(a) for a in hg.axes]
    pax = next((k for k, l in enumerate(ax) if poi in l), None)
    if pax is None:
        return {}
    vals = np.asarray(hg.values(), float)
    row = vals[ax[pax].index(poi)] if pax == 0 else vals[:, ax[pax].index(poi)]
    return dict(zip(ax[1 - pax], [float(v) for v in row]))


def qd(a, b):
    """sqrt(a^2 - b^2) on [down, up] pairs, clamped at 0."""
    if a is None or b is None:
        return None
    return [math.sqrt(max(x * x - y * y, 0.0)) for x, y in zip(a, b)]


def format_table(d, title_lines, extra_notes=()):
    """Combine uncertainty_breakdown.py layout from the JSON summary d."""
    W = 54
    fmt = lambda v, s: "N/A" if v is None else f"{s}{v:.4f}"
    hdr = f"{'Source':<{W}} {'sigma_down':>12} {'sigma_up':>12}"
    sep = "-" * len(hdr)

    def row(label, p, note=""):
        lo, hi = (None, None) if p is None else p
        return f"{label:<{W}} {fmt(lo, '-'):>12} {fmt(hi, '+'):>12}" + (f"   {note}" if note else "")

    out = list(title_lines) + ["", sep, hdr, sep,
                               row("Total", d["total"]),
                               row("  Data statistical", d["stat"]),
                               row("    SR data statistics (norm_* fixed)", d["sr_stat"]),
                               row("    Normalisation parameters norm_* (CR data stat.)", d["norm"]),
                               row("  MC statistical", d["mc_stat"]),
                               row("  Systematic (total)", d["syst"]), sep]
    if d.get("norm_full") is not None:
        out += [row("  norm_* frozen in full fit", d["norm_full"],
                    "BROKEN" if d.get("norm_full_broken") else "[overlaps the rows below; in no sum]"),
                sep]
    for (label, p), n in zip(d["groups"], d.get("group_sizes", [None] * len(d["groups"]))):
        note = "(no matching NPs)" if n == 0 else (f"({n} NPs)" if n else "")
        if label in d.get("broken", []):
            note += "  (!) BROKEN"
        out.append(row(f"  {label}", p, note))
    got = [p for _, p in d["groups"] if p is not None]
    out += [sep, row("  [check] quadrature sum of groups",
                     [math.sqrt(sum(p[i] ** 2 for p in got)) for i in (0, 1)] if got else None),
            sep]
    out += list(extra_notes)
    return "\n".join(out)


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("infile")
    ap.add_argument("--result", default="asimov", help="'asimov' for -t -1 fits; '' = data fit")
    ap.add_argument("--poi", default="r")
    ap.add_argument("--signal-nuisances", default=None,
                    help="file listing the signal theory nuisances (make_fiducial_cards.py "
                         "signal_theory_nuisances[_input].txt); default: name patterns")
    ap.add_argument("--datacard", default="", help="card the tensor came from (label only)")
    ap.add_argument("--label", default="")
    ap.add_argument("--out", default=None, help="write the table here and <out>.json")
    args = ap.parse_args()

    fr = get_fitresult(args.infile, args.result)

    hcov = hist(fr, "cov")
    C = np.asarray(hcov.values(), float)
    names = labels(hcov.axes[0])
    if args.poi not in names:
        sys.exit(f"POI '{args.poi}' not among the covariance parameters: {names[:10]} ...")
    ir = names.index(args.poi)
    hparms = hist(fr, "parms")
    pnames = labels(hparms.axes[0])
    rhat = float(hparms.values()[pnames.index(args.poi)])
    var_tot = float(C[ir, ir])
    sig_tot = math.sqrt(var_tot)
    idx = {n: k for k, n in enumerate(names)}

    nuis = [n for n in names if n != args.poi]
    norm = [n for n in nuis if matches(n, NORM_PATTERNS)]
    constrained = [n for n in nuis if n not in norm]

    # rabbit's grouped impacts are defined in the stat-only regime (constrained nuisances
    # fixed, unconstrained norm_* floating): 'stat' without and 'binByBinStat' the extra
    # from bin-by-bin MC statistics -- Combine's 'Data statistical' and 'MC statistical'.
    gi = grouped_impacts(fr, args.poi)
    mc = gi.get("binByBinStat")

    # the same regime from the covariance (bin-by-bin stat is profiled inside the
    # Hessian in lite mode, so vA = stat^2 + MC^2) -- used when 'stat' is missing
    vA = var_tot - cond_var(C, ir, [idx[n] for n in constrained])[0]          # norm floats
    vB = var_tot - cond_var(C, ir, [idx[n] for n in constrained + norm])[0]   # norm fixed
    m2 = mc * mc if mc is not None else 0.0
    sig_stat = gi["stat"] if "stat" in gi else math.sqrt(max(vA - m2, 0.0))
    stat_check = math.sqrt(max(vA - m2, 0.0))
    # norm_* split as Combine's covariance method: R^2 = share of the stat-regime
    # variance that goes through norm_*; CR stat = stat*R, SR stat = stat*sqrt(1-R^2)
    R2 = min(max((vA - vB) / vA, 0.0), 1.0) if vA > 0 else 0.0
    sig_norm = sig_stat * math.sqrt(R2)
    sig_srstat = sig_stat * math.sqrt(1.0 - R2)
    sig_syst = math.sqrt(max(var_tot - sig_stat ** 2, 0.0))
    norm_full, ok_nf = cond_var(C, ir, [idx[n] for n in norm]) if norm else (None, True)

    sig_list = read_list(args.signal_nuisances) if args.signal_nuisances else None
    groups, sig_used, overlap, notes = build_groups(nuis, sig_list)
    rows, sizes, broken = [], [], []
    for label, members in groups:
        if not members:
            rows.append([label, None]); sizes.append(0)
            continue
        v, ok = cond_var(C, ir, [idx[n] for n in members])
        s = math.sqrt(max(v, 0.0))
        rows.append([label, [s, s]]); sizes.append(len(members))
        if not ok:
            broken.append(label)
    claimed = {n for _, m in groups for n in m}
    ungrouped = [n for n in constrained if n not in claimed]

    scan = scan_interval(fr, args.poi)
    sym = lambda v: None if v is None else [v, v]
    d = {"datacard": os.path.abspath(args.datacard) if args.datacard else args.infile,
         "label": args.label, "dataset": "Asimov (-t -1)" if args.result == "asimov" else "",
         "algo": "rabbit Hessian (conditional covariance)", "best": rhat,
         "total": sym(sig_tot), "stat": sym(sig_stat), "sr_stat": sym(sig_srstat),
         "norm": sym(sig_norm) if norm else None,
         "norm_method": "Hessian covariance", "mc_stat": sym(mc),
         "norm_full": sym(math.sqrt(max(norm_full, 0.0))) if norm else None,
         "norm_full_broken": not ok_nf, "syst": sym(sig_syst),
         "groups": rows, "group_sizes": sizes,
         "signal_label": SIGNAL_LABEL, "signal_nuisances": sig_used, "broken": broken,
         "scan": scan, "ungrouped": ungrouped, "fitresult": os.path.abspath(args.infile)}

    title = [f"Uncertainty breakdown on {args.poi} -- {args.label or args.infile}",
             f"  fit result: {args.infile}  [{args.result or 'data'}]",
             f"  card    : {args.datacard or 'n/a'}",
             "  sigma   : rabbit Hessian; each row = C_rG C_GG^-1 C_Gr (Combine's freeze-at-",
             "            snapshot quadrature difference in the Gaussian limit; symmetric)",
             f"  best fit: {args.poi} = {rhat:.4f}"]
    if scan:
        title.append(f"  scan    : {args.poi} = {scan['best']:.4f} -{scan['lo']:.4f}/+{scan['hi']:.4f}"
                     f"  Z = {scan['Z']:.3f}"
                     + ("" if scan["bumps"] == 0 else f"  [!] {scan['bumps']} non-monotonic steps")
                     + ("" if math.isfinite(scan["Z"]) else "  (r=0 outside the scan range)"))
    extra = []
    if "stat" in gi:
        extra.append(f"cross-check: data stat from the covariance = {stat_check:.4f} "
                     f"(rabbit's grouped 'stat' impact, used above: {gi['stat']:.4f})"
                     + ("" if abs(stat_check - gi["stat"]) <= 0.02 * gi["stat"] else "  [!] differ"))
    if mc is None:
        extra.append("[!] no binByBinStat impact (fit without --doImpacts?): MC stat is inside 'Data statistical'")
    if broken:
        extra.append(f"(!) group covariance not positive definite (pinv used): {', '.join(broken)}")
    if overlap:
        extra.append(f"[!] nuisances in more than one group: {overlap}")
    if ungrouped:
        extra.append(f"not in any group ({len(ungrouped)}): {', '.join(ungrouped)}")
    extra += notes
    extra += ["Note: 'Data statistical' has norm_* floating; its sub-rows split it into SR data",
              "statistics and the CR statistics that reach r through norm_*. 'norm_* frozen in",
              "full fit' overlaps the systematic rows and is in no sum."]
    table = format_table(d, title, extra)
    print(table)
    if args.out:
        with open(args.out, "w") as f:
            f.write(table + "\n")
        with open(re.sub(r"\.txt$", "", args.out) + ".json", "w") as f:
            json.dump(d, f, indent=1)

    s = f"SUMMARY {args.label or args.infile:<28} r = {rhat:.3f} +/- {sig_tot:.3f} (Hesse)"
    if scan:
        s += f"  -{scan['lo']:.3f}/+{scan['hi']:.3f} (scan)  Z = {scan['Z']:.2f}"
    s += (f"  stat {sig_stat:.3f}  MCstat {'n/a' if mc is None else f'{mc:.4f}'}"
          f"  syst {sig_syst:.3f}")
    print(s)


if __name__ == "__main__":
    main()
