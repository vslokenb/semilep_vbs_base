#!/usr/bin/env python3
"""
rabbit_breakdown_full.py -- FULL (likelihood-scan) Combine-style uncertainty
breakdown on r with rabbit: the scan-based equivalent of the Combine workflow's
python/uncertainty_breakdown.py, writing the same table and JSON format
(rabbit_make_xsec_tables.py reads it). The fast Hessian version is
rabbit_uncertainty_breakdown.py.

One rabbit_fit.py --scan r per row, each with a group FROZEN; a row is the
quadrature difference of the 2dNLL = 1 crossings, per side:

  total          no freeze (taken from --nominal if it has a scan of r)
  stat           every constrained nuisance frozen, norm_* floating,
                 --noBinByBinStat                       (Combine: allConstrainedNuisances)
  stat + MC      the same with bin-by-bin MC statistics on -> MC stat = qd(stat+MC, stat)
  norm_* split   from the covariance of the stat fit: R^2 = C_rN C_NN^-1 C_Nr / C_rr,
                 CR stat = stat*R, SR stat = stat*sqrt(1-R^2)  (Combine's covariance method)
  norm_* frozen in the full fit   (overlaps the systematic rows; in no sum)
  every group    Combine's GROUPS, signal theory split with --signal-nuisances
  syst           qd(total, stat)

ANCHORING. Combine freezes at the post-fit snapshot. rabbit's --freezeParameters
fixes a parameter at its STARTING value, which is the best fit only on Asimov
(-t -1: every nuisance stays at prefit). For a fit to data (-t 0, hybrid cards)
the frozen fits start from the nominal post-fit values via --externalPostfit
when this rabbit_fit.py offers it. Every row is then CHECKED: a frozen fit whose
best-fit r moved by more than --anchor-tol x sigma, or whose interval came out
wider than the total, is marked BROKEN rather than reported.

Usage (rabbit env):
  python3 rabbit_breakdown_full.py --tensor T.hdf5 --nominal results/X/fitresults.hdf5 \
      --result asimov --fit-args "-t -1 --expectSignal r 1 --paramModel SharedMu ..." \
      --outdir results/X/breakdown_full [--signal-nuisances list.txt] [--jobs 4]
Writes <outdir>/uncertainty_breakdown.txt/.json and one scans/<row>/ per row
(reused on rerun when newer than the tensor; --rerun redoes them).
"""
import argparse
import concurrent.futures as cf
import json
import math
import os
import re
import shlex
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rabbit_uncertainty_breakdown as rub  # noqa: E402


def rx(names):
    """One anchored alternation: right under re.match, re.search and re.fullmatch."""
    return "^(?:" + "|".join(re.escape(n) for n in names) + ")$"


def help_text():
    try:
        return subprocess.run(["rabbit_fit.py", "-h"], capture_output=True, text=True,
                              timeout=300).stdout
    except Exception:  # noqa: BLE001
        return ""


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tensor", required=True)
    ap.add_argument("--nominal", required=True, help="fitresults.hdf5 of the unfrozen fit")
    ap.add_argument("--result", default="asimov", help="'asimov' for -t -1; '' = data fit")
    ap.add_argument("--fit-args", required=True,
                    help="the rabbit_fit.py options of the nominal fit (dataset, param model, "
                         "bin-by-bin settings); scan/impact/hist options are added here")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--poi", default="r")
    ap.add_argument("--signal-nuisances", default=None)
    ap.add_argument("--datacard", default="")
    ap.add_argument("--label", default="")
    ap.add_argument("--points", type=int, default=31)
    ap.add_argument("--scan-range", type=float, default=2.5,
                    help="scan half-width in units of each fit's own Hessian sigma")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--anchor-tol", type=float, default=0.1,
                    help="max |r_hat(frozen) - r_hat(nominal)| / sigma_total")
    ap.add_argument("--wider-tol", type=float, default=0.02)
    ap.add_argument("--rerun", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    nom = rub.get_fitresult(args.nominal, args.result)
    hcov = rub.hist(nom, "cov")
    names = rub.labels(hcov.axes[0])
    if args.poi not in names:
        sys.exit(f"POI '{args.poi}' not in the nominal fit")
    hparms = rub.hist(nom, "parms")
    pn = rub.labels(hparms.axes[0])
    rhat_nom = float(hparms.values()[pn.index(args.poi)])
    nuis = [n for n in names if n != args.poi]
    norm = [n for n in nuis if rub.matches(n, rub.NORM_PATTERNS)]
    constrained = [n for n in nuis if n not in norm]
    sig_list = rub.read_list(args.signal_nuisances) if args.signal_nuisances else None
    groups, sig_used, overlap, notes = rub.build_groups(nuis, sig_list)

    is_data = not args.result or args.result != "asimov"
    anchor = []
    if is_data:
        h = help_text()
        if "--externalPostfit" in h:
            anchor = ["--externalPostfit", os.path.abspath(args.nominal)]
            if "--externalPostfitResult" in h and args.result:
                anchor += ["--externalPostfitResult", args.result]
            notes.append("anchoring: frozen fits start from the nominal post-fit "
                         "(--externalPostfit)")
        else:
            notes.append("[!] this rabbit_fit.py has no --externalPostfit: frozen parameters sit "
                         "at PREFIT values on this data fit -- rows with pulled nuisances will "
                         "fail the anchoring check")

    base = shlex.split(args.fit_args)
    scanopt = ["--scan", args.poi, "--scanPoints", str(args.points),
               "--scanRange", str(args.scan_range)]
    jobs = {}   # key -> (label, extra args)
    if rub.scan_interval(nom, args.poi) is None:
        jobs["total"] = ("Total", [])
    jobs["stat"] = ("Data statistical", ["--freezeParameters", rx(constrained), "--noBinByBinStat"])
    jobs["stat_mc"] = ("Data + MC statistical", ["--freezeParameters", rx(constrained)])
    if norm:
        jobs["norm_full"] = ("norm_* frozen in full fit", ["--freezeParameters", rx(norm)])
    for i, (label, members) in enumerate(groups):
        if members:
            jobs[f"g{i:02d}"] = (label, ["--freezeParameters", rx(members)])

    tmtime = os.path.getmtime(args.tensor)

    def run(key):
        label, extra = jobs[key]
        od = os.path.join(args.outdir, "scans", key)
        fres = os.path.join(od, "fitresults.hdf5")
        if (not args.rerun and os.path.exists(fres) and os.path.getmtime(fres) > tmtime):
            return key, fres, "reused"
        os.makedirs(od, exist_ok=True)
        cmd = (["rabbit_fit.py", args.tensor, "-o", od] + base + scanopt + extra
               + (anchor if key != "total" else []))
        with open(os.path.join(od, "fit.log"), "w") as log:
            log.write("$ " + " ".join(shlex.quote(c) for c in cmd) + "\n")
            log.flush()
            rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode
        return key, (fres if rc == 0 and os.path.exists(fres) else None), f"rc={rc}"

    print(f"{len(jobs)} scans, {args.jobs} in parallel -> {args.outdir}/scans/")
    results = {}
    with cf.ThreadPoolExecutor(max_workers=args.jobs) as ex:
        for key, fres, how in ex.map(run, list(jobs)):
            results[key] = fres
            print(f"  {jobs[key][0]:<52} {'ok' if fres else 'FAILED'} ({how})")

    def interval(key):
        f = args.nominal if key == "total" and key not in jobs else results.get(key)
        if not f:
            return None, None, None
        fr = rub.get_fitresult(f, args.result)
        s = rub.scan_interval(fr, args.poi)
        if s is None or not (math.isfinite(s["lo"]) and math.isfinite(s["hi"])):
            return None, None, fr
        return [s["lo"], s["hi"]], s, fr

    tot, tot_scan, _ = interval("total")
    if tot is None:
        sys.exit("ERROR: no usable total scan -- cannot build the breakdown")
    stot = 0.5 * (tot[0] + tot[1])
    broken = []

    def checked(key):
        p, s, _ = interval(key)
        if p is None:
            return None, "failed"
        why = []
        if abs(s["best"] - rhat_nom) > args.anchor_tol * stot:
            why.append(f"r_hat moved {s['best'] - rhat_nom:+.3f}")
        if p[0] > tot[0] * (1 + args.wider_tol) or p[1] > tot[1] * (1 + args.wider_tol):
            why.append("wider than total")
        return p, ("; ".join(why) or None)

    stat, why_stat = checked("stat")
    stat_mc, why_smc = checked("stat_mc")
    mc = rub.qd(stat_mc, stat)
    sr_stat = cr_norm = None
    norm_method = "stat-only covariance"
    _, _, fr_stat = interval("stat")
    if stat is not None and norm and fr_stat is not None:
        Cs = np.asarray(rub.hist(fr_stat, "cov").values(), float)
        ns = rub.labels(rub.hist(fr_stat, "cov").axes[0])
        ir = ns.index(args.poi)
        v, _ = rub.cond_var(Cs, ir, [ns.index(n) for n in norm if n in ns])
        R = math.sqrt(min(max(v / Cs[ir, ir], 0.0), 1.0)) if Cs[ir, ir] > 0 else 0.0
        cr_norm = [stat[0] * R, stat[1] * R]
        sr_stat = [stat[0] * math.sqrt(1 - R * R), stat[1] * math.sqrt(1 - R * R)]
    syst = rub.qd(tot, stat)

    norm_full, why_nf = checked("norm_full") if "norm_full" in jobs else (None, None)
    rows, sizes = [], []
    for i, (label, members) in enumerate(groups):
        sizes.append(len(members))
        if not members:
            rows.append([label, None])
            continue
        p, why = checked(f"g{i:02d}")
        if why:
            broken.append(label)
            notes.append(f"(!) {label}: {why}")
            rows.append([label, None if p is None else rub.qd(tot, p)])
        else:
            rows.append([label, rub.qd(tot, p)])
    for lab, why in (("Data statistical", why_stat), ("Data + MC statistical", why_smc)):
        if why:
            notes.append(f"(!) {lab}: {why}")

    d = {"datacard": os.path.abspath(args.datacard) if args.datacard else args.tensor,
         "label": args.label, "dataset": " ".join(base), "algo": "rabbit likelihood scans",
         "best": rhat_nom, "total": tot, "stat": stat, "sr_stat": sr_stat, "norm": cr_norm,
         "norm_method": norm_method, "mc_stat": mc,
         "norm_full": rub.qd(tot, norm_full), "norm_full_broken": bool(why_nf),
         "syst": syst, "groups": rows, "group_sizes": sizes,
         "signal_label": rub.SIGNAL_LABEL, "signal_nuisances": sig_used, "broken": broken,
         "scan": tot_scan, "tensor": os.path.abspath(args.tensor)}
    title = [f"Uncertainty breakdown on {args.poi} (FULL, likelihood scans) -- "
             f"{args.label or args.tensor}",
             f"  card    : {args.datacard or 'n/a'}",
             f"  fit     : {' '.join(base)}",
             f"  sigma   : 2dNLL = 1 crossings, {args.points} points over +/-{args.scan_range} "
             f"sigma(Hesse); rows = per-side quadrature differences",
             f"  best fit: {args.poi} = {rhat_nom:.4f}   total -{tot[0]:.4f}/+{tot[1]:.4f}"
             + (f"   Z = {tot_scan['Z']:.3f}" if tot_scan and math.isfinite(tot_scan['Z']) else "")]
    extra = notes + (["[!] overlapping groups: " + str(overlap)] if overlap else []) + [
        "Note: 'Data statistical' has norm_* floating; the CR/SR split is taken from the",
        "covariance of that stat-only fit (a scan difference cannot resolve it).",
        "'norm_* frozen in full fit' overlaps the systematic rows and is in no sum."]
    table = rub.format_table(d, title, extra)
    print(table)
    out = os.path.join(args.outdir, "uncertainty_breakdown.txt")
    with open(out, "w") as f:
        f.write(table + "\n")
    with open(out[:-4] + ".json", "w") as f:
        json.dump(d, f, indent=1)
    print(f"\nwritten: {out} (+ .json)")
    print(f"SUMMARY {args.label or args.tensor:<28} r = {rhat_nom:.3f} -{tot[0]:.3f}/+{tot[1]:.3f} "
          f"(scan)  stat {'n/a' if stat is None else f'{stat[0]:.3f}/{stat[1]:.3f}'}  "
          f"syst {'n/a' if syst is None else f'{syst[0]:.3f}/{syst[1]:.3f}'}"
          + (f"  BROKEN rows: {len(broken)}" if broken else ""))


if __name__ == "__main__":
    main()
