#!/usr/bin/env python3
"""
scan_combine_nuisances.py -- which nuisances does a combine fit move?
(combine counterpart of the rabbit scan_fit_nuisances.py; same report, same CSV)

From a datacard it runs, with run_all.sh's production settings:
  text2workspace.py datacard.txt -o <outdir>/ws_asimov.root -m 125      (cwd = card dir)
  combine -M FitDiagnostics -d ws_asimov.root -m 125 -t -1 --expectSignal 1
          --cminDefaultMinimizerStrategy 0 --robustFit 1 --robustHesse 1
          --rMin -2 --rMax 2 --skipBOnlyFit -n _asimov                    (cwd = outdir)
and reads fit_s. Every output goes to --outdir; the card directory is only
read. Steps whose output is newer than their input are not rerun
(--rebuild / --refit force them).

Per nuisance:
  pull        (theta_hat - theta_prefit) / sigma_prefit
  constraint  sigma_postfit / sigma_prefit          (< 1: the data constrain it)
  impact      cov(r, theta) / sigma_theta           (Hessian impact on r)
  info        1/constraint^2 - 1                     (data information on it)
On an Asimov fit every pull is 0 by construction; the information is in the
constraints and impacts. The group summary gives each group's share of the
total info and of the quadrature-summed impact. autoMCStats (prop_bin*)
parameters are left out unless --keep-mcstat (rabbit has no such parameters).

Run in the combine area after cmsenv:
  python3 scan_combine_nuisances.py cards_cr_2018/resolved_mu/datacard.txt
  python3 scan_combine_nuisances.py cards_cr_2018/combined/datacard.txt --csv comb.csv
  python3 scan_combine_nuisances.py some/ws.root                    # skip text2workspace
  python3 scan_combine_nuisances.py plots_cr_2018/fitdiagnostics/fitDiagnostics_simfit.root
                                                                    # parse an existing fit only
  python3 scan_combine_nuisances.py cards_crdata_srasimov_2018/combined/datacard.txt --observed
                                                                    # hybrid card: dataset from the card
"""
import argparse
import os
import re
import shutil
import subprocess
import sys

import numpy as np

MASS = "125"
FIT_OPTS = ["--cminDefaultMinimizerStrategy", "0", "--robustFit", "1",
            "--robustHesse", "1", "--rMin", "-2", "--rMax", "2", "--skipBOnlyFit"]

GROUPS = [
    ("MC stat (autoMCStats)", r"^prop_bin"),
    ("lumi", r"^lumi"),
    ("JES AK4", r"^AK4.*JES"),
    ("JES AK8", r"^AK8.*JES"),
    ("JER AK4", r"^AK4.*JER"),
    ("JER AK8", r"^AK8.*JER"),
    ("JMS/JMR", r"(?i)jms|jmr"),
    ("parton shower", r"(?i)partonshower|_isr|_fsr"),
    ("QCD scales", r"(?i)LHEScale|QCDscale|renorm|fact_scale"),
    ("PDF", r"(?i)pdf"),
    ("fake/nonprompt", r"(?i)fake|nonprompt"),
    ("b-tag", r"(?i)btag|deepjet|bc_|light_"),
    ("pileup", r"(?i)pileup|^pu_|_pu$"),
    ("other", r"."),
]


def group_of(name, free):
    if free:
        return "free (unconstrained)"
    for g, pat in GROUPS:
        if re.search(pat, name):
            return g
    return "other"


# ---------------------------------------------------------------------------
# running the fit

def newer(a, b):
    """True if file a exists and is at least as new as file b."""
    return os.path.exists(a) and os.path.getmtime(a) >= os.path.getmtime(b)


def run(cmd, cwd, log):
    print(f"  $ (cd {cwd} && {' '.join(cmd)})  > {log}")
    with open(log, "w") as fh:
        rc = subprocess.call(cmd, cwd=cwd, stdout=fh, stderr=subprocess.STDOUT)
    if rc != 0:
        print(f"ERROR: exit status {rc}; last lines of {log}:")
        with open(log) as fh:
            for line in fh.readlines()[-20:]:
                print("    " + line.rstrip())
        sys.exit(1)


def root_kind(path):
    import ROOT
    f = ROOT.TFile.Open(path)
    if not f or f.IsZombie():
        sys.exit(f"ERROR: cannot open {path}")
    names = {k.GetName() for k in f.GetListOfKeys()}
    f.Close()
    if names & {"fit_s", "fit_mdf"}:
        return "fitdiag"
    if "w" in names:
        return "workspace"
    sys.exit(f"ERROR: {path} is neither a workspace (w) nor a fit result "
             f"(fit_s/fit_mdf); keys: {sorted(names)}")


def default_outdir(inp):
    d = os.path.dirname(os.path.abspath(inp))
    return os.path.join(os.getcwd(), "nuisance_scan",
                        f"{os.path.basename(os.path.dirname(d))}_{os.path.basename(d)}")


def produce_fit(args):
    """Return the fitDiagnostics file to read, running what is needed."""
    inp = os.path.abspath(args.input)
    kind = "card" if not inp.endswith(".root") else root_kind(inp)
    if kind == "fitdiag":
        return inp, None
    if not shutil.which("combine") or not shutil.which("text2workspace.py"):
        sys.exit("ERROR: combine / text2workspace.py not on PATH -- cmsenv in the "
                 "CMSSW area first")
    outdir = os.path.abspath(args.outdir or default_outdir(inp))
    os.makedirs(outdir, exist_ok=True)
    tag = "_observed" if args.observed else "_asimov"
    print(f"output directory: {outdir}")

    if kind == "card":
        ws = os.path.join(outdir, f"ws{tag}.root")
        if args.rebuild or not newer(ws, inp):
            print("building the workspace ...")
            if os.path.exists(ws):
                os.remove(ws)
            run(["text2workspace.py", os.path.basename(inp), "-o", ws, "-m", MASS],
                cwd=os.path.dirname(inp), log=os.path.join(outdir, "text2workspace.log"))
            if not os.path.exists(ws):
                sys.exit(f"ERROR: text2workspace wrote no {ws}")
        else:
            print(f"workspace up to date: {ws}")
    else:
        ws = inp

    fd = os.path.join(outdir, f"fitDiagnostics{tag}.root")
    log = os.path.join(outdir, f"fitdiagnostics{tag}.log")
    if args.refit or args.rebuild or not newer(fd, ws):
        print("fitting ..." + ("" if args.observed else " (Asimov, r = 1)"))
        toys = [] if args.observed else ["-t", "-1", "--expectSignal", "1"]
        run(["combine", "-M", "FitDiagnostics", "-d", ws, "-m", MASS] + toys
            + FIT_OPTS + args.extra.split() + ["-n", tag],
            cwd=outdir, log=log)
        if not os.path.exists(fd):
            sys.exit(f"ERROR: combine wrote no {fd}; see {log}")
    else:
        print(f"fit up to date: {fd}")
    return fd, log


# ---------------------------------------------------------------------------
# reading fit_s

def load(path, fitname):
    import ROOT
    ROOT.gROOT.SetBatch(True)
    # EOS fuse: no redirect to xrootd for a file combine just closed
    ROOT.gEnv.SetValue("TFile.CrossProtocolRedirects", 0)
    f = ROOT.TFile.Open(path)
    if not f or f.IsZombie():
        sys.exit(f"ERROR: cannot open {path}")
    names_avail = [fitname] if fitname else ["fit_s", "fit_mdf"]
    fr, key = None, None
    for k in names_avail:
        fr = f.Get(k)
        if fr:
            key = k
            break
    if not fr:
        sys.exit(f"ERROR: no {' / '.join(names_avail)} in {path}; keys: "
                 f"{sorted(k.GetName() for k in f.GetListOfKeys())}")
    pars = fr.floatParsFinal()
    n = pars.getSize()
    names = [pars.at(i).GetName() for i in range(n)]
    val = np.array([pars.at(i).getVal() for i in range(n)])
    sig = np.array([pars.at(i).getError() for i in range(n)])
    cm = fr.covarianceMatrix()
    cov = np.array([[cm(i, j) for j in range(n)] for i in range(n)]) if cm.GetNrows() == n else None

    prefit = f.Get("nuisances_prefit")
    pre_val, pre_sig = np.zeros(n), np.ones(n)
    if prefit:
        for i, nm in enumerate(names):
            a = prefit.find(nm)
            if a:
                pre_val[i], pre_sig[i] = a.getVal(), a.getError()
            else:
                pre_sig[i] = 0.0       # not a constrained nuisance (POI, rateParam)
    else:
        print(f"[{path}] no nuisances_prefit: assuming 0 +- 1 prefit for every "
              f"parameter (mark rateParams with --free)")
    meta = (f"{key}: status {fr.status()}, covQual {fr.covQual()} (3 = full, accurate), "
            f"edm {fr.edm():.3g}, minNll {fr.minNll():.6f}")
    f.Close()
    return dict(key=key, names=names, val=val, sig=sig, pre_val=pre_val,
                pre_sig=pre_sig, cov=cov, meta=meta)


def best_fit_line(log):
    """FitDiagnostics' own 'Best fit r: X -lo/+hi' (robustFit crossings)."""
    if not log or not os.path.exists(log):
        return None
    out = None
    with open(log) as fh:
        for line in fh:
            if line.startswith("Best fit r"):
                out = line.strip()
    return out


# ---------------------------------------------------------------------------
# analysis and report

def analyse(R, args):
    names = R["names"]
    ip = names.index(args.poi) if args.poi in names else None
    if ip is None:
        print(f"[warn] POI {args.poi!r} is not floating in {R['key']}: no impacts")
    rows = []
    for i, n in enumerate(names):
        if i == ip or any(re.search(p, n) for p in args.exclude):
            continue
        if not args.keep_mcstat and n.startswith("prop_bin"):
            continue
        free = R["pre_sig"][i] <= 0 or any(re.search(p, n) for p in args.free)
        c = R["sig"][i] / R["pre_sig"][i] if not free else np.nan
        pull = (R["val"][i] - R["pre_val"][i]) / R["pre_sig"][i] if not free else np.nan
        imp = corr = np.nan
        if ip is not None and R["cov"] is not None and R["sig"][i] > 0:
            imp = R["cov"][ip, i] / R["sig"][i]
            if R["sig"][ip] > 0:
                corr = R["cov"][ip, i] / (R["sig"][i] * R["sig"][ip])
        rows.append(dict(
            name=n, group=group_of(n, free), free=free, val=R["val"][i],
            sig=R["sig"][i], pull=pull, c=c,
            info=(1.0 / c ** 2 - 1.0) if (not free and c > 0) else np.nan,
            impact=imp, corr=corr,
            flag=any(re.search(p, n) for p in args.flag)))
    return ip, rows


def fmt(x, f="{:7.3f}"):
    return " " * len(f.format(0.0)) if x is None or not np.isfinite(x) else f.format(x)


def report(R, ip, rows, args, log):
    print("=" * 100)
    print(R["meta"])
    if ip is not None:
        print(f"  {args.poi} = {R['val'][ip]:.4f} +- {R['sig'][ip]:.4f}  (Hessian)")
    bf = best_fit_line(log)
    if bf:
        print(f"  {bf}  (FitDiagnostics, from the likelihood crossings)")
    con = [r for r in rows if not r["free"]]
    maxpull = max((abs(r["pull"]) for r in con), default=0.0)
    print(f"  max |pull| = {maxpull:.3f}  (0 expected on an Asimov fit)")
    nmc = sum(n.startswith("prop_bin") for n in R["names"])
    if nmc and not args.keep_mcstat:
        print(f"  ({nmc} autoMCStats prop_bin parameters left out; --keep-mcstat to include)")

    tot_info = np.nansum([r["info"] for r in con])
    tot_imp2 = np.nansum([r["impact"] ** 2 for r in rows])
    groups = {}
    for r in rows:
        groups.setdefault(r["group"], []).append(r)
    print(f"\n  {'group':22s} {'n':>4s} {'constr':>6s} {'pulled':>6s} "
          f"{'min c':>7s} {'info':>8s} {'%info':>6s} {'impact':>7s} {'%imp2':>6s}  most constrained")
    for g, rs in sorted(groups.items(),
                        key=lambda kv: -np.nansum([r["info"] for r in kv[1]])):
        cs = [r for r in rs if not r["free"]]
        info = np.nansum([r["info"] for r in cs])
        imp2 = np.nansum([r["impact"] ** 2 for r in rs])
        best = min(cs, key=lambda r: r["c"]) if cs else None
        print(f"  {g:22s} {len(rs):4d} {sum(r['c'] < args.constr for r in cs):6d} "
              f"{sum(abs(r['pull']) > args.pull for r in cs):6d} "
              f"{fmt(best['c'] if best else None)} {info:8.2f} "
              f"{100 * info / tot_info if tot_info > 0 else 0:6.1f} "
              f"{np.sqrt(imp2):7.4f} {100 * imp2 / tot_imp2 if tot_imp2 > 0 else 0:6.1f}"
              f"  {best['name'] if best else ''}")
    print(f"  {'TOTAL':22s} {len(rows):4d} {'':6s} {'':6s} {'':7s} {tot_info:8.2f} "
          f"{'':6s} {np.sqrt(tot_imp2):7.4f}")

    def table(title, sel, key):
        sel = sorted(sel, key=key)[: args.top]
        if not sel:
            return
        print(f"\n  {title}")
        print(f"    {'nuisance':50s} {'group':16s} {'pull':>7s} {'constr':>7s} "
              f"{'info':>7s} {'impact':>8s} {'corr':>6s}")
        for r in sel:
            print(f"  {'*' if r['flag'] else ' '} {r['name']:50s} {r['group'][:16]:16s} "
                  f"{fmt(r['pull'])} {fmt(r['c'])} {fmt(r['info'], '{:7.2f}')} "
                  f"{fmt(r['impact'], '{:8.4f}')} {fmt(r['corr'], '{:6.2f}')}")

    table(f"most constrained (constraint < {args.constr})",
          [r for r in con if r["c"] < args.constr], lambda r: r["c"])
    table(f"pulled (|pull| > {args.pull})",
          [r for r in con if abs(r["pull"]) > args.pull], lambda r: -abs(r["pull"]))
    table(f"largest impact on {args.poi}",
          [r for r in rows if np.isfinite(r["impact"])], lambda r: -abs(r["impact"]))
    free = [r for r in rows if r["free"]]
    if free:
        print("\n  free parameters: " + ", ".join(
            f"{r['name']}={r['val']:.3f}+-{r['sig']:.3f}" for r in free))
    flagged = [r for r in rows if r["flag"]]
    if flagged:
        table("flagged (--flag)", flagged, lambda r: r["c"] if np.isfinite(r["c"]) else 9)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="datacard.txt, a text2workspace .root, or a "
                                  "fitDiagnostics .root to parse only")
    ap.add_argument("--outdir", default=None,
                    help="where ws/fit/logs go (default ./nuisance_scan/<cards>_<channel>)")
    ap.add_argument("--observed", action="store_true",
                    help="fit the card's own dataset (hybrid cards) instead of -t -1")
    ap.add_argument("--rebuild", action="store_true", help="rerun text2workspace and the fit")
    ap.add_argument("--refit", action="store_true", help="rerun the fit")
    ap.add_argument("--extra", default="", help="extra combine options, appended verbatim")
    ap.add_argument("--fit", default=None, help="fit result to read (default fit_s, else fit_mdf)")
    ap.add_argument("--poi", default="r")
    ap.add_argument("--constr", type=float, default=0.9,
                    help="constraint below this counts as constrained (default 0.9)")
    ap.add_argument("--pull", type=float, default=0.1,
                    help="|pull| above this counts as pulled (default 0.1)")
    ap.add_argument("--top", type=int, default=25, help="rows per table")
    ap.add_argument("--flag", action="append", default=[],
                    help="regex of nuisances to mark with * (repeatable)")
    ap.add_argument("--exclude", action="append", default=[],
                    help="regex of parameters to skip (repeatable)")
    ap.add_argument("--free", action="append", default=[],
                    help="regex of parameters to treat as unconstrained (repeatable)")
    ap.add_argument("--keep-mcstat", action="store_true",
                    help="include the autoMCStats prop_bin parameters")
    ap.add_argument("--csv", default=None,
                    help="write every nuisance here (same columns as the rabbit scan)")
    args = ap.parse_args()

    fd, log = produce_fit(args)
    R = load(fd, args.fit)
    ip, rows = analyse(R, args)
    print(f"\nfit result: {fd}")
    report(R, ip, rows, args, log)

    if args.csv:
        label = os.path.basename(os.path.dirname(fd))
        with open(args.csv, "w") as fh:
            fh.write("case,nuisance,group,value,sigma,pull,constraint,info,impact,corr\n")
            for r in rows:
                fh.write(f"{label},{r['name']},{r['group']},{r['val']:.6g},"
                         f"{r['sig']:.6g},{r['pull']:.6g},{r['c']:.6g},"
                         f"{r['info']:.6g},{r['impact']:.6g},{r['corr']:.6g}\n")
        print(f"\nwrote {args.csv}")


if __name__ == "__main__":
    main()
