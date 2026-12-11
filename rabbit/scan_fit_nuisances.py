#!/usr/bin/env python3
"""
scan_fit_nuisances.py -- which nuisances does a rabbit fit move?

Reads rabbit_fit.py's fitresults.hdf5 and, for every nuisance:
  pull        (theta_hat - theta_prefit) / sigma_prefit
  constraint  sigma_postfit / sigma_prefit          (< 1: the data constrain it)
  impact      cov(POI, theta) / sigma_theta          (Hessian impact on the POI)
  info        1/constraint^2 - 1                     (data information on it,
                                                      in prefit units)
On an Asimov fit (-t -1) every pull is 0 by construction (a non-zero one
means the fit did not return to the generating point); the information is
in the constraints and impacts.

The group summary (AK4/AK8 JES, JER, parton shower, scales, lumi, ...) gives
each group's share of the total info and of the quadrature-summed impact:
that is where the constraint, and the POI uncertainty, come from.

Several files = several cases, printed side by side.

Run in the rabbit env (h5py, wums):
  python3 scan_fit_nuisances.py results/shared_r/fitresults.hdf5
  python3 scan_fit_nuisances.py comb=results/a/fitresults.hdf5 mu=results/b/fitresults.hdf5
  python3 scan_fit_nuisances.py ... --flag '^AK4PFchs_JER$' --csv nuis.csv
"""
import argparse
import re
import sys

import numpy as np

# first match wins; free parameters (prefit sigma 0, e.g. rateParams) are
# grouped separately before these are tried
GROUPS = [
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
# reading

def _hist(res, name):
    if name not in res:
        return None
    h = res[name]
    return h.get() if hasattr(h, "get") else h


def _names(h):
    return [n.decode() if isinstance(n, bytes) else str(n) for n in h.axes[0]]


def load(path, result):
    import h5py
    from wums import ioutils

    with h5py.File(path, "r") as f:
        keys = sorted(k for k in f.keys() if k.startswith("results"))
        if not keys:
            sys.exit(f"ERROR: no results* group in {path}; keys: {sorted(f.keys())}")
        if result is not None:
            key = "results" if result in ("", "data") else f"results_{result}"
            if key not in keys:
                sys.exit(f"ERROR: {key} not in {path}; available: {keys}")
        elif len(keys) == 1:
            key = keys[0]
        else:
            key = "results" if "results" in keys else keys[0]
            print(f"[{path}] several results groups {keys}; using {key} "
                  f"(choose with --result)")
        res = ioutils.pickle_load_h5py(f[key])
        # every proxy is resolved while the file is open
        hp = _hist(res, "parms")
        if hp is None:
            sys.exit(f"ERROR: {path}:{key} has no 'parms'; keys: {sorted(res.keys())}")
        names = _names(hp)
        val = np.asarray(hp.values(), dtype=float)
        var = np.asarray(hp.variances(), dtype=float)
        pre = _hist(res, "parms_prefit")
        if pre is not None:
            pidx = {n: i for i, n in enumerate(_names(pre))}
            pv, pvar = np.asarray(pre.values(), float), np.asarray(pre.variances(), float)
            idx = [pidx.get(n) for n in names]
            pre_val = np.array([pv[i] if i is not None else 0.0 for i in idx])
            pre_sig = np.sqrt([pvar[i] if i is not None else 1.0 for i in idx])
        else:
            print(f"[{path}] no parms_prefit stored: assuming every parameter is "
                  f"0 +- 1 prefit (POIs and rateParams will look odd)")
            pre_val, pre_sig = np.zeros(len(names)), np.ones(len(names))
        hc = _hist(res, "cov")
        cov = np.asarray(hc.values(), dtype=float) if hc is not None else None
        edm = None
        for k in ("edmval", "edm"):
            if k in res:
                try:
                    edm = float(np.asarray(_hist(res, k)).ravel()[0])
                except Exception:
                    pass
    return dict(key=key, names=names, val=val, sig=np.sqrt(np.maximum(var, 0)),
                pre_val=pre_val, pre_sig=pre_sig, cov=cov, edm=edm)


# ---------------------------------------------------------------------------
# analysis

def analyse(R, poi, args):
    names = R["names"]
    if poi not in names:
        print(f"[warn] POI {poi!r} not among the parameters; using {names[0]!r} "
              f"(set --poi)")
        poi = names[0]
    ip = names.index(poi)
    rows = []
    for i, n in enumerate(names):
        if i == ip or any(re.search(p, n) for p in args.exclude):
            continue
        free = R["pre_sig"][i] <= 0
        c = R["sig"][i] / R["pre_sig"][i] if not free else np.nan
        pull = (R["val"][i] - R["pre_val"][i]) / R["pre_sig"][i] if not free else np.nan
        imp = corr = np.nan
        if R["cov"] is not None and R["sig"][i] > 0:
            imp = R["cov"][ip, i] / R["sig"][i]
            corr = R["cov"][ip, i] / (R["sig"][i] * R["sig"][ip]) if R["sig"][ip] > 0 else np.nan
        rows.append(dict(
            name=n, group=group_of(n, free), free=free, val=R["val"][i],
            sig=R["sig"][i], pull=pull, c=c,
            info=(1.0 / c ** 2 - 1.0) if (not free and c > 0) else np.nan,
            impact=imp, corr=corr,
            flag=any(re.search(p, n) for p in args.flag)))
    return poi, ip, rows


def fmt(x, f="{:7.3f}"):
    return " " * len(f.format(0.0)) if x is None or not np.isfinite(x) else f.format(x)


def print_case(label, R, poi, ip, rows, args):
    print("=" * 100)
    print(f"{label}   [{R['key']}]")
    rv, rs = R["val"][ip], R["sig"][ip]
    print(f"  {poi} = {rv:.4f} +- {rs:.4f}  (Hessian; if the fit ran without "
          f"--allowNegativeParam this is sqrt({poi}))")
    if R["edm"] is not None:
        print(f"  edm = {R['edm']:.3g}")
    con = [r for r in rows if not r["free"]]
    maxpull = max((abs(r["pull"]) for r in con), default=0.0)
    if R["key"].endswith("asimov") and maxpull > 0.05:
        print(f"  [WARN] Asimov fit with |pull| up to {maxpull:.3f}: it should be 0 -- "
              f"the minimizer did not return to the generating point")

    # ---- group summary
    tot_info = np.nansum([r["info"] for r in con])
    tot_imp2 = np.nansum([r["impact"] ** 2 for r in rows])
    groups = {}
    for r in rows:
        groups.setdefault(r["group"], []).append(r)
    print(f"\n  {'group':22s} {'n':>4s} {'constr':>6s} {'pulled':>6s} "
          f"{'min c':>7s} {'info':>8s} {'%info':>6s} {'impact':>7s} {'%imp2':>6s}  most constrained")
    order = sorted(groups.items(),
                   key=lambda kv: -np.nansum([r["info"] for r in kv[1]]))
    for g, rs in order:
        cs = [r for r in rs if not r["free"]]
        info = np.nansum([r["info"] for r in cs])
        imp2 = np.nansum([r["impact"] ** 2 for r in rs])
        ncon = sum(r["c"] < args.constr for r in cs)
        npul = sum(abs(r["pull"]) > args.pull for r in cs)
        best = min(cs, key=lambda r: r["c"]) if cs else None
        print(f"  {g:22s} {len(rs):4d} {ncon:6d} {npul:6d} "
              f"{fmt(best['c'] if best else None)} {info:8.2f} "
              f"{100 * info / tot_info if tot_info > 0 else 0:6.1f} "
              f"{np.sqrt(imp2):7.4f} {100 * imp2 / tot_imp2 if tot_imp2 > 0 else 0:6.1f}"
              f"  {best['name'] if best else ''}")
    print(f"  {'TOTAL':22s} {len(rows):4d} {'':6s} {'':6s} {'':7s} {tot_info:8.2f} "
          f"{'':6s} {np.sqrt(tot_imp2):7.4f}")

    # ---- per-nuisance tables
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
    table(f"largest impact on {poi}",
          [r for r in rows if np.isfinite(r["impact"])], lambda r: -abs(r["impact"]))
    free = [r for r in rows if r["free"]]
    if free:
        print(f"\n  free parameters: " + ", ".join(
            f"{r['name']}={r['val']:.3f}+-{r['sig']:.3f}" for r in free))
    flagged = [r for r in rows if r["flag"]]
    if flagged:
        table("flagged (--flag)", flagged, lambda r: r["c"] if np.isfinite(r["c"]) else 9)


def print_comparison(cases, args):
    labels = [c[0] for c in cases]
    by = [{r["name"]: r for r in c[3]} for c in cases]
    names = set().union(*[set(b) for b in by])

    def moving(n):
        return any(n in b and not b[n]["free"] and
                   (b[n]["c"] < args.constr or abs(b[n]["pull"]) > args.pull)
                   for b in by)

    def minc(n):
        return min((b[n]["c"] for b in by if n in b and np.isfinite(b[n]["c"])),
                   default=9)

    sel = sorted([n for n in names if moving(n)], key=minc)[: args.top]
    print("=" * 100)
    print("side by side: constraint (pull) per case, nuisances constrained or pulled in any case")
    w = max(14, max(len(l) for l in labels))
    print(f"    {'nuisance':50s} " + " ".join(f"{l:>{w}s}" for l in labels))
    for n in sel:
        cells = []
        for b in by:
            r = b.get(n)
            cells.append(f"{'-':>{w}s}" if r is None else
                         f"{r['c']:.3f} ({r['pull']:+.2f})".rjust(w))
        flag = any(b[n]["flag"] for b in by if n in b)
        print(f"  {'*' if flag else ' '} {n:50s} " + " ".join(cells))

    print("\n  group share of the info (%) per case")
    gnames = sorted({r["group"] for c in cases for r in c[3]})
    print(f"    {'group':22s} " + " ".join(f"{l:>{w}s}" for l in labels))
    for g in gnames:
        cells = []
        for c in cases:
            con = [r for r in c[3] if not r["free"]]
            tot = np.nansum([r["info"] for r in con])
            gi = np.nansum([r["info"] for r in con if r["group"] == g])
            cells.append(f"{100 * gi / tot if tot > 0 else 0:{w}.1f}")
        print(f"    {g:22s} " + " ".join(cells))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", metavar="[LABEL=]fitresults.hdf5")
    ap.add_argument("--result", default=None,
                    help="results group: 'asimov' -> results_asimov, 'data' -> results "
                         "(default: the only one present)")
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
    ap.add_argument("--csv", default=None, help="write every nuisance of every case here")
    args = ap.parse_args()

    cases = []
    for tok in args.files:
        label, sep, path = tok.partition("=")
        if not sep:
            label, path = tok, tok
        R = load(path, args.result)
        poi, ip, rows = analyse(R, args.poi, args)
        print_case(label, R, poi, ip, rows, args)
        cases.append((label, R, poi, rows))
    if len(cases) > 1:
        print_comparison(cases, args)

    if args.csv:
        with open(args.csv, "w") as fh:
            fh.write("case,nuisance,group,value,sigma,pull,constraint,info,impact,corr\n")
            for label, _, _, rows in cases:
                for r in rows:
                    fh.write(f"{label},{r['name']},{r['group']},{r['val']:.6g},"
                             f"{r['sig']:.6g},{r['pull']:.6g},{r['c']:.6g},"
                             f"{r['info']:.6g},{r['impact']:.6g},{r['corr']:.6g}\n")
        print(f"\nwrote {args.csv}")


if __name__ == "__main__":
    main()
