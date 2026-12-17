#!/usr/bin/env python3
"""Cutflow + yield table for a 2023_preBPix output dir (per-dataset output_*.coffea or a merged file).

BLINDING: data are never printed in the signal regions (resolved_mu/e, boosted_mu/e) nor in
`baseline`; for those categories only MC is shown.

Prints, per dataset: raw events initial / after skim / after presel, sum_genweights
(sanity: skim-sum ~ O(1e6-1e13) depending on generator weights; 0 or NaN = broken), then
per category: weighted MC yield by sample group, data yield (CR only) and data/MC.

Usage (my-env python): check_yields.py <outdir | merged.coffea> [--csv out.csv]
"""
import glob, os, sys
from collections import defaultdict
from coffea.util import load
from coffea import processor

BLINDED = {"resolved_mu", "resolved_e", "boosted_mu", "boosted_e", "baseline"}
DATA = ("Muon0", "Muon1", "EGamma0", "EGamma1")


def group(sample):
    if sample.startswith(DATA):
        return "DATA"
    for k, g in [("WtoLNu", "W+jets"), ("DYto2L", "DY"), ("TTto", "ttbar"), ("TW", "tW"), ("TbarW", "tW"),
                 ("TBbar", "single-t"), ("TbarB", "single-t"), ("WGto", "WGamma"), ("VBFto", "VBF-W"),
                 ("WWW", "VVV"), ("WWZ", "VVV"), ("WZZ", "VVV"), ("ZZZ", "VVV")]:
        if sample.startswith(k):
            return g
    return "other"


def nominal(x):
    if isinstance(x, dict):
        return nominal(x["nominal"]) if "nominal" in x else sum(nominal(v) for v in x.values())
    return float(x)


def main():
    src = sys.argv[1]
    files = [src] if src.endswith(".coffea") else sorted(f for f in glob.glob(f"{src}/output_*.coffea")
                                                           if "merged" not in os.path.basename(f))
    if not files:
        print(f"no outputs in {src}"); return 1
    o = load(files[0]) if len(files) == 1 else processor.accumulate([load(f) for f in files])
    cf = o["cutflow"]
    print(f"== {len(files)} file(s) from {src}")
    print(f"{'dataset':70s} {'initial':>11s} {'skim':>10s} {'presel':>10s} {'sum_genweights':>15s}")
    for ds in sorted(cf["initial"]):
        pre = cf.get("presel", {}).get(ds, 0)
        print(f"{ds[:70]:70s} {cf['initial'][ds]:11d} {cf['skim'].get(ds, 0):10d} {int(nominal(pre)):10d} "
              f"{o.get('sum_genweights', {}).get(ds, float('nan')):15.4g}")

    sumw = o["sumw"]
    rows = []
    print("\n== weighted yields per category (data hidden in blinded categories)")
    for cat in sumw:
        g = defaultdict(float)
        for ds, by_sample in sumw[cat].items():
            for sample, val in by_sample.items():
                g[group(sample)] += nominal(val)
        mc = sum(v for k, v in g.items() if k != "DATA")
        line = f"{cat:20s} MC={mc:12.1f}  " + "  ".join(f"{k}={v:.1f}" for k, v in sorted(g.items()) if k != "DATA")
        if cat in BLINDED:
            line += "   [data blinded]"
            rows.append((cat, mc, None))
        else:
            d = g.get("DATA", 0.0)
            line += f"   DATA={d:.0f}  data/MC={d / mc if mc else float('nan'):.3f}"
            rows.append((cat, mc, d))
        print(line)
    if "--csv" in sys.argv:
        with open(sys.argv[sys.argv.index("--csv") + 1], "w") as f:
            f.write("category,mc,data\n")
            for c, m, d in rows:
                f.write(f"{c},{m},{'' if d is None else d}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
