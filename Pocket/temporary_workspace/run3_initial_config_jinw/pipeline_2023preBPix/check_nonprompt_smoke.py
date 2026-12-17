#!/usr/bin/env python3
"""Read the config_nonprompt_2023_preBPix smoke output (UNSKIMMED input + lnujj-skim diagnostic).

Per dataset and FR category: raw events N(cat), N(cat_inskim) and the kept fraction, and the same with
weights (sumw). kept ~ 1 everywhere -> the skimmed input contains the FR region and can replace the
unskimmed input. Also: corrected vs uncorrected DeepMET (mean, fraction below 30 GeV) in baseline, to show
the DeepMET corrections are active, and the loose / tight lepton yields per category (FR numerator /
denominator content).

Usage (my-env python): check_nonprompt_smoke.py <outdir>
"""
import glob, os, sys
import numpy as np
from coffea.util import load
from coffea import processor


def nominal(x):
    if isinstance(x, dict):
        return nominal(x["nominal"]) if "nominal" in x else sum(nominal(v) for v in x.values())
    return float(x)


def main():
    d = sys.argv[1]
    fs = sorted(f for f in glob.glob(f"{d}/output_*.coffea") if "merged" not in f and "output_all" not in f)
    if not fs:
        print("no outputs"); return 1
    o = processor.accumulate([load(f) for f in fs])
    cf, sw = o["cutflow"], o["sumw"]
    cats = [c for c in cf if c not in ("initial", "skim", "presel") and not c.endswith("_inskim")]
    print(f"== {len(fs)} outputs in {d}")
    print(f"{'dataset':42s} {'initial':>9s} {'skim':>9s}")
    for ds in sorted(cf["initial"]):
        print(f"{ds[:42]:42s} {cf['initial'][ds]:9d} {cf['skim'][ds]:9d}")
    print("\n== fraction of each category kept by the lnujj skim (raw events | weighted)")
    print(f"{'category':40s} {'dataset':34s} {'N':>8s} {'N_inskim':>9s} {'kept':>7s} {'kept_w':>7s}")
    worst = 1.0
    for c in cats:
        ci = f"{c}_inskim"
        if ci not in cf:
            continue
        for ds in sorted(cf[c]):
            n = nominal(cf[c][ds]); ni = nominal(cf[ci].get(ds, 0))
            w = nominal(sw[c].get(ds, 0)) if c in sw else float("nan")
            wi = nominal(sw[ci].get(ds, 0)) if ci in sw else float("nan")
            k = ni / n if n else float("nan"); kw = wi / w if w else float("nan")
            if c != "baseline" and n >= 20:
                worst = min(worst, k)
            print(f"{c[:40]:40s} {ds[:34]:34s} {int(n):8d} {int(ni):9d} {k:7.4f} {kw:7.4f}")
    print(f"\n   lowest kept fraction over FR categories with N>=20: {worst:.4f}")

    print("\n== DeepMET correction active? (baseline, per dataset)")
    v = o["variables"]
    for ds_sample in [(s, ds) for s in v["deepmet_resolution_tune_corr"] for ds in v["deepmet_resolution_tune_corr"][s]]:
        s, ds = ds_sample
        out = []
        for name in ("deepmet_resolution_tune_raw", "deepmet_resolution_tune_corr"):
            h = v[name][s][ds]
            hb = h[{"cat": "baseline", "variation": "nominal"}] if "variation" in h.axes.name else h[{"cat": "baseline"}]
            vals, edges = hb.values(), hb.axes[0].edges
            cen = 0.5 * (edges[1:] + edges[:-1]); tot = vals.sum()
            mean = (vals * cen).sum() / tot if tot else float("nan")
            below = vals[edges[1:] <= 30].sum() / tot if tot else float("nan")
            out.append(f"{name.split('_')[-1]}: mean {mean:6.2f} GeV, <30 GeV {below:.3f}")
        print(f"  {ds[:40]:40s} " + " | ".join(out))

    print("\n== loose / tight lepton entries per FR category (sum over datasets, unweighted-ish: histogram sum)")
    for c in cats:
        row = []
        for name in ("muon_loose_pt", "muon_tight_pt", "electron_loose_pt", "electron_tight_pt"):
            tot = 0.0
            for s in v[name]:
                for ds, h in v[name][s].items():
                    sel = {"cat": c}
                    if "variation" in h.axes.name:
                        sel["variation"] = "nominal"
                    tot += h[sel].values().sum()
            row.append(f"{name.replace('_pt', '')}={tot:.1f}")
        print(f"  {c:40s} " + "  ".join(row))
    return 0


if __name__ == "__main__":
    sys.exit(main())
