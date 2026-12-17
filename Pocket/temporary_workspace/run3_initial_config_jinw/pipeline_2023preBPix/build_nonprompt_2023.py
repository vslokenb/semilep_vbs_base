#!/usr/bin/env python3
"""Nonprompt template for 2023 preBPix from the GROUPED inverted-lepton outputs.

Same arithmetic as compute_nonprompt_subtractMC.py (Jin): template = sum_samples factor(sample) x hist, with
factor = +1 for data, -1 for prompt MC (params/nonprompt_subtraction_factors_2023.yaml), over the nominal and the 8
fake-weight variations. Differences: reads files holding several datasets (planner groups), sums every dataset of
every file, propagates variances as factor^2 (hist arithmetic), and writes a PocketCoffea-style accumulator with one
MC-like sample "nonprompt" (dataset nonprompt_<year>) that can be merged into the main output for plots/yields.

Usage: build_nonprompt_2023.py factors.yaml out.coffea in_dir [in_dir ...]
"""
import glob, os, sys
import numpy as np
import yaml
import hist
from coffea.util import load, save

VARS = ["nominal",
        "electron_inverttight_to_fake_contaminationDown", "electron_inverttight_to_fake_contaminationUp",
        "muon_inverttight_to_fake_contaminationDown", "muon_inverttight_to_fake_contaminationUp",
        "electron_inverttight_to_fake_kinDown", "electron_inverttight_to_fake_kinUp",
        "muon_inverttight_to_fake_kinDown", "muon_inverttight_to_fake_kinUp"]

factors = yaml.safe_load(open(sys.argv[1]))["factors"]
out_file = sys.argv[2]
files = sorted(f for d in sys.argv[3:] for f in glob.glob(f"{d}/output_c01_*.coffea"))
print(f"{len(files)} input files")

template, sumw, year = {}, {}, None
n_ds = {+1: 0, -1: 0}
for fn in files:
    o = load(fn)
    for hname, by_sample in o["variables"].items():
        for sample, by_ds in by_sample.items():
            if sample not in factors:
                raise KeyError(f"{sample} ({fn}) has no subtraction factor")
            fac = float(factors[sample])
            for ds, h in by_ds.items():
                year = year or o["datasets_metadata"]["by_dataset"][ds]["year"]
                names = [a.name for a in h.axes]
                assert names[:2] == ["cat", "variation"], names
                cats = list(h.axes["cat"])
                have = set(h.axes["variation"])
                vi = [h.axes["variation"].index(v if v in have else "nominal") for v in VARS]
                view = h.view(flow=True)
                nc = len(cats)   # categorical axes carry an overflow bin in the flow view: drop it
                val = view["value"][:nc][:, vi, ...] * fac
                var = view["variance"][:nc][:, vi, ...] * fac * fac
                if hname not in template:
                    template[hname] = {"cats": cats, "axes": h.axes[2:], "value": np.zeros_like(val), "variance": np.zeros_like(var)}
                t = template[hname]
                ci = [t["cats"].index(c) for c in cats]
                t["value"][ci] += val
                t["variance"][ci] += var
            if hname == next(iter(o["variables"])):
                n_ds[int(np.sign(fac))] += len(by_ds)
    for cat, by_ds in o.get("sumw", {}).items():
        for ds, by_sample in by_ds.items():
            for sample, d in by_sample.items():
                sumw[cat] = sumw.get(cat, 0.0) + float(factors[sample]) * float(d.get("nominal", 0.0))
print(f"datasets: {n_ds[1]} data (+1), {n_ds[-1]} MC (-1); year {year}")

dsname = f"nonprompt_{year}"
variables = {}
for hname, t in template.items():
    h = hist.Hist(hist.axis.StrCategory(t["cats"], name="cat"), hist.axis.StrCategory(VARS, name="variation"),
                  *t["axes"], storage=hist.storage.Weight())
    v = h.view(flow=True)
    nc = len(t["cats"])
    v["value"][:nc, :len(VARS)] = t["value"]; v["variance"][:nc, :len(VARS)] = t["variance"]
    variables[hname] = {"nonprompt": {dsname: h}}

acc = {
    "variables": variables,
    "sumw": {c: {dsname: {"nonprompt": {"nominal": w}}} for c, w in sumw.items()},
    "sum_genweights": {dsname: 1.0},
    "datasets_metadata": {
        "by_datataking_period": {year: {"nonprompt": {dsname}}},
        "by_dataset": {dsname: {"sample": "nonprompt", "year": year, "isMC": "True", "xsec": "1.0",
                                "nevents": "0", "size": "0", "das_names": "none"}},
    },
}
save(acc, out_file)
print(f"saved {out_file}")
for c in sorted(sumw):
    if c.endswith(("WCR", "TTCR")):
        print(f"  nonprompt sumw {c:18s} {sumw[c]:10.1f}")
