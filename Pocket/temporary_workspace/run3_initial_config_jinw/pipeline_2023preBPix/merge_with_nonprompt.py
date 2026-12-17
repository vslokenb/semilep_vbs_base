#!/usr/bin/env python3
"""Merge the nonprompt template into a main output so make-plots can stack it.

hist.Stack needs identical axes, but the main MC histograms carry the full systematic list (JES, JER, SFs, ...)
and the template only nominal + fake-weight variations. Every MC histogram (template included) is rebuilt on the
UNION of variations of its variable; a variation a sample does not have is filled with that sample's nominal
(= no shift from it, the usual convention). Data histograms are left untouched.

Usage: merge_with_nonprompt.py main_output_all.coffea nonp.coffea out.coffea
"""
import sys
import hist
from coffea.util import load, save

main, nonp, out = sys.argv[1:4]
m, n = load(main), load(nonp)
DATA = ("Muon", "EGamma", "SingleMuon", "SingleElectron")


def rebuild(h, variations):
    have = list(h.axes["variation"])
    new = hist.Hist(h.axes["cat"], hist.axis.StrCategory(variations, name="variation"), *h.axes[2:],
                    storage=hist.storage.Weight())
    src, dst = h.view(flow=True), new.view(flow=True)
    for j, v in enumerate(variations):
        i = h.axes["variation"].index(v if v in have else "nominal")
        dst[:, j, ...] = src[:, i, ...]
    return new


for hname, by_sample in n["variables"].items():
    if hname not in m["variables"]:
        continue
    m["variables"][hname].update(by_sample)
    mc = {s: d for s, d in m["variables"][hname].items() if not s.startswith(DATA)}
    union = ["nominal"] + sorted({v for d in mc.values() for h in d.values() for v in h.axes["variation"]} - {"nominal"})
    for s, d in mc.items():
        for ds, h in d.items():
            if list(h.axes["variation"]) != union:
                d[ds] = rebuild(h, union)

for k in ("sumw", "sumw2"):
    for c, v in n.get(k, {}).items():
        m.setdefault(k, {}).setdefault(c, {}).update(v)
m["sum_genweights"].update(n["sum_genweights"])
for k in ("by_datataking_period", "by_dataset"):
    for key, v in n["datasets_metadata"][k].items():
        if k == "by_datataking_period":
            m["datasets_metadata"][k].setdefault(key, {}).update(v)
        else:
            m["datasets_metadata"][k][key] = v
save(m, out)
print("saved", out)
