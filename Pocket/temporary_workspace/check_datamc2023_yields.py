#!/usr/bin/env python
"""Yield / normalization check for the 2023 data-MC outputs.

Reports, per dataset: raw baseline events, sum_genweights used as the
normalization denominator, and the weighted baseline yield.  The denominator
must be the parent sum of *signs* (~1e8), not the full-magnitude genWeight sum
(~1e13): workflow_run3_2023.py:39 replaces genWeight with np.sign(genWeight),
so a full-magnitude denominator under-normalizes MC by mean|genWeight| (~2.6e5).
"""
import sys, glob, os
from coffea.util import load

d = sys.argv[1]
cat = sys.argv[2] if len(sys.argv) > 2 else "baseline"
rows, tot_mc, tot_data = [], 0.0, 0.0
for f in sorted(glob.glob(os.path.join(d, "output_*.coffea"))):
    o = load(f)
    ds = os.path.basename(f)[len("output_"):-len(".coffea")]
    raw = o["cutflow"].get(cat, {}).get(ds, {})
    # cutflow[cat][dataset][sample][variation]
    def leaf(x):
        while isinstance(x, dict):
            x = next(iter(x.values()))
        return x
    nraw = leaf(raw) if raw else 0
    sw = o["sumw"].get(cat, {}).get(ds, {})
    y = leaf(sw) if sw else 0.0
    sgw = o.get("sum_genweights", {}).get(ds)
    isdata = sgw is None
    rows.append((ds, nraw, sgw, y, isdata))
    if isdata: tot_data += y
    else:      tot_mc += y

print(f"\n=== {d}  category={cat} ===")
print(f"{'dataset':<68}{'raw':>12}{'sum_genw':>14}{'weighted':>16}")
for ds, nraw, sgw, y, isdata in sorted(rows, key=lambda r: -r[3]):
    s = "data" if isdata else f"{sgw:.4g}"
    print(f"{ds:<68}{nraw:>12}{s:>14}{y:>16.1f}")
print(f"\n  datasets      = {len(rows)}  (data: {sum(r[4] for r in rows)})")
print(f"  TOTAL data    = {tot_data:,.1f}")
print(f"  TOTAL MC      = {tot_mc:,.1f}")
if tot_mc: print(f"  data/MC       = {tot_data/tot_mc:.3f}")
