#!/usr/bin/env python3
"""Dataset keys for <config> / year <Y> that lack an output_<key>.coffea in <outdir>.

Own copy under a distinct name: the shared v30_missing.py was renamed to
v31_recoil_missing.py by another workflow, and resume must not depend on a file
another agent is renaming.

Usage: datamc2023_missing.py <config.py> <outdir> <year> [--count]
"""
import json, re, sys, os

cfg_path, outdir, year = sys.argv[1], sys.argv[2], sys.argv[3]
cfg = open(cfg_path).read()
blk = cfg[cfg.index('"filter"'):]
# NB: match EVERY quoted name, not one per line -- the config puts the four
# data streams on a single line ("EGamma0", "EGamma1", "Muon0", "Muon1"),
# and a per-line regex silently kept only the first, dropping 3 data streams.
samples = set(re.findall(r'"([^"]+)"', blk[:blk.index(']')]))
active = [l.split('datasets/')[1].split('"')[0]
          for l in cfg.splitlines()
          if 'f"{localdir}/datasets/' in l and not l.strip().startswith('#')]

expected = []
for j in active:
    p = os.path.join('datasets', j)
    try: d = json.load(open(p))
    except Exception: continue
    for k, v in d.items():
        m = v.get('metadata', {})
        if m.get('year') == year and m.get('sample') in samples:
            expected.append(k)
expected = sorted(set(expected))
missing = [k for k in expected
           if not os.path.exists(os.path.join(outdir, f"output_{k}.coffea"))]
if len(sys.argv) > 4 and sys.argv[4] == '--count':
    print(f"{len(expected) - len(missing)}/{len(expected)}")
else:
    print(",".join(missing))
