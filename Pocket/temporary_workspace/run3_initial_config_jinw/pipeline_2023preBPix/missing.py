#!/usr/bin/env python3
"""Dataset keys of a 2023_preBPix stage that lack output_<key>.coffea in <outdir>.

The expected keys come from the subset jsons the configs themselves write when they load
(datasets/subsets/), so this follows the config's sample lists without re-parsing them.
Prints a csv of missing keys, "__ALL__" if the subset jsons do not exist yet (first pass),
or with --count "done/expected".

Usage: missing.py <main|stitch|metxy|metrecoil|nonprompt> <outdir> [--count] [--data|--mc]
"""
import glob, json, os, sys

J = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
YEAR = os.environ.get("MISSING_YEAR", "2023_preBPix")   # 2026-12-16: env override for postBPix
stage, outdir = sys.argv[1], sys.argv[2]
count = "--count" in sys.argv
if stage == "nonprompt":  # config_nonprompt_2023_preBPix.py: datasets/subsets/nonprompt_<sample>_2023_preBPix_<unskim|skim>.json
    subsets = sorted(glob.glob(f"{J}/datasets/subsets/nonprompt_*_{YEAR}_*.json"))
elif stage in ("main", "stitch"):
    subsets = [f"{J}/datasets/subsets/skimmed_{YEAR}_{stage}.json"]
else:  # METcorr configs: datasets/subsets/<sample>_2023_erasC[_maxNfiles].json
    subsets = sorted(glob.glob(f"{J}/datasets/subsets/*_2023_erasC*.json"))
subsets = [s for s in subsets if os.path.exists(s)]
if not subsets:
    print("0/?" if count else "__ALL__")
    sys.exit(0)
expected = []
for s in subsets:
    for k, v in json.load(open(s)).items():
        if v["metadata"].get("year") == YEAR:
            expected.append(k)
expected = sorted(set(expected))
_isdata = lambda k: k.startswith(("Muon", "EGamma", "SingleMuon"))
if "--data" in sys.argv:
    expected = [k for k in expected if _isdata(k)]
elif "--mc" in sys.argv:
    expected = [k for k in expected if not _isdata(k)]
outdir = outdir if os.path.isabs(outdir) else os.path.join(J, outdir)
missing = [k for k in expected if not os.path.exists(os.path.join(outdir, f"output_{k}.coffea"))]
print(f"{len(expected) - len(missing)}/{len(expected)}" if count else ",".join(missing))
