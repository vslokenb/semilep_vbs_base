#!/usr/bin/env python3
"""Merge skimmed dataset definitions from complementary skims (e.g. MET>30 and MET<30).

Each input skim keeps its own dataset entry (key suffixed per skim) with the same
"sample", so histograms are summed per sample. This is required for consistent MC
scaling: without sum_genweights in the metadata, PocketCoffea rebuilds the pre-skim
sum_genweights from sum(skimRescaleGenWeight * genWeight) per dataset, and each skim
alone already reconstructs the full pre-skim total. Putting both skims' files in one
dataset would double that total and halve the MC yields.

Usage:
  python3 merge_skim_definitions.py -o merged.json \
      skim_MET.json:_MET skim_invertMET.json:_invertMET
"""
import argparse
import json
import os

DROP_KEYS = ("sum_genweights", "sum_signOf_genweights")

parser = argparse.ArgumentParser()
parser.add_argument("inputs", nargs="+", help="path.json:suffix appended to every dataset key")
parser.add_argument("-o", "--output", help="single merged JSON")
parser.add_argument("--split-dir", help="directory for one JSON per sample")
args = parser.parse_args()
if not (args.output or args.split_dir):
    parser.error("give -o and/or --split-dir")

merged = {}
samples = {}
for item in args.inputs:
    path, suffix = item.rsplit(":", 1)
    with open(path) as f:
        definitions = json.load(f)
    for dataset, info in definitions.items():
        key = f"{dataset}{suffix}"
        if key in merged:
            raise ValueError(f"Duplicate dataset key {key}")
        meta = {k: v for k, v in info["metadata"].items() if k not in DROP_KEYS}
        merged[key] = {"metadata": meta, "files": info["files"]}
        samples.setdefault(dataset, []).append((path, meta["sample"], meta.get("xsec")))

# The same dataset in different skims must map to the same sample and cross section
for dataset, entries in samples.items():
    if len({(s, x) for _, s, x in entries}) > 1:
        raise ValueError(f"Inconsistent sample/xsec for {dataset}: {entries}")
    if len(entries) != len(args.inputs):
        present = {p for p, _, _ in entries}
        missing = [item.rsplit(":", 1)[0] for item in args.inputs if item.rsplit(":", 1)[0] not in present]
        print(f"WARNING: {dataset} is missing from: {missing}")

if args.split_dir:
    # One JSON per sample, like the files in datasets/ (e.g. Muon0.json holds all eras)
    os.makedirs(args.split_dir, exist_ok=True)
    by_sample = {}
    for key, info in merged.items():
        by_sample.setdefault(info["metadata"]["sample"], {})[key] = info
    for sample, definitions in by_sample.items():
        with open(os.path.join(args.split_dir, f"{sample}.json"), "w") as f:
            json.dump(definitions, f, indent=4)
    print(f"Wrote {len(by_sample)} sample JSONs to {args.split_dir}")

if args.output:
    with open(args.output, "w") as f:
        json.dump(merged, f, indent=4)
    print(f"Wrote {len(merged)} datasets ({sum(len(v['files']) for v in merged.values())} files) to {args.output}")
