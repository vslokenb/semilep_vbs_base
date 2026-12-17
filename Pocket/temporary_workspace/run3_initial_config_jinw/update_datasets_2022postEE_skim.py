#!/usr/bin/env python3
"""Point the 2022 postEE entries of the per-sample production jsons (datasets/<sample>.json)
to the v2 re-skim (config_2022postEE_skim.py), after hadd.

Input: the skimmed dataset definition written by the skim / hadd step
(e.g. output_2022postEE_skim_v2/skimmed_dataset_definition_hadd.json).

For every 2022_postEE MC dataset in it, the entry <sample>_2022_postEE of datasets/<sample>.json
is replaced by: original metadata + isSkim "True", skim_efficiency, nevents = skimmed count,
nevents_unskimmed = pre-skim count, files = skimmed files. sum_genweights /
sum_signOf_genweights are NOT stored: PocketCoffea rebuilds the pre-skim sum of weights from
sum(skimRescaleGenWeight * genWeight) of the processed skim (as for the v1 2022 skim and
merge_skim_definitions.py). Without isSkim the MC is normalised to the skimmed sum of
weights (yields x 1/skim_efficiency) -- the v10 normalisation bug.

Data (Muon/EGamma eras E, F, G) is only switched with --include-data: datasets/{Muon,EGamma}.json
are also the input of the skim itself (the originals stay in a backup).

Every modified json is backed up first to datasets/backup_pre_skim2022v2/.

Usage:
  python3 update_datasets_2022postEE_skim.py output_2022postEE_skim_v2/skimmed_dataset_definition_hadd.json [--include-data] [--dry-run]
"""
import argparse
import json
import os
import shutil

YEAR = "2022_postEE"
DROP_KEYS = ("sum_genweights", "sum_signOf_genweights")

parser = argparse.ArgumentParser()
parser.add_argument("definition")
parser.add_argument("--include-data", action="store_true")
parser.add_argument("--dry-run", action="store_true")
args = parser.parse_args()

localdir = os.path.dirname(os.path.abspath(__file__))
backup = f"{localdir}/datasets/backup_pre_skim2022v2"
skim = json.load(open(args.definition))

updates = {}   # json path -> {dataset key: new entry}
for key, info in skim.items():
    md = info["metadata"]
    if md.get("year") != YEAR:
        continue
    is_mc = str(md.get("isMC")) == "True"
    if not is_mc and not args.include_data:
        continue
    if str(md.get("isSkim")) != "True" or "skim_efficiency" not in md:
        raise ValueError(f"{key}: no isSkim / skim_efficiency in the skim definition")
    path = f"{localdir}/datasets/{md['sample']}.json"
    if not os.path.exists(path):
        raise FileNotFoundError(f"{key}: {path}")
    current = json.load(open(path)).get(key)
    if current is None:
        raise KeyError(f"{key} not in {path}")
    old = current["metadata"]
    # pre-skim event count: from the current entry (unskimmed, or v1 skim with nevents_unskimmed)
    n_unskimmed = old.get("nevents_unskimmed", old["nevents"]) if str(old.get("isSkim")) == "True" \
        else old["nevents"]
    new_md = {k: v for k, v in old.items() if k not in DROP_KEYS}
    new_md.update({
        "isSkim": "True",
        "skim_efficiency": str(md["skim_efficiency"]),
        "nevents": str(md["nevents"]) if "nevents" in md else new_md["nevents"],
        "nevents_unskimmed": str(n_unskimmed),
        "skim_version": "2022postEE_v2 (mu pT > 26)",
    })
    if is_mc and str(new_md.get("xsec")) != str(md.get("xsec")):
        raise ValueError(f"{key}: xsec {md.get('xsec')} in the skim != {new_md.get('xsec')} in {path}")
    updates.setdefault(path, {})[key] = {"metadata": new_md, "files": info["files"]}

n_ds = sum(len(v) for v in updates.values())
print(f"{n_ds} datasets in {len(updates)} jsons" + (" (dry run)" if args.dry_run else ""))
for path, entries in sorted(updates.items()):
    for key, e in entries.items():
        m = e["metadata"]
        print(f"  {key}: {len(e['files'])} files, nevents {m['nevents']} / {m['nevents_unskimmed']}, "
              f"eff {float(m['skim_efficiency']):.4f}")
    if args.dry_run:
        continue
    os.makedirs(backup, exist_ok=True)
    dst = f"{backup}/{os.path.basename(path)}"
    if not os.path.exists(dst):          # keep the first (pre-update) version
        shutil.copy2(path, dst)
    content = json.load(open(path))
    content.update(entries)
    json.dump(content, open(path, "w"), indent=4)
if not args.dry_run:
    print(f"backups in {backup}")
