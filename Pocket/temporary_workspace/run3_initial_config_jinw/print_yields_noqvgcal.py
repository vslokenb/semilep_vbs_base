#!/usr/bin/env python3
"""Print a yield table (sumw_noqvgcal nominal) per process group and category from coffea files."""

import glob
import os
import sys
from collections import defaultdict
from coffea.util import load

INPUT_DIR = "/afs/cern.ch/work/j/jinw/public/semilep_vbs_base/Pocket/run3/output_VBS_data2022postEE_evaluateML_v2"
CATEGORIES = ["boosted_mu", "boosted_e", "resolved_mu", "resolved_e"]

SKIP_PREFIXES = ("output_EGamma", "output_Muon", "output_nonprompt")

GROUPS = [
    ("Signal",            ["ssWWunpolarized", "osWWunpolarized", "WZunpolarized"]),
    ("WJets",             ["WtoLNu"]),
    ("DY",                ["DYto2L"]),
    ("TT",                ["TTto2L2Nu", "TTtoLNu2Q"]),
    ("Single top",        ["TbarBQ", "TBbarQ", "TBbarto2Q", "TbarBtoLminusNuB",
                           "TBbartoLplusNuBbar", "TbarWplus", "TWminus"]),
    ("Diboson, Triboson", ["WW_", "WZ_", "ZZ_", "ZZZ", "WWW", "WWZ", "WZZ"]),
    ("VGamma, VBF",       ["WGtoLNuG", "ZGto2LG", "VBFtoLNu"]),
]


OUTPUT_FILE = "/afs/cern.ch/work/j/jinw/public/semilep_vbs_base/Pocket/run3/yields_noqvgcal.txt"


def get_group(process_name: str) -> str:
    for label, prefixes in GROUPS:
        for prefix in prefixes:
            if process_name.startswith(prefix):
                return label
    return "OTHER"


def main():
    files = sorted(glob.glob(f"{INPUT_DIR}/output_*.coffea"))
    files = [
        f for f in files
        if not f.endswith("_norm.coffea")
        and not any(os.path.basename(f).startswith(p) for p in SKIP_PREFIXES)
    ]
    if not files:
        raise FileNotFoundError(f"No coffea files found in {INPUT_DIR}")

    yields = defaultdict(lambda: defaultdict(float))
    unmatched = set()

    for fpath in files:
        data = load(fpath)
        sumw = data["sumw_noqvgcal"]
        for cat in CATEGORIES:
            if cat not in sumw:
                continue
            for dataset, processes in sumw[cat].items():
                for process, variations in processes.items():
                    val = variations.get("nominal", 0.0)
                    group = get_group(process)
                    if group == "OTHER":
                        unmatched.add(process)
                    yields[group][cat] += val

    if unmatched:
        print(f"WARNING: unmatched processes assigned to 'OTHER': {sorted(unmatched)}\n")

    ordered_groups = [label for label, _ in GROUPS]
    if "OTHER" in yields:
        ordered_groups.append("OTHER")

    col_w = 16
    label_w = 24

    header = f"{'Process':<{label_w}}" + "".join(f"{c:>{col_w}}" for c in CATEGORIES)
    sep = "-" * len(header)

    lines = [sep, header, sep]
    totals = defaultdict(float)
    prompt_bkg = defaultdict(float)
    for group in ordered_groups:
        if group not in yields:
            continue
        row = f"{group:<{label_w}}"
        for cat in CATEGORIES:
            val = yields[group][cat]
            totals[cat] += val
            if group != "Signal":
                prompt_bkg[cat] += val
            row += f"{val:>{col_w}.2f}"
        lines.append(row)

    lines.append(sep)
    lines.append(f"{'Prompt bkg':<{label_w}}" + "".join(f"{prompt_bkg[c]:>{col_w}.2f}" for c in CATEGORIES))
    lines.append(f"{'Total':<{label_w}}" + "".join(f"{totals[c]:>{col_w}.2f}" for c in CATEGORIES))
    lines.append(sep)

    output = "\n".join(lines) + "\n"
    print(output, end="")
    with open(OUTPUT_FILE, "w") as f:
        f.write(output)
    print(f"Saved to {OUTPUT_FILE}", file=sys.stderr)


if __name__ == "__main__":
    main()
