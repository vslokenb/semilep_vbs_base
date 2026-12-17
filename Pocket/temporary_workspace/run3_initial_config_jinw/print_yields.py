#!/usr/bin/env python3
"""Print a yield table (sumw nominal) per process group and category from coffea files."""

import glob
import sys
from collections import defaultdict
from coffea.util import load

#INPUT_DIR = "/afs/cern.ch/work/j/jinw/public/semilep_vbs_base/Pocket/run3/output_VBS_save_v5"
INPUT_DIR = "/eos/user/j/jinw/VBS_forML/output_VBS_data2022postEE_deepmet_resolution_PTLLStitch_JetStitch_jet50_v1"
CATEGORIES = ["boosted_mu", "boosted_e", "resolved_mu", "resolved_e"]

# Ordered list of (group_label, match_prefix_list) — matched against process name prefix
GROUPS = [
    ("Signal",              ["ssWWunpolarized", "osWWunpolarized", "WZunpolarized"]),
    ("WJets",               ["WtoLNu"]),
    ("DY",                  ["DYto2L"]),
    ("TT",                  ["TTto2L2Nu", "TTtoLNu2Q"]),
    ("Single top",          ["TbarBQ", "TBbarQ", "TbarBtoLminusNuB", "TBbartoLplusNuBbar",
                             "TbarWplus", "TWminus"]),
    ("Diboson, Triboson",   ["WW_", "WZ_", "ZZ_", "ZZZ"]),
    ("VGamma, VBF",         ["WGtoLNuG", "ZGto2LG", "VBFtoLNu"]),
]


def get_group(process_name: str) -> str:
    for label, prefixes in GROUPS:
        for prefix in prefixes:
            if process_name.startswith(prefix):
                return label
    return "OTHER"


#OUTPUT_FILE = "/afs/cern.ch/work/j/jinw/public/semilep_vbs_base/Pocket/run3/output_VBS_save_v5/yields.txt"
OUTPUT_FILE = "/eos/user/j/jinw/VBS_forML/output_VBS_data2022postEE_deepmet_resolution_PTLLStitch_JetStitch_jet50_v1/yields.txt"

def main():
    files = sorted(glob.glob(f"{INPUT_DIR}/output_*.coffea"))
    if not files:
        raise FileNotFoundError(f"No coffea files found in {INPUT_DIR}")

    # yields[group][category] = summed nominal sumw
    yields = defaultdict(lambda: defaultdict(float))
    unmatched = set()

    for fpath in files:
        data = load(fpath)
        sumw = data["sumw"]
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

    # Determine ordered rows (groups in GROUPS order, then OTHER if present)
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
