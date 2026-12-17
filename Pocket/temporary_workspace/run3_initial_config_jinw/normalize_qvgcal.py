#!/usr/bin/env python3
"""
normalize_qvgcal.py — Apply QvG-calibration normalization to PocketCoffea output files.

For each input coffea file, compute a per-sample scale factor:

    scale_qvgcal = yield_presel / yield_presel_qvgcal

where:
    yield_presel        = sum over all categories of sumw_noqvgcal (MC yield before QvG SF)
    yield_presel_qvgcal = sum over all categories of sumw (MC yield with QvG SF applied)

For sf_qvg_* weight variations present in the variation axis, use:
    scale_qvgcal_var[variation] = yield_presel / yield_presel_qvgcal_var[variation]

For variables whose name contains "noqvgcal", no scaling is applied.

Output file: <input_path_without_.coffea>_norm.coffea

Usage:
    apptainer exec ... python3 normalize_qvgcal.py --input output_dir/*.coffea
    apptainer exec ... python3 normalize_qvgcal.py --input file1.coffea file2.coffea
"""

import argparse
import copy
import glob
import os
import sys

import numpy as np


def _get_baseline(sumw_dict, dataset=None, sample=None):
    """Read 'nominal' from the 'baseline' category only."""
    cat_data = sumw_dict.get("baseline", {})
    total = 0.0
    found = False
    for ds, ds_data in cat_data.items():
        if dataset is not None and ds != dataset:
            continue
        for smp, smp_data in ds_data.items():
            if sample is not None and smp != sample:
                continue
            if "nominal" in smp_data:
                total += smp_data["nominal"]
                found = True
    return total, found


def process_file(input_path):
    from coffea.util import load, save

    output_path = input_path.replace(".coffea", "") + "_norm.coffea"

    print(f"  Loading {os.path.basename(input_path)} ...", flush=True)
    acc = load(input_path)

    sumw_noqvgcal = acc.get("sumw_noqvgcal", {})
    sumw          = acc.get("sumw", {})
    sumw_qvg_var  = acc.get("sumw_qvg_variations", {})
    variables     = acc.get("variables", {})

    if not sumw_noqvgcal:
        print("  [WARN] sumw_noqvgcal is empty — skipping.", flush=True)
        return

    # ── collect (dataset, sample) pairs ──────────────────────────────────
    ds_smp_pairs = set()
    for cat_data in sumw_noqvgcal.values():
        for ds, ds_data in cat_data.items():
            for smp in ds_data:
                ds_smp_pairs.add((ds, smp))

    if not ds_smp_pairs:
        print("  [WARN] No (dataset, sample) pairs found — skipping.", flush=True)
        return

    # ── compute scale factors per (dataset, sample) ───────────────────────
    # Typical case: one file = one dataset = one sample.
    scale_qvgcal     = {}   # (ds, smp) → float
    scale_qvgcal_var = {}   # variation_name → (ds, smp) → float

    # Initialise var dict from the modifiers present in sumw_qvg_variations
    for mod in sumw_qvg_var:
        scale_qvgcal_var[mod] = {}

    for ds, smp in ds_smp_pairs:
        y_pre, found_pre = _get_baseline(sumw_noqvgcal, ds, smp)
        y_cal, found_cal = _get_baseline(sumw, ds, smp)

        if not found_pre or not found_cal:
            print(f"  [WARN] Missing yields for {ds}/{smp} — skipping this pair.",
                  flush=True)
            continue
        if y_cal == 0.0:
            print(f"  [WARN] yield_presel_qvgcal=0 for {ds}/{smp} — skipping.",
                  flush=True)
            continue

        scale_qvgcal[(ds, smp)] = y_pre / y_cal
        print(f"  {smp}: scale_qvgcal = {y_pre:.6g} / {y_cal:.6g} = "
              f"{y_pre / y_cal:.6f}", flush=True)

        for mod, mod_data in sumw_qvg_var.items():
            y_var, found_var = _get_baseline(mod_data, ds, smp)
            if not found_var or y_var == 0.0:
                # Variation absent or zero — fall back to central scale
                scale_qvgcal_var[mod][(ds, smp)] = scale_qvgcal[(ds, smp)]
            else:
                scale_qvgcal_var[mod][(ds, smp)] = y_pre / y_var

    if not scale_qvgcal:
        print("  [WARN] No valid scale factors computed — skipping file.", flush=True)
        return

    # ── theory (scale/PDF/PS) normalization scale factors ─────────────────
    # scale_theory[mod][(ds, smp)] = yield_presel_qvgcal / yield_presel_scale[mod]
    # i.e. how much each theory variation deviates from the nominal QvG-calibrated yield.
    sumw_scale_var = acc.get("sumw_scale_variations", {})
    scale_theory   = {}   # variation_name → (ds, smp) → float

    for mod, mod_data in sumw_scale_var.items():
        scale_theory[mod] = {}
        for ds, smp in ds_smp_pairs:
            if (ds, smp) not in scale_qvgcal:
                continue
            y_var, found_var = _get_baseline(mod_data, ds, smp)
            if not found_var or y_var == 0.0:
                # Variation absent or zero — no rescaling for this modifier
                continue
            y_pre = _get_baseline(sumw_noqvgcal, ds, smp)[0]
            scale_theory[mod][(ds, smp)] = y_pre / y_var

    # ── scale histograms ─────────────────────────────────────────────────
    # Structure: variables[var_name][sample][dataset] → hist.Hist
    # Axes: ('cat', 'variation', <physics_quantity>)
    # For each variation bin:
    #   - if variation matches a key in sumw_qvg_variations → use scale_qvgcal_var[variation]
    #   - if variation matches a key in sumw_scale_variations → use scale_theory[variation]
    #   - else → use scale_qvgcal
    # For variables containing "noqvgcal" in the name → no scaling.

    new_variables = {}
    n_scaled = 0
    n_skipped = 0

    for var_name, var_dict in variables.items():
        # Skip noqvgcal variables
        if "noqvgcal" in var_name:
            #new_variables[var_name] = var_dict
            n_skipped += 1
            continue

        new_var_dict = copy.copy(var_dict)  # shallow copy of defaultdict

        for smp, smp_data in var_dict.items():
            new_smp_data = {}
            for ds, h in smp_data.items():
                ds_smp = (ds, smp)
                if ds_smp not in scale_qvgcal:
                    new_smp_data[ds] = h
                    continue

                h_new = h.copy()
                view = h_new.view(flow=True)

                # Locate 'variation' axis index
                ax_names = [ax.name for ax in h_new.axes]
                if "variation" not in ax_names:
                    # No variation axis — apply central scale uniformly
                    view *= scale_qvgcal[ds_smp]
                    new_smp_data[ds] = h_new
                    continue

                var_ax_idx  = ax_names.index("variation")
                var_bins    = list(h_new.axes["variation"])
                # For StrCategory axes boost-histogram adds only 1 flow bin (overflow),
                # so the view dimension is len(bins)+1, not len(bins)+2.
                n_var_view = view.shape[var_ax_idx]

                # Build a 1-D scale array matching the actual view dimension.
                # Actual bins occupy indices 0..n_var-1; index n_var_view-1 is the flow.
                scales = np.ones(n_var_view, dtype=np.float64)

                for i, vbin in enumerate(var_bins):
                    if vbin in scale_qvgcal_var and ds_smp in scale_qvgcal_var[vbin]:
                        scales[i] = scale_qvgcal_var[vbin][ds_smp]
                    elif vbin in scale_theory and ds_smp in scale_theory[vbin]:
                        scales[i] = scale_theory[vbin][ds_smp]
                    else:
                        scales[i] = scale_qvgcal[ds_smp]
                # scales[-1] stays 1.0 (flow/overflow bin, not used)

                # Reshape for broadcasting along the variation axis.
                # view.shape = (n_cat+1, n_var+1, n_bins+2)  [StrCategory adds +1, Regular +2]
                shape = [1] * len(h_new.axes)
                shape[var_ax_idx] = n_var_view
                view *= scales.reshape(shape)

                new_smp_data[ds] = h_new

            # Rebuild the inner dict (keep defaultdict type)
            new_var_dict[smp] = new_smp_data

        new_variables[var_name] = new_var_dict
        n_scaled += 1

    print(f"  Scaled {n_scaled} variables, skipped {n_skipped} noqvgcal variables.",
          flush=True)

    # ── write output ──────────────────────────────────────────────────────
    out = copy.copy(acc)          # shallow copy; replace variables
    out["variables"] = new_variables

    save(out, output_path)
    print(f"  → {output_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(
        description="Normalize QvG-calibrated PocketCoffea output files."
    )
    parser.add_argument(
        "--input", nargs="+", required=True,
        help="Input .coffea files or glob patterns (e.g. output_dir/*.coffea)"
    )
    args = parser.parse_args()

    # Expand glob patterns
    input_files = []
    for pattern in args.input:
        matched = glob.glob(pattern)
        if matched:
            input_files.extend(matched)
        else:
            # Could be a literal path that doesn't exist yet — keep and let load() fail
            input_files.append(pattern)

    input_files = sorted(set(input_files))
    if not input_files:
        print("No input files found.", file=sys.stderr)
        sys.exit(1)

    print(f"Processing {len(input_files)} file(s)...", flush=True)
    for fpath in input_files:
        print(f"\n[{os.path.basename(fpath)}]", flush=True)
        try:
            process_file(fpath)
        except Exception as exc:
            print(f"  [ERROR] {exc}", flush=True)
            import traceback
            traceback.print_exc()


if __name__ == "__main__":
    main()
