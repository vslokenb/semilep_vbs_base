# apply_deepmet_xy_to_2D.py
#
# Apply the DeepMET (ResolutionTune) xy correction directly to existing histograms
# deepmet_resolution_tune_p{x,y}_vs_nPVGood (axes cat, variation, npvsGood, p{x,y}):
# in each npvsGood bin the p{x,y} distribution is shifted by -offset(datatype, comp, npvsGood),
# redistributing each bin's content by overlap (fractional-bin shift), and projected
# onto p{x,y}. The result is stored as 1D histograms
#   deepmet_resolution_tune_xycorr_p{x,y}   (and the uncorrected projections deepmet_resolution_tune_p{x,y})
# plus the shifted 2D histograms deepmet_resolution_tune_xycorr_p{x,y}_vs_nPVGood, in a new
# output file that make-plots can read.
# Only px and py can be corrected this way: the corrected pT/phi need px and py per event.
#
# Usage (PocketCoffea env):
#   python apply_deepmet_xy_to_2D.py -i output_METcorr_2024/output_all.coffea \
#       -c output_METcorr_2024/deepmet_xy/deepmet_xy_corrections_2024.json \
#       -o output_METcorr_2024/xycorr_from_2D/output_all.coffea
import argparse, copy, os
import numpy as np
import correctionlib
from coffea.util import load, save

HISTS = {"px": "deepmet_resolution_tune_px_vs_nPVGood", "py": "deepmet_resolution_tune_py_vs_nPVGood"}


def shift_matrix(edges, delta):
    """M[j, k]: fraction of in-range bin j that lands in bin k after shifting by delta.
    Content shifted beyond the range is dropped from the in-range bins (goes to flow)."""
    lo, hi = edges[:-1] + delta, edges[1:] + delta
    w = edges[1:] - edges[:-1]
    ov = np.clip(np.minimum(hi[:, None], edges[None, 1:]) - np.maximum(lo[:, None], edges[None, :-1]), 0, None)
    return ov / w[:, None]


def shift_2d(h, offsets):
    """Shifted copy of a (cat, variation, npv, p) Hist; offsets per npv bin incl. flow."""
    out = h.copy()
    edges = h.axes[3].edges
    v = h.view(flow=True)
    vals, var = v.value.copy(), v.variance.copy()
    for i, off in enumerate(offsets):            # npv bins with flow
        M = shift_matrix(edges, -off)
        inr = vals[:, :, i, 1:-1]
        lost = inr.sum(axis=-1) - (inr @ M).sum(axis=-1)
        below = (-off) < 0
        new = inr @ M
        newv = var[:, :, i, 1:-1] @ (M ** 2)
        # content shifted outside the range goes to the underflow (shift down) or overflow (shift up)
        flow_idx = 0 if below else -1
        vals[:, :, i, flow_idx] += lost
        vals[:, :, i, 1:-1] = new
        var[:, :, i, 1:-1] = newv
    ov = out.view(flow=True)
    ov.value[...] = vals
    ov.variance[...] = var
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-i", "--input", required=True)
    ap.add_argument("-c", "--corrections", required=True)
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("--correction", default="DeepMETResolutionTune_xy_offset")
    args = ap.parse_args()

    corr = correctionlib.CorrectionSet.from_file(args.corrections)[args.correction]
    o = load(args.input)
    meta = o["datasets_metadata"]["by_dataset"]
    new_vars = {}
    for comp, hname in HISTS.items():
        for tag in ("", "xycorr_"):
            new_vars[f"deepmet_resolution_tune_{tag}{comp}"] = {}
        new_vars[f"deepmet_resolution_tune_xycorr_{comp}_vs_nPVGood"] = {}
        for sample, dd in o["variables"][hname].items():
            for k in new_vars:
                if comp in k:
                    new_vars[k][sample] = {}
            for ds, h in dd.items():
                dt = "mc" if meta[ds]["isMC"] in (True, "True") else "data"
                e = h.axes[2].edges
                # integer npvsGood held by each bin (works for [i,i+1) and [i-0.5,i+0.5)), flow clamped
                npv = np.ceil(e[:-1] - 1e-9)
                npv = np.concatenate([[npv[0]], npv, [npv[-1]]])
                offsets = corr.evaluate(dt, comp, npv)
                hs = shift_2d(h, offsets)
                new_vars[f"deepmet_resolution_tune_xycorr_{comp}_vs_nPVGood"][sample][ds] = hs
                new_vars[f"deepmet_resolution_tune_{comp}"][sample][ds] = h.project("cat", "variation", h.axes[3].name)
                new_vars[f"deepmet_resolution_tune_xycorr_{comp}"][sample][ds] = hs.project("cat", "variation", h.axes[3].name)
    o = copy.copy(o)
    o["variables"] = {**o["variables"], **new_vars}
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    save(o, args.output)
    print("wrote", args.output, "with", list(new_vars))


if __name__ == "__main__":
    main()
