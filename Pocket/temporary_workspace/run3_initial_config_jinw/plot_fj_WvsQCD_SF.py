#!/usr/bin/env python3
"""
Plot WvsQCD scale factors (matched and unmatched) vs tagger score.

Two PDF files are produced:
  fj_WvsQCD_SF_matched.pdf   – inclusive + pt/eta/msd slices for matched
  fj_WvsQCD_SF_unmatched.pdf – inclusive + pt/eta/msd slices for unmatched

Each has three side-by-side panels (one per kinematic dimension).
The inclusive SF uses the already-computed fj_WvsQCD_SF.json.
Slice SFs are derived on-the-fly from fj_tagger.coffea (data = EGamma+Muon)
and fj_tagger_gen_match.coffea (MC matched/unmatched).
"""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import cloudpickle as pickle
import hist
import lz4.frame
import matplotlib.pyplot as plt
import numpy as np


# ── I/O ──────────────────────────────────────────────────────────────────────

def load_coffea(path):
    with lz4.frame.open(path, "rb") as f:
        return pickle.load(f)


DATA_DATASETS = {"EGamma", "Muon"}


def sum_hist(coffea, key, data_only=False):
    """Sum histogram over datasets/subsamples; optionally restrict to data."""
    total = None
    for ds_name, ds_dict in coffea["variables"][key].items():
        if data_only and ds_name not in DATA_DATASETS:
            continue
        for h in ds_dict.values():
            total = h.copy() if total is None else total + h
    return total


# ── SF solver (same logic as derive_fj_WvsQCD_SF.py) ─────────────────────────

def cat_slice(h, cat_name, var_name="nominal"):
    sliced = h[{"cat": hist.loc(cat_name), "variation": hist.loc(var_name)}]
    return sliced.values(), sliced.variances()


def solve_sf(A, d, sig_A, sig_d):
    det = A[0, 0] * A[1, 1] - A[0, 1] * A[1, 0]
    if abs(det) < 1e-10:
        return np.full(2, np.nan), np.full(2, np.nan)
    Ainv = np.linalg.inv(A)
    SF = Ainv @ d
    V = np.zeros(2)
    for k in range(2):
        for m in range(2):
            V[k] += Ainv[k, m] ** 2 * sig_d[m] ** 2
        for i in range(2):
            for j in range(2):
                V[k] += (Ainv[k, i] * SF[j]) ** 2 * sig_A[i, j] ** 2
    return SF, np.sqrt(V)


def derive_sf(h_unm, h_mat, h_data):
    """Return (edges, SF_unm, unc_unm, SF_mat, unc_mat) from 3-D score hists."""
    score_ax = next(a for a in h_mat.axes if a.name not in ("cat", "variation"))
    edges = score_ax.edges
    n = len(edges) - 1
    cats = ["TT_boosted", "zjets_boosted"]

    A_val = np.zeros((2, n, 2))
    A_var = np.zeros((2, n, 2))
    d_val = np.zeros((2, n))
    d_var = np.zeros((2, n))

    for ci, cat in enumerate(cats):
        A_val[ci, :, 0], A_var[ci, :, 0] = cat_slice(h_unm,  cat)
        A_val[ci, :, 1], A_var[ci, :, 1] = cat_slice(h_mat,  cat)
        d_val[ci, :],    d_var[ci, :]     = cat_slice(h_data, cat)

    # normalize MC to data per category (shape-only correction)
    for ci in range(2):
        total_mc = np.sum(A_val[ci, :, 0] + A_val[ci, :, 1])
        total_data = np.sum(d_val[ci, :])
        if total_mc > 0:
            scale = total_data / total_mc
            A_val[ci, :, :] *= scale
            A_var[ci, :, :] *= scale ** 2

    SF_unm = np.zeros(n)
    SF_mat = np.zeros(n)
    unc_unm = np.zeros(n)
    unc_mat = np.zeros(n)

    for i in range(n):
        A = A_val[:, i, :]
        d = d_val[:, i]
        sig_A = np.sqrt(np.clip(A_var[:, i, :], 0, None))
        sig_d = np.sqrt(np.clip(d_var[:, i],    0, None))
        SF, sigma = solve_sf(A, d, sig_A, sig_d)
        SF_unm[i], SF_mat[i] = SF
        unc_unm[i], unc_mat[i] = sigma

    return edges, SF_unm, unc_unm, SF_mat, unc_mat


# ── plotting helpers ──────────────────────────────────────────────────────────

DIM_TITLES = {
    "pt":  r"$p_T$ slices",
    "eta": r"$|\eta|$ slices",
    "msd": r"$m_{SD}$ slices",
}
DIM_UNITS = {"pt": "GeV", "eta": "", "msd": "GeV"}
DIM_SYMBOL = {"pt": r"$p_T$", "eta": r"$|\eta|$", "msd": r"$m_{SD}$"}


def fmt_label(dim, lo_str, hi_str):
    lo = lo_str.replace("p", ".")
    hi = hi_str.replace("p", ".")
    u  = DIM_UNITS[dim]
    sym = DIM_SYMBOL[dim]
    if float(hi) > 999 and dim == "pt":
        return fr"{sym} $>$ {lo} {u}"
    suffix = f" {u}" if u else ""
    return fr"{sym} [{lo}, {hi}]{suffix}"


def stairs_band(ax, edges, central, unc, **kw):
    """Draw a step-function band (central ± unc) using fill_between."""
    x = np.concatenate([[edges[0]], np.repeat(edges[1:-1], 2), [edges[-1]]])
    y_c   = np.repeat(central,       2)
    y_up  = np.repeat(central + unc, 2)
    y_dn  = np.repeat(central - unc, 2)
    ax.fill_between(x, y_dn, y_up, **{**dict(alpha=0.20, step="mid"), **kw})
    ax.plot(x, y_c, **{**dict(lw=2), **kw})


def make_figure(fjtype_label, dims, edges_inc, sf_inc, unc_inc,
                slice_results, outpath):
    """
    One figure, three panels (pt / eta / msd).
    slice_results[dim] = list of (label, SF, unc) arrays.
    """
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=False)
    fig.suptitle(
        f"WvsQCD SF — {fjtype_label} fatjets", fontsize=13, fontweight="bold"
    )

    x_cen  = 0.5 * (edges_inc[:-1] + edges_inc[1:])
    x_half = 0.5 * (edges_inc[1:]  - edges_inc[:-1])

    for ax, dim in zip(axes, dims):
        # ── inclusive ──────────────────────────────────────────────────────
        stairs_band(ax, edges_inc, sf_inc, unc_inc,
                    color="black", label="inclusive", zorder=5)

        # ── slices ─────────────────────────────────────────────────────────
        slices = slice_results[dim]
        colors = plt.cm.tab10(np.linspace(0, 0.85, max(len(slices), 1)))
        for (label, sf, unc), color in zip(slices, colors):
            ax.errorbar(x_cen, sf, xerr=x_half, yerr=unc,
                        fmt="o", ms=4, lw=1.2, capsize=3,
                        color=color, label=label, zorder=4)

        ax.axhline(1, color="gray", ls="--", lw=0.8)
        ax.set_xlabel("WvsQCD score", fontsize=11)
        ax.set_ylabel("Scale factor", fontsize=11)
        ax.set_title(DIM_TITLES[dim], fontsize=11)
        ax.set_xlim(0, 1)
        ax.legend(fontsize=8, loc="best")

        # Sensible y range: 3-sigma around inclusive
        all_sf = np.concatenate(
            [sf_inc] + [s for _, s, _ in slices if not np.all(np.isnan(s))]
        )
        all_sf = all_sf[np.isfinite(all_sf)]
        if len(all_sf):
            margin = max(0.3, 0.5 * np.std(all_sf))
            ax.set_ylim(np.nanmin(all_sf) - margin, np.nanmax(all_sf) + margin)

    plt.tight_layout()
    fig.savefig(outpath, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {outpath}")


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sf-json",   default="output_boosted_control/fj_WvsQCD_SF.json")
    parser.add_argument("--tagger",    default="output_boosted_control/fj_tagger.coffea",
                        help="Sliced coffea built from output_all.coffea")
    parser.add_argument("--tagger-mc", default="output_boosted_control/fj_tagger_gen_match.coffea",
                        help="Sliced coffea built from output_MC.coffea")
    parser.add_argument("--outdir",    default="output_boosted_control")
    args = parser.parse_args()

    # ── inclusive SFs from JSON ───────────────────────────────────────────────
    with open(args.sf_json) as f:
        clib = json.load(f)

    def _get_node(syst, fjtype):
        syst_node = next(c["value"] for c in
                         clib["corrections"][0]["data"]["content"]
                         if c["key"] == syst)
        return next(c["value"] for c in syst_node["content"] if c["key"] == fjtype)

    def _load_inc(fjtype):
        nom  = _get_node("nominal",   fjtype)
        up   = _get_node("stat_up",   fjtype)
        down = _get_node("stat_down", fjtype)
        edges = np.array(nom["edges"])
        sf    = np.array(nom["content"])
        unc   = 0.5 * (np.array(up["content"]) - np.array(down["content"]))
        return edges, sf, unc

    edges_inc, sf_inc_mat, unc_inc_mat = _load_inc("matched")
    _,         sf_inc_unm, unc_inc_unm = _load_inc("unmatched")

    # ── load slice coffeas ────────────────────────────────────────────────────
    print("Loading fj_tagger.coffea ...")
    data_cof = load_coffea(args.tagger)
    print("Loading fj_tagger_gen_match.coffea ...")
    mc_cof   = load_coffea(args.tagger_mc)

    # ── discover all slices from data coffea keys ─────────────────────────────
    pattern  = re.compile(r"^fj_WvsQCD_slice_(pt|eta|msd)_(\w+)$")
    dims     = ["pt", "eta", "msd"]
    dim_slices = defaultdict(list)     # dim -> [(lo_str, hi_str)]

    for key in sorted(data_cof["variables"]):
        m = pattern.match(key)
        if not m:
            continue
        dim, sl = m.group(1), m.group(2)
        lo_str, hi_str = sl.split("to", 1)
        dim_slices[dim].append((lo_str, hi_str))

    # ── derive SFs per slice ──────────────────────────────────────────────────
    slice_mat = defaultdict(list)   # dim -> [(label, SF, unc)]
    slice_unm = defaultdict(list)

    for dim in dims:
        for lo_str, hi_str in dim_slices[dim]:
            sl       = f"{lo_str}to{hi_str}"
            data_key = f"fj_WvsQCD_slice_{dim}_{sl}"
            mat_key  = f"fj_matched_WvsQCD_slice_{dim}_{sl}"
            unm_key  = f"fj_unmatched_WvsQCD_slice_{dim}_{sl}"

            if mat_key not in mc_cof["variables"] or unm_key not in mc_cof["variables"]:
                print(f"  skip {dim} {sl}: MC keys missing")
                continue

            h_data = sum_hist(data_cof, data_key, data_only=True)
            h_mat  = sum_hist(mc_cof,   mat_key)
            h_unm  = sum_hist(mc_cof,   unm_key)

            if h_data is None or h_mat is None or h_unm is None:
                print(f"  skip {dim} {sl}: empty histogram")
                continue

            _, sf_u, unc_u, sf_m, unc_m = derive_sf(h_unm, h_mat, h_data)
            label = fmt_label(dim, lo_str, hi_str)
            slice_mat[dim].append((label, sf_m, unc_m))
            slice_unm[dim].append((label, sf_u, unc_u))
            print(f"  {dim} [{lo_str}, {hi_str}] done")

    # ── plots ─────────────────────────────────────────────────────────────────
    outdir = Path(args.outdir)
    make_figure("matched",   dims, edges_inc, sf_inc_mat, unc_inc_mat,
                slice_mat, outdir / "fj_WvsQCD_SF_matched.pdf")
    make_figure("unmatched", dims, edges_inc, sf_inc_unm, unc_inc_unm,
                slice_unm, outdir / "fj_WvsQCD_SF_unmatched.pdf")


if __name__ == "__main__":
    main()
