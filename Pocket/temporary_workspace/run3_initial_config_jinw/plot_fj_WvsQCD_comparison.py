#!/usr/bin/env python3
"""
MC-to-data comparison plots for WvsQCD score and tau21.

Produces per-category PDFs:
  WvsQCD score comparisons (inclusive tau21):
    fj_WvsQCD_comparison_{TT|zjets}_{inclusive|pt|eta|msd}.pdf
  WvsQCD score comparisons (tau21 < 0.45 cut):
    fj_WvsQCD_comparison_{TT|zjets}_{inclusive|pt|eta|msd}_tau21cut.pdf
  tau21 distribution comparisons (before/after tau21 SF):
    fj_tau21_comparison_{TT|zjets}.pdf

Layout for WvsQCD figures: 4 rows × N_slices columns
  Row 0: Before SF — distribution  (data + MC normalised to data)
  Row 1: Before SF — ratio data/MC
  Row 2: After SF  — distribution  (data + MC+SF normalised to data)
  Row 3: After SF  — ratio data/MC+SF, total (MC stat ⊕ SF unc) band

Layout for tau21 figures: 4 rows × 1 column
  Row 0: Before tau21 SF — distribution
  Row 1: Before tau21 SF — ratio data/MC
  Row 2: After tau21 SF  — distribution
  Row 3: After tau21 SF  — ratio data/MC+SF
"""
import argparse
import glob
import json
from pathlib import Path

import cloudpickle as pickle
import hist
import lz4.frame
import matplotlib.pyplot as plt
import numpy as np

CATS = {
    "TT_boosted":    r"$t\bar{t}$ boosted",
    "zjets_boosted": r"$Z$+jets boosted",
}
SYST_NAMES = ["stat", "pileup", "sf_btag",
              "sf_partonshower_isr", "sf_partonshower_fsr", "JES", "JEC"]
MSD_BINS  = [(40., 80.), (80., 200.)]
MSD_EDGES = [40., 80., 200.]
T21_COARSE_EDGES = [0.0, 0.45, 1.0]


# ── I/O ──────────────────────────────────────────────────────────────────────

def load_coffea(path):
    with lz4.frame.open(path, "rb") as f:
        return pickle.load(f)


def sum_hist_over_datasets(coffea, key):
    total = None
    for ds_dict in coffea["variables"][key].values():
        for h in ds_dict.values():
            total = h.copy() if total is None else total + h
    return total


def cat_slice_vals(h, cat_name, var_name="nominal"):
    s = h[{"cat": hist.loc(cat_name), "variation": hist.loc(var_name)}]
    return s.values(), s.variances()


# ── WvsQCD SF JSON loaders ────────────────────────────────────────────────────

def load_sf(clib, fjtype, msd_idx, syst_key="nominal"):
    content   = clib["corrections"][0]["data"]["content"]
    syst_node = next(c["value"] for c in content if c["key"] == syst_key)
    fj_node   = next(c["value"] for c in syst_node["content"] if c["key"] == fjtype)
    wvsqcd    = fj_node["content"][msd_idx]
    return np.array(wvsqcd["edges"]), np.array(wvsqcd["content"])


def get_msd_edges(clib):
    content   = clib["corrections"][0]["data"]["content"]
    syst_node = next(c["value"] for c in content if c["key"] == "nominal")
    fj_node   = next(c["value"] for c in syst_node["content"] if c["key"] == "matched")
    return np.array(fj_node["edges"])


def total_sf_unc(clib, fjtype, msd_idx):
    edges, _ = load_sf(clib, fjtype, msd_idx, "nominal")
    sq = np.zeros(len(edges) - 1)
    for s in SYST_NAMES:
        _, up = load_sf(clib, fjtype, msd_idx, f"{s}_up")
        _, dn = load_sf(clib, fjtype, msd_idx, f"{s}_down")
        sq += ((up - dn) / 2) ** 2
    return np.sqrt(sq)


# ── tau21 SF JSON loaders ─────────────────────────────────────────────────────

def load_tau21_sf(t21_clib, fjtype, syst_key="nominal"):
    content  = t21_clib["corrections"][0]["data"]["content"]
    syst_node = next(c["value"] for c in content if c["key"] == syst_key)
    fj_node   = next(c["value"] for c in syst_node["content"] if c["key"] == fjtype)
    return np.array(fj_node["edges"]), np.array(fj_node["content"])


def total_tau21_sf_unc(t21_clib, fjtype):
    edges, _ = load_tau21_sf(t21_clib, fjtype, "nominal")
    sq = np.zeros(len(edges) - 1)
    for s in SYST_NAMES:
        _, up = load_tau21_sf(t21_clib, fjtype, f"{s}_up")
        _, dn = load_tau21_sf(t21_clib, fjtype, f"{s}_down")
        sq += ((up - dn) / 2) ** 2
    return edges, np.sqrt(sq)


# ── Histogram slicing helpers ─────────────────────────────────────────────────

def get_score_hist(h, obj, slice_ax=None, bin_idx=None, msd_action=None, tau21_bin=None):
    """
    Integrate kinematic axes and return (cat, variation, score) histogram.
    If the histogram has a tau21 axis:
      - tau21_bin=None: integrate over all tau21
      - tau21_bin=k: select coarse tau21 bin index k
    """
    actions = {}
    ax_names = {ax.name for ax in h.axes}
    for ax in ("pt", "abseta", "msoftdrop"):
        full = f"{obj}.{ax}"
        if full not in ax_names:
            continue
        if ax == "msoftdrop" and msd_action is not None:
            actions[full] = msd_action
        elif slice_ax == ax and bin_idx is not None:
            actions[full] = slice(bin_idx, bin_idx + 1, sum)
        else:
            actions[full] = sum
    # handle optional tau21 axis
    tau21_full = f"{obj}.tau21"
    if tau21_full in ax_names:
        if slice_ax == "tau21" and bin_idx is not None:
            actions[tau21_full] = slice(bin_idx, bin_idx + 1, sum)
        elif tau21_bin is not None:
            actions[tau21_full] = slice(tau21_bin, tau21_bin + 1, sum)
        else:
            actions[tau21_full] = sum
    return h[actions]


# ── Drawing primitives ────────────────────────────────────────────────────────

def _stairs_x(edges):
    return np.concatenate([[edges[0]], np.repeat(edges[1:-1], 2), [edges[-1]]])


def stairs_line(ax, edges, vals, **kw):
    ax.plot(_stairs_x(edges), np.repeat(vals, 2), **kw)


def stairs_band(ax, edges, lo, hi, **kw):
    ax.fill_between(_stairs_x(edges), np.repeat(lo, 2), np.repeat(hi, 2), **kw)


# ── WvsQCD panel drawing ──────────────────────────────────────────────────────

def draw_dist(ax, edges, data_v, mc_norm, mc_color, mc_label, col_title):
    x      = 0.5 * (edges[:-1] + edges[1:])
    x_half = 0.5 * (edges[1:] - edges[:-1])
    stairs_band(ax, edges, np.zeros(len(edges) - 1), mc_norm, color=mc_color, alpha=0.40)
    stairs_line(ax, edges, mc_norm, color=mc_color, lw=1.4, label=mc_label)
    ax.errorbar(x, data_v, xerr=x_half, yerr=np.sqrt(np.clip(data_v, 0, None)),
                fmt="ko", ms=3.5, lw=1.2, capsize=2, label="Data", zorder=5)
    ax.set_xlim(edges[0], edges[-1])
    ax.set_title(col_title, fontsize=9)
    ax.legend(fontsize=7, loc="upper left")


def draw_ratio(ax, edges, data_v, mc_norm, sigma_mc, band_color, band_label, xlabel="WvsQCD score"):
    x      = 0.5 * (edges[:-1] + edges[1:])
    x_half = 0.5 * (edges[1:] - edges[:-1])
    mask   = (mc_norm > 0) & (data_v > 0)
    ratio    = np.where(mask, data_v / mc_norm,                             np.nan)
    data_err = np.where(mask, np.sqrt(np.clip(data_v, 0, None)) / mc_norm, 0.)
    mc_band  = np.where(mask, sigma_mc / mc_norm,                           0.)
    stairs_band(ax, edges, 1. - mc_band, 1. + mc_band, color=band_color, alpha=0.40, label=band_label)
    ax.axhline(1., color="gray", lw=0.8, ls="--")
    ax.errorbar(x, ratio, xerr=x_half, yerr=data_err, fmt="ko", ms=3.5, lw=1.2, capsize=2,
                label="Data stat.", zorder=5)
    ax.set_xlim(edges[0], edges[-1])
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_ylabel("Data / MC", fontsize=9)
    ax.legend(fontsize=7, loc="best")
    finite = ratio[np.isfinite(ratio)]
    if len(finite):
        margin = max(0.30, 1.3 * np.nanmax(np.abs(finite - 1)))
        ax.set_ylim(max(0., 1. - margin), 1. + margin)


# ── WvsQCD figure builder ─────────────────────────────────────────────────────

def make_wvsqcd_figure(title, col_specs, h_mat_raw, h_unm_raw, h_dat_raw,
                       clib, cat_name, outpath,
                       msd_sf_edges, hist_msd_edges,
                       sf_mat, sf_unm, unc_mat, unc_unm, score_edges,
                       dat_tau21_bin=None, mc_tau21_bin=None):
    """
    4 rows × N_slices columns figure for WvsQCD comparisons.
    dat_tau21_bin: coarse tau21 bin index to select in data (None = integrate all).
    mc_tau21_bin:  same for MC; should equal dat_tau21_bin for fair shape comparison.
    """
    n     = len(col_specs)
    n_msd = len(msd_sf_edges) - 1
    edges = score_edges

    fig, axes = plt.subplots(4, n, figsize=(max(n * 3.6, 5), 12),
                             gridspec_kw={"height_ratios": [3, 1.5, 3, 1.5]},
                             layout="constrained")
    if n == 1:
        axes = axes.reshape(4, 1)

    fig.suptitle(title, fontsize=11, fontweight="bold")
    for y_fig, label in [(0.76, "Before SF"), (0.28, "After SF")]:
        fig.text(0.01, y_fig, label, fontsize=10, fontweight="bold",
                 va="center", rotation="vertical")

    for col, (slice_label, slice_ax, bin_idx) in enumerate(col_specs):

        # Before SF: sum over all msd
        h_mat_s = get_score_hist(h_mat_raw, "candidate_boost_matched",   slice_ax, bin_idx,
                                  tau21_bin=mc_tau21_bin)
        h_unm_s = get_score_hist(h_unm_raw, "candidate_boost_unmatched", slice_ax, bin_idx,
                                  tau21_bin=mc_tau21_bin)
        h_dat_s = get_score_hist(h_dat_raw, "candidate_boost",           slice_ax, bin_idx,
                                  tau21_bin=dat_tau21_bin)

        mat_v, mat_var = cat_slice_vals(h_mat_s, cat_name)
        unm_v, unm_var = cat_slice_vals(h_unm_s, cat_name)
        dat_v, _       = cat_slice_vals(h_dat_s, cat_name)

        mc_nom     = mat_v + unm_v
        scale_nom  = np.sum(dat_v) / np.sum(mc_nom) if np.sum(mc_nom) > 0 else 1.
        mc_nom_n   = mc_nom * scale_nom
        sig_mc_nom = np.sqrt(np.clip(mat_var + unm_var, 0, None)) * scale_nom

        draw_dist(axes[0, col], edges, dat_v, mc_nom_n,
                  mc_color="dimgray", mc_label="MC (norm.)", col_title=slice_label)
        draw_ratio(axes[1, col], edges, dat_v, mc_nom_n, sig_mc_nom,
                   band_color="gray", band_label="MC stat. unc.")

        # After SF: sum over SF msd bins with per-bin SFs
        mc_sf_total    = np.zeros(len(edges) - 1)
        sig_sf_sq      = np.zeros(len(edges) - 1)
        sig_mc_stat_sq = np.zeros(len(edges) - 1)

        for k in range(n_msd):
            msd_lo_k = msd_sf_edges[k]
            msd_hi_k = msd_sf_edges[k + 1]

            if slice_ax == "msoftdrop" and bin_idx is not None:
                hlo = hist_msd_edges[bin_idx]
                hhi = hist_msd_edges[bin_idx + 1]
                if hhi <= msd_lo_k or hlo >= msd_hi_k:
                    continue
                h_mat_k, h_unm_k = h_mat_s, h_unm_s
            else:
                msd_act = slice(hist.loc(msd_lo_k), hist.loc(msd_hi_k), sum)
                h_mat_k = get_score_hist(h_mat_raw, "candidate_boost_matched",   slice_ax, bin_idx, msd_act,
                                         tau21_bin=mc_tau21_bin)
                h_unm_k = get_score_hist(h_unm_raw, "candidate_boost_unmatched", slice_ax, bin_idx, msd_act,
                                         tau21_bin=mc_tau21_bin)

            mat_v_k, mat_var_k = cat_slice_vals(h_mat_k, cat_name)
            unm_v_k, unm_var_k = cat_slice_vals(h_unm_k, cat_name)

            mc_sf_total    += sf_mat[k] * mat_v_k + sf_unm[k] * unm_v_k
            sig_sf_sq      += (unc_mat[k] * mat_v_k) ** 2 + (unc_unm[k] * unm_v_k) ** 2
            sig_mc_stat_sq += (sf_mat[k] ** 2 * np.clip(mat_var_k, 0, None)
                               + sf_unm[k] ** 2 * np.clip(unm_var_k, 0, None))

        sig_mc_sf   = np.sqrt(sig_sf_sq + sig_mc_stat_sq)
        scale_sf    = np.sum(dat_v) / np.sum(mc_sf_total) if np.sum(mc_sf_total) > 0 else 1.
        mc_sf_n     = mc_sf_total * scale_sf
        sig_mc_sf_n = sig_mc_sf  * scale_sf

        draw_dist(axes[2, col], edges, dat_v, mc_sf_n,
                  mc_color="steelblue", mc_label="MC + SF (norm.)", col_title=slice_label)
        draw_ratio(axes[3, col], edges, dat_v, mc_sf_n, sig_mc_sf_n,
                   band_color="orange", band_label="MC stat. ⊕ SF unc.")

        if col > 0:
            for row in range(4):
                axes[row, col].set_ylabel("")

    axes[0, 0].set_ylabel("Events",    fontsize=9)
    axes[1, 0].set_ylabel("Data / MC", fontsize=9)
    axes[2, 0].set_ylabel("Events",    fontsize=9)
    axes[3, 0].set_ylabel("Data / MC", fontsize=9)

    fig.savefig(outpath, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {outpath}")


# ── tau21 figure builder ──────────────────────────────────────────────────────

def make_tau21_figure(h_mat_t21, h_unm_t21, h_dat_t21,
                      t21_sf_mat, t21_sf_unm, t21_sf_unc_mat, t21_sf_unc_unm,
                      t21_sf_coarse_edges,
                      cat_name, cat_label, outpath):
    """
    4 rows × 1 column figure for tau21 distribution comparisons.
    Shows fine tau21 bins; separate matched/unmatched SFs applied per fine bin.
    """
    wax_mat = next(ax.name for ax in h_mat_t21.axes if "particleNet" in ax.name)
    wax_unm = next(ax.name for ax in h_unm_t21.axes if "particleNet" in ax.name)
    wax_dat = next(ax.name for ax in h_dat_t21.axes if "particleNet" in ax.name)
    t21_mat = next(ax.name for ax in h_mat_t21.axes if "tau21" in ax.name)
    t21_dat = next(ax.name for ax in h_dat_t21.axes if "tau21" in ax.name)

    fine_edges = h_mat_t21.axes[t21_mat].edges

    # Integrate over WvsQCD
    def get_1d(h, wax, cat, var="nominal"):
        s = h[{"cat": hist.loc(cat), "variation": hist.loc(var), wax: sum}]
        return s.values(), np.clip(s.variances(), 0, None)

    mat_v, mat_var = get_1d(h_mat_t21, wax_mat, cat_name)
    unm_v, unm_var = get_1d(h_unm_t21, wax_unm, cat_name)
    dat_v, _       = get_1d(h_dat_t21, wax_dat, cat_name)

    mc_v   = mat_v + unm_v
    mc_var = mat_var + unm_var

    # Normalise MC to data (before SF)
    total_mc = mc_v.sum(); total_dat = dat_v.sum()
    s = total_dat / total_mc if total_mc > 0 else 1.0
    mat_norm = mat_v * s;  mat_norm_var = mat_var * s ** 2
    unm_norm = unm_v * s;  unm_norm_var = unm_var * s ** 2
    mc_norm  = mat_norm + unm_norm
    mc_norm_sig = np.sqrt(np.clip(mat_norm_var + unm_norm_var, 0, None))

    # Map each fine bin to coarse SF, separately for matched and unmatched
    n_coarse = len(t21_sf_coarse_edges) - 1
    sf_fine_mat = np.ones(len(fine_edges) - 1)
    sf_fine_unm = np.ones(len(fine_edges) - 1)
    unc_fine_mat = np.zeros(len(fine_edges) - 1)
    unc_fine_unm = np.zeros(len(fine_edges) - 1)
    for k in range(n_coarse):
        lo, hi = t21_sf_coarse_edges[k], t21_sf_coarse_edges[k + 1]
        mask = (fine_edges[:-1] >= lo - 1e-9) & (fine_edges[1:] <= hi + 1e-9)
        sf_fine_mat[mask]  = t21_sf_mat[k];  unc_fine_mat[mask] = t21_sf_unc_mat[k]
        sf_fine_unm[mask]  = t21_sf_unm[k];  unc_fine_unm[mask] = t21_sf_unc_unm[k]

    mc_sf = sf_fine_mat * mat_norm + sf_fine_unm * unm_norm
    sig_sf_sq = ((unc_fine_mat * mat_norm) ** 2 + (sf_fine_mat * np.sqrt(np.clip(mat_norm_var, 0, None))) ** 2
               + (unc_fine_unm * unm_norm) ** 2 + (sf_fine_unm * np.sqrt(np.clip(unm_norm_var, 0, None))) ** 2)
    sig_mc_sf = np.sqrt(np.clip(sig_sf_sq, 0, None))

    scale_sf = dat_v.sum() / mc_sf.sum() if mc_sf.sum() > 0 else 1.0
    mc_sf_n  = mc_sf * scale_sf
    sig_sf_n = sig_mc_sf * scale_sf

    fig, axes = plt.subplots(4, 1, figsize=(7, 12),
                             gridspec_kw={"height_ratios": [3, 1.5, 3, 1.5]},
                             layout="constrained")
    fig.suptitle(f"tau21 comparison — {cat_label}", fontsize=11, fontweight="bold")
    for y_fig, label in [(0.76, "Before SF"), (0.28, "After SF")]:
        fig.text(0.01, y_fig, label, fontsize=10, fontweight="bold",
                 va="center", rotation="vertical")

    draw_dist(axes[0], fine_edges, dat_v, mc_norm,
              mc_color="dimgray", mc_label="MC (norm.)", col_title=cat_label)
    draw_ratio(axes[1], fine_edges, dat_v, mc_norm, mc_norm_sig,
               band_color="gray", band_label="MC stat. unc.", xlabel=r"$\tau_{21}$")

    draw_dist(axes[2], fine_edges, dat_v, mc_sf_n,
              mc_color="steelblue", mc_label=r"MC × $\tau_{21}$ SF (norm.)", col_title=cat_label)
    draw_ratio(axes[3], fine_edges, dat_v, mc_sf_n, sig_sf_n,
               band_color="orange", band_label=r"MC stat. ⊕ $\tau_{21}$ SF unc.",
               xlabel=r"$\tau_{21}$")

    for ax in (axes[0], axes[2]):
        ax.set_ylabel("Events", fontsize=9)
        ax.set_xlabel("")
        ax.axvline(0.45, color="red", ls="--", lw=0.8, alpha=0.7, label=r"$\tau_{21}=0.45$")
        ax.legend(fontsize=7)

    fig.savefig(outpath, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {outpath}")


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mc",            required=True)
    parser.add_argument("--data",          nargs="+", required=True)
    parser.add_argument("--sf-json",       default="output_boosted_control/fj_WvsQCD_SF.json")
    parser.add_argument("--sf-json-tau21cut",
                        default="output_boosted_control/fj_WvsQCD_SF_tau21cut.json")
    parser.add_argument("--tau21sf-json",  default="output_boosted_control/fj_tau21_SF.json")
    parser.add_argument("--outdir",        default="output_boosted_control")
    args = parser.parse_args()

    print(f"Loading MC: {args.mc}")
    mc = load_coffea(args.mc)

    data_paths = []
    for pat in args.data:
        expanded = glob.glob(pat)
        data_paths.extend(expanded if expanded else [pat])
    print(f"Loading {len(data_paths)} data files...")
    data_coffeas = [load_coffea(p) for p in sorted(data_paths)]

    with open(args.sf_json)           as f: clib_incl  = json.load(f)
    with open(args.sf_json_tau21cut)  as f: clib_cut   = json.load(f)
    with open(args.tau21sf_json)      as f: t21_clib   = json.load(f)

    outdir = Path(args.outdir)

    print("Summing histograms over datasets...")
    h_mat_raw = sum_hist_over_datasets(mc, "fj_matched_WvsQCD_pt_eta")
    h_unm_raw = sum_hist_over_datasets(mc, "fj_unmatched_WvsQCD_pt_eta")
    h_dat_raw = None
    for dc in data_coffeas:
        h = sum_hist_over_datasets(dc, "fj_WvsQCD_pt_eta")
        h_dat_raw = h.copy() if h_dat_raw is None else h_dat_raw + h

    h_mat_t21 = sum_hist_over_datasets(mc, "fj_matched_WvsQCD_tau21")
    h_unm_t21 = sum_hist_over_datasets(mc, "fj_unmatched_WvsQCD_tau21")
    h_dat_t21 = None
    for dc in data_coffeas:
        h = sum_hist_over_datasets(dc, "fj_WvsQCD_tau21")
        h_dat_t21 = h.copy() if h_dat_t21 is None else h_dat_t21 + h

    # ── WvsQCD SF structures (inclusive tau21) ────────────────────────────────
    msd_sf_edges  = get_msd_edges(clib_incl)
    n_msd         = len(msd_sf_edges) - 1
    hist_msd_edges = h_mat_raw.axes["candidate_boost_matched.msoftdrop"].edges
    score_edges, _ = load_sf(clib_incl, "matched", 0, "nominal")
    sf_mat_incl  = [load_sf(clib_incl, "matched",   k, "nominal")[1] for k in range(n_msd)]
    sf_unm_incl  = [load_sf(clib_incl, "unmatched", k, "nominal")[1] for k in range(n_msd)]
    unc_mat_incl = [total_sf_unc(clib_incl, "matched",   k) for k in range(n_msd)]
    unc_unm_incl = [total_sf_unc(clib_incl, "unmatched", k) for k in range(n_msd)]

    # ── WvsQCD SF structures (tau21 cut) ──────────────────────────────────────
    sf_mat_cut  = [load_sf(clib_cut, "matched",   k, "nominal")[1] for k in range(n_msd)]
    sf_unm_cut  = [load_sf(clib_cut, "unmatched", k, "nominal")[1] for k in range(n_msd)]
    unc_mat_cut = [total_sf_unc(clib_cut, "matched",   k) for k in range(n_msd)]
    unc_unm_cut = [total_sf_unc(clib_cut, "unmatched", k) for k in range(n_msd)]

    # ── tau21 SF structures ───────────────────────────────────────────────────
    t21_sf_edges, t21_sf_mat = load_tau21_sf(t21_clib, "matched",   "nominal")
    _,            t21_sf_unm = load_tau21_sf(t21_clib, "unmatched", "nominal")
    _, t21_sf_unc_mat = total_tau21_sf_unc(t21_clib, "matched")
    _, t21_sf_unc_unm = total_tau21_sf_unc(t21_clib, "unmatched")

    # Kinematic slice specs for inclusive-tau21 plots
    ax_pt   = h_mat_raw.axes["candidate_boost_matched.pt"]
    ax_eta  = h_mat_raw.axes["candidate_boost_matched.abseta"]
    ax_msd  = h_mat_raw.axes["candidate_boost_matched.msoftdrop"]
    ax_tau21 = h_mat_raw.axes["candidate_boost_matched.tau21"]

    def fmt_pt(i):
        lo, hi = ax_pt.edges[i], ax_pt.edges[i + 1]
        return f"$p_T$ [{int(lo)}, {'∞' if hi > 999 else int(hi)}] GeV"
    def fmt_eta(i):
        lo, hi = ax_eta.edges[i], ax_eta.edges[i + 1]
        return fr"$|\eta|$ [{lo:.1f}, {hi:.1f}]"
    def fmt_msd(i):
        lo, hi = ax_msd.edges[i], ax_msd.edges[i + 1]
        return f"$m_{{SD}}$ [{int(lo)}, {int(hi)}] GeV"
    def fmt_tau21(i):
        lo, hi = ax_tau21.edges[i], ax_tau21.edges[i + 1]
        return fr"$\tau_{{21}}$ [{lo:.2f}, {hi:.2f}]"

    groups_incl = {
        "inclusive": [("Inclusive", None, None)],
        "pt":    [(fmt_pt(i),    "pt",        i) for i in range(len(ax_pt.edges)   - 1)],
        "eta":   [(fmt_eta(i),   "abseta",    i) for i in range(len(ax_eta.edges)  - 1)],
        "msd":   [(fmt_msd(i),   "msoftdrop", i) for i in range(len(ax_msd.edges)  - 1)],
        "tau21": [(fmt_tau21(i), "tau21",     i) for i in range(len(ax_tau21.edges) - 1)],
    }

    groups_tau21cut = {
        "inclusive_tau21cut": [(r"Inclusive, $\tau_{21}<0.45$", None, None)],
        "pt_tau21cut":  [(fmt_pt(i)  + r", $\tau_{21}<0.45$", "pt",        i) for i in range(len(ax_pt.edges)  - 1)],
        "eta_tau21cut": [(fmt_eta(i) + r", $\tau_{21}<0.45$", "abseta",    i) for i in range(len(ax_eta.edges) - 1)],
        "msd_tau21cut": [(fmt_msd(i) + r", $\tau_{21}<0.45$", "msoftdrop", i) for i in range(len(ax_msd.edges) - 1)],
    }

    # incl. tau21 SF applied to MC, data with tau21<0.45, slices of pt/eta/msd
    groups_inclSF_tau21cut = {
        "pt_inclSF_tau21cut":  [(fmt_pt(i)  + r", $\tau_{21}<0.45$", "pt",        i) for i in range(len(ax_pt.edges)  - 1)],
        "eta_inclSF_tau21cut": [(fmt_eta(i) + r", $\tau_{21}<0.45$", "abseta",    i) for i in range(len(ax_eta.edges) - 1)],
        "msd_inclSF_tau21cut": [(fmt_msd(i) + r", $\tau_{21}<0.45$", "msoftdrop", i) for i in range(len(ax_msd.edges) - 1)],
    }

    for cat_key, cat_label in CATS.items():
        cat_short = "TT" if "TT" in cat_key else "zjets"

        # ── Original inclusive-tau21 plots ────────────────────────────────────
        for group_name, col_specs in groups_incl.items():
            print(f"Making {cat_short}_{group_name} ...")
            # For msd slices, determine proper msd action from slice label
            col_specs_final = []
            for (lbl, sax, bidx) in col_specs:
                col_specs_final.append((lbl, sax, bidx))

            make_wvsqcd_figure(
                f"WvsQCD SF — {cat_label} — {group_name} (inclusive tau21)",
                col_specs_final, h_mat_raw, h_unm_raw, h_dat_raw,
                clib_incl, cat_key,
                outdir / f"fj_WvsQCD_comparison_{cat_short}_{group_name}.pdf",
                msd_sf_edges, hist_msd_edges,
                sf_mat_incl, sf_unm_incl, unc_mat_incl, unc_unm_incl, score_edges,
                dat_tau21_bin=None,
            )

        # ── tau21 < 0.45 cut plots ────────────────────────────────────────────
        for group_name, col_specs in groups_tau21cut.items():
            print(f"Making {cat_short}_{group_name} ...")
            make_wvsqcd_figure(
                f"WvsQCD SF ($\\tau_{{21}}<0.45$) — {cat_label} — {group_name.replace('_tau21cut', '')}",
                col_specs, h_mat_raw, h_unm_raw, h_dat_raw,
                clib_cut, cat_key,
                outdir / f"fj_WvsQCD_comparison_{cat_short}_{group_name}.pdf",
                msd_sf_edges, hist_msd_edges,
                sf_mat_cut, sf_unm_cut, unc_mat_cut, unc_unm_cut, score_edges,
                dat_tau21_bin=0, mc_tau21_bin=0,
            )

        # ── incl. SF, data+MC tau21<0.45, slices of pt/eta/msd ──────────────
        for group_name, col_specs in groups_inclSF_tau21cut.items():
            print(f"Making {cat_short}_{group_name} ...")
            make_wvsqcd_figure(
                f"WvsQCD SF (incl.) + $\\tau_{{21}}<0.45$ — {cat_label} — {group_name.replace('_inclSF_tau21cut', '')}",
                col_specs, h_mat_raw, h_unm_raw, h_dat_raw,
                clib_incl, cat_key,
                outdir / f"fj_WvsQCD_comparison_{cat_short}_{group_name}.pdf",
                msd_sf_edges, hist_msd_edges,
                sf_mat_incl, sf_unm_incl, unc_mat_incl, unc_unm_incl, score_edges,
                dat_tau21_bin=0, mc_tau21_bin=0,
            )

        # ── tau21 distribution comparison ─────────────────────────────────────
        print(f"Making tau21 comparison for {cat_short} ...")
        make_tau21_figure(
            h_mat_t21, h_unm_t21, h_dat_t21,
            t21_sf_mat, t21_sf_unm, t21_sf_unc_mat, t21_sf_unc_unm,
            t21_sf_edges,
            cat_key, cat_label,
            outdir / f"fj_tau21_comparison_{cat_short}.pdf",
        )


if __name__ == "__main__":
    main()
