#!/usr/bin/env python3
"""
Data/MC comparison plots for the tau21-cut WvsQCD/ZvsQCD fatjet scores,
before and after applying the WvsQCD/ZvsQCD scale factors.

Reads output_boosted_test/output_all.coffea directly (bypassing `make-plots`,
which fails with "The Histogram axes don't match"). Two independent axis
mismatches cause that failure:
  1. Data samples only fill 9 "variation" categories (shape systematics) while
     MC samples fill 65 (shape + weight systematics), and the extra_weight-only
     SF histograms fill just 1 ("nominal").
  2. Some samples (e.g. single-top s-channel) name the fatjet-collection axis
     "candidate_boost_tau21cut" instead of "candidate_boost_tau21cut_lead" --
     identical binning, different axis name -- which boost-histogram refuses
     to merge via direct Hist addition.
We work around both by slicing to the "nominal" variation and the requested
"cat" category first, then extracting plain numpy .values()/.variances()
arrays (position-based, not name-based) and summing those by hand.

Produces, per category (TT_boosted, zjets_boosted):
  fj_tau21cut_WvsQCD_noSF_{cat}.png/pdf
    data fj_tau21cut_WvsQCD vs MC fj_tau21cut_WvsQCD (absolute normalization)
  fj_tau21cut_WvsQCD_SF_{cat}.png/pdf
    data fj_tau21cut_WvsQCD vs MC fj_tau21cut_WvsQCD_WvsQCDSF_nominal (+ variations),
    each independently rescaled to match the plain-MC fj_tau21cut_WvsQCD yield
  fj_tau21cut_ZvsQCD_noSF_{cat}.png/pdf
    data fj_tau21cut_ZvsQCD vs MC fj_tau21cut_ZvsQCD (absolute normalization)
  fj_tau21cut_ZvsQCD_WvsQCDSF_{cat}.png/pdf
    data fj_tau21cut_ZvsQCD vs MC fj_tau21cut_ZvsQCD_WvsQCDSF_nominal (+ variations)
  fj_tau21cut_ZvsQCD_ZvsQCDSF_{cat}.png/pdf
    data fj_tau21cut_ZvsQCD vs MC fj_tau21cut_ZvsQCD_ZvsQCDSF_nominal (+ variations)

Each of the 5 kinds above is also produced in a second, "_normToData" variant
(e.g. fj_tau21cut_WvsQCD_noSF_normToData_{cat}.png/pdf) where the MC total is
rescaled to match the data yield per category instead of the default
normalization (absolute lumi scale for the noSF plots, plain-MC yield for the
SF plots) -- the classic shape-only comparison.

The uncertainty band on the "after SF" plots combines (in quadrature):
  - the nominal MC's own statistical uncertainty
  - for each systematic source (stat, pileup, sf_btag, sf_partonshower_isr,
    sf_partonshower_fsr, JES, JER): 0.5*|up - down|, with each up/down
    histogram independently rescaled to the same plain-MC target yield.
"""
import argparse
from pathlib import Path

import cloudpickle as pickle
import hist
import lz4.frame
import matplotlib.pyplot as plt
import numpy as np

DATA_SAMPLES = {"EGamma", "Muon"}
CATEGORIES = {
    "TT_boosted":    r"$t\bar{t}$ boosted",
    "zjets_boosted": r"$Z$+jets boosted",
}


# ── I/O ──────────────────────────────────────────────────────────────────────

def load_coffea(path):
    with lz4.frame.open(path, "rb") as f:
        return pickle.load(f)


def grouped_cat_values(coffea, varname, want_data, cat):
    """Sum per-bin content of `varname`'s nominal-variation, `cat`-category
    slice over datasets in the requested group (data or MC).

    Extracts plain numpy arrays instead of adding Hist objects: some samples
    name the fatjet-collection axis differently (e.g. 'candidate_boost_tau21cut'
    vs 'candidate_boost_tau21cut_lead') even though the binning is identical,
    and boost-histogram refuses to merge histograms whose axis names differ.
    Working with values()/variances() by position sidesteps that entirely."""
    total_v, total_var, edges = None, None, None
    for ds_name, subd in coffea["variables"][varname].items():
        is_data = ds_name in DATA_SAMPLES
        if is_data != want_data:
            continue
        for h in subd.values():
            s = h[{"variation": hist.loc("nominal"), "cat": hist.loc(cat)}]
            v, var = s.values(), s.variances()
            if edges is None:
                edges = s.axes[0].edges
            if total_v is None:
                total_v, total_var = v.copy(), var.copy()
            else:
                total_v += v
                total_var += var
    return total_v, total_var, edges


def discover_sources(coffea, prefix):
    """Find systematic source names for a *_{source}_up/_down family of
    histograms sharing `prefix` (e.g. 'fj_tau21cut_WvsQCD_WvsQCDSF_')."""
    sources = set()
    for key in coffea["variables"]:
        if not key.startswith(prefix):
            continue
        suffix = key[len(prefix):]
        if suffix.endswith("_up"):
            sources.add(suffix[:-3])
        elif suffix.endswith("_down"):
            sources.add(suffix[:-5])
    return sorted(sources)


def chi2_ndof(data_v, mc_v, data_var, mc_var, extra_dof=0):
    """Chi2 between data and MC using combined (data stat + mc stat/syst)
    variance per bin. `extra_dof` subtracts degrees of freedom used up by
    normalizing the MC total to the data total (1 dof for norm-to-data)."""
    sigma2 = data_var + mc_var
    mask = sigma2 > 0
    chi2 = np.sum((data_v[mask] - mc_v[mask]) ** 2 / sigma2[mask])
    ndof = int(mask.sum()) - extra_dof
    return chi2, ndof


# ── drawing helpers ───────────────────────────────────────────────────────────

def _stairs_x(edges):
    return np.concatenate([[edges[0]], np.repeat(edges[1:-1], 2), [edges[-1]]])


def stairs_line(ax, edges, vals, **kw):
    ax.plot(_stairs_x(edges), np.repeat(vals, 2), **kw)


def stairs_band(ax, edges, lo, hi, **kw):
    ax.fill_between(_stairs_x(edges), np.repeat(lo, 2), np.repeat(hi, 2), **kw)


def draw_dist(ax, edges, data_v, mc_v, mc_color, mc_label, title, chi2_text=None):
    x      = 0.5 * (edges[:-1] + edges[1:])
    x_half = 0.5 * (edges[1:] - edges[:-1])
    stairs_band(ax, edges, np.zeros(len(edges) - 1), mc_v, color=mc_color, alpha=0.40)
    stairs_line(ax, edges, mc_v, color=mc_color, lw=1.4, label=mc_label)
    data_err = np.sqrt(np.clip(data_v, 0, None))
    ax.errorbar(x, data_v, xerr=x_half, yerr=data_err,
                fmt="ko", ms=3.5, lw=1.2, capsize=2, label="Data", zorder=5)
    ax.set_xlim(edges[0], edges[-1])
    ymax = max(np.max(mc_v), np.max(data_v + data_err))
    ax.set_ylim(0, ymax * 1.15)
    ax.set_ylabel("Events", fontsize=10)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.legend(fontsize=9, loc="upper right")
    if chi2_text is not None:
        ax.text(0.03, 0.95, chi2_text, transform=ax.transAxes,
                fontsize=9, va="top", ha="left",
                bbox=dict(boxstyle="round", fc="white", ec="0.7", alpha=0.85))


def draw_ratio(ax, edges, data_v, mc_v, sigma_mc, band_color, band_label, xlabel):
    x      = 0.5 * (edges[:-1] + edges[1:])
    x_half = 0.5 * (edges[1:] - edges[:-1])
    mask     = (mc_v > 0) & (data_v > 0)
    ratio    = np.where(mask, data_v / mc_v, np.nan)
    data_err = np.where(mask, np.sqrt(np.clip(data_v, 0, None)) / mc_v, 0.)
    mc_band  = np.where(mask, sigma_mc / mc_v, 0.)
    stairs_band(ax, edges, 1. - mc_band, 1. + mc_band, color=band_color, alpha=0.40, label=band_label)
    ax.axhline(1., color="gray", lw=0.8, ls="--")
    ax.errorbar(x, ratio, xerr=x_half, yerr=data_err, fmt="ko", ms=3.5, lw=1.2, capsize=2,
                label="Data stat.", zorder=5)
    ax.set_xlim(edges[0], edges[-1])
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel("Data / MC", fontsize=10)
    ax.legend(fontsize=8, loc="best")
    finite = ratio[np.isfinite(ratio)]
    if len(finite):
        margin = max(0.30, 1.3 * np.nanmax(np.abs(finite - 1)))
        ax.set_ylim(max(0., 1. - margin), 1. + margin)


def save_figure(fig, outdir, basename):
    outdir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        path = outdir / f"{basename}.{ext}"
        fig.savefig(path, bbox_inches="tight", dpi=150)
        print(f"Saved: {path}")
    plt.close(fig)


# ── plot builders ─────────────────────────────────────────────────────────────

def make_nosf_plot(coffea, data_varname, cat, cat_label, xlabel, outdir, basename, norm_to_data=False):
    data_v, _,       edges = grouped_cat_values(coffea, data_varname, want_data=True,  cat=cat)
    mc_v,   mc_var,  _     = grouped_cat_values(coffea, data_varname, want_data=False, cat=cat)

    if norm_to_data:
        scale  = data_v.sum() / mc_v.sum() if mc_v.sum() > 0 else 1.0
        mc_v   = mc_v * scale
        mc_var = mc_var * scale ** 2
        mc_label  = "MC (norm. to data)"
        name_sfx  = "_normToData"
    else:
        mc_label = "MC"
        name_sfx = ""
    sigma_mc = np.sqrt(np.clip(mc_var, 0, None))

    chi2_text = None
    if norm_to_data:
        chi2, ndof = chi2_ndof(data_v, mc_v, data_v, mc_var, extra_dof=1)
        chi2_text = fr"$\chi^2$/ndof = {chi2:.1f} / {ndof}"

    fig, axes = plt.subplots(2, 1, figsize=(6.5, 7),
                              gridspec_kw={"height_ratios": [3, 1.3]},
                              layout="constrained")
    fig.suptitle(f"{cat_label} — no WvsQCD/ZvsQCD SF", fontsize=12, fontweight="bold")
    draw_dist(axes[0], edges, data_v, mc_v, mc_color="dimgray", mc_label=mc_label, title="",
              chi2_text=chi2_text)
    draw_ratio(axes[1], edges, data_v, mc_v, sigma_mc,
               band_color="gray", band_label="MC stat. unc.", xlabel=xlabel)

    save_figure(fig, outdir, f"{basename}{name_sfx}_{cat}")


def make_sf_plot(coffea, data_varname, sf_prefix, cat, cat_label, xlabel, outdir, basename, norm_to_data=False):
    sources = discover_sources(coffea, sf_prefix)

    data_v, _, edges = grouped_cat_values(coffea, data_varname, want_data=True, cat=cat)

    if norm_to_data:
        target   = data_v.sum()
        mc_label = "MC + SF (norm. to data)"
        name_sfx = "_normToData"
    else:
        plain_v, _, _ = grouped_cat_values(coffea, data_varname, want_data=False, cat=cat)
        target   = plain_v.sum()
        mc_label = "MC + SF (norm. to plain MC)"
        name_sfx = ""

    nom_v_raw, nom_var_raw, _ = grouped_cat_values(coffea, sf_prefix + "nominal", want_data=False, cat=cat)
    scale_nom = target / nom_v_raw.sum() if nom_v_raw.sum() > 0 else 1.0
    central   = nom_v_raw * scale_nom
    stat_var  = nom_var_raw * scale_nom ** 2

    sigma_sq = stat_var.copy()
    for src in sources:
        up_v,   _, _ = grouped_cat_values(coffea, f"{sf_prefix}{src}_up",   want_data=False, cat=cat)
        down_v, _, _ = grouped_cat_values(coffea, f"{sf_prefix}{src}_down", want_data=False, cat=cat)
        scale_up   = target / up_v.sum()   if up_v.sum()   > 0 else 1.0
        scale_down = target / down_v.sum() if down_v.sum() > 0 else 1.0
        up_scaled   = up_v   * scale_up
        down_scaled = down_v * scale_down
        sigma_sq += (0.5 * np.abs(up_scaled - down_scaled)) ** 2

    sigma_total = np.sqrt(sigma_sq)

    chi2_text = None
    if norm_to_data:
        chi2, ndof = chi2_ndof(data_v, central, data_v, sigma_sq, extra_dof=1)
        chi2_text = fr"$\chi^2$/ndof = {chi2:.1f} / {ndof}"

    fig, axes = plt.subplots(2, 1, figsize=(6.5, 7),
                              gridspec_kw={"height_ratios": [3, 1.3]},
                              layout="constrained")
    fig.suptitle(f"{cat_label} — with SF ({len(sources)} syst. sources)",
                 fontsize=12, fontweight="bold")
    draw_dist(axes[0], edges, data_v, central, mc_color="steelblue",
              mc_label=mc_label, title="", chi2_text=chi2_text)
    draw_ratio(axes[1], edges, data_v, central, sigma_total,
               band_color="orange", band_label="MC stat. ⊕ SF unc.", xlabel=xlabel)

    save_figure(fig, outdir, f"{basename}{name_sfx}_{cat}")


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--coffea", default="output_boosted_test/output_all.coffea")
    parser.add_argument("--outdir", default="output_boosted_test/plots")
    args = parser.parse_args()

    print(f"Loading {args.coffea} ...")
    coffea = load_coffea(args.coffea)
    outdir = Path(args.outdir)

    for cat, cat_label in CATEGORIES.items():
        print(f"\n=== {cat} ===")

        for norm_to_data in (False, True):
            make_nosf_plot(
                coffea, "fj_tau21cut_WvsQCD", cat, cat_label,
                xlabel="fatjet WvsQCD score", outdir=outdir,
                basename="fj_tau21cut_WvsQCD_noSF", norm_to_data=norm_to_data,
            )
            make_sf_plot(
                coffea, "fj_tau21cut_WvsQCD", "fj_tau21cut_WvsQCD_WvsQCDSF_",
                cat, cat_label, xlabel="fatjet WvsQCD score", outdir=outdir,
                basename="fj_tau21cut_WvsQCD_SF", norm_to_data=norm_to_data,
            )

            make_nosf_plot(
                coffea, "fj_tau21cut_ZvsQCD", cat, cat_label,
                xlabel="fatjet ZvsQCD score", outdir=outdir,
                basename="fj_tau21cut_ZvsQCD_noSF", norm_to_data=norm_to_data,
            )
            make_sf_plot(
                coffea, "fj_tau21cut_ZvsQCD", "fj_tau21cut_ZvsQCD_WvsQCDSF_",
                cat, cat_label, xlabel="fatjet ZvsQCD score", outdir=outdir,
                basename="fj_tau21cut_ZvsQCD_WvsQCDSF", norm_to_data=norm_to_data,
            )
            make_sf_plot(
                coffea, "fj_tau21cut_ZvsQCD", "fj_tau21cut_ZvsQCD_ZvsQCDSF_",
                cat, cat_label, xlabel="fatjet ZvsQCD score", outdir=outdir,
                basename="fj_tau21cut_ZvsQCD_ZvsQCDSF", norm_to_data=norm_to_data,
            )


if __name__ == "__main__":
    main()
