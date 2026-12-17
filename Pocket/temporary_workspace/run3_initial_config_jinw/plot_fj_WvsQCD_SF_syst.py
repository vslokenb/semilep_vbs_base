#!/usr/bin/env python3
"""
Plot SF vs tagger score/tau21 with systematic uncertainty panels.

Produces:
  WvsQCD SF (inclusive tau21), per fjtype and msd bin:
    fj_WvsQCD_SF_syst_{fjtype}_msd{lo}to{hi}.pdf
  WvsQCD SF (tau21 < 0.45 cut), per fjtype and msd bin:
    fj_WvsQCD_SF_syst_{fjtype}_msd{lo}to{hi}_tau21cut.pdf
  tau21 SF, one file:
    fj_tau21_SF_syst.pdf
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

SYST_ORDER = ["stat", "pileup", "sf_btag", "sf_partonshower_isr",
              "sf_partonshower_fsr", "JES", "JEC"]

SYST_LABELS = {
    "stat":                r"Statistical",
    "pileup":              r"Pileup",
    "sf_btag":             r"$b$-tag SF",
    "sf_partonshower_isr": r"PS ISR",
    "sf_partonshower_fsr": r"PS FSR",
    "JES":                 r"JES (AK8)",
    "JEC":                 r"JER (AK8)",
}

SYST_COLORS = {
    "stat":                "dimgray",
    "pileup":              "#1f77b4",
    "sf_btag":             "#ff7f0e",
    "sf_partonshower_isr": "#2ca02c",
    "sf_partonshower_fsr": "#d62728",
    "JES":                 "#9467bd",
    "JEC":                 "#8c564b",
}


# ── WvsQCD SF JSON accessors ──────────────────────────────────────────────────

def get_msd_edges(clib):
    content   = clib["corrections"][0]["data"]["content"]
    syst_node = next(c["value"] for c in content if c["key"] == "nominal")
    fj_node   = next(c["value"] for c in syst_node["content"] if c["key"] == "matched")
    return np.array(fj_node["edges"])


def get_wvsqcd_binning(clib, syst_key, fjtype, msd_idx):
    content   = clib["corrections"][0]["data"]["content"]
    syst_node = next(c["value"] for c in content if c["key"] == syst_key)
    fj_node   = next(c["value"] for c in syst_node["content"] if c["key"] == fjtype)
    node      = fj_node["content"][msd_idx]
    return np.array(node["edges"]), np.array(node["content"])


# ── tau21 SF JSON accessors ───────────────────────────────────────────────────

def get_tau21_binning(t21_clib, fjtype, syst_key):
    content   = t21_clib["corrections"][0]["data"]["content"]
    syst_node = next(c["value"] for c in content if c["key"] == syst_key)
    fj_node   = next(c["value"] for c in syst_node["content"] if c["key"] == fjtype)
    return np.array(fj_node["edges"]), np.array(fj_node["content"])


# ── Drawing helpers ───────────────────────────────────────────────────────────

def stairs_line(ax, edges, vals, **kw):
    x = np.concatenate([[edges[0]], np.repeat(edges[1:-1], 2), [edges[-1]]])
    ax.plot(x, np.repeat(vals, 2), **kw)


def stairs_band(ax, edges, lo, hi, **kw):
    x  = np.concatenate([[edges[0]], np.repeat(edges[1:-1], 2), [edges[-1]]])
    ax.fill_between(x, np.repeat(lo, 2), np.repeat(hi, 2), **kw)


def _make_syst_figure(title, edges, sf_nom, sf_stat_up, sf_stat_down,
                      syst_bands, outpath, xlabel="Score"):
    n_syst = len(SYST_ORDER)
    ncols  = 4
    nrows  = (n_syst + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 4, nrows * 3.5), sharey=False)
    axes = axes.flatten()
    sigma_stat = 0.5 * np.abs(sf_stat_up - sf_stat_down)

    for ax, syst in zip(axes, SYST_ORDER):
        color = SYST_COLORS[syst]
        sf_up, sf_dn = syst_bands[syst]
        sigma_syst   = 0.5 * np.abs(sf_up - sf_dn)

        stairs_band(ax, edges, sf_nom - sigma_stat, sf_nom + sigma_stat,
                    color="dimgray", alpha=0.20, label="stat")
        stairs_band(ax, edges, sf_dn, sf_up, color=color, alpha=0.35, label=SYST_LABELS[syst])
        stairs_line(ax, edges, sf_nom, color="black", lw=1.5, zorder=5)

        ax.axhline(1, color="gray", ls="--", lw=0.8)
        ax.set_xlabel(xlabel, fontsize=10)
        ax.set_ylabel("Scale factor", fontsize=10)
        ax.set_title(SYST_LABELS[syst], fontsize=11, color=color, fontweight="bold")
        ax.set_xlim(edges[0], edges[-1])
        ax.legend(fontsize=8, loc="best")

        all_vals = np.concatenate([sf_nom, sf_up, sf_dn])
        margin = max(0.15, 0.4 * np.nanstd(all_vals))
        ax.set_ylim(np.nanmin(all_vals) - margin, np.nanmax(all_vals) + margin)

    for ax in axes[n_syst:]:
        ax.set_visible(False)

    fig.suptitle(title, fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(outpath, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {outpath}")


# ── Per-JSON WvsQCD SF syst plots ─────────────────────────────────────────────

def make_wvsqcd_syst_plots(clib, outdir, suffix=""):
    """Produce syst figures for all fjtype × msd_bin combinations."""
    msd_edges = get_msd_edges(clib)
    n_msd     = len(msd_edges) - 1

    for msd_idx in range(n_msd):
        msd_lo    = msd_edges[msd_idx]
        msd_hi    = msd_edges[msd_idx + 1]
        msd_label = f"$m_{{SD}}$ [{int(msd_lo)}, {int(msd_hi)}] GeV"
        msd_tag   = f"msd{int(msd_lo)}to{int(msd_hi)}"
        if suffix:
            msd_tag += f"_{suffix}"

        for fjtype in ("matched", "unmatched"):
            edges, sf_nom       = get_wvsqcd_binning(clib, "nominal",   fjtype, msd_idx)
            _,     sf_stat_up   = get_wvsqcd_binning(clib, "stat_up",   fjtype, msd_idx)
            _,     sf_stat_down = get_wvsqcd_binning(clib, "stat_down", fjtype, msd_idx)

            syst_bands = {}
            for syst in SYST_ORDER:
                if syst == "stat":
                    syst_bands["stat"] = (sf_stat_up, sf_stat_down)
                else:
                    _, sf_up = get_wvsqcd_binning(clib, f"{syst}_up",   fjtype, msd_idx)
                    _, sf_dn = get_wvsqcd_binning(clib, f"{syst}_down", fjtype, msd_idx)
                    syst_bands[syst] = (sf_up, sf_dn)

            title_sfx = " (tau21 < 0.45)" if suffix == "tau21cut" else ""
            _make_syst_figure(
                f"WvsQCD SF{title_sfx} — {fjtype} — {msd_label}",
                edges, sf_nom, sf_stat_up, sf_stat_down, syst_bands,
                outdir / f"fj_WvsQCD_SF_syst_{fjtype}_{msd_tag}.pdf",
                xlabel="WvsQCD score",
            )


# ── tau21 SF syst plot ────────────────────────────────────────────────────────

def make_tau21_syst_plot(t21_clib, outdir):
    fj_labels = {"matched": "matched", "unmatched": "unmatched"}
    for fjtype, fj_label in fj_labels.items():
        edges, sf_nom     = get_tau21_binning(t21_clib, fjtype, "nominal")
        _,     sf_stat_up = get_tau21_binning(t21_clib, fjtype, "stat_up")
        _,     sf_stat_dn = get_tau21_binning(t21_clib, fjtype, "stat_down")

        syst_bands = {}
        for syst in SYST_ORDER:
            if syst == "stat":
                syst_bands["stat"] = (sf_stat_up, sf_stat_dn)
            else:
                _, sf_up = get_tau21_binning(t21_clib, fjtype, f"{syst}_up")
                _, sf_dn = get_tau21_binning(t21_clib, fjtype, f"{syst}_down")
                syst_bands[syst] = (sf_up, sf_dn)

        _make_syst_figure(
            fr"$\tau_{{21}}$ SF ({fj_label}) systematic uncertainties",
            edges, sf_nom, sf_stat_up, sf_stat_dn, syst_bands,
            outdir / f"fj_tau21_SF_syst_{fjtype}.pdf",
            xlabel=r"$\tau_{21}$",
        )


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sf-json",          default="output_boosted_control/fj_WvsQCD_SF.json")
    parser.add_argument("--sf-json-tau21cut",
                        default="output_boosted_control/fj_WvsQCD_SF_tau21cut.json")
    parser.add_argument("--tau21sf-json",     default="output_boosted_control/fj_tau21_SF.json")
    parser.add_argument("--outdir",           default="output_boosted_control")
    args = parser.parse_args()

    with open(args.sf_json)          as f: clib_incl = json.load(f)
    with open(args.sf_json_tau21cut) as f: clib_cut  = json.load(f)
    with open(args.tau21sf_json)     as f: t21_clib  = json.load(f)

    outdir = Path(args.outdir)

    print("=== WvsQCD SF (inclusive tau21) ===")
    make_wvsqcd_syst_plots(clib_incl, outdir, suffix="")

    print("=== WvsQCD SF (tau21 < 0.45 cut) ===")
    make_wvsqcd_syst_plots(clib_cut, outdir, suffix="tau21cut")

    print("=== tau21 SF ===")
    make_tau21_syst_plot(t21_clib, outdir)


if __name__ == "__main__":
    main()
