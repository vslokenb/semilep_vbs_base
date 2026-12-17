import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from coffea.util import load

COFFEA_FILE = "/afs/cern.ch/work/j/jinw/public/semilep_vbs_base/Pocket/run3/output_boosted_tagger/output_all.coffea"
OUT_DIR = "/afs/cern.ch/work/j/jinw/public/semilep_vbs_base/Pocket/run3/output_boosted_tagger/plots_2d"
os.makedirs(OUT_DIR, exist_ok=True)

HISTS = [
    ("fj_matched_W_WvsQCD_ZvsQCD", "Gen-matched W fatjet", "candidate_boost_matched_W"),
    ("fj_matched_Z_WvsQCD_ZvsQCD", "Gen-matched Z fatjet", "candidate_boost_matched_Z"),
]

print(f"Loading {COFFEA_FILE} ...")
output = load(COFFEA_FILE)


def sum_all_samples(h_dict):
    total = None
    for datasets in h_dict.values():
        for h in datasets.values():
            total = h if total is None else (total + h)
    return total



for hist_name, title, coll in HISTS:
    print(f"\nProcessing {hist_name} ...")

    h_dict = output["variables"][hist_name]
    h = sum_all_samples(h_dict)

    wax = f"{coll}.particleNetWithMass_WvsQCD"
    zax = f"{coll}.particleNetWithMass_ZvsQCD"
    score_axes = {wax, zax}
    sum_axes = [ax.name for ax in h.axes if ax.name not in score_axes]

    h2d = h
    for ax in sum_axes:
        h2d = h2d[{ax: sum}]

    # axis 0 = WvsQCD, axis 1 = ZvsQCD
    vals = h2d.values()
    xedges = h2d.axes[0].edges   # WvsQCD edges
    yedges = h2d.axes[1].edges   # ZvsQCD edges
    xlabel = h2d.axes[0].label or "WvsQCD"
    ylabel = h2d.axes[1].label or "ZvsQCD"

    # ── figure 1: 2D log-scale colormap ──────────────────────────────────────
    fig1, ax1 = plt.subplots(figsize=(7, 5))
    finite = vals[vals > 0]
    norm = matplotlib.colors.LogNorm(vmin=finite.min(), vmax=finite.max()) if finite.size else None
    im = ax1.pcolormesh(xedges, yedges, np.where(vals > 0, vals, np.nan).T,
                        cmap="viridis", norm=norm)
    fig1.colorbar(im, ax=ax1, label="Events (log)")
    ax1.set_xlabel(xlabel)
    ax1.set_ylabel(ylabel)
    ax1.set_title(f"{title}\n(log scale)")
    fig1.tight_layout()
    p = os.path.join(OUT_DIR, f"{hist_name}_2d.png")
    fig1.savefig(p, dpi=150)
    plt.close(fig1)
    print(f"  Saved: {p}")

    # ── 1D projections and conditional slices ────────────────────────────────
    # vals shape: (nW, nZ); xedges=WvsQCD, yedges=ZvsQCD
    w_centers = (xedges[:-1] + xedges[1:]) / 2
    z_centers = (yedges[:-1] + yedges[1:]) / 2

    # marginals
    vals_w = vals.sum(axis=1)   # sum over ZvsQCD bins → shape (nW,)
    vals_z = vals.sum(axis=0)   # sum over WvsQCD bins → shape (nZ,)

    # conditional slices via numpy boolean masking
    z_high = z_centers >= 0.5
    z_low  = z_centers <  0.5
    w_high = w_centers >= 0.5
    w_low  = w_centers <  0.5

    vals_w_zhigh = vals[:, z_high].sum(axis=1)
    vals_w_zlow  = vals[:, z_low ].sum(axis=1)
    vals_z_whigh = vals[w_high, :].sum(axis=0)
    vals_z_wlow  = vals[w_low,  :].sum(axis=0)

    def draw(ax, v, edges, label, color):
        s = v.sum()
        v = v / s if s > 0 else v
        ax.stairs(v, edges, label=label, color=color, linewidth=1.5)

    fig2, axes2 = plt.subplots(2, 2, figsize=(12, 8))
    fig2.suptitle(title, fontsize=12)

    # Top-left: WvsQCD marginal
    ax = axes2[0, 0]
    draw(ax, vals_w, xedges, label="all", color="steelblue")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Normalised events")
    ax.set_title("WvsQCD (integrated over ZvsQCD)")
    ax.legend()

    # Top-right: ZvsQCD marginal
    ax = axes2[0, 1]
    draw(ax, vals_z, yedges, label="all", color="darkorange")
    ax.set_xlabel(ylabel)
    ax.set_ylabel("Normalised events")
    ax.set_title("ZvsQCD (integrated over WvsQCD)")
    ax.legend()

    # Bottom-left: WvsQCD split by ZvsQCD threshold
    ax = axes2[1, 0]
    draw(ax, vals_w_zhigh, xedges, label="ZvsQCD ≥ 0.5", color="crimson")
    draw(ax, vals_w_zlow,  xedges, label="ZvsQCD < 0.5",  color="royalblue")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Normalised events")
    ax.set_title("WvsQCD | ZvsQCD threshold")
    ax.legend()

    # Bottom-right: ZvsQCD split by WvsQCD threshold
    ax = axes2[1, 1]
    draw(ax, vals_z_whigh, yedges, label="WvsQCD ≥ 0.5", color="crimson")
    draw(ax, vals_z_wlow,  yedges, label="WvsQCD < 0.5",  color="royalblue")
    ax.set_xlabel(ylabel)
    ax.set_ylabel("Normalised events")
    ax.set_title("ZvsQCD | WvsQCD threshold")
    ax.legend()

    fig2.tight_layout()
    p2 = os.path.join(OUT_DIR, f"{hist_name}_1d.png")
    fig2.savefig(p2, dpi=150)
    plt.close(fig2)
    print(f"  Saved: {p2}")

print("\nDone.")
