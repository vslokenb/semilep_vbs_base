# plot_deepmet_xy_closure.py
#
# Closure of the DeepMET (ResolutionTune) xy correction: <px>, <py> vs npvsGood for
# merged data and merged MC, before (deepmet_resolution_tune_p{x,y}_vs_nPVGood) and
# after (deepmet_resolution_tune_xycorr_p{x,y}_vs_nPVGood) the correction, from an
# output of config_METcorr_applied_2024.py.
#
# Usage (PocketCoffea env):
#   python plot_deepmet_xy_closure.py -i output_METcorr_applied_2024/output_all.coffea \
#       -o output_METcorr_applied_2024/plots/deepmet_xy_closure
import argparse, os
import numpy as np
from coffea.util import load
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mplhep as hep
from derive_deepmet_xy_corrections import merged_2d, profile, fit_points

HISTS = {
    "uncorr": "deepmet_resolution_tune_{c}_vs_nPVGood",
    "corr":   "deepmet_resolution_tune_xycorr_{c}_vs_nPVGood",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-i", "--input", required=True)
    ap.add_argument("-o", "--outdir", required=True)
    ap.add_argument("--category", default="zjets_mu_reference")
    ap.add_argument("--year-label", default="2024")
    ap.add_argument("--min-neff", type=float, default=100.0, help="hide npvsGood bins with fewer effective entries")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    o = load(args.input)

    plt.style.use(hep.style.CMS)
    lines = ["# npvsGood | " + " | ".join(f"{s}_{c}_{dt} err" for c in ("px", "py") for s in ("uncorr", "corr") for dt in ("data", "mc"))]
    table = {}
    for comp in ("px", "py"):
        prof = {}
        for step, hn in HISTS.items():
            for dt, is_mc in (("data", False), ("mc", True)):
                vals, var, axes = merged_2d(o, hn.format(c=comp), args.category, is_mc)
                mean, err, sumw, neff, _ = profile(vals, var, axes)
                edges = axes[0].edges
                x, filled = fit_points(edges, mean, neff)
                prof[(step, dt)] = dict(x=x, mean=mean, err=err, sel=filled & (neff >= args.min_neff))
                table[(step, comp, dt)] = (mean, err)

        fig, (ax, rax) = plt.subplots(2, 1, figsize=(10, 10), gridspec_kw={"height_ratios": [3, 1]}, sharex=True)
        for dt, lab, col, mk in (("data", "Data", "black", "o"), ("mc", "MC (DY)", "tab:orange", "s")):
            for step, fill, alpha, txt in (("uncorr", "none", 0.5, "uncorrected"), ("corr", col, 1.0, "corrected")):
                p = prof[(step, dt)]; s = p["sel"]
                ax.errorbar(p["x"][s], p["mean"][s], yerr=p["err"][s], fmt=mk, mfc=fill, mec=col, color=col,
                            alpha=alpha, ms=5, label=f"{lab}, {txt}")
        for step, fill, txt in (("uncorr", "none", "uncorrected"), ("corr", "black", "corrected")):
            d, m = prof[(step, "data")], prof[(step, "mc")]
            s = d["sel"] & m["sel"]
            rax.errorbar(d["x"][s], d["mean"][s] - m["mean"][s], yerr=np.hypot(d["err"][s], m["err"][s]),
                         fmt="o", mfc=fill, mec="black", color="black", ms=4, alpha=1.0 if step == "corr" else 0.5, label=txt)
        ax.axhline(0, color="gray", ls="--", lw=1); rax.axhline(0, color="gray", ls="--", lw=1)
        ax.set_ylabel(fr"$\langle p_{{{comp[1]}}}^{{miss}} \rangle$ DeepMET res. tune [GeV]")
        ax.legend(title=args.category, fontsize=16, ncol=2)
        ax.set_ylim(ax.get_ylim()[0], ax.get_ylim()[1] + 0.35 * np.diff(ax.get_ylim())[0])
        hep.cms.label("Preliminary", data=True, ax=ax, rlabel=args.year_label)
        rax.set_ylabel("Data - MC\n[GeV]"); rax.set_xlabel(r"$N_{PV}^{good}$"); rax.legend(fontsize=13)
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(f"{args.outdir}/deepmet_{comp}_vs_npvsGood_closure.{ext}")
        plt.close(fig)

    x = edges[:-1]
    for i in range(len(x)):
        row = " | ".join(f"{table[(s, c, dt)][0][i]:7.3f} {table[(s, c, dt)][1][i]:6.3f}"
                         for c in ("px", "py") for s in ("uncorr", "corr") for dt in ("data", "mc"))
        lines.append(f"{np.ceil(x[i] - 1e-9):4.0f} | {row}")
    with open(f"{args.outdir}/deepmet_xy_closure_profiles.txt", "w") as f:
        f.write("\n".join(lines) + "\n")
    print("closure plots and table in", args.outdir)


if __name__ == "__main__":
    main()
