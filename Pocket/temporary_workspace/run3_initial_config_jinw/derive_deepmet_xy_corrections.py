# derive_deepmet_xy_corrections.py
#
# Derive DeepMET (ResolutionTune) x/y offset corrections vs the number of good
# primary vertices from a merged PocketCoffea output containing the 2D histograms
#   deepmet_resolution_tune_px_vs_nPVGood, deepmet_resolution_tune_py_vs_nPVGood
# (axes: cat, variation, PV.npvsGood, events.DeepMETResolutionTune_p{x,y}).
#
# For merged MC and merged data separately, the mean px and py are computed in each
# npvsGood bin (profile of the 2D distribution, using bin centres of px/py), compared
# in plots, and written to a correctionlib JSON:
#   correction "DeepMETResolutionTune_xy_offset"          (smoothed: polynomial fit, default)
#   correction "DeepMETResolutionTune_xy_offset_binned"   (raw bin-by-bin means, cross-check)
#     inputs:  datatype ("data"/"mc"), component ("px"/"py"), npvsGood (real)
#     output:  <p_x,y> in GeV, to be SUBTRACTED from DeepMETResolutionTune_p{x,y}
#   Smoothed: polynomial in npvsGood (degree and fit range per curve, --degrees,
#   --fit-ranges), weighted by 1/err^2; optionally a straight line above a given npvsGood
#   (--linear-tails, continuous with the polynomial, slope fitted to the points). Outside its fit range a curve is extrapolated
#   linearly with the value and slope of the polynomial at the range edge. The result
#   is stored on the original npvsGood binning of the 2D histograms (each bin gets the
#   curve at the integer npvsGood it holds); npvsGood beyond the last bin uses the last bin (clamp).
#   Binned: npvsGood outside the histogram range is clamped to the first/last bin;
#   bins with effective entries < --min-neff take the value of the nearest good bin.
#   Each bin [i, i+1) holds the integer npvsGood = i, so the fit points sit at i. With
#   integer-aligned Regular edges a value can be rounded into the bin below (an empty
#   bin followed by a doubled one); such a doubled bin is placed at i + 0.5.
#
# Usage (PocketCoffea env):
#   python derive_deepmet_xy_corrections.py -i output_METcorr_2024/output_all.coffea \
#       -o output_METcorr_2024/deepmet_xy --category zjets_mu_reference
import argparse, json, os
import numpy as np
import correctionlib.schemav2 as cs
from coffea.util import load
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mplhep as hep

HISTS = {"px": "deepmet_resolution_tune_px_vs_nPVGood", "py": "deepmet_resolution_tune_py_vs_nPVGood"}


def merged_2d(o, hname, cat, is_mc):
    """Sum the 2D (npvsGood x p) histogram over all MC or all data datasets."""
    vals = var = None
    for sample, dd in o["variables"][hname].items():
        for ds, h in dd.items():
            meta = o["datasets_metadata"]["by_dataset"][ds]
            if (meta["isMC"] in (True, "True")) != is_mc:
                continue
            hc = h[{"cat": cat, "variation": "nominal"}]
            v, w2 = hc.values(flow=True), hc.variances(flow=True)
            vals = v if vals is None else vals + v
            var = w2 if var is None else var + w2
            axes = hc.axes
    return vals, var, axes


def profile(vals, var, axes):
    """Weighted mean of p (2nd axis) and its error in each npvsGood bin (in-range bins only).
    Returns mean, err, sumw, neff (per npvsGood bin) and the fraction of weight in p overflow."""
    pc = axes[1].centers
    v = vals[1:-1, 1:-1]           # drop npvsGood and p under/overflow
    w2 = var[1:-1, 1:-1]
    sumw = v.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = (v * pc).sum(axis=1) / sumw
        rms2 = (v * (pc - mean[:, None]) ** 2).sum(axis=1) / sumw
        neff = sumw ** 2 / w2.sum(axis=1)
        err = np.sqrt(rms2 / neff)
    p_flow = (vals[1:-1, 0].sum() + vals[1:-1, -1].sum()) / vals[1:-1, :].sum()
    return mean, err, sumw, neff, p_flow


def fill_low_stat(mean, neff, min_neff):
    """Replace bins with neff < min_neff by the value of the nearest good bin."""
    good = np.where(np.isfinite(mean) & (neff >= min_neff))[0]
    out = mean.copy()
    for i in range(len(mean)):
        if i not in good:
            out[i] = mean[good[np.argmin(np.abs(good - i))]]
    return out, good


def fit_points(edges, mean, neff):
    """x positions of the profile points: integer npvsGood value of each bin, or the
    midpoint when the next bin is empty (its content was rounded into this bin)."""
    # integer npvsGood held by each bin: works for [i, i+1) and [i-0.5, i+0.5) binnings
    x = np.ceil(edges[:-1] - 1e-9).astype(float)
    filled = np.isfinite(mean) & (neff > 0)
    for i in range(len(x) - 1):
        if filled[i] and not filled[i + 1]:
            x[i] += 0.5
    return x, filled


def poly_fit(x, mean, err, filled, deg, lo, hi):
    sel = filled & (x >= lo) & (x <= hi) & (err > 0)
    p = np.polyfit(x[sel], mean[sel], deg, w=1.0 / err[sel])
    chi2 = float(np.sum(((np.polyval(p, x[sel]) - mean[sel]) / err[sel]) ** 2))
    return p, chi2, int(sel.sum() - deg - 1)


def smooth_curve(p, lo, hi, x, tail=None):
    """Polynomial p inside [lo, hi]; linear extrapolation (value and slope at the edge) outside.
    tail = (x0, a, b): for x >= x0 use the straight line a + b*(x - x0) instead (also beyond hi)."""
    x = np.asarray(x, dtype=float)
    dp = np.polyder(p)
    y = np.polyval(p, np.clip(x, lo, hi))
    y = np.where(x < lo, np.polyval(p, lo) + np.polyval(dp, lo) * (x - lo), y)
    y = np.where(x > hi, np.polyval(p, hi) + np.polyval(dp, hi) * (x - hi), y)
    if tail is not None:
        x0, a, b = tail
        y = np.where(x >= x0, a + b * (x - x0), y)
    return y


def linear_tail(p, x, mean, err, filled, x0, hi):
    """Straight line starting at the polynomial value at x0 (continuous), slope from a weighted
    fit to the points in [x0, hi]."""
    a = float(np.polyval(p, x0))
    sel = filled & (x >= x0) & (x <= hi) & (err > 0)
    w = 1.0 / err[sel] ** 2; dx = x[sel] - x0
    b = float(np.sum(w * dx * (mean[sel] - a)) / np.sum(w * dx * dx))
    return (float(x0), a, b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-i", "--input", required=True)
    ap.add_argument("-o", "--outdir", required=True)
    ap.add_argument("--category", default="zjets_mu_reference")
    ap.add_argument("--min-neff", type=float, default=100.0)
    ap.add_argument("--year-label", default="2024")
    ap.add_argument("--fit-ranges", nargs="*",
                    default=["data_px=1-69", "data_py=1-69", "mc_px=1-64", "mc_py=1-64"],
                    help="fit range per curve in npvsGood, e.g. mc_px=1-64")
    ap.add_argument("--linear-tails", nargs="*", default=["mc_py=45"],
                    help="replace the polynomial by a straight line above this npvsGood (continuous, slope "
                         "fitted to the points up to the fit-range end), e.g. mc_py=45")
    ap.add_argument("--degrees", nargs="*", default=["data_px=6", "data_py=2", "mc_px=3", "mc_py=3"],
                    help="polynomial degree per curve, e.g. data_px=6 mc_px=3")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    o = load(args.input)
    res = {}
    for comp, hname in HISTS.items():
        for dt, is_mc in (("data", False), ("mc", True)):
            vals, var, axes = merged_2d(o, hname, args.category, is_mc)
            mean, err, sumw, neff, p_flow = profile(vals, var, axes)
            filled, good = fill_low_stat(mean, neff, args.min_neff)
            res[(dt, comp)] = dict(mean=mean, err=err, sumw=sumw, neff=neff, filled=filled,
                                   good=good, p_flow=p_flow)
            npv_edges = axes[0].edges
            print(f"{dt:4s} {comp}: npvsGood bins used {len(good)}/{len(mean)} "
                  f"(range {npv_edges[good[0]]:.0f}-{npv_edges[good[-1] + 1]:.0f}), "
                  f"weight with |{comp}|>100 GeV (excluded): {p_flow:.2%}")

    # ---- polynomial fits ----------------------------------------------------
    degrees = {k: int(v) for k, v in (d.split("=") for d in args.degrees)}
    ranges = {k: tuple(float(t) for t in v.split("-")) for k, v in (d.split("=") for d in args.fit_ranges)}
    for (dt, comp), r in res.items():
        x, filled = fit_points(npv_edges, r["mean"], r["neff"])
        deg = degrees[f"{dt}_{comp}"]; lo, hi = ranges[f"{dt}_{comp}"]
        p, _, _ = poly_fit(x, r["mean"], r["err"], filled, deg, lo, hi)
        tails = {k: float(v) for k, v in (d.split("=") for d in args.linear_tails)}
        tail = linear_tail(p, x, r["mean"], r["err"], filled, tails[f"{dt}_{comp}"], hi) if f"{dt}_{comp}" in tails else None
        # chi2 of the final curve (polynomial + optional linear tail) in the fit range
        sel = filled & (x >= lo) & (x <= hi) & (r["err"] > 0)
        chi2 = float(np.sum(((smooth_curve(p, lo, hi, x[sel], tail) - r["mean"][sel]) / r["err"][sel]) ** 2))
        ndf = int(sel.sum() - (deg + 1) - (1 if tail else 0))
        # value in each original npvsGood bin: the curve at the integer npvsGood the bin holds
        smoothed = smooth_curve(p, lo, hi, np.ceil(npv_edges[:-1] - 1e-9), tail)
        r.update(x=x, fill_mask=filled, poly=p, chi2=chi2, ndf=ndf, lo=lo, hi=hi, smoothed=smoothed, tail=tail)
        tail_txt = f", linear above {tail[0]:g} (slope {tail[2]:+.4f} GeV/vertex)" if tail else ""
        print(f"fit {dt:4s} {comp}: degree {deg}, range {lo:g}-{hi:g}{tail_txt}, chi2/ndf = {chi2:.1f}/{ndf} = {chi2/ndf:.2f}")

    # ---- table ------------------------------------------------------------
    centers = 0.5 * (npv_edges[1:] + npv_edges[:-1])
    with open(f"{args.outdir}/deepmet_xy_profiles.txt", "w") as f:
        f.write("# npvsGood_low npvsGood_high | data_px err | mc_px err | data_py err | mc_py err  (GeV; "
                "'*' = low stats, value taken from nearest good bin in the binned correction; "
                "'smooth' = value of the default (fitted) correction in this bin)\n")
        for i in range(len(centers)):
            row = [f"{npv_edges[i]:4.0f} {npv_edges[i+1]:4.0f}"]
            for key in (("data", "px"), ("mc", "px"), ("data", "py"), ("mc", "py")):
                r = res[key]; flag = " " if i in r["good"] else "*"
                row.append(f"{r['mean'][i]:8.3f} {r['err'][i]:6.3f}{flag} smooth {r['smoothed'][i]:8.3f}")
            f.write(" | ".join(row) + "\n")

    # ---- correctionlib ------------------------------------------------------
    def binning(dt, comp):
        return cs.Binning(nodetype="binning", input="npvsGood", edges=list(map(float, npv_edges)),
                          content=[float(x) for x in res[(dt, comp)]["filled"]], flow="clamp")
    def smoothed(dt, comp):
        return cs.Binning(nodetype="binning", input="npvsGood", edges=list(map(float, npv_edges)),
                          content=[float(x) for x in res[(dt, comp)]["smoothed"]], flow="clamp")

    def make_corr(name, node, what):
        return cs.Correction(
            name=name,
            description=(f"{what} of DeepMETResolutionTune px/py vs number of good primary vertices "
                         f"({args.year_label}, category {args.category}). Subtract from p_x/p_y: "
                         "px_corr = px - offset(px), py_corr = py - offset(py), separately for data and MC."),
            version=1,
            inputs=[cs.Variable(name="datatype", type="string", description="'data' or 'mc'"),
                    cs.Variable(name="component", type="string", description="'px' or 'py'"),
                    cs.Variable(name="npvsGood", type="real", description="PV.npvsGood")],
            output=cs.Variable(name="offset", type="real", description="mean p_x or p_y in GeV"),
            data=cs.Category(nodetype="category", input="datatype", content=[
                cs.CategoryItem(key=dt, value=cs.Category(nodetype="category", input="component", content=[
                    cs.CategoryItem(key=comp, value=node(dt, comp)) for comp in ("px", "py")]))
                for dt in ("data", "mc")]),
        )
    fit_desc = ", ".join(f"{k}: pol{degrees[k]} in {ranges[k][0]:g}-{ranges[k][1]:g}" for k in degrees)
    corr_fit = make_corr("DeepMETResolutionTune_xy_offset", smoothed,
                         f"Polynomial fit ({fit_desc}; linear extrapolation outside the fit range), "
                         "evaluated on the npvsGood binning of the 2D histograms;")
    corr_bin = make_corr("DeepMETResolutionTune_xy_offset_binned", binning, "Bin-by-bin mean")
    cset = cs.CorrectionSet(schema_version=2, description="DeepMET xy corrections", corrections=[corr_fit, corr_bin])
    out_json = f"{args.outdir}/deepmet_xy_corrections_{args.year_label}.json"
    with open(out_json, "w") as f:
        f.write(cset.model_dump_json(exclude_unset=True, indent=1) if hasattr(cset, "model_dump_json")
                else cset.json(exclude_unset=True, indent=1))
    print("wrote", out_json)

    # ---- plots --------------------------------------------------------------
    plt.style.use(hep.style.CMS)
    xf = np.linspace(npv_edges[0], npv_edges[-1], 500)
    def fit_curve(r):
        return smooth_curve(r["poly"], r["lo"], r["hi"], xf, r["tail"])
    for comp in ("px", "py"):
        d, m = res[("data", comp)], res[("mc", comp)]
        fig, (ax, rax, fax) = plt.subplots(3, 1, figsize=(10, 12), gridspec_kw={"height_ratios": [3, 1, 1]}, sharex=True)
        for r, lab, col, mk in ((d, "Data", "black", "o"), (m, "MC (DY)", "tab:orange", "s")):
            sel = r["fill_mask"]
            xerr = np.where(r["x"][sel] % 1 > 0, 0.5, 0.0)   # merged bin (two integer values): show its span
            ax.errorbar(r["x"][sel], r["mean"][sel], xerr=xerr, yerr=r["err"][sel], fmt=mk, color=col, ms=4, label=lab)
            deg = len(r["poly"]) - 1
            inside = (xf >= r["lo"]) & (xf <= r["hi"])
            ax.plot(xf[inside], fit_curve(r)[inside], color=col, lw=1.5,
                    label=f"{lab} fit (pol{deg} in {r['lo']:g}-{r['hi']:g}" + (f", linear >{r['tail'][0]:g}" if r["tail"] else "")
                          + f", $\\chi^2$/ndf={r['chi2']/r['ndf']:.2f})")
            for part in (xf < r["lo"], xf > r["hi"]):
                ax.plot(xf[part], fit_curve(r)[part], color=col, lw=1.5, ls="--")
            ax.stairs(r["smoothed"], npv_edges, color=col, lw=0.8, alpha=0.5, baseline=None)
            fax.errorbar(r["x"][sel], (r["mean"][sel] - smooth_curve(r["poly"], r["lo"], r["hi"], r["x"][sel], r["tail"])) / r["err"][sel],
                         fmt=mk, color=col, ms=3)
        for a in (ax, rax, fax):
            a.axvspan(max(d["hi"], m["hi"]), npv_edges[-1], color="gray", alpha=0.08)
            a.axvspan(min(d["hi"], m["hi"]), max(d["hi"], m["hi"]), color="tab:orange", alpha=0.08)
        ax.axhline(0, color="gray", ls="--", lw=1)
        ax.set_ylabel(fr"$\langle p_{{{comp[1]}}}^{{miss}} \rangle$ DeepMET res. tune [GeV]")
        ax.legend(title=args.category, fontsize=16); hep.cms.label("Preliminary", data=True, ax=ax, rlabel=args.year_label)
        both = d["fill_mask"] & m["fill_mask"]
        rax.errorbar(d["x"][both], d["mean"][both] - m["mean"][both],
                     yerr=np.hypot(d["err"][both], m["err"][both]), fmt="o", color="black", ms=3)
        rax.plot(xf, fit_curve(d) - fit_curve(m), color="black", lw=1.5)
        rax.axhline(0, color="gray", ls="--", lw=1); rax.set_ylabel("Data - MC\n[GeV]")
        fax.axhline(0, color="gray", ls="--", lw=1); fax.set_ylim(-5, 5)
        fax.set_ylabel("(bin - fit)\n/ err"); fax.set_xlabel(r"$N_{PV}^{good}$")
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(f"{args.outdir}/deepmet_{comp}_vs_npvsGood.{ext}")
        plt.close(fig)
    print("plots and table in", args.outdir)


if __name__ == "__main__":
    main()
