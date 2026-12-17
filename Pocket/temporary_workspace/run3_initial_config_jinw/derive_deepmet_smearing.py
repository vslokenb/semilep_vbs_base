# derive_deepmet_smearing.py
#
# Derive a Gaussian smearing of the MC DeepMET (ResolutionTune) px and py, to be applied
# AFTER the xy offset correction (derive_deepmet_xy_corrections.py), from an output of
# config_METcorr_applied_2024.py with the 2D histograms
#   deepmet_resolution_tune_xycorr_p{x,y}_vs_nPVGood  (axes cat, variation, npvsGood, p{x,y})
#
# In each npvsGood bin the width of the offset-corrected px (py) is computed for merged
# data and merged MC, and the extra Gaussian width that the MC needs is
#     sigma_smear^2 = width_data^2 - width_mc^2       (set to 0 where negative)
# Width (--method):
#   core (default) sigma of a Gaussian fitted to the core (|p - mean| < --core-nsigma x sigma,
#        iterated), with the Gaussian integrated over each bin: insensitive to the tails.
#   q68  half the 16%-84% interquantile range (linear CDF interpolation inside the 4 GeV
#        bins, which makes it step-like).
#   Both core estimates are insensitive to the tails. The MC is DY only, while the data tails (pT^miss > ~60 GeV) contain ttbar/tW
#        with genuine MET (13% of the MC at 60-65 GeV, 50% at 80-85 GeV), so the tails
#        must not drive the smearing.
#   rms  RMS in the histogram range (+-100 GeV). A Gaussian of width s adds exactly s^2 to
#        the variance, but the RMS is pulled by the non-DY tails in data.
# sigma_smear^2 vs npvsGood is fitted with a polynomial (--degree, --fit-range, weights
# from the statistical error of the widths), kept >= 0, and held constant outside
# the fit range.
#
# correctionlib output (-o/deepmet_xy_smearing_2024.json):
#   "DeepMETResolutionTune_xy_smear_sigma"   inputs component ("px"/"py"), npvsGood (real)
#                                            output sigma_smear in GeV (MC only)
#   "DeepMETResolutionTune_xy_smear_rng"     inputs component, run, luminosityBlock, event (int)
#                                            output standard normal random number, deterministic
#                                            per event (HashPRNG), independent for px and py
# Applied to MC after the offset correction:
#     px += sigma("px", npvsGood) * rng("px", run, luminosityBlock, event)   (same for py)
#
# Closure (exact for the px and py distributions): each npvsGood row of the MC 2D histogram
# is convolved with the Gaussian sigma(npvsGood) and compared with data; plots of the widths,
# sigma_smear and the px/py data/MC ratio before/after smearing are written to -o.
#
# Without a second pass (no *_xycorr_* histograms in the input, e.g. 2023): the UNCORRECTED
# deepmet_resolution_tune_p{x,y}_vs_nPVGood are used instead. The xy offset depends on
# npvsGood only, i.e. it shifts every event of an npvsGood row by the same amount, so the
# per-row widths (core fit with free mean, q68, rms) and hence sigma_smear are unchanged.
# Only the 1D closure needs the shift: pass --xy-json (output of derive_deepmet_xy_corrections.py)
# and each data / MC row is shifted by its offset (uniform-in-bin redistribution) first.
#
# Usage (PocketCoffea env):
#   python derive_deepmet_smearing.py -i output_METcorr_applied_2024/output_all.coffea \
#       -o output_METcorr_applied_2024/deepmet_smearing
#   python derive_deepmet_smearing.py -i output_METcorr_2023_preBPix/output_all.coffea \
#       -o output_METcorr_2023_preBPix/deepmet_smearing --year-label 2023_preBPix \
#       --xy-json output_METcorr_2023_preBPix/deepmet_xy/deepmet_xy_corrections_2023_preBPix.json
import argparse, json, os
import numpy as np
from scipy.special import erf
import correctionlib.schemav2 as cs
from coffea.util import load
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mplhep as hep
from derive_deepmet_xy_corrections import merged_2d

HISTS = {"px": "deepmet_resolution_tune_xycorr_px_vs_nPVGood", "py": "deepmet_resolution_tune_xycorr_py_vs_nPVGood"}
HISTS_RAW = {"px": "deepmet_resolution_tune_px_vs_nPVGood", "py": "deepmet_resolution_tune_py_vs_nPVGood"}


def shift_rows(vals, edges, offsets):
    """Subtract offsets[i] from p in npvsGood row i+1 (in-range rows / p bins), each bin's content
    spread uniformly over the bin; what is shifted out of the p range is dropped."""
    out = vals.copy()
    lo, hi = edges[:-1], edges[1:]
    for i, off in enumerate(offsets):
        row = vals[i + 1, 1:-1]
        if row.sum() == 0 or off == 0:
            continue
        a, b = lo - off, hi - off                     # shifted source bins
        F = np.clip((edges[None, :] - a[:, None]) / (b - a)[:, None], 0, 1)   # CDF of each source at each edge
        out[i + 1, 1:-1] = row @ np.diff(F, axis=1)
    return out


def core_gauss(counts, errs2, edges, nsig, start_sigma):
    """sigma (and error) of a Gaussian fitted to the core of a histogram, Gaussian integrated over each bin."""
    from scipy.optimize import curve_fit
    c = 0.5 * (edges[1:] + edges[:-1])
    def model(e_lo_hi, n, mu, sg):
        lo, hi = e_lo_hi
        return n * 0.5 * (erf((hi - mu) / (np.sqrt(2) * sg)) - erf((lo - mu) / (np.sqrt(2) * sg)))
    mu, sg = (counts * c).sum() / counts.sum(), start_sigma
    for _ in range(4):
        sel = (np.abs(c - mu) < nsig * sg) & (counts > 0)
        if sel.sum() < 4:
            return np.nan, np.nan
        p, cov = curve_fit(model, (edges[:-1][sel], edges[1:][sel]), counts[sel], p0=[counts.sum(), mu, sg],
                           sigma=np.sqrt(errs2[sel]), absolute_sigma=True, maxfev=10000)
        mu, sg = p[1], abs(p[2])
    return sg, np.sqrt(cov[2, 2])


def widths(vals, var, centers, edges, method, nsig=1.5):
    """width, its error, and neff per npvsGood bin (in-range p bins only)."""
    v, w2 = vals[1:-1, 1:-1], var[1:-1, 1:-1]
    n = v.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        neff = n ** 2 / w2.sum(axis=1)
        mean = (v * centers).sum(axis=1) / n
        m2 = (v * (centers - mean[:, None]) ** 2).sum(axis=1) / n
        m4 = (v * (centers - mean[:, None]) ** 4).sum(axis=1) / n
        # Sheppard: binning adds width^2/12 to both data and MC; it cancels in data^2 - mc^2
        rms = np.sqrt(m2)
        err_w2 = np.sqrt(np.clip(m4 - m2 ** 2, 0, None) / neff)        # error of the variance
    if method == "rms":
        return rms, err_w2, neff
    if method == "core":
        sg = np.full(len(n), np.nan); es = np.full(len(n), np.nan)
        for i in range(len(n)):
            if n[i] > 0 and neff[i] > 50:
                sg[i], es[i] = core_gauss(v[i], w2[i], edges, nsig, rms[i])
        return sg, 2 * sg * es, neff                             # error of sigma^2
    q = np.full(len(n), np.nan)
    for i in range(len(n)):
        if n[i] <= 0:
            continue
        cdf = np.concatenate([[0], np.cumsum(v[i])]) / n[i]
        q16, q84 = np.interp([0.16, 0.84], cdf, edges)
        q[i] = 0.5 * (q84 - q16)
    # error of q68^2: scale the variance error by (q68/rms)^2 (approximation)
    return q, err_w2 * (q / rms) ** 2, neff


def gauss_kernel(edges, sigma):
    """K[j, k]: fraction of a bin-j entry (uniform in the bin) smeared into bin k (incl. flow: k=0 under, -1 over)."""
    c = 0.5 * (edges[1:] + edges[:-1])
    if sigma <= 0:
        K = np.zeros((len(c), len(c) + 2)); K[np.arange(len(c)), np.arange(len(c)) + 1] = 1; return K
    # integrate the Gaussian centred at the bin centre over each target bin (bin-width spread is
    # already in the input histogram, so a point source is the right approximation)
    cdf = 0.5 * (1 + erf((edges[None, :] - c[:, None]) / (np.sqrt(2) * sigma)))
    inner = np.diff(cdf, axis=1)
    return np.concatenate([cdf[:, :1], inner, 1 - cdf[:, -1:]], axis=1)


def smear_rows(vals, edges, sigmas):
    """Convolve each npvsGood row (in-range p bins) with its Gaussian; returns the summed 1D p histogram (in range)."""
    out = np.zeros(len(edges) - 1)
    for i, s in enumerate(sigmas):
        row = vals[i + 1, 1:-1]
        if row.sum() == 0:
            continue
        out += (row @ gauss_kernel(edges, s))[1:-1]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-i", "--input", required=True)
    ap.add_argument("-o", "--outdir", required=True)
    ap.add_argument("--category", default="zjets_mu_reference")
    ap.add_argument("--method", choices=["core", "rms", "q68"], default="core")
    ap.add_argument("--core-nsigma", type=float, default=1.5)
    ap.add_argument("--degree", type=int, default=3)
    ap.add_argument("--fit-range", type=float, nargs=2, default=[1, 58], metavar=("LO", "HI"))
    ap.add_argument("--min-neff", type=float, default=200.0)
    ap.add_argument("--year-label", default="2024")
    ap.add_argument("--xy-json", default=None,
                    help="xy offset correctionlib JSON; with uncorrected input histograms it shifts the rows for the closure")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    o = load(args.input)

    use_raw = HISTS["px"] not in o["variables"]
    hists = HISTS_RAW if use_raw else HISTS
    xy = None
    if use_raw:
        print(f"no {HISTS['px']} in the input: using the uncorrected {HISTS_RAW['px']} (widths per npvsGood row "
              "are invariant under the xy offset)")
        if args.xy_json:
            import correctionlib
            xy = correctionlib.CorrectionSet.from_file(args.xy_json)["DeepMETResolutionTune_xy_offset"]
            print(f"closure: rows shifted by the offsets of {args.xy_json}")
        else:
            print("WARNING: no --xy-json: the closure plots compare distributions WITHOUT the xy offset correction")
    xy_lab = "xy corr." if (xy is not None or not use_raw) else "no xy corr."

    res = {}
    for comp, hn in hists.items():
        d_vals, d_var, axes = merged_2d(o, hn, args.category, False)
        m_vals, m_var, _ = merged_2d(o, hn, args.category, True)
        npv_edges, p_edges, pc = axes[0].edges, axes[1].edges, axes[1].centers
        wd, ed, nd = widths(d_vals, d_var, pc, p_edges, args.method, args.core_nsigma)
        wm, em, nm = widths(m_vals, m_var, pc, p_edges, args.method, args.core_nsigma)
        x = np.ceil(npv_edges[:-1] - 1e-9)                   # integer npvsGood held by each bin
        s2 = wd ** 2 - wm ** 2
        s2_err = np.hypot(ed, em)
        sel = (nd >= args.min_neff) & (nm >= args.min_neff) & (x >= args.fit_range[0]) & (x <= args.fit_range[1]) & np.isfinite(s2)
        p = np.polyfit(x[sel], s2[sel], args.degree, w=1 / s2_err[sel])
        chi2 = float(np.sum(((np.polyval(p, x[sel]) - s2[sel]) / s2_err[sel]) ** 2)); ndf = int(sel.sum() - args.degree - 1)
        xc = np.clip(x, x[sel].min(), x[sel].max())         # constant outside the fitted points
        sigma = np.sqrt(np.clip(np.polyval(p, xc), 0, None))
        if xy is not None:      # closure only: apply the xy offsets to the uncorrected rows
            d_vals = shift_rows(d_vals, p_edges, [xy.evaluate("data", comp, float(xi)) for xi in x])
            m_vals = shift_rows(m_vals, p_edges, [xy.evaluate("mc", comp, float(xi)) for xi in x])
        res[comp] = dict(x=x, wd=wd, wm=wm, s2=s2, s2_err=s2_err, sel=sel, p=p, chi2=chi2, ndf=ndf, sigma=sigma,
                         npv_edges=npv_edges, p_edges=p_edges, d_vals=d_vals, m_vals=m_vals)
        print(f"{comp}: sigma_smear^2 = pol{args.degree} {np.round(p[::-1], 5)} (chi2/ndf {chi2:.1f}/{ndf}); "
              f"sigma at npv 10/30/50: {sigma[10]:.2f} {sigma[30]:.2f} {sigma[50]:.2f} GeV")

    # ---- correctionlib --------------------------------------------------------------
    npv_edges = res["px"]["npv_edges"]
    sigma_corr = cs.Correction(
        name="DeepMETResolutionTune_xy_smear_sigma", version=1,
        description=f"Gaussian width (GeV) to add to MC DeepMETResolutionTune p_x, p_y after the xy offset "
                    f"correction, so that the MC width matches data in DY->mumu ({args.year_label}). "
                    f"sigma^2 = width_data^2 - width_mc^2 ({args.method}), polynomial in npvsGood "
                    f"(degree {args.degree}, fit {args.fit_range[0]:g}-{args.fit_range[1]:g}, constant outside); "
                    f"npvsGood beyond the binning uses the edge bin.",
        inputs=[cs.Variable(name="component", type="string", description="px or py"),
                cs.Variable(name="npvsGood", type="real", description="PV.npvsGood")],
        output=cs.Variable(name="sigma", type="real", description="smearing width in GeV"),
        data=cs.Category(nodetype="category", input="component", content=[
            cs.CategoryItem(key=c, value=cs.Binning(nodetype="binning", input="npvsGood", edges=list(map(float, npv_edges)),
                                                    content=list(map(float, res[c]["sigma"])), flow="clamp"))
            for c in ("px", "py")]),
    )
    rng_corr = cs.Correction(
        name="DeepMETResolutionTune_xy_smear_rng", version=1,
        description="Standard normal random number for the DeepMET smearing, deterministic per event "
                    "(HashPRNG of run, luminosityBlock, event), independent for px and py.",
        inputs=[cs.Variable(name="component", type="string", description="px or py"),
                cs.Variable(name="run", type="int"), cs.Variable(name="luminosityBlock", type="int"),
                cs.Variable(name="event", type="int")],
        output=cs.Variable(name="rng", type="real", description="N(0, 1)"),
        data=cs.Category(nodetype="category", input="component", content=[
            cs.CategoryItem(key="px", value=cs.HashPRNG(nodetype="hashprng", inputs=["run", "luminosityBlock", "event"], distribution="normal")),
            cs.CategoryItem(key="py", value=cs.HashPRNG(nodetype="hashprng", inputs=["event", "luminosityBlock", "run"], distribution="normal")),
        ]),
    )
    cset = cs.CorrectionSet(schema_version=2, description="DeepMET resolution tune smearing for MC",
                            corrections=[sigma_corr, rng_corr])
    out_json = f"{args.outdir}/deepmet_xy_smearing_{args.year_label}.json"
    with open(out_json, "w") as f:
        f.write(cset.model_dump_json(indent=1, exclude_unset=True))
    print("wrote", out_json)

    # ---- table ----------------------------------------------------------------------
    with open(f"{args.outdir}/deepmet_smearing_widths.txt", "w") as f:
        f.write(f"# npvsGood | width ({args.method}) data mc  sigma_smear^2 err  sigma_smear(fit)   for px | py  [GeV]\n")
        for i in range(len(npv_edges) - 1):
            f.write(f"{res['px']['x'][i]:4.0f} | " + " | ".join(
                f"{r['wd'][i]:7.3f} {r['wm'][i]:7.3f} {r['s2'][i]:8.3f} {r['s2_err'][i]:7.3f} {r['sigma'][i]:6.3f}"
                for r in (res["px"], res["py"])) + "\n")

    # ---- plots ----------------------------------------------------------------------
    plt.style.use(hep.style.CMS)
    xf = np.linspace(0, npv_edges[-1], 400)
    for comp, r in res.items():
        sel_d = np.isfinite(r["wd"]) & np.isfinite(r["wm"]) & (r["s2_err"] > 0)
        fig, (ax, rax) = plt.subplots(2, 1, figsize=(10, 10), gridspec_kw={"height_ratios": [1.3, 1]}, sharex=True)
        ax.plot(r["x"][sel_d], r["wd"][sel_d], "o", color="black", ms=4, label="Data")
        ax.plot(r["x"][sel_d], r["wm"][sel_d], "s", color="tab:orange", ms=4, label="MC (DY)")
        ax.set_ylabel(f"{args.method} width of $p_{{{comp[1]}}}^{{miss}}$ [GeV]")
        ax.legend(title=f"{args.category}" + (", after xy corr." if not use_raw else ""), fontsize=16)
        hep.cms.label("Preliminary", data=True, ax=ax, rlabel=args.year_label)
        rax.errorbar(r["x"][sel_d], r["s2"][sel_d], yerr=r["s2_err"][sel_d], fmt="o", color="black", ms=3,
                     label=r"width$_{data}^2$ - width$_{MC}^2$")
        xcf = np.clip(xf, r["x"][r["sel"]].min(), r["x"][r["sel"]].max())
        rax.plot(xf, np.clip(np.polyval(r["p"], xcf), 0, None), color="tab:blue", lw=2,
                 label=f"pol{args.degree} fit, $\\chi^2$/ndf={r['chi2']:.0f}/{r['ndf']}")
        rax.axhline(0, color="gray", ls="--", lw=1)
        rax.set_ylim(-20, max(60, 1.3 * np.nanmax(r["s2"][r["sel"]])))
        rax.set_ylabel(r"$\sigma_{smear}^2$ [GeV$^2$]"); rax.set_xlabel(r"$N_{PV}^{good}$"); rax.legend(fontsize=14)
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(f"{args.outdir}/deepmet_{comp}_width_vs_npvsGood.{ext}")
        plt.close(fig)

        # closure on the 1D px / py distribution (exact for the marginal)
        e = r["p_edges"]
        data = r["d_vals"][1:-1, 1:-1].sum(axis=0)
        mc0 = r["m_vals"][1:-1, 1:-1].sum(axis=0)
        mc1 = smear_rows(r["m_vals"], e, r["sigma"])
        fig, (ax, rax) = plt.subplots(2, 1, figsize=(10, 10), gridspec_kw={"height_ratios": [3, 1]}, sharex=True)
        hep.histplot(mc0 * data.sum() / mc0.sum(), e, ax=ax, color="tab:orange", ls="--", label=f"MC, {xy_lab}")
        hep.histplot(mc1 * data.sum() / mc1.sum(), e, ax=ax, color="tab:blue", label=f"MC, {xy_lab} + smeared")
        ax.errorbar(0.5 * (e[1:] + e[:-1]), data, yerr=np.sqrt(data), fmt="o", color="black", ms=3, label=f"Data, {xy_lab}")
        ax.set_yscale("log"); ax.set_ylim(max(data.min(), 1) * 0.5, data.max() * 30)
        ax.set_ylabel("Events (MC norm. to data)"); ax.legend(title=args.category, fontsize=16)
        hep.cms.label("Preliminary", data=True, ax=ax, rlabel=args.year_label)
        with np.errstate(invalid="ignore", divide="ignore"):
            for mc, col, ls, lab in ((mc0, "tab:orange", "--", "before"), (mc1, "tab:blue", "-", "after")):
                ratio = data / (mc * data.sum() / mc.sum())
                hep.histplot(ratio, e, ax=rax, color=col, ls=ls, label=f"{lab} smearing")
        rax.axhline(1, color="gray", ls="--", lw=1); rax.set_ylim(0.5, 1.5)
        rax.set_ylabel("Data / MC"); rax.set_xlabel(f"DeepMET ({xy_lab}) $p_{{{comp[1]}}}^{{miss}}$ [GeV]"); rax.legend(fontsize=14)
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(f"{args.outdir}/deepmet_{comp}_smearing_closure.{ext}")
        plt.close(fig)
        core = np.abs(0.5 * (e[1:] + e[:-1])) < 60
        for mc, lab in ((mc0, "before"), (mc1, "after")):
            m = mc * data.sum() / mc.sum()
            print(f"  {comp} {lab:6s} smearing: data/MC at |p|<4: {data[np.abs(0.5*(e[1:]+e[:-1]))<4].sum()/m[np.abs(0.5*(e[1:]+e[:-1]))<4].sum():.3f}, "
                  f"40-60: {data[(np.abs(0.5*(e[1:]+e[:-1]))>40)&core].sum()/m[(np.abs(0.5*(e[1:]+e[:-1]))>40)&core].sum():.3f}, "
                  f">60: {data[~core].sum()/m[~core].sum():.3f}, chi2(|p|<60) = {np.sum(((data-m)**2/data)[core]):.0f}/{core.sum()}")
    print("plots and table in", args.outdir)


if __name__ == "__main__":
    main()
