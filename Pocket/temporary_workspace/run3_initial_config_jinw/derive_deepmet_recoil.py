# derive_deepmet_recoil.py
#
# Step 2 of the 2023 DeepMET calibration: quantile mapping of the hadronic recoil in Z->mumu
# (CMS DeepMET paper arXiv:2509.12012 Sec. 8.2; README_deepmet_recoil_recipe.md), from the output of
# config_METcorr_recoil_2023_<period>.py (u computed after the step-1 xy offset):
#   recoil_upar_vs_qt / recoil_uperp_vs_qt                (q_T x u)          --binning qt (default)
#   recoil_upar_vs_qt_nJets / recoil_uperp_vs_qt_nJets    (q_T x nJets x u)  --binning qt_njets
# with u_par stored as u_par + q_T (~0 for perfect response), category zjets_mu_reference.
#
# Per (q_T[, nJets]) cell and component:
#   data  = Muon/EGamma data - (non-DY MC) x --bkg-scale     (DY MC = DYto2L* samples)
#   MC    = DY MC
#   1. Empirical CDFs of data and MC at the u bin edges (cumulative sums of the histograms; negative bins,
#      from amcatnlo negative weights or the background subtraction, set to 0 so the CDFs are monotonic;
#      u under/overflow included in the normalisation).
#   2. Smoothing at the CDF level, --method:
#        direct (default) linear interpolation of the CDF points (plain mapping, chosen 2026-12-09);
#        pchip  monotone piecewise-cubic (PCHIP) interpolation through the CDF points: passes through the
#               measured CDF values (no width bias), monotonic, smooth (C1) between the edges;
#        dgauss CDF of a double Gaussian fitted to the histogram (bin-integrated model).
#      (--smooth-bins > 0 additionally convolves the histograms with a Gaussian of that many bins; off by
#      default.)
#   3. Map u' = F_data^-1(F_MC(u)), evaluated on a grid in u (--grid-step, default 1 GeV; u bin edges for
#      direct/dgauss) and linear between the grid points.
#   4. Tails (no bins are dropped or merged here): the CDF matching is used only for u values with at least
#      --tail-min-events (default 50) effective MC events AND data events beyond them (in the tail on that
#      side). Further out, every MC event is still corrected, with the constant shift T(u) = u + D, where D is
#      the shift at the last u that passed (folded |u_perp|: the low side goes linearly to T(0) = 0).
# u_perp is symmetric around 0: by default it is FOLDED (|u_perp|, both halves added) -> component
# "abs_uperp", applied as u_perp' = sign(u_perp) * T(|u_perp|) (maps 0 -> 0, symmetric by construction).
# --no-fold-uperp keeps the signed u_perp (component "uperp").
# The q_T underflow row (events with NaN DeepMET, q_T = -1 in the workflow) is not used; q_T > last edge
# (overflow) is added to the last q_T bin. Cells with too few events (--min-neff for MC, --min-data for
# data) use the map of the merged neighbouring lower q_T bins (q_T binning) or the q_T-only map of the
# same q_T bin (q_T x nJets binning).
#
# correctionlib output (-o/deepmet_recoil_<label>.json), correction "DeepMETResolutionTune_recoil_qmap":
#   inputs component ("upar_plus_qt", "abs_uperp" or "uperp"), qT (real, GeV), nJets (real), u (real)
#   output u' (same variable as u: u_par + q_T, |u_perp| or u_perp)
#   (with --binning qt the nJets input is ignored: one bin, clamped)
# Application to MC (README section 3): q_T from the prompt generator-level leptons + neutrinos (reco
# dimuon for Z->mumu as in the derivation), u = -(MET_xy + p_vis), u_par' + q_T = T(u_par + q_T),
# u_perp' = sign(u_perp) T(|u_perp|), MET' = -(p_vis + u_par' q^ + u_perp' n^), n^ = (-q^_y, q^_x).
#
# Plots: *_cdf_<category>* = per map cell, two panels:
#   top:    CDF = fraction of events below u, data vs MC, log scale (points: original empirical CDF at the u
#           edges; lines: smoothed CDF used for the map);
#   bottom: the correction u' - u applied to an MC event at u; green = range where it comes from the CDF
#           matching (outside: constant shift).
# *_closure* = closure of the derived map (by construction up to CDF interpolation / tail limit /
# fallback cells, marked *); with --binning qt the per-jet-bin plots are *_qTmapTest_nJets*: the q_T-only map
# applied inside one jet bin, i.e. a test of whether a map without jet binning is enough (it is not a closure).
#
# Variations for the uncertainties (paper Sec. 8.4): --bkg-scale 0.9 / 1.1, --binning qt / qt_njets,
# --method pchip / dgauss; use --label to name the outputs.
# 2023 nominal (deepmet_recoil_v2): --binning qt_njets --njets-merge-from 4 --coarse-qt-upar 4:0,20,60,100,150,300,500
#
# Usage (PocketCoffea env; -i takes coffea files or directories with output_*.coffea):
#   python derive_deepmet_recoil.py -i output_METcorr_recoil_2023_postBPix \
#       -o output_METcorr_recoil_2023_postBPix/deepmet_recoil --year-label 2023_postBPix
import argparse, glob, json, os
import numpy as np
from scipy.special import erf
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import curve_fit
from scipy.interpolate import PchipInterpolator
import correctionlib.schemav2 as cs
from coffea.util import load
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mplhep as hep

HISTS = {"qt": {"upar": "recoil_upar_vs_qt", "uperp": "recoil_uperp_vs_qt"},
         "qt_njets": {"upar": "recoil_upar_vs_qt_nJets", "uperp": "recoil_uperp_vs_qt_nJets"}}
CORR_NAME = "DeepMETResolutionTune_recoil_qmap"
EXT = 1000.0          # GeV: outer grid points so that the map is a constant shift far outside the range


# ------------------------------------------------------------------------------------------------
# input
def input_files(paths):
    out = []
    for p in paths:
        if os.path.isdir(p):
            per_ds = sorted(f for f in glob.glob(f"{p}/output_*.coffea") if not f.endswith("output_all.coffea"))
            out += per_ds if per_ds else [f"{p}/output_all.coffea"]
        else:
            out.append(p)
    return out


def load_inputs(files, hists, cat):
    """Sum over datasets -> acc[comp][kind] = [values, variances] (flow included), kind in data/dy/bkg.
    2D histograms get a dummy nJets axis of length 1, so all arrays are (q_T, nJets, u)."""
    acc = {c: {k: [0.0, 0.0] for k in ("data", "dy", "bkg")} for c in hists}
    axes, used = {}, {"data": set(), "dy": set(), "bkg": set()}
    for f in files:
        o = load(f)
        meta = o["datasets_metadata"]["by_dataset"]
        for c, hn in hists.items():
            if hn not in o["variables"]:
                raise KeyError(f"{hn} not in {f}")
            for sample, dd in o["variables"][hn].items():
                for ds, h in dd.items():
                    is_mc = meta[ds]["isMC"] in (True, "True")
                    kind = "data" if not is_mc else ("dy" if sample.startswith("DY") else "bkg")
                    hc = h[{"cat": cat, "variation": "nominal"}]
                    v, w2 = hc.values(flow=True), hc.variances(flow=True)
                    if v.ndim == 2:
                        v, w2 = v[:, None, :], w2[:, None, :]
                    acc[c][kind][0] = acc[c][kind][0] + v
                    acc[c][kind][1] = acc[c][kind][1] + w2
                    axes[c] = hc.axes
                    used[kind].add(ds)
    for k, s in used.items():
        print(f"  {k:4s}: {len(s)} datasets" + (f"  {sorted(x.split('_Tune')[0] for x in s)}" if k == "dy" else ""))
    if not used["data"] or not used["dy"]:
        raise RuntimeError("need data and DY MC in the inputs")
    # inclusive DYto2L-2Jets_MLL-50 and its LHE-jet-binned 0J/1J/2J samples cover the same phase space
    incl = [x for x in used["dy"] if x.startswith("DYto2L-2Jets_MLL-50_Tune")]
    jetb = [x for x in used["dy"] if x.startswith(("DYto2L-2Jets_MLL-50_0J", "DYto2L-2Jets_MLL-50_1J", "DYto2L-2Jets_MLL-50_2J"))]
    if incl and jetb:
        raise RuntimeError(f"inclusive DY {incl} and jet-binned DY {jetb} both in the inputs (double counting): "
                           "move the inclusive output_DYto2L-2Jets_MLL-50_TuneCP5_* coffea file out of the input directory")
    return acc, axes


# ------------------------------------------------------------------------------------------------
# per-cell histograms -> CDFs -> map
def fold(row, edges):
    """Fold a symmetric (around 0) u row incl. flow into |u|: returns row (under=0, in-range, over), edges >= 0."""
    n = len(edges) - 1
    if n % 2 or not np.isclose(edges[n // 2], 0.0):
        raise ValueError("folding needs edges symmetric around 0")
    m = n // 2
    inner = row[1:-1]
    pos = inner[m:] + inner[:m][::-1]
    return np.concatenate([[0.0], pos, [row[0] + row[-1]]]), edges[m:]


def smooth(inner, nbins, folded):
    if nbins <= 0 or inner.sum() <= 0:
        return inner
    s = gaussian_filter1d(inner, nbins, mode="reflect" if folded else "constant")
    return s * inner.sum() / s.sum()


def dgauss_cdf_edges(inner, edges, folded):
    """Fit a double Gaussian (zero-mean if folded: half-normal mixture) to the in-range bins; return the
    model CDF at the edges (fraction of the in-range content) or None if the fit fails."""
    c = 0.5 * (edges[1:] + edges[:-1]); n = inner.sum()
    if n <= 0:
        return None
    mean = (inner * c).sum() / n
    rms = np.sqrt(max((inner * (c - mean) ** 2).sum() / n, 1e-6))
    def Phi(x, mu, s):
        return 0.5 * (1 + erf((x - mu) / (np.sqrt(2) * s)))
    if folded:
        def cdf(x, f, s1, s2):
            return f * (2 * Phi(x, 0, s1) - 1) + (1 - f) * (2 * Phi(x, 0, s2) - 1)
        p0, bounds = [0.8, 0.8 * rms, 2 * rms], ([0, 0.1, 0.1], [1, 500, 500])
    else:
        def cdf(x, f, mu1, s1, mu2, s2):
            return f * Phi(x, mu1, s1) + (1 - f) * Phi(x, mu2, s2)
        p0, bounds = [0.8, mean, 0.8 * rms, mean, 2 * rms], ([0, -200, 0.1, -200, 0.1], [1, 200, 500, 200, 500])
    def model(i, *p):
        e = cdf(edges, *p)
        return n * np.diff(e)[i.astype(int)] / (e[-1] - e[0])
    idx = np.arange(len(inner))
    try:
        p, _ = curve_fit(model, idx, inner, p0=p0, bounds=bounds, sigma=np.sqrt(np.maximum(inner, 1.0)), maxfev=20000)
    except Exception:
        return None
    e = cdf(edges, *p)
    return (e - e[0]) / (e[-1] - e[0])


def cdf_at_edges(row, edges, method, smooth_bins, folded):
    """Monotonic CDF at the u edges (row incl. under/overflow, negatives clipped)."""
    row = np.clip(row, 0, None)
    under, inner, over = row[0], row[1:-1].copy(), row[-1]
    tot = row.sum()
    if tot <= 0:
        return None
    if method == "dgauss":
        frac = dgauss_cdf_edges(inner, edges, folded)
        if frac is not None:
            return (under + frac * inner.sum()) / tot
    inner = smooth(inner, smooth_bins, folded)
    return np.concatenate([[under], under + np.cumsum(inner)]) / tot


def quantile_map(F_mc, edges, inv_data, n_mc, n_data, tail_min, folded):
    """u' on the grid `edges`: inv_data(F_MC(u)) = F_data^-1(F_MC(u)) (F_mc: MC CDF at the grid points).
    The map is taken only where both tails beyond the quantile hold >= tail_min effective MC events and
    >= tail_min data events (n_mc: effective MC entries, n_data: data entries); outside, it continues as the
    constant shift of the last reliable point (for folded |u_perp| the low side goes linearly to T(0) = 0).
    Grid extended by +-EXT with the same shift."""
    k_mc, k_d = tail_min / max(n_mc, 1e-9), tail_min / max(n_data, 1e-9)
    up = inv_data(F_mc)
    valid = (F_mc >= k_mc) & (F_mc <= 1 - k_mc) & (up > edges[0]) & (up < edges[-1])
    valid &= (F_mc >= k_d) & (F_mc <= 1 - k_d)
    g = np.concatenate([[edges[0] - EXT], edges, [edges[-1] + EXT]])
    if valid.sum() < 2:
        return g, g.copy(), None
    i0, i1 = np.argmax(valid), len(valid) - 1 - np.argmax(valid[::-1])
    shift_lo, shift_hi = up[i0] - edges[i0], up[i1] - edges[i1]
    up = up.copy()
    if folded and np.isclose(edges[0], 0.0):
        up[:i0] = edges[:i0] * (up[i0] / edges[i0]) if edges[i0] > 0 else 0.0
        up[0] = 0.0
        shift_lo = 0.0
    else:
        up[:i0] = edges[:i0] + shift_lo
    up[i1 + 1:] = edges[i1 + 1:] + shift_hi
    up = np.maximum.accumulate(up)                         # monotonic (numerical safety)
    if folded:
        up = np.maximum(up, 0.0)
    t = np.concatenate([[edges[0] - EXT + shift_lo], up, [edges[-1] + EXT + shift_hi]])
    return g, t, (edges[i0], edges[i1])      # u range where the CDF matching is used


def transform_hist(row, edges, g, t):
    """Apply the map to a histogram row (in-range bins, uniform within a bin) and rebin onto the same edges."""
    inner = row[1:-1]
    lo, hi = np.interp(edges[:-1], g, t), np.interp(edges[1:], g, t)
    out = np.zeros(len(edges) + 1)                      # under, in-range, over
    for j in np.nonzero(inner)[0]:
        a, b = lo[j], hi[j]
        if b - a <= 1e-12:
            k = np.searchsorted(edges, a, side="right")
            out[k] += inner[j]
            continue
        F = np.clip((np.concatenate([[-np.inf], edges, [np.inf]])[1:-1] - a) / (b - a), 0, 1)
        out[1:-1] += inner[j] * np.diff(F)
        out[0] += inner[j] * F[0]
        out[-1] += inner[j] * (1 - F[-1])
    out[0] += row[0]; out[-1] += row[-1]
    return out


def moments(row, edges):
    c = 0.5 * (edges[1:] + edges[:-1]); v = np.clip(row[1:-1], 0, None); n = v.sum()
    if n <= 0:
        return np.nan, np.nan
    m = (v * c).sum() / n
    return m, np.sqrt((v * (c - m) ** 2).sum() / n)


# ------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-i", "--input", nargs="+", required=True, help="coffea files or output directories")
    ap.add_argument("-o", "--outdir", required=True)
    ap.add_argument("--category", default="zjets_mu_reference")
    ap.add_argument("--binning", choices=["qt", "qt_njets"], default="qt")
    ap.add_argument("--method", choices=["pchip", "direct", "dgauss"], default="direct",
                    help="CDF smoothing: pchip (monotone cubic interpolation of the CDF points), direct (linear), dgauss (fit)")
    ap.add_argument("--smooth-bins", type=float, default=0.0, help="optional Gaussian smoothing (in u bins) of the histograms; 0 = off")
    ap.add_argument("--grid-step", type=float, default=1.0, help="u grid of the map for --method pchip [GeV]")
    ap.add_argument("--bkg-scale", type=float, default=1.0, help="scale of the non-DY MC subtracted from data")
    ap.add_argument("--no-fold-uperp", action="store_true")
    ap.add_argument("--min-neff", type=float, default=300.0, help="min effective MC entries per cell")
    ap.add_argument("--min-data", type=float, default=300.0, help="min data entries per cell")
    ap.add_argument("--tail-min-events", type=float, default=50.0,
                    help="map only quantiles with >= this many (effective) events beyond them; constant shift outside")
    ap.add_argument("--njets-merge-from", type=int, default=None,
                    help="merge the jet categories >= N into one (e.g. 4: nJets 4 and >= 5 -> >= 4)")
    ap.add_argument("--coarse-qt", default="",
                    help="coarser q_T groups per jet category, 'nJ:edges;nJ:edges', e.g. '4:0,60,150,500;3:0,30,60,100,150,500' "
                         "(edges must be a subset of the histogram q_T edges; nJ = first value of the category); both components")
    ap.add_argument("--coarse-qt-upar", default=None, help="as --coarse-qt, for u_par + q_T only (overrides --coarse-qt)")
    ap.add_argument("--coarse-qt-uperp", default=None, help="as --coarse-qt, for u_perp only (overrides --coarse-qt)")
    ap.add_argument("--year-label", default="2023")
    ap.add_argument("--label", default=None, help="output tag (default: <binning>_<method>[_bkg<scale>])")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    label = args.label or f"{args.binning}_{args.method}" + ("" if args.bkg_scale == 1 else f"_bkg{args.bkg_scale:g}")
    fold_perp = not args.no_fold_uperp

    files = input_files(args.input)
    print(f"{len(files)} input files")
    acc_main, axes = load_inputs(files, HISTS[args.binning], args.category)
    # q_T-only histograms for the fallback of sparse q_T x nJets cells
    acc_qt = acc_main if args.binning == "qt" else load_inputs(files, HISTS["qt"], args.category)[0]
    # q_T x nJets histograms for the closure per jet bin (also of the q_T-only map)
    if args.binning == "qt_njets":
        acc_nj, axes_nj = acc_main, axes
    else:
        try:
            acc_nj, axes_nj = load_inputs(files, HISTS["qt_njets"], args.category)
        except KeyError as err:
            print(f"no q_T x nJets histograms ({err}): closure summed over jets only")
            acc_nj, axes_nj = None, None

    # merge the jet categories >= N (arrays are (q_T, nJets incl. flow, u); column 0 = nJets underflow)
    NJ_EDGES = {c: np.asarray(axes_nj[c][1].edges) for c in axes_nj} if axes_nj else {}
    if args.njets_merge_from is not None and acc_nj is not None:
        merged_ids = set()
        for c in NJ_EDGES:
            e = NJ_EDGES[c]
            k = int(np.nonzero(np.isclose(e, args.njets_merge_from))[0][0])
            for acc in (acc_nj, acc_main):
                if args.binning == "qt" and acc is acc_main:
                    continue
                for kind in acc[c]:
                    for t in range(2):
                        a = acc[c][kind][t]
                        if id(a) in merged_ids or np.ndim(a) != 3:
                            continue
                        new = np.concatenate([a[:, :k + 1, :], a[:, k + 1:, :].sum(axis=1, keepdims=True)], axis=1)
                        acc[c][kind][t] = new
                        merged_ids.add(id(new))
            NJ_EDGES[c] = e[:k + 1]
        print(f"jet categories >= {args.njets_merge_from} merged")
    def parse_coarse(spec):
        out = {}
        for item in filter(None, (spec or "").split(";")):
            nj, edges = item.split(":")
            out[int(nj)] = [float(x) for x in edges.split(",")]
        return out
    COARSE_BY_COMP = {"upar": parse_coarse(args.coarse_qt_upar if args.coarse_qt_upar is not None else args.coarse_qt),
                      "uperp": parse_coarse(args.coarse_qt_uperp if args.coarse_qt_uperp is not None else args.coarse_qt)}

    results, corr_items, table = {}, [], []
    for comp in ("upar", "uperp"):
        ax = axes[comp]
        qt_edges, u_edges = ax[0].edges, ax[-1].edges
        nj_edges = NJ_EDGES[comp] if args.binning == "qt_njets" else None
        folded = comp == "uperp" and fold_perp
        key = {"upar": "upar_plus_qt", "uperp": "abs_uperp" if folded else "uperp"}[comp]

        def prep(acc):
            d, dv = acc[comp]["data"]
            b, bv = acc[comp]["bkg"]
            m, mv = acc[comp]["dy"]
            d = d - args.bkg_scale * b
            # q_T rows: drop the underflow (NaN DeepMET), add the overflow to the last bin
            def rows(x):
                x = np.array(x, dtype=float)
                x[-2] += x[-1]
                return x[1:-1]
            nan_frac = {k: acc[comp][k][0][0].sum() / max(acc[comp][k][0].sum(), 1e-12) for k in ("data", "dy")}
            return rows(d), rows(m), rows(mv), rows(acc[comp]["data"][0]), nan_frac
        d, m, mv, draw, nan_frac = prep(acc_main)
        dq, mq, mvq, drawq, _ = prep(acc_qt)
        print(f"{comp}: NaN-DeepMET fraction (q_T underflow) data {nan_frac['data']:.4f}, DY MC {nan_frac['dy']:.4f}")
        # nJets: drop the underflow column (never filled), keep the overflow (>= last edge) as the last category
        nj_cols = list(range(1, d.shape[1])) if nj_edges is not None else [0]
        nq = d.shape[0]

        def make_cell(drow, mrow, mvrow):
            if folded:
                drow, e = fold(drow, u_edges); mrow, _ = fold(mrow, u_edges); mvrow, _ = fold(mvrow, u_edges)
            else:
                e = u_edges
            Fd = cdf_at_edges(drow, e, args.method, args.smooth_bins, folded)
            Fm = cdf_at_edges(mrow, e, args.method, args.smooth_bins, folded)
            if Fd is None or Fm is None:
                return None
            n_mc = mrow.sum() ** 2 / max(mvrow.sum(), 1e-12) if mrow.sum() > 0 else 0.0
            xf = np.linspace(e[0], e[-1], int(round((e[-1] - e[0]) / 0.05)) + 1)
            if args.method == "pchip":
                # monotone cubic interpolation of the CDF points; the data CDF is inverted on a 0.05 GeV table
                x = np.arange(e[0], e[-1] + 1e-9, args.grid_step)
                if not np.isclose(x[-1], e[-1]):
                    x = np.append(x, e[-1])
                Fm_x = np.clip(PchipInterpolator(e, Fm)(x), 0, 1)
                Fm_f = np.clip(PchipInterpolator(e, Fm)(xf), 0, 1)
                Fd_f = np.maximum.accumulate(np.clip(PchipInterpolator(e, Fd)(xf), 0, 1))
            else:
                x, Fm_x = e, Fm
                Fm_f, Fd_f = np.interp(xf, e, Fm), np.interp(xf, e, Fd)
            Fd_inv = Fd_f + 1e-12 * np.arange(len(Fd_f))
            inv = lambda pr: np.interp(pr, Fd_inv, xf)
            g, t, used = quantile_map(Fm_x, x, inv, n_mc, np.clip(drow, 0, None).sum(), args.tail_min_events, folded)
            # original (empirical) CDF points, for the plots
            emp_d = cdf_at_edges(drow, e, "direct", 0, folded); emp_m = cdf_at_edges(mrow, e, "direct", 0, folded)
            return dict(g=g, t=t, e=e, drow=drow, mrow=mrow, used=used, emp_d=emp_d, emp_m=emp_m, xf=xf, Fd_f=Fd_f, Fm_f=Fm_f,
                        n_mc=n_mc, n_data=float(np.clip(drow, 0, None).sum()))

        def enough(drow, mrow, mvrow):
            neff = mrow.sum() ** 2 / max(mvrow.sum(), 1e-12) if mrow.sum() > 0 else 0
            return neff >= args.min_neff and np.clip(drow, 0, None).sum() >= args.min_data, neff

        # q_T-only maps (default result, and the fallback for sparse q_T x nJets cells)
        qt_maps, qt_info = [], []
        for i in range(nq):
            j0 = i
            ok, neff = enough(dq[i, 0], mq[i, 0], mvq[i, 0])
            while not ok and j0 > 0:            # merge with lower q_T bins until enough events
                j0 -= 1
                ok, neff = enough(dq[j0:i + 1, 0].sum(0), mq[j0:i + 1, 0].sum(0), mvq[j0:i + 1, 0].sum(0))
            cell = make_cell(dq[j0:i + 1, 0].sum(0), mq[j0:i + 1, 0].sum(0), mvq[j0:i + 1, 0].sum(0))
            qt_maps.append(cell)
            qt_info.append(dict(merged_from=j0, neff=neff))
        COARSE = COARSE_BY_COMP[comp]

        def qt_group(jj, i):
            """fine q_T bin range (i0, i1) whose summed histograms give the map of fine bin i, jet category jj"""
            if nj_edges is None or int(nj_edges[jj]) not in COARSE:
                return i, i
            ge = COARSE[int(nj_edges[jj])]
            idx = [int(np.nonzero(np.isclose(qt_edges, x))[0][0]) for x in ge]      # raises if not a subset
            for a, b in zip(idx[:-1], idx[1:]):
                if a <= i < b:
                    return a, b - 1
            return i, i
        cells, group_cache = {}, {}
        for i in range(nq):
            for jj, j in enumerate(nj_cols):
                if nj_edges is None:
                    cells[(i, jj)] = (qt_maps[i], "qt" if qt_info[i]["merged_from"] == i else f"merged q_T bins {qt_info[i]['merged_from']}-{i}")
                    continue
                i0, i1 = qt_group(jj, i)
                if (jj, i0, i1) not in group_cache:
                    dr, mr, mvr = d[i0:i1 + 1, j].sum(0), m[i0:i1 + 1, j].sum(0), mv[i0:i1 + 1, j].sum(0)
                    ok, neff = enough(dr, mr, mvr)
                    tag = "cell" if i0 == i1 else f"q_T group {qt_edges[i0]:.0f}-{qt_edges[i1 + 1]:.0f}"
                    group_cache[(jj, i0, i1)] = (make_cell(dr, mr, mvr), tag) if ok else None
                    if not ok:
                        group_cache[(jj, i0, i1)] = ("fallback", f"fallback q_T-only (neff {neff:.0f})")
                got = group_cache[(jj, i0, i1)]
                cells[(i, jj)] = (qt_maps[i], got[1]) if got[0] == "fallback" else got

        # ---- closure: per (q_T, nJets) cell with the map used for that cell, and summed over nJets ----
        def closure_entry(i, parts, how):
            """parts: list of (data row, MC row, map); rows incl. u flow, unfolded."""
            dsum = msum = mcor = None
            for drow, mrow, cell in parts:
                if folded:
                    drow, e = fold(drow, u_edges); mrow, _ = fold(mrow, u_edges)
                else:
                    e = u_edges
                corr = transform_hist(mrow, e, cell["g"], cell["t"]) if cell else mrow
                dsum = drow if dsum is None else dsum + drow
                msum = mrow if msum is None else msum + mrow
                mcor = corr if mcor is None else mcor + corr
            md, sd = moments(dsum, e); mm, sm = moments(msum, e); mc, sc = moments(mcor, e)
            dn = np.clip(dsum[1:-1], 0, None); n_d = dn.sum()
            def chi2(x):
                xn = np.clip(x[1:-1], 0, None); xn = xn * n_d / max(xn.sum(), 1e-12)
                sel = (dn > 0) | (xn > 0)
                return float((((dn - xn) ** 2) / np.maximum(dn + xn, 1))[sel].sum()), int(sel.sum())
            c0, nb = chi2(msum); c1, _ = chi2(mcor)
            return dict(qlo=qt_edges[i], qhi=qt_edges[i + 1], n_data=float(n_d), mean_d=md, rms_d=sd, mean_mc=mm, rms_mc=sm,
                        mean_corr=mc, rms_corr=sc, chi2_before=c0, chi2_after=c1, nbins=nb, dsum=dsum, msum=msum, mcor=mcor, e=e, how=how)

        def map_for(i, jj):
            return (qt_maps[i], cells[(i, 0)][1]) if nj_edges is None else cells[(i, jj)]

        summ, summ_nj, nj_labels = [], None, None
        if acc_nj is not None:
            dn3, mn3, _, _, _ = prep(acc_nj)
            e_nj = NJ_EDGES[comp]
            nj_labels = [f"{int(x)}" for x in e_nj[:-1]] + [f">={int(e_nj[-1])}"]    # in-range bins + overflow
            summ_nj = [[] for _ in nj_labels]
            for i in range(nq):
                parts = []
                for jj, j in enumerate(range(1, dn3.shape[1])):
                    cell, how = map_for(i, jj)
                    summ_nj[jj].append(closure_entry(i, [(dn3[i, j], mn3[i, j], cell)], how))
                    parts.append((dn3[i, j], mn3[i, j], cell))
                summ.append(closure_entry(i, parts, map_for(i, 0)[1] if nj_edges is None else "per nJets cell"))
        else:
            for i in range(nq):
                summ.append(closure_entry(i, [(d[i, 0], m[i, 0], qt_maps[i])], cells[(i, 0)][1]))
        # map cells for the CDF plots: {category label: [(q_T bin index, cell, how), ...]}
        if nj_edges is None:
            cdf_cells = {"all jets": [(i, qt_maps[i], cells[(i, 0)][1]) for i in range(nq)]}
        else:
            labs = [f"{int(x)}" for x in nj_edges[:-1]] + [f">={int(nj_edges[-1])}"]
            cdf_cells = {f"nJets {labs[jj]}": [(i, cells[(i, jj)][0], cells[(i, jj)][1]) for i in range(nq)] for jj in range(len(nj_cols))}
        results[comp] = dict(key=key, summ=summ, summ_nj=summ_nj, nj_labels=nj_labels, qt_edges=qt_edges, folded=folded, cdf_cells=cdf_cells)

        # correctionlib node: Binning(qT) -> Binning(nJets) -> Binning(u) of linear Formulas
        def u_node(cell):
            g, t = cell["g"], cell["t"]
            slopes = np.diff(t) / np.diff(g)
            inter = t[:-1] - slopes * g[:-1]
            return cs.Binning(nodetype="binning", input="u", edges=[float(x) for x in g], flow="clamp",
                              content=[cs.Formula(nodetype="formula", expression="[0]+[1]*x", parser="TFormula",
                                                  variables=["u"], parameters=[float(a), float(b)])
                                       for a, b in zip(inter, slopes)])
        nj_bin_edges = [float(x) for x in nj_edges] + [float(nj_edges[-1]) + 1.0] if nj_edges is not None else [0.0, 1.0]
        qt_content = []
        for i in range(nq):
            nj_content = []
            for jj in range(len(nj_cols)):
                cell = cells[(i, jj)][0]
                if cell is None:        # no events at all: identity
                    g = np.array([-EXT, EXT]); cell = dict(g=g, t=g)
                nj_content.append(u_node(cell))
            qt_content.append(cs.Binning(nodetype="binning", input="nJets", edges=nj_bin_edges, flow="clamp", content=nj_content))
        corr_items.append(cs.CategoryItem(key=key, value=cs.Binning(nodetype="binning", input="qT", edges=[float(x) for x in qt_edges],
                                                                    flow="clamp", content=qt_content)))

    corr = cs.Correction(
        name=CORR_NAME, version=1,
        description=(f"DeepMET resolution tune recoil quantile mapping MC->data in Z->mumu ({args.year_label}), after the xy offset. "
                     f"binning {args.binning}, CDF method {args.method} (grid {args.grid_step:g} GeV, histogram smoothing {args.smooth_bins:g} bins, "
                     f"tail limit {args.tail_min_events:g} events), non-DY MC x {args.bkg_scale:g} "
                     f"subtracted from data. u_par stored as u_par + q_T; u_perp "
                     + ("folded: component abs_uperp, apply as sign(u_perp)*T(|u_perp|)." if fold_perp else "signed (component uperp).")),
        inputs=[cs.Variable(name="component", type="string", description="upar_plus_qt, abs_uperp or uperp"),
                cs.Variable(name="qT", type="real", description="q_T in GeV"),
                cs.Variable(name="nJets", type="real", description="jet multiplicity (ignored for binning qt)"),
                cs.Variable(name="u", type="real", description="u_par + q_T, |u_perp| or u_perp in GeV")],
        output=cs.Variable(name="u_corr", type="real", description="corrected u (same variable), GeV"),
        data=cs.Category(nodetype="category", input="component", content=corr_items),
    )
    cset = cs.CorrectionSet(schema_version=2, description="DeepMET recoil calibration", corrections=[corr])
    out_json = f"{args.outdir}/deepmet_recoil_{label}_{args.year_label}.json"
    with open(out_json, "w") as f:
        f.write(cset.model_dump_json(indent=1, exclude_unset=True))
    print("wrote", out_json)

    # ---- table ---------------------------------------------------------------------------------
    def write_rows(f, summ):
        for s in summ:
            f.write(f"{s['qlo']:5.0f}-{s['qhi']:5.0f} | {s['n_data']:10.0f} | {s['mean_d']:7.2f} {s['mean_mc']:7.2f} {s['mean_corr']:7.2f} | "
                    f"{s['rms_d']:6.2f} {s['rms_mc']:6.2f} {s['rms_corr']:6.2f} | {s['chi2_before']:9.0f} {s['chi2_after']:7.0f} {s['nbins']:4d} | {s['how']}\n")
    hdr = "q_T bin | data entries | mean data / MC / MC corr | rms data / MC / MC corr | chi2 before / after / nbins | map\n"
    with open(f"{args.outdir}/deepmet_recoil_{label}_summary.txt", "w") as f:
        for comp, r in results.items():
            f.write(f"# {r['key']}, all jets: {hdr}")
            write_rows(f, r["summ"])
        for comp, r in results.items():
            for lab, summ in zip(r["nj_labels"] or [], r["summ_nj"] or []):
                f.write(f"# {r['key']}, nJets {lab}: {hdr}")
                write_rows(f, summ)
    print(open(f"{args.outdir}/deepmet_recoil_{label}_summary.txt").read())

    # ---- plots ---------------------------------------------------------------------------------
    plt.style.use(hep.style.CMS)
    XLAB = {"upar_plus_qt": r"$u_\parallel + q_T$ [GeV]", "abs_uperp": r"$|u_\perp|$ [GeV]", "uperp": r"$u_\perp$ [GeV]"}

    def plot_closure(summ, xlab, fname, title=""):
        n = len(summ); ncol = 4; nrow = int(np.ceil(n / ncol))
        fig, axs = plt.subplots(2 * nrow, ncol, figsize=(5 * ncol, 6 * nrow), gridspec_kw={"height_ratios": [2, 1] * nrow})
        for k, s in enumerate(summ):
            a, ra = axs[2 * (k // ncol), k % ncol], axs[2 * (k // ncol) + 1, k % ncol]
            e = s["e"]; c = 0.5 * (e[1:] + e[:-1]); dn = np.clip(s["dsum"][1:-1], 0, None)
            for x, col, ls, lab in ((s["msum"], "tab:orange", "--", "MC"), (s["mcor"], "tab:blue", "-", "MC corr.")):
                xn = np.clip(x[1:-1], 0, None) * dn.sum() / max(np.clip(x[1:-1], 0, None).sum(), 1e-12)
                a.stairs(xn, e, color=col, ls=ls, label=lab)
                with np.errstate(invalid="ignore", divide="ignore"):
                    ra.stairs(np.where(xn > 0, dn / xn, np.nan), e, color=col, ls=ls)
            a.errorbar(c, dn, yerr=np.sqrt(dn), fmt="o", ms=2, color="black", label="Data - bkg")
            if dn.max() > 0:
                a.set_yscale("log"); a.set_ylim(max(dn[dn > 0].min(), 0.5) * 0.5, dn.max() * 5)
            fb = "" if s["how"] in ("qt", "cell", "per nJets cell") else " *"
            a.set_title(f"{title}$q_T$ {s['qlo']:.0f}-{s['qhi']:.0f} GeV{fb}", fontsize=13)
            ra.axhline(1, color="gray", lw=1); ra.set_ylim(0.5, 1.5); ra.set_xlabel(xlab, fontsize=12)
            if k == 0:
                a.legend(fontsize=11, title="* fallback / merged map" if any(x["how"] not in ("qt", "cell", "per nJets cell") for x in summ) else None,
                         title_fontsize=10)
        for k in range(n, nrow * ncol):
            axs[2 * (k // ncol), k % ncol].axis("off"); axs[2 * (k // ncol) + 1, k % ncol].axis("off")
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(f"{fname}.{ext}")
        plt.close(fig)

    def plot_vs_qt(ax_mean, ax_rms, summ, xlab, legend=True):
        qc = np.array([0.5 * (s["qlo"] + s["qhi"]) for s in summ])
        for k, mk, col, lab in (("d", "o", "black", "Data - bkg"), ("mc", "s", "tab:orange", "DY MC"), ("corr", "^", "tab:blue", "DY MC corrected")):
            ax_mean.plot(qc, [s[f"mean_{k}"] for s in summ], mk, color=col, label=lab, ms=5)
            ax_rms.plot(qc, [s[f"rms_{k}"] for s in summ], mk, color=col, label=lab, ms=5)
        ax_mean.set_xscale("log")
        if legend:
            ax_mean.legend(fontsize=12)

    for comp, r in results.items():
        xlab = XLAB[r["key"]]
        # all jets: response / resolution vs q_T and closure
        fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 10), sharex=True)
        plot_vs_qt(a1, a2, r["summ"], xlab)
        a1.set_ylabel(f"mean of {xlab}"); a2.set_ylabel(f"RMS of {xlab}"); a2.set_xlabel(r"$q_T$ [GeV]")
        hep.cms.label("Preliminary", data=True, ax=a1, rlabel=args.year_label)
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(f"{args.outdir}/recoil_{r['key']}_{label}_vs_qt.{ext}")
        plt.close(fig)
        plot_closure(r["summ"], xlab, f"{args.outdir}/recoil_{r['key']}_{label}_closure")
        if not r["summ_nj"]:
            continue
        # per jet bin: response / resolution vs q_T (one column per nJets) and one closure grid per nJets
        nj = len(r["nj_labels"])
        fig, axs = plt.subplots(2, nj, figsize=(4.5 * nj, 9), sharex=True, sharey="row")
        for jj, (lab, summ) in enumerate(zip(r["nj_labels"], r["summ_nj"])):
            plot_vs_qt(axs[0, jj], axs[1, jj], summ, xlab, legend=(jj == 0))
            axs[0, jj].set_title(f"nJets {lab}", fontsize=16); axs[1, jj].set_xlabel(r"$q_T$ [GeV]", fontsize=14)
        axs[0, 0].set_ylabel(f"mean of {xlab}", fontsize=14); axs[1, 0].set_ylabel(f"RMS of {xlab}", fontsize=14)
        fig.suptitle(f"{args.year_label}, map: {args.binning} {args.method}"
                     + (" (q_T-only map applied per jet bin: test, not a closure)" if args.binning == "qt" else " (per-cell closure)"), fontsize=16)
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(f"{args.outdir}/recoil_{r['key']}_{label}_vs_qt_per_nJets.{ext}")
        plt.close(fig)
        for lab, summ in zip(r["nj_labels"], r["summ_nj"]):
            tag = lab.replace(">=", "ge")
            if args.binning == "qt":
                # NOT a closure: the q_T-only map (derived summed over jets) applied to one jet bin = extrapolation test
                plot_closure(summ, xlab, f"{args.outdir}/recoil_{r['key']}_{label}_qTmapTest_nJets{tag}",
                             title=f"q_T-only map in nJets {lab}, ")
            else:
                plot_closure(summ, xlab, f"{args.outdir}/recoil_{r['key']}_{label}_closure_nJets{tag}", title=f"nJets {lab}, ")

    # ---- CDF plots: data vs MC, original (empirical points) and smoothed (curves), tails, and the map -------
    def plot_cdfs(entries, xlab, fname, title):
        n = len(entries); ncol = 4; nrow = int(np.ceil(n / ncol))
        fig, axs = plt.subplots(2 * nrow, ncol, figsize=(5 * ncol, 7 * nrow), gridspec_kw={"height_ratios": [1.5, 1.0] * nrow})
        for k, (i, cell, how) in enumerate(entries):
            a1, a3 = axs[2 * (k // ncol), k % ncol], axs[2 * (k // ncol) + 1, k % ncol]
            qlo, qhi = r_qt[i], r_qt[i + 1]
            fb = "" if how in ("qt", "cell") else f" [{how}]"
            a1.set_title(f"{title}, $q_T$ {qlo:.0f}-{qhi:.0f}{fb}", fontsize=10)
            if cell is None or cell.get("emp_d") is None:
                for a in (a1, a3):
                    a.text(0.5, 0.5, "no map", ha="center", transform=a.transAxes)
                continue
            e, xf = cell["e"], cell["xf"]
            # top: CDF (fraction of events below u), log scale; points = original, lines = smoothed (used for the map)
            a1.plot(e, cell["emp_d"], "o", ms=2.5, color="black", label="data - bkg (orig.)")
            a1.plot(e, cell["emp_m"], "s", ms=2.5, color="tab:orange", mfc="none", label="DY MC (orig.)")
            a1.plot(xf, cell["Fd_f"], "-", lw=1, color="black", label=f"data ({args.method})")
            a1.plot(xf, cell["Fm_f"], "-", lw=1, color="tab:orange", label=f"MC ({args.method})")
            a1.set_yscale("log"); a1.set_ylim(1e-5, 1.5); a1.set_ylabel("CDF (fraction below u)", fontsize=10)
            # bottom: the correction applied to an MC event at u; green = range of the CDF matching
            g, t = cell["g"], cell["t"]
            xs = np.linspace(e[0], e[-1], 400)
            a3.plot(xs, np.interp(xs, g, t) - xs, color="tab:blue", lw=1.2, label="correction")
            if cell.get("used"):
                a3.axvspan(*cell["used"], color="tab:green", alpha=0.12, label="from CDF matching")
            a3.axhline(0, color="gray", lw=0.8); a3.set_ylabel("correction u' - u [GeV]", fontsize=10)
            a3.set_xlabel(f"MC {xlab} (before correction)", fontsize=10)
            for a in (a1, a3):
                a.set_xlim(e[0], e[-1]); a.tick_params(labelsize=9)
            if k == 0:
                a1.legend(fontsize=8, loc="lower right")
                if cell.get("used"):
                    a3.legend(fontsize=8)
        for k in range(n, nrow * ncol):
            for r in range(2):
                axs[2 * (k // ncol) + r, k % ncol].axis("off")
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(f"{fname}.{ext}")
        plt.close(fig)

    for comp, r in results.items():
        r_qt = r["qt_edges"]
        for cat, entries in r["cdf_cells"].items():
            tag = cat.replace("nJets ", "nJets").replace(">=", "ge").replace(" ", "")
            plot_cdfs(entries, XLAB[r["key"]], f"{args.outdir}/recoil_{r['key']}_{label}_cdf_{tag}", f"{r['key']} {cat}")
    print("plots and summary in", args.outdir)


if __name__ == "__main__":
    main()
