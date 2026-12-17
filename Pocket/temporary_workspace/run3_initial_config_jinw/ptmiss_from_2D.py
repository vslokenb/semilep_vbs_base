# ptmiss_from_2D.py
#
# APPROXIMATE DeepMET pT^miss = sqrt(px^2 + py^2) and phi^miss = arctan2(py, px) from the separate
# (npvsGood, px) and (npvsGood, py) histograms, as written by apply_deepmet_xy_to_2D.py.
# In each npvsGood bin px and py are assumed independent: the pT^miss
# (phi^miss) distribution is the product of the two 1D distributions, mapped to pT^miss (phi^miss)
# with sub-bin sampling. The real px, py are not independent (events with large
# pT^miss are large in both), so the result is only approximate. As a check,
# the same method applied to the UNCORRECTED px, py is stored and can be
# compared with the measured uncorrected pT^miss (deepmet_resolution_tune).
#
# Writes into the input coffea file (in place, or -o):
#   deepmet_resolution_tune_approx         from uncorrected px, py (validation)
#   deepmet_resolution_tune_xycorr_approx  from corrected px, py
#   deepmet_resolution_tune_phi_approx, deepmet_resolution_tune_xycorr_phi_approx  (same for phi^miss)
# with the binning of deepmet_resolution_tune(_phi) (only cat x nominal variation filled).
#
# The independence assumption itself biases the shapes: for a non-Gaussian (heavy-tailed)
# isotropic MET the product of the px and py marginals piles up along the axes
# (phi = 0, +-pi/2, pi; +-10% ripple with period pi/2 here), and distorts pT^miss at
# large values. This bias is nearly the same before and after the correction, so the
# best estimate of the corrected distribution is the MEASURED uncorrected one times the
# approximate change from the correction, per dataset and bin:
#   deepmet_resolution_tune_xycorr_est     = deepmet_resolution_tune     x xycorr_approx / approx
#   deepmet_resolution_tune_xycorr_phi_est = deepmet_resolution_tune_phi x xycorr_phi_approx / phi_approx
# Bins where the approximation is not valid (approx < 0.5 x measured, e.g. pT^miss > 100 GeV
# since px, py are only histogrammed in +-100 GeV) are left uncorrected.
#
# Usage (PocketCoffea env):
#   python ptmiss_from_2D.py -i output_METcorr_2024/xycorr_from_2D/output_all.coffea
import argparse
import numpy as np
from coffea.util import load, save

UNCORR = ("deepmet_resolution_tune_px_vs_nPVGood", "deepmet_resolution_tune_py_vs_nPVGood")
CORR = ("deepmet_resolution_tune_xycorr_px_vs_nPVGood", "deepmet_resolution_tune_xycorr_py_vs_nPVGood")
# output name: (source 2D histograms, template 1D histogram, mapping (x, y) -> value, axis label)
OUTPUTS = {
    "deepmet_resolution_tune_approx": (UNCORR, "deepmet_resolution_tune", np.hypot,
        r"DeepMET $\sqrt{p_x^2+p_y^2}$, uncorr. (approx.) [GeV]"),
    "deepmet_resolution_tune_xycorr_approx": (CORR, "deepmet_resolution_tune", np.hypot,
        r"DeepMET $\sqrt{p_x^2+p_y^2}$, xy-corr. (approx.) [GeV]"),
    "deepmet_resolution_tune_phi_approx": (UNCORR, "deepmet_resolution_tune_phi", lambda x, y: np.arctan2(y, x),
        r"DeepMET $\arctan(p_y/p_x)$, uncorr. (approx.)"),
    "deepmet_resolution_tune_xycorr_phi_approx": (CORR, "deepmet_resolution_tune_phi", lambda x, y: np.arctan2(y, x),
        r"DeepMET $\arctan(p_y/p_x)$, xy-corr. (approx.)"),
}
# output name: (measured uncorrected, approx. uncorrected, approx. corrected, axis label)
ESTIMATES = {
    "deepmet_resolution_tune_xycorr_est": ("deepmet_resolution_tune", "deepmet_resolution_tune_approx",
        "deepmet_resolution_tune_xycorr_approx", r"DeepMET xy-corr. $p_T^{miss}$ (est.) [GeV]"),
    "deepmet_resolution_tune_xycorr_phi_est": ("deepmet_resolution_tune_phi", "deepmet_resolution_tune_phi_approx",
        "deepmet_resolution_tune_xycorr_phi_approx", r"DeepMET xy-corr. $\phi^{miss}$ (est.)"),
}


def mapped_hist(hx, hy, cat, var, pt_edges, nsub, func):
    """sum over npv bins of (px marginal x py marginal)/N, mapped by func(px, py) to the output bins."""
    ex, ey = hx.axes[3].edges, hy.axes[3].edges
    fx = (np.arange(nsub) + 0.5) / nsub
    xs = (ex[:-1, None] + np.diff(ex)[:, None] * fx).ravel()        # sub-bin points
    ys = (ey[:-1, None] + np.diff(ey)[:, None] * fx).ravel()
    ipt = np.digitize(func(xs[:, None], ys[None, :]), pt_edges) - 1   # -1 under, len overflow
    nb = len(pt_edges) - 1
    ipt = np.clip(ipt, -1, nb) + 1                                  # 0 under, 1..nb, nb+1 over
    vx = hx[{"cat": cat, "variation": var}].view(flow=True)
    vy = hy[{"cat": cat, "variation": var}].view(flow=True)
    out_w = np.zeros(nb + 2); out_w2 = np.zeros(nb + 2)
    for i in range(vx.value.shape[0]):
        wx, wy = vx.value[i, 1:-1], vy.value[i, 1:-1]
        nx, ny = wx.sum(), wy.sum()
        if nx <= 0 or ny <= 0:
            continue
        n = 0.5 * (vx.value[i].sum() + vy.value[i].sum())          # events in this npv bin
        n2 = 0.5 * (vx.variance[i].sum() + vy.variance[i].sum())
        px = np.repeat(wx / nx, nsub) / nsub
        py = np.repeat(wy / ny, nsub) / nsub
        prob = np.bincount(ipt.ravel(), weights=np.outer(px, py).ravel(), minlength=nb + 2)
        out_w += n * prob
        out_w2 += n2 * prob          # variance of a weighted count ~ sum w^2 x fraction
    return out_w, out_w2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-i", "--input", required=True)
    ap.add_argument("-o", "--output", default=None)
    ap.add_argument("--nsub", type=int, default=8, help="sub-points per px/py bin")
    args = ap.parse_args()
    o = load(args.input)
    for name, ((hxn, hyn), template, func, label) in OUTPUTS.items():
        o["variables"][name] = {}
        for sample, dd in o["variables"][template].items():
            o["variables"][name][sample] = {}
            for ds, ht in dd.items():
                h = ht.copy(); h.reset(); h.axes[2].label = label
                hx, hy = o["variables"][hxn][sample][ds], o["variables"][hyn][sample][ds]
                pt_edges = h.axes[2].edges
                for cat in h.axes["cat"]:
                    for var in hx.axes["variation"]:
                        if var not in h.axes["variation"]:
                            continue
                        w, w2 = mapped_hist(hx, hy, cat, var, pt_edges, args.nsub, func)
                        ic, iv = h.axes["cat"].index(cat), h.axes["variation"].index(var)
                        hv = h.view(flow=True)
                        hv.value[ic, iv, :] = w
                        hv.variance[ic, iv, :] = w2
                o["variables"][name][sample][ds] = h
    for name, (meas, a_unc, a_cor, label) in ESTIMATES.items():
        o["variables"][name] = {}
        for sample, dd in o["variables"][meas].items():
            o["variables"][name][sample] = {}
            for ds, hm in dd.items():
                h = hm.copy(); h.axes[2].label = label
                vu = o["variables"][a_unc][sample][ds].view(flow=True).value
                vc = o["variables"][a_cor][sample][ds].view(flow=True).value
                hv = h.view(flow=True)
                with np.errstate(invalid="ignore", divide="ignore"):
                    factor = np.where((vu > 0) & (vu > 0.5 * hv.value), vc / vu, 1.0)
                hv.value[...] = hv.value * factor
                hv.variance[...] = hv.variance * factor ** 2
                o["variables"][name][sample][ds] = h
    save(o, args.output or args.input)
    print("wrote", args.output or args.input, "with", list(OUTPUTS) + list(ESTIMATES))


if __name__ == "__main__":
    main()
