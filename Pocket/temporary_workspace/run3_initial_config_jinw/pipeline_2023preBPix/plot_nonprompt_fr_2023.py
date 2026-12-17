#!/usr/bin/env python3
"""Plots of the full 2023 preBPix FR measurement (config_nonprompt_2023_preBPix, output_nonprompt_2023_preBPix/).

Usage (my-env python): plot_nonprompt_fr_2023.py <campaign_outdir> <fr_dir> <plotdir>

  A  fr_map_<lep>_<cat>.png, weight_map_<lep>_<cat>.png
       2D pT x eta FR (prompt-MC subtracted) and weight FR/(1-FR), values printed per bin (from
       fr_dir/fakerate_2023_preBPix.coffea and lepton_weights_2023_preBPix.coffea).
  B  fr_1d_<lep>_<pt|eta>.png
       FR vs pT / eta: the 4 recoil-jet regions (30/35/40/45), contamination up/down band (prompt MC
       x1.1 / x0.9, from the *_contamination_{up,down}.coffea files) on the 35 region, and the raw
       data FR (no subtraction) for comparison.
  C  qcd_<cat>/<var>.png
       QCD-enriched region: data vs prompt MC stacked by process (W+jets, DY, top, other), data
       stream-matched (muon variables: Muon0+1; electron variables: EGamma0+1; DeepMET: all data).
       Ratio pad 0.5-1.5 (convention); QCD multijet is NOT in the MC, so data/MC is expected > 1 and
       off-scale points are reported on the plot.
  'baseline' contains the signal region: its data is never read (assert).
MC histograms in the outputs are already normalised to the luminosity (PocketCoffea postprocess).
"""
import glob, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mplhep as hep
plt.style.use(hep.style.CMS)   # CMS format is the default for every plot (user, 2026-12-10)
from coffea.util import load

QCD = [f"qcd_enriched_{c}_deepmet_resolution_3j" for c in (30, 35, 40, 45)]
REF = QCD[1]
BLINDED = {"baseline", "resolved_mu", "resolved_e", "boosted_mu", "boosted_e"}
DATA_STREAMS = {"muon": ("Muon0", "Muon1"), "electron": ("EGamma0", "EGamma1"), "deepmet": ("Muon0", "Muon1", "EGamma0", "EGamma1")}
GROUPS = [("W+jets", ("WtoLNu",), "#e76300"), ("DY", ("DYto2L",), "#3f90da"),
          ("top", ("TT", "TB", "Tbar", "TW"), "#bd1f01"), ("other (VV(V), Wgamma, VBF W)", ("ZZZ", "WG", "VBF"), "#94a4a2")]
LUMI_FB = 17.96
def cms(ax, extra=None, loc_extra=(0.04, 0.90)):
    """CMS label + lumi/energy header, and the region/selection text inside the axes."""
    hep.cms.label("Preliminary", data=True, lumi=LUMI_FB, com=13.6, year="2023 preBPix", ax=ax, fontsize=18)
    if extra:
        ax.text(*loc_extra, extra, transform=ax.transAxes, fontsize=13, va="top")


short = lambda c: c.replace("_deepmet_resolution_3j", "").replace("qcd_enriched_", "QCD recoil>")


def sel(h, cat):
    s = {"cat": cat}
    if "variation" in h.axes.name:
        s["variation"] = "nominal"
    return h[s]


def group_of(sample):
    for name, pre, _ in GROUPS:
        if sample.startswith(pre):
            return name
    return None


def load_campaign(d):
    """{var: {"data": {stream: hist}, "mc": {group: hist}}} per category is built lazily from the per-dataset files."""
    outs = []
    for f in sorted(glob.glob(f"{d}/output_*.coffea")):
        if "merged" in f or "output_all" in f:
            continue
        outs.append(load(f))
    return outs


def collect(outs, var, cat, streams):
    """Data hist (sum of the given streams) and MC hists per group, in category `cat` (projected 1D/2D)."""
    data = None; mc = {}
    for o in outs:
        for s, dss in o["variables"][var].items():
            for ds, h in dss.items():
                isdata = s.startswith(("Muon", "EGamma"))
                if isdata:
                    assert cat not in BLINDED, f"refusing to read data in {cat}"
                    if s not in streams:
                        continue
                    x = sel(h, cat)
                    data = x if data is None else data + x
                else:
                    g = group_of(s)
                    x = sel(h, cat)
                    mc[g] = x if g not in mc else mc[g] + x
    return data, mc


def annotate_2d(ax, vals, xe, ye, fmt="{:.2f}"):
    for i in range(len(xe) - 1):
        for j in range(len(ye) - 1):
            v = vals[i, j]
            if np.isfinite(v):
                ax.text(0.5 * (xe[i] + xe[i + 1]), 0.5 * (ye[j] + ye[j + 1]), fmt.format(v), ha="center", va="center", fontsize=10, color="w" if v < 0.75 * np.nanmax(vals) else "k")


def plot_maps(fr, w, outd, made):
    for lep in ("muon", "electron"):
        for cat in QCD:
            for obj, name, label, vmax in ((fr, f"{lep}_tighttoloose_pt_eta_fakerate", "FR = tight / loose (prompt MC subtracted)", 1.0),
                                           (w, f"{lep}_pt_eta_weights", "weight = FR / (1 - FR)", None)):
                h = sel(obj[name], cat)
                vals = h.values(); xe, ye = h.axes[0].edges, h.axes[1].edges
                # display the open last pT bin up to 100 on a compressed axis: plot in bin-index space for pT
                fig, ax = plt.subplots(figsize=(14, 9))
                xi = np.arange(len(xe))
                m = ax.pcolormesh(xi, ye, vals.T, cmap="viridis", vmin=0, vmax=vmax if vmax else np.nanpercentile(vals, 98))
                annotate_2d(ax, vals, xi, ye)
                ax.set_xticks(xi); ax.set_xticklabels([f"{e:g}" for e in xe])
                ax.set_xlabel(f"{lep} $p_T$ [GeV] (bins not to scale)"); ax.set_ylabel(f"{lep} $\\eta$")
                fig.colorbar(m, ax=ax, label=label)
                cms(ax)
                ax.set_title(f"{lep}, {short(cat)} GeV, $\\geq$3 jets", fontsize=14, loc="center", pad=32)
                fig.tight_layout()
                p = f"{outd}/{'fr' if obj is fr else 'weight'}_map_{lep}_{short(cat).replace('QCD recoil>', 'recoil')}.png"
                fig.savefig(p, dpi=130); plt.close(fig); made.append(p)


def ratio_err(t, l, vt, vl):
    r = np.divide(t, l, out=np.full_like(t, np.nan), where=l > 0)
    e = np.abs(r) * np.sqrt(np.divide(vt, t**2, out=np.zeros_like(t), where=t != 0) + np.divide(vl, l**2, out=np.zeros_like(l), where=l != 0))
    return r, e


def plot_fr_1d(fr, up, dn, outs, outd, made):
    for lep in ("muon", "electron"):
        for var in ("pt", "eta"):
            fig, ax = plt.subplots(figsize=(10, 8))
            L = sel(fr[f"{lep}_loose_{var}"], REF); edges = L.axes[0].edges
            # contamination band on the reference region
            band = []
            for obj in (up, dn):
                t, l = sel(obj[f"{lep}_tight_{var}"], REF).values(), sel(obj[f"{lep}_loose_{var}"], REF).values()
                band.append(np.divide(t, l, out=np.full_like(t, np.nan), where=l > 0))
            lo, hi = np.fmin(*band), np.fmax(*band)
            ax.fill_between(edges, np.append(lo, lo[-1]), np.append(hi, hi[-1]), step="post", color="#3f90da", alpha=0.25,
                            label=f"{short(REF)}: contamination up/down (prompt MC x1.1 / x0.9)")
            cen = 0.5 * (edges[1:] + edges[:-1]); wid = np.diff(edges)
            for k, (cat, mk) in enumerate(zip(QCD, ("v", "o", "^", "s"))):
                T, L = sel(fr[f"{lep}_tight_{var}"], cat), sel(fr[f"{lep}_loose_{var}"], cat)
                r, e = ratio_err(T.values(), L.values(), T.variances(), L.variances())
                ax.errorbar(cen + (k - 1.5) * 0.06 * wid, r, yerr=e, fmt=mk, ms=4, label=f"{short(cat)} GeV")
            # raw data FR (no subtraction), reference region, stream-matched
            dT, _ = collect(outs, f"{lep}_tight_{var}", REF, DATA_STREAMS[lep])
            dL, _ = collect(outs, f"{lep}_loose_{var}", REF, DATA_STREAMS[lep])
            rr, _ = ratio_err(dT.values(), dL.values(), dT.variances(), dL.variances())
            ax.stairs(rr, dL.axes[0].edges, color="k", ls="--", label=f"raw data, no subtraction ({short(REF)})")
            ax.set_ylim(0, 1.05); ax.set_ylabel("fake rate = tight / loose"); ax.set_xlabel(lep + (" $p_T$ [GeV]" if var == "pt" else r" $\eta$"))
            cms(ax, f"{lep} fake rate, prompt MC subtracted")
            ax.legend(fontsize=12, loc="lower right" if var == "pt" else "lower center")
            fig.tight_layout(); p = f"{outd}/fr_1d_{lep}_{var}.png"; fig.savefig(p, dpi=130); plt.close(fig); made.append(p)


def plot_qcd_region(outs, outd, made):
    variables = [(f"{lep}_{wp}_{v}", lep) for lep in ("muon", "electron") for wp in ("loose", "tight") for v in ("pt", "eta", "phi")]
    variables += [("deepmet_resolution_tune_corr", "deepmet"), ("deepmet_resolution_tune_raw", "deepmet")]
    summary = []
    for cat in QCD:
        cd = f"{outd}/qcd_{short(cat).replace('QCD recoil>', 'recoil')}"; os.makedirs(cd, exist_ok=True)
        for var, kind in variables:
            data, mc = collect(outs, var, cat, DATA_STREAMS[kind])
            edges = data.axes[0].edges
            bw = np.diff(edges); variable = not np.allclose(bw, bw[0])
            dens = bw if variable else np.ones_like(bw)   # variable binning -> plot per unit of x
            fig, (ax, rx) = plt.subplots(2, 1, figsize=(10, 10), sharex=True, gridspec_kw={"height_ratios": [3, 1], "hspace": 0.05})
            bottom = np.zeros(len(edges) - 1); mctot = np.zeros_like(bottom); mcvar = np.zeros_like(bottom)
            for name, _, col in GROUPS:
                if name not in mc:
                    continue
                v = mc[name].values(); mcvar += mc[name].variances()
                ax.stairs((bottom + v) / dens, edges, baseline=bottom / dens, fill=True, color=col, alpha=0.85, label=f"{name} ({v.sum():.0f})")
                bottom = bottom + v
            mctot = bottom
            cen = 0.5 * (edges[1:] + edges[:-1]); dv = data.values()
            ax.errorbar(cen, dv / dens, yerr=np.sqrt(dv) / dens, fmt="ko", ms=3, label=f"data {'+'.join(DATA_STREAMS[kind])} ({dv.sum():.0f})")
            ax.set_ylabel("events / bin width" if variable else "events / bin"); ax.legend(fontsize=13, title="prompt MC only (no QCD multijet)", title_fontsize=12, loc="upper right")
            cms(ax, f"{short(cat)} GeV, $\\geq$3 jets\nDeepMET<30, $m_T$<30")
            ax.set_ylim(0, ax.get_ylim()[1] * 1.45)
            r = np.divide(dv, mctot, out=np.full_like(dv, np.nan), where=mctot > 0)
            re = np.divide(np.sqrt(dv), mctot, out=np.zeros_like(dv), where=mctot > 0)
            rx.errorbar(cen, r, yerr=re, fmt="ko", ms=3); rx.axhline(1, color="gray", lw=0.8)
            rx.set_ylim(0.5, 1.5); rx.set_ylabel("Data / MC")
            off = int(np.sum((r > 1.5) | (r < 0.5)))
            if off:
                rx.text(0.02, 0.8, f"{off}/{np.sum(np.isfinite(r))} points outside 0.5-1.5 (inclusive data/MC = {dv.sum()/mctot.sum():.2f}; QCD not in MC)",
                        transform=rx.transAxes, fontsize=11, color="red")
            rx.set_xlabel(data.axes[0].label)
            if kind == "deepmet":
                rx.set_xlim(0, 60)
            p = f"{cd}/{var}.png"; fig.savefig(p, dpi=120, bbox_inches="tight"); plt.close(fig); made.append(p)
            summary.append((cat, var, dv.sum(), mctot.sum()))
    return summary


def main():
    d, frd, outd = sys.argv[1], sys.argv[2], sys.argv[3]
    os.makedirs(outd, exist_ok=True)
    fr = load(f"{frd}/fakerate_2023_preBPix.coffea")
    w = load(f"{frd}/lepton_weights_2023_preBPix.coffea")
    up = load(f"{frd}/lepton_weights_2023_preBPix_contamination_up.coffea")
    dn = load(f"{frd}/lepton_weights_2023_preBPix_contamination_down.coffea")
    outs = load_campaign(d)
    made = []
    plot_maps(fr, w, outd, made)
    plot_fr_1d(fr, up, dn, outs, outd, made)
    summary = plot_qcd_region(outs, outd, made)
    print(f"{len(made)} plots in {outd}")
    print("QCD region, data / prompt MC (stream-matched):")
    for cat, var, dsum, msum in summary:
        if var.endswith("_pt") or var == "deepmet_resolution_tune_corr":
            print(f"  {short(cat):18s} {var:30s} data {dsum:9.0f}  prompt MC {msum:9.0f}  MC/data {msum/dsum:.3f}")


if __name__ == "__main__":
    main()
