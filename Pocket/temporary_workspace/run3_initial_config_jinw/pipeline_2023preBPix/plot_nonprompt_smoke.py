#!/usr/bin/env python3
"""Plots from the config_nonprompt_2023_preBPix smoke output (1 file per dataset, UNSKIMMED + skim diagnostic).

Usage (my-env python): plot_nonprompt_smoke.py <smoke_outdir> <plotdir>

  1. deepmet_corr_vs_raw_*.png   corrected vs uncorrected DeepMET-res. MC: baseline. Data: QCD-35 region only
                                 (baseline data not plotted: it contains the signal region).
  2. skimloss_<lep>_<var>.png    data, QCD regions: loose/tight lepton all events vs events kept by the lnujj skim
  3. fr_<lep>_<var>.png          data raw FR = tight/loose (no prompt subtraction), all events vs in-skim
  4. datamc_shape_<lep>_<var>.png data vs MC (W 1J + TT semilep + DY 1J only), QCD-35, both NORMALISED to unit area:
                                 1 data file vs 1 file per MC sample has no common luminosity, so only shapes are meaningful.
Ratio pads of data/MC are 0.5-1.5 (convention); points outside are reported on the plot.
"""
import glob, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from coffea.util import load
from coffea import processor

LUMI = 17960.0
DATA = {"muon": "Muon0", "electron": "EGamma0"}
QCD = [f"qcd_enriched_{c}_deepmet_resolution_3j" for c in (30, 35, 40, 45)]
REF = QCD[1]
BLINDED = {"baseline", "baseline_inskim", "resolved_mu", "resolved_e", "boosted_mu", "boosted_e"}


def get(o, var, sample, cat, scale=True):
    """Sum over datasets of `sample`; MC scaled by 1/sum_genweights * lumi (weights already carry XS)."""
    vals = var2 = None
    edges = None
    for s, dss in o["variables"][var].items():
        if s != sample:
            continue
        if s in DATA.values():
            assert cat not in BLINDED, f"refusing to read data in {cat}"
        for ds, h in dss.items():
            sel = {"cat": cat}
            if "variation" in h.axes.name:
                sel["variation"] = "nominal"
            hh = h[sel]
            f = 1.0
            if scale and s not in DATA.values():
                f = 1.0 / o["sum_genweights"][ds]
            v = hh.values() * f
            w2 = (hh.variances() if hh.variances() is not None else hh.values()) * f * f
            vals = v if vals is None else vals + v
            var2 = w2 if var2 is None else var2 + w2
            edges = hh.axes[0].edges
    return vals, var2, edges


def step(ax, edges, vals, **kw):
    ax.stairs(vals, edges, **kw)


def ratio_pad(ax, edges, r, err, label, color="k"):
    cen = 0.5 * (edges[1:] + edges[:-1])
    ax.errorbar(cen, r, yerr=err, fmt="o", ms=3, color=color, label=label)
    ax.axhline(1, color="gray", lw=0.8)
    ax.set_ylim(0.5, 1.5)
    out = np.sum((r < 0.5) | (r > 1.5))
    if out:
        ax.text(0.02, 0.85, f"{out} point(s) outside 0.5-1.5", transform=ax.transAxes, fontsize=7, color="red")


def main():
    d, outd = sys.argv[1], sys.argv[2]
    os.makedirs(outd, exist_ok=True)
    fs = sorted(f for f in glob.glob(f"{d}/output_*.coffea") if "merged" not in f)
    o = processor.accumulate([load(f) for f in fs])
    samples = sorted({s for s in o["variables"]["muon_loose_pt"]})
    mc = [s for s in samples if s not in DATA.values()]
    short = {s: s.split("_Tune")[0] for s in mc}
    made = []

    # 1. DeepMET corrected vs raw
    fig, axes = plt.subplots(1, len(samples), figsize=(4 * len(samples), 3.6))
    for ax, s in zip(axes, samples):
        cat = REF if s in DATA.values() else "baseline"
        for name, ls, lab in (("deepmet_resolution_tune_raw", "--", "raw"), ("deepmet_resolution_tune_corr", "-", "corrected")):
            v, _, e = get(o, name, s, cat, scale=False)
            step(ax, e, v, ls=ls, label=f"{lab} (mean {np.sum(v*0.5*(e[1:]+e[:-1]))/max(v.sum(),1e-9):.1f})")
        ax.set_title(f"{short.get(s, s)}\n{cat.replace('_deepmet_resolution_3j','')}", fontsize=8)
        ax.set_xlabel("DeepMET res. $p_T^{miss}$ [GeV]"); ax.set_xlim(0, 150 if cat == "baseline" else 60)
        ax.legend(fontsize=7)
    axes[0].set_ylabel("events (weighted MC / raw data)")
    fig.suptitle("2023 preBPix FR smoke: DeepMET corrected vs uncorrected (1 file/dataset)", fontsize=9)
    fig.tight_layout(); p = f"{outd}/deepmet_corr_vs_raw.png"; fig.savefig(p, dpi=120); plt.close(fig); made.append(p)

    for lep, ds in DATA.items():
        for var in ("pt", "eta"):
            # 2. skim loss, loose and tight, all 4 QCD regions
            fig, axes = plt.subplots(2, 4, figsize=(16, 5.5), sharex=True, gridspec_kw={"height_ratios": [3, 1.3]})
            for i, cat in enumerate(QCD):
                ax, rx = axes[0, i], axes[1, i]
                for wp, col in (("loose", "C0"), ("tight", "C3")):
                    v, v2, e = get(o, f"{lep}_{wp}_{var}", ds, cat, scale=False)
                    vi, _, _ = get(o, f"{lep}_{wp}_{var}", ds, cat + "_inskim", scale=False)
                    step(ax, e, v, color=col, label=f"{wp}, all ({v.sum():.0f})")
                    step(ax, e, vi, color=col, ls="--", label=f"{wp}, in skim ({vi.sum():.0f})")
                    k = np.divide(vi, v, out=np.full_like(v, np.nan), where=v > 0)
                    ke = np.sqrt(np.clip(k * (1 - k), 0, None) / np.where(v > 0, v, 1))
                    ratio_pad(rx, e, k, ke, wp, color=col)
                ax.set_title(cat.replace("_deepmet_resolution_3j", ""), fontsize=9); ax.legend(fontsize=6)
                rx.set_ylabel("in skim / all", fontsize=8); rx.set_xlabel(f"{lep} {var}")
            axes[0, 0].set_ylabel(f"{ds} events")
            fig.suptitle(f"{ds} (1 file): {lep} loose/tight, all events vs kept by the lnujj skim", fontsize=10)
            fig.tight_layout(); p = f"{outd}/skimloss_{lep}_{var}.png"; fig.savefig(p, dpi=120); plt.close(fig); made.append(p)

            # 3. raw FR
            fig, axes = plt.subplots(1, 4, figsize=(16, 3.6), sharey=True)
            for ax, cat in zip(axes, QCD):
                for suf, mk, lab in (("", "o", "all"), ("_inskim", "s", "in skim")):
                    L, _, e = get(o, f"{lep}_loose_{var}", ds, cat + suf, scale=False)
                    T, _, _ = get(o, f"{lep}_tight_{var}", ds, cat + suf, scale=False)
                    fr = np.divide(T, L, out=np.full_like(L, np.nan), where=L > 0)
                    err = np.sqrt(np.clip(fr * (1 - fr), 0, None) / np.where(L > 0, L, 1))
                    cen = 0.5 * (e[1:] + e[:-1]) + (0 if suf == "" else 0.15 * np.diff(e))
                    ax.errorbar(cen, fr, yerr=err, fmt=mk, ms=3, label=f"{lab}: {T.sum()/max(L.sum(),1):.3f}")
                ax.set_title(cat.replace("_deepmet_resolution_3j", ""), fontsize=9); ax.set_xlabel(f"{lep} {var}")
                ax.set_ylim(0, 1.1); ax.legend(fontsize=7)
            axes[0].set_ylabel("tight / loose (raw data, no MC subtraction)")
            fig.suptitle(f"{ds} (1 file): raw {lep} FR, all events vs in skim", fontsize=10)
            fig.tight_layout(); p = f"{outd}/fr_{lep}_{var}.png"; fig.savefig(p, dpi=120); plt.close(fig); made.append(p)

            # 4. data vs MC shapes, QCD-35
            fig, axes = plt.subplots(2, 2, figsize=(10, 5.5), sharex=True, gridspec_kw={"height_ratios": [3, 1.3]})
            for j, wp in enumerate(("loose", "tight")):
                ax, rx = axes[0, j], axes[1, j]
                dv, _, e = get(o, f"{lep}_{wp}_{var}", ds, REF, scale=False)
                mcs = [get(o, f"{lep}_{wp}_{var}", s, REF)[0] * LUMI for s in mc]
                tot = np.sum(mcs, axis=0)
                if tot.sum() <= 0 or dv.sum() <= 0:
                    continue
                bottom = np.zeros_like(tot)
                for s, m in zip(mc, mcs):
                    ax.stairs(bottom + m / tot.sum(), e, baseline=bottom, fill=True, alpha=0.6, label=short[s])
                    bottom = bottom + m / tot.sum()
                cen = 0.5 * (e[1:] + e[:-1])
                dn = dv / dv.sum()
                ax.errorbar(cen, dn, yerr=np.sqrt(dv) / dv.sum(), fmt="ko", ms=3, label=f"{ds} ({dv.sum():.0f})")
                ax.set_title(f"{wp} {lep}, {REF.replace('_deepmet_resolution_3j','')}", fontsize=9); ax.legend(fontsize=6)
                tn = tot / tot.sum()
                r = np.divide(dn, tn, out=np.full_like(dn, np.nan), where=tn > 0)
                ratio_pad(rx, e, r, np.divide(np.sqrt(dv) / dv.sum(), tn, out=np.zeros_like(dn), where=tn > 0), "data/MC")
                rx.set_ylabel("data/MC (shape)", fontsize=8); rx.set_xlabel(f"{lep} {var}")
            axes[0, 0].set_ylabel("normalised to unit area")
            fig.suptitle(f"shape only: {ds} (1 file) vs prompt MC (W 1J, TT semilep, DY 1J; 1 file each). QCD multijet not in MC", fontsize=9)
            fig.tight_layout(); p = f"{outd}/datamc_shape_{lep}_{var}.png"; fig.savefig(p, dpi=120); plt.close(fig); made.append(p)
    print("\n".join(made))


if __name__ == "__main__":
    main()
