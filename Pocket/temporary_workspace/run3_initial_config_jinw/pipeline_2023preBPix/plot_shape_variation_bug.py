#!/usr/bin/env python3
"""Smoke 2026-12-10, MC only (W+jets 2J PTLNu-100to200, 1 file): nominal vs shape/weight variations, showing
the DeepMET replace_met compounding bug (shape variations lose most events). Usage: <coffea> <outdir> [var] [cat]"""
import sys, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, mplhep as hep
from coffea.util import load
plt.style.use(hep.style.CMS)
f, outd = sys.argv[1], sys.argv[2]
var = sys.argv[3] if len(sys.argv) > 3 else "mjj_vbs"
cat = sys.argv[4] if len(sys.argv) > 4 else "baseline"
o = load(f); h = list(list(o["variables"][var].values())[0].values())[0]
nom = h[{"cat": cat, "variation": "nominal"}]; e = nom.axes[0].edges; n = nom.values()
SETS = [("pileupUp", "pileup Up (weight var.)", "#94a4a2", "-"),
        ("sf_mu_idUp", "muon ID SF Up (weight var.)", "#717581", "--"),
        ("AK4PFPuppi_JES_Regrouped_AbsoluteUp", "JES Absolute Up", "#3f90da", "-"),
        ("AK4PFPuppi_JES_Regrouped_AbsoluteDown", "JES Absolute Down", "#3f90da", "--"),
        ("AK4PFPuppi_JERUp", "AK4 JER Up", "#bd1f01", "-"),
        ("AK8PFPuppi_JERUp", "AK8 JER Up", "#832db6", "-"),
        ("ele_scaleUp", "electron scale Up", "#ffa90e", "-"),
        ("muon_scaleUp", "muon scale Up", "#a96b59", "-")]
fig, (ax, rx) = plt.subplots(2, 1, figsize=(11, 11), sharex=True, gridspec_kw={"height_ratios": [3, 1.4], "hspace": 0.05})
ax.stairs(n, e, color="k", lw=2.5, label=f"nominal ({n.sum():.3g})")
for key, lab, col, ls in SETS:
    v = h[{"cat": cat, "variation": key}].values()
    ax.stairs(v, e, color=col, ls=ls, lw=1.8, label=f"{lab} ({v.sum()/n.sum():.2f}x)")
    rx.stairs(np.divide(v, n, out=np.full_like(v, np.nan), where=n > 0), e, color=col, ls=ls, lw=1.8)
rx.axhline(1, color="k", lw=1); rx.set_ylim(-0.2, 1.4); rx.set_ylabel("variation / nominal")
rx.set_xlabel(nom.axes[0].label); ax.set_ylabel("events (W+jets, 1 file, lumi-scaled)")
ax.set_yscale("log"); ax.set_ylim(max(n[n > 0].min() * 0.05, 1e-1), n.max() * 50)
hep.cms.label("Private Work", data=False, lumi=17.96, com=13.6, year="2023 preBPix", ax=ax, fontsize=18)
ax.text(0.03, 0.95, f"{cat}, smoke test (BUG: DeepMET re-corrected\nin every shape-variation pass)", transform=ax.transAxes, fontsize=14, va="top", color="#bd1f01")
ax.legend(fontsize=12, loc="upper right", ncol=1)
p = f"{outd}/shape_variation_bug_{var}_{cat}.png"; fig.savefig(p, dpi=110, bbox_inches="tight"); print(p)
