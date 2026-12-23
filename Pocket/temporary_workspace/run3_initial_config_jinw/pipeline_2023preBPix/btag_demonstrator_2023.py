#!/usr/bin/env python3
"""b-tag SF demonstrator, 2023 preBPix vs postBPix (CR only, no blinded categories).

Per CR and era: data / fb^-1 (full data), MC / fb^-1 with and without the fixed-WP b-tag SF (sf_btag_fixedwp; MC = same
15-files-per-sample subset processed twice, normalisation preserved), data/MC with and without the SF.
Writes a table (txt) and a CMS-style figure.
"""
import glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mplhep as hep
from coffea.util import load

J = "/work/users/vsloken-fnal/semilep_vbs_base/Pocket/temporary_workspace/run3_initial_config_jinw"
LUMI = {"preBPix": 17.96, "postBPix": 9.68}
CATS = ["resolved_mu_WCR", "resolved_e_WCR", "boosted_mu_WCR", "boosted_e_WCR",
        "resolved_mu_TTCR", "resolved_e_TTCR", "boosted_mu_TTCR", "boosted_e_TTCR"]
DATA = {"preBPix": f"{J}/output_semilep_v2_2023_preBPix/output_c01_g1[6-9]_2023_preBPix.coffea",
        "postBPix": f"{J}/crdata_v2_2023_postBPix/output_*Era*.coffea"}


def sumw(pattern, data):
    out = {c: 0.0 for c in CATS}
    for f in glob.glob(pattern):
        o = load(f)
        for c in CATS:
            for ds, by in o["sumw"][c].items():
                for s, v in by.items():
                    isd = s.startswith(("Muon", "EGamma"))
                    if isd != data:
                        continue
                    if isd and (("_mu_" in c) != s.startswith("Muon")):
                        continue
                    out[c] += v["nominal"]
    return out


res = {}
for E in ("preBPix", "postBPix"):
    d = sumw(DATA[E], True)
    m_w = {c: a + b for (c, a), b in zip(sumw(f"{J}/btagdemo_{E}_with/output_*.coffea", False).items(),
                                         sumw(f"{J}/btagdemo_{E}_with_stitch/output_*.coffea", False).values())}
    m_n = {c: a + b for (c, a), b in zip(sumw(f"{J}/btagdemo_{E}_no/output_*.coffea", False).items(),
                                         sumw(f"{J}/btagdemo_{E}_no_stitch/output_*.coffea", False).values())}
    res[E] = (d, m_w, m_n)

lines = ["2023 b-tag SF demonstrator: yields per fb^-1 (data: full; MC: 15 files/sample, nominal, no nonprompt)", ""]
hdr = f"{'category':18s} {'era':9s} {'data/fb':>9s} {'MC+bSF/fb':>10s} {'MC noSF/fb':>10s} {'bSF eff':>8s} {'d/MC +bSF':>10s} {'d/MC noSF':>10s}"
lines.append(hdr)
for c in CATS:
    for E in ("preBPix", "postBPix"):
        d, mw, mn = (x[c] / LUMI[E] for x in res[E])
        lines.append(f"{c:18s} {E:9s} {d:9.1f} {mw:10.1f} {mn:10.1f} {mw/mn:8.3f} {d/mw:10.3f} {d/mn:10.3f}")
    rd = (res['postBPix'][0][c] / LUMI['postBPix']) / (res['preBPix'][0][c] / LUMI['preBPix'])
    rw = (res['postBPix'][1][c] / LUMI['postBPix']) / (res['preBPix'][1][c] / LUMI['preBPix'])
    rn = (res['postBPix'][2][c] / LUMI['postBPix']) / (res['preBPix'][2][c] / LUMI['preBPix'])
    lines.append(f"{'':18s} {'post/pre':9s} {rd:9.3f} {rw:10.3f} {rn:10.3f}")
txt = "\n".join(lines)
print(txt)
open(f"{J}/pipeline_2023preBPix/btag_demonstrator_2023.txt", "w").write(txt + "\n")

# figure (linear): top = post/pre per fb^-1 for data, MC with SF, MC without SF; bottom = data/MC per era with/without SF
plt.style.use(hep.style.CMS)
fig, (ax, rax) = plt.subplots(2, 1, figsize=(16, 12), gridspec_kw={"height_ratios": (1, 1)}, sharex=True)
x = np.arange(len(CATS))
per = {E: [np.array([v[c] / LUMI[E] for c in CATS]) for v in res[E]] for E in res}
for i, (lab, mk, col) in enumerate((("data", "o", "k"), ("MC with b-tag SF", "s", "tab:green"), ("MC without b-tag SF", "D", "tab:orange"))):
    ax.plot(x + (i - 1) * 0.2, per["postBPix"][i] / per["preBPix"][i], mk, color=col, ms=10, label=lab)
ax.axhline(1, ls="--", c="gray"); ax.set_ylim(0.85, 1.15); ax.set_ylabel("postBPix / preBPix  (per fb$^{-1}$)")
ax.legend(ncol=3, fontsize=14, loc="upper right")
off = 0
for E, col, dx in (("preBPix", "tab:blue", -0.15), ("postBPix", "tab:red", 0.15)):
    d, mw, mn = per[E]
    for r, mf, lab in ((d / mw, col, f"{E}, with b-tag SF"), (d / mn, "none", f"{E}, without b-tag SF")):
        rax.plot(x + dx, np.clip(r, 0.52, 1.48), "o", color=col, mfc=mf, ms=10, label=lab)
        off += int((r > 1.5).sum() + (r < 0.5).sum())
rax.axhline(1, ls="--", c="gray"); rax.set_ylim(0.5, 1.5); rax.set_ylabel("data / MC (no nonprompt)")
rax.set_xticks(x); rax.set_xticklabels([c.replace("_", " ") for c in CATS], rotation=30, ha="right", fontsize=14)
rax.legend(ncol=2, fontsize=12, loc="lower left")
if off: rax.text(0.99, 0.95, f"{off} points above 1.5 drawn at the pad edge (W CRs: nonprompt not included)", transform=rax.transAxes, ha="right", va="top", fontsize=12)
hep.cms.label("Preliminary", data=True, ax=ax, com=13.6, lumi="17.96 / 9.68", year="2023")
out = f"{J}/plots_btag_demonstrator_2023/btag_sf_demonstrator_CR_2023.png"
import os; os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out, dpi=90, bbox_inches="tight")
print("figure:", out)
