# deepmet_corrections.py
#
# 2024 DeepMET (resolution tune) corrections, as derived in DY->mumu:
#   1. xy offset vs PV.npvsGood, data and MC        (derive_deepmet_xy_corrections.py)
#        px -= offset(datatype, "px", npvsGood), py -= offset(datatype, "py", npvsGood)
#   2. Gaussian smearing of MC px, py after step 1   (derive_deepmet_smearing.py)
#        px += sigma("px", npvsGood) * rng("px", run, luminosityBlock, event)   (same for py)
#      rng is a per-event deterministic N(0,1) (correctionlib HashPRNG); data are not smeared.
#
# corrected_deepmet(events, is_mc, xy_json, smear_json=None) returns a record (pt, phi, px, py);
# with smear_json=None only step 1 is applied.
#
# 2023: step 1 (xy offset) + hadronic-recoil quantile mapping of MC instead of the smearing
#   (derive_deepmet_recoil.py, README_deepmet_recoil_recipe.md, CMS DeepMET paper arXiv:2509.12012 Sec. 8.2):
# recoil_corrected_deepmet(events, is_mc, xy_json, recoil_json, leptons, njets) returns (pt, phi, px, py).
import awkward as ak
import numpy as np
import correctionlib

_CSETS = {}


def _cset(path):
    if path not in _CSETS:
        _CSETS[path] = correctionlib.CorrectionSet.from_file(path)
    return _CSETS[path]


def corrected_deepmet(events, is_mc, xy_json, smear_json=None,
                      xy_correction="DeepMETResolutionTune_xy_offset", met="DeepMETResolutionTune"):
    met_obj = events[met]
    npv = ak.to_numpy(events.PV.npvsGood).astype(np.float64)
    px = ak.to_numpy(met_obj.pt * np.cos(met_obj.phi))
    py = ak.to_numpy(met_obj.pt * np.sin(met_obj.phi))

    offset = _cset(xy_json)[xy_correction]
    datatype = "mc" if is_mc else "data"
    px = px - offset.evaluate(datatype, "px", npv)
    py = py - offset.evaluate(datatype, "py", npv)

    if is_mc and smear_json:
        cs = _cset(smear_json)
        sigma, rng = cs["DeepMETResolutionTune_xy_smear_sigma"], cs["DeepMETResolutionTune_xy_smear_rng"]
        ids = [ak.to_numpy(events[f]).astype(np.int64) for f in ("run", "luminosityBlock", "event")]
        px = px + sigma.evaluate("px", npv) * rng.evaluate("px", *ids)
        py = py + sigma.evaluate("py", npv) * rng.evaluate("py", *ids)

    return ak.zip({"pt": np.hypot(px, py), "phi": np.arctan2(py, px), "px": px, "py": py})


# ------------------------------------------------------------------------------------------------
# Hadronic-recoil calibration (2023)
def gen_lepton_qt(events):
    """Vector sum (px, py) of the prompt generator-level charged leptons and neutrinos of the hard process
    (status 1, |pdgId| in 11-14, 16, isPrompt or isDirectPromptTauDecayProduct), and their number per event.
    By transverse-momentum balance the true hadronic recoil is minus this vector, for any process
    (Z, W, ttbar (semi-/dileptonic), tW, VV, VBS)."""
    gp = events.GenPart
    apdg = abs(gp.pdgId)
    flags = gp.statusFlags
    prompt = ((flags & 1) != 0) | ((flags & (1 << 5)) != 0)          # isPrompt | isDirectPromptTauDecayProduct
    lep = (apdg == 11) | (apdg == 12) | (apdg == 13) | (apdg == 14) | (apdg == 16)
    p = gp[(gp.status == 1) & prompt & lep]
    qx = ak.to_numpy(ak.sum(p.pt * np.cos(p.phi), axis=1)).astype(np.float64)
    qy = ak.to_numpy(ak.sum(p.pt * np.sin(p.phi), axis=1)).astype(np.float64)
    return qx, qy, ak.to_numpy(ak.num(p))


def recoil_corrected_deepmet(events, is_mc, xy_json, recoil_json, leptons, njets,
                             recoil_correction="DeepMETResolutionTune_recoil_qmap",
                             xy_correction="DeepMETResolutionTune_xy_offset", met="DeepMETResolutionTune"):
    """DeepMET after the xy offset (data and MC) and, for MC, the hadronic-recoil quantile mapping.

    MC, per event (README_deepmet_recoil_recipe.md, section 3):
      p_vis = vector sum of `leptons` (the reconstructed charged leptons of the selection, e.g. LeptonGood)
      q_T   = generator-level prompt leptons + neutrinos (gen_lepton_qt); events without any: q_T = p_vis
      u     = -(MET_xy + p_vis);  u_par = u . q^,  u_perp = u . n^,  n^ = (-q^_y, q^_x)
      u_par'  = T("upar_plus_qt", q_T, nJets, u_par + q_T) - q_T
      u_perp' = sign(u_perp) * T("abs_uperp", q_T, nJets, |u_perp|)
      MET'  = -(p_vis + u_par' q^ + u_perp' n^)
    njets: jet multiplicity with the SAME definition as in the derivation (workflow_METcorr_recoil_2023.py:
    jet_selection(..., "LeptonGood") and pT > 50 GeV for 2.5 < |eta| < 4.7).
    Events with NaN DeepMET or q_T = 0 keep MET_xy. Data: MET_xy only.
    NB: the derivation used q_T = p_T(mumu) (reco) in Z->mumu; here q_T is generator level (differs from the
    reco dimuon only by the muon resolution in DY)."""
    met_xy = corrected_deepmet(events, is_mc, xy_json, xy_correction=xy_correction, met=met)
    px, py = np.asarray(met_xy.px, dtype=np.float64), np.asarray(met_xy.py, dtype=np.float64)
    if not is_mc:
        return met_xy

    vx = ak.to_numpy(ak.sum(leptons.pt * np.cos(leptons.phi), axis=1)).astype(np.float64)
    vy = ak.to_numpy(ak.sum(leptons.pt * np.sin(leptons.phi), axis=1)).astype(np.float64)
    gx, gy, ngen = gen_lepton_qt(events)
    qx, qy = np.where(ngen > 0, gx, vx), np.where(ngen > 0, gy, vy)
    qt = np.hypot(qx, qy)
    ok = np.isfinite(px) & np.isfinite(py) & np.isfinite(qt) & (qt > 0)

    px_new, py_new = px.copy(), py.copy()
    if ok.any():
        q, qhx, qhy = qt[ok], qx[ok] / qt[ok], qy[ok] / qt[ok]
        ux, uy = -(px[ok] + vx[ok]), -(py[ok] + vy[ok])
        upar = ux * qhx + uy * qhy
        uperp = -ux * qhy + uy * qhx
        nj = np.asarray(njets, dtype=np.float64)[ok]
        T = _cset(recoil_json)[recoil_correction]
        upar_new = T.evaluate("upar_plus_qt", q, nj, upar + q) - q
        uperp_new = np.sign(uperp) * T.evaluate("abs_uperp", q, nj, np.abs(uperp))
        ux_new = upar_new * qhx - uperp_new * qhy
        uy_new = upar_new * qhy + uperp_new * qhx
        px_new[ok] = -(vx[ok] + ux_new)
        py_new[ok] = -(vy[ok] + uy_new)
    return ak.zip({"pt": np.hypot(px_new, py_new), "phi": np.arctan2(py_new, px_new), "px": px_new, "py": py_new})
