# vr_cuts_2023.py (2026-12-17): QCD validation region (VR) for the 2023 nonprompt estimate (user):
# relax the mT cut, keep a corrected-DeepMET < 30 GeV cut, require >= 4 jets OR (>= 2 jets + a boosted W candidate).
# Everything else as the analysis preselection (select_vbs_semileptonic): exactly 1 good lepton, no b-veto at preselection,
# optional low-pT W stitch (gen pT(W) < 40, for the W 1J/2J inclusive samples).
import awkward as ak
import numpy as np
from pocket_coffea.lib.cut_definition import Cut


def _jets_req(events):
    return (events.nJetGood >= 4) | ((events.nJetGood >= 2) & (events.nFatJetCandidate >= 1))


def select_qcd_vr(events, params, **kwargs):
    one_lep = events.nLeptonGood == 1
    low_met = events.DeepMETResolutionTuneCorr.pt < params["met_pt"]
    mask = one_lep & low_met & _jets_req(events)
    if params.get("apply_w_pt_stitch", False):
        mask = mask & (events.gen_w_pt_by_pdg < 40)
    return ak.values_astype(mask, np.bool_)


qcd_vr_presel = Cut(name="qcd_vr", params={"met_pt": 30.0, "apply_w_pt_stitch": False}, function=select_qcd_vr)
qcd_vr_w_pt_stitch_presel = Cut(name="qcd_vr", params={"met_pt": 30.0, "apply_w_pt_stitch": True}, function=select_qcd_vr)


def _cat(events, params, **kwargs):
    flav = (events.nMuonGood == 1) if params["lep"] == "mu" else (events.nElectronGood == 1)
    if params["topo"] == "resolved":
        topo = events.nJetGood >= 4
    elif params["topo"] == "boosted":
        topo = (events.nJetGood >= 2) & (events.nFatJetCandidate >= 1)
    else:
        topo = _jets_req(events)
    return ak.values_astype(flav & topo, np.bool_)


VR_CATEGORIES = {f"qcd_vr_{t}_{l}": [Cut(name=f"qcd_vr_{t}_{l}", params={"lep": l, "topo": t}, function=_cat)]
                 for t in ("incl", "resolved", "boosted") for l in ("mu", "e")}
