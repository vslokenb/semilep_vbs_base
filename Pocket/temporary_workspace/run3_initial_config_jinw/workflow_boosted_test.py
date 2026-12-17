# workflow.py
import awkward as ak
import numpy as np
from pocket_coffea.workflows.base import BaseProcessorABC
from pocket_coffea.utils.configurator import Configurator
from pocket_coffea.lib.objects import lepton_selection, jet_selection, btagging, soft_lepton_selection
from types import SimpleNamespace
import vector
import math
import xgboost as xgb
vector.register_awkward()

import correctionlib
import os as _os

# ── WvsQCD SF correctionlib ───────────────────────────────────────────
_WVSQCD_PATH = _os.path.join(
    _os.path.dirname(_os.path.abspath(__file__)),
    "output_boosted_control/fj_WvsQCD_SF_tau21cut.json",
)
_wvsqcd_cache = {}

_WVSQCD_SYST_KEYS = [
    "nominal",
    "stat_up", "stat_down",
    "pileup_up", "pileup_down",
    "sf_btag_up", "sf_btag_down",
    "sf_partonshower_isr_up", "sf_partonshower_isr_down",
    "sf_partonshower_fsr_up", "sf_partonshower_fsr_down",
    "JES_up", "JES_down",
    "JER_up", "JER_down",
]




def _get_wvsqcd():
    if _WVSQCD_PATH not in _wvsqcd_cache:
        cset = correctionlib.CorrectionSet.from_file(_WVSQCD_PATH)
        _wvsqcd_cache[_WVSQCD_PATH] = cset["fj_WvsQCD_SF_tau21cut"]
    return _wvsqcd_cache[_WVSQCD_PATH]


def _compute_wvsqcd_sf(candidate_boost, gen_parts, isMC):
    """Evaluate WvsQCD SF for the leading fatjet candidate, all syst variations.

    fjtype = 'matched' if any gen W boson (|pdgId|=24) is within dR<0.8 of the
    fatjet, else 'unmatched'.  Events without a fatjet, or with score/msd out of
    the SF range, receive SF=1.
    Returns dict: {syst_key: np.ndarray(n_ev)} for all keys in _WVSQCD_SYST_KEYS.
    """
    n_ev = len(candidate_boost)
    ones = np.ones(n_ev, dtype=np.float64)

    if not isMC:
        return {k: ones.copy() for k in _WVSQCD_SYST_KEYS}

    corr = _get_wvsqcd()

    # Gen-matching on the full collection, then take the leading entry.
    gen_W = gen_parts[(np.abs(gen_parts.pdgId) == 24)]
    dR_fj_w = candidate_boost.metric_table(gen_W)          # (n_ev, n_fj, n_genW)
    is_matched_coll = ak.sum(dR_fj_w < 0.8, axis=2) > 0   # (n_ev, n_fj)
    is_matched = ak.to_numpy(ak.fill_none(ak.firsts(is_matched_coll), False))

    lead_fj  = ak.firsts(candidate_boost)
    has_fj   = ak.to_numpy(~ak.is_none(lead_fj))
    fj_msd   = ak.to_numpy(ak.fill_none(lead_fj.msoftdrop, -1.0))
    fj_score = ak.to_numpy(ak.fill_none(lead_fj.particleNetWithMass_WvsQCD, -1.0))

    fjtype_arr = np.where(is_matched, "matched", "unmatched")
    valid = (has_fj & (fj_score >= 0.0) & (fj_score <= 1.0) &
             (fj_msd >= 40.0) & (fj_msd < 200.0))
    score_cl = np.clip(fj_score, 0.0, 0.9999)
    msd_cl   = np.clip(fj_msd, 40.0, 199.9)

    result = {}
    for syst_key in _WVSQCD_SYST_KEYS:
        sf = ones.copy()
        for ft in ("matched", "unmatched"):
            mask = valid & (fjtype_arr == ft)
            if not mask.any():
                continue
            sf[mask] = corr.evaluate(syst_key, ft, msd_cl[mask], score_cl[mask])
        result[syst_key] = sf

    return result



# ── ZvsQCD SF correctionlib ───────────────────────────────────────────
_ZVSQCD_PATH = _os.path.join(
    _os.path.dirname(_os.path.abspath(__file__)),
    "output_boosted_control/fj_WvsQCD_SF_tau21cut.json",
)
_zvsqcd_cache = {}

_ZVSQCD_SYST_KEYS = [
    "nominal",
    "stat_up", "stat_down",
    "pileup_up", "pileup_down",
    "sf_btag_up", "sf_btag_down",
    "sf_partonshower_isr_up", "sf_partonshower_isr_down",
    "sf_partonshower_fsr_up", "sf_partonshower_fsr_down",
    "JES_up", "JES_down",
    "JER_up", "JER_down",
]


def _get_zvsqcd():
    if _ZVSQCD_PATH not in _zvsqcd_cache:
        cset = correctionlib.CorrectionSet.from_file(_ZVSQCD_PATH)
        _zvsqcd_cache[_ZVSQCD_PATH] = cset["fj_WvsQCD_SF_tau21cut"]
    return _zvsqcd_cache[_ZVSQCD_PATH]


def _compute_zvsqcd_sf(candidate_boost, gen_parts, isMC):
    """Evaluate ZvsQCD SF for the leading fatjet candidate, all syst variations.

    fjtype = 'matched' if any gen Z boson (|pdgId|=23) is within dR<0.8 of the
    fatjet, else 'unmatched'.  Events without a fatjet, or with score/msd out of
    the SF range, receive SF=1.
    Returns dict: {syst_key: np.ndarray(n_ev)} for all keys in _ZVSQCD_SYST_KEYS.
    """
    n_ev = len(candidate_boost)
    ones = np.ones(n_ev, dtype=np.float64)

    if not isMC:
        return {k: ones.copy() for k in _ZVSQCD_SYST_KEYS}

    corr = _get_zvsqcd()

    # Gen-matching on the full collection, then take the leading entry.
    gen_Z = gen_parts[(np.abs(gen_parts.pdgId) == 23)]
    dR_fj_z = candidate_boost.metric_table(gen_Z)          # (n_ev, n_fj, n_genZ)
    is_matched_coll = ak.sum(dR_fj_z < 0.8, axis=2) > 0   # (n_ev, n_fj)
    is_matched = ak.to_numpy(ak.fill_none(ak.firsts(is_matched_coll), False))

    lead_fj  = ak.firsts(candidate_boost)
    has_fj   = ak.to_numpy(~ak.is_none(lead_fj))
    fj_msd   = ak.to_numpy(ak.fill_none(lead_fj.msoftdrop, -1.0))
    fj_score = ak.to_numpy(ak.fill_none(lead_fj.particleNetWithMass_ZvsQCD, -1.0))

    fjtype_arr = np.where(is_matched, "matched", "unmatched")
    valid = (has_fj & (fj_score >= 0.0) & (fj_score <= 1.0) &
             (fj_msd >= 40.0) & (fj_msd < 200.0))
    score_cl = np.clip(fj_score, 0.0, 0.9999)
    msd_cl   = np.clip(fj_msd, 40.0, 199.9)

    result = {}
    for syst_key in _ZVSQCD_SYST_KEYS:
        sf = ones.copy()
        for ft in ("matched", "unmatched"):
            mask = valid & (fjtype_arr == ft)
            if not mask.any():
                continue
            sf[mask] = corr.evaluate(syst_key, ft, msd_cl[mask], score_cl[mask])
        result[syst_key] = sf

    return result


# ── tau21 SF correctionlib ─────────────────────────────────────────────
_TAU21SF_PATH = _os.path.join(
    _os.path.dirname(_os.path.abspath(__file__)),
    "output_boosted_control/fj_tau21_SF.json",
)
_tau21sf_cache = {}

_TAU21_SYST_KEYS = [
    "nominal",
    "stat_up", "stat_down",
    "pileup_up", "pileup_down",
    "sf_btag_up", "sf_btag_down",
    "sf_partonshower_isr_up", "sf_partonshower_isr_down",
    "sf_partonshower_fsr_up", "sf_partonshower_fsr_down",
    "JES_up", "JES_down",
    "JER_up", "JER_down",
]


def _get_tau21sf():
    if _TAU21SF_PATH not in _tau21sf_cache:
        cset = correctionlib.CorrectionSet.from_file(_TAU21SF_PATH)
        _tau21sf_cache[_TAU21SF_PATH] = cset["fj_tau21_SF"]
    return _tau21sf_cache[_TAU21SF_PATH]


def _compute_tau21_sf(candidate_boost_notau21, gen_parts, isMC):
    """Evaluate tau21 SF for the leading fatjet (no tau21 cut), all syst variations.

    fjtype = 'matched' if any gen W (|pdgId|=24) OR Z (|pdgId|=23) is within dR<0.8,
    else 'unmatched'.  Events without a fatjet receive SF=1.
    Returns dict: {syst_key: np.ndarray(n_ev)} for all keys in _TAU21_SYST_KEYS.
    """
    n_ev = len(candidate_boost_notau21)
    ones = np.ones(n_ev, dtype=np.float64)

    if not isMC:
        return {k: ones.copy() for k in _TAU21_SYST_KEYS}

    corr = _get_tau21sf()

    gen_V = gen_parts[(np.abs(gen_parts.pdgId) == 24) | (np.abs(gen_parts.pdgId) == 23)]
    dR_fj_v = candidate_boost_notau21.metric_table(gen_V)
    is_matched_coll = ak.sum(dR_fj_v < 0.8, axis=2) > 0
    is_matched = ak.to_numpy(ak.fill_none(ak.firsts(is_matched_coll), False))

    lead_fj = ak.firsts(candidate_boost_notau21)
    has_fj = ak.to_numpy(~ak.is_none(lead_fj))
    t1 = ak.to_numpy(ak.fill_none(lead_fj.tau1, np.nan))
    t2 = ak.to_numpy(ak.fill_none(lead_fj.tau2, np.nan))
    fj_tau21 = np.where((t1 > 0) & np.isfinite(t1), t2 / t1, np.nan)

    fjtype_arr = np.where(is_matched, "matched", "unmatched")
    valid = has_fj & np.isfinite(fj_tau21)
    tau21_cl = np.clip(np.where(valid, fj_tau21, 0.0), 0.0, 0.9999)

    result = {}
    for syst_key in _TAU21_SYST_KEYS:
        sf = ones.copy()
        for ft in ("matched", "unmatched"):
            mask = valid & (fjtype_arr == ft)
            if not mask.any():
                continue
            sf[mask] = corr.evaluate(syst_key, ft, tau21_cl[mask])
        result[syst_key] = sf

    return result


METDef = "DeepMETResolutionTune"

def veto_jer_forward_unmatched(jets,variations):
    """
    Run 3 AK4 Puppi jets:
    Disable JER smearing for unmatched jets in 2.5 < |eta| < 3.0
    """

    abs_eta = np.abs(jets.eta)

    veto_pt = (
        (abs_eta > 2.5)
        & (abs_eta < 3.0)
        & (jets.genJetIdx < 0)
        & (jets.pt_sf_jer != 0)
    )

    veto_mass = (
        (abs_eta > 2.5)
        & (abs_eta < 3.0)
        & (jets.genJetIdx < 0)
        & (jets.mass_sf_jer != 0)
    )
    # Nominal
    jets["pt"] = ak.where(veto_pt, jets.pt/jets.pt_sf_jer, jets.pt)
    jets["mass"] = ak.where(veto_mass, jets.mass/jets.mass_sf_jer, jets.mass)
    # Systematics (important!)
    if "pt_JER_up" in jets.fields:
        jets["pt_JER_up"] = ak.where(veto_pt, jets.pt, jets.pt_JER_up)
    if "pt_jer_down" in jets.fields:
        jets["pt_JER_down"] = ak.where(veto_pt, jets.pt, jets.pt_JER_down)
    if "mass_JER_up" in jets.fields:
        jets["mass_JER_up"] = ak.where(veto_mass, jets.mass, jets.mass_JER_up)
    if "mass_JER_down" in jets.fields:
        jets["mass_JER_down"] = ak.where(veto_mass, jets.mass, jets.mass_JER_down)
    for var in jets.fields:
        if "pt_JES" in var and ("up" in var or "down" in var):
            jets[var] = ak.where(veto_pt, jets[var] / jets.pt_sf_jer, jets[var])
        if "mass_JES" in var and ("up" in var or "down" in var):
            jets[var] = ak.where(veto_mass, jets[var] / jets.mass_sf_jer, jets[var])

    return jets



def compute_MT(lep, met):
    return np.sqrt( #CHANGED mT DEFINITION TO USE PUPPIMET
            2.0 * lep.pt * met.pt * (1.0 - np.cos(lep.delta_phi(met)))
        )
class VBSSemileptonicProcessor(BaseProcessorABC):
    """
        - Build LeptonGood and JetGood (lepton-clean)
        - Identifies VBS tagging jets as the pair with the highest mjj
        - Reconstructs the hadronic W with two non-VBS jets that minimize |m-80.4|
        - Calculates auxiliary variables for histograms (mt, pt/eta, dR, etc.)
    """

    # WvsQCD fatjet tagger SF modifier names
    _WVSQCD_MODIFIERS = [
        f"sf_wvsqcd_{v}{d}"
        for v in ["stat", "pileup", "sf_btag", "sf_partonshower_isr",
                  "sf_partonshower_fsr", "JES", "JER"]
        for d in ["Up", "Down"]
    ]

    # ZvsQCD fatjet tagger SF modifier names
    _ZVSQCD_MODIFIERS = [
        f"sf_zvsqcd_{v}{d}"
        for v in ["stat", "pileup", "sf_btag", "sf_partonshower_isr",
                  "sf_partonshower_fsr", "JES", "JER"]
        for d in ["Up", "Down"]
    ]

    # tau21 SF modifier names — must match Tau21SFWeight._variations exactly
    _TAU21_MODIFIERS = [
        f"sf_tau21_{v}{d}"
        for v in ["stat", "pu", "btag", "isr", "fsr", "jes", "jer"]
        for d in ["Up", "Down"]
    ]
    def __init__(self, cfg: Configurator):
        super().__init__(cfg)

    # 1) object-level preselection
    def apply_object_preselection(self, variation):
        ev = self.events
        def _tau21(fj):
            t1 = ak.fill_none(getattr(fj, "tau1", None), np.nan)
            t2 = ak.fill_none(getattr(fj, "tau2", None), np.nan)
            return ak.where((t1 > 0) & np.isfinite(t1), t2 / t1, np.nan)
        ev["Electron", "etaSC"] = ev.Electron.eta + ev.Electron.deltaEtaSC

        # Good Leptons

        tight_criteria = SimpleNamespace(
            object_preselection = {
                "Muon": {
                    "pt": 26.0,
                    "eta": 2.4,
                    "id": "tightId",
                    "iso": 0.15,
                }
            }
        )

        ev["MuonGood_0"]     = lepton_selection(ev, "Muon", tight_criteria)
        mu = ev.MuonGood_0
        mask_muon_ip = (
            (np.abs(mu.dxy) < 0.2) & (np.abs(mu.dz) < 0.5)
        )

        ev["MuonGood"] = mu[mask_muon_ip]
        mask_good_ele_kin = ( ev.Electron.pt > 35 ) & ( np.abs(ev.Electron.eta) < 2.4) & ( ev.Electron.cutBased >= 3 )
        ev["ElectronGood_0"] = ev.Electron[mask_good_ele_kin]
        ele = ev.ElectronGood_0
        mask_ele_ip = (
            (np.abs(ele.dxy) < 0.05) & (np.abs(ele.eta) < 1.5) & (np.abs(ele.dz) < 0.1)
        ) | (
            (np.abs(ele.dxy) < 0.1) & (np.abs(ele.eta) >= 1.5) & (np.abs(ele.eta) < 2.4) & (np.abs(ele.dz) < 0.2)
        )

        ev["ElectronGood"] = ele[mask_ele_ip]
        veto_criteria = SimpleNamespace(
            object_preselection = {
                "Muon": {
                    "pt": 10.0,
                    "eta": 2.4,
                    "id": "looseId",
                    "iso": 500.0,
                }
            }
        )

        medium_criteria = SimpleNamespace(
            object_preselection = {
                "Muon": {
                    "pt": 26.0,
                    "eta": 2.4,
                    "id": "mediumId",
                    "iso": 500.0,
                }
            }
        )

        loose_criteria = SimpleNamespace(
            object_preselection = {
                "Muon": {
                    "pt": 26.0,
                    "eta": 2.4,
                    "id": "looseId",
                    "iso": 500.0,
                }
            }
        )


        # Good Leptons
        ev["MuonVeto"]     = lepton_selection(ev, "Muon", veto_criteria)
        ev["MuonMedium"]     = lepton_selection(ev, "Muon", medium_criteria)
        ev["MuonLoose"]     = lepton_selection(ev, "Muon", loose_criteria)


        mask_ele_loose = (ev.Electron.pt > 35) & (np.abs(ev.Electron.eta) < 2.4) & (ev.Electron.cutBased >=1 )
        ev["ElectronLoose"] = ev.Electron[mask_ele_loose]
        mask_ele_medium = (ev.Electron.pt > 35) & (np.abs(ev.Electron.eta) < 2.4) & (ev.Electron.cutBased >=2 )
        ev["ElectronMedium"] = ev.Electron[mask_ele_medium]
        mask_ele_veto = (ev.Electron.pt > 10) & (np.abs(ev.Electron.eta) < 2.4) & (ev.Electron.cutBased >=1 )
        ev["ElectronVeto"]     = ev.Electron[mask_ele_veto]


        leptons = ak.with_name(
            ak.concatenate([ev.MuonGood, ev.ElectronGood], axis=1),
            "PtEtaPhiMCandidate",
        )

        medium_lep = ak.with_name(
            ak.concatenate([ev.MuonMedium, ev.ElectronMedium], axis=1),
            "PtEtaPhiMCandidate",
        )
        loose_lep = ak.with_name(
            ak.concatenate([ev.MuonLoose, ev.ElectronLoose], axis=1),
            "PtEtaPhiMCandidate",
        )
        ev["LeptonLoose"] = loose_lep[ak.argsort(loose_lep.pt, ascending=False)]

        ev["LeptonGood"] = leptons[ak.argsort(leptons.pt, ascending=False)]

        lead_lep = ak.firsts(ev.LeptonGood)
        lead_lep_loose = ak.firsts(ev.LeptonLoose)


        ev["JetGood_0"], _ = jet_selection(ev, "Jet", self.params, self._year,"LeptonLoose") #MAYBE THIS SHOULD BE LOOSE LEPTON
        if self._isMC:
            for jet_type, jet_coll_name in self.params.jets_calibration.collection[self._year].items():
                if jet_coll_name == "Jet":
                    JEC_type = jet_type
            ev.JetGood_1 = veto_jer_forward_unmatched(ev.JetGood_0,self.params.jets_calibration.variations[JEC_type][self._year])
        else:
            ev.JetGood_1 = ev.JetGood_0
        mask_jet_cleaning = (ev.JetGood_1.pt>50) | (abs(ev.JetGood_1.eta)<2.5)
        ev["JetGood"] = ev.JetGood_1[mask_jet_cleaning]
        ev["JetGoodCentral"] = ev.JetGood[abs(ev.JetGood.eta)<2.4]

        #TODO: jet_selection_nanoaodv12 only used for 2022, check other versions for other years.
        #ev["FatJetGood"], _ = jet_selection(ev,"FatJet", self.params, self._year, "LeptonGood")
        ev["FatJetGood"] = ev.FatJet[abs(ev.FatJet.eta)<2.4]
        ev["FatJetGood", "idx"] = ak.local_index(ev.FatJetGood, axis=1)
        dR_fatjets_lep = ev.FatJetGood.metric_table(ev.LeptonGood)
        mask_lepjet_cleaning = ak.prod(dR_fatjets_lep > 0.8, axis=2) == 1
        #separation = ak.fill_none(ev.etGood.metric_table(ev.candidate_boost), np.nan)
        #ev["separation"] = dR_jets_jet
        #ev["separation_after_cleaning"] = ak.fill_none(ev.JetGood[mask_jet_cleaning].metric_table(ev.candidate_boost), np.nan)

        # far_enough_from_ak8 = (separation > 0.8)
        ev["FatJetGood"] = ev.FatJetGood[mask_lepjet_cleaning]
        ev["FatJetGood", "idx"] = ak.local_index(ev.FatJetGood, axis=1)


        #ev["candidate_boost"] = ev.FatJetGood[(_tau21(ev.FatJetGood) < 0.45) & (ev.FatJetGood.msoftdrop < 250) & (ev.FatJetGood.msoftdrop > 40) & (ev.FatJetGood.pt > 200)]
        ev["candidate_boost"] = ev.FatJetGood[(ev.FatJetGood.msoftdrop < 250) & (ev.FatJetGood.msoftdrop > 40) & (ev.FatJetGood.pt > 200)]
        ev["candidate_boost" ,"tau21"] = _tau21(ev.candidate_boost)
        ev["candidate_boost" ,"abseta"] = abs(ev.candidate_boost.eta)
        ev["candidate_boost_tau21cut"] = ev.candidate_boost[ev.candidate_boost.tau21 < 0.45]
        ev["candidate_boost_tau21cut_lead"] = ak.firsts(ev.candidate_boost_tau21cut)
        if self._isMC:
            ev["gen_W"] = ev.GenPart[abs(ev.GenPart.pdgId)==24]
            dR_candidate_genW = ev.candidate_boost.metric_table(ev.gen_W)
            mask_matchW = ak.sum(dR_candidate_genW<0.8,axis=2) > 0
            ev["candidate_boost_matched"] = ev.candidate_boost[mask_matchW]
            ev["candidate_boost_unmatched"] = ev.candidate_boost[~mask_matchW]

        dR_jets_jet = ev.JetGood.metric_table(ev.candidate_boost)
        mask_jet_cleaning = ak.prod(dR_jets_jet > 0.8, axis=2) == 1
        separation = ak.fill_none(ev.JetGood.metric_table(ev.candidate_boost), np.nan)

        ev["JetGood"] = ev.JetGood[mask_jet_cleaning]
        ev["JetGood", "idx"] = ak.local_index(ev.JetGood, axis=1)

        # b-tagging
        #b_mask = (np.abs(ev.JetGood.eta) < 2.5) & (ev.JetGood.btagDeepB > 0.15)
        #b_mask = (np.abs(ev.JetGood.eta) < 2.5) & (ev.JetGood.btagDeepB > 0.1355)
        #ev["BJet_csv"] = ev.JetGood[b_maskT]
        #ev["BJet_csv"] = ev.JetGood[b_mask]
        ev["BJetTight"] = btagging(
            ev.JetGood[np.abs(ev.JetGood.eta) < 2.5],
            self.params.btagging.working_point[self._year],
            wp="T",
        )
        ev["BJetLoose"] = btagging(
            ev.JetGood[np.abs(ev.JetGood.eta) < 2.5],
            self.params.btagging.working_point[self._year],
            wp=self.params.object_preselection.Jet.btag.wp,
        )


        # ------------- W Leptonic -------------
        #lead_lep = ak.firsts(ev.LeptonGood)
        ev["mt_w_leptonic"] = compute_MT(lead_lep, ev.PuppiMET)
        ev["mt_w_leptonic_deepMET_resolutiontune"] = compute_MT(lead_lep, ev.DeepMETResolutionTune)
        ev["mt_w_leptonic_deepMET_responsetune"] = compute_MT(lead_lep, ev.DeepMETResponseTune)
        ev["mt_w_leptonic_loose"] = compute_MT(lead_lep_loose, ev.PuppiMET)
        ev["mt_w_leptonic_deepMET_resolutiontune_loose"] = compute_MT(lead_lep_loose, ev.DeepMETResolutionTune)
        ev["mt_w_leptonic_deepMET_responsetune_loose"] = compute_MT(lead_lep_loose, ev.DeepMETResponseTune)


        ############ mll check
        has2l = ak.num(ev.LeptonGood) == 2
        ll = ak.combinations(ev.LeptonGood, 2, fields=["lep1", "lep2"])
        ll["m_ll"] = (ll.lep1 + ll.lep2).mass

        idx_ll = ak.argmax(ll.m_ll, axis=1, keepdims=True)
        ev["ll"] = ak.mask(ll[idx_ll], has2l)
        ##############
        ##############

        ev["w_lep_pt"]  = ak.fill_none(lead_lep.pt, np.nan)
        ev["w_lep_eta"] = ak.fill_none(lead_lep.eta, np.nan)
        ev["w_lep_phi"] = ak.fill_none(lead_lep.phi, np.nan)

        if self._isMC:
            dress_lep = ak.firsts(ev.GenDressedLepton)
            gen_met = ev.GenMET
            ev["gen_w_pt_dressed"] = (dress_lep + gen_met).pt
            w_pt_dressed = ak.firsts(ev.gen_w_pt_dressed, axis=-1)
            w_pt_direct = ak.firsts(ev.GenPart[abs(ev.GenPart.pdgId) == 24].pt, axis=-1)
            ev["gen_w_pt_by_pdg"] = ak.fill_none(w_pt_direct, w_pt_dressed)
        # ── WvsQCD scale factor (MC only, leading fatjet) ──────────────────
        _ones = np.ones(len(ev))
        if self._isMC:
            _wvsqcd_sfs = _compute_wvsqcd_sf(ev.candidate_boost_tau21cut, ev.GenPart, True)
            _zvsqcd_sfs = _compute_zvsqcd_sf(ev.candidate_boost_tau21cut, ev.GenPart, True)
        else:
            _wvsqcd_sfs = {k: _ones.copy() for k in _WVSQCD_SYST_KEYS}
            _zvsqcd_sfs = {k: _ones.copy() for k in _ZVSQCD_SYST_KEYS}

        for _k, _v in _wvsqcd_sfs.items():
            ev[f"sf_wvsqcd_{_k}"] = _v
        for _k, _v in _zvsqcd_sfs.items():
            ev[f"sf_zvsqcd_{_k}"] = _v
        _sf_wvsqcd_c = _wvsqcd_sfs["nominal"]
        _sf_zvsqcd_c = _zvsqcd_sfs["nominal"]
        # ── tau21 scale factor (MC only, leading fatjet without tau21 cut) ────
        if self._isMC:
            _tau21_sfs = _compute_tau21_sf(ev.candidate_boost, ev.GenPart, True)
        else:
            _tau21_sfs = {k: _ones.copy() for k in _TAU21_SYST_KEYS}

        for _k, _v in _tau21_sfs.items():
            ev[f"sf_tau21_{_k}"] = _v
        _sf_tau21_c = _tau21_sfs["nominal"]



    def count_objects(self, variation):
        ev = self.events
        ev["nMuonGood"]     = ak.num(ev.MuonGood)
        ev["nElectronGood"] = ak.num(ev.ElectronGood)
        ev["nLeptonGood"]   = ev.nMuonGood + ev.nElectronGood
        ev["nJetGood"]      = ak.num(ev.JetGood)
        ev["nJetGoodCentral"]      = ak.num(ev.JetGoodCentral)
        ev["nBoostCandidate"] = ak.num(ev.candidate_boost)

        ev["nBJetTight"]     = ak.num(ev.BJetTight)
        ev["nBJetLoose"]     = ak.num(ev.BJetLoose)

        
        ev["nMuonVeto"]     = ak.num(ev.MuonVeto)
        ev["nElectronVeto"] = ak.num(ev.ElectronVeto)
        ev["nLeptonVeto"]   = ev.nMuonVeto + ev.nElectronVeto