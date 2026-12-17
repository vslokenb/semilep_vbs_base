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

        mask_gen_muon_good = ( np.abs(ev.GenDressedLepton.pdgId) == 13 ) & ( ev.GenDressedLepton.pt > 26) & ( np.abs(ev.GenDressedLepton.eta) < 2.4 )
        mask_gen_muon_veto = ( np.abs(ev.GenDressedLepton.pdgId) == 13 ) & ( ev.GenDressedLepton.pt > 10) & ( np.abs(ev.GenDressedLepton.eta) < 2.4 )
        ev["GenMuonGood"] = ev.GenDressedLepton[mask_gen_muon_good]
        ev["GenMuonVeto"] = ev.GenDressedLepton[mask_gen_muon_veto]

        mask_ele_loose = (ev.Electron.pt > 35) & (np.abs(ev.Electron.eta) < 2.4) & (ev.Electron.cutBased >=1 )
        ev["ElectronLoose"] = ev.Electron[mask_ele_loose]
        mask_ele_medium = (ev.Electron.pt > 35) & (np.abs(ev.Electron.eta) < 2.4) & (ev.Electron.cutBased >=2 )
        ev["ElectronMedium"] = ev.Electron[mask_ele_medium]
        mask_ele_veto = (ev.Electron.pt > 10) & (np.abs(ev.Electron.eta) < 2.4) & (ev.Electron.cutBased >=1 )
        ev["ElectronVeto"]     = ev.Electron[mask_ele_veto]

        mask_gen_ele_good = ( np.abs(ev.GenDressedLepton.pdgId) == 11 ) & ( ev.GenDressedLepton.pt > 35) & ( np.abs(ev.GenDressedLepton.eta) < 2.4 )
        mask_gen_ele_veto = ( np.abs(ev.GenDressedLepton.pdgId) == 11 ) & ( ev.GenDressedLepton.pt > 10) & ( np.abs(ev.GenDressedLepton.eta) < 2.4 )
        ev["GenElectronGood"] = ev.GenDressedLepton[mask_gen_ele_good]
        ev["GenElectronVeto"] = ev.GenDressedLepton[mask_gen_ele_veto]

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

        gen_leptons = ak.with_name(
            ak.concatenate([ev.GenMuonGood, ev.GenElectronGood], axis=1),
            "PtEtaPhiMCandidate",
        )
        ev["GenLeptonGood"] = gen_leptons[ak.argsort(gen_leptons.pt, ascending=False)]
        gen_lead_lep = ak.firsts(ev.GenLeptonGood)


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

        mask_gen_jet_cleaning = ((ev.GenJet.pt > 30) & (abs(ev.GenJet.eta)<2.5)) | ((ev.GenJet.pt > 50) & (abs(ev.GenJet.eta)<4.7))
        ev["GenJetGood"] =  ev.GenJet[mask_gen_jet_cleaning]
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



        ev["GenFatJetGood"] = ev.GenJetAK8[abs(ev.GenJetAK8.eta)<2.4]
        ev["GenFatJetGood", "idx"] = ak.local_index(ev.GenFatJetGood, axis=1)
        dR_gen_fatjets_lep = ev.GenFatJetGood.metric_table(ev.GenLeptonGood)
        mask_gen_lepjet_cleaning = ak.prod(dR_gen_fatjets_lep > 0.8, axis=2) == 1
        ev["GenFatJetGood"] = ev.GenFatJetGood[mask_gen_lepjet_cleaning]
        ev["GenFatJetGood", "idx"] = ak.local_index(ev.GenFatJetGood, axis=1)



        #ev["candidate_boost"] = ev.FatJetGood[(_tau21(ev.FatJetGood) < 0.45) & (ev.FatJetGood.msoftdrop < 250) & (ev.FatJetGood.msoftdrop > 40) & (ev.FatJetGood.pt > 200)]
        ev["candidate_boost"] = ev.FatJetGood[(ev.FatJetGood.msoftdrop < 250) & (ev.FatJetGood.msoftdrop > 40) & (ev.FatJetGood.pt > 200)]
        dR_jets_jet = ev.JetGood.metric_table(ev.candidate_boost)
        mask_jet_cleaning = ak.prod(dR_jets_jet > 0.8, axis=2) == 1
        separation = ak.fill_none(ev.JetGood.metric_table(ev.candidate_boost), np.nan)

        ev["JetGood"] = ev.JetGood[mask_jet_cleaning]
        ev["JetGood", "idx"] = ak.local_index(ev.JetGood, axis=1)
        ev["JetGoodCentral"] = ev.JetGood[abs(ev.JetGood.eta)<2.4]


        ev["gen_candidate_boost"] = ev.GenFatJetGood[(ev.GenFatJetGood.mass < 250) & (ev.GenFatJetGood.mass > 40) & (ev.GenFatJetGood.pt > 200)]
        dR_gen_jets_jet = ev.GenJetGood.metric_table(ev.gen_candidate_boost)
        mask_gen_jet_cleaning = ak.prod(dR_gen_jets_jet > 0.8, axis=2) == 1
        separation = ak.fill_none(ev.GenJetGood.metric_table(ev.gen_candidate_boost), np.nan)

        ev["GenJetGood"] = ev.GenJetGood[mask_gen_jet_cleaning]
        ev["GenJetGood", "idx"] = ak.local_index(ev.GenJetGood, axis=1)
        ev["GenJetGoodCentral"] = ev.GenJetGood[abs(ev.GenJetGood.eta)<2.4]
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

        mask_gen_bjet = (abs(ev.GenJetGood.partonFlavour) == 5)
        ev["GenBJet"] = ev.GenJetGood[mask_gen_bjet]

        # ------------- VBS tagging jets -------------
        has4j = ak.num(ev.JetGood) >= 4
        has2j = (ak.num(ev.JetGood) >= 2) #& (ev.JetGood.idx != lep_i) #keep it at 3 st we can separate fj vs ak4 jets!
        #hasfatjet = (ak.num(ev.FatJetGood) >=1) & has2j

        jj = ak.combinations(ev.JetGood, 2, fields=["jet1", "jet2"])
        jj["mass"] = (jj.jet1 + jj.jet2).mass

        idx_vbs = ak.argmax(jj.mass, axis=1, keepdims=True)

        ev["vbsjets"] = ak.mask(jj[idx_vbs], has2j)
        v1 = ak.firsts(ev.vbsjets.jet1)
        v2 = ak.firsts(ev.vbsjets.jet2)
        ev["vbsjets", "delta_eta"] = np.abs(v1.eta - v2.eta)
        #print("vbsjet fields ",ev.vbsjets_initial.fields)
        #ev["vbsjets"] = ev.vbsjets_initial[ev.vbsjets_initial.JetIdx >= 6]

        has4genj = ak.num(ev.GenJetGood) >= 4
        has2genj = (ak.num(ev.GenJetGood) >= 2)

        gen_jj = ak.combinations(ev.GenJetGood, 2, fields=["jet1", "jet2"])
        gen_jj["mass"] = (gen_jj.jet1 + gen_jj.jet2).mass

        idx_gen_vbs = ak.argmax(gen_jj.mass, axis=1, keepdims=True)

        ev["gen_vbsjets"] = ak.mask(gen_jj[idx_gen_vbs], has2genj)
        gen_v1 = ak.firsts(ev.gen_vbsjets.jet1)
        gen_v2 = ak.firsts(ev.gen_vbsjets.jet2)
        ev["gen_vbsjets", "delta_eta"] = np.abs(gen_v1.eta - gen_v2.eta)



        ##### NOW REPEAT VBS ID BUT NEED SOME BOOST CATEGORIZATION #####

        lead_cand_fj = ak.firsts(ev.candidate_boost)
        far_enough_from_ak8 = ev.JetGood.delta_r(lead_cand_fj)

        allowed_ak4_boost = ev.JetGood[far_enough_from_ak8 > 0.8]

        jj_boost = ak.combinations(ev.JetGood, 2, fields=["jet1", "jet2"])
        jj_boost["mass"] = (jj_boost.jet1 + jj_boost.jet2).mass

        idx_vbs_boost = ak.argmax(jj_boost.mass, axis=1, keepdims=True)

        ev["vbsjets_boost"] = ak.mask(jj_boost[idx_vbs_boost], has2j)

        v1b = ak.firsts(ev.vbsjets_boost.jet1)
        v2b = ak.firsts(ev.vbsjets_boost.jet2)

        # deta and dR btw tagging jets
        ev["vbsjets_boost", "delta_eta"] = np.abs(v1b.eta - v2b.eta)



        lead_gen_cand_fj = ak.firsts(ev.gen_candidate_boost)
        far_enough_from_gen_ak8 = ev.GenJetGood.delta_r(lead_gen_cand_fj)

        allowed_gen_ak4_boost = ev.GenJetGood[far_enough_from_gen_ak8 > 0.8]
        gen_jj_boost = ak.combinations(ev.GenJetGood, 2, fields=["jet1", "jet2"])
        gen_jj_boost["mass"] = (gen_jj_boost.jet1 + gen_jj_boost.jet2).mass

        idx_gen_vbs_boost = ak.argmax(gen_jj_boost.mass, axis=1, keepdims=True)

        ev["gen_vbsjets_boost"] = ak.mask(gen_jj_boost[idx_gen_vbs_boost], has2genj)

        gen_v1b = ak.firsts(ev.gen_vbsjets_boost.jet1)
        gen_v2b = ak.firsts(ev.gen_vbsjets_boost.jet2)
        ev["gen_vbsjets_boost", "delta_eta"] = np.abs(gen_v1b.eta - gen_v2b.eta)

        #print("lep_i: ", lep_i)
        # ------ Boosted jet -------------

        ev["w_fatjet"] = ev.candidate_boost
        ev["nFatJetCandidate"] = ak.num(ev.w_fatjet)
        ev["w_fatjet" ,"tau21"] = _tau21(ev.w_fatjet)
        ev["vbs1_fj_dR"] = ak.fill_none(v1b.delta_r(lead_cand_fj), np.nan)
        ev["vbs2_fj_dR"] = ak.fill_none(v2b.delta_r(lead_cand_fj), np.nan)

        ev["nGenFatJetCandidate"] = ak.num(ev.gen_candidate_boost)

        # ------------- W hadronic (resolved) -------------
        vbs_i = ak.fill_none(getattr(v1, "idx", None), -1)
        vbs_j = ak.fill_none(getattr(v2, "idx", None), -1)

        def custom_dR(j1,j2):
            dphi=delta_phi(j1.phi,j2.phi)
            deta= (j1.eta - j2.eta)
            dR = np.sqrt(dphi**2 + deta **2)
            return dR

        nonvbs_mask = (ev.JetGood.idx != vbs_i) & (ev.JetGood.idx != vbs_j) #& (ev.JetGood.idx != lep_i) #see if can better clean out dR tail at 0
        ev["CentralJets"] = ev.JetGood[nonvbs_mask]

        ev['CentralJetsGood']= ev.CentralJets[np.abs(ev.CentralJets.eta) < 2.4]


        pairs_w = ak.combinations(ev.CentralJetsGood, 2, fields=["jet1", "jet2"])
        pairs_w["mass"] = (pairs_w.jet1 + pairs_w.jet2).mass
        pairs_w["deta"] = (pairs_w.jet1 - pairs_w.jet2).eta


        target_mw = 85
        best_w_idx = ak.argmin(np.abs(pairs_w.mass - target_mw), axis=1, keepdims=True) #ADD EXTRA CUT FOR ETA MIN TOO /target_mw + np.abs(pairs_w.deta) ???

        ev["w_had_jets"] = ak.mask(pairs_w[best_w_idx], has4j)
        ev["w_had_jets", "mass"] = (ev.w_had_jets.jet1 + ev.w_had_jets.jet2).mass
        ev["w_had_jets", "pt"] = (ev.w_had_jets.jet1 + ev.w_had_jets.jet2).pt
        ev["w_had_jets", "eta"] = (ev.w_had_jets.jet1 + ev.w_had_jets.jet2).eta
        ev["w_had_jets", "phi"] = (ev.w_had_jets.jet1 + ev.w_had_jets.jet2).phi

        # dR btw the two jets for W_had
        wj1 = ak.firsts(ev.w_had_jets.jet1)
        wj2 = ak.firsts(ev.w_had_jets.jet2)

        ev["w_had_jet1_pt"]  = ak.fill_none(wj1.pt, np.nan)
        ev["w_had_jet2_pt"]  = ak.fill_none(wj2.pt, np.nan)
        ev["w_had_jet1_eta"] = ak.fill_none(wj1.eta, np.nan)
        ev["w_had_jet2_eta"] = ak.fill_none(wj2.eta, np.nan)
        ev["w_had_jet1_phi"] = ak.fill_none(wj1.phi, np.nan)
        ev["w_had_jet2_phi"] = ak.fill_none(wj2.phi, np.nan)
        ev["w_had_dR"] = ak.fill_none(wj1.delta_r(wj2), np.nan)
        ev["dR_w_had_vbs1"] = ak.fill_none(np.sqrt((v1.eta-ak.firsts(ev.w_had_jets.eta))**2+(v1.phi-ak.firsts(ev.w_had_jets.phi))**2), np.nan)
        ev["dR_w_had_vbs2"] = ak.fill_none(np.sqrt((v2.eta-ak.firsts(ev.w_had_jets.eta))**2+(v2.phi-ak.firsts(ev.w_had_jets.phi))**2), np.nan)




        gen_vbs_1 = ak.fill_none(getattr(gen_v1, "idx", None), -1)
        gen_vbs_2 = ak.fill_none(getattr(gen_v2, "idx", None), -1)

        gen_nonvbs_mask = (ev.GenJetGood.idx != gen_vbs_1) & (ev.GenJetGood.idx != gen_vbs_2)
        ev["GenCentralJets"] = ev.GenJetGood[gen_nonvbs_mask]

        ev['GenCentralJetsGood']= ev.GenCentralJets[np.abs(ev.GenCentralJets.eta) < 2.4]

        pairs_gen_w = ak.combinations(ev.GenCentralJetsGood, 2, fields=["jet1", "jet2"])
        pairs_gen_w["mass"] = (pairs_gen_w.jet1 + pairs_gen_w.jet2).mass
        pairs_gen_w["deta"] = (pairs_gen_w.jet1 - pairs_gen_w.jet2).eta

        best_gen_w_idx = ak.argmin(np.abs(pairs_gen_w.mass - target_mw), axis=1, keepdims=True)

        ev["gen_w_had_jets"] = ak.mask(pairs_gen_w[best_gen_w_idx], has4genj)
        ev["gen_w_had_jets", "mass"] = (ev.gen_w_had_jets.jet1 + ev.gen_w_had_jets.jet2).mass
        ev["gen_w_had_jets", "pt"] = (ev.gen_w_had_jets.jet1 + ev.gen_w_had_jets.jet2).pt
        ev["gen_w_had_jets", "eta"] = (ev.gen_w_had_jets.jet1 + ev.gen_w_had_jets.jet2).eta
        ev["gen_w_had_jets", "phi"] = (ev.gen_w_had_jets.jet1 + ev.gen_w_had_jets.jet2).phi


        # ------------- W Leptonic -------------
        #lead_lep = ak.firsts(ev.LeptonGood)
        ev["mt_w_leptonic"] = compute_MT(lead_lep, ev.PuppiMET)
        ev["mt_w_leptonic_deepMET_resolutiontune"] = compute_MT(lead_lep, ev.DeepMETResolutionTune)
        ev["mt_w_leptonic_deepMET_responsetune"] = compute_MT(lead_lep, ev.DeepMETResponseTune)
        ev["mt_w_leptonic_loose"] = compute_MT(lead_lep_loose, ev.PuppiMET)
        ev["mt_w_leptonic_deepMET_resolutiontune_loose"] = compute_MT(lead_lep_loose, ev.DeepMETResolutionTune)
        ev["mt_w_leptonic_deepMET_responsetune_loose"] = compute_MT(lead_lep_loose, ev.DeepMETResponseTune)


        ev["gen_mt_w_leptonic"] = compute_MT(gen_lead_lep, ev.GenMET)


        ##############

        ev["w_lep_pt"]  = ak.fill_none(lead_lep.pt, np.nan)
        ev["w_lep_eta"] = ak.fill_none(lead_lep.eta, np.nan)
        ev["w_lep_phi"] = ak.fill_none(lead_lep.phi, np.nan)

        ev["gen_w_lep_pt"]  = ak.fill_none(gen_lead_lep.pt, np.nan)
        ev["gen_w_lep_eta"] = ak.fill_none(gen_lead_lep.eta, np.nan)
        ev["gen_w_lep_phi"] = ak.fill_none(gen_lead_lep.phi, np.nan)

        if self._isMC:
            dress_lep = ak.firsts(ev.GenDressedLepton)
            gen_met = ev.GenMET
            ev["gen_w_pt_dressed"] = (dress_lep + gen_met).pt
            w_pt_dressed = ak.firsts(ev.gen_w_pt_dressed, axis=-1)
            w_pt_direct = ak.firsts(ev.GenPart[abs(ev.GenPart.pdgId) == 24].pt, axis=-1)
            ev["gen_w_pt_by_pdg"] = ak.fill_none(w_pt_direct, w_pt_dressed)



    def count_objects(self, variation):
        ev = self.events
        ev["nMuonGood"]     = ak.num(ev.MuonGood)
        ev["nElectronGood"] = ak.num(ev.ElectronGood)
        ev["nLeptonGood"]   = ev.nMuonGood + ev.nElectronGood
        ev["nJetGood"]      = ak.num(ev.JetGood)
        ev["nJetGoodCentral"]      = ak.num(ev.JetGoodCentral)
        ev["nJetGoodForward"]      = ev.nJetGood-ev.nJetGoodCentral

        ev["nGenMuonGood"]     = ak.num(ev.GenMuonGood)
        ev["nGenElectronGood"] = ak.num(ev.GenElectronGood)
        ev["nGenLeptonGood"]   = ev.nGenMuonGood + ev.nGenElectronGood
        ev["nGenJetGood"]      = ak.num(ev.GenJetGood)
        ev["nGenJetGoodCentral"]      = ak.num(ev.GenJetGoodCentral)
        ev["nGenJetGoodForward"] = ev.nGenJetGood - ev.nGenJetGoodCentral


        ev["nBJetTight"]     = ak.num(ev.BJetTight)
        ev["nBJetLoose"]     = ak.num(ev.BJetLoose)

        ev["nGenBJet"]     = ak.num(ev.GenBJet)
        
        ev["nMuonVeto"]     = ak.num(ev.MuonVeto)
        ev["nElectronVeto"] = ak.num(ev.ElectronVeto)
        ev["nLeptonVeto"]   = ev.nMuonVeto + ev.nElectronVeto

        ev["nGenMuonVeto"]     = ak.num(ev.GenMuonVeto)
        ev["nGenElectronVeto"] = ak.num(ev.GenElectronVeto)
        ev["nGenLeptonVeto"]   = ev.nGenMuonVeto + ev.nGenElectronVeto
