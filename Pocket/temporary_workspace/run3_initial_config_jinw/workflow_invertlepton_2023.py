# workflow_invertlepton_2023.py  (generated 2026-12-14 from workflow_evaluate_2023.py; Jin's files untouched)
# = workflow_evaluate_2023.py with the lepton block of workflow_invertlepton_2024.py: MuonGood/ElectronGood are
#   loose-not-tight (mu looseId no-iso & !tight; e cutBased>=1 & !(cutBased>=3 & IP)), + MuonGoodLead/ElectronGoodLead
#   for the fake-weight lookup. Everything else (DeepMET recoil, BDTs, selections) identical to the 2023 main workflow.
# workflow_evaluate_2023.py
#
# 2023 copy of workflow_evaluate_2024.py (same objects, selections, BDT evaluation, stored
# fields), WITHOUT the 2022 QvG / WvsQCD / tau21 tagger scale factors: tagger_sfs_2022.py is
# not imported, and the sf_qvg_* / sf_wvsqcd_* / sf_tau21_* fields are 1 for MC as for data,
# so configs using this workflow must not apply those weights.
# Used by the 2023 W/Z reference check (w_z_reference_2023_common.py). Keep it in sync with
# workflow_evaluate_2024.py for anything else.
import awkward as ak
import numpy as np
from pocket_coffea.workflows.base import BaseProcessorABC
from pocket_coffea.utils.configurator import Configurator
from pocket_coffea.lib.objects import lepton_selection, jet_selection, btagging
from types import SimpleNamespace
from deepmet_corrections import corrected_deepmet, recoil_corrected_deepmet
# Systematic-name lists of tagger_sfs_2022.py (copied, not imported): only used to name the
# (constant, = 1) sf_* fields and the sumw_* bookkeeping, as in 2024.
_QVG_SOURCES = ["stat", "isr", "fsr", "jes", "jer", "pu"]
_QVG_ETA_REGIONS = ["etalt2p5", "etage2p5"]
_QVG_VARIATIONS = [f"{s}_{r}" for s in _QVG_SOURCES for r in _QVG_ETA_REGIONS]
_QVG_SYST_KEYS = [f"{v}_{d}" for v in _QVG_VARIATIONS for d in ["up", "dn"]]
_TAGGER_SYST_KEYS = ["nominal"] + [f"{v}_{d}" for v in
                                   ["stat", "pileup", "sf_btag", "sf_partonshower_isr",
                                    "sf_partonshower_fsr", "JES", "JER"]
                                   for d in ["up", "down"]]
_WVSQCD_SYST_KEYS = list(_TAGGER_SYST_KEYS)
_TAU21_SYST_KEYS = list(_TAGGER_SYST_KEYS)
import vector
vector.register_awkward()


METDef = "DeepMETResolutionTune"

# LHE scale / PDF / parton-shower modifier names; must match the weight
# wrappers in the config (LHEScaleWeight: renorm_scale, fact_scale;
# LHEPdfWeight: pdf (Hessian quadrature sum), alpha_S;
# LHEPdfWeightEigen: pdf_1..pdf_100 Hessian eigenvectors, alpha_S).
# Modifiers not configured in the run are skipped in fill_histograms_extra.
_SCALE_MODIFIERS = (
    [f"LHEScaleWeight_{v}{d}" for v in ["renorm_scale", "fact_scale"] for d in ["Up", "Down"]]
    + [f"LHEPdfWeight_{v}{d}" for v in ["pdf", "alpha_S"] for d in ["Up", "Down"]]
    + [f"LHEPdfWeightEigen_{v}{d}"
       for v in [f"pdf_{i}" for i in range(1, 101)] + ["alpha_S"] for d in ["Up", "Down"]]
    + [f"sf_partonshower_isr{d}" for d in ["Up", "Down"]]
    + [f"sf_partonshower_fsr{d}" for d in ["Up", "Down"]]
)

# 2022 tagger-SF modifier names (as in v10; PocketCoffea convention {name}_{var}Up/Down)
_QVG_MODIFIERS = [f"sf_qvg_{v}{d}" for v in _QVG_VARIATIONS for d in ["Up", "Down"]]
_WVSQCD_MODIFIERS = [
    f"sf_wvsqcd_{v}{d}"
    for v in ["stat", "pileup", "sf_btag", "sf_partonshower_isr",
              "sf_partonshower_fsr", "JES", "JER"]
    for d in ["Up", "Down"]
]
# must match Tau21SFWeight._variations exactly
_TAU21_MODIFIERS = [
    f"sf_tau21_{v}{d}"
    for v in ["stat", "pu", "btag", "isr", "fsr", "jes", "jer"]
    for d in ["Up", "Down"]
]


def veto_jer_forward_unmatched(jets, variation):
    """Undo the JER smearing of unmatched AK4 jets in 2.5 < |eta| < 3.0.

    pt_sf_jer / mass_sf_jer are the nominal smearing factors stored by
    jet_correction_corrlib. In the nominal and JES passes the jet pt carries
    the nominal smearing, so dividing by pt_sf_jer removes it. In the JER
    passes the pt carries the varied smearing, so the vetoed jets are reset
    to the unsmeared nominal pt (pt_jer / pt_sf_jer): no JER variation for them.
    """
    if "pt_sf_jer" not in jets.fields:
        return jets
    abs_eta = np.abs(jets.eta)
    unmatched_fwd = (abs_eta > 2.5) & (abs_eta < 3.0) & (jets.genJetIdx < 0)
    veto_pt = unmatched_fwd & (jets.pt_sf_jer != 0)
    veto_mass = unmatched_fwd & (jets.mass_sf_jer != 0)
    if variation.startswith("JER"):
        pt_unsmeared = jets.pt_jer / jets.pt_sf_jer
        mass_unsmeared = jets.mass_jer / jets.mass_sf_jer
    else:
        pt_unsmeared = jets.pt / jets.pt_sf_jer
        mass_unsmeared = jets.mass / jets.mass_sf_jer
    jets["pt"] = ak.where(veto_pt, pt_unsmeared, jets.pt)
    jets["mass"] = ak.where(veto_mass, mass_unsmeared, jets.mass)
    return jets


def compute_MT(lep, met):
    return np.sqrt(
            2.0 * lep.pt * met.pt * (1.0 - np.cos(lep.delta_phi(met)))
        )

def delta_phi(phi1, phi2):
    dphi = abs(phi1 - phi2)
    return np.minimum(dphi, 2*np.pi - dphi)


class VBSSemileptonicProcessor(BaseProcessorABC):
    """
        - Build LeptonGood and JetGood (lepton-clean)
        - Identifies VBS tagging jets as the pair with the highest mjj
        - Reconstructs the hadronic W with two non-VBS jets that minimize |m-85|
        - Calculates auxiliary variables for histograms (mt, pt/eta, dR, etc.)
        - Evaluates the BDTs listed in params.classifiers[year], if any
    """

    def __init__(self, cfg: Configurator):
        super().__init__(cfg)
        # Lazy cache: populated on first apply_object_preselection call for a given year.
        self._classifiers = {}
        # sumw_scale_variations: sum(w_with_variation x mask) for LHEScaleWeight,
        # LHEPdfWeight, and parton-shower ISR/FSR variations.
        self.output_format["sumw_scale_variations"] = {
            mod: {cat: {} for cat in self._categories}
            for mod in _SCALE_MODIFIERS
        }
        # As in v10:
        # sumw_noqvgcal: sum(w_total x sf_qvg_central_inv x mask) per category, i.e.
        # the yield without the QvG SF; C_nominal = sumw_noqvgcal[cat] / sumw[cat].
        self.output_format["sumw_noqvgcal"] = {cat: {} for cat in self._categories}
        # sumw_qvg_variations: yield with each QvG weight variation applied;
        # C_var = sumw_noqvgcal[cat] / sumw_qvg_variations[modifier][cat].
        self.output_format["sumw_qvg_variations"] = {
            mod: {cat: {} for cat in self._categories} for mod in _QVG_MODIFIERS
        }
        # sumw_wvsqcd_variations: only filled if sf_wvsqcd is configured as a weight
        # (in v10 and here it is applied through extra_weight on histograms instead).
        self.output_format["sumw_wvsqcd_variations"] = {
            mod: {cat: {} for cat in self._categories} for mod in _WVSQCD_MODIFIERS
        }
        # sumw_tau21_variations: yield with each tau21 SF variation applied.
        self.output_format["sumw_tau21_variations"] = {
            mod: {cat: {} for cat in self._categories} for mod in _TAU21_MODIFIERS
        }

    def _installed_modifiers(self, weight_name):
        try:
            return set(self.weights_manager.get_available_modifiers_byweight(weight_name))
        except Exception:
            return set()

    def _save_sumw(self, key, mod, category, value):
        target = self.output[key][mod][category] if mod is not None else self.output[key][category]
        target.setdefault(self._dataset, {}).setdefault(self._sample, {})["nominal"] = value

    def fill_histograms_extra(self, variation):
        """Save per-category sumw for each scale/PDF/PS weight variation, and the
        QvG / WvsQCD / tau21 SF bookkeeping of v10 (sumw_noqvgcal, sumw_*_variations).
        Only for the nominal shape variation."""
        if not self._isMC or variation != "nominal":
            return
        inv_qvg = ak.to_numpy(self.events.sf_qvg_central_inv)
        installed = {
            "sumw_qvg_variations": (_QVG_MODIFIERS, self._installed_modifiers("sf_qvg")),
            "sumw_wvsqcd_variations": (_WVSQCD_MODIFIERS, self._installed_modifiers("sf_wvsqcd")),
            "sumw_tau21_variations": (_TAU21_MODIFIERS, self._installed_modifiers("sf_tau21")),
        }
        for category, cat_mask in self._categories.get_masks():
            mask_on_events = cat_mask
            if hasattr(mask_on_events, "ndim") and mask_on_events.ndim > 1:
                mask_on_events = ak.any(mask_on_events, axis=1)
            w_full = self.weights_manager.get_weight(category)
            self._save_sumw("sumw_noqvgcal", None, category,
                            float(ak.sum(w_full * inv_qvg * mask_on_events)))
            for key, (modifiers, available) in installed.items():
                for mod in modifiers:
                    if mod not in available:
                        continue
                    try:
                        w_var = self.weights_manager.get_weight(category, modifier=mod)
                    except ValueError:
                        continue
                    self._save_sumw(key, mod, category, float(ak.sum(w_var * mask_on_events)))
            for mod in _SCALE_MODIFIERS:
                try:
                    w_var = self.weights_manager.get_weight(category, modifier=mod)
                except (ValueError, KeyError):
                    continue
                (self.output["sumw_scale_variations"][mod][category]
                 .setdefault(self._dataset, {})
                 .setdefault(self._sample, {}))["nominal"] = float(ak.sum(w_var * mask_on_events))

    def postprocess(self, accumulator):
        """Rescale sumw_scale_variations, sumw_noqvgcal and the tagger-SF sumw
        variations by 1/sum_genweights, as done for sumw."""
        accumulator = super().postprocess(accumulator)
        if not self.cfg.do_postprocessing or self.workflow_options.get(
            "donotscale_sumgenweights", False
        ):
            return accumulator
        sumw_like = [accumulator["sumw_noqvgcal"]]
        for key in ("sumw_scale_variations", "sumw_qvg_variations",
                    "sumw_wvsqcd_variations", "sumw_tau21_variations"):
            sumw_like += list(accumulator[key].values())
        for mod_data in sumw_like:
            for cat, catdata in mod_data.items():
                for dataset, dataset_data in catdata.items():
                    sample_key = list(dataset_data.keys())[0]
                    if not self.cfg.samples_metadata[sample_key]["isMC"]:
                        continue
                    wei = self.cfg.weights_config[sample_key]["inclusive"]
                    if "genWeight" in wei and "signOf_genWeight" not in wei:
                        sumgenw_dict = accumulator["sum_genweights"]
                    elif "signOf_genWeight" in wei and "genWeight" not in wei:
                        sumgenw_dict = accumulator["sum_signOf_genweights"]
                    else:
                        continue
                    if dataset not in sumgenw_dict:
                        continue
                    scaling = 1.0 / sumgenw_dict[dataset]
                    for sample in dataset_data.keys():
                        if "nominal" in dataset_data[sample]:
                            dataset_data[sample]["nominal"] *= scaling
        return accumulator

    # 1) object-level preselection
    def apply_object_preselection(self, variation):
        ev = self.events
        def _tau21(fj):
            t1 = ak.fill_none(getattr(fj, "tau1", None), np.nan)
            t2 = ak.fill_none(getattr(fj, "tau2", None), np.nan)
            return ak.where((t1 > 0) & np.isfinite(t1), t2 / t1, np.nan)
        ev["Electron", "etaSC"] = ev.Electron.eta + ev.Electron.deltaEtaSC

        # INVERTED leptons (from workflow_invertlepton_2024.py): Good = loose-not-tight
        # Good Leptons

        mask_muon_tight = (
            (ev.Muon.pt>26) & (np.abs(ev.Muon.eta)<2.4) & (ev.Muon.pfRelIso04_all<0.15) & (ev.Muon.tightId) & (np.abs(ev.Muon.dxy) < 0.2) & (np.abs(ev.Muon.dz) < 0.5)
        )

        mask_muon_loose = (
            (ev.Muon.pt>26) & (np.abs(ev.Muon.eta)<2.4) & (ev.Muon.looseId)
        )

        # The inverted "good" muons are those passing the loose selection but not the tight/
        ev["MuonGood"] = ev.Muon[mask_muon_loose & ~mask_muon_tight ]


        # EGM impact-parameter cuts, barrel/endcap split at |eta_SC| = 1.479 (the EGM
        # EB/EE boundary, ebCutOff in RecoEgamma/ElectronIdentification cutBasedElectronID_tools.py;
        # was |eta| < 1.5 before 2026-11-28).
        ele_barrel = np.abs(ev.Electron.etaSC) < 1.479
        mask_ele_tight = (
            ( ev.Electron.pt > 35 ) & ( np.abs(ev.Electron.eta) < 2.4) & ( ev.Electron.cutBased >= 3 )
            & (
                (ele_barrel & (np.abs(ev.Electron.dxy) < 0.05) & (np.abs(ev.Electron.dz) < 0.1))
                | (~ele_barrel & (np.abs(ev.Electron.dxy) < 0.1) & (np.abs(ev.Electron.dz) < 0.2))
                )
        )
        mask_ele_loose = (ev.Electron.pt > 35) & (np.abs(ev.Electron.eta) < 2.4) & (ev.Electron.cutBased >=1 )
        ev["ElectronGood"] = ev.Electron[mask_ele_loose & ~mask_ele_tight ]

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

        ev["MuonVeto"]     = lepton_selection(ev, "Muon", veto_criteria)
        ev["MuonLoose"]     = ev.Muon[mask_muon_loose]

        ev["ElectronLoose"] = ev.Electron[mask_ele_loose]
        mask_ele_veto = (ev.Electron.pt > 10) & (np.abs(ev.Electron.eta) < 2.4) & (ev.Electron.cutBased >=1 )
        ev["ElectronVeto"]     = ev.Electron[mask_ele_veto]

        # Leptons (mu+e) and ordered in pt
        leptons = ak.with_name(
            ak.concatenate([ev.MuonGood, ev.ElectronGood], axis=1),
            "PtEtaPhiMCandidate",
        )
        loose_lep = ak.with_name(
            ak.concatenate([ev.MuonLoose, ev.ElectronLoose], axis=1),
            "PtEtaPhiMCandidate",
        )
        ev["LeptonLoose"] = loose_lep[ak.argsort(loose_lep.pt, ascending=False)]
        ev["LeptonGood"] = leptons[ak.argsort(leptons.pt, ascending=False)]

        lead_lep = ak.firsts(ev.LeptonGood)
        ev["MuonGoodLead"] = ak.firsts(ev.MuonGood[ak.argsort(ev.MuonGood.pt, ascending=False)])
        ev["ElectronGoodLead"] = ak.firsts(ev.ElectronGood[ak.argsort(ev.ElectronGood.pt, ascending=False)])
        lead_lep_loose = ak.firsts(ev.LeptonLoose)
        ev["lead_lep"] = lead_lep

        # Dilepton mass of the two leading good leptons (Z reference regions)
        dilep = ak.firsts(ev.LeptonGood[:, 0:1]) + ak.firsts(ev.LeptonGood[:, 1:2])
        ev["mll"] = ak.fill_none(dilep.mass, np.nan)

        # jetId is not stored in NanoAODv15: jet_selection recomputes it
        # (jetId_corrected) from the JME correctionlib.
        ev["JetGood_0"], _ = jet_selection(ev, "Jet", self.params, self._year, "LeptonLoose")
        if self._isMC:
            ev["JetGood_1"] = veto_jer_forward_unmatched(ev.JetGood_0, variation)
        else:
            ev["JetGood_1"] = ev.JetGood_0
        mask_jet_cleaning = (ev.JetGood_1.pt>50) | (abs(ev.JetGood_1.eta)<2.5)
        ev["JetGood"] = ev.JetGood_1[mask_jet_cleaning]
        ev["JetGoodCentral"] = ev.JetGood[abs(ev.JetGood.eta)<2.4]

        ev["FatJetGood"] = ev.FatJet[abs(ev.FatJet.eta)<2.4]
        ev["FatJetGood", "idx"] = ak.local_index(ev.FatJetGood, axis=1)
        dR_fatjets_lep = ev.FatJetGood.metric_table(ev.LeptonGood)
        mask_lepjet_cleaning = ak.prod(dR_fatjets_lep > 0.8, axis=2) == 1
        ev["FatJetGood"] = ev.FatJetGood[mask_lepjet_cleaning]
        ev["FatJetGood", "idx"] = ak.local_index(ev.FatJetGood, axis=1)

        ev["candidate_boost_notau21"] = ev.FatJetGood[(ev.FatJetGood.msoftdrop < 250) & (ev.FatJetGood.msoftdrop > 40) & (ev.FatJetGood.pt > 200)]
        ev["candidate_boost"] = ev.FatJetGood[(_tau21(ev.FatJetGood) < 0.45) & (ev.FatJetGood.msoftdrop < 250) & (ev.FatJetGood.msoftdrop > 40) & (ev.FatJetGood.pt > 200)]
        dR_jets_jet = ev.JetGood.metric_table(ev.candidate_boost)
        mask_jet_cleaning = ak.prod(dR_jets_jet > 0.8, axis=2) == 1

        ev["JetGood"] = ev.JetGood[mask_jet_cleaning]
        ev["JetGood", "idx"] = ak.local_index(ev.JetGood, axis=1)
        ev["JetGood", "abseta"] = np.abs(ev.JetGood.eta)
        ev["ht"] = ak.sum(ev.JetGood.pt, axis=1)

        dR_jets_lep = ev.JetGood.metric_table(ev.LeptonLoose)
        mask_lepjet4_cleaning = ak.prod(dR_jets_lep > 1, axis=2) == 1
        
        JetGood_recoil = ev.JetGood[mask_lepjet4_cleaning]
        ev["JetGood_recoil"] = JetGood_recoil[ak.argsort(JetGood_recoil.pt, ascending=False)]
        ev["JetGood_recoil", "idx"] = ak.local_index(ev.JetGood_recoil, axis=1)

        ev["LeadJetGood_recoil"] = ak.firsts(ev.JetGood_recoil)
        ev["nJetGood_recoil"] = ak.num(ev.JetGood_recoil)

        

        # b-tagging (2024 default tagger: btagUParTAK4B)
        ev["JetGoodBtagAcc"] = ev.JetGood[ev.JetGood.abseta < 2.5]
        ev["BJetTight"] = btagging(
            ev.JetGoodBtagAcc,
            self.params.btagging.working_point[self._year],
            wp="T",
        )
        ev["BJetLoose"] = btagging(
            ev.JetGoodBtagAcc,
            self.params.btagging.working_point[self._year],
            wp=self.params.object_preselection.Jet.btag.wp,
        )
        # ------------- VBS tagging jets -------------
        has4j = ak.num(ev.JetGood) >= 4
        has2j = (ak.num(ev.JetGood) >= 2)
        jj = ak.combinations(ev.JetGood, 2, fields=["jet1", "jet2"])
        jj["mass"] = (jj.jet1 + jj.jet2).mass

        idx_vbs = ak.argmax(jj.mass, axis=1, keepdims=True)

        ev["vbsjets"] = ak.mask(jj[idx_vbs], has2j)
        ev["vbsjet1"] = ak.firsts(ev.vbsjets.jet1)
        ev["vbsjet2"] = ak.firsts(ev.vbsjets.jet2)
        ev["vbsjets", "delta_eta"] = np.abs(ev.vbsjet1.eta - ev.vbsjet2.eta)
        ev["vbsjets", "delta_phi"] = delta_phi(ev.vbsjet1.phi, ev.vbsjet2.phi)
        # ------ Boosted jet -------------
        ev["candidate_boost1"] = ak.firsts(ev.candidate_boost)
        ev["candidate_boost1" ,"tau21"] = _tau21(ev.candidate_boost1)

        # ------------- W hadronic (resolved) -------------
        vbs1 = ak.fill_none(getattr(ev.vbsjet1, "idx", None), -1)
        vbs2 = ak.fill_none(getattr(ev.vbsjet2, "idx", None), -1)

        nonvbs_mask = (ev.JetGood.idx != vbs1) & (ev.JetGood.idx != vbs2)
        ev["CentralJets"] = ev.JetGood[nonvbs_mask]
        ev['CentralJetsGood']= ev.CentralJets[np.abs(ev.CentralJets.eta) < 2.4]

        pairs_w = ak.combinations(ev.CentralJetsGood, 2, fields=["jet1", "jet2"])
        pairs_w["mass"] = (pairs_w.jet1 + pairs_w.jet2).mass

        target_mw = 85
        best_w_idx = ak.argmin(np.abs(pairs_w.mass - target_mw), axis=1, keepdims=True)

        ev["w_had_jets"] = ak.mask(pairs_w[best_w_idx], has4j)
        ev["w_had_jets", "mass"] = (ev.w_had_jets.jet1 + ev.w_had_jets.jet2).mass
        ev["w_had_jets", "pt"] = (ev.w_had_jets.jet1 + ev.w_had_jets.jet2).pt
        ev["w_had_jets", "eta"] = (ev.w_had_jets.jet1 + ev.w_had_jets.jet2).eta
        ev["w_had_jets", "phi"] = (ev.w_had_jets.jet1 + ev.w_had_jets.jet2).phi
        ev["w_had_jets", "delta_eta"] = np.abs(ev.w_had_jets.jet1.eta - ev.w_had_jets.jet2.eta)
        ev["w_had_jets", "delta_phi"] = delta_phi(ev.w_had_jets.jet1.phi, ev.w_had_jets.jet2.phi)
        ev["w_had_jets", "dR"] = np.sqrt(ev.w_had_jets.delta_eta**2 + ev.w_had_jets.delta_phi**2)
        ev["w_had_jet1"] = ak.firsts(ev.w_had_jets.jet1)
        ev["w_had_jet2"] = ak.firsts(ev.w_had_jets.jet2)

        # ------------- DeepMET corrections (optional) -------------
        # workflow_options["deepmet_corrections"] adds DeepMETResolutionTuneCorr (deepmet_corrections.py):
        #   {"xy_json": ..., "smear_json": ...}       xy offset + MC Gaussian smearing (2024 scheme)
        #   {"xy_json": ..., "recoil_json": ...}      xy offset + MC hadronic-recoil quantile mapping (2023)
        # either flat or per period: {"2023_preBPix": {...}, "2023_postBPix": {...}}.
        # The uncorrected DeepMETResolutionTune stays in use for everything else.
        #   "replace_met": True  -> the corrected MET REPLACES DeepMETResolutionTune for everything computed
        #   below (MET cuts on DeepMETResolutionTune, mT, neutrino p_z, W_lep, BDT inputs); the uncorrected one is
        #   kept as DeepMETResolutionTuneRaw.
        deepmet_corr = (self.workflow_options or {}).get("deepmet_corrections")
        if deepmet_corr and self._year in deepmet_corr:
            deepmet_corr = deepmet_corr[self._year]
        replace_met = False
        if deepmet_corr:
            deepmet_corr = dict(deepmet_corr)
            replace_met = bool(deepmet_corr.pop("replace_met", False))
        if deepmet_corr and "recoil_json" in deepmet_corr:
            # jet multiplicity exactly as in the recoil derivation (workflow_METcorr_recoil_2023.py)
            jets_rc, _ = jet_selection(ev, "Jet", self.params, self._year, "LeptonGood")
            n_jets_rc = ak.num(jets_rc[(jets_rc.pt > 50) | (np.abs(jets_rc.eta) < 2.5)])
            ev["nJetRecoil"] = n_jets_rc
            ev["DeepMETResolutionTuneCorr"] = recoil_corrected_deepmet(
                ev, self._isMC, deepmet_corr["xy_json"], deepmet_corr["recoil_json"], ev.LeptonGood, n_jets_rc)
        elif deepmet_corr:
            ev["DeepMETResolutionTuneCorr"] = corrected_deepmet(ev, self._isMC, **deepmet_corr)
        if deepmet_corr:
            ev["mt_w_leptonic_deepMET_resolutiontune_corr"] = compute_MT(lead_lep, ev.DeepMETResolutionTuneCorr)
            ev["mt_w_leptonic_deepMET_resolutiontune_loose_corr"] = compute_MT(lead_lep_loose, ev.DeepMETResolutionTuneCorr)
        if replace_met:
            ev["DeepMETResolutionTuneRaw"] = ak.zip({"pt": ev.DeepMETResolutionTune.pt, "phi": ev.DeepMETResolutionTune.phi})
            ev["DeepMETResolutionTune"] = ev.DeepMETResolutionTuneCorr

        # ------------- W Leptonic -------------
        ev["mt_w_leptonic"] = compute_MT(lead_lep, ev.PuppiMET)
        ev["mt_w_leptonic_deepMET_resolutiontune"] = compute_MT(lead_lep, ev.DeepMETResolutionTune)
        ev["mt_w_leptonic_deepMET_resolutiontune_loose"] = compute_MT(lead_lep_loose, ev.DeepMETResolutionTune)
        ev["mt_w_leptonic_deepMET_responsetune"] = compute_MT(lead_lep, ev.DeepMETResponseTune)
        ev["mt_w_leptonic_deepMET_responsetune_loose"] = compute_MT(lead_lep_loose, ev.DeepMETResponseTune)

        # Zeppenfeld variables (basically eta significance of V decay to VBS jet)
        def zeppenfeld(target, vbs_jet1, vbs_jet2):
            mask_valid = (
                ~ak.is_none(target) &
                ~ak.is_none(vbs_jet1) &
                ~ak.is_none(vbs_jet2)
            )
            target_eta = ak.where(mask_valid, target.eta, np.nan)
            vbs1_eta = ak.where(mask_valid, vbs_jet1.eta, np.nan)
            vbs2_eta = ak.where(mask_valid, vbs_jet2.eta, np.nan)
            numerator = target_eta - (vbs1_eta + vbs2_eta)/2
            denominator = np.abs(vbs1_eta - vbs2_eta)
            return numerator / denominator

        ev['z_lep'] = ak.fill_none(zeppenfeld(lead_lep, ev.vbsjet1,ev.vbsjet2),np.nan)
        ev['z_fat'] = ak.fill_none(zeppenfeld(ev.candidate_boost1, ev.vbsjet1,ev.vbsjet2),np.nan)

        nu = ak.zip(
                {
                    "pt": ev[METDef].pt,
                    "eta": ak.zeros_like(ev[METDef].pt),
                    "phi": ev[METDef].phi,
                    "mass": ak.zeros_like(ev[METDef].pt),
                    "charge": ak.zeros_like(ev[METDef].pt),
                    },
                with_name="PtEtaPhiMCandidate",
                )
        w_lep = nu + lead_lep
        whad = ev.w_had_jet1 + ev.w_had_jet2
        def solve_neutrino_pz(lep, nu):
            m_w = 80.36
            A = m_w**2 - lep.mass**2
            delta_phi = lep.phi - nu.phi
            C = 0.5 * A + lep.pt * nu.pt * np.cos(delta_phi)
            D = lep.pz

            a = (lep.mass**2 + lep.pt**2 + lep.pz**2) - D**2
            b = -2 * C * D
            c = (lep.mass**2 + lep.pt**2 + lep.pz**2) * nu.pt**2 - C**2

            discriminant = b**2 - 4 * a * c

            a_zero_mask = abs(a) < 1e-12
            b_nonzero_mask = abs(b) > 1e-12
            disc_neg_mask = discriminant < 0

            pz_a0 = ak.where(b_nonzero_mask, -c / b, 0.0)
            pz_no_real = -b / (2 * a)
            sqrt_disc = ak.where(disc_neg_mask, 0.0, np.sqrt(discriminant))

            pz1 = (-b + sqrt_disc) / (2 * a)
            pz2 = (-b - sqrt_disc) / (2 * a)

            best_pz = ak.where(abs(pz1) < abs(pz2), pz1, pz2)

            return ak.where(
                a_zero_mask,
                pz_a0,
                ak.where(disc_neg_mask, pz_no_real, best_pz)
            )

        def centrality(w_lep_eta,v_had,vbs1,vbs2):
            eta_plus= np.maximum(vbs1.eta,vbs2.eta) - np.maximum(w_lep_eta,v_had.eta)
            eta_minus=np.minimum(v_had.eta,w_lep_eta) - np.minimum(vbs1.eta,vbs2.eta)
            return np.minimum(eta_plus, eta_minus)

        ev['neutrino_pz'] = ak.fill_none(solve_neutrino_pz(lead_lep, ev[METDef]),np.nan)
        ev['neutrino_eta'] = ak.fill_none(np.arcsinh(ev.neutrino_pz / ev[METDef].pt),np.nan)
        ev['wleptonic_eta'] = ak.fill_none(np.arcsinh((ev.neutrino_pz+lead_lep.pz)/(w_lep.pt)),np.nan)
        ev['wleptonic_pt'] = ak.fill_none(w_lep.pt,np.nan)
        ev['wleptonic_phi'] = ak.fill_none(w_lep.phi,np.nan)
        ev['centrality_resolved'] = ak.fill_none(centrality(ev.wleptonic_eta, whad,ev.vbsjet1,ev.vbsjet2),np.nan)
        ev['centrality_boosted'] = ak.fill_none(centrality(ev.wleptonic_eta,ev.candidate_boost1,ev.vbsjet1,ev.vbsjet2),np.nan)

        if self._isMC:
            dress_lep = ak.firsts(ev.GenDressedLepton)
            gen_met = ev.GenMET
            ev["gen_w_pt_dressed"] = (dress_lep + gen_met).pt
            w_pt_dressed = ak.firsts(ev.gen_w_pt_dressed, axis=-1)
            w_pt_direct = ak.firsts(ev.GenPart[abs(ev.GenPart.pdgId) == 24].pt, axis=-1)
            ev["gen_w_pt_by_pdg"] = ak.fill_none(w_pt_direct, w_pt_dressed)

            # Leading generator-level photon pT, for WGtoLNuG-1Jets inclusive
            # vs PTG-binned sample stitching. Fallback to a large sentinel
            # (not 0) for events with no GenPart photon, so they default to
            # "not low-pT" rather than being wrongly caught by a PTG<10 cut.
            gen_photon_pt = ak.firsts(ev.GenPart[abs(ev.GenPart.pdgId) == 22].pt, axis=-1)
            ev["gen_photon_pt_by_pdg"] = ak.fill_none(gen_photon_pt, 1.0e5)

        # ── 2022 tagger SFs: NOT applied in 2023 (fields = 1, as for data) ──
        _ones = np.ones(len(ev))
        for _k in ["central"] + _QVG_SYST_KEYS:
            ev[f"sf_qvg_{_k}"] = _ones
        ev["sf_qvg_central_inv"] = _ones
        for _k in _WVSQCD_SYST_KEYS:
            ev[f"sf_wvsqcd_{_k}"] = _ones
        ev["sf_wvsqcd_central_inv"] = _ones
        ev["sf_qvg_wvsqcd_central_inv"] = _ones
        for _k in _TAU21_SYST_KEYS:
            ev[f"sf_tau21_{_k}"] = _ones
        ev["sf_tau21_central_inv"] = _ones

        jets_sorted = ev.JetGood[ak.argsort(ev.JetGood.pt, ascending=False)]
        lepton_sorted = ev.LeptonGood[ak.argsort(ev.LeptonGood.pt, ascending=False)]
        n_jets = max(4, int(ak.max(ak.num(jets_sorted, axis=1), initial=0)))
        for i in range(n_jets):
            ev[f'jet{i+1}'] = ak.firsts(jets_sorted[:, i:i+1])
        n_leptons = max(2, int(ak.max(ak.num(lepton_sorted, axis=1), initial=0)))
        for i in range(n_leptons):  # at least 2, so lepton1/lepton2 always exist
            ev[f'lepton{i+1}'] = ak.firsts(lepton_sorted[:, i:i+1])

        # Central / forward split of the jet1-4 PNet QvG, as in the BDT training
        # (bdt_kfold_remove_forwardQvG.py, split_qg_by_eta): jets are taken in pT order with missing jets
        # filled with -999 (as in the training parquets, PocketCoffea ColOut fill value); a jet is "central"
        # if |eta| < 2.5, else "forward" (missing jets, eta = -999, are forward with QvG = -999, as in the
        # training); each class is filled in pT order, unfilled slots are NaN (XGBoost missing).
        # Fields jetcentralK / jetforwardK (K = 1..4) with btagPNetQvG and eta (both are BDT features).
        _eta4 = np.column_stack([ak.to_numpy(ak.fill_none(ev[f"jet{n}"].eta, -999.0)) for n in (1, 2, 3, 4)]).astype(float)
        _qg4 = np.column_stack([ak.to_numpy(ak.fill_none(ev[f"jet{n}"].btagPNetQvG, -999.0)) for n in (1, 2, 3, 4)]).astype(float)
        _is_c = np.isfinite(_eta4) & (np.abs(_eta4) < 2.5)
        _is_f = np.isfinite(_eta4) & (np.abs(_eta4) >= 2.5)
        for _lab, _mask in (("central", _is_c), ("forward", _is_f)):
            _q = np.full(_qg4.shape, np.nan); _e = np.full(_eta4.shape, np.nan)
            _rank = np.cumsum(_mask, axis=1) - 1
            _r, _c = np.nonzero(_mask)
            _q[_r, _rank[_r, _c]] = _qg4[_r, _c]
            _e[_r, _rank[_r, _c]] = _eta4[_r, _c]
            for _k in range(4):
                ev[f"jet{_lab}{_k + 1}"] = ak.zip({"btagPNetQvG": _q[:, _k], "eta": _e[:, _k]})

        names=['jet1','jet2','jet3','jet4', 'lepton1', METDef,'candidate_boost1']
        objects=[ev.jet1, ev.jet2, ev.jet3, ev.jet4, ev.lepton1, nu ,ev.candidate_boost1]
        ev["deta"] = {}
        ev["dphi"] ={}
        ev["dR"] ={}
        ev["mass"] ={}
        for i in range(len(names)):
            a = objects[i]
            for j in range(i+1, len(names)):
                b = objects[j]
                dphi = delta_phi(a.phi, b.phi)
                deta = np.abs(a.eta - b.eta)
                ev["deta", f"{names[i]}_{names[j]}"] = deta
                ev["dphi", f"{names[i]}_{names[j]}"] = dphi
                ev["dR",   f"{names[i]}_{names[j]}"] = np.sqrt(dphi**2 + deta**2)
                ev["mass", f"{names[i]}_{names[j]}"] = (a+b).mass

        # ── BDTs: models listed in params.classifiers[year]; skipped if absent ──
        classifiers_cfg = getattr(self.params, "classifiers", None)
        if (classifiers_cfg is not None and self._year in classifiers_cfg
                and self._year not in self._classifiers):
            # Imported here so configs without BDTs do not need xgboost. In the
            # container xgboost needs LD_LIBRARY_PATH=/usr/local/lib (newer libstdc++).
            import xgboost as xgb
            self._classifiers[self._year] = {}
            for region in ["boosted_WW_WZ","resolved_WW_WZ",
                           "boosted_mu", "boosted_e", "resolved_mu", "resolved_e"]:
                self._classifiers[self._year][region] = []
                for model_path in classifiers_cfg[self._year][region]:
                    model = xgb.XGBClassifier()
                    model.load_model(model_path)
                    self._classifiers[self._year][region].append(model)

        if self._year in self._classifiers:
            for region, models in self._classifiers[self._year].items():
                arrays_to_stack = []
                y_pred = []
                for imodel, model in enumerate(models):
                    if imodel == 0:
                        features = model.get_booster().feature_names
                        for name in features:
                            if name.startswith("events_n"):
                                field_name = name.replace("events_n", "")
                                val = eval(f"ak.num(ev.{field_name})")
                            elif name.startswith("events_"):
                                field_name = name.replace("events_", "")
                                val = ev[field_name]
                            elif name.startswith("w_had_jets_"):
                                field_name = name.replace("w_had_jets_", "")
                                val = eval(f"ev.w_had_jets.{field_name}")
                            elif name == "candidate_boost1_particleNetWithMass_WvsZ":
                                eps=1e-6
                                w_val = np.maximum(np.minimum(ev.candidate_boost1.particleNetWithMass_WvsQCD, 1-eps), 0)
                                z_val = np.maximum(np.minimum(ev.candidate_boost1.particleNetWithMass_ZvsQCD, 1-eps), 0)
                                num = w_val * (1 - z_val)
                                den = num + z_val * (1 - w_val)
                                val = np.where(den > eps, num / den, 0.5)
                            elif name.startswith("candidate_boost1_"):
                                field_name = name.replace("candidate_boost1_", "")
                                val = eval(f"ev.candidate_boost1.{field_name}")
                            elif "_" in name:
                                path = name.replace("_", ".", 1)
                                val = eval(f"ev.{path}")
                            else:
                                val = ev[name]
                            if val.ndim > 1:
                                val = ak.pad_none(val, 1, axis=1)[:, 0]
                            val = ak.fill_none(val, -999.0)
                            arrays_to_stack.append(ak.to_numpy(val))
                        X_test = np.column_stack(arrays_to_stack)
                    y_pred.append(model.get_booster().inplace_predict(X_test))
                ev[f"bdt_{region}"] = np.mean(np.array(y_pred), axis=0)

    def count_objects(self, variation):
        ev = self.events
        ev["nMuonGood"]     = ak.num(ev.MuonGood)
        ev["nElectronGood"] = ak.num(ev.ElectronGood)
        ev["nLeptonGood"]   = ev.nMuonGood + ev.nElectronGood
        ev["nJetGood"]      = ak.num(ev.JetGood)
        ev["nJetGoodCentral"]      = ak.num(ev.JetGoodCentral)
        ev["nBJetTight"]     = ak.num(ev.BJetTight)
        ev["nBJetLoose"]     = ak.num(ev.BJetLoose)
        ev["nCentralJetsGood"] = ak.num(ev.CentralJetsGood)
        ev["nFatJetGood"] = ak.num(ev.FatJetGood)
        ev["nFatJetCandidate"] = ak.num(ev.candidate_boost)

        ev["nMuonLoose"]     = ak.num(ev.MuonLoose)
        ev["nElectronLoose"] = ak.num(ev.ElectronLoose)
        ev["nMuonVeto"]     = ak.num(ev.MuonVeto)
        ev["nElectronVeto"] = ak.num(ev.ElectronVeto)
        ev["nLeptonLoose"]   = ev.nMuonLoose + ev.nElectronLoose
        ev["nLeptonVeto"]   = ev.nMuonVeto + ev.nElectronVeto
