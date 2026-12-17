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

# ── QvG SF correctionlib + systematic arrays ─────────────────────────
_QVGSF_PATH = _os.path.join(
    _os.path.dirname(_os.path.abspath(__file__)),
    "../run3_QvGSF/qvgsf_2022_postEE_dj.json",
)
_QVGSF_DIAG_PATH = _os.path.join(
    _os.path.dirname(_os.path.abspath(__file__)),
    "../run3_QvGSF/qvgsf_2022_postEE_dj_diag.npz",
)

_qvgsf_cache = {}
_qvgsf_diag_cache = {}

# SF bin edges matching derive_qvgsf.py output
_SF_SCORE_EDGES = np.array([0.0, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45,
                              0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 1.0])
_SF_PT_EDGES    = np.array([30., 40., 50., 60., 80., 140., 200., 260., 8000.])
_SF_ETA_EDGES   = np.array([0.0, 1.3, 2.5, 3.0, 4.7])

# Syst variation keys (must match diag.npz)
_QVG_SYST_KEYS = ["isr_up", "isr_dn", "fsr_up", "fsr_dn",
                   "jes_up", "jes_dn", "jer_up", "jer_dn",
                   "pu_up",  "pu_dn"]


def _get_qvgsf():
    if _QVGSF_PATH not in _qvgsf_cache:
        cset = correctionlib.CorrectionSet.from_file(_QVGSF_PATH)
        _qvgsf_cache[_QVGSF_PATH] = cset["btagPNetQvG_SF"]
    return _qvgsf_cache[_QVGSF_PATH]


def _get_diag_arrays():
    """Load syst SF arrays from diag.npz; returns {var_key: (sf_q_arr, sf_g_arr)}."""
    if _QVGSF_DIAG_PATH not in _qvgsf_diag_cache:
        if not _os.path.exists(_QVGSF_DIAG_PATH):
            _qvgsf_diag_cache[_QVGSF_DIAG_PATH] = {}
        else:
            d = np.load(_QVGSF_DIAG_PATH)
            _qvgsf_diag_cache[_QVGSF_DIAG_PATH] = {
                k[len("SF_q_"):]: (d[k], d[f"SF_g_{k[len('SF_q_'):]}"])
                for k in d.files
                if k.startswith("SF_q_") and not k.endswith("_err")
            }
    return _qvgsf_diag_cache[_QVGSF_DIAG_PATH]


def _eval_sf_flat(sf_q_arr, sf_g_arr, pt_flat, abs_eta, score_flat, flav_abs, valid):
    """Evaluate per-jet SFs from a (18, 8, 4) array using bin lookup."""
    n      = len(pt_flat)
    sf_out = np.ones(n, dtype=np.float64)
    i_sc   = np.clip(np.digitize(score_flat, _SF_SCORE_EDGES) - 1, 0, 17)
    i_pt   = np.clip(np.digitize(pt_flat,    _SF_PT_EDGES)    - 1, 0,  7)
    i_et   = np.clip(np.digitize(abs_eta,    _SF_ETA_EDGES)   - 1, 0,  3)
    for mask, arr in [(valid & np.isin(flav_abs, [1, 2, 3, 4]), sf_q_arr),
                      (valid & (flav_abs == 21),                 sf_g_arr)]:
        if mask.any():
            sf_out[mask] = arr[i_sc[mask], i_pt[mask], i_et[mask]]
    return sf_out


def _compute_qvg_sf_lead4(jets):
    """
    Per-event QvG SF products for the leading 4 jets only.

    Valid jets: 30 <= pT, |eta| < 3.0, score in [0, 1].
    partonFlavour {1,2,3,4} -> "quark"; 21 -> "gluon"; else SF=1.
    If stat uncertainty > 1 for a jet, reset that jet to SF=1 for stat variations.
    Returns dict: {"central", "stat_up", "stat_dn", "isr_up", ...} each of length n_events.
    """
    lead4 = jets[:, :4]

    pt_flat    = ak.to_numpy(ak.flatten(lead4.pt))
    eta_flat   = ak.to_numpy(ak.flatten(lead4.eta))
    score_flat = ak.to_numpy(ak.flatten(ak.fill_none(lead4.btagPNetQvG, -1.0)))
    flav_flat  = ak.to_numpy(ak.flatten(lead4.partonFlavour)).astype(int)
    counts     = ak.to_numpy(ak.num(lead4))

    abs_eta  = np.abs(eta_flat)
    flav_abs = np.abs(flav_flat)
    valid    = ((pt_flat >= 30.0) & (abs_eta < 3.0) &
                (score_flat >= 0.0) & (score_flat <= 1.0))

    # Central + stat via correctionlib
    corr  = _get_qvgsf()
    sf_c  = np.ones(len(pt_flat), dtype=np.float64)
    sf_up = np.ones(len(pt_flat), dtype=np.float64)
    sf_dn = np.ones(len(pt_flat), dtype=np.float64)

    for flavor_str, fmask in [("quark", np.isin(flav_abs, [1, 2, 3, 4])),
                               ("gluon", flav_abs == 21)]:
        m = valid & fmask
        if not m.any():
            continue
        s  = np.clip(score_flat[m], 0.0, 0.9999)
        ae = abs_eta[m]
        pt = pt_flat[m]
        sf_c[m]  = corr.evaluate("central",  flavor_str, s, ae, pt)
        sf_up[m] = corr.evaluate("stat_up",  flavor_str, s, ae, pt)
        sf_dn[m] = corr.evaluate("stat_dn",  flavor_str, s, ae, pt)

    large_unc = (np.abs(sf_up - sf_c) > 1.0) | (np.abs(sf_c - sf_dn) > 1.0)
    sf_c[large_unc]  = 1.0
    sf_up[large_unc] = 1.0
    sf_dn[large_unc] = 1.0

    def _prod(arr):
        return ak.to_numpy(ak.prod(ak.unflatten(arr, counts), axis=1))

    result = {
        "central":  _prod(sf_c),
        "stat_up":  _prod(sf_up),
        "stat_dn":  _prod(sf_dn),
    }

    # Syst variations from diag.npz (array lookup)
    for vk, (sf_q_arr, sf_g_arr) in _get_diag_arrays().items():
        sf_var = _eval_sf_flat(sf_q_arr, sf_g_arr,
                               pt_flat, abs_eta, score_flat, flav_abs, valid)
        result[vk] = _prod(sf_var)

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

    # QvG weight modifier names (PocketCoffea convention: {name}_{var}Up/Down)
    _QVG_MODIFIERS = [
        f"sf_qvg_{v}{d}"
        for v in ["stat", "isr", "fsr", "jes", "jer", "pu"]
        for d in ["Up", "Down"]
    ]

    # Scale / PDF / parton-shower modifier names
    _SCALE_MODIFIERS = (
        # LHE renorm/fact scale: 2 variations × Up/Down = 4 modifiers
        [f"LHEScaleWeight_{v}{d}"
         for v in ["renorm_scale", "fact_scale"]
         for d in ["Up", "Down"]]
        +
        # LHE PDF eigenvectors (pdf_1…pdf_100) + alpha_S: 101 variations × Up/Down = 202 modifiers
        [f"LHEPdfWeight_{v}{d}"
         for v in [f"pdf_{i}" for i in range(1, 101)] + ["alpha_S"]
         for d in ["Up", "Down"]]
        +
        # Parton-shower ISR and FSR: 2 × Up/Down = 4 modifiers
        [f"sf_partonshower_isr{d}" for d in ["Up", "Down"]]
        + [f"sf_partonshower_fsr{d}" for d in ["Up", "Down"]]
    )

    def __init__(self, cfg: Configurator):
        super().__init__(cfg)

        # Lazy cache: populated on first apply_object_preselection call for a given year.
        # Keyed by year so the same processor instance can handle multiple years.
        self._classifiers = {}

        # sumw_noqvgcal: Σ(w_total × sf_qvg_central_inv × mask) per category.
        # Used post-processing to compute the per-process renorm factor
        # C_nominal = sumw_noqvgcal[cat] / sumw[cat].
        self.output_format["sumw_noqvgcal"] = {
            cat: {} for cat in self._categories
        }
        # sumw_qvg_variations: same but with each QvG weight variation applied.
        # C_var = sumw_noqvgcal[cat] / sumw_qvg_variations[modifier][cat]
        # allows renormalizing each variation back to the pre-SF yield.
        self.output_format["sumw_qvg_variations"] = {
            mod: {cat: {} for cat in self._categories}
            for mod in self._QVG_MODIFIERS
        }
        # sumw_scale_variations: Σ(w_with_variation × mask) for LHEScaleWeight,
        # LHEPdfWeight, and parton-shower ISR/FSR variations.
        self.output_format["sumw_scale_variations"] = {
            mod: {cat: {} for cat in self._categories}
            for mod in self._SCALE_MODIFIERS
        }

    def fill_histograms_extra(self, variation):
        """Save per-category sumw_noqvgcal and sumw_qvg_variations.
        Only runs for the nominal shape variation; QvG weight variations are
        only meaningful when jet kinematics are at nominal.
        """
        if not self._isMC or variation != "nominal":
            return
        inv = ak.to_numpy(self.events.sf_qvg_central_inv)
        # Get the set of installed QvG modifiers (may be a subset if diag.npz absent)
        try:
            installed_qvg_mods = set(
                self.weights_manager.get_available_modifiers_byweight("sf_qvg")
            )
        except Exception:
            installed_qvg_mods = set()

        for category, cat_mask in self._categories.get_masks():
            mask_on_events = cat_mask
            if hasattr(mask_on_events, "ndim") and mask_on_events.ndim > 1:
                mask_on_events = ak.any(mask_on_events, axis=1)
            w_full = self.weights_manager.get_weight(category)

            # sumw_noqvgcal: nominal weight with sf_qvg divided out
            w_no_sf  = w_full * inv
            sumw_val = float(ak.sum(w_no_sf * mask_on_events))
            (self.output["sumw_noqvgcal"][category]
             .setdefault(self._dataset, {})
             .setdefault(self._sample, {}))["nominal"] = sumw_val

            # sumw_qvg_variations: weight with each QvG variation applied
            for mod in self._QVG_MODIFIERS:
                if mod not in installed_qvg_mods:
                    continue
                try:
                    w_var = self.weights_manager.get_weight(category, modifier=mod)
                except ValueError:
                    continue
                sumw_var = float(ak.sum(w_var * mask_on_events))
                (self.output["sumw_qvg_variations"][mod][category]
                 .setdefault(self._dataset, {})
                 .setdefault(self._sample, {}))["nominal"] = sumw_var

            # sumw_scale_variations: weight with each LHEScale/LHEPdf/PS variation
            for mod in self._SCALE_MODIFIERS:
                try:
                    w_var = self.weights_manager.get_weight(category, modifier=mod)
                except (ValueError, KeyError):
                    continue
                sumw_var = float(ak.sum(w_var * mask_on_events))
                (self.output["sumw_scale_variations"][mod][category]
                 .setdefault(self._dataset, {})
                 .setdefault(self._sample, {}))["nominal"] = sumw_var

    def postprocess(self, accumulator):
        """Extend base postprocess to rescale sumw_noqvgcal and sumw_qvg_variations
        by 1/sum_genweights, matching how sumw is rescaled, so that
        C = sumw_noqvgcal[cat] / sumw_qvg_variations[mod][cat] is dimensionless.
        """
        accumulator = super().postprocess(accumulator)
        if not self.cfg.do_postprocessing or self.workflow_options.get(
            "donotscale_sumgenweights", False
        ):
            return accumulator

        def _rescale_sumw_dict(sumw_dict):
            """Apply 1/sum_genweights rescaling to a sumw-like dict."""
            for cat, catdata in sumw_dict.items():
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

        _rescale_sumw_dict(accumulator["sumw_noqvgcal"])
        for mod_data in accumulator["sumw_qvg_variations"].values():
            _rescale_sumw_dict(mod_data)
        for mod_data in accumulator["sumw_scale_variations"].values():
            _rescale_sumw_dict(mod_data)
        return accumulator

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
        #ev["MuonGood"]      = ev.MuonGood_0[(np.abs(ev.MuonGood_0.dxy) < 0.2) & np.abs(ev.MuonGood_0.dz) < 0.5]
        mask_good_ele_kin = ( ev.Electron.pt > 35 ) & ( np.abs(ev.Electron.eta) < 2.4) & ( ev.Electron.cutBased >= 3 )
        #ev["ElectronGood_0"] = lepton_selection(ev, "Electron", self.params)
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

        #inclufake_criteria = SimpleNamespace(
        #    object_preselection = {
        #        "Muon": {
        #            "pt": 26.0,
        #            "eta": 2.4,
        #            "id": "tightId",
        #            "iso": 100.0,
        #        }
        #    }
        #)

        #loose_inclufake_criteria = SimpleNamespace(
        #    object_preselection = {
        #        "Muon": {
        #            "pt": 26.0,
        #            "eta": 2.4,
        #            "id": "looseId",
        #            "iso": 100.0,
        #        }
        #    }
        #)


        #mva90_criteria = SimpleNamespace(
        #    object_preselection = {
        #        "Electron": {
        #            "pt": 35.0,
        #            "eta": 2.4,
        #            "id": "mvaIso_WP90",
        #            "iso": 0.15
        #        }
        #    }
        #)

        #mva80_criteria = SimpleNamespace(
        #    object_preselection = {
        #        "Electron": {
        #            "pt": 35.0,
        #            "eta": 2.4,
        #            "id": "mvaIso_WP80",
        #            "iso": 0.15
        #        }
        #    }
        #)


        # Good Leptons
        ev["MuonVeto"]     = lepton_selection(ev, "Muon", veto_criteria)
        ev["MuonMedium"]     = lepton_selection(ev, "Muon", medium_criteria)
        ev["MuonLoose"]     = lepton_selection(ev, "Muon", loose_criteria)
        #ev["MuonIncluFake"] = lepton_selection(ev, "Muon", inclufake_criteria)
        #mask_inclufake_impact = (
        #    (np.abs(ev.MuonIncluFake_0.dxy) < 0.2) & (np.abs(ev.MuonIncluFake_0.dz) < 0.5)
        #)
        #ev["MuonIncluFake"] = ev.MuonIncluFake_0[mask_inclufake_impact]
        #ev["MuonLooseIncluFake"] = lepton_selection(ev, "Muon",  loose_inclufake_criteria)
        #mask_looseinclufake_impact = (
        #    (np.abs(ev.MuonLooseIncluFake_0.dxy) < 0.2) & (np.abs(ev.MuonLooseIncluFake_0.dz) < 0.5)
        #)
        #ev["MuonLooseIncluFake"] = ev.MuonLooseIncluFake_0[mask_looseinclufake_impact]
        #ev["ElectronLoose"] = lepton_selection(ev, "Electron", loose_criteria)

        mask_ele_loose = (ev.Electron.pt > 35) & (np.abs(ev.Electron.eta) < 2.4) & (ev.Electron.cutBased >=1 )
        ev["ElectronLoose"] = ev.Electron[mask_ele_loose]
        mask_ele_medium = (ev.Electron.pt > 35) & (np.abs(ev.Electron.eta) < 2.4) & (ev.Electron.cutBased >=2 )
        ev["ElectronMedium"] = ev.Electron[mask_ele_medium]
        mask_ele_veto = (ev.Electron.pt > 10) & (np.abs(ev.Electron.eta) < 2.4) & (ev.Electron.cutBased >=1 )
        ev["ElectronVeto"]     = ev.Electron[mask_ele_veto]
        #ev["ElectronWP90"] = lepton_selection(ev, "Electron", mva90_criteria)
        #ev["ElectronWP80"] = lepton_selection(ev, "Electron", mva80_criteria)
        # mu_l=ev.MuonLoose_0
        # mask3 = (
        #     (np.abs(mu_l.dxy) < 0.2) & (np.abs(mu_l.eta) < 1.4) & (np.abs(mu_l.dz) < 0.5)
        # ) | (
        #     (np.abs(mu_l.dxy) < 0.2) & (np.abs(mu_l.eta) >= 1.4) & (np.abs(mu_l.eta) < 2.4) & (np.abs(mu_l.dz) < 0.5)
        # )
        # mask4 = (
        #     (np.abs(ele_l.dxy) < 0.05) & (np.abs(ele_l.eta) < 1.5) & (np.abs(ele_l.dz) < 0.1)
        # ) | (
        #     (np.abs(ele_l.dxy) < 0.1) & (np.abs(ele_l.eta) >= 1.5) & (np.abs(ele_l.eta) < 2.4) & (np.abs(ele_l.dz) < 0.2)
        # )

        # ev["MuonLoose"] = mu_l[mask3]
        # ev["ElectronLoose"] = ele_l[mask4]
        # Leptóons (mu+e) and ordered in pt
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
        #lep_with_fakes = ak.with_name(
        #    ak.concatenate([ev.MuonLooseIncluFake, ev.ElectronLoose], axis=1),
        #    "PtEtaPhiMCandidate",
        #)
        ev["LeptonLoose"] = loose_lep[ak.argsort(loose_lep.pt, ascending=False)]
       # ev["LeptonWithFakes"] = lep_with_fakes[ak.argsort(lep_with_fakes.pt, ascending=False)]
        ev["LeptonGood"] = leptons[ak.argsort(leptons.pt, ascending=False)]

        lead_lep = ak.firsts(ev.LeptonGood)
        lead_lep_loose = ak.firsts(ev.LeptonLoose)
        #lead_lep_with_fakes = ak.firsts(ev.LeptonWithFakes)
        #lep_i = ak.fill_none(getattr(lead_lep, "jetIdx", None), -1)

        #print(ev.LeptonGood.fields)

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

        ev["candidate_boost"] = ev.FatJetGood[(_tau21(ev.FatJetGood) < 0.45) & (ev.FatJetGood.msoftdrop < 250) & (ev.FatJetGood.msoftdrop > 40) & (ev.FatJetGood.pt > 200)]
        dR_jets_jet = ev.JetGood.metric_table(ev.candidate_boost)
        mask_jet_cleaning = ak.prod(dR_jets_jet > 0.8, axis=2) == 1
        separation = ak.fill_none(ev.JetGood.metric_table(ev.candidate_boost), np.nan)

        ev["JetGood"] = ev.JetGood[mask_jet_cleaning]
        ev["JetGood", "idx"] = ak.local_index(ev.JetGood, axis=1)

        # The jets recoiled against leptons are for computing the fake rate, so the collection of loose leptons are used.
        dR_jets_lep = ev.JetGood.metric_table(ev.LeptonLoose)
        mask_lepjet4_cleaning = ak.prod(dR_jets_lep > 1, axis=2) == 1

        JetGood_recoil = ev.JetGood[mask_lepjet4_cleaning]
        ev["JetGood_recoil"] = JetGood_recoil[ak.argsort(JetGood_recoil.pt, ascending=False)]
        ev["JetGood_recoil", "idx"] = ak.local_index(ev.JetGood_recoil, axis=1)

        ev["LeadJetGood_recoil"] = ak.firsts(ev.JetGood_recoil)
        ev["nJetGood_recoil"] = ak.num(ev.JetGood_recoil)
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
        #ev["BJet_genmatch"] =ev.JetGood[(np.abs(ev.JetGood.eta) < 2.5) & (np.abs(ev.JetGood.partonFlavour) == 5)]
        ev["JetGood_tagger_check"]= ev.JetGood[(np.abs(ev.JetGood.eta) < 2.5)]

        #blah = ev.JetGood_tagger_check[ak.argsort(ev.JetGood_tagger_check.btagDeepB, ascending=False)]
        ev['leading_bscore'] = ak.max(ev.JetGood_tagger_check.btagDeepFlavB, axis=1)
        #ev['nCleanJet_30'] = ak.num(ev.JetGood.pt >= 30)
        # ------------- VBS tagging jets -------------
        has4j = ak.num(ev.JetGood) >= 4
        has2j = (ak.num(ev.JetGood) >= 2) #& (ev.JetGood.idx != lep_i) #keep it at 3 st we can separate fj vs ak4 jets!
        #hasfatjet = (ak.num(ev.FatJetGood) >=1) & has2j
        has2l = ak.num(ev.LeptonGood) == 2
        jj = ak.combinations(ev.JetGood, 2, fields=["jet1", "jet2"])
        jj["mass"] = (jj.jet1 + jj.jet2).mass

        idx_vbs = ak.argmax(jj.mass, axis=1, keepdims=True)

        ev["vbsjets"] = ak.mask(jj[idx_vbs], has2j)
        #print("vbsjet fields ",ev.vbsjets_initial.fields)
        #ev["vbsjets"] = ev.vbsjets_initial[ev.vbsjets_initial.JetIdx >= 6]

        v1 = ak.firsts(ev.vbsjets.jet1)
        v2 = ak.firsts(ev.vbsjets.jet2)

        # deta and dR btw tagging jets
        def delta_phi(phi1, phi2):
            dphi = phi1 - phi2
            return (dphi + np.pi) % (2 * np.pi) - np.pi
        ev["vbsjets", "delta_eta"] = np.abs(v1.eta - v2.eta)
        ev["vbsjets", "delta_phi"] = delta_phi(v1.phi, v2.phi)
        ev["vbs_dR"] = ak.fill_none(v1.delta_r(v2), np.nan)


        ##### NOW REPEAT VBS ID BUT NEED SOME BOOST CATEGORIZATION #####

        lead_cand_fj = ak.firsts(ev.candidate_boost)
        far_enough_from_ak8 = ev.JetGood.delta_r(lead_cand_fj)

        allowed_ak4_boost = ev.JetGood[far_enough_from_ak8 > 0.8]
        ev["nFarAK4Jets"] = ak.num(allowed_ak4_boost) # MAYBE NEED TO GET RID OF THIS
        jj_boost = ak.combinations(ev.JetGood, 2, fields=["jet1", "jet2"])
        jj_boost["mass"] = (jj_boost.jet1 + jj_boost.jet2).mass

        idx_vbs_boost = ak.argmax(jj_boost.mass, axis=1, keepdims=True)

        ev["vbsjets_boost"] = ak.mask(jj_boost[idx_vbs_boost], has2j)

        v1b = ak.firsts(ev.vbsjets_boost.jet1)
        v2b = ak.firsts(ev.vbsjets_boost.jet2)

        # deta and dR btw tagging jets
        ev["vbsjets_boost", "delta_eta"] = np.abs(v1b.eta - v2b.eta)
        ev["vbs_boost_dR"] = ak.fill_none(v1b.delta_r(v2b), np.nan)
        ## lead lep yadda yadda

        #print("lep_i: ", lep_i)
        # ------ Boosted jet -------------


        # Apply mask to get FatJetGood for central events only
        j1b_eta = ak.fill_none(getattr(v1b, "eta", None), np.nan)
        j2b_eta = ak.fill_none(getattr(v2b, "eta", None), np.nan)
        eta_minb = np.minimum(j1b_eta, j2b_eta)
        eta_maxb = np.maximum(j1b_eta, j2b_eta)

        fj_eta = ak.fill_none(getattr(ev.candidate_boost, "eta", None), np.nan)


        fj_idx = ak.fill_none(getattr(ev.candidate_boost, "idx", None), -999)

        # Broadcast lep_idx to the shape of FatJetGood
        #lep_idx_broadcasted = ak.broadcast_arrays(fj_idx, lep_i)[1]


        central_mask = ( (~np.isnan(fj_eta)) & (~np.isnan(eta_minb)) & (~np.isnan(eta_maxb)) & (fj_eta > eta_minb) & (fj_eta < eta_maxb))
        fjc = ev.candidate_boost[central_mask]

        ev["nFatJetCentral"] = ak.num(fjc)

        ev["w_fatjet"] = ev.candidate_boost
        ev["nFatJetCandidate"] = ak.num(ev.w_fatjet)
        ev["w_fatjet" ,"tau21"] = _tau21(ev.w_fatjet)
        ev["vbs1_fj_dR"] = ak.fill_none(v1b.delta_r(lead_cand_fj), np.nan)
        ev["vbs2_fj_dR"] = ak.fill_none(v2b.delta_r(lead_cand_fj), np.nan)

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

        fj_eta = ak.fill_none(ak.firsts(ev.w_fatjet.eta), np.nan)
        fj_phi = ak.fill_none(ak.firsts(ev.w_fatjet.phi), np.nan)

        cj_eta = ev.CentralJetsGood.eta
        cj_phi = ev.CentralJetsGood.phi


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
        # ------------- W Leptonic -------------
        #lead_lep = ak.firsts(ev.LeptonGood)
        ev["mt_w_leptonic"] = compute_MT(lead_lep, ev.PuppiMET)
        ev["mt_w_leptonic_deepMET_resolutiontune"] = compute_MT(lead_lep, ev.DeepMETResolutionTune)
        ev["mt_w_leptonic_deepMET_responsetune"] = compute_MT(lead_lep, ev.DeepMETResponseTune)
        ev["mt_w_leptonic_loose"] = compute_MT(lead_lep_loose, ev.PuppiMET)
        ev["mt_w_leptonic_deepMET_resolutiontune_loose"] = compute_MT(lead_lep_loose, ev.DeepMETResolutionTune)
        ev["mt_w_leptonic_deepMET_responsetune_loose"] = compute_MT(lead_lep_loose, ev.DeepMETResponseTune)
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
        whad = ak.firsts(ev.w_had_jets.jet1 + ev.w_had_jets.jet2)

        # dEta, dR between lead lepton and [fat jet, resolved w jets, hadronic W]
        ev["lead_wlep_wfatjet1_dR"] = ak.fill_none(lead_lep.delta_r(lead_cand_fj), np.nan)
        ev["lead_wlep_wfatjet1_deta"] = np.abs(lead_lep.eta - lead_cand_fj.eta)
        ev["lead_wlep_wjet1_dR"] = ak.fill_none(lead_lep.delta_r(wj1), np.nan)
        ev["lead_wlep_wjet2_dR"] = ak.fill_none(lead_lep.delta_r(wj2), np.nan)
        ev["lead_wlep_wjet1_deta"] = np.abs(lead_lep.eta - wj1.eta)
        ev["lead_wlep_wjet2_deta"] = np.abs(lead_lep.eta - wj2.eta)
        ev["lead_wlep_w_resolved_dR"] = ak.fill_none(lead_lep.delta_r(whad), np.nan)
        ev["lead_wlep_w_resolved_deta"] = np.abs(lead_lep.eta - whad.eta)


        deltaR = lead_lep.metric_table(ev["BJetLoose"])

        # Flatten last two axes to get all lep-bjet pairs per event (usually just n_bjets per event)
        deltaR_per_event = ak.flatten(deltaR, axis=2)
        deltaR_per_event = ak.fill_none(deltaR_per_event, np.nan)

        # Drop any NaNs (if any)
        ev["lep_bjet_dR"] = deltaR_per_event

        #dPhi between lead lepton and MET
        ev["lead_wlep_MET_dphi"] = delta_phi(lead_lep.phi, ev[METDef].phi)
        ev["lead_wlep_wfatjet1_dphi"] = delta_phi(lead_lep.phi, lead_cand_fj.phi)
        ev["lead_wlep_wjet1_dphi"] = delta_phi(lead_lep.phi, wj1.phi)
        ev["lead_wlep_wjet2_dphi"] = delta_phi(lead_lep.phi, wj2.phi)
        #dPhi between lep w and had w (boost,resolved)
        ev["w_lep_w_resolved_dphi"] = delta_phi(w_lep.phi, whad.phi)
        ev["w_lep_w_boost_dphi"] = delta_phi(w_lep.phi, lead_cand_fj.phi)

        #dEta, dR between lead lepton and vbs jets
        ev["lead_wlep_vbsjet1_dR"] = ak.fill_none(lead_lep.delta_r(v1), np.nan)
        ev["lead_wlep_vbsjet2_dR"] = ak.fill_none(lead_lep.delta_r(v2), np.nan)
        ev["lead_wlep_vbsjet1_deta"] = np.abs(lead_lep.eta - v1.eta)
        ev["lead_wlep_vbsjet2_deta"] = np.abs(lead_lep.eta - v2.eta)

        ev["lead_wlep_vbsjet1_dR_boost"] = ak.fill_none(lead_lep.delta_r(v1b), np.nan)
        ev["lead_wlep_vbsjet2_dR_boost"] = ak.fill_none(lead_lep.delta_r(v2b), np.nan)
        ev["lead_wlep_vbsjet1_deta_boost"] = np.abs(lead_lep.eta - v1b.eta)
        ev["lead_wlep_vbsjet2_deta_boost"] = np.abs(lead_lep.eta - v2b.eta)



        ############ mll check
        ll = ak.combinations(ev.LeptonGood, 2, fields=["lep1", "lep2"])
        ll["m_ll"] = (ll.lep1 + ll.lep2).mass

        idx_ll = ak.argmax(ll.m_ll, axis=1, keepdims=True)
        ev["ll"] = ak.mask(ll[idx_ll], has2l)
        ##############

        ev["w_lep_pt"]  = ak.fill_none(lead_lep.pt, np.nan)
        ev["w_lep_eta"] = ak.fill_none(lead_lep.eta, np.nan)
        ev["w_lep_phi"] = ak.fill_none(lead_lep.phi, np.nan)

        jets_sorted = ev.JetGood[ak.argsort(ev.JetGood.pt, ascending=False)]
        ev["jet1_pt"]  = ak.firsts(getattr(jets_sorted[:, 0:1], "pt", None))
        ev["jet2_pt"]  = ak.firsts(getattr(jets_sorted[:, 1:2], "pt", None))
        ev["jet1_eta"] = ak.firsts(getattr(jets_sorted[:, 0:1], "eta", None))
        ev["jet2_eta"] = ak.firsts(getattr(jets_sorted[:, 1:2], "eta", None))
        ev["jet1_phi"] = ak.firsts(getattr(jets_sorted[:, 0:1], "phi", None))
        ev["jet2_phi"] = ak.firsts(getattr(jets_sorted[:, 1:2], "phi", None))
        ev["jet1_idx"]  = ak.firsts(getattr(jets_sorted[:, 0:1], "idx", None))
        ev["jet2_idx"]  = ak.firsts(getattr(jets_sorted[:, 0:1], "idx", None))

        ev["vbsjet1_pt"]  = ak.fill_none(v1.pt,np.nan)
        ev["vbsjet2_pt"]  =ak.fill_none(v2.pt,np.nan)
        ev["vbsjet1_eta"] = ak.fill_none(v1.eta,np.nan)
        ev["vbsjet2_eta"] = ak.fill_none(v2.eta,np.nan)
        ev["vbsjet1_phi"] = ak.fill_none(v1.phi,np.nan)
        ev["vbsjet2_phi"] = ak.fill_none(v2.phi,np.nan)
        ev["vbsjet1_PNetQvG"] = ak.fill_none(v1.btagPNetQvG,np.nan)
        ev["vbsjet2_PNetQvG"] = ak.fill_none(v2.btagPNetQvG,np.nan)
        #ev["vbsjet1_RobustParTAK4QG"] =  ak.fill_none(v1.btagRobustParTAK4QG,np.nan) #TODO: update name at NANOAODv15
        #ev["vbsjet2_RobustParTAK4QG"] =  ak.fill_none(v2.btagRobustParTAK4QG,np.nan) #TODO: update name at NANOAODv15
        ev["vbsjet1_DeepFlavQG"] = ak.fill_none(v1.btagDeepFlavQG,np.nan)
        ev["vbsjet2_DeepFlavQG"] = ak.fill_none(v2.btagDeepFlavQG,np.nan)


        ev["vbsjet1_pt_boosted"]  = ak.fill_none(v1b.pt,np.nan)
        ev["vbsjet2_pt_boosted"]  =ak.fill_none(v2b.pt,np.nan)
        ev["vbsjet1_eta_boosted"] = ak.fill_none(v1b.eta,np.nan)
        ev["vbsjet2_eta_boosted"] = ak.fill_none(v2b.eta,np.nan)
        ev["vbsjet1_phi_boosted"] = ak.fill_none(v1b.phi,np.nan)
        ev["vbsjet2_phi_boosted"] = ak.fill_none(v2b.phi,np.nan)
        ev["vbsjet1_PNetQvG_boosted"] = ak.fill_none(v1b.btagPNetQvG,np.nan)
        ev["vbsjet2_PNetQvG_boosted"] = ak.fill_none(v2b.btagPNetQvG,np.nan)
        #ev["vbsjet1_RobustParTAK4QG_boosted"] =  ak.fill_none(v1b.btagRobustParTAK4QG,np.nan) #TODO: update name at NANOAODv15
        #ev["vbsjet2_RobustParTAK4QG_boosted"] =  ak.fill_none(v2b.btagRobustParTAK4QG,np.nan)#TODO: update name at NANOAODv15
        ev["vbsjet1_DeepFlavQG_boosted"] = ak.fill_none(v1b.btagDeepFlavQG,np.nan)
        ev["vbsjet2_DeepFlavQG_boosted"] = ak.fill_none(v2b.btagDeepFlavQG,np.nan)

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
            zep = numerator / denominator
            return zep

        ev['z_lep'] = ak.fill_none(zeppenfeld(lead_lep, v1,v2),np.nan)
        ev['z_fat'] = ak.fill_none(zeppenfeld(lead_cand_fj, v1b,v2b),np.nan)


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

            result = ak.where(
                a_zero_mask,
                pz_a0,
                ak.where(disc_neg_mask, pz_no_real, best_pz)
            )

            return result



        def centrality(w_lep_eta,v_had,vbs1,vbs2):
            eta_plus= np.maximum(vbs1.eta,vbs2.eta) - np.maximum(w_lep_eta,v_had.eta)
            eta_minus=np.minimum(v_had.eta,w_lep_eta) - np.minimum(vbs1.eta,vbs2.eta)
            C = np.minimum(eta_plus, eta_minus)
            return C

        ev['neutrino_pz'] = ak.fill_none(solve_neutrino_pz(lead_lep, ev[METDef]),np.nan)
        ev['neutrino_eta'] = ak.fill_none(np.arcsinh(ev.neutrino_pz / ev[METDef].pt),np.nan)
        ev['wleptonic_eta'] = ak.fill_none(np.arcsinh((ev.neutrino_pz+lead_lep.pz)/(w_lep.pt)),np.nan)
        ev['wleptonic_pt'] = ak.fill_none(w_lep.pt,np.nan)
        ev['wleptonic_phi'] = ak.fill_none(w_lep.phi,np.nan)
        ev['centrality_resolved'] = ak.fill_none(centrality(ev.wleptonic_eta, whad,v1,v2),np.nan)
        ev['centrality_boosted'] = ak.fill_none(centrality(ev.wleptonic_eta,lead_cand_fj,v1b,v2b),np.nan)
        #ev['qgl_vbs1_resolved'] = ak.fill_none(v1.qgl,np.nan)
        #ev['qgl_vbs2_resolved'] = ak.fill_none(v2.qgl,np.nan)

        #ev['qgl_vbs1_boost'] = ak.fill_none(v1b.qgl,np.nan)
        #ev['qgl_vbs2_boost'] = ak.fill_none(v2b.qgl,np.nan)

        ev["w_had_jet1_resolved_PNetQvG"] = ak.fill_none(ak.firsts(ev.w_had_jets.jet1.btagPNetQvG),np.nan)
        ev["w_had_jet2_resolved_PNetQvG"] = ak.fill_none(ak.firsts(ev.w_had_jets.jet2.btagPNetQvG),np.nan)
        #ev["w_had_jet1_resolved_RobustParTAK4QG"] = ak.fill_none(ev.w_had_jets.jet1.btagRobustParTAK4QG,np.nan) #TODO: update name at NANOAODv15
        #ev["w_had_jet2_resolved_RobustParTAK4QG"] = ak.fill_none(ev.w_had_jets.jet2.btagRobustParTAK4QG,np.nan)#TODO: update name at NANOAODv15
        ev["w_had_jet1_resolved_DeepFlavQG"] = ak.fill_none(ak.firsts(ev.w_had_jets.jet1.btagDeepFlavQG),np.nan)
        ev["w_had_jet2_resolved_DeepFlavQG"] = ak.fill_none(ak.firsts(ev.w_had_jets.jet2.btagDeepFlavQG),np.nan)
        #ev['qgl_wjet1_resolved'] = ak.fill_none(ev.w_had_jets.jet1.qgl,np.nan)
        #ev['qgl_wjet2_resolved'] = ak.fill_none(ev.w_had_jets.jet2.qgl,np.nan)


        ev["ht_sum"] = ak.sum(ev.Jet.pt, axis=1)
        if self._isMC:
            dress_lep = ak.firsts(ev.GenDressedLepton)
            gen_met = ev.GenMET
            ev["gen_w_pt_dressed"] = (dress_lep + gen_met).pt
            w_pt_dressed = ak.firsts(ev.gen_w_pt_dressed, axis=-1)
            w_pt_direct = ak.firsts(ev.GenPart[abs(ev.GenPart.pdgId) == 24].pt, axis=-1)
            ev["gen_w_pt_by_pdg"] = ak.fill_none(w_pt_direct, w_pt_dressed)

        jets_sorted = ev.JetGood[ak.argsort(ev.JetGood.pt, ascending=False)]
        fj_sorted = ev.w_fatjet[ak.argsort(ev.w_fatjet.pt, ascending=False)]
        lepton_sorted = ev.LeptonGood[ak.argsort(ev.LeptonGood.pt, ascending=False)]

        n_jets = max(4, int(np.max(ak.num(jets_sorted, axis=1))))
        for i in range(n_jets):
            ev[f'jet{i+1}'] = ak.firsts(jets_sorted[:, i:i+1])
        ev['fatjet1']  = ak.firsts(fj_sorted)
        for i in range(np.max(ak.num(lepton_sorted, axis=1))):  # max number of good leptons in any event
            ev[f'lepton{i+1}'] = ak.firsts(lepton_sorted[:, i:i+1])

        # object_names = [name for name in ev.fields if name.startswith(("jet", "fatjet", "lepton"))]
        names=['jet1','jet2','jet3','jet4', 'lepton1', METDef,'fatjet1']
        objects=[ev.jet1, ev.jet2, ev.jet3, ev.jet4, ev.lepton1, nu ,ev.fatjet1]
        ev["deta"] = {}
        ev["dphi"] ={}
        ev["dR"] ={}
        ev["mass"] ={}
        for i in range(len(names)):
            a = objects[i]
            for j in range(i+1, len(names)):
                b = objects[j]
                try:
                    dphi = delta_phi(a.phi, b.phi)
                    deta = np.abs(a.eta - b.eta)
                    dR   = np.sqrt(dphi**2 + deta**2)
                    mass = (a+b).mass
                except:
                    deta = 0
                    dR   = 0
                    mass = 0
                    dphi = 0


                # Store them
                ev["deta", f"{names[i]}_{names[j]}"] = deta
                ev["dphi", f"{names[i]}_{names[j]}"] = dphi
                ev["dR",   f"{names[i]}_{names[j]}"] = dR
                ev["mass", f"{names[i]}_{names[j]}"] = mass

        # ── QvG scale factor (MC only, leading 4 jets) ───────────────────
        _ones = np.ones(len(ev))
        if self._isMC:
            _qvg_sfs = _compute_qvg_sf_lead4(ev.JetGood)
            for _k, _v in _qvg_sfs.items():
                ev[f"sf_qvg_{_k}"] = _v
            # Fill data-like ones for any syst key absent in diag (safety)
            for _k in _QVG_SYST_KEYS:
                if f"sf_qvg_{_k}" not in ev.fields:
                    ev[f"sf_qvg_{_k}"] = _ones
            # Inverse SF: weight × inv = weight_without_sf_qvg (for _noqvgcal histograms)
            _sf_c = _qvg_sfs["central"]
            ev["sf_qvg_central_inv"] = np.where(np.abs(_sf_c) > 1e-6, 1.0 / _sf_c, _ones)
        else:
            for _k in ["central", "stat_up", "stat_dn"] + _QVG_SYST_KEYS:
                ev[f"sf_qvg_{_k}"] = _ones
            ev["sf_qvg_central_inv"] = _ones

        if hasattr(self.params, 'classifiers') and self._year not in self._classifiers:
            self._classifiers[self._year] = {}
            for region in ["boosted_mu", "boosted_e", "resolved_mu", "resolved_e"]:
                self._classifiers[self._year][region] = []
                for model_path in self.params.classifiers[self._year][region]:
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
        ev["nFatJetCentral"] = ak.num(ev.FatJetCentral) if hasattr(ev, "FatJetCentral") else 0
        ev["nMuonLoose"]     = ak.num(ev.MuonLoose)
        ev["nElectronLoose"] = ak.num(ev.ElectronLoose)
        ev["nMuonMedium"]     = ak.num(ev.MuonMedium)
        ev["nElectronMedium"] = ak.num(ev.ElectronMedium)
        ev["nMuonVeto"]     = ak.num(ev.MuonVeto)
        ev["nElectronVeto"] = ak.num(ev.ElectronVeto)
        ev["nLeptonMedium"]   = ev.nMuonMedium + ev.nElectronMedium
        ev["nLeptonLoose"]   = ev.nMuonLoose + ev.nElectronLoose
        #ev["nLeptonWithFakes"]   = ak.num(ev.LeptonWithFakes)
        ev["nLeptonVeto"]   = ev.nMuonVeto + ev.nElectronVeto
        #ev["nOtherJetsBoost"]    =ak.num(ev.CentralJetGoodBoostedFS)
