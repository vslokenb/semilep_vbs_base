# workflow_evaluate_2024.py
#
# 2024 (NanoAODv15) version of workflow_evaluate_qvgcal_WvsQCDcal_v10.py.
# Same object definitions and BDT evaluation, without the QvG, WvsQCD/ZvsQCD
# and tau21 scale factors (to be derived for 2024).
import awkward as ak
import numpy as np
from pocket_coffea.workflows.base import BaseProcessorABC
from pocket_coffea.utils.configurator import Configurator
from pocket_coffea.lib.objects import lepton_selection, jet_selection, btagging
from types import SimpleNamespace
import vector
vector.register_awkward()


METDef = "DeepMETResolutionTune"

# LHE scale / PDF / parton-shower modifier names; must match the weight
# wrappers in the config (LHEScaleWeight: renorm_scale, fact_scale;
# LHEPdfWeight: pdf (replica envelope), alpha_S).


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
        # sumw_scale_variations: sum(w_with_variation x mask) for LHEScaleWeight,

    # 1) object-level preselection
    def apply_object_preselection(self, variation):
        ev = self.events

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
        # EGM impact-parameter cuts, barrel/endcap split at |eta_SC| = 1.479 (the EGM
        # EB/EE boundary, ebCutOff in RecoEgamma/ElectronIdentification cutBasedElectronID_tools.py;
        # was |eta| < 1.5 before 2026-11-28).
        ele_barrel = np.abs(ele.etaSC) < 1.479
        mask_ele_ip = (
            ele_barrel & (np.abs(ele.dxy) < 0.05) & (np.abs(ele.dz) < 0.1)
        ) | (
            ~ele_barrel & (np.abs(ele.dxy) < 0.1) & (np.abs(ele.dz) < 0.2)
        )
        ev["ElectronGood"] = ele[mask_ele_ip]

        # Leptons (mu+e) and ordered in pt
        leptons = ak.with_name(
            ak.concatenate([ev.MuonGood, ev.ElectronGood], axis=1),
            "PtEtaPhiMCandidate",
        )

        ev["LeptonGood"] = leptons[ak.argsort(leptons.pt, ascending=False)]


        # Dilepton mass of the two leading good leptons (Z reference regions)
        dilep = ak.firsts(ev.LeptonGood[:, 0:1]) + ak.firsts(ev.LeptonGood[:, 1:2])
        ev["mll"] = ak.fill_none(dilep.mass, np.nan)


        ev["DeepMETResolutionTune_px"] = ev.DeepMETResolutionTune.pt * np.cos(ev.DeepMETResolutionTune.phi)
        ev["DeepMETResolutionTune_py"] = ev.DeepMETResolutionTune.pt * np.sin(ev.DeepMETResolutionTune.phi)



    def count_objects(self, variation):
        ev = self.events
        ev["nMuonGood"]     = ak.num(ev.MuonGood)
        ev["nElectronGood"] = ak.num(ev.ElectronGood)
        ev["nLeptonGood"]   = ev.nMuonGood + ev.nElectronGood
