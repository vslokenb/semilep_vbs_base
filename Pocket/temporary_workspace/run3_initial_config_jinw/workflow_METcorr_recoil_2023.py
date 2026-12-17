# workflow_METcorr_recoil_2023.py
#
# Step 2 of the 2023 DeepMET calibration: recoil (quantile-mapping) inputs in Z->mumu
# (CMS DeepMET paper arXiv:2509.12012 Sec. 8.2; README_deepmet_recoil_recipe.md).
# Step 1 (xy offset vs npvsGood) is config_METcorr_2023_*.py / workflow_METcorr_2023.py
# + derive_deepmet_xy_corrections.py; its JSON is REQUIRED here: the recoil is computed from
# the xy-offset-corrected DeepMET.
# Same objects as workflow_METcorr_2023.py, plus q_T, u_par, u_perp and a jet count.
import awkward as ak
import numpy as np
from pocket_coffea.workflows.base import BaseProcessorABC
from pocket_coffea.utils.configurator import Configurator
from pocket_coffea.lib.objects import lepton_selection, jet_selection, btagging
from types import SimpleNamespace
from deepmet_corrections import corrected_deepmet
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

        # ---- Hadronic recoil for the quantile-mapping calibration (CMS DeepMET paper,
        # arXiv:2509.12012 Sec. 8.2; README_deepmet_recoil_recipe.md) ----
        # q_T = vector sum of the two leading good muons (reco, data and MC);
        # u = -(MET + q_T) with the xy-offset-corrected DeepMET (workflow_options["deepmet_xy_json"][year]);
        # u_par, u_perp: components along q_T and along n = (-q_y, q_x) / q_T.
        # Stored: recoil_upar_plus_qt = u_par + q_T (~0 for perfect response; removes the
        # spread of q_T inside a q_T bin) and recoil_uperp. NaN for < 2 good muons.
        xy_json = ((self.workflow_options or {}).get("deepmet_xy_json") or {}).get(self._year)
        if not xy_json:
            raise RuntimeError(f"workflow_options['deepmet_xy_json'] has no entry for {self._year}: "
                               "derive the xy offset (step 1) first")
        met_xy = corrected_deepmet(ev, self._isMC, xy_json)
        ev["DeepMETResolutionTuneXY"] = met_xy        # pt, phi, px, py after the xy offset (closure hists)
        mpx, mpy = met_xy.px, met_xy.py
        mu1, mu2 = ak.firsts(ev.MuonGood[:, 0:1]), ak.firsts(ev.MuonGood[:, 1:2])
        qx = ak.to_numpy(ak.fill_none(mu1.pt * np.cos(mu1.phi) + mu2.pt * np.cos(mu2.phi), np.nan))
        qy = ak.to_numpy(ak.fill_none(mu1.pt * np.sin(mu1.phi) + mu2.pt * np.sin(mu2.phi), np.nan))
        qt = np.hypot(qx, qy)
        ux, uy = -(mpx + qx), -(mpy + qy)
        with np.errstate(invalid="ignore", divide="ignore"):
            upar = (ux * qx + uy * qy) / qt
            uperp = (-ux * qy + uy * qx) / qt
        # NanoAODv12 has events with NaN DeepMETResolutionTune (~2% of Z->mumu in 2023 DY MC). Their u
        # is NaN; give them q_T = -1 so they land in the q_T UNDERFLOW row (q_T >= 0 otherwise) instead
        # of the u overflow, where they would fake a tail. The underflow row counts them.
        bad_met = ~(np.isfinite(np.asarray(mpx, dtype=float)) & np.isfinite(np.asarray(mpy, dtype=float)))
        ev["recoil_qt"] = np.where(bad_met & np.isfinite(qt), -1.0, qt)
        ev["recoil_upar_plus_qt"] = upar + qt
        ev["recoil_uperp"] = uperp

        # Jets for the alternative q_T x nJets binning (lepton-cleaned, same jet cleaning as
        # workflow_evaluate_2023: pT > 50 GeV in 2.5 < |eta| < 4.7)
        jets, _ = jet_selection(ev, "Jet", self.params, self._year, "LeptonGood")
        ev["JetRecoil"] = jets[(jets.pt > 50) | (np.abs(jets.eta) < 2.5)]



    def count_objects(self, variation):
        ev = self.events
        ev["nMuonGood"]     = ak.num(ev.MuonGood)
        ev["nElectronGood"] = ak.num(ev.ElectronGood)
        ev["nLeptonGood"]   = ev.nMuonGood + ev.nElectronGood
        ev["nJetRecoil"]    = ak.num(ev.JetRecoil)
