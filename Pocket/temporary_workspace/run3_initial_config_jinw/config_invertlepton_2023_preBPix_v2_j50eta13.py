# config_invertlepton_2023_preBPix_v2_j50eta13.py (2026-12-21): inverted config with the _j50eta13 workflows (AK4 pT > 50 for |eta| > 1.3).
# config_invertlepton_2023_preBPix_v2.py (2026-12-15)
# INVERTED-LEPTON (application) region, v2: config_semilep_evaluateMC_2023_preBPix_v2_blinded.py (Jin's v2: 2024-trained
# BDTs, 2024 tagger SFs, corrected DeepMET without replace_met) minus the blinding, with the fake-lepton wiring of Jin's
# config_semilep_evaluateMC_addscaleweight_invertlepton_2024.py: workflow_invertlepton_2023_preBPix_v2_j50eta13.py (loose-not-tight
# leptons), weights x FR/(1-FR) of the leading inverted lepton (our 2023 FR, params/fakelepton_weights_noiso_3j_2023.yaml),
# variations = fake weights only (kin, contamination), no shape variations; data in ALL categories (= the nonprompt template).
#
# header of the v2 blinded main config (its blinding is REMOVED here):
# config_semilep_evaluateMC_2023_preBPix_v2_blinded.py  (2026-12-15)
#
# BLINDED copy of Jin's v2 config_semilep_evaluateMC_2023_preBPix.py (lxplus, fetched into jinw_v2_20261215/; the local
# config_semilep_evaluateMC_2023_preBPix.py is Jin's v1 and stays untouched). Changes:
#   - data never enters baseline / resolved_e / resolved_mu / boosted_e / boosted_mu (blinding_cuts_2023.mc_only_cut)
#   - params_2023_latest_overrides.yaml loaded last (newest EGM electron HLT SF, as the v1 blinded config)
#   - deepmet_corrections_v2 (Jin's v2 module, local name) registered for pickling; workflow = local copy of
#     workflow_evaluate_2023_preBPix_v2_j50eta13.py (only its DeepMET import renamed)
#   - dataset subset tag v2_main (datasets/subsets/skimmed_2023_preBPix_v2_main.json)
# Fake rates, DeepMET corrections (xy + recoil maps) and datasets: as v1 (user, 2026-12-15).
#
# original header:
# config_semilep_evaluateMC_2023_preBPix.py
#
# 2023 preBPix (Run2023C, Run3Summer23 MC, NanoAODv12, 17.96 fb-1) analysis config, from
# config_semilep_evaluateMC_addscaleweight_2024.py. Self-contained (NOT shared with postBPix:
# config_semilep_evaluateMC_2023_postBPix.py is a separate copy with the period-specific settings).
#
#   input       skimmed NanoAOD, datasets/skimmed_dataset_definition_hadd_2023.json (pre-skim
#               sum_genweights in the metadata -> every file of a dataset must be processed)
#   workflow    workflow_evaluate_2023_preBPix_v2_j50eta13.py (this era only; incl. the 2024 tagger SFs)
#   DeepMET     as 2024: DeepMETResolutionTuneCorr = xy offset (data, MC) + MC hadronic-recoil quantile mapping
#               (deepmet_corrections.corrected_deepmet with recoil_json; replaces the 2024 MC smearing), maps
#               output_METcorr_2023_preBPix/deepmet_xy, output_METcorr_recoil_2023_preBPix/deepmet_recoil_v2.
#               Used, as in 2024, by the preselection MET cut (vbs_semileptonic_corrmet_presel) and the *_corr
#               histograms; DeepMETResolutionTune itself is never modified.
#   tagger SFs  QvG, WvsQCD, tau21: the 2024 ones with their 2024 uncertainties (tagger_sfs_2024.py),
#               applied as in 2024 / v10 (sf_qvg, sf_tau21 event weights; sf_wvsqcd via extra_weight)
#   b-tag       fixed-WP PNet (L for the b-veto, T for the TTCR), BTV method 1a (btag_fixedwp_2023.py),
#               MC efficiencies params/btag_eff_2023_preBPix.json from config_btag_eff_2023_preBPix.py
#               (+ _stitch) and derive_btag_eff_2024.py; not applied until that file exists
#   BDTs        params/classifiers_2023_v2.yaml: the 2024-trained bdt_24lumi_woforwardqvg (as 2024;
#               DeepMETResolutionTuneCorr inputs). 2D (WW-vs-WZ) BDT histograms switched off.
#   PDF         the 100 Hessian eigenvectors + alpha_S (LHEPdfWeightEigen), on the 1D BDT histograms
#               only; the other histograms have neither the PDF nor the JES/JER variations (as 2024)
#   W+jets      0J + pT(lnu)-binned 1J/2J here; 1J/2J at gen pT(W) < 40 GeV in the _stitch config
#   DY          MLL-10to50 + MLL-50 0J/1J/2J (no PTLL-binned DY in 2023, no DY stitching)
#
# Requires PocketCoffea branch update-upstream-2024 (PYTHONPATH=/afs/cern.ch/work/j/jinw/public/PocketCoffea_update).
import os, json, cloudpickle
from pocket_coffea.utils.configurator import Configurator
from pocket_coffea.lib.cut_functions import get_nPVgood, goldenJson, eventFlags, get_JetVetoMap
from pocket_coffea.parameters.cuts import passthrough
from pocket_coffea.parameters.histograms import HistConf, Axis
from pocket_coffea.lib.weights.common import common_weights
from pocket_coffea.lib.weights.common.weights_run3 import SF_ele_trigger
from pocket_coffea.parameters import defaults
import pocket_coffea.lib.jets as _pc_jets
if not hasattr(_pc_jets, "get_jersmear_SFunc"):
    raise RuntimeError(
        "This PocketCoffea cannot evaluate the 2023 JER uncertainties (new SF format): "
        "use PYTHONPATH=/afs/cern.ch/work/j/jinw/public/PocketCoffea_update"
    )

import workflow_evaluate_2023_preBPix_v2_j50eta13, workflow_invertlepton_2023_preBPix_v2_j50eta13, deepmet_corrections, deepmet_corrections_v2, custom_cut_functions, custom_cut_functions_2024
import blinding_cuts_2023
import lhe_weights, btag_fixedwp_2024, btag_fixedwp_2023, tagger_sfs_2024
from workflow_invertlepton_2023_preBPix_v2_j50eta13 import VBSSemileptonicProcessor
from lhe_weights import LHEScaleWeightWrapper, LHEPdfWeightWrapper, LHEPdfWeightEigenWrapper
from btag_fixedwp_2023 import BTagFixedWPWeight2023PreBPix as BTagFixedWPWeight
from tagger_sfs_2024 import QvGSFWeight, Tau21SFWeight, _WVSQCD_SYST_KEYS, _QVG_VARIATIONS
from custom_cut_functions_2024 import (
    trigger_pd_overlap_cut,
    vbs_semileptonic_corrmet_presel,
    vbs_semileptonic_w_pt_corrmet_stitch_presel,
)
from custom_cut_functions import (
    nLepton_skim_cut,
    nJet_skim_cut,
    whad_window_cut_bveto_e,
    msd_window_cut_bveto_e,
    whad_windowinvert_cut_bveto_e,
    msd_windowinvert_cut_bveto_e,
    whad_window_cut_baccept_e,
    msd_window_cut_baccept_e,
    whad_window_cut_bveto_mu,
    msd_window_cut_bveto_mu,
    whad_windowinvert_cut_bveto_mu,
    msd_windowinvert_cut_bveto_mu,
    whad_window_cut_baccept_mu,
    msd_window_cut_baccept_mu,
)

# every local module the processor uses must be pickled BY VALUE (the dask workers cannot import run3/)
for _mod in (workflow_evaluate_2023_preBPix_v2_j50eta13, workflow_invertlepton_2023_preBPix_v2_j50eta13, deepmet_corrections, deepmet_corrections_v2, blinding_cuts_2023, custom_cut_functions,
             custom_cut_functions_2024, lhe_weights, btag_fixedwp_2024, btag_fixedwp_2023, tagger_sfs_2024):
    cloudpickle.register_pickle_by_value(_mod)

localdir = os.path.dirname(os.path.abspath(__file__))

########################################################################
# Period
########################################################################
YEAR = "2023_preBPix"
DATA_ERA = "C"

########################################################################
# DeepMET corrections (see header)
########################################################################
RECOIL_MAP = "nominal"          # or a variation of derive_deepmet_recoil.py: bkgUp, bkgDown, pchip, dgauss, qtonly
DEEPMET_CORRECTIONS = {YEAR: {
    "xy_json": f"{localdir}/output_METcorr_{YEAR}/deepmet_xy/deepmet_xy_corrections_{YEAR}.json",
    "recoil_json": f"{localdir}/output_METcorr_recoil_{YEAR}/deepmet_recoil_v2/deepmet_recoil_{RECOIL_MAP}_{YEAR}.json",
}}
for _f in ("xy_json", "recoil_json"):
    if not os.path.exists(DEEPMET_CORRECTIONS[YEAR][_f]):
        raise FileNotFoundError(f"DeepMET correction file missing: {DEEPMET_CORRECTIONS[YEAR][_f]}")
WORKFLOW_OPTIONS = {"deepmet_corrections": DEEPMET_CORRECTIONS}

default_parameters = defaults.get_default_parameters()
defaults.register_configuration_dir("config_dir", localdir + "/params")
parameters = defaults.merge_parameters_from_files(
    default_parameters,
    f"{localdir}/params/object_preselection_run3_invertlepton_2023.yaml",
    f"{localdir}/params/triggers.yaml",
    f"{localdir}/params/plotting.yaml",
    f"{localdir}/params/jets_calibration.yaml",
    f"{localdir}/params/jets_calibration_fullvar.yaml",
    f"{localdir}/params/classifiers_2023_v2.yaml",
    # Last: 2023 lepton SF paths (lumi, golden JSON, pileup, JERC, b-tag WPs: PocketCoffea defaults)
    f"{localdir}/params/params_2023.yaml",
    # newest CVMFS tags where Jin's params pin older ones (electron HLT SF EGM 2026-12-01)
    f"{localdir}/params/params_2023_latest_overrides.yaml",
    f"{localdir}/params/fakelepton_weights_noiso_3j_2023.yaml",
    f"{localdir}/params/params_2023_invertlepton.yaml",
    update=True,
)

import numpy as np
from pocket_coffea.lib.weights import WeightWrapper, WeightData, WeightDataMultiVariation
from coffea.lookup_tools import extractor


fake_muon_weights = {}
fake_electron_weights = {}
for y in [YEAR]:   # only our 2023 FR block
    ext = extractor()
    ext.add_weight_sets([
        f"muonFakeWeight {parameters.fakeleptonweights[y]['Muon']['nominal'][0]} {parameters.fakeleptonweights[y]['Muon']['file'][0]}",
        f"muonFakeWeight_kin_up {parameters.fakeleptonweights[y]['Muon']['kin_up'][0]} {parameters.fakeleptonweights[y]['Muon']['file_kin_up'][0]}",
        f"muonFakeWeight_kin_down {parameters.fakeleptonweights[y]['Muon']['kin_down'][0]} {parameters.fakeleptonweights[y]['Muon']['file_kin_down'][0]}",
        f"muonFakeWeight_contamination_up {parameters.fakeleptonweights[y]['Muon']['contamination_up'][0]} {parameters.fakeleptonweights[y]['Muon']['file_contamination_up'][0]}",
        f"muonFakeWeight_contamination_down {parameters.fakeleptonweights[y]['Muon']['contamination_down'][0]} {parameters.fakeleptonweights[y]['Muon']['file_contamination_down'][0]}",
        f"electronFakeWeight {parameters.fakeleptonweights[y]['Electron']['nominal'][0]} {parameters.fakeleptonweights[y]['Electron']['file'][0]}",
        f"electronFakeWeight_kin_up {parameters.fakeleptonweights[y]['Electron']['kin_up'][0]} {parameters.fakeleptonweights[y]['Electron']['file_kin_up'][0]}",
        f"electronFakeWeight_kin_down {parameters.fakeleptonweights[y]['Electron']['kin_down'][0]} {parameters.fakeleptonweights[y]['Electron']['file_kin_down'][0]}",
        f"electronFakeWeight_contamination_up {parameters.fakeleptonweights[y]['Electron']['contamination_up'][0]} {parameters.fakeleptonweights[y]['Electron']['file_contamination_up'][0]}",
        f"electronFakeWeight_contamination_down {parameters.fakeleptonweights[y]['Electron']['contamination_down'][0]} {parameters.fakeleptonweights[y]['Electron']['file_contamination_down'][0]}",
        ])
    ext.finalize()
    ev = ext.make_evaluator()
    fake_muon_weights[y] = {
        "nominal": ev[f"muonFakeWeight"],
        "kin_up": ev[f"muonFakeWeight_kin_up"],
        "kin_down": ev[f"muonFakeWeight_kin_down"],
        "contamination_up": ev[f"muonFakeWeight_contamination_up"],
        "contamination_down": ev[f"muonFakeWeight_contamination_down"],

    }
    fake_electron_weights[y] = {
        "nominal": ev[f"electronFakeWeight"],
        "kin_up": ev[f"electronFakeWeight_kin_up"],
        "kin_down": ev[f"electronFakeWeight_kin_down"],
        "contamination_up": ev[f"electronFakeWeight_contamination_up"],
        "contamination_down": ev[f"electronFakeWeight_contamination_down"],
    }

import awkward as ak
from pocket_coffea.lib.weights import WeightWrapper

class MuonGoodLeadWeight(WeightWrapper):
    name = "muon_inverttight_to_fake"
    has_variations = True
    isMC_only = False
    def __init__(self, parameters, metadata):
        super().__init__(parameters, metadata)
        self._variations = ["kin", "contamination"]
    def compute(self, events, size, shape_variation):
        year = events.metadata["year"]
        mu = events.MuonGoodLead
        has_mu = ~ak.is_none(mu)
        # IMPORTANT: X=pt, Y=eta
        pt  = ak.where(has_mu, mu.pt, 0.0)
        eta = ak.where(has_mu, mu.eta, 0.0)
        pt  = ak.where(has_mu, np.clip(pt, 26.0, 100.0), pt)
        eta = ak.where(has_mu, np.clip(eta, -2.4, 2.4), eta)
        nominal = fake_muon_weights[year]["nominal"](pt, eta)
        nominal = ak.where(has_mu, nominal, 1.0)
        kin_up      = fake_muon_weights[year]["kin_up"](pt, eta)
        kin_up      = ak.where(has_mu, kin_up, 1.0)
        kin_up = ak.fill_none(kin_up,1.0)
        kin_down    = fake_muon_weights[year]["kin_down"](pt, eta)
        kin_down    = ak.where(has_mu, kin_down, 1.0)
        kin_down = ak.fill_none(kin_down,1.0)
        contamination_up      = fake_muon_weights[year]["contamination_up"](pt, eta)
        contamination_up      = ak.where(has_mu, contamination_up, 1.0)
        contamination_up = ak.fill_none(contamination_up,1.0)
        contamination_down    = fake_muon_weights[year]["contamination_down"](pt, eta)
        contamination_down    = ak.where(has_mu, contamination_down, 1.0)
        contamination_down = ak.fill_none(contamination_down,1.0)

        if shape_variation == "nominal":
            return WeightDataMultiVariation(
                name=self.name,
                nominal=nominal,
                variations=["kin", "contamination"],
                up=[kin_up,
                    contamination_up],
                down=[kin_down,
                    contamination_down],
            )
        else:
            return WeightData(name=self.name, nominal=nominal)

class ElectronGoodLeadWeight(WeightWrapper):
    name = "electron_inverttight_to_fake"
    has_variations = True
    isMC_only = False
    def __init__(self, parameters, metadata):
        super().__init__(parameters, metadata)
        self._variations = ["kin", "contamination"]
    def compute(self, events, size, shape_variation):
        year = events.metadata["year"]
        ele = events.ElectronGoodLead
        has_ele = ~ak.is_none(ele)
        # IMPORTANT: X=pt, Y=eta
        pt  = ak.where(has_ele, ele.pt, 0.0)
        eta = ak.where(has_ele, ele.eta, 0.0)
        pt  = ak.where(has_ele, np.clip(pt, 35.0, 100.0), pt)
        eta = ak.where(has_ele, np.clip(eta, -2.4, 2.4), eta)
        nominal = fake_electron_weights[year]["nominal"](pt, eta)
        nominal = ak.where(has_ele, nominal, 1.0)
        kin_up      = fake_electron_weights[year]["kin_up"](pt, eta)
        kin_up      = ak.where(has_ele, kin_up, 1.0)
        kin_up = ak.fill_none(kin_up,1.0)
        kin_down    = fake_electron_weights[year]["kin_down"](pt, eta)
        kin_down    = ak.where(has_ele, kin_down, 1.0)
        kin_down = ak.fill_none(kin_down,1.0)
        contamination_up      = fake_electron_weights[year]["contamination_up"](pt, eta)
        contamination_up      = ak.where(has_ele, contamination_up, 1.0)
        contamination_up = ak.fill_none(contamination_up,1.0)
        contamination_down    = fake_electron_weights[year]["contamination_down"](pt, eta)
        contamination_down    = ak.where(has_ele, contamination_down, 1.0)
        contamination_down = ak.fill_none(contamination_down,1.0)

        if shape_variation == "nominal":
            return WeightDataMultiVariation(
                name=self.name,
                nominal=nominal,
                variations=["kin", "contamination"],
                up=[kin_up,
                    contamination_up],
                down=[kin_down,
                    contamination_down],
            )
        else:
            return WeightData(name=self.name, nominal=nominal)



########################################################################
# Samples (names as in the dataset JSONs' metadata "sample")
########################################################################
TAIL = "_TuneCP5_13p6TeV_amcatnloFXFX-pythia8"
DY_SAMPLES = [f"DYto2L-2Jets_MLL-10to50{TAIL}"] + [f"DYto2L-2Jets_MLL-50_{j}J{TAIL}" for j in (0, 1, 2)]
# W+jets: 0J + pT(lnu)-binned 1J/2J (pT > 40); the pT(lnu) < 40 part of 1J/2J is in the _stitch config
W_SAMPLES = [f"WtoLNu-2Jets_0J{TAIL}"] + [f"WtoLNu-2Jets_PTLNu-{pt}_{j}J{TAIL}" for j in (1, 2)
                                         for pt in ("40to100", "100to200", "200to400", "400to600", "600")]
W_LOWPT_SAMPLES = [f"WtoLNu-2Jets_{j}J{TAIL}" for j in (1, 2)]
TOP_SAMPLES = [
    "TTtoLNu2Q_TuneCP5_13p6TeV_powheg-pythia8",
    "TTto2L2Nu_TuneCP5_13p6TeV_powheg-pythia8",
    "TbarBQ_t-channel_4FS_TuneCP5_13p6TeV_powheg-madspin-pythia8",
    "TBbarQ_t-channel_4FS_TuneCP5_13p6TeV_powheg-madspin-pythia8",
    "TBbartoLplusNuBbar-s-channel-4FS_TuneCP5_13p6TeV_amcatnlo-pythia8",
    "TbarBtoLminusNuB-s-channel-4FS_TuneCP5_13p6TeV_amcatnlo-pythia8",
    # 2023 tW is split by decay (no DR_AtLeastOneLepton sample); no TBbarto2Q s-channel in 2023
    "TWminusto2L2Nu_TuneCP5_13p6TeV_powheg-pythia8",
    "TbarWplusto2L2Nu_TuneCP5_13p6TeV_powheg-pythia8",
    "TWminustoLNu2Q_TuneCP5_13p6TeV_powheg-pythia8",
    "TbarWplustoLNu2Q_TuneCP5_13p6TeV_powheg-pythia8",
]
OTHER_BKG_SAMPLES = [
    "ZZZ_TuneCP5_13p6TeV_amcatnlo-pythia8",
    "WWW_4F_TuneCP5_13p6TeV_amcatnlo-madspin-pythia8",
    "WWZ_4F_TuneCP5_13p6TeV_amcatnlo-pythia8",
    "WZZ_TuneCP5_13p6TeV_amcatnlo-pythia8",
    f"WGtoLNuG-1Jets{TAIL}",
    "VBFtoLNu_TuneCP5_13p6TeV_madgraph-pythia8",
]
# Private VV samples (EWK signal + QCD-VV background): 2023 production in gen_VBS/23preBPix, not in the skim yet
PRIVATE_VV_READY = False
VV_TYPES = ["ssWWunpolarized", "osWWunpolarized_Wptojj_Wmtolv", "osWWunpolarized_Wptolv_Wmtojj",
            "WZunpolarized_Wmtolv_Ztojj", "WZunpolarized_Wptolv_Ztojj"]
SIGNAL_SAMPLES = [f"{v}{TAIL}" for v in VV_TYPES]
QCDVV_SAMPLES = [f"{v}_QCD{TAIL}" for v in VV_TYPES]
DATA_SAMPLES = ["Muon0", "Muon1", "EGamma0", "EGamma1"]

MC_SAMPLES = DY_SAMPLES + W_SAMPLES + TOP_SAMPLES + OTHER_BKG_SAMPLES
if PRIVATE_VV_READY:
    MC_SAMPLES += SIGNAL_SAMPLES + QCDVV_SAMPLES
INCLUDE_DATA = True     # process DATA_SAMPLES together with the MC in this config

########################################################################
# Input: skimmed NanoAOD
########################################################################
SKIMMED_DATASETS_JSON = f"{localdir}/datasets/skimmed_dataset_definition_hadd_2023.json"


def _skimmed_dataset_json(samples, tag, data_samples=None):
    """Subset of the skimmed dataset definition with only `samples` of YEAR (data: DATA_ERA), written to
    datasets/subsets/skimmed_<YEAR>_<tag>.json. All files of each dataset are kept (the MC normalisation
    uses the pre-skim sum_genweights of the full dataset)."""
    data_samples = DATA_SAMPLES if data_samples is None else data_samples
    with open(SKIMMED_DATASETS_JSON) as f:
        content = json.load(f)
    out = {}
    for name, ds in content.items():
        md = ds["metadata"]
        if md["sample"] not in samples or md.get("year") != YEAR:
            continue
        if md["sample"] in data_samples and md.get("era") != DATA_ERA:
            continue
        out[name] = ds
    found = {ds["metadata"]["sample"] for ds in out.values()}
    missing = [s for s in samples if s not in found]
    if missing:
        raise ValueError(f"Samples not found for {YEAR} in {SKIMMED_DATASETS_JSON}: {missing}")
    os.makedirs(f"{localdir}/datasets/subsets", exist_ok=True)
    path = f"{localdir}/datasets/subsets/skimmed_{YEAR}_{tag}.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=4)
    return path


########################################################################
# Weights
########################################################################
#PDF_UNCERTAINTY = "combined"   # one "pdf" + "alpha_S" variation (LHEPdfWeight), as 2022 v10
PDF_UNCERTAINTY = "eigen"      # 100 eigenvectors + alpha_S; only on the 1D BDT histograms (BDT_1D_HISTS), as 2024
PDF_WEIGHTS = {"combined": ["LHEPdfWeight"], "eigen": ["LHEPdfWeightEigen"],
               "both": ["LHEPdfWeight", "LHEPdfWeightEigen"]}[PDF_UNCERTAINTY]

WEIGHTS = ["genWeight", "lumi", "XS", "pileup",
           "sf_mu_id", "sf_mu_iso", "sf_mu_trigger",
           "sf_ele_id", "sf_ele_reco", "sf_ele_trigger",
           "LHEScaleWeight", *PDF_WEIGHTS, "sf_partonshower_isr", "sf_partonshower_fsr",
           "sf_qvg", "sf_tau21"]
WEIGHT_VARIATIONS = ["pileup",
                     "sf_mu_id", "sf_mu_iso", "sf_mu_trigger",
                     "sf_ele_id", "sf_ele_reco", "sf_ele_trigger",
                     "LHEScaleWeight", *PDF_WEIGHTS, "sf_partonshower_isr", "sf_partonshower_fsr",
                     "sf_qvg", "sf_tau21"]

# Fixed-WP b-tag weight (L for the b-veto, T for the TTCR), BTV method 1a
BTAG_EFF_JSON = os.environ.get("BTAG_EFF_JSON", f"{localdir}/params/btag_eff_{YEAR}.json")  # env: tests only
APPLY_BTAG_FIXEDWP = os.path.exists(BTAG_EFF_JSON)
_btag_wp = parameters.btagging.working_point[YEAR]
BTagFixedWPWeight.eff_file = BTAG_EFF_JSON
BTagFixedWPWeight.tagger = str(_btag_wp["btagging_algorithm"])
if BTagFixedWPWeight.tagger != "btagPNetB":
    raise ValueError(f"b tagger {BTagFixedWPWeight.tagger}: btag_fixedwp_2023.py has the PNet SFs")
BTagFixedWPWeight.wp_L = float(_btag_wp["btagging_WP"][BTagFixedWPWeight.tagger]["L"])
BTagFixedWPWeight.wp_T = float(_btag_wp["btagging_WP"][BTagFixedWPWeight.tagger]["T"])
if APPLY_BTAG_FIXEDWP:
    WEIGHTS.append("sf_btag_fixedwp")
    WEIGHT_VARIATIONS.append("sf_btag_fixedwp")
else:
    print(f"WARNING: {BTAG_EFF_JSON} not found -- b-tag SFs NOT applied "
          f"(run config_btag_eff_{YEAR}.py + _stitch and derive_btag_eff_2024.py first)")
SHAPE_VARIATIONS = ["jet_calibration", "electron_scale_and_smearing", "muons_scale_and_resolution"]

# inverted region: + fake-lepton weights; only their variations; no shape variations (as Jin's 2024 inverted config)
FAKE_WEIGHTS = ["muon_inverttight_to_fake", "electron_inverttight_to_fake"]
WEIGHTS = WEIGHTS + FAKE_WEIGHTS
WEIGHT_VARIATIONS = list(FAKE_WEIGHTS)
SHAPE_VARIATIONS = []

SKIM = [
    get_nPVgood(1),
    eventFlags,
    goldenJson,
    nLepton_skim_cut,
    nJet_skim_cut,
    trigger_pd_overlap_cut,   # IsoMu24 / Ele30_WPTight_Gsf, Muon-EGamma overlap removed in data
    get_JetVetoMap(),
]

_RESOLVED_BINS = [0.0, 0.15, 0.3, 0.45, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0]
_BOOSTED_BINS = [0.0, 0.15, 0.3, 0.45, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 1.0]
_BOOSTED_WWvsWZ_BINS = [0.0, 0.075, 0.15, 0.25, 0.4, 0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 1.0]
_RESOLVED_WWvsWZ_BINS = [0.0, 0.35, 0.4, 0.425, 0.45, 0.5, 0.55, 0.575, 0.6, 0.625, 0.65, 1.0]


VARIABLES = {
    "nJets":      HistConf([Axis(coll="events", field="nJetGood", bins=12, start=0, stop=12, label="N(jets)")]),
    "nBJetTight":     HistConf([Axis(coll="events", field="nBJetTight", bins=8, start=0, stop=8, label="N(b jets PNet tight)")]),
    "nBJetLoose":    HistConf([Axis(coll="events", field="nBJetLoose", bins=8, start=0, stop=8, label="N(b jets PNet loose)")]),
    "nCentralJets": HistConf([Axis(coll="events", field="nCentralJetsGood", bins=12, start=0, stop=12, label="N(Central Jets)")]),
    "nFatJets": HistConf([Axis(coll="events", field="nFatJetGood", bins=4, start=0, stop=4, label="N(Fat Jets)")]),
    "nLeptonLoose":      HistConf([Axis(coll="events", field="nLeptonLoose", bins=4, start=0, stop=4, label="N(Lepton Loose)")]),
    "nFatJetCandidate": HistConf([Axis(coll="events", field="nFatJetCandidate", bins=4, start=0, stop=4, label="N(Candidate Fat Jets)")]),
    "nMuonGood":     HistConf([Axis(coll="events", field="nMuonGood", bins=6, start=0, stop=6, label="N(muon good)")]),
    "nElectronGood":      HistConf([Axis(coll="events", field="nElectronGood", bins=6, start=0, stop=6, label="N(electron good)")]),
    "nLeptonGood":    HistConf([Axis(coll="events", field="nLeptonGood", bins=6, start=0, stop=6, label="N(lepton good)")]),

    'npvs':   HistConf([Axis(coll="PV", field="npvs", bins=20, start=0, stop=100, label="nPV")]),
    'npvsGood':   HistConf([Axis(coll="PV", field="npvsGood", bins=20, start=0, stop=100, label=r"$nPV_{good}$")]),
    # NanoAODv12: the PF MET collection is called MET
    "met":        HistConf([Axis(coll="MET", field="pt", bins=50, start=0, stop=250, label=r"PF $p_T^{miss}$ [GeV]")]),
    "met_phi":    HistConf([Axis(coll="MET", field="phi", bins=50, start=-4, stop=4, label=r"PF $\phi^{miss}$")]),
    "puppimet_phi":    HistConf([Axis(coll="PuppiMET", field="phi", bins=50, start=-4, stop=4, label=r"$\phi^{miss}$ [GeV]")]),
    "puppimet":        HistConf([Axis(coll="PuppiMET", field="pt", bins=50, start=0, stop=250, label=r"$p_T^{miss}$ [GeV]")]),
    "deepmet_resolution_tune_phi":    HistConf([Axis(coll="DeepMETResolutionTune", field="phi", bins=50, start=-4, stop=4, label=r"deep $ \phi^{miss}$ resolution tune [GeV]")]),
    "deepmet_resolution_tune":        HistConf([Axis(coll="DeepMETResolutionTune", field="pt", bins=50, start=0, stop=250, label=r"deep $p_T^{miss}$ resolution tune [GeV]")]),
    "deepmet_response_tune_phi":    HistConf([Axis(coll="DeepMETResponseTune", field="phi", bins=50, start=-4, stop=4, label=r"deep $ \phi^{miss}$ response tune [GeV]")]),
    "deepmet_response_tune":        HistConf([Axis(coll="DeepMETResponseTune", field="pt", bins=50, start=0, stop=250, label=r"deep $p_T^{miss}$ response tune [GeV]")]),
    # DeepMET resolution tune after xy offset + MC recoil calibration (2024: + MC smearing)
    "deepmet_resolution_tune_corr":     HistConf([Axis(coll="DeepMETResolutionTuneCorr", field="pt", bins=50, start=0, stop=250, label=r"DeepMET res. tune corr. $p_T^{miss}$ [GeV]")]),
    "deepmet_resolution_tune_corr_phi": HistConf([Axis(coll="DeepMETResolutionTuneCorr", field="phi", bins=32, start=-3.2, stop=3.2, label=r"DeepMET res. tune corr. $\phi^{miss}$")]),
    "mt_w_lep_deepresolution_corr": HistConf([Axis(coll="events", field="mt_w_leptonic_deepMET_resolutiontune_corr", bins=40, start=0, stop=200, label=r"$m_T(W_{lep})$ (DeepMET res. tune corr.) [GeV]")]),
    "mt_w_lep":   HistConf([Axis(coll="events", field="mt_w_leptonic", bins=30, start=0, stop=200, label=r"$m_T(W_{lep})$ [GeV]")]),
    "mt_w_lep_deepresolution": HistConf([Axis(coll="events", field="mt_w_leptonic_deepMET_resolutiontune", bins=30, start=0, stop=200, label=r"$m_T(W_{lep})$ (deep MET resolution tune) [GeV]")]),
    "mt_w_lep_deepresponse": HistConf([Axis(coll="events", field="mt_w_leptonic_deepMET_responsetune", bins=30, start=0, stop=200, label=r"$m_T(W_{lep})$ (deep MET response tune) [GeV]")]),
    "neutrino_pz":  HistConf([Axis(coll="events", field="neutrino_pz", bins=50, start=0, stop=250, label=r"$p_z^{\nu}$ [GeV]")]),
    "neutrino_eta":  HistConf([Axis(coll="events", field="neutrino_eta", bins=32, start=-4.0, stop=4.0, label=r"$\eta^{\nu}$ [GeV]")]),

    "mjj_vbs":    HistConf([Axis(coll="vbsjets", field="mass", bins=50, start=0, stop=4000, label=r"$M_{jj}^{VBS}$ [GeV]")]),
    "deta_vbs":   HistConf([Axis(coll="vbsjets", field="delta_eta", bins=36, start=0, stop=9.0, label=r"$|\Delta\eta_{jj}^{VBS}|$")]),

    # jet id recomputed by jet_selection (jetId_corrected), as in 2024
    "jet_id":   HistConf([Axis(coll="JetGood", field="jetId_corrected", bins=10, start=0, stop=10, label="Jet id")]),
    "jet_rel_iso":  HistConf([Axis(coll="LeptonGood", field="jetRelIso", bins=50, start=0, stop=2, label="Jet iso in lep")]),
    "dxy_mu":   HistConf([Axis(coll="LeptonGood", field="dxy", bins=50, start=0, stop=0.5, label="dxy mu")]),
    "dxy_ele":  HistConf([Axis(coll="LeptonGood", field="dxy", bins=50, start=0, stop=0.2, label="dxy ele")]),
    "dz_mu":    HistConf([Axis(coll="LeptonGood", field="dz", bins=50, start=0, stop=1, label="dz mu")]),
    "dz_ele":   HistConf([Axis(coll="LeptonGood", field="dz", bins=50, start=0, stop=0.5, label="dz ele")]),

    "m_jj_w":     HistConf([Axis(coll="w_had_jets", field="mass", bins=80, start=0, stop=150, label=r"$M_{jj}^{W\,had}$ [GeV]")]),
    "pt_jj_w":     HistConf([Axis(coll="w_had_jets", field="pt", bins=40, start=0, stop=210, label=r"$p_T(jj^{W\,had})$ [GeV]")]),
    "dR_w_had":   HistConf([Axis(coll="w_had_jets", field="dR", bins=40, start=0.0, stop=4.0, label=r"$\Delta R(jj)^{W\,had}$")]),
    "eta_w_had1":   HistConf([Axis(coll="w_had_jet1", field="eta", bins=48, start=-4.0, stop=4.0, label=r"$\eta(j1_{W\,had})$")]),
    "eta_w_had2":   HistConf([Axis(coll="w_had_jet2", field="eta", bins=48, start=-4.0, stop=4.0, label=r"$\eta(j2_{W\,had})$")]),
    "pt_w_had1":   HistConf([Axis(coll="w_had_jet1", field="pt", bins=60, start=0.0, stop=300.0, label=r"$p_T(j1_{W\,had})$ [GeV]")]),
    "pt_w_had2":   HistConf([Axis(coll="w_had_jet2", field="pt", bins=60, start=0.0, stop=300.0, label=r"$p_T(j2_{W\,had})$ [GeV]")]),
    "phi_w_had1":   HistConf([Axis(coll="w_had_jet1", field="phi", bins=48, start=-4.0, stop=4.0, label=r"$\phi(j1_{W\,had})$")]),
    "phi_w_had2":   HistConf([Axis(coll="w_had_jet2", field="phi", bins=48, start=-4.0, stop=4.0, label=r"$\phi(j2_{W\,had})$")]),
    "pt_tag1":    HistConf([Axis(coll="jet1", field="pt", bins=60, start=0, stop=300, label=r"$p_T(j_1)$ [GeV]")]),
    "pt_tag2":    HistConf([Axis(coll="jet2", field="pt", bins=60, start=0, stop=300, label=r"$p_T(j_2)$ [GeV]")]),
    "eta_tag1":   HistConf([Axis(coll="jet1", field="eta", bins=48, start=-4.8, stop=4.8, label=r"$\eta(j_1)$")]),
    "eta_tag2":   HistConf([Axis(coll="jet2", field="eta", bins=48, start=-4.8, stop=4.8, label=r"$\eta(j_2)$")]),
    "phi_tag1":   HistConf([Axis(coll="jet1", field="phi", bins=48, start=-4., stop=4., label=r"$\phi(j_1)$")]),
    "phi_tag2":   HistConf([Axis(coll="jet2", field="phi", bins=48, start=-4., stop=4., label=r"$\phi(j_2)$")]),
    "eta_lead_lep":   HistConf([Axis(coll="lead_lep", field="eta", bins=32, start=-4.0, stop=4.0, label=r"$\eta^{lead\ lep}$ ")]),
    "pt_lead_lep":   HistConf([Axis(coll="lead_lep", field="pt", bins=40, start=0.0, stop=300.0, label=r"$p_T^{lead\ lep}$ [GeV]")]),
    "phi_lead_lep":   HistConf([Axis(coll="lead_lep", field="phi", bins=32, start=-4.0, stop=4.0, label=r"$\phi^{lead\ lep}$ ")]),
    "wleptonic_eta":    HistConf([Axis(coll="events", field="wleptonic_eta", bins=48, start=-2.4, stop=2.4,   label=r"$\eta(W_{lep})$")]),
    "wleptonic_pt":    HistConf([Axis(coll="events", field="wleptonic_pt", bins=40, start=0.0, stop=300.0,   label=r"$p_T(W_{lep})$")]),
    "wleptonic_phi":    HistConf([Axis(coll="events", field="wleptonic_phi", bins=32, start=-4.0, stop=4.0,   label=r"$\phi(W_{lep})$")]),
    "fj_pt":    HistConf([Axis(coll="candidate_boost1", field="pt",  bins=60, start=150, stop=1000, label=r"$p_T(J^{W})$ [GeV]")]),
    "fj_eta":   HistConf([Axis(coll="candidate_boost1", field="eta", bins=48, start=-2.4, stop=2.4,   label=r"$\eta(J^{W})$")]),
    "fj_msd":   HistConf([Axis(coll="candidate_boost1", field="msoftdrop", bins=40, start=0,   stop=200,   label=r"$m_{SD}(J^{W})$ [GeV]")]),
    "fj_t21":   HistConf([Axis(coll="candidate_boost1", field="tau21", bins=32, start=0, stop=1.1,   label=r"$\tau_{21}$")]),
    "fj_XqqVsQCD":   HistConf([Axis(coll="candidate_boost1", field="particleNet_XqqVsQCD", bins=40, start=0, stop=1,   label=r"J^{W} XqqVsQCD")]),
    "fj_WvsQCD_nocal":   HistConf([Axis(coll="candidate_boost1", field="particleNetWithMass_WvsQCD", bins=40, start=0, stop=1,   label=r"J^{W} WvsQCD")]),
    "fj_ZvsQCD_nocal":   HistConf([Axis(coll="candidate_boost1", field="particleNetWithMass_ZvsQCD", bins=40, start=0, stop=1,   label=r"J^{W} ZvsQCD")]),
    "z_lep":   HistConf([Axis(coll="events", field="z_lep", bins=40, start=-1.0, stop=1.0, label=r"$Zepp. lepton$")]),
    "z_fat":      HistConf([Axis(coll="events", field="z_fat", bins=40, start=-1.0, stop=1.0, label=r"$Zepp. boosted jet$")]),
    "centrality_resolved":  HistConf([Axis(coll="events", field="centrality_resolved", bins=40, start=-5.0, stop=5.0, label=r"$Centrality_{resolved}$")]),
    "centrality_boosted":   HistConf([Axis(coll="events", field="centrality_boosted", bins=40, start=-5.0, stop=5.0, label=r"$Centrality_{boosted}$")]),
    "w_had_jet1_resolved_PNetQvG": HistConf([Axis(coll="w_had_jet1", field="btagPNetQvG", bins=40, start=0, stop=1.0, label=r"$ParticleNetQvG(W^{had.} j_1)$")]),
    "w_had_jet2_resolved_PNetQvG": HistConf([Axis(coll="w_had_jet2", field="btagPNetQvG", bins=40, start=0, stop=1.0, label=r"$ParticleNetQvG(W^{had.} j_2)$")]),
    "w_had_jet1_resolved_DeepFlavQG": HistConf([Axis(coll="w_had_jet1", field="btagDeepFlavQG", bins=40, start=0, stop=1.0, label=r"$DeepJetGvQ(W^{had.} j_1)$")]),
    "w_had_jet2_resolved_DeepFlavQG": HistConf([Axis(coll="w_had_jet2", field="btagDeepFlavQG", bins=40, start=0, stop=1.0, label=r"$DeepJetGvQ(W^{had.} j_2)$")]),
    "pt_vbsjet1":    HistConf([Axis(coll="vbsjet1", field="pt", bins=60, start=0, stop=300, label=r"$p_T(j_1)^{VBS}$ [GeV]")]),
    "pt_vbsjet2":    HistConf([Axis(coll="vbsjet2", field="pt", bins=60, start=0, stop=300, label=r"$p_T(j_2)^{VBS}$ [GeV]")]),
    "eta_vbsjet1":   HistConf([Axis(coll="vbsjet1", field="eta", bins=48, start=-4.8, stop=4.8, label=r"$\eta(j_1)^{VBS}$")]),
    "eta_vbsjet2":   HistConf([Axis(coll="vbsjet2", field="eta", bins=48, start=-4.8, stop=4.8, label=r"$\eta(j_2)^{VBS}$")]),
    "phi_vbsjet1":   HistConf([Axis(coll="vbsjet1", field="phi", bins=48, start=-4., stop=4., label=r"$\phi(j_1)^{VBS}$")]),
    "phi_vbsjet2":   HistConf([Axis(coll="vbsjet2", field="phi", bins=48, start=-4., stop=4., label=r"$\phi(j_2)^{VBS}$")]),
    "PNetQvG_vbsjet1":  HistConf([Axis(coll="vbsjet1", field="btagPNetQvG", bins=50, start=0, stop=1, label=r"$ParticleNetQvG(j_1)^{VBS}$")]),
    "PNetQvG_vbsjet2":  HistConf([Axis(coll="vbsjet2", field="btagPNetQvG", bins=50, start=0, stop=1, label=r"$ParticleNetQvG(j_2)^{VBS}$")]),
    "DeepFlavQG_vbsjet1":  HistConf([Axis(coll="vbsjet1", field="btagDeepFlavQG", bins=50, start=0, stop=1, label=r"$DeepJetGvQ(j_1)^{VBS}$")]),
    "DeepFlavQG_vbsjet2":  HistConf([Axis(coll="vbsjet2", field="btagDeepFlavQG", bins=50, start=0, stop=1, label=r"$DeepJetGvQ(j_2)^{VBS}$")]),
    "bjet_pt":    HistConf([Axis(coll="BJetLoose", field="pt", bins=60, start=0, stop=300, label=r"$p_T(b loose)$ [GeV]")]),
    "bjet_eta":   HistConf([Axis(coll="BJetLoose", field="eta", bins=48, start=-4.8, stop=4.8, label=r"$\eta(b loose)$")]),
    "bjet_phi":   HistConf([Axis(coll="BJetLoose", field="phi", bins=48, start=-4., stop=4., label=r"$\phi(b loose)$")]),

    # BDTs: params/classifiers_2023_v2.yaml (2024-trained bdt_24lumi_woforwardqvg)
    # 2D (WW-vs-WZ) BDT histograms switched off for now (as 2024)
#   "bdt_boosted_mu_2D":       HistConf([
#       Axis(coll="events", field="bdt_boosted_mu", bins=_BOOSTED_BINS, label="BDT mu boosted"),
#       Axis(coll="events", field="bdt_boosted_WW_WZ", bins=_BOOSTED_WWvsWZ_BINS, label="BDT boosted WW vs WZ")],
#       extra_weight="sf_wvsqcd_nominal"),
#   "bdt_resolved_mu_2D":       HistConf([
#       Axis(coll="events", field="bdt_resolved_mu", bins=_RESOLVED_BINS, label="BDT mu resolved (WW)"),
#       Axis(coll="events", field="bdt_resolved_WW_WZ", bins=_RESOLVED_WWvsWZ_BINS, label="BDT resolved WW vs WZ")]),
#   "bdt_boosted_e_2D":       HistConf([
#       Axis(coll="events", field="bdt_boosted_e", bins=_BOOSTED_BINS, label="BDT e boosted (WW)"),
#       Axis(coll="events", field="bdt_boosted_WW_WZ", bins=_BOOSTED_WWvsWZ_BINS, label="BDT boosted WW vs WZ")],
#       extra_weight="sf_wvsqcd_nominal"),
#   "bdt_resolved_e_2D":       HistConf([
#       Axis(coll="events", field="bdt_resolved_e", bins=_RESOLVED_BINS, label="BDT e resolved (WW)"),
#       Axis(coll="events", field="bdt_resolved_WW_WZ", bins=_RESOLVED_WWvsWZ_BINS, label="BDT resolved WW vs WZ")]),
    "bdt_boosted_mu":       HistConf([Axis(coll="events", field="bdt_boosted_mu", bins=_BOOSTED_BINS, label="BDT mu boosted")],       extra_weight="sf_wvsqcd_nominal"),
    "bdt_resolved_mu":       HistConf([Axis(coll="events", field="bdt_resolved_mu", bins=_RESOLVED_BINS, label="BDT mu resolved")]),
    "bdt_boosted_e":       HistConf([Axis(coll="events", field="bdt_boosted_e", bins=_BOOSTED_BINS, label="BDT e boosted")],         extra_weight="sf_wvsqcd_nominal"),
    "bdt_resolved_e":       HistConf([Axis(coll="events", field="bdt_resolved_e", bins=_RESOLVED_BINS, label="BDT e resolved")]),
    # ── WvsQCD systematic variations for boosted WW BDT histograms ────────
#   **{f"bdt_boosted_mu_2D_{k}": HistConf(
#       [
#           Axis(coll="events", field="bdt_boosted_mu", bins=_BOOSTED_BINS, label="BDT mu boosted"),
#           Axis(coll="events", field="bdt_boosted_WW_WZ", bins=_BOOSTED_WWvsWZ_BINS, label="BDT boosted WW vs WZ")
#       ],
#       extra_weight=f"sf_wvsqcd_{k}", variations=False)
#      for k in _WVSQCD_SYST_KEYS if k != "nominal"},
#   **{f"bdt_boosted_e_2D_{k}": HistConf(
#       [
#           Axis(coll="events", field="bdt_boosted_e", bins=_BOOSTED_BINS, label="BDT e boosted"),
#           Axis(coll="events", field="bdt_boosted_WW_WZ", bins=_BOOSTED_WWvsWZ_BINS, label="BDT boosted WW vs WZ")
#       ],
#       extra_weight=f"sf_wvsqcd_{k}", variations=False)
#      for k in _WVSQCD_SYST_KEYS if k != "nominal"},
    **{f"bdt_boosted_mu_{k}": HistConf(
        [
            Axis(coll="events", field="bdt_boosted_mu", bins=_BOOSTED_BINS, label="BDT mu boosted")
        ],
        extra_weight=f"sf_wvsqcd_{k}", variations=False)
       for k in _WVSQCD_SYST_KEYS if k != "nominal"},
    **{f"bdt_boosted_e_{k}": HistConf(
        [
            Axis(coll="events", field="bdt_boosted_e", bins=_BOOSTED_BINS, label="BDT e boosted")
        ],
        extra_weight=f"sf_wvsqcd_{k}", variations=False)
       for k in _WVSQCD_SYST_KEYS if k != "nominal"},

    "fj_WvsQCD":   HistConf([Axis(coll="candidate_boost1", field="particleNetWithMass_WvsQCD", bins=40, start=0, stop=1,   label=r"J^{W} WvsQCD")], extra_weight=f"sf_wvsqcd_nominal", variations=False),
    "fj_ZvsQCD":   HistConf([Axis(coll="candidate_boost1", field="particleNetWithMass_ZvsQCD", bins=40, start=0, stop=1,   label=r"J^{W} ZvsQCD")], extra_weight=f"sf_wvsqcd_nominal", variations=False),
    **{f"fj_WvsQCD_{k}": HistConf(
        [
            Axis(coll="candidate_boost1", field="particleNetWithMass_WvsQCD", bins=40, start=0, stop=1, label=r"J^{W} WvsQCD")
        ],
        extra_weight=f"sf_wvsqcd_{k}", variations=False)
       for k in _WVSQCD_SYST_KEYS if k != "nominal"},
    **{f"fj_ZvsQCD_{k}": HistConf(
        [
            Axis(coll="candidate_boost1", field="particleNetWithMass_ZvsQCD", bins=40, start=0, stop=1, label=r"J^{W} ZvsQCD")
        ],
        extra_weight=f"sf_wvsqcd_{k}", variations=False)
       for k in _WVSQCD_SYST_KEYS if k != "nominal"},

    # ── Before QvG SF application ─────────────────────────────────────────
    # extra_weight="sf_qvg_central_inv" multiplies the full event weight by
    # 1/sf_qvg_central, effectively cancelling the sf_qvg weight.
    # variations=False: sf_qvg variations are meaningless in the "no-SF" view.
#   "bdt_boosted_mu_2D_nocal":  HistConf([
#       Axis(coll="events", field="bdt_boosted_mu",  bins=_BOOSTED_BINS, label="BDT mu boosted (no QvG+WvsQCD SF)"),
#       Axis(coll="events", field="bdt_boosted_WW_WZ",  bins=_BOOSTED_WWvsWZ_BINS, label="BDT boosted (WW vs WZ, no QvG+WvsQCD SF)")
#       ],  extra_weight="sf_qvg_central_inv", variations=False),
#   "bdt_resolved_mu_2D_nocal": HistConf([
#       Axis(coll="events", field="bdt_resolved_mu", bins=_RESOLVED_BINS, label="BDT mu resolved (no QvG SF)"),
#       Axis(coll="events", field="bdt_resolved_WW_WZ", bins=_RESOLVED_WWvsWZ_BINS, label="BDT resolved (WW vs WZ, no QvG SF)")
#       ], extra_weight="sf_qvg_central_inv", variations=False),
#   "bdt_boosted_e_2D_nocal":  HistConf([
#       Axis(coll="events", field="bdt_boosted_e",  bins=_BOOSTED_BINS, label="BDT e boosted (no QvG+WvsQCD SF)"),
#       Axis(coll="events", field="bdt_boosted_WW_WZ",  bins=_BOOSTED_WWvsWZ_BINS, label="BDT boosted (WW vs WZ, no QvG+WvsQCD SF)")
#       ],  extra_weight="sf_qvg_central_inv", variations=False),
#   "bdt_resolved_e_2D_nocal": HistConf([
#       Axis(coll="events", field="bdt_resolved_e", bins=_RESOLVED_BINS, label="BDT e resolved (no QvG SF)"),
#       Axis(coll="events", field="bdt_resolved_WW_WZ", bins=_RESOLVED_WWvsWZ_BINS, label="BDT resolved (WW vs WZ, no QvG SF)")
#       ], extra_weight="sf_qvg_central_inv", variations=False),
    "bdt_boosted_mu_nocal":  HistConf([
        Axis(coll="events", field="bdt_boosted_mu",  bins=_BOOSTED_BINS, label="BDT mu boosted (no QvG+WvsQCD SF)")
        ],  extra_weight="sf_qvg_central_inv", variations=False),
    "bdt_boosted_e_nocal":  HistConf([
        Axis(coll="events", field="bdt_boosted_e",  bins=_BOOSTED_BINS, label="BDT e boosted (no QvG+WvsQCD SF)")
        ],  extra_weight="sf_qvg_central_inv", variations=False),
    "bdt_resolved_mu_nocal":  HistConf([
        Axis(coll="events", field="bdt_resolved_mu",  bins=_RESOLVED_BINS, label="BDT mu resolved (no QvG SF)")
        ],  extra_weight="sf_qvg_central_inv", variations=False),
    "bdt_resolved_e_nocal":  HistConf([
        Axis(coll="events", field="bdt_resolved_e",  bins=_RESOLVED_BINS, label="BDT e resolved (no QvG SF)")
        ],  extra_weight="sf_qvg_central_inv", variations=False),
    "w_had_jet1_resolved_PNetQvG_nocal": HistConf([Axis(coll="w_had_jet1", field="btagPNetQvG", bins=40, start=0, stop=1.0, label=r"$ParticleNetQvG(W^{had.} j_1)$ (no QvG SF)")], extra_weight="sf_qvg_central_inv", variations=False),
    "w_had_jet2_resolved_PNetQvG_nocal": HistConf([Axis(coll="w_had_jet2", field="btagPNetQvG", bins=40, start=0, stop=1.0, label=r"$ParticleNetQvG(W^{had.} j_2)$ (no QvG SF)")], extra_weight="sf_qvg_central_inv", variations=False),
    "PNetQvG_vbsjet1_nocal": HistConf([Axis(coll="vbsjet1", field="btagPNetQvG", bins=50, start=0, stop=1, label=r"$ParticleNetQvG(j_1)^{VBS}$ (no QvG SF)")], extra_weight="sf_qvg_central_inv", variations=False),
    "PNetQvG_vbsjet2_nocal": HistConf([Axis(coll="vbsjet2", field="btagPNetQvG", bins=50, start=0, stop=1, label=r"$ParticleNetQvG(j_2)^{VBS}$ (no QvG SF)")], extra_weight="sf_qvg_central_inv", variations=False),

}


# ── Variations per histogram (as config_semilep_evaluateMC_addscaleweight_2024.py) ──
# The 1D BDT histograms (with variations=True) get every variation: weights incl. the
# 100 PDF eigenvectors, and all shape variations (JES/JER, lepton scale/smearing).
# All other histograms with variations=True get the weight variations without the
# PDF ones (LHEPdfWeight*), and the lepton scale/smearing but not the JES/JER
# variations: smaller output. (The calibration loop still runs every shape variation.)
BDT_1D_HISTS = ["bdt_boosted_mu", "bdt_resolved_mu", "bdt_boosted_e", "bdt_resolved_e"]
# modifier names = {weight}Up/Down, or {weight}_{var}Up/Down for multi-variation weights
_WEIGHT_SUBVARIATIONS = {
    "LHEScaleWeight": LHEScaleWeightWrapper._variations,
    "LHEPdfWeight": LHEPdfWeightWrapper._variations,
    "LHEPdfWeightEigen": LHEPdfWeightEigenWrapper._variations,
    "sf_qvg": _QVG_VARIATIONS,
    "sf_tau21": ["stat", "pu", "btag", "isr", "fsr", "jes", "jer"],   # Tau21SFWeight._variations
    "sf_btag_fixedwp": BTagFixedWPWeight._variations,
    "muon_inverttight_to_fake": ["kin", "contamination"],
    "electron_inverttight_to_fake": ["kin", "contamination"],
}
_PLAIN_WEIGHTS = {"pileup", "sf_mu_id", "sf_mu_iso", "sf_mu_trigger", "sf_ele_id",
                  "sf_ele_reco", "sf_ele_trigger", "sf_partonshower_isr", "sf_partonshower_fsr"}
OTHER_HIST_VARIATIONS = ["ele_scaleUp", "ele_scaleDown", "ele_smearUp", "ele_smearDown",
                         "muon_scaleUp", "muon_scaleDown", "muon_smearUp", "muon_smearDown"]
for _w in WEIGHT_VARIATIONS:
    if _w.startswith("LHEPdfWeight"):
        continue
    if _w in _WEIGHT_SUBVARIATIONS:
        OTHER_HIST_VARIATIONS += [f"{_w}_{v}{d}" for v in _WEIGHT_SUBVARIATIONS[_w] for d in ("Up", "Down")]
    elif _w in _PLAIN_WEIGHTS:
        OTHER_HIST_VARIATIONS += [f"{_w}{d}" for d in ("Up", "Down")]
    else:
        raise ValueError(f"Variation names of weight {_w} unknown: add it to _WEIGHT_SUBVARIATIONS/_PLAIN_WEIGHTS")
for _name, _hcfg in VARIABLES.items():
    if _hcfg.variations and _name not in BDT_1D_HISTS:
        _hcfg.only_variations = OTHER_HIST_VARIATIONS
# inverted region: every histogram gets the (fake-weight) variations, none is restricted
for _hcfg in VARIABLES.values():
    _hcfg.only_variations = None


def make_cfg(mc_samples, preselection, include_data=True, tag="main"):
    process_samples = (list(DATA_SAMPLES) if include_data else []) + list(mc_samples)
    return Configurator(
        parameters=parameters,
        datasets={
            "jsons": [_skimmed_dataset_json(process_samples, tag)],
            "filter": {
                "samples": process_samples,
                "year": [YEAR],
            },
        },
        workflow=VBSSemileptonicProcessor,
        workflow_options=WORKFLOW_OPTIONS,
        skim=SKIM,
        preselections=[preselection],
        categories={
            "baseline": [passthrough],
            "boosted_e": [msd_window_cut_bveto_e],
            "boosted_e_WCR": [msd_windowinvert_cut_bveto_e],
            "boosted_e_TTCR": [msd_window_cut_baccept_e],
            "resolved_e":  [whad_window_cut_bveto_e],
            "resolved_e_WCR" :[whad_windowinvert_cut_bveto_e],
            "resolved_e_TTCR" :[whad_window_cut_baccept_e],
            "boosted_mu": [msd_window_cut_bveto_mu],
            "resolved_mu":  [whad_window_cut_bveto_mu],
            "resolved_mu_WCR" :[whad_windowinvert_cut_bveto_mu],
            "resolved_mu_TTCR" :[whad_window_cut_baccept_mu],
            "boosted_mu_WCR": [msd_windowinvert_cut_bveto_mu],
            "boosted_mu_TTCR": [msd_window_cut_baccept_mu],
        },
        weights_classes=common_weights + [SF_ele_trigger, LHEScaleWeightWrapper, LHEPdfWeightWrapper,
                                          LHEPdfWeightEigenWrapper, BTagFixedWPWeight,
                                          QvGSFWeight, Tau21SFWeight, MuonGoodLeadWeight, ElectronGoodLeadWeight],
        weights={"common": {"inclusive": WEIGHTS}},
        variations={
            "weights": {"common": {"inclusive": WEIGHT_VARIATIONS}},
            "shape": {"common": {"inclusive": SHAPE_VARIATIONS}},
        },
        variables=VARIABLES,
    )


cfg = make_cfg(MC_SAMPLES, vbs_semileptonic_corrmet_presel, include_data=INCLUDE_DATA, tag="v2_invert")
