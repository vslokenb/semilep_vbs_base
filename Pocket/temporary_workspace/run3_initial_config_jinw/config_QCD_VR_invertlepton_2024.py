# config_W_Z_reference_2024_v10.py
#
# 2024 data/MC check in standard W+jets and DY selections, with the same
# objects and corrections as config_semilep_evaluateMC_addscaleweight_2024.py
# (workflow_evaluate_2024). Replaces config_W_Z_reference_2024(_new).py, which
# used era C only, the 2025 pileup profile and no electron trigger SF.
#
# Requires PocketCoffea branch update-upstream-2024
#   (PYTHONPATH=/afs/cern.ch/work/j/jinw/public/PocketCoffea_update).
import os, json, cloudpickle
from pocket_coffea.utils.configurator import Configurator
from pocket_coffea.lib.cut_functions import get_nPVgood, goldenJson, eventFlags, get_JetVetoMap
from pocket_coffea.parameters.cuts import passthrough
from pocket_coffea.parameters.histograms import HistConf, Axis
from pocket_coffea.lib.weights.common import common_weights
from pocket_coffea.lib.weights.common.weights_run3 import SF_ele_trigger
from pocket_coffea.parameters import defaults
import pocket_coffea.lib.jets as _pc_jets
from pocket_coffea.lib.weights import WeightWrapper, WeightData, WeightDataMultiVariation, WeightLambda
import numpy as np
if not hasattr(_pc_jets, "get_jersmear_SFunc"):
    raise RuntimeError(
        "This PocketCoffea cannot evaluate the 2024 JER uncertainties (new SF format): "
        "use PYTHONPATH=/afs/cern.ch/work/j/jinw/public/PocketCoffea_update"
    )

import workflow_invertlepton_2024, deepmet_corrections, custom_cut_functions, custom_cut_functions_2024
from workflow_invertlepton_2024 import VBSSemileptonicProcessor
from custom_cut_functions_2024 import trigger_pd_overlap_cut, wjets_corrmet_sel, wjets_e_corrmet_sel, wjets_mu_corrmet_sel
from custom_cut_functions import (
    nLepton_skim_cut,
    qcd_validate,
    qcd_validate_e,
    qcd_validate_mu,
    qcd_validate_0j,
    qcd_validate_0j_e,
    qcd_validate_0j_mu,
    qcd_enriched_cut_30_deepmet_resolution_3j,
    qcd_enriched_cut_35_deepmet_resolution_3j,
    qcd_enriched_cut_40_deepmet_resolution_3j,
    qcd_enriched_cut_45_deepmet_resolution_3j,
)

for _mod in (workflow_invertlepton_2024, deepmet_corrections, custom_cut_functions, custom_cut_functions_2024):
    cloudpickle.register_pickle_by_value(_mod)

localdir = os.path.dirname(os.path.abspath(__file__))

# 2024 DeepMET resolution tune corrections (DeepMETResolutionTuneCorr, see deepmet_corrections.py):
#   1. xy offset vs PV.npvsGood (data and MC), 2. Gaussian smearing of the MC px, py.
# Only the *_corr histograms and the *_corrMET categories use them; everything else keeps the
# uncorrected DeepMET (the wjets_*_reference categories cut on the uncorrected MET).
DEEPMET_CORRECTIONS = {
    "xy_json": f"{localdir}/output_METcorr_2024/deepmet_xy/deepmet_xy_corrections_2024.json",
    "smear_json": f"{localdir}/output_METcorr_applied_2024/deepmet_smearing/deepmet_xy_smearing_2024.json",
}

default_parameters = defaults.get_default_parameters()
defaults.register_configuration_dir("config_dir", localdir + "/params")
parameters = defaults.merge_parameters_from_files(
    default_parameters,
    f"{localdir}/params/object_preselection_run3.yaml",
    f"{localdir}/params/triggers.yaml",
    f"{localdir}/params/plotting.yaml",
    f"{localdir}/params/fakelepton_weights_noiso_3j.yaml",
    f"{localdir}/params/jets_calibration.yaml",
    f"{localdir}/params/params_2024.yaml",
    update=True,
)


from coffea.lookup_tools import extractor


fake_muon_weights = {}
fake_electron_weights = {}
for y in parameters.fakeleptonweights.keys():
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










# Also run the JES/JER and lepton-scale shape variations (slower, ~x40 passes)
WITH_SHAPE_VARIATIONS = False

TAIL = "_TuneCP5_13p6TeV_amcatnloFXFX-pythia8"
DY_SAMPLES = [f"DYto2{l}-2Jets_Bin-{b}{TAIL}" for l in ("E", "Mu", "Tau")
              for b in ("MLL-10to50", "0J-MLL-50", "1J-MLL-50", "2J-MLL-50")]
# Flavour-split jet-binned W+jets: complete and non-overlapping, no pT stitching needed
W_SAMPLES = [f"Wto{l}Nu-2Jets_Bin-{j}J{TAIL}" for l in ("E", "Mu", "Tau") for j in (0, 1, 2)]
TOP_SAMPLES = [
    "TTtoLNu2Q_TuneCP5_13p6TeV_powheg-pythia8",
    "TTto2L2Nu_TuneCP5_13p6TeV_powheg-pythia8",
    "TbarBQ_t-channel_4FS_TuneCP5_13p6TeV_powheg-madspin-pythia8",
    "TBbarQ_t-channel_4FS_TuneCP5_13p6TeV_powheg-madspin-pythia8",
    "TBbarto2Q-s-channel_TuneCP5_13p6TeV_powheg-pythia8",
    "TBbartoLplusNuBbar-s-channel-4FS_TuneCP5_13p6TeV_amcatnlo-pythia8",
    "TbarBtoLminusNuB-s-channel-4FS_TuneCP5_13p6TeV_amcatnlo-pythia8",
    "TbarWplus_DR_AtLeastOneLepton_TuneCP5_13p6TeV_powheg-pythia8",
    "TWminus_DR_AtLeastOneLepton_TuneCP5_13p6TeV_powheg-pythia8",
]


OTHER_BKG_SAMPLES = [
    "ZZZ_TuneCP5_13p6TeV_amcatnlo-pythia8",
    f"WGtoLNuG-1Jets{TAIL}",
    "VBFtoLNu_TuneCP5_13p6TeV_madgraph-pythia8",
]
DATA_SAMPLES = ["Muon0", "Muon1", "EGamma0", "EGamma1"]

#SAMPLES = DY_SAMPLES + W_SAMPLES + TOP_SAMPLES + OTHER_BKG_SAMPLES + DATA_SAMPLES
BUGGY_SAMPLES = [
        "WtoENu-2Jets_Bin-2J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
        ]
SAMPLES = BUGGY_SAMPLES
#SAMPLES = DY_SAMPLES + W_SAMPLES + TOP_SAMPLES + OTHER_BKG_SAMPLES
########################################################################
# Quick-test switches
#   DATA_ERAS:    2024 data eras to process, e.g. ["C"] or ["C", "D"];
#                 MC is normalised to their summed luminosity.
#                 [] = all eras (C-I, full 2024 lumi).
#   MC_MAX_FILES: process at most N files per MC dataset; 0 = all files.
#                 (MC is normalised by the sum of genweights of the processed
#                 events, so this only costs statistics)
########################################################################
DATA_ERAS = ["C", "D", "E", "F", "G", "H", "I"]
MC_MAX_FILES = 100

ALL_ERAS = ["C", "D", "E", "F", "G", "H", "I"]
if DATA_ERAS:
    unknown = set(DATA_ERAS) - set(ALL_ERAS)
    if unknown:
        raise ValueError(f"Unknown 2024 eras {unknown}, choose from {ALL_ERAS}")
    lumi_2024 = parameters.lumi.picobarns["2024"]
    parameters.lumi.picobarns["2024"]["tot"] = float(sum(lumi_2024[e] for e in DATA_ERAS))


def _dataset_json(sample):
    """Dataset JSON for a sample, restricted to the requested eras / number of files.

    The restricted copies are written to datasets/subsets/ (the original JSONs are
    never modified)."""
    path = f"{localdir}/datasets/{sample}.json"
    is_data = sample in DATA_SAMPLES
    if not (is_data and DATA_ERAS) and not (not is_data and MC_MAX_FILES):
        return path
    with open(path) as f:
        content = json.load(f)
    out = {}
    for name, ds in content.items():
        if ds["metadata"].get("year") != "2024":
            continue
        if is_data:
            if ds["metadata"].get("era") not in DATA_ERAS:
                continue
        else:
            ds = {**ds, "files": ds["files"][:MC_MAX_FILES]}
        out[name] = ds
    tag = f"eras{''.join(DATA_ERAS)}" if is_data else f"max{MC_MAX_FILES}files"
    subset_dir = f"{localdir}/datasets/subsets"
    os.makedirs(subset_dir, exist_ok=True)
    subset_path = f"{subset_dir}/{sample}_2024_{tag}.json"
    with open(subset_path, "w") as f:
        json.dump(out, f, indent=4)
    return subset_path

print(f"[config_W_Z_reference_2024_v10] data eras: {DATA_ERAS or 'all'}, "
      f"MC lumi: {parameters.lumi.picobarns['2024']['tot']} pb-1, "
      f"MC files per dataset: {MC_MAX_FILES or 'all'}")

WEIGHTS = ["genWeight", "lumi", "XS", "pileup",
           "sf_mu_id", "sf_mu_iso", "sf_mu_trigger",
           "sf_ele_id", "sf_ele_reco", "sf_ele_trigger",
           "muon_inverttight_to_fake","electron_inverttight_to_fake"]
variations = {"weights": {"common": {"inclusive": ["muon_inverttight_to_fake","electron_inverttight_to_fake"]}}}
if WITH_SHAPE_VARIATIONS:
    variations["shape"] = {"common": {"inclusive": ["jet_calibration", "electron_scale_and_smearing", "muons_scale_and_resolution"]}}

cfg = Configurator(
    parameters=parameters,
    datasets={
        "jsons": [_dataset_json(s) for s in SAMPLES],
        "filter": {
            "samples": SAMPLES,
            "year": ["2024"],
        },
    },
    workflow=VBSSemileptonicProcessor,
    workflow_options={"deepmet_corrections": DEEPMET_CORRECTIONS},

    skim=[
        get_nPVgood(1),
        eventFlags,
        goldenJson,
        nLepton_skim_cut,
        trigger_pd_overlap_cut,   # IsoMu24 / Ele30_WPTight_Gsf, Muon-EGamma overlap removed in data
        get_JetVetoMap(),
    ],
    preselections=[passthrough],

    categories={
        "QCD_VR": [qcd_validate],
        "QCD_VR_e": [qcd_validate_e],
        "QCD_VR_mu": [qcd_validate_mu],
        "QCD_VR_0j": [qcd_validate_0j],
        "QCD_VR_0j_e": [qcd_validate_0j_e],
        "QCD_VR_0j_mu": [qcd_validate_0j_mu],
        "qcd_enriched_30_deepmet_resolution_3j": [qcd_enriched_cut_30_deepmet_resolution_3j],
        "qcd_enriched_35_deepmet_resolution_3j": [qcd_enriched_cut_35_deepmet_resolution_3j],
        "qcd_enriched_40_deepmet_resolution_3j": [qcd_enriched_cut_40_deepmet_resolution_3j],
        "qcd_enriched_45_deepmet_resolution_3j": [qcd_enriched_cut_45_deepmet_resolution_3j]
    },

    weights_classes=common_weights + [SF_ele_trigger,MuonGoodLeadWeight,ElectronGoodLeadWeight],
    weights={"common": {"inclusive": WEIGHTS}},
    variations=variations,

    variables={
        "nJets":      HistConf([Axis(coll="events", field="nJetGood", bins=12, start=0, stop=12, label="N(jets)")]),
        "nBJetTight":     HistConf([Axis(coll="events", field="nBJetTight", bins=8, start=0, stop=8, label="N(b jets UParT tight)")]),
        "nBJetLoose":    HistConf([Axis(coll="events", field="nBJetLoose", bins=8, start=0, stop=8, label="N(b jets UParT loose)")]),
        "nFatJets": HistConf([Axis(coll="events", field="nFatJetGood", bins=4, start=0, stop=4, label="N(Fat Jets)")]),
        "nFatJetCandidate": HistConf([Axis(coll="events", field="nFatJetCandidate", bins=4, start=0, stop=4, label="N(Candidate Fat Jets)")]),
        "nMuonGood":     HistConf([Axis(coll="events", field="nMuonGood", bins=6, start=0, stop=6, label="N(muon good)")]),
        "nElectronGood":      HistConf([Axis(coll="events", field="nElectronGood", bins=6, start=0, stop=6, label="N(electron good)")]),
        "nLeptonVeto":    HistConf([Axis(coll="events", field="nLeptonVeto", bins=6, start=0, stop=6, label="N(lepton veto)")]),
        'npvs':   HistConf([Axis(coll="PV", field="npvs", bins=50, start=0, stop=100, label="nPV")]),
        'npvsGood':   HistConf([Axis(coll="PV", field="npvsGood", bins=50, start=0, stop=100, label=r"$nPV_{good}$")]),
        'rho':    HistConf([Axis(coll="Rho", field="fixedGridRhoFastjetAll", bins=50, start=0, stop=60, label=r"$\rho$")]),

        # Leptons
        "pt_lep1":   HistConf([Axis(coll="lepton1", field="pt", bins=50, start=0.0, stop=250.0, label=r"$p_T(\ell_1)$ [GeV]")]),
        "eta_lep1":  HistConf([Axis(coll="lepton1", field="eta", bins=48, start=-2.4, stop=2.4, label=r"$\eta(\ell_1)$")]),
        "phi_lep1":  HistConf([Axis(coll="lepton1", field="phi", bins=32, start=-3.2, stop=3.2, label=r"$\phi(\ell_1)$")]),
        "pt_lep2":   HistConf([Axis(coll="lepton2", field="pt", bins=50, start=0.0, stop=250.0, label=r"$p_T(\ell_2)$ [GeV]")]),
        "eta_lep2":  HistConf([Axis(coll="lepton2", field="eta", bins=48, start=-2.4, stop=2.4, label=r"$\eta(\ell_2)$")]),
        "m_ll":      HistConf([Axis(coll="events", field="mll", bins=60, start=60.0, stop=120.0, label=r"$m_{\ell\ell}$ [GeV]")]),
        "jet_rel_iso":  HistConf([Axis(coll="LeptonGood", field="jetRelIso", bins=50, start=0, stop=2, label="Jet iso in lep")]),
        "dxy_lep":   HistConf([Axis(coll="LeptonGood", field="dxy", bins=50, start=-0.2, stop=0.2, label="dxy")]),
        "dz_lep":    HistConf([Axis(coll="LeptonGood", field="dz", bins=50, start=-0.5, stop=0.5, label="dz")]),

        # MET and mT
        "puppimet":        HistConf([Axis(coll="PuppiMET", field="pt", bins=50, start=0, stop=250, label=r"PUPPI $p_T^{miss}$ [GeV]")]),
        "puppimet_phi":    HistConf([Axis(coll="PuppiMET", field="phi", bins=32, start=-3.2, stop=3.2, label=r"PUPPI $\phi^{miss}$")]),
        "pfmet":           HistConf([Axis(coll="PFMET", field="pt", bins=50, start=0, stop=250, label=r"PF $p_T^{miss}$ [GeV]")]),
        "deepmet_resolution_tune":     HistConf([Axis(coll="DeepMETResolutionTune", field="pt", bins=50, start=0, stop=250, label=r"DeepMET resolution tune $p_T^{miss}$ [GeV]")]),
        "deepmet_resolution_tune_phi": HistConf([Axis(coll="DeepMETResolutionTune", field="phi", bins=32, start=-3.2, stop=3.2, label=r"DeepMET resolution tune $\phi^{miss}$")]),
        "mt_w_lep":   HistConf([Axis(coll="events", field="mt_w_leptonic", bins=40, start=0, stop=200, label=r"$m_T(W_{lep})$ (PUPPI) [GeV]")]),
        "mt_w_lep_deepresolution": HistConf([Axis(coll="events", field="mt_w_leptonic_deepMET_resolutiontune", bins=40, start=0, stop=200, label=r"$m_T(W_{lep})$ (DeepMET resolution tune) [GeV]")]),
        # DeepMET resolution tune after xy offset + MC smearing
        "deepmet_resolution_tune_corr":     HistConf([Axis(coll="DeepMETResolutionTuneCorr", field="pt", bins=50, start=0, stop=250, label=r"DeepMET res. tune corr. $p_T^{miss}$ [GeV]")]),
        "deepmet_resolution_tune_corr_phi": HistConf([Axis(coll="DeepMETResolutionTuneCorr", field="phi", bins=32, start=-3.2, stop=3.2, label=r"DeepMET res. tune corr. $\phi^{miss}$")]),
        "mt_w_lep_deepresolution_corr": HistConf([Axis(coll="events", field="mt_w_leptonic_deepMET_resolutiontune_corr", bins=40, start=0, stop=200, label=r"$m_T(W_{lep})$ (DeepMET res. tune corr.) [GeV]")]),
        "wleptonic_pt":    HistConf([Axis(coll="events", field="wleptonic_pt", bins=40, start=0.0, stop=300.0, label=r"$p_T(W_{lep})$ [GeV]")]),

        # Jets
        "HT":         HistConf([Axis(coll="events", field="ht", bins=35, start=0, stop=1400, label=r"$H_T$ [GeV]")]),
        "pt_jet1":    HistConf([Axis(coll="jet1", field="pt", bins=60, start=0, stop=300, label=r"$p_T(j_1)$ [GeV]")]),
        "pt_jet2":    HistConf([Axis(coll="jet2", field="pt", bins=60, start=0, stop=300, label=r"$p_T(j_2)$ [GeV]")]),
        "eta_jet1":   HistConf([Axis(coll="jet1", field="eta", bins=48, start=-4.8, stop=4.8, label=r"$\eta(j_1)$")]),
        "eta_jet2":   HistConf([Axis(coll="jet2", field="eta", bins=48, start=-4.8, stop=4.8, label=r"$\eta(j_2)$")]),
        "phi_jet1":   HistConf([Axis(coll="jet1", field="phi", bins=32, start=-3.2, stop=3.2, label=r"$\phi(j_1)$")]),
        "jet_id":     HistConf([Axis(coll="JetGood", field="jetId_corrected", bins=8, start=0, stop=8, label="Jet id")]),
        "PNetQvG_jet1":  HistConf([Axis(coll="jet1", field="btagPNetQvG", bins=40, start=0, stop=1, label=r"ParticleNet QvG$(j_1)$ (no SF)")]),
        "UParTB_jet1":   HistConf([Axis(coll="jet1", field="btagUParTAK4B", bins=40, start=0, stop=1, label=r"UParT B$(j_1)$")]),
        "mjj_vbs":    HistConf([Axis(coll="vbsjets", field="mass", bins=50, start=0, stop=2500, label=r"$M_{jj}^{VBS}$ [GeV]")]),
        "deta_vbs":   HistConf([Axis(coll="vbsjets", field="delta_eta", bins=36, start=0, stop=9.0, label=r"$|\Delta\eta_{jj}^{VBS}|$")]),

        # Fat jet
        "fj_pt":    HistConf([Axis(coll="candidate_boost1", field="pt",  bins=40, start=200, stop=1000, label=r"$p_T(J)$ [GeV]")]),
        "fj_eta":   HistConf([Axis(coll="candidate_boost1", field="eta", bins=48, start=-2.4, stop=2.4, label=r"$\eta(J)$")]),
        "fj_msd":   HistConf([Axis(coll="candidate_boost1", field="msoftdrop", bins=42, start=40, stop=250, label=r"$m_{SD}(J)$ [GeV]")]),
        "fj_t21":   HistConf([Axis(coll="candidate_boost1", field="tau21", bins=32, start=0, stop=1.1, label=r"$\tau_{21}(J)$")]),
        "fj_WvsQCD":   HistConf([Axis(coll="candidate_boost1", field="particleNetWithMass_WvsQCD", bins=40, start=0, stop=1, label=r"$J$ WvsQCD (no SF)")]),
    },
)
