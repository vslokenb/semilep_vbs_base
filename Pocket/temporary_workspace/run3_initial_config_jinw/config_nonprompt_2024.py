# example_config_semileptonic.py
import os, cloudpickle
from pocket_coffea.utils.configurator import Configurator
from pocket_coffea.lib.cut_functions import get_nPVgood, goldenJson, eventFlags, get_JetVetoMap
from pocket_coffea.parameters.cuts import passthrough
from pocket_coffea.parameters.histograms import HistConf, Axis
from pocket_coffea.lib.weights.common import common_weights
from pocket_coffea.lib.weights.common.weights_run3 import SF_ele_trigger
from pocket_coffea.parameters import defaults
import numpy as np
import awkward as ak
from pocket_coffea.lib.weights import WeightWrapper, WeightData, WeightDataMultiVariation, WeightLambda
from pocket_coffea.lib.scale_factors import sf_pileup_reweight
import json 



import workflow_evaluate_2024, deepmet_corrections, custom_cut_functions, custom_cut_functions_2024
from workflow_evaluate_2024 import VBSSemileptonicProcessor
from custom_cut_functions_2024 import trigger_pd_overlap_cut, wjets_corrmet_sel, wjets_e_corrmet_sel, wjets_mu_corrmet_sel


from custom_cut_functions import (
    nLepton_skim_cut,
    nJet_skim_cut,
    met_skim_cut,
    qcd_enriched_cut_35_deepmet_resolution_3j,
    qcd_enriched_cut_30_deepmet_resolution_3j,
    qcd_enriched_cut_40_deepmet_resolution_3j,
    qcd_enriched_cut_45_deepmet_resolution_3j
)


for _mod in (workflow_evaluate_2024, deepmet_corrections, custom_cut_functions, custom_cut_functions_2024):
    cloudpickle.register_pickle_by_value(_mod)

localdir = os.path.dirname(os.path.abspath(__file__))

DEEPMET_CORRECTIONS = {
    "xy_json": f"{localdir}/output_METcorr_2024/deepmet_xy/deepmet_xy_corrections_2024.json",
    "smear_json": f"{localdir}/output_METcorr_applied_2024/deepmet_smearing/deepmet_xy_smearing_2024.json",
}
# class PileupWeight(WeightWrapper):
#     name = "PileupWeight"
#     has_variations = True

#     def __init__(self, parameters, metadata):
#         super().__init__(parameters, metadata)
#         self.year = metadata["year"]
#         self._variations = parameters.pileupJSONfiles[self.year]["variations"]
#         self.params = parameters

#     def compute(self, events, size, shape_variation):
#         if shape_variation == "nominal":
#             sf, sfup, sfdown = sf_pileup_reweight(self.params, events, self.year)
#             sf_data = {
#                 "nominal": sf,
#                 "up": sfup,
#                 "down": sfdown
#             }
#             return WeightDataMultiVariation(
#                 name=self.name,
#                 nominal=sf_data["nominal"],
#                 variations=self._variations["up"] + self._variations["down"],
#                 up=[sf_data[var] for var in self._variations["up"]],
#                 down=[sf_data[var] for var in self._variations["down"]]
#             )
#         else:
#             return WeightData(
#                 name=self.name,
#                 nominal=np.ones(size),
#             )





default_parameters = defaults.get_default_parameters()
defaults.register_configuration_dir("config_dir", localdir + "/params")

parameters = defaults.merge_parameters_from_files(
    default_parameters,
    f"{localdir}/params/object_preselection_run3_invertlepton.yaml",
    f"{localdir}/params/triggers.yaml",
    f"{localdir}/params/plotting.yaml",
    f"{localdir}/params/jets_calibration.yaml",
    f"{localdir}/params/params_2024nonprompt.yaml",   # lepton SFs on the loose leptons
    update=True,
)

#PileupWeight = WeightLambda.wrap_func(
#    name="PileupWeight",
#    function=lambda params, metadata, events, size, shape_variations:
#        sf_pileup_reweight(params, events, metadata["year"]),
#    has_variations=True  # no list of variations it means only up and down
#    )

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
ERROR_SAMPLES = [
    "DYto2Tau-2Jets_Bin-2J-MLL-50_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
    "WtoTauNu-2Jets_Bin-1J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
]
DATA_SAMPLES = ["Muon0", "Muon1", "EGamma0", "EGamma1"]
#DATA_SAMPLES = ["Muon1", "EGamma0", "EGamma1"]

#SAMPLES = DY_SAMPLES + W_SAMPLES + TOP_SAMPLES + OTHER_BKG_SAMPLES + DATA_SAMPLES

SAMPLES = DY_SAMPLES + W_SAMPLES + TOP_SAMPLES + OTHER_BKG_SAMPLES


DATA_ERAS = ["C", "D", "E", "F", "G", "H", "I"]
MC_MAX_FILES = 0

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
        get_nPVgood(1),    # nPV>0
        eventFlags,        # PileupID
        goldenJson,        
        nLepton_skim_cut,
        trigger_pd_overlap_cut,   # IsoMu24 / Ele30_WPTight_Gsf, Muon-EGamma overlap removed in data
        get_JetVetoMap()
    ],

    # 2) preselections 
    preselections=[passthrough],

   
    categories={
        "baseline": [passthrough],
        "qcd_enriched_30_deepmet_resolution_3j": [qcd_enriched_cut_30_deepmet_resolution_3j],
        "qcd_enriched_35_deepmet_resolution_3j": [qcd_enriched_cut_35_deepmet_resolution_3j],
        "qcd_enriched_40_deepmet_resolution_3j": [qcd_enriched_cut_40_deepmet_resolution_3j],
        "qcd_enriched_45_deepmet_resolution_3j": [qcd_enriched_cut_45_deepmet_resolution_3j]
    },

   
    weights_classes=common_weights+[SF_ele_trigger],#+[PileupWeight],
    #weights={"common": {"inclusive": ["genWeight", "lumi", "XS", "PileupWeight", "sf_mu_id", "sf_mu_iso", "sf_ele_id", "sf_ele_reco"]}},
    #variations={"weights": {"common": {"inclusive": ["PileupWeight", "sf_mu_id","sf_mu_iso","sf_ele_id","sf_ele_reco"]}}}, #"pileup"
    #weights={"common": {"inclusive": ["genWeight", "lumi", "XS", "pileup", "sf_mu_id", "sf_mu_iso", "sf_ele_id", "sf_ele_reco"]}},
    #variations={"weights": {"common": {"inclusive": ["pileup", "sf_mu_id","sf_mu_iso","sf_ele_id","sf_ele_reco"]}}}, #"pileup"
    # No sf_mu_iso: the loose muons (MuonLoose) have no isolation cut
    weights={"common": {"inclusive": ["lumi", "XS","pileup", "genWeight","sf_mu_id", "sf_ele_id", "sf_ele_reco","sf_mu_trigger","sf_ele_trigger"]}},
    variations={"weights": {"common": {"inclusive": []}}},

    variables={
        "electron_loose_pt" : HistConf(
            [
                Axis(coll="ElectronLoose", field="pt",bins=[35,40,45,50,55,60,70,100], label="loose electrons $p_T$")
            ] ),
        "electron_loose_eta" : HistConf(
            [
                Axis(coll="ElectronLoose", field="eta", bins=[-2.4,-2.15,-1.8,-1.479,-1.,-0.5,0.,0.5,1.,1.479,1.8,2.15,2.4], label="loose electrons $\eta$")
            ] ),
        "electron_loose_phi" : HistConf(
            [
                Axis(coll="ElectronLoose", field="phi", bins=32, start=-3.1416, stop=3.1416, label="loose electrons $\phi$")
            ] ),
        "electron_loose_pt_eta" : HistConf(
            [
                Axis(coll="ElectronLoose", field="pt",bins=[35,40,45,50,55,60,70,100], label="loose electrons $p_T$"),
                Axis(coll="ElectronLoose", field="eta", bins=[-2.4,-2.15,-1.8,-1.479,-1.,-0.5,0.,0.5,1.,1.479,1.8,2.15,2.4], label="loose electrons $\eta$")
            ] ),
        "electron_tight_pt" : HistConf(
            [
                Axis(coll="ElectronGood", field="pt",bins=[35,40,45,50,55,60,70,100], label="tight electrons $p_T$")
            ] ),
        "electron_tight_eta" : HistConf(
            [
                Axis(coll="ElectronGood", field="eta", bins=[-2.4,-2.15,-1.8,-1.479,-1.,-0.5,0.,0.5,1.,1.479,1.8,2.15,2.4], label="tight electrons $\eta$")
            ] ),
        "electron_tight_phi" : HistConf(
            [
                Axis(coll="ElectronGood", field="phi", bins=32, start=-3.1416, stop=3.1416, label="tight electrons $\phi$")
            ] ),
        "electron_tight_pt_eta" : HistConf(
            [
                Axis(coll="ElectronGood", field="pt",bins=[35,40,45,50,55,60,70,100], label="tight electrons $p_T$"),
                Axis(coll="ElectronGood", field="eta", bins=[-2.4,-2.15,-1.8,-1.479,-1.,-0.5,0.,0.5,1.,1.479,1.8,2.15,2.4], label="tight electrons $\eta$")
            ] ),
        
        "muon_loose_pt" : HistConf(
            [
                Axis(coll="MuonLoose", field="pt",bins=[26,28,30,32,35,40,45,55,100], label="loose muons $p_T$")
            ] ),
        "muon_loose_eta" : HistConf(
            [
                Axis(coll="MuonLoose", field="eta", bins=[-2.4,-2.15,-1.8,-1.479,-1.,-0.5,0.,0.5,1.,1.479,1.8,2.15,2.4], label="loose muons $\eta$")
            ] ),
        "muon_loose_phi" : HistConf(
            [
                Axis(coll="MuonLoose", field="phi", bins=32, start=-3.1416, stop=3.1416, label="loose muons $\phi$")
            ] ),

        "muon_loose_pt_eta" : HistConf(
            [
                Axis(coll="MuonLoose", field="pt",bins=[26,28,30,32,35,40,45,55,100], label="loose muons $p_T$"),
                Axis(coll="MuonLoose", field="eta", bins=[-2.4,-2.15,-1.8,-1.479,-1.,-0.5,0.,0.5,1.,1.479,1.8,2.15,2.4], label="loose muons $\eta$")
            ] ),
        "muon_tight_pt" : HistConf(
            [
                Axis(coll="MuonGood", field="pt",bins=[26,28,30,32,35,40,45,55,100], label="tight muons $p_T$")
            ] ),
        "muon_tight_eta" : HistConf(
            [
                Axis(coll="MuonGood", field="eta", bins=[-2.4,-2.15,-1.8,-1.479,-1.,-0.5,0.,0.5,1.,1.479,1.8,2.15,2.4], label="tight muons $\eta$")
            ] ),
        "muon_tight_phi" : HistConf(
            [
                Axis(coll="MuonGood", field="phi", bins=32, start=-3.1416, stop=3.1416, label="tight muons $\phi$")
            ] ),
        "muon_tight_pt_eta" : HistConf(
            [
                Axis(coll="MuonGood", field="pt",bins=[26,28,30,32,35,40,45,55,100], label="tight muons $p_T$"),
                Axis(coll="MuonGood", field="eta", bins=[-2.4,-2.15,-1.8,-1.479,-1.,-0.5,0.,0.5,1.,1.479,1.8,2.15,2.4], label="tight muons $\eta$")
            ] ),
    },
)
