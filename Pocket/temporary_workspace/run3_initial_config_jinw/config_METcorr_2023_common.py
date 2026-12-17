# w_z_reference_2023_common.py
#
# Shared definitions of the 2023 W+jets / DY reference check, used by
#   config_W_Z_reference_2023_preBPix.py   (Run2023C,  Run3Summer23     MC)
#   config_W_Z_reference_2023_postBPix.py  (Run2023D,  Run3Summer23BPix MC)
# make_cfg(eras) builds the Configurator for one period (or both).
#
# 2023 version of config_W_Z_reference_2024_v10.py (same workflow, objects, selections,
# weights and histograms), WITHOUT the DeepMET xy/smearing corrections (to be derived from
# this check: no DeepMETResolutionTuneCorr, no *_corrMET categories; MET cuts on the
# uncorrected DeepMET resolution tune, as the wjets_*_reference categories in 2024).
#
# Inputs: the ORIGINAL NanoAODv12 files listed by the config_2023_skim.py datasets (not the
# skim). Not skimmed, so MC is normalised by the sum of genweights of the processed files
# and MC_MAX_FILES only costs statistics. W and DY: the INCLUSIVE samples.
#
# Requires PocketCoffea branch update-upstream-2024 (2023 JER is in the new
# ScaleFactor + SFUncertainty format): PYTHONPATH=/afs/cern.ch/work/j/jinw/public/PocketCoffea_update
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

# workflow_evaluate_2024 is NanoAOD-version independent (jetId recomputed for v12 too,
# b-tag tagger/WPs from params.btagging[year]); it imports deepmet_corrections but only
# uses it if workflow_options["deepmet_corrections"] is set (not here).
# Every local module the processor uses must be pickled BY VALUE (the dask workers cannot
# import from run3/). workflow_evaluate_2023 = workflow_evaluate_2024 without the 2022 tagger
# SFs (no tagger_sfs_2022 import).
import workflow_METcorr_2023, deepmet_corrections, custom_cut_functions, custom_cut_functions_2024
from workflow_METcorr_2023 import VBSSemileptonicProcessor
from custom_cut_functions_2024 import trigger_pd_overlap_cut
from custom_cut_functions import (
    nLepton_skim_cut,
    zjets_sel,
    zjets_e_sel,
    zjets_mu_sel,
    wjets_sel,
    wjets_e_sel,
    wjets_mu_sel,
)

for _mod in (workflow_METcorr_2023, deepmet_corrections, custom_cut_functions, custom_cut_functions_2024):
    cloudpickle.register_pickle_by_value(_mod)

localdir = os.path.dirname(os.path.abspath(__file__))

default_parameters = defaults.get_default_parameters()
defaults.register_configuration_dir("config_dir", localdir + "/params")
parameters = defaults.merge_parameters_from_files(
    default_parameters,
    f"{localdir}/params/object_preselection_run3.yaml",
    f"{localdir}/params/triggers.yaml",
    f"{localdir}/params/plotting.yaml",
    f"{localdir}/params/jets_calibration.yaml",
    f"{localdir}/params/params_2023.yaml",
    update=True,
)

# Also run the JES/JER and lepton-scale shape variations (slower, ~x40 passes)
WITH_SHAPE_VARIATIONS = False

TAIL = "_TuneCP5_13p6TeV_amcatnloFXFX-pythia8"
# Inclusive W and DY (no jet- or pT-binned samples, so no stitching): DY MLL-50 + MLL-10to50,
# W+jets inclusive (2023 has no flavour-split W). xsec 6244.8 / 19317.5 / 62552.7 pb.
#   preBPix:  DY MLL-50 200M ev (realistic_v14), MLL-10to50 200M, W 193M (realistic_v15)
#   postBPix: DY MLL-50  95M ev (postBPix_v2),  MLL-10to50 100M, W  96M (postBPix_v6)
DY_SAMPLES = [f"DYto2L-2Jets_MLL-50{TAIL}", f"DYto2L-2Jets_MLL-10to50{TAIL}"]
W_SAMPLES = [f"WtoLNu-2Jets{TAIL}"]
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
    f"WGtoLNuG-1Jets{TAIL}",
    "VBFtoLNu_TuneCP5_13p6TeV_madgraph-pythia8",
]
DATA_SAMPLES = ["Muon0", "Muon1", "EGamma0", "EGamma1"]

SAMPLES = DY_SAMPLES + W_SAMPLES + TOP_SAMPLES + OTHER_BKG_SAMPLES + DATA_SAMPLES

########################################################################
# Switches
#   MC_MAX_FILES: process at most N files per MC dataset; 0 = all files.
#                 (unskimmed inputs: MC is normalised by the sum of genweights of
#                 the processed events, so this only costs statistics)
########################################################################
MC_MAX_FILES = 50

ERA_TO_YEAR = {"C": "2023_preBPix", "D": "2023_postBPix"}


def _dataset_json(sample, data_eras):
    """Dataset JSON for a sample (datasets/<sample>_2023.json), restricted to the
    requested periods / number of MC files. Restricted copies go to datasets/subsets/
    (the original JSONs are never modified)."""
    years = [ERA_TO_YEAR[e] for e in data_eras]
    path = f"{localdir}/datasets/{sample}_2023.json"
    is_data = sample in DATA_SAMPLES
    if set(years) == set(ERA_TO_YEAR.values()) and (is_data or not MC_MAX_FILES):
        return path
    with open(path) as f:
        content = json.load(f)
    out = {}
    for name, ds in content.items():
        if ds["metadata"].get("year") not in years:
            continue
        if not is_data and MC_MAX_FILES:
            ds = {**ds, "files": ds["files"][:MC_MAX_FILES]}
        out[name] = ds
    tag = f"eras{''.join(data_eras)}" + ("" if is_data or not MC_MAX_FILES else f"_max{MC_MAX_FILES}files")
    subset_dir = f"{localdir}/datasets/subsets"
    os.makedirs(subset_dir, exist_ok=True)
    subset_path = f"{subset_dir}/{sample}_2023_{tag}.json"
    with open(subset_path, "w") as f:
        json.dump(out, f, indent=4)
    return subset_path


WEIGHTS = ["genWeight", "lumi", "XS", "pileup",
           "sf_mu_id", "sf_mu_iso", "sf_mu_trigger",
           "sf_ele_id", "sf_ele_reco", "sf_ele_trigger"]
WEIGHT_VARIATIONS = [w for w in WEIGHTS if w not in ("genWeight", "lumi", "XS")]
variations = {"weights": {"common": {"inclusive": WEIGHT_VARIATIONS}}}
if WITH_SHAPE_VARIATIONS:
    variations["shape"] = {"common": {"inclusive": ["jet_calibration", "electron_scale_and_smearing", "muons_scale_and_resolution"]}}

def make_cfg(data_eras):
    """Configurator for the given 2023 eras: ["C"] = 2023_preBPix, ["D"] = 2023_postBPix.
    The MC of a period is only processed with its era (each period's MC is normalised to
    that period's lumi)."""
    unknown = set(data_eras) - set(ERA_TO_YEAR)
    if unknown or not data_eras:
        raise ValueError(f"data_eras must be a non-empty subset of {sorted(ERA_TO_YEAR)}, got {data_eras}")
    years = [ERA_TO_YEAR[e] for e in data_eras]
    print(f"[W_Z_reference_2023] eras {data_eras} -> {years}, lumi: "
          + ", ".join(f"{y} {parameters.lumi.picobarns[y]['tot']} pb-1" for y in years)
          + f", MC files per dataset: {MC_MAX_FILES or 'all'}")
    return Configurator(
        parameters=parameters,
        datasets={
            "jsons": [_dataset_json(s, data_eras) for s in SAMPLES],
            "filter": {
                "samples": SAMPLES,
                "year": years,
            },
        },
        workflow=VBSSemileptonicProcessor,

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
            "zjets_mu_reference": [zjets_mu_sel],
        },

        weights_classes=common_weights + [SF_ele_trigger],
        weights={"common": {"inclusive": WEIGHTS}},
        variations=variations,

        variables={
        'npvsGood':   HistConf([Axis(coll="PV", field="npvsGood", bins=50, start=0, stop=100, label=r"$nPV_{good}$")]),

        # MET and mT

        "deepmet_resolution_tune":     HistConf([Axis(coll="DeepMETResolutionTune", field="pt", bins=50, start=0, stop=250, label=r"DeepMET resolution tune $p_T^{miss}$ [GeV]")]),
        "deepmet_resolution_tune_phi": HistConf([Axis(coll="DeepMETResolutionTune", field="phi", bins=32, start=-3.2, stop=3.2, label=r"DeepMET resolution tune $\phi^{miss}$")]),
        "deepmet_resolution_tune_px_vs_nPVGood": HistConf([Axis(coll="PV", field="npvsGood", bins=70, start=-0.5, stop=69.5, label=r"$nPV_{good}$"), Axis(coll="events", field="DeepMETResolutionTune_px", bins=50, start=-100, stop=100, label=r"DeepMET resolution tune $p_x^{miss}$ [GeV]")]),
        "deepmet_resolution_tune_py_vs_nPVGood": HistConf([Axis(coll="PV", field="npvsGood", bins=70, start=-0.5, stop=69.5, label=r"$nPV_{good}$"), Axis(coll="events", field="DeepMETResolutionTune_py", bins=50, start=-100, stop=100, label=r"DeepMET resolution tune $p_y^{miss}$ [GeV]")]),
        },
    )
