# config_METcorr_recoil_2023_common.py
#
# STEP 2 of the 2023 DeepMET calibration: recoil quantile-mapping inputs in Z->mumu
# (CMS DeepMET paper arXiv:2509.12012 Sec. 8.2; README_deepmet_recoil_recipe.md), used by
#   config_METcorr_recoil_2023_preBPix.py / config_METcorr_recoil_2023_postBPix.py
# STEP 1 (unchanged) is config_METcorr_2023_{common,preBPix,postBPix}.py: DeepMET p_x, p_y vs
# npvsGood -> derive_deepmet_xy_corrections.py -> output_METcorr_<year>/deepmet_xy/
# deepmet_xy_corrections_<year>.json. That JSON is REQUIRED here (make_cfg raises without it):
# u_par / u_perp are computed from the xy-offset-corrected DeepMET.
#
# Histograms (zjets_mu_reference, nominal only): u_par + q_T and u_perp vs q_T(mumu), and vs
# q_T x nJets (alternative binning, paper Sec. 8.4). Same datasets, weights and selection as step 1.
#
# Requires PocketCoffea branch update-upstream-2024: PYTHONPATH=/afs/cern.ch/work/j/jinw/public/PocketCoffea_update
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
import workflow_METcorr_recoil_2023, deepmet_corrections, custom_cut_functions, custom_cut_functions_2024
from workflow_METcorr_recoil_2023 import VBSSemileptonicProcessor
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

for _mod in (workflow_METcorr_recoil_2023, deepmet_corrections, custom_cut_functions, custom_cut_functions_2024):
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
# DY for the recoil calibration: the LHE-jet-binned samples 0J + 1J + 2J (xsec 4953.11 + 936.65 + 355.043
# = 6244.8 pb = the inclusive DYto2L-2Jets_MLL-50, same generator/tune/conditions) INSTEAD of the inclusive
# sample (do not mix them: double counting). Equivalent lumi with all files, postBPix: 0J 20, 1J 92, 2J 205 fb-1
# vs inclusive 15 fb-1 -> far more MC at high q_T and with jets, where the quantile map is MC-limited.
# (inclusive was: DY_SAMPLES = [f"DYto2L-2Jets_MLL-50{TAIL}", f"DYto2L-2Jets_MLL-10to50{TAIL}"])
DY_SAMPLES = [f"DYto2L-2Jets_MLL-50_0J{TAIL}", f"DYto2L-2Jets_MLL-50_1J{TAIL}", f"DYto2L-2Jets_MLL-50_2J{TAIL}",
              f"DYto2L-2Jets_MLL-10to50{TAIL}"]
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

# All samples; select what to (re)run with pocket-coffea --filter-samples (e.g. only the DY samples).
SAMPLES = DY_SAMPLES + W_SAMPLES + TOP_SAMPLES + OTHER_BKG_SAMPLES + DATA_SAMPLES

########################################################################
# Switches
#   MC_MAX_FILES: process at most N files per MC dataset; 0 = all files.
#                 (unskimmed inputs: MC is normalised by the sum of genweights of
#                 the processed events, so this only costs statistics)
########################################################################
MC_MAX_FILES = 50
# Per-sample override of MC_MAX_FILES (0 = all files). Each MC sample is normalised to its own xsec with
# the sum of genweights of ITS processed files, so different limits per sample combine correctly.
# 0J feeds mostly low q_T (already statistics-rich); 1J / 2J feed high q_T and the jet bins.
MC_MAX_FILES_PER_SAMPLE = {
    f"DYto2L-2Jets_MLL-50_0J{TAIL}": 100,
    f"DYto2L-2Jets_MLL-50_1J{TAIL}": 0,
    f"DYto2L-2Jets_MLL-50_2J{TAIL}": 0,
}


def _max_files(sample):
    return MC_MAX_FILES_PER_SAMPLE.get(sample, MC_MAX_FILES)

ERA_TO_YEAR = {"C": "2023_preBPix", "D": "2023_postBPix"}


def _dataset_json(sample, data_eras):
    """Dataset JSON for a sample (datasets/<sample>_2023.json), restricted to the
    requested periods / number of MC files. Restricted copies go to datasets/subsets/
    (the original JSONs are never modified)."""
    years = [ERA_TO_YEAR[e] for e in data_eras]
    path = f"{localdir}/datasets/{sample}_2023.json"
    is_data = sample in DATA_SAMPLES
    nmax = 0 if is_data else _max_files(sample)
    if set(years) == set(ERA_TO_YEAR.values()) and not nmax:
        return path
    with open(path) as f:
        content = json.load(f)
    out = {}
    for name, ds in content.items():
        if ds["metadata"].get("year") not in years:
            continue
        if nmax:
            ds = {**ds, "files": ds["files"][:nmax]}
        out[name] = ds
    tag = f"eras{''.join(data_eras)}" + ("" if is_data else (f"_max{nmax}files" if nmax else "_allfiles"))
    subset_dir = f"{localdir}/datasets/subsets"
    os.makedirs(subset_dir, exist_ok=True)
    subset_path = f"{subset_dir}/{sample}_2023_{tag}.json"
    with open(subset_path, "w") as f:
        json.dump(out, f, indent=4)
    return subset_path


WEIGHTS = ["genWeight", "lumi", "XS", "pileup",
           "sf_mu_id", "sf_mu_iso", "sf_mu_trigger",
           "sf_ele_id", "sf_ele_reco", "sf_ele_trigger"]
# The recoil derivation uses nominal histograms only: no weight variations (saves the up/down SF and
# pileup evaluations and the extra histogram fills). Set WITH_WEIGHT_VARIATIONS = True to restore them.
WITH_WEIGHT_VARIATIONS = False
WEIGHT_VARIATIONS = [w for w in WEIGHTS if w not in ("genWeight", "lumi", "XS")] if WITH_WEIGHT_VARIATIONS else []
variations = {"weights": {"common": {"inclusive": WEIGHT_VARIATIONS}}}
if WITH_SHAPE_VARIATIONS:
    variations["shape"] = {"common": {"inclusive": ["jet_calibration", "electron_scale_and_smearing", "muons_scale_and_resolution"]}}

# Recoil calibration (quantile mapping, arXiv:2509.12012 Sec. 8.2): q_T binning of the u_par / u_perp
# histograms (u_par stored as u_par + q_T, range -100..160: the response < 1 makes it positive-skewed).
# Last q_T edge 500 GeV; q_T > 500 -> overflow; q_T UNDERFLOW = events with NaN DeepMET (q_T set to -1).
RECOIL_QT_EDGES = [0, 10, 20, 30, 40, 50, 60, 80, 100, 125, 150, 200, 300, 500]
_QT_AX = Axis(coll="events", field="recoil_qt", type="variable", bins=RECOIL_QT_EDGES, label=r"$q_T$ [GeV]")
_NJ_AX = Axis(coll="events", field="nJetRecoil", bins=5, start=0, stop=5, label="N(jets)")   # 0,1,2,3,4; overflow = >= 5
_UPAR_AX = Axis(coll="events", field="recoil_upar_plus_qt", bins=130, start=-100, stop=160, label=r"$u_\parallel + q_T$ [GeV]")
_UPERP_AX = Axis(coll="events", field="recoil_uperp", bins=150, start=-150, stop=150, label=r"$u_\perp$ [GeV]")


def deepmet_xy_jsons(years):
    """xy-offset JSON per period (derive_deepmet_xy_corrections.py output of step 1); it
    is REQUIRED (step 1 must be done first)."""
    out = {}
    for y in years:
        p = f"{localdir}/output_METcorr_{y}/deepmet_xy/deepmet_xy_corrections_{y}.json"
        if not os.path.exists(p):
            raise FileNotFoundError(f"[METcorr_recoil_2023] {y}: no xy-offset JSON {p}: run step 1 "
                                    f"(config_METcorr_2023_*.py + derive_deepmet_xy_corrections.py) first")
        out[y] = p
        print(f"[METcorr_recoil_2023] {y}: recoil computed after the xy offset of {p}")
    return out


def make_cfg(data_eras):
    """Configurator for the given 2023 eras: ["C"] = 2023_preBPix, ["D"] = 2023_postBPix.
    The MC of a period is only processed with its era (each period's MC is normalised to
    that period's lumi)."""
    unknown = set(data_eras) - set(ERA_TO_YEAR)
    if unknown or not data_eras:
        raise ValueError(f"data_eras must be a non-empty subset of {sorted(ERA_TO_YEAR)}, got {data_eras}")
    years = [ERA_TO_YEAR[e] for e in data_eras]
    print(f"[METcorr_recoil_2023] eras {data_eras} -> {years}, lumi: "
          + ", ".join(f"{y} {parameters.lumi.picobarns[y]['tot']} pb-1" for y in years)
          + f", MC files per dataset: {MC_MAX_FILES or 'all'} (overrides: " + ", ".join(f"{k.split('_Tune')[0]} {v or 'all'}" for k, v in MC_MAX_FILES_PER_SAMPLE.items()) + ")")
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
        workflow_options={"deepmet_xy_json": deepmet_xy_jsons(years)},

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
        # xy-offset closure (the uncorrected versions are in step 1): flat phi; 1D only (fast)
        "deepmet_resolution_tune_xycorr":     HistConf([Axis(coll="DeepMETResolutionTuneXY", field="pt", bins=50, start=0, stop=250, label=r"DeepMET resolution tune (xy corr.) $p_T^{miss}$ [GeV]")]),
        "deepmet_resolution_tune_xycorr_phi": HistConf([Axis(coll="DeepMETResolutionTuneXY", field="phi", bins=32, start=-3.2, stop=3.2, label=r"DeepMET resolution tune (xy corr.) $\phi^{miss}$")]),

        # Recoil calibration inputs (Z->mumu, after the xy offset; nominal only)
        "recoil_qt": HistConf([Axis(coll="events", field="recoil_qt", bins=100, start=0, stop=500, label=r"$q_T(\mu\mu)$ [GeV]")]),
        "recoil_nJets": HistConf([_NJ_AX]),
        "recoil_upar_vs_qt":  HistConf([_QT_AX, _UPAR_AX], only_variations=["nominal"]),
        "recoil_uperp_vs_qt": HistConf([_QT_AX, _UPERP_AX], only_variations=["nominal"]),
        # alternative binning q_T x nJets (paper Sec. 8.4 uncertainty, and VBS-like phase space)
        "recoil_upar_vs_qt_nJets":  HistConf([_QT_AX, _NJ_AX, _UPAR_AX], only_variations=["nominal"]),
        "recoil_uperp_vs_qt_nJets": HistConf([_QT_AX, _NJ_AX, _UPERP_AX], only_variations=["nominal"]),
        },
    )
