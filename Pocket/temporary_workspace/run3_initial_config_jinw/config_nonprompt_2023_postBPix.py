# config_nonprompt_2023_postBPix.py  (2026-12-16: copy of config_nonprompt_2023_preBPix.py with YEAR = 2023_postBPix, DATA_ERA = D;
#   everything else identical -- postBPix DeepMET maps are picked up through YEAR)
#
# Fake-rate (nonprompt) MEASUREMENT for 2023 postBPix (Run2023D, Run3Summer23BPix MC, NanoAODv12).
# Mirrors config_nonprompt_2024.py (Jin) as closely as possible: same skim list, preselection,
# QCD-enriched categories (recoil jet pT 30/35/40/45, >=3 jets, corrected DeepMET-res < 30,
# mT(loose lepton) < 30), same weights (lepton SFs on the LOOSE leptons, no sf_mu_iso, no
# variations) and the same histograms (loose/tight e/mu pT, eta, phi, pT x eta).
# Output feeds compute_fake_rate_coffea.py / compute_fakelepton_weights_coffea.py / coffea_to_root.py,
# as in 2024.
#
# Deviations from config_nonprompt_2024.py, each forced by 2023 or by the task:
#   workflow      workflow_evaluate_2023.py (Jin's 2023 copy of workflow_evaluate_2024.py: same
#                 objects / fields; the tagger SFs it drops are not used here)
#   DeepMET       2023 scheme = xy offset + MC hadronic-recoil quantile map (2024: xy + MC smearing);
#                 files from Jin (output_METcorr_2023_preBPix, output_METcorr_recoil_2023_preBPix), as
#                 in config_semilep_evaluateMC_2023_preBPix.py; no replace_met (as 2024: the QCD cut
#                 uses DeepMETResolutionTuneCorr explicitly).
#                 NB: the recoil map subtracts LeptonGood (tight) from the MET to get the hadronic
#                 recoil; for loose-not-tight events LeptonGood is empty (Jin's 2023 code path).
#   params        params_2023nonprompt.yaml (2023 loose-lepton SF names; lumi/PU/JERC from defaults)
#   samples       2023 equivalents of the 2024 list: W 0J/1J/2J and DY MLL-10to50 + MLL-50 0J/1J/2J
#                 (jet-binned, complete, no stitching; 2023 has no flavour-split W/DY); tW split by decay;
#                 no TBbarto2Q s-channel in 2023. Data Muon0/1 + EGamma0/1 era C are INCLUDED
#                 (config_nonprompt_2024.py had them commented out of SAMPLES; an FR needs data).
#   cut functions custom_cut_functions_nonprompt_2023.py = verbatim copies (AST-identical) of the
#                 2024 config's imports, plus a diagnostic lnujj-skim tag (smoke test only).
#   input         NONPROMPT_INPUT=unskimmed (default, = 2024: per-sample unskimmed NanoAOD jsons
#                 datasets/<sample>_2023.json) or =skimmed (datasets/skimmed_dataset_definition_hadd_2023.json,
#                 the lnujj skim). ZZZ has no unskimmed 2023 json -> taken from the skimmed json in both modes.
#   DeepMET check two extra histograms (not in 2024), deepmet_resolution_tune_corr / _raw: the corrected
#                 DeepMET used by the QCD cut and the uncorrected one. select_QCD_CR silently falls back to the
#                 uncorrected DeepMET if DeepMETResolutionTuneCorr is missing; filling _corr makes that fail loudly.
#                 The user asked (2026-12-10) to keep the DeepMET calibrations/corrections ON for the FR.
#   reads         NONPROMPT_XCACHE=1 (default): global-redirector files are read via root://xcache.cms.rcac.purdue.edu/
#   diagnostic    NONPROMPT_SKIMDIAG=1 adds the lnujj-skim tag (a skim step that keeps every event) and an
#                 "<category>_inskim" copy of each QCD category: on UNSKIMMED input,
#                 N(_inskim)/N(category) = fraction of the FR region the skimmed input would keep.
#
# Requires the latest_poco PocketCoffea (2023 JER SF format: get_jersmear_SFunc).
import os, cloudpickle
from pocket_coffea.utils.configurator import Configurator
from pocket_coffea.lib.cut_functions import get_nPVgood, goldenJson, eventFlags, get_JetVetoMap
from pocket_coffea.parameters.cuts import passthrough
from pocket_coffea.parameters.histograms import HistConf, Axis
from pocket_coffea.lib.weights.common import common_weights
from pocket_coffea.lib.weights.common.weights_run3 import SF_ele_trigger
from pocket_coffea.parameters import defaults
import json

import workflow_evaluate_2023, deepmet_corrections, custom_cut_functions_nonprompt_2023
from workflow_evaluate_2023 import VBSSemileptonicProcessor
from custom_cut_functions_nonprompt_2023 import (
    nLepton_skim_cut,
    trigger_pd_overlap_cut,
    qcd_enriched_cut_35_deepmet_resolution_3j,
    qcd_enriched_cut_30_deepmet_resolution_3j,
    qcd_enriched_cut_40_deepmet_resolution_3j,
    qcd_enriched_cut_45_deepmet_resolution_3j,
    lnujj_skim_tag_cut,
    in_lnujj_skim_cut,
)

for _mod in (workflow_evaluate_2023, deepmet_corrections, custom_cut_functions_nonprompt_2023):
    cloudpickle.register_pickle_by_value(_mod)

localdir = os.path.dirname(os.path.abspath(__file__))

YEAR = "2023_postBPix"
DATA_ERA = "D"
INPUT = os.environ.get("NONPROMPT_INPUT", "unskimmed")        # unskimmed (= 2024) | skimmed
SKIM_DIAGNOSTIC = os.environ.get("NONPROMPT_SKIMDIAG", "0") == "1"
if INPUT not in ("unskimmed", "skimmed"):
    raise ValueError(f"NONPROMPT_INPUT={INPUT}: use unskimmed or skimmed")

DEEPMET_CORRECTIONS = {YEAR: {
    "xy_json": f"{localdir}/output_METcorr_{YEAR}/deepmet_xy/deepmet_xy_corrections_{YEAR}.json",
    "recoil_json": f"{localdir}/output_METcorr_recoil_{YEAR}/deepmet_recoil_v2/deepmet_recoil_nominal_{YEAR}.json",
}}
for _f in ("xy_json", "recoil_json"):
    if not os.path.exists(DEEPMET_CORRECTIONS[YEAR][_f]):
        raise FileNotFoundError(f"DeepMET correction file missing: {DEEPMET_CORRECTIONS[YEAR][_f]}")

default_parameters = defaults.get_default_parameters()
defaults.register_configuration_dir("config_dir", localdir + "/params")

parameters = defaults.merge_parameters_from_files(
    default_parameters,
    f"{localdir}/params/object_preselection_run3_invertlepton.yaml",
    f"{localdir}/params/triggers.yaml",
    f"{localdir}/params/plotting.yaml",
    f"{localdir}/params/jets_calibration.yaml",
    f"{localdir}/params/params_2023nonprompt.yaml",   # lepton SFs on the loose leptons
    update=True,
)

TAIL = "_TuneCP5_13p6TeV_amcatnloFXFX-pythia8"
DY_SAMPLES = [f"DYto2L-2Jets_MLL-10to50{TAIL}"] + [f"DYto2L-2Jets_MLL-50_{j}J{TAIL}" for j in (0, 1, 2)]
# Jet-binned W+jets (0J/1J/2J): complete and non-overlapping, no pT stitching needed (as 2024)
W_SAMPLES = [f"WtoLNu-2Jets_{j}J{TAIL}" for j in (0, 1, 2)]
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
SKIMMED_ONLY = {"ZZZ_TuneCP5_13p6TeV_amcatnlo-pythia8"}      # no unskimmed 2023 json

SAMPLES = DY_SAMPLES + W_SAMPLES + TOP_SAMPLES + OTHER_BKG_SAMPLES + DATA_SAMPLES

# Unskimmed files are listed with the global redirector; read them through the Purdue XCache instead
# (user, 2026-12-10). The private FNAL skim (cmseos.fnal.gov, ZZZ / skimmed mode) is not served by XCache.
XCACHE = os.environ.get("NONPROMPT_XCACHE", "1") == "1"
_GLOBAL_REDIRECTOR = "root://cms-xrd-global.cern.ch/"
_XCACHE_REDIRECTOR = "root://xcache.cms.rcac.purdue.edu/"
MC_MAX_FILES = int(os.environ.get("NONPROMPT_MC_MAX_FILES", "0"))   # 0 = all files (as 2024)
SKIMMED_JSON = f"{localdir}/datasets/skimmed_dataset_definition_hadd_2023.json"


def _dataset_json(sample):
    """Dataset JSON for a sample, restricted to YEAR (data: DATA_ERA) / MC_MAX_FILES.
    Restricted copies go to datasets/subsets/ (the original JSONs are never modified)."""
    is_data = sample in DATA_SAMPLES
    from_skim = INPUT == "skimmed" or sample in SKIMMED_ONLY
    path = SKIMMED_JSON if from_skim else f"{localdir}/datasets/{sample}_2023.json"
    with open(path) as f:
        content = json.load(f)
    out = {}
    for name, ds in content.items():
        md = ds["metadata"]
        if md.get("year") != YEAR or md.get("sample") != sample:
            continue
        if is_data and md.get("era") != DATA_ERA:
            continue
        if not is_data and MC_MAX_FILES:
            ds = {**ds, "files": ds["files"][:MC_MAX_FILES]}
        if XCACHE:
            ds = {**ds, "files": [f.replace(_GLOBAL_REDIRECTOR, _XCACHE_REDIRECTOR, 1) for f in ds["files"]]}
        out[name] = ds
    if not out:
        raise ValueError(f"{sample}: nothing for {YEAR} in {path}")
    tag = ("skim" if from_skim else "unskim") + (f"_max{MC_MAX_FILES}files" if (MC_MAX_FILES and not is_data) else "")
    subset_dir = f"{localdir}/datasets/subsets"
    os.makedirs(subset_dir, exist_ok=True)
    subset_path = f"{subset_dir}/nonprompt_{sample}_{YEAR}_{tag}.json"
    with open(subset_path, "w") as f:
        json.dump(out, f, indent=4)
    return subset_path


SKIM = [
    get_nPVgood(1),    # nPV>0
    eventFlags,        # PileupID
    goldenJson,
    nLepton_skim_cut,
    trigger_pd_overlap_cut,   # IsoMu24 / Ele30_WPTight_Gsf, Muon-EGamma overlap removed in data
    get_JetVetoMap(),
]
CATEGORIES = {
    "baseline": [passthrough],
    "qcd_enriched_30_deepmet_resolution_3j": [qcd_enriched_cut_30_deepmet_resolution_3j],
    "qcd_enriched_35_deepmet_resolution_3j": [qcd_enriched_cut_35_deepmet_resolution_3j],
    "qcd_enriched_40_deepmet_resolution_3j": [qcd_enriched_cut_40_deepmet_resolution_3j],
    "qcd_enriched_45_deepmet_resolution_3j": [qcd_enriched_cut_45_deepmet_resolution_3j],
}
if SKIM_DIAGNOSTIC:
    SKIM = [lnujj_skim_tag_cut] + SKIM          # keeps every event; tags on raw NanoAOD
    CATEGORIES.update({f"{k}_inskim": v + [in_lnujj_skim_cut] for k, v in list(CATEGORIES.items())})

_ETA = [-2.4, -2.15, -1.8, -1.479, -1., -0.5, 0., 0.5, 1., 1.479, 1.8, 2.15, 2.4]
_PT_E = [35, 40, 45, 50, 55, 60, 70, 100]
_PT_MU = [26, 28, 30, 32, 35, 40, 45, 55, 100]

cfg = Configurator(
    parameters=parameters,
    datasets={
        "jsons": [_dataset_json(s) for s in SAMPLES],
        "filter": {
            "samples": SAMPLES,
            "year": [YEAR],
        },
    },
    workflow=VBSSemileptonicProcessor,
    workflow_options={"deepmet_corrections": DEEPMET_CORRECTIONS},

    skim=SKIM,

    # 2) preselections
    preselections=[passthrough],

    categories=CATEGORIES,

    weights_classes=common_weights + [SF_ele_trigger],
    # No sf_mu_iso: the loose muons (MuonLoose) have no isolation cut (as 2024)
    weights={"common": {"inclusive": ["lumi", "XS", "pileup", "genWeight", "sf_mu_id", "sf_ele_id", "sf_ele_reco", "sf_mu_trigger", "sf_ele_trigger"]}},
    variations={"weights": {"common": {"inclusive": []}}},

    variables={
        "deepmet_resolution_tune_corr": HistConf([Axis(coll="DeepMETResolutionTuneCorr", field="pt", bins=50, start=0, stop=250, label="DeepMET res. tune corrected $p_T^{miss}$ [GeV]")]),
        "deepmet_resolution_tune_raw": HistConf([Axis(coll="DeepMETResolutionTune", field="pt", bins=50, start=0, stop=250, label="DeepMET res. tune uncorrected $p_T^{miss}$ [GeV]")]),
        "electron_loose_pt": HistConf([Axis(coll="ElectronLoose", field="pt", bins=_PT_E, label="loose electrons $p_T$")]),
        "electron_loose_eta": HistConf([Axis(coll="ElectronLoose", field="eta", bins=_ETA, label="loose electrons $\\eta$")]),
        "electron_loose_phi": HistConf([Axis(coll="ElectronLoose", field="phi", bins=32, start=-3.1416, stop=3.1416, label="loose electrons $\\phi$")]),
        "electron_loose_pt_eta": HistConf([
            Axis(coll="ElectronLoose", field="pt", bins=_PT_E, label="loose electrons $p_T$"),
            Axis(coll="ElectronLoose", field="eta", bins=_ETA, label="loose electrons $\\eta$")]),
        "electron_tight_pt": HistConf([Axis(coll="ElectronGood", field="pt", bins=_PT_E, label="tight electrons $p_T$")]),
        "electron_tight_eta": HistConf([Axis(coll="ElectronGood", field="eta", bins=_ETA, label="tight electrons $\\eta$")]),
        "electron_tight_phi": HistConf([Axis(coll="ElectronGood", field="phi", bins=32, start=-3.1416, stop=3.1416, label="tight electrons $\\phi$")]),
        "electron_tight_pt_eta": HistConf([
            Axis(coll="ElectronGood", field="pt", bins=_PT_E, label="tight electrons $p_T$"),
            Axis(coll="ElectronGood", field="eta", bins=_ETA, label="tight electrons $\\eta$")]),

        "muon_loose_pt": HistConf([Axis(coll="MuonLoose", field="pt", bins=_PT_MU, label="loose muons $p_T$")]),
        "muon_loose_eta": HistConf([Axis(coll="MuonLoose", field="eta", bins=_ETA, label="loose muons $\\eta$")]),
        "muon_loose_phi": HistConf([Axis(coll="MuonLoose", field="phi", bins=32, start=-3.1416, stop=3.1416, label="loose muons $\\phi$")]),
        "muon_loose_pt_eta": HistConf([
            Axis(coll="MuonLoose", field="pt", bins=_PT_MU, label="loose muons $p_T$"),
            Axis(coll="MuonLoose", field="eta", bins=_ETA, label="loose muons $\\eta$")]),
        "muon_tight_pt": HistConf([Axis(coll="MuonGood", field="pt", bins=_PT_MU, label="tight muons $p_T$")]),
        "muon_tight_eta": HistConf([Axis(coll="MuonGood", field="eta", bins=_ETA, label="tight muons $\\eta$")]),
        "muon_tight_phi": HistConf([Axis(coll="MuonGood", field="phi", bins=32, start=-3.1416, stop=3.1416, label="tight muons $\\phi$")]),
        "muon_tight_pt_eta": HistConf([
            Axis(coll="MuonGood", field="pt", bins=_PT_MU, label="tight muons $p_T$"),
            Axis(coll="MuonGood", field="eta", bins=_ETA, label="tight muons $\\eta$")]),
    },
)
