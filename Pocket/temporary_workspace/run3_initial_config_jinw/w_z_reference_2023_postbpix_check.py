# w_z_reference_2023_postbpix_check.py (2026-12-16) -- copy of w_z_reference_2023_common.py for the postBPix DeepMET
# applicability check (user): W and Z reference regions on UNSKIMMED inputs, uncorrected vs corrected DeepMET, with the
# correction maps taken from DEEPMET_CORR_FROM (the period whose xy + recoil maps are applied; default = the data period).
# Changes vs the common module: leading backgrounds only (user: W+jets binned 0J/1J/2J, DY MLL-10to50 + MLL-50 0J/1J/2J,
# ttbar semi/dileptonic -- the inclusive W/DY jsons of the original do not exist locally); DEEPMET_CORR_FROM switch.
#
# w_z_reference_2023_common.py
#
# Shared definitions of the 2023 W+jets / DY reference check, used by
#   config_W_Z_reference_2023_preBPix.py   (Run2023C,  Run3Summer23     MC)
#   config_W_Z_reference_2023_postBPix.py  (Run2023D,  Run3Summer23BPix MC)
# make_cfg(eras) builds the Configurator for one period (or both).
#
# 2023 version of config_W_Z_reference_2024_v10.py (same workflow, objects, selections,
# weights and histograms). The wjets_*_reference categories and the uncorrected histograms use the
# uncorrected DeepMET resolution tune. With USE_DEEPMET_CORRECTIONS (default since 2026-12-09) the
# corrected DeepMET (DeepMETResolutionTuneCorr, deepmet_corrections.recoil_corrected_deepmet) is added:
#   1. xy offset vs npvsGood, data and MC  (output_METcorr_<year>/deepmet_xy, config_METcorr_2023_*)
#   2. MC only: hadronic-recoil quantile mapping in q_T x nJets (output_METcorr_recoil_<year>/deepmet_recoil_v2,
#      config_METcorr_recoil_2023_* + derive_deepmet_recoil.py; README_deepmet_recoil_recipe.md)
# used by the *_corr histograms and the wjets_*_reference_corrMET categories (MET cut on the corrected MET).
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
import workflow_evaluate_2023, deepmet_corrections, custom_cut_functions, custom_cut_functions_2024
from workflow_evaluate_2023 import VBSSemileptonicProcessor
from custom_cut_functions_2024 import trigger_pd_overlap_cut, wjets_corrmet_sel, wjets_e_corrmet_sel, wjets_mu_corrmet_sel
from custom_cut_functions import (
    nLepton_skim_cut,
    zjets_sel,
    zjets_e_sel,
    zjets_mu_sel,
    wjets_sel,
    wjets_e_sel,
    wjets_mu_sel,
)

for _mod in (workflow_evaluate_2023, deepmet_corrections, custom_cut_functions, custom_cut_functions_2024):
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
DY_SAMPLES = [f"DYto2L-2Jets_MLL-10to50{TAIL}"] + [f"DYto2L-2Jets_MLL-50_{j}J{TAIL}" for j in (0, 1, 2)]
W_SAMPLES = [f"WtoLNu-2Jets_{j}J{TAIL}" for j in (0, 1, 2)]
TOP_SAMPLES = ["TTtoLNu2Q_TuneCP5_13p6TeV_powheg-pythia8", "TTto2L2Nu_TuneCP5_13p6TeV_powheg-pythia8"]
OTHER_BKG_SAMPLES = []   # rare processes dropped (user)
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
    subset_path = f"{subset_dir}/wzcheck_{sample}_2023_{tag}.json"
    with open(subset_path, "w") as f:
        json.dump(out, f, indent=4)
    return subset_path


########################################################################
# DeepMET corrections per period (see header). RECOIL_MAP selects the recoil map of
# derive_deepmet_recoil.py: "nominal" or a variation (bkgUp, bkgDown, pchip, dgauss, qtonly).
########################################################################
USE_DEEPMET_CORRECTIONS = True
RECOIL_VERSION = "deepmet_recoil_v2"
RECOIL_MAP = "nominal"


DEEPMET_CORR_FROM = None   # set by the config: period whose maps are applied (None = the data period itself)


def deepmet_corrections(years):
    out = {}
    for y in years:
        src = DEEPMET_CORR_FROM or y
        xy = f"{localdir}/output_METcorr_{src}/deepmet_xy/deepmet_xy_corrections_{src}.json"
        rc = f"{localdir}/output_METcorr_recoil_{src}/{RECOIL_VERSION}/deepmet_recoil_{RECOIL_MAP}_{src}.json"
        for f in (xy, rc):
            if not os.path.exists(f):
                raise FileNotFoundError(f"DeepMET correction file missing: {f}")
        out[y] = {"xy_json": xy, "recoil_json": rc}
        print(f"[W_Z_postbpix_check] {y} corrected with {src} maps: xy {xy}, recoil {rc}")
    return out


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
        workflow_options={"deepmet_corrections": deepmet_corrections(years)} if USE_DEEPMET_CORRECTIONS else {},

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
            "baseline": [passthrough],
            "wjets_reference": [wjets_sel],
            "wjets_e_reference": [wjets_e_sel],
            "wjets_mu_reference": [wjets_mu_sel],
            **({"wjets_reference_corrMET": [wjets_corrmet_sel],
                "wjets_e_reference_corrMET": [wjets_e_corrmet_sel],
                "wjets_mu_reference_corrMET": [wjets_mu_corrmet_sel]} if USE_DEEPMET_CORRECTIONS else {}),
            "zjets_reference": [zjets_sel],
            "zjets_e_reference": [zjets_e_sel],
            "zjets_mu_reference": [zjets_mu_sel],
        },

        weights_classes=common_weights + [SF_ele_trigger],
        weights={"common": {"inclusive": WEIGHTS}},
        variations=variations,

        variables={
            "nJets":      HistConf([Axis(coll="events", field="nJetGood", bins=12, start=0, stop=12, label="N(jets)")]),
            "nBJetTight":     HistConf([Axis(coll="events", field="nBJetTight", bins=8, start=0, stop=8, label="N(b jets PNet tight)")]),
            "nBJetLoose":    HistConf([Axis(coll="events", field="nBJetLoose", bins=8, start=0, stop=8, label="N(b jets PNet loose)")]),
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

            # MET and mT (uncorrected DeepMET; NanoAODv12 has MET, not PFMET)
            "puppimet":        HistConf([Axis(coll="PuppiMET", field="pt", bins=50, start=0, stop=250, label=r"PUPPI $p_T^{miss}$ [GeV]")]),
            "puppimet_phi":    HistConf([Axis(coll="PuppiMET", field="phi", bins=32, start=-3.2, stop=3.2, label=r"PUPPI $\phi^{miss}$")]),
            "pfmet":           HistConf([Axis(coll="MET", field="pt", bins=50, start=0, stop=250, label=r"PF $p_T^{miss}$ [GeV]")]),
            "deepmet_resolution_tune":     HistConf([Axis(coll="DeepMETResolutionTune", field="pt", bins=50, start=0, stop=250, label=r"DeepMET resolution tune $p_T^{miss}$ [GeV]")]),
            "deepmet_resolution_tune_phi": HistConf([Axis(coll="DeepMETResolutionTune", field="phi", bins=32, start=-3.2, stop=3.2, label=r"DeepMET resolution tune $\phi^{miss}$")]),
            "mt_w_lep":   HistConf([Axis(coll="events", field="mt_w_leptonic", bins=40, start=0, stop=200, label=r"$m_T(W_{lep})$ (PUPPI) [GeV]")]),
            "mt_w_lep_deepresolution": HistConf([Axis(coll="events", field="mt_w_leptonic_deepMET_resolutiontune", bins=40, start=0, stop=200, label=r"$m_T(W_{lep})$ (DeepMET resolution tune) [GeV]")]),
            # corrected DeepMET (xy offset + MC recoil calibration), only with USE_DEEPMET_CORRECTIONS
            **({"deepmet_resolution_tune_corr":     HistConf([Axis(coll="DeepMETResolutionTuneCorr", field="pt", bins=50, start=0, stop=250, label=r"DeepMET res. tune corr. $p_T^{miss}$ [GeV]")]),
                "deepmet_resolution_tune_corr_phi": HistConf([Axis(coll="DeepMETResolutionTuneCorr", field="phi", bins=32, start=-3.2, stop=3.2, label=r"DeepMET res. tune corr. $\phi^{miss}$")]),
                "mt_w_lep_deepresolution_corr": HistConf([Axis(coll="events", field="mt_w_leptonic_deepMET_resolutiontune_corr", bins=40, start=0, stop=200, label=r"$m_T(W_{lep})$ (DeepMET res. tune corr.) [GeV]")]),
                "nJetRecoil": HistConf([Axis(coll="events", field="nJetRecoil", bins=8, start=0, stop=8, label="N(jets) of the recoil calibration")]),
               } if USE_DEEPMET_CORRECTIONS else {}),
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
            # NanoAODv12 has no UParT: the 2023 default b tagger (params.btagging) is PNet
            "PNetB_jet1":    HistConf([Axis(coll="jet1", field="btagPNetB", bins=40, start=0, stop=1, label=r"ParticleNet B$(j_1)$")]),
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
