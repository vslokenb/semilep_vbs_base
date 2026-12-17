# config_datamc_2023.py
# ---------------------------------------------------------------------------
# Basic data/MC checks for the Run 3 2023 skim (datasets/skimmed_2023.json).
# Mirrors the structure of config_validation.py, reduced to what 2023 actually
# supports. Deliberate differences from config_validation, each for a reason
# verified against the files/params rather than assumed:
#
#   * workflow_run3_2023 (not workflow_v9): Jet_puId and the Run 2 electron MVA
#     branch do not exist in Run 3 NanoAOD.
#   * params/object_preselection_run3_2023.yaml: electron id mvaIso_WP90,
#     no Jet puId block.
#   * params/classifiers.yaml is NOT loaded. The workflow guards the BDT block
#     with hasattr(self.params,'classifiers'), so omitting it skips evaluation
#     entirely -- the bdt_nov13 models are Run 2 trained and ask for features
#     that do not exist here.
#   * No SF_L1prefiring (L1PreFiringWeight_* absent in Run 3), no
#     sf_ele_trigger_run2, no sf_jet_puId, no fakelepton / fj_taggers /
#     qgtagging params (none of them define 2023).
#   * Data primary datasets are the Run 3 split streams EGamma0/1, Muon0/1.
#
# Weights are kept to the minimum needed for a meaningful data/MC comparison.
# Lepton SFs are available for 2023 and are listed below; drop them from
# `weights` if a correction file turns out to be missing for an era.
# ---------------------------------------------------------------------------
import os, cloudpickle
import numpy as np
import awkward as ak

from pocket_coffea.utils.configurator import Configurator
from pocket_coffea.lib.cut_functions import get_HLTsel, get_nPVgood, goldenJson, eventFlags
from pocket_coffea.lib.cut_definition import Cut
from pocket_coffea.parameters.cuts import passthrough
from pocket_coffea.parameters.histograms import HistConf, Axis
from pocket_coffea.lib.weights.common import common_weights
from pocket_coffea.lib.weights import WeightLambda
from pocket_coffea.lib.scale_factors import sf_pileup_reweight
from pocket_coffea.parameters import defaults

import workflow_run3_2023, custom_cut_functions
from workflow_run3_2023 import VBSSemileptonicProcessor
from custom_cut_functions import (
    nLepton_skim_cut,
    nJet_skim_cut,
    met_skim_cut,
    vbs_semileptonic_presel,
)

localdir = os.path.dirname(os.path.abspath(__file__))
cloudpickle.register_pickle_by_value(workflow_run3_2023)
cloudpickle.register_pickle_by_value(custom_cut_functions)

# --------------------------------------------------------------------------
# parameters
# --------------------------------------------------------------------------
default_parameters = defaults.get_default_parameters()
defaults.register_configuration_dir("config_dir", localdir)
parameters = defaults.merge_parameters_from_files(
    default_parameters,
    f"{localdir}/params/object_preselection_run3_2023.yaml",
    f"{localdir}/params/triggers.yaml",              # 2023 entries added
    f"{localdir}/params/plotting.yaml",
    f"{localdir}/params/jets_calibration.yaml",      # has 2023
    f"{localdir}/params/jets_calibration_2023_ak8.yaml",  # AK8 2023 variations
    f"{localdir}/params/lepton_scale_factors.yaml",  # has 2023
    f"{localdir}/params/jet_scale_factors.yaml",     # has 2023
    f"{localdir}/params/variations.yaml",            # has 2023
    # btagging WPs for 2023 come from the PocketCoffea defaults (btagging.yaml)
    update=True,
)

# Pileup: the PocketCoffea defaults already resolve 2023_preBPix / 2023_postBPix
# from CVMFS, so params/pileup.yaml (2017-only override) is deliberately not loaded.
PileupWeight = WeightLambda.wrap_func(
    name="PileupWeight",
    function=lambda params, metadata, events, size, shape_variations:
        sf_pileup_reweight(params, events, metadata["year"]),
    has_variations=True,
)

# --------------------------------------------------------------------------
# channel split (basic data/MC checks only need mu / e)
# --------------------------------------------------------------------------
def _lead_lepton_is(events, params, **kwargs):
    return np.abs(ak.firsts(events.LeptonGood.pdgId)) == params["pdgId"]

mu_channel = Cut(name="mu_channel", params={"pdgId": 13}, function=_lead_lepton_is)
el_channel = Cut(name="el_channel", params={"pdgId": 11}, function=_lead_lepton_is)

# --------------------------------------------------------------------------
cfg = Configurator(
    parameters=parameters,
    datasets={
        "jsons": [
            f"{localdir}/datasets/skimmed_2023.json",
        ],
        "filter": {
            "samples": [
                # ---- data (Run 3 split streams) ----
                "EGamma0", "EGamma1", "Muon0", "Muon1",
                # ---- MC ----
                "TTtoLNu2Q_TuneCP5_13p6TeV_powheg-pythia8",
                "TTto2L2Nu_TuneCP5_13p6TeV_powheg-pythia8",
                # NOTE: W+jets and DY are taken INCLUSIVE only. The skim also
                # contains 0J/1J/2J and PTLNu-binned versions of the same
                # processes; mixing them with the inclusive sample double
                # counts the phase space. Switch to the jet-binned set (and
                # drop the inclusive) if stitched samples are wanted later.
                "WtoLNu-2Jets_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
                "DYto2L-2Jets_MLL-50_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
                "DYto2L-2Jets_MLL-10to50_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
                "TWminustoLNu2Q_TuneCP5_13p6TeV_powheg-pythia8",
                "TbarWplustoLNu2Q_TuneCP5_13p6TeV_powheg-pythia8",
                "TWminusto2L2Nu_TuneCP5_13p6TeV_powheg-pythia8",
                "TbarWplusto2L2Nu_TuneCP5_13p6TeV_powheg-pythia8",
                "TBbarQ_t-channel_4FS_TuneCP5_13p6TeV_powheg-madspin-pythia8",
                "TbarBQ_t-channel_4FS_TuneCP5_13p6TeV_powheg-madspin-pythia8",
                "VBFtoLNu_TuneCP5_13p6TeV_madgraph-pythia8",
                "WGtoLNuG-1Jets_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
                "WWW_4F_TuneCP5_13p6TeV_amcatnlo-madspin-pythia8",
                "WWZ_4F_TuneCP5_13p6TeV_amcatnlo-pythia8",
                "WZZ_TuneCP5_13p6TeV_amcatnlo-pythia8",
                "ZZZ_TuneCP5_13p6TeV_amcatnlo-pythia8",
            ],
            "year": ["2023_preBPix", "2023_postBPix"],
        },
    },

    workflow=VBSSemileptonicProcessor,

    skim=[
        get_nPVgood(1),
        eventFlags,
        goldenJson,
        nLepton_skim_cut,
        nJet_skim_cut,
        met_skim_cut,
        get_HLTsel(primaryDatasets=["EGamma0", "EGamma1", "Muon0", "Muon1"]),
    ],

    preselections=[vbs_semileptonic_presel],

    categories={
        "baseline":   [passthrough],
        "mu_channel": [mu_channel],
        "el_channel": [el_channel],
    },

    weights_classes=common_weights,

    weights={
        "common": {
            # genWeight * lumi * XS, plus pileup reweighting and the lepton
            # efficiency SFs. All of these resolve for 2023_preBPix/postBPix:
            #   pileup       -> LUM Collisions2023 eraBC / eraD puWeights
            #   sf_ele_reco  -> EGM electron.json.gz, RecoBelow20/20to75/Above75
            #   sf_ele_id    -> EGM electron.json.gz, mvaIso_WP90 -> wp90iso
            #   sf_ele_trigger -> EGM electronHlt.json.gz, HLT_SF_Ele30_MVAiso80ID
            #   sf_mu_id     -> MUO muon_Z.json.gz, NUM_TightID_DEN_TrackerMuons
            #   sf_mu_iso    -> MUO muon_Z.json.gz, NUM_LoosePFIso_DEN_TightID
            #   sf_mu_trigger-> MUO muon_Z.json.gz, NUM_IsoMu24_DEN_CutBasedIdTight_and_PFIsoTight
            # b-tag SFs stay off: the preselection applies no b-veto
            # (apply_b_veto=False), so a b-tag SF would reweight on a cut that
            # is not made.
            "inclusive": [
                "genWeight", "lumi", "XS",
                "pileup",
                "sf_ele_reco", "sf_ele_id", "sf_ele_trigger",
                "sf_mu_id", "sf_mu_iso", "sf_mu_trigger",
            ],
        },
        "bysample": {},
    },

    # No weight variations for the closure check.
    variations={"weights": {"common": {"inclusive": []}, "bysample": {}}},

    variables={
        # ---- event-level ----
        "nJets":       HistConf([Axis(coll="events", field="nJetGood",  bins=12, start=0,  stop=12,  label="N jets")]),
        "nFatJets":    HistConf([Axis(coll="events", field="nFatJetGood", bins=5, start=0,  stop=5,   label="N fatjets")]),
        "mt_w_lep":    HistConf([Axis(coll="events", field="mt_w_leptonic", bins=40, start=0, stop=200, label="m$_{T}$(W$_{lep}$) [GeV]")]),
        # ---- MET ----
        "met":         HistConf([Axis(coll="MET",      field="pt",  bins=40, start=0, stop=400, label="PF MET [GeV]")]),
        "puppimet":    HistConf([Axis(coll="PuppiMET", field="pt",  bins=40, start=0, stop=400, label="Puppi MET [GeV]")]),
        "puppimet_phi":HistConf([Axis(coll="PuppiMET", field="phi", bins=32, start=-3.2, stop=3.2, label="Puppi MET $\\phi$")]),
        # ---- DeepMET: this is what the selection actually cuts on (met_skim,
        # the preselection met_pt cut and mt_w_leptonic all use
        # DeepMETResolutionTune), so it is the MET flavour to judge closure on.
        "deepmet_res_pt":   HistConf([Axis(coll="DeepMETResolutionTune", field="pt",  bins=50, start=0, stop=250, label="DeepMET ResolutionTune p$_{T}^{miss}$ [GeV]")]),
        "deepmet_res_phi":  HistConf([Axis(coll="DeepMETResolutionTune", field="phi", bins=50, start=-4, stop=4,  label="DeepMET ResolutionTune $\\phi^{miss}$")]),
        "deepmet_resp_pt":  HistConf([Axis(coll="DeepMETResponseTune",   field="pt",  bins=50, start=0, stop=250, label="DeepMET ResponseTune p$_{T}^{miss}$ [GeV]")]),
        "deepmet_resp_phi": HistConf([Axis(coll="DeepMETResponseTune",   field="phi", bins=50, start=-4, stop=4,  label="DeepMET ResponseTune $\\phi^{miss}$")]),
        # ---- leading lepton ----
        "lep_pt":      HistConf([Axis(coll="LeptonGood", field="pt",  bins=40, start=0,    stop=400, pos=0, label="lepton p$_{T}$ [GeV]")]),
        "lep_eta":     HistConf([Axis(coll="LeptonGood", field="eta", bins=30, start=-3,   stop=3,   pos=0, label="lepton $\\eta$")]),
        "lep_phi":     HistConf([Axis(coll="LeptonGood", field="phi", bins=32, start=-3.2, stop=3.2, pos=0, label="lepton $\\phi$")]),
        # ---- jets ----
        "jet_pt":      HistConf([Axis(coll="JetGood", field="pt",  bins=40, start=0,    stop=600, label="jet p$_{T}$ [GeV]")]),
        "jet_eta":     HistConf([Axis(coll="JetGood", field="eta", bins=40, start=-5,   stop=5,   label="jet $\\eta$")]),
        "lead_jet_pt": HistConf([Axis(coll="JetGood", field="pt",  bins=40, start=0,    stop=800, pos=0, label="leading jet p$_{T}$ [GeV]")]),
        "lead_jet_eta":HistConf([Axis(coll="JetGood", field="eta", bins=40, start=-5,   stop=5,   pos=0, label="leading jet $\\eta$")]),
        # ---- VBS pair ----
        "mjj_vbs":     HistConf([Axis(coll="vbsjets", field="mass",      bins=40, start=0, stop=2500, label="m$_{jj}$(VBS) [GeV]")]),
        "deta_vbs":    HistConf([Axis(coll="vbsjets", field="delta_eta", bins=35, start=0, stop=7,    label="$\\Delta\\eta_{jj}$(VBS)")]),
    },
)
