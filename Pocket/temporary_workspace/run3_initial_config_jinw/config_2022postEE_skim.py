# config_2022postEE_skim.py
#
# 2022 postEE re-skim (v2), same skim as config_2024_skim.py / config_2023_skim.py.
#
# Why: the v1 2022 postEE skim (lnujj/semilep_vbs_skim_run3/<sample>_2022_postEE) required
# any muon with pT > 30 GeV (or electron pT > 35), while the analysis preselection takes
# muons from 26 GeV -> ~3.5% of preselected ttbar (5.9% of the mu channel) and ~1% of
# high-pT W+jets were lost. nLepton_eventskim_cut now cuts mu pT > 26 GeV, e pT > 35 GeV,
# |eta| < 2.4, no ID (as the 2024 v2 skim).
#
# Inputs (original, unskimmed files):
#   45 background MC  datasets/skiminput_2022postEE/<sample>.json
#                     (make_dataset_definitions_2022postEE_skim.py + pocket-coffea
#                      build-datasets; same samples, xsec and event counts as the v1 skim)
#   ssWW EWK + QCD    datasets/ssWWunpolarized{,_QCD}_...json: the generator-bug-fixed
#                     private samples (phys_smp/jinw/ssWWunpolarized{,_QCD}_fix_merged)
#   data              datasets/{Muon,EGamma}.json, eras E, F, G (year filter 2022_postEE)
# The other private signal / QCD-VV samples (osWW, WZ) were never skimmed in 2022 and are
# read unskimmed by the analysis configs; uncomment them below to skim them too.
#
# Output: root://cmseos.fnal.gov//eos/uscms/store/group/lnujj/semilep_vbs_skim_run3_v2/
# (same area as the 2024 v2 skim, directories are <dataset>_2022_postEE; the v1 2022 skim in
# semilep_vbs_skim_run3/ is left untouched). After hadd, update the per-sample production
# jsons with update_datasets_2022postEE_skim.py.
import os, cloudpickle
from pocket_coffea.utils.configurator import Configurator
from pocket_coffea.lib.cut_functions import get_HLTsel, get_nPVgood, goldenJson, eventFlags
from pocket_coffea.parameters.cuts import passthrough
from pocket_coffea.parameters import defaults

import workflow_skim, custom_cut_functions
from workflow_skim import VBSSemileptonicProcessor
from custom_cut_functions import (
    nLepton_eventskim_cut,   # >=1 e (pT>35) or mu (pT>26), |eta|<2.4
    nJet_eventskim_cut,      # N(AK4, pT>30, |eta|<4.7) + N(AK8, pT>200, |eta|<2.4) >= 3
)
from make_dataset_definitions_2022postEE_skim import SAMPLES as BKG_SAMPLES

cloudpickle.register_pickle_by_value(workflow_skim)
cloudpickle.register_pickle_by_value(custom_cut_functions)

localdir = os.path.dirname(os.path.abspath(__file__))
YEAR = "2022_postEE"
_T = "_TuneCP5_13p6TeV_amcatnloFXFX-pythia8"

PRIVATE_SAMPLES = [
    f"ssWWunpolarized{_T}",
    f"ssWWunpolarized_QCD{_T}",
    # not skimmed in v1 either (read unskimmed by the analysis configs):
    # f"osWWunpolarized_Wptojj_Wmtolv{_T}", f"osWWunpolarized_Wptolv_Wmtojj{_T}",
    # f"WZunpolarized_Wmtolv_Ztojj{_T}", f"WZunpolarized_Wptolv_Ztojj{_T}",
    # f"osWWunpolarized_Wptojj_Wmtolv_QCD{_T}", f"osWWunpolarized_Wptolv_Wmtojj_QCD{_T}",
    # f"WZunpolarized_Wmtolv_Ztojj_QCD{_T}", f"WZunpolarized_Wptolv_Ztojj_QCD{_T}",
]
DATA_SAMPLES = ["Muon", "EGamma"]

default_parameters = defaults.get_default_parameters()
defaults.register_configuration_dir("config_dir", localdir + "/params")
parameters = defaults.merge_parameters_from_files(
    default_parameters,
    f"{localdir}/params/object_preselection_run3.yaml",
    f"{localdir}/params/triggers.yaml",
    f"{localdir}/params/plotting.yaml",
    f"{localdir}/params/jets_calibration.yaml",
    update=True,
)

cfg = Configurator(
    parameters=parameters,
    datasets={
        "jsons": [f"{localdir}/datasets/skiminput_2022postEE/{s}.json" for s in BKG_SAMPLES]
                 + [f"{localdir}/datasets/{s}.json" for s in PRIVATE_SAMPLES]
                 + [f"{localdir}/datasets/{s}.json" for s in DATA_SAMPLES],
        "filter": {
            "samples": BKG_SAMPLES + PRIVATE_SAMPLES + DATA_SAMPLES,
            "year": [YEAR],
        },
    },

    workflow=VBSSemileptonicProcessor,

    # Skim: loose cuts applied before the NanoAOD files are written out (AND of all).
    # Inclusive enough for every downstream SR / CR selection.
    skim=[
        get_nPVgood(1),
        eventFlags,
        goldenJson,
        get_HLTsel(primaryDatasets=["Muon", "EGamma"]),   # IsoMu24 | Ele32_WPTight_Gsf
        nLepton_eventskim_cut,
        nJet_eventskim_cut,
    ],

    preselections=[passthrough],
    categories={"baseline": [passthrough]},

    # No weights / variations / variables: processing stops after the skim and one
    # skimmed NanoAOD file per chunk is written to save_skimmed_files.
    weights_classes=[],
    weights={"common": {"inclusive": []}},
    variations={"weights": {"common": {"inclusive": []}}},
    variables={},

    save_skimmed_files="root://cmseos.fnal.gov//eos/uscms/store/group/lnujj/semilep_vbs_skim_run3_v2/",
)
