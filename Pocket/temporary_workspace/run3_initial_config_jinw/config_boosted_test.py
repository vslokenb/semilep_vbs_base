# example_config_semileptonic.py
import os, cloudpickle
from pocket_coffea.utils.configurator import Configurator
from pocket_coffea.lib.cut_functions import get_HLTsel, get_nPVgood, goldenJson, eventFlags, get_JetVetoMap
from pocket_coffea.parameters.cuts import passthrough
from pocket_coffea.parameters.histograms import HistConf, Axis
from pocket_coffea.lib.weights.common import common_weights
from pocket_coffea.lib.weights.common.weights_run3 import SF_ele_trigger
from pocket_coffea.parameters import defaults
import numpy as np
import awkward as ak
from pocket_coffea.lib.weights import WeightWrapper, WeightData, WeightDataMultiVariation, WeightLambda
from pocket_coffea.lib.scale_factors import sf_pileup_reweight


import workflow_boosted_test, custom_cut_functions
from workflow_boosted_test import VBSSemileptonicProcessor, _WVSQCD_SYST_KEYS, _ZVSQCD_SYST_KEYS
from custom_cut_functions import (
    TT_boosted_sel,
    zjets_boosted_sel

)


cloudpickle.register_pickle_by_value(workflow_boosted_test)
cloudpickle.register_pickle_by_value(custom_cut_functions)

localdir = os.path.dirname(os.path.abspath(__file__))


default_parameters = defaults.get_default_parameters()
defaults.register_configuration_dir("config_dir", localdir + "/params")
parameters = defaults.merge_parameters_from_files(
    default_parameters,
    f"{localdir}/params/object_preselection_run3.yaml",
    f"{localdir}/params/triggers.yaml",
    f"{localdir}/params/plotting.yaml",
    f"{localdir}/params/lumi.yaml",
    f"{localdir}/params/jets_calibration.yaml",
    f"{localdir}/params/pileup.yaml",
    update=True,
)

class WvsQCDSFWeight(WeightWrapper):
    """Per-event WvsQCD scale factor.
    Variations:     "stat_up", "stat_down",
    "pileup_up", "pileup_down",
    "sf_btag_up", "sf_btag_down",
    "sf_partonshower_isr_up", "sf_partonshower_isr_down",
    "sf_partonshower_fsr_up", "sf_partonshower_fsr_down",
    "JES_up", "JES_down",
    "JER_up", "JER_down".
    """
    name = "sf_wvsqcd"
    has_variations = True

    def __init__(self, parameters, metadata):
        super().__init__(parameters, metadata)
        self._variations = ["stat","pu", "btag", "isr", "fsr", "jes", "jer"]

    def compute(self, events, size, shape_variation):
        if shape_variation == "nominal":
            return WeightDataMultiVariation(
                name=self.name,
                nominal=ak.to_numpy(events.sf_wvsqcd_nominal),
                variations=["stat","pu", "btag", "isr", "fsr", "jes", "jer"],
                up=[ak.to_numpy(events.sf_wvsqcd_stat_up),
                    ak.to_numpy(events.sf_wvsqcd_pileup_up),
                    ak.to_numpy(events.sf_wvsqcd_sf_btag_up),
                    ak.to_numpy(events.sf_wvsqcd_sf_partonshower_isr_up),
                    ak.to_numpy(events.sf_wvsqcd_sf_partonshower_fsr_up),
                    ak.to_numpy(events.sf_wvsqcd_JES_up),
                    ak.to_numpy(events.sf_wvsqcd_JER_up)
                    ],
                down=[ak.to_numpy(events.sf_wvsqcd_stat_down),
                    ak.to_numpy(events.sf_wvsqcd_pileup_down),
                    ak.to_numpy(events.sf_wvsqcd_sf_btag_down),
                    ak.to_numpy(events.sf_wvsqcd_sf_partonshower_isr_down),
                    ak.to_numpy(events.sf_wvsqcd_sf_partonshower_fsr_down),
                    ak.to_numpy(events.sf_wvsqcd_JES_down),
                    ak.to_numpy(events.sf_wvsqcd_JER_down)
                    ],
            )
        else:
            return WeightData(name=self.name, nominal=ak.to_numpy(events.sf_wvsqcd_nominal))

class ZvsQCDSFWeight(WeightWrapper):
    """Per-event ZvsQCD scale factor.
    Variations:     "stat_up", "stat_down",
    "pileup_up", "pileup_down",
    "sf_btag_up", "sf_btag_down",
    "sf_partonshower_isr_up", "sf_partonshower_isr_down",
    "sf_partonshower_fsr_up", "sf_partonshower_fsr_down",
    "JES_up", "JES_down",
    "JER_up", "JER_down".
    """
    name = "sf_zvsqcd"
    has_variations = True

    def __init__(self, parameters, metadata):
        super().__init__(parameters, metadata)
        self._variations = ["stat","pu", "btag", "isr", "fsr", "jes", "jer"]

    def compute(self, events, size, shape_variation):
        if shape_variation == "nominal":
            return WeightDataMultiVariation(
                name=self.name,
                nominal=ak.to_numpy(events.sf_zvsqcd_nominal),
                variations=["stat","pu", "btag", "isr", "fsr", "jes", "jer"],
                up=[ak.to_numpy(events.sf_zvsqcd_stat_up),
                    ak.to_numpy(events.sf_zvsqcd_pileup_up),
                    ak.to_numpy(events.sf_zvsqcd_sf_btag_up),
                    ak.to_numpy(events.sf_zvsqcd_sf_partonshower_isr_up),
                    ak.to_numpy(events.sf_zvsqcd_sf_partonshower_fsr_up),
                    ak.to_numpy(events.sf_zvsqcd_JES_up),
                    ak.to_numpy(events.sf_zvsqcd_JER_up)
                    ],
                down=[ak.to_numpy(events.sf_zvsqcd_stat_down),
                    ak.to_numpy(events.sf_zvsqcd_pileup_down),
                    ak.to_numpy(events.sf_zvsqcd_sf_btag_down),
                    ak.to_numpy(events.sf_zvsqcd_sf_partonshower_isr_down),
                    ak.to_numpy(events.sf_zvsqcd_sf_partonshower_fsr_down),
                    ak.to_numpy(events.sf_zvsqcd_JES_down),
                    ak.to_numpy(events.sf_zvsqcd_JER_down)
                    ],
            )
        else:
            return WeightData(name=self.name, nominal=ak.to_numpy(events.sf_zvsqcd_nominal))

class Tau21SFWeight(WeightWrapper):
    """Per-event tau21 scale factor applied to the leading fatjet (no tau21 cut).
    Variations: "stat_up", "stat_down",
    "pileup_up", "pileup_down",
    "sf_btag_up", "sf_btag_down",
    "sf_partonshower_isr_up", "sf_partonshower_isr_down",
    "sf_partonshower_fsr_up", "sf_partonshower_fsr_down",
    "JES_up", "JES_down",
    "JER_up", "JER_down".
    """
    name = "sf_tau21"
    has_variations = True

    def __init__(self, parameters, metadata):
        super().__init__(parameters, metadata)
        self._variations = ["stat", "pu", "btag", "isr", "fsr", "jes", "jer"]

    def compute(self, events, size, shape_variation):
        if shape_variation == "nominal":
            return WeightDataMultiVariation(
                name=self.name,
                nominal=ak.to_numpy(events.sf_tau21_nominal),
                variations=["stat", "pu", "btag", "isr", "fsr", "jes", "jer"],
                up=[ak.to_numpy(events.sf_tau21_stat_up),
                    ak.to_numpy(events.sf_tau21_pileup_up),
                    ak.to_numpy(events.sf_tau21_sf_btag_up),
                    ak.to_numpy(events.sf_tau21_sf_partonshower_isr_up),
                    ak.to_numpy(events.sf_tau21_sf_partonshower_fsr_up),
                    ak.to_numpy(events.sf_tau21_JES_up),
                    ak.to_numpy(events.sf_tau21_JER_up),
                    ],
                down=[ak.to_numpy(events.sf_tau21_stat_down),
                    ak.to_numpy(events.sf_tau21_pileup_down),
                    ak.to_numpy(events.sf_tau21_sf_btag_down),
                    ak.to_numpy(events.sf_tau21_sf_partonshower_isr_down),
                    ak.to_numpy(events.sf_tau21_sf_partonshower_fsr_down),
                    ak.to_numpy(events.sf_tau21_JES_down),
                    ak.to_numpy(events.sf_tau21_JER_down),
                    ],
            )
        else:
            return WeightData(name=self.name, nominal=ak.to_numpy(events.sf_tau21_nominal))




_PT_BINS  = [200, 240, 300, 380, 8000]
_ETA_BINS = [0,1.3,2.4]
_MASS_BINS = [40,55,70, 80, 90, 200]
_SCORE_BINS = [0.0,0.025,0.05,0.1,0.2,0.5,0.8,0.9,0.95,0.975,1.0]
_T21_BINS = [0.0, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 1.0]
_T21_COARSE_BINS = [0.0, 0.45, 1.0]
cfg = Configurator(
    parameters=parameters,
    datasets={
        "jsons": [
            #######
            ## RUN 2 BKG
            # #########
            # f"{localdir}/datasets/WJetsToLNu_TuneCP5_13TeV-madgraphMLM-pythia8.json",
            # f"{localdir}/datasets/WJetsToLNu_TuneCP5_13TeV-madgraphMLM-pythia8_17.json",
            #
            #f"{localdir}/datasets/WJetsToLNu_HT-100To200_TuneCP5_13TeV-madgraphMLM-pythia8.json",
            #f"{localdir}/datasets/WJetsToLNu_HT-200To400_TuneCP5_13TeV-madgraphMLM-pythia8.json",
            #f"{localdir}/datasets/WJetsToLNu_HT-400To600_TuneCP5_13TeV-madgraphMLM-pythia8.json",
            # XSEC STUDIES
            #f"{localdir}/datasets/WJetsToLNu_HT-100To200_TuneCP5_13TeV-madgraphMLM-pythia8_17.json",
            #f"{localdir}/datasets/WJetsToLNu_HT-200To400_TuneCP5_13TeV-madgraphMLM-pythia8_17.json",
            #f"{localdir}/datasets/WJetsToLNu_HT-400To600_TuneCP5_13TeV-madgraphMLM-pythia8_17.json",
            
            #f"{localdir}/datasets/WJetsToLNu_HT-100To200_TuneCP5_13TeV-madgraphMLM-pythia8_17_2.json",
            #f"{localdir}/datasets/WJetsToLNu_HT-200To400_TuneCP5_13TeV-madgraphMLM-pythia8_17_2.json",
            #f"{localdir}/datasets/WJetsToLNu_HT-400To600_TuneCP5_13TeV-madgraphMLM-pythia8_17_2.json",
            

            #f"{localdir}/datasets/WJetsToLNu_HT-100To200_TuneCP5_13TeV-madgraphMLM-pythia8_fix.json",
            #f"{localdir}/datasets/WJetsToLNu_HT-200To400_TuneCP5_13TeV-madgraphMLM-pythia8_fix.json",
            #f"{localdir}/datasets/WJetsToLNu_HT-400To600_TuneCP5_13TeV-madgraphMLM-pythia8_fix.json",
            
            #f"{localdir}/datasets/WJetsToLNu_HT-100To200_TuneCP5_13TeV-madgraphMLM-pythia8_fix2.json",
            #f"{localdir}/datasets/WJetsToLNu_HT-200To400_TuneCP5_13TeV-madgraphMLM-pythia8_fix2.json",
            #f"{localdir}/datasets/WJetsToLNu_HT-400To600_TuneCP5_13TeV-madgraphMLM-pythia8_fix2.json",
            
            #END XSEC STUDIES

            #f"{localdir}/datasets/WJetsToLNu_HT-600To800_TuneCP5_13TeV-madgraphMLM-pythia8.json",
            #f"{localdir}/datasets/WJetsToLNu_HT-800To1200_TuneCP5_13TeV-madgraphMLM-pythia8.json",
            #f"{localdir}/datasets/WJetsToLNu_HT-1200To2500_TuneCP5_13TeV-madgraphMLM-pythia8.json",
            #f"{localdir}/datasets/WJetsToLNu_HT-2500ToInf_TuneCP5_13TeV-madgraphMLM-pythia8.json",
            #f"{localdir}/datasets/WJetsToLNu_HT-70To100_TuneCP5_13TeV-madgraphMLM-pythia8.json",

            # f"{localdir}/datasets/WJetsToLNu_TuneCP5_13TeV-amcatnloFXFX-pythia8.json",
            # f"{localdir}/datasets/WJetsToLNu_TuneCP5_13TeV-amcatnloFXFX-pythia8_17.json",
            

            #f"{localdir}/datasets/DYJetsToLL_M-50_TuneCP5_13TeV-amcatnloFXFX-pythia8.json",
            #f"{localdir}/datasets/DYJetsToLL_M-50_TuneCP5_13TeV-amcatnloFXFX-pythia8_17.json",

            #f"{localdir}/datasets/DYJetsToLL_M-50_TuneCP5_13TeV-madgraphMLM-pythia8.json",
            #f"{localdir}/datasets/DYJetsToLL_M-50_TuneCP5_13TeV-madgraphMLM-pythia8_17.json",

            # f"{localdir}/datasets/DYJetsToLL_M-10to50_TuneCP5_13TeV-amcatnloFXFX-pythia8.json",

            #f"{localdir}/datasets/DYJetsToLL_M-50_HT-70to100_TuneCP5_PSweights_13TeV-madgraphMLM-pythia8.json",
            #f"{localdir}/datasets/DYJetsToLL_M-50_HT-100to200_TuneCP5_PSweights_13TeV-madgraphMLM-pythia8.json",
            #f"{localdir}/datasets/DYJetsToLL_M-50_HT-200to400_TuneCP5_PSweights_13TeV-madgraphMLM-pythia8.json",
            #f"{localdir}/datasets/DYJetsToLL_M-50_HT-400to600_TuneCP5_PSweights_13TeV-madgraphMLM-pythia8.json",
            #f"{localdir}/datasets/DYJetsToLL_M-50_HT-600to800_TuneCP5_PSweights_13TeV-madgraphMLM-pythia8.json",
            #f"{localdir}/datasets/DYJetsToLL_M-50_HT-800to1200_TuneCP5_PSweights_13TeV-madgraphMLM-pythia8.json",
            #f"{localdir}/datasets/DYJetsToLL_M-50_HT-1200to2500_TuneCP5_PSweights_13TeV-madgraphMLM-pythia8.json",
            #f"{localdir}/datasets/DYJetsToLL_M-50_HT-2500toInf_TuneCP5_PSweights_13TeV-madgraphMLM-pythia8.json",

            # f"{localdir}/datasets/TTTo2L2Nu_TuneCP5_13TeV-powheg-pythia8.json",
            # f"{localdir}/datasets/TTToSemiLeptonic_TuneCP5_13TeV-powheg-pythia8.json",
            # f"{localdir}/datasets/ST_s-channel_4f_leptonDecays_TuneCP5_13TeV-amcatnlo-pythia8.json",
            # f"{localdir}/datasets/ST_t-channel_top_4f_inclusiveDecays_TuneCP5_13TeV-powhegV2-madspin-pythia8.json",
            # f"{localdir}/datasets/ST_t-channel_antitop_4f_inclusiveDecays_TuneCP5_13TeV-powhegV2-madspin-pythia8.json",
            # f"{localdir}/datasets/ttZJets_TuneCP5_13TeV_madgraphMLM_pythia8.json",
            # f"{localdir}/datasets/ttWJets_TuneCP5_13TeV_madgraphMLM_pythia8.json",
            # f"{localdir}/datasets/WplusTo2JZTo2LJJ_QCD_LO_SM_MJJ100PTJ10_TuneCP5_13TeV-madgraph-pythia8.json",
            # f"{localdir}/datasets/WplusToLNuWminusTo2JJJ_QCD_LO_SM_MJJ100PTJ10_TuneCP5_13TeV.json",
            # f"{localdir}/datasets/WplusToLNuWplusTo2JJJ_QCD_LO_SM_MJJ100PTJ10_TuneCP5_13TeV-madgraph-pythia8.json",
            # f"{localdir}/datasets/WminusTo2JZTo2LJJ_QCD_LO_SM_MJJ100PTJ10_TuneCP5_13TeV-madgraph-pythia8.json",
            # f"{localdir}/datasets/WminusToLNuWminusTo2JJJ_QCD_LO_SM_MJJ100PTJ10_TuneCP5_13TeV-madgraph-pythia8.json",
            # f"{localdir}/datasets/WminusToLNuZTo2JJJ_QCD_LO_SM_MJJ100PTJ10_TuneCP5_13TeV-madgraph-pythia8.json",
            # f"{localdir}/datasets/WplusTo2JWminusToLNuJJ_QCD_LO_SM_MJJ100PTJ10_TuneCP5_13TeV.json",
            # f"{localdir}/datasets/WplusToLNuZTo2JJJ_QCD_LO_SM_MJJ100PTJ10_TuneCP5_13TeV-madgraph-pythia8.json",
            # f"{localdir}/datasets/ZTo2LZTo2JJJ_QCD_LO_SM_MJJ100PTJ10_TuneCP5_13TeV-madgraph-pythia8.json",
            # f"{localdir}/datasets/WWW_4F_TuneCP5_13TeV-amcatnlo-pythia8.json",
            # f"{localdir}/datasets/WZZ_TuneCP5_13TeV-amcatnlo-pythia8.json",
            # f"{localdir}/datasets/ZZZ_TuneCP5_13TeV-amcatnlo-pythia8.json",
            # f"{localdir}/datasets/WGToLNuG_TuneCP5_13TeV-madgraphMLM-pythia8.json",
            # f"{localdir}/datasets/ZGToLLG_01J_5f_TuneCP5_13TeV-amcatnloFXFX-pythia8.json",
            # f"{localdir}/datasets/WZTo3LNu_mllmin01_NNPDF31_TuneCP5_13TeV_powheg_pythia8.json",
            
            # #########
            # ## RUN 2 SIGNAL
            # ########
            # f"{localdir}/datasets/WplusTo2JWminusToLNuJJ_dipoleRecoil_EWK_LO_SM_MJJ100PTJ10_TuneCP5_13TeV-madgraph-pythia8.json",
            # f"{localdir}/datasets/WplusToLNuWminusTo2JJJ_dipoleRecoil_EWK_LO_SM_MJJ100PTJ10_TuneCP5_13TeV-madgraph-pythia8.json",
            # f"{localdir}/datasets/WminusToLNuWminusTo2JJJ_dipoleRecoil_EWK_LO_SM_MJJ100PTJ10_TuneCP5_13TeV-madgraph-pythia8.json",
            # f"{localdir}/datasets/WplusToLNuWplusTo2JJJ_dipoleRecoil_EWK_LO_SM_MJJ100PTJ10_TuneCP5_13TeV-madgraph-pythia8.json",
            # f"{localdir}/datasets/WminusToLNuZTo2JJJ_dipoleRecoil_EWK_LO_SM_MJJ100PTJ10_TuneCP5_13TeV-madgraph-pythia8.json",
            # f"{localdir}/datasets/WplusToLNuZTo2JJJ_dipoleRecoil_EWK_LO_SM_MJJ100PTJ10_TuneCP5_13TeV-madgraph-pythia8.json",
 
            ########
            ## RUN 3 BKG
            ########
            #f"{localdir}/datasets/WWtoLNu2Q_TuneCP5_13p6TeV_powheg-pythia8.json",
            #f"{localdir}/datasets/WtoLNu-2Jets_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json",
            #f"{localdir}/datasets/ZZto2L2Q_TuneCP5_13p6TeV_powheg-pythia8.json",
            #f"{localdir}/datasets/TTto2L2Nu_TuneCP5_ERDOn_13p6TeV_powheg-pythia8.json",
            #f"{localdir}/datasets/TTtoLNu2Q_TuneCP5_13p6TeV_powheg-pythia8.json",
            #f"{localdir}/datasets/DYto2L-2Jets_MLL-10to50_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json",
            #f"{localdir}/datasets/DYto2L-2Jets_MLL-50_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json",'''

            f"{localdir}/datasets/WtoLNu-2Jets_0J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json",
            f"{localdir}/datasets/WtoLNu-2Jets_1J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json",
            f"{localdir}/datasets/WtoLNu-2Jets_2J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json",
            f"{localdir}/datasets/WtoLNu-2Jets_PTLNu-40to100_1J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json",
            f"{localdir}/datasets/WtoLNu-2Jets_PTLNu-100to200_1J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json",
            f"{localdir}/datasets/WtoLNu-2Jets_PTLNu-200to400_1J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json",
            f"{localdir}/datasets/WtoLNu-2Jets_PTLNu-400to600_1J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json",
            f"{localdir}/datasets/WtoLNu-2Jets_PTLNu-600_1J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json",
            f"{localdir}/datasets/WtoLNu-2Jets_PTLNu-40to100_2J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json",
            f"{localdir}/datasets/WtoLNu-2Jets_PTLNu-100to200_2J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json",
            f"{localdir}/datasets/WtoLNu-2Jets_PTLNu-200to400_2J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json",
            f"{localdir}/datasets/WtoLNu-2Jets_PTLNu-400to600_2J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json",
            f"{localdir}/datasets/WtoLNu-2Jets_PTLNu-600_2J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json",
            f"{localdir}/datasets/WtoLNu-2Jets_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json",
            f"{localdir}/datasets/DYto2L-2Jets_MLL-50_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json",
            f"{localdir}/datasets/DYto2L-2Jets_MLL-10to50_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json",
            f"{localdir}/datasets/DYto2L-2Jets_MLL-50_0J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json",
            f"{localdir}/datasets/DYto2L-2Jets_MLL-50_1J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json",
            f"{localdir}/datasets/DYto2L-2Jets_MLL-50_2J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json",
            f"{localdir}/datasets/DYto2L-2Jets_MLL-50_PTLL-40to100_1J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json",
            f"{localdir}/datasets/DYto2L-2Jets_MLL-50_PTLL-100to200_1J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json",
            f"{localdir}/datasets/DYto2L-2Jets_MLL-50_PTLL-200to400_1J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json",
            f"{localdir}/datasets/DYto2L-2Jets_MLL-50_PTLL-400to600_1J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json",
            f"{localdir}/datasets/DYto2L-2Jets_MLL-50_PTLL-600_1J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json",
            f"{localdir}/datasets/DYto2L-2Jets_MLL-50_PTLL-40to100_2J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json",
            f"{localdir}/datasets/DYto2L-2Jets_MLL-50_PTLL-100to200_2J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json",
            f"{localdir}/datasets/DYto2L-2Jets_MLL-50_PTLL-200to400_2J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json",
            f"{localdir}/datasets/DYto2L-2Jets_MLL-50_PTLL-400to600_2J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json",
            f"{localdir}/datasets/DYto2L-2Jets_MLL-50_PTLL-600_2J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json",
            f"{localdir}/datasets/TTtoLNu2Q_TuneCP5_13p6TeV_powheg-pythia8.json",
            f"{localdir}/datasets/TT_TuneCP5_13p6TeV_powheg-pythia8.json",
            f"{localdir}/datasets/TTto2L2Nu_TuneCP5_13p6TeV_powheg-pythia8.json",
            f"{localdir}/datasets/TbarBQ_t-channel_4FS_TuneCP5_13p6TeV_powheg-madspin-pythia8.json",
            f"{localdir}/datasets/TBbarQ_t-channel_4FS_TuneCP5_13p6TeV_powheg-madspin-pythia8.json",
            f"{localdir}/datasets/TBbarto2Q-s-channel_TuneCP5_13p6TeV_powheg-pythia8.json",
            f"{localdir}/datasets/TBbartoLplusNuBbar-s-channel-4FS_TuneCP5_13p6TeV_amcatnlo-pythia8.json",
            f"{localdir}/datasets/TbarBtoLminusNuB-s-channel-4FS_TuneCP5_13p6TeV_amcatnlo-pythia8.json",
            f"{localdir}/datasets/TbarWplus_DR_AtLeastOneLepton_TuneCP5_13p6TeV_powheg-pythia8.json",
            f"{localdir}/datasets/TWminus_DR_AtLeastOneLepton_TuneCP5_13p6TeV_powheg-pythia8.json",
            f"{localdir}/datasets/WW_TuneCP5_13p6TeV_pythia8.json",
            f"{localdir}/datasets/WZ_TuneCP5_13p6TeV_pythia8.json",
            f"{localdir}/datasets/ZZ_TuneCP5_13p6TeV_pythia8.json",
            f"{localdir}/datasets/WWZ_4F_TuneCP5_13p6TeV_amcatnlo-pythia8.json",
            f"{localdir}/datasets/WWW_4F_TuneCP5_13p6TeV_amcatnlo-madspin-pythia8.json",
            f"{localdir}/datasets/WZZ_TuneCP5_13p6TeV_amcatnlo-pythia8.json",
            f"{localdir}/datasets/ZZZ_TuneCP5_13p6TeV_amcatnlo-pythia8.json",
            f"{localdir}/datasets/WGtoLNuG-1Jets_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json",
            f"{localdir}/datasets/ZGto2LG-1Jets_ntgc_5f_TuneCP5_13p6TeV_madgraphMLM-pythia8.json",
            f"{localdir}/datasets/VBFtoLNu_TuneCP5_13p6TeV_madgraph-pythia8.json",


            # #########
            # ## RUN 3 SIGNAL
            # ########
            f"{localdir}/datasets/ssWWunpolarized_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json",
            f"{localdir}/datasets/osWWunpolarized_Wptojj_Wmtolv_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json",
            f"{localdir}/datasets/osWWunpolarized_Wptolv_Wmtojj_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json",
            f"{localdir}/datasets/WZunpolarized_Wmtolv_Ztojj_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json",
            f"{localdir}/datasets/WZunpolarized_Wptolv_Ztojj_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json",


            #f"{localdir}/datasets/WpWpJJ-EWK_TuneCP5_13p6TeV-powheg-pythia8.json",
            #f"{localdir}/datasets/WmWmJJ-EWK_TuneCP5_13p6TeV-powheg-pythia8.json",
            #########
            ## SOME DATA
            #########
            f"{localdir}/datasets/SingleMuon.json", ## 2017B Single Muon dataset
            f"{localdir}/datasets/EGamma.json",
            f"{localdir}/datasets/Muon.json"
            
        ],
        "filter": {
            "samples": [
                
            #########
            ## RUN 2 BKG
            #########
            # "WJetsToLNu_TuneCP5_13TeV-madgraphMLM-pythia8",

            # "WJetsToLNu_TuneCP5_13TeV-madgraphMLM-pythia8_17",
            #"WJetsToLNu_HT-100To200_TuneCP5_13TeV-madgraphMLM-pythia8",
            #"WJetsToLNu_HT-70To100_TuneCP5_13TeV-madgraphMLM-pythia8",
            #"WJetsToLNu_HT-200To400_TuneCP5_13TeV-madgraphMLM-pythia8",
            #"WJetsToLNu_HT-400To600_TuneCP5_13TeV-madgraphMLM-pythia8",
            #"WJetsToLNu_HT-600To800_TuneCP5_13TeV-madgraphMLM-pythia8",
            #"WJetsToLNu_HT-800To1200_TuneCP5_13TeV-madgraphMLM-pythia8",
            #"WJetsToLNu_HT-1200To2500_TuneCP5_13TeV-madgraphMLM-pythia8",
            #"WJetsToLNu_HT-2500ToInf_TuneCP5_13TeV-madgraphMLM-pythia8",

            # "WJetsToLNu_HT-100To200_TuneCP5_13TeV-madgraphMLM-pythia8_17",
            # "WJetsToLNu_HT-200To400_TuneCP5_13TeV-madgraphMLM-pythia8_17",
            # "WJetsToLNu_HT-400To600_TuneCP5_13TeV-madgraphMLM-pythia8_17",
            
            # "WJetsToLNu_HT-100To200_TuneCP5_13TeV-madgraphMLM-pythia8_17_2",
            # "WJetsToLNu_HT-200To400_TuneCP5_13TeV-madgraphMLM-pythia8_17_2",
            # "WJetsToLNu_HT-400To600_TuneCP5_13TeV-madgraphMLM-pythia8_17_2",
            

            # "WJetsToLNu_HT-100To200_TuneCP5_13TeV-madgraphMLM-pythia8_fix",
            # "WJetsToLNu_HT-200To400_TuneCP5_13TeV-madgraphMLM-pythia8_fix",
            # "WJetsToLNu_HT-400To600_TuneCP5_13TeV-madgraphMLM-pythia8_fix",
            
            # "WJetsToLNu_HT-100To200_TuneCP5_13TeV-madgraphMLM-pythia8_fix2",
            # "WJetsToLNu_HT-200To400_TuneCP5_13TeV-madgraphMLM-pythia8_fix2",
            # "WJetsToLNu_HT-400To600_TuneCP5_13TeV-madgraphMLM-pythia8_fix2",
            
            #"WJetsToLNu_TuneCP5_13TeV-amcatnloFXFX-pythia8", 
            #"WJetsToLNu_TuneCP5_13TeV-amcatnloFXFX-pythia8_17", 
            #"DYJetsToLL_M-50_TuneCP5_13TeV-madgraphMLM-pythia8_17",
            #"DYJetsToLL_M-50_TuneCP5_13TeV-madgraphMLM-pythia8",
            #"DYJetsToLL_M-50_TuneCP5_13TeV-amcatnloFXFX-pythia8", 
            #"DYJetsToLL_M-50_TuneCP5_13TeV-amcatnloFXFX-pythia8_17", 
            #"DYJetsToLL_M-10to50_TuneCP5_13TeV-amcatnloFXFX-pythia8", 

            # "DYJetsToLL_M-50_HT-70to100_TuneCP5_PSweights_13TeV-madgraphMLM-pythia8",
            # "DYJetsToLL_M-50_HT-100to200_TuneCP5_PSweights_13TeV-madgraphMLM-pythia8",
            # "DYJetsToLL_M-50_HT-200to400_TuneCP5_PSweights_13TeV-madgraphMLM-pythia8",
            # "DYJetsToLL_M-50_HT-400to600_TuneCP5_PSweights_13TeV-madgraphMLM-pythia8",
            # "DYJetsToLL_M-50_HT-600to800_TuneCP5_PSweights_13TeV-madgraphMLM-pythia8",
            # "DYJetsToLL_M-50_HT-800to1200_TuneCP5_PSweights_13TeV-madgraphMLM-pythia8",
            # "DYJetsToLL_M-50_HT-1200to2500_TuneCP5_PSweights_13TeV-madgraphMLM-pythia8",
            # "DYJetsToLL_M-50_HT-2500toInf_TuneCP5_PSweights_13TeV-madgraphMLM-pythia8",

            # "TTTo2L2Nu_TuneCP5_13TeV-powheg-pythia8", 
            # "TTToSemiLeptonic_TuneCP5_13TeV-powheg-pythia8", 
            # "ST_s-channel_4f_leptonDecays_TuneCP5_13TeV-amcatnlo-pythia8", 
            # "ST_t-channel_top_4f_inclusiveDecays_TuneCP5_13TeV-powhegV2-madspin-pythia8",
            # "ST_t-channel_antitop_4f_inclusiveDecays_TuneCP5_13TeV-powhegV2-madspin-pythia8", 
            # "ttZJets_TuneCP5_13TeV_madgraphMLM_pythia8", 
            # "ttWJets_TuneCP5_13TeV_madgraphMLM_pythia8", 
            # # "WplusTo2JZTo2LJJ_QCD_LO_SM_MJJ100PTJ10_TuneCP5_13TeV-madgraph-pythia8", 
            # # "WplusToLNuWminusTo2JJJ_QCD_LO_SM_MJJ100PTJ10_TuneCP5_13TeV", 
            # # "WplusToLNuWplusTo2JJJ_QCD_LO_SM_MJJ100PTJ10_TuneCP5_13TeV-madgraph-pythia8", 
            # # "WminusTo2JZTo2LJJ_QCD_LO_SM_MJJ100PTJ10_TuneCP5_13TeV-madgraph-pythia8", 
            # # "WminusToLNuWminusTo2JJJ_QCD_LO_SM_MJJ100PTJ10_TuneCP5_13TeV-madgraph-pythia8", 
            # # "WminusToLNuZTo2JJJ_QCD_LO_SM_MJJ100PTJ10_TuneCP5_13TeV-madgraph-pythia8", 
            # # "WplusTo2JWminusToLNuJJ_QCD_LO_SM_MJJ100PTJ10_TuneCP5_13TeV", 
            # # "WplusToLNuZTo2JJJ_QCD_LO_SM_MJJ100PTJ10_TuneCP5_13TeV-madgraph-pythia8", 
            # # "ZTo2LZTo2JJJ_QCD_LO_SM_MJJ100PTJ10_TuneCP5_13TeV-madgraph-pythia8", 
            # # "WWW_4F_TuneCP5_13TeV-amcatnlo-pythia8", 
            # # "WZZ_TuneCP5_13TeV-amcatnlo-pythia8", 
            # # "ZZZ_TuneCP5_13TeV-amcatnlo-pythia8", 
            # # "WGToLNuG_TuneCP5_13TeV-madgraphMLM-pythia8", 
            # # "ZGToLLG_01J_5f_TuneCP5_13TeV-amcatnloFXFX-pythia8", 
            # # "WZTo3LNu_mllmin01_NNPDF31_TuneCP5_13TeV_powheg_pythia8", 
        
                        
            # #########
            # ## RUN 2 SIGNAL
            # ########
            #"WminusToLNuWminusTo2JJJ_dipoleRecoil_EWK_LO_SM_MJJ100PTJ10_TuneCP5_13TeV-madgraph-pythia8",
            #"WplusTo2JWminusToLNuJJ_dipoleRecoil_EWK_LO_SM_MJJ100PTJ10_TuneCP5_13TeV-madgraph-pythia8",
            #"WplusToLNuWminusTo2JJJ_dipoleRecoil_EWK_LO_SM_MJJ100PTJ10_TuneCP5_13TeV-madgraph-pythia8",
            #"WplusToLNuWplusTo2JJJ_dipoleRecoil_EWK_LO_SM_MJJ100PTJ10_TuneCP5_13TeV-madgraph-pythia8",
            #"WminusToLNuZTo2JJJ_dipoleRecoil_EWK_LO_SM_MJJ100PTJ10_TuneCP5_13TeV-madgraph-pythia8",
            #"WplusToLNuZTo2JJJ_dipoleRecoil_EWK_LO_SM_MJJ100PTJ10_TuneCP5_13TeV-madgraph-pythia8",
            
            ########
            ## RUN 3 BKG
            ########
            #"WWtoLNu2Q_TuneCP5_13p6TeV_powheg-pythia8",
            #"WtoLNu-2Jets_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
            #"ZZto2L2Q_TuneCP5_13p6TeV_powheg-pythia8",
            #"TTto2L2Nu_TuneCP5_ERDOn_13p6TeV_powheg-pythia8",
            #"TTtoLNu2Q_TuneCP5_13p6TeV_powheg-pythia8",
            #"DYto2L-2Jets_MLL-10to50_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
            #"DYto2L-2Jets_MLL-50_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",



            #"DYto2L-2Jets_MLL-50_0J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
            #"DYto2L-2Jets_MLL-50_1J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
            #"DYto2L-2Jets_MLL-50_2J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
            #"WtoLNu-2Jets_0J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
            #"WtoLNu-2Jets_1J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
            #"WtoLNu-2Jets_2J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
            #"WtoLNu-2Jets_PTLNu-40to100_1J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
            #"WtoLNu-2Jets_PTLNu-100to200_1J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
            #"WtoLNu-2Jets_PTLNu-200to400_1J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
            #"WtoLNu-2Jets_PTLNu-400to600_1J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
            #"WtoLNu-2Jets_PTLNu-600_1J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
            #"WtoLNu-2Jets_PTLNu-40to100_2J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
            #"WtoLNu-2Jets_PTLNu-100to200_2J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
            #"WtoLNu-2Jets_PTLNu-200to400_2J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
            #"WtoLNu-2Jets_PTLNu-400to600_2J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
            #"WtoLNu-2Jets_PTLNu-600_2J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
            #"DYto2L-2Jets_MLL-50_PTLL-40to100_1J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
            #"DYto2L-2Jets_MLL-50_PTLL-100to200_1J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
            #"DYto2L-2Jets_MLL-50_PTLL-200to400_1J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
            #"DYto2L-2Jets_MLL-50_PTLL-400to600_1J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
            #"DYto2L-2Jets_MLL-50_PTLL-600_1J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
            #"DYto2L-2Jets_MLL-50_PTLL-40to100_2J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
            #"DYto2L-2Jets_MLL-50_PTLL-100to200_2J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
            #"DYto2L-2Jets_MLL-50_PTLL-200to400_2J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
            #"DYto2L-2Jets_MLL-50_PTLL-400to600_2J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
            #"DYto2L-2Jets_MLL-50_PTLL-600_2J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
            #"WtoLNu-2Jets_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
            #"DYto2L-2Jets_MLL-10to50_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
            #"DYto2L-2Jets_MLL-50_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
            #"TT_TuneCP5_13p6TeV_powheg-pythia8",
            #"TTtoLNu2Q_TuneCP5_13p6TeV_powheg-pythia8",
            #"TTto2L2Nu_TuneCP5_13p6TeV_powheg-pythia8",
            #"TbarBQ_t-channel_4FS_TuneCP5_13p6TeV_powheg-madspin-pythia8",
            #"TBbarQ_t-channel_4FS_TuneCP5_13p6TeV_powheg-madspin-pythia8",
            #"TBbarto2Q-s-channel_TuneCP5_13p6TeV_powheg-pythia8",
            #"TBbartoLplusNuBbar-s-channel-4FS_TuneCP5_13p6TeV_amcatnlo-pythia8",
            #"TbarBtoLminusNuB-s-channel-4FS_TuneCP5_13p6TeV_amcatnlo-pythia8",
            #"TbarWplus_DR_AtLeastOneLepton_TuneCP5_13p6TeV_powheg-pythia8",
            #"TWminus_DR_AtLeastOneLepton_TuneCP5_13p6TeV_powheg-pythia8",
            #"WZ_TuneCP5_13p6TeV_pythia8",
            #"WW_TuneCP5_13p6TeV_pythia8",
            #"ZZ_TuneCP5_13p6TeV_pythia8",
            #"WWZ_4F_TuneCP5_13p6TeV_amcatnlo-pythia8",
            #"WWW_4F_TuneCP5_13p6TeV_amcatnlo-madspin-pythia8",
            #"WZZ_TuneCP5_13p6TeV_amcatnlo-pythia8",
            #"ZZZ_TuneCP5_13p6TeV_amcatnlo-pythia8",
            #"WGtoLNuG-1Jets_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
            #"ZGto2LG-1Jets_ntgc_5f_TuneCP5_13p6TeV_madgraphMLM-pythia8",
            #"VBFtoLNu_TuneCP5_13p6TeV_madgraph-pythia8",
            
            # #######
            # # RUN 3 SIGNAL
            # #######
            #"ssWWunpolarized_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
            #"osWWunpolarized_Wptojj_Wmtolv_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
            #"osWWunpolarized_Wptolv_Wmtojj_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
            #"WZunpolarized_Wmtolv_Ztojj_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
            #"WZunpolarized_Wptolv_Ztojj_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
            #"WpWpJJ-EWK_TuneCP5_13p6TeV-powheg-pythia8",
            #"WmWmJJ-EWK_TuneCP5_13p6TeV-powheg-pythia8",

            #########
            ## SOME DATA
            #########
            #"SingleMuon", ## 2017B Single Muon dataset
            "EGamma",
            "Muon"
            ],
            "year": ["2022_postEE"]
        },
    },
    workflow=VBSSemileptonicProcessor,

    
    skim=[
        get_nPVgood(1),    # nPV>0
        eventFlags,        # PileupID
        goldenJson,        
        get_HLTsel(primaryDatasets=["SingleMuon", "EGamma"]),
        get_JetVetoMap()
    ],

    # 2) preselections 
    preselections=[passthrough],

   
    categories={
        "TT_boosted": [TT_boosted_sel],
        "zjets_boosted": [zjets_boosted_sel],
    },

   
    weights_classes=common_weights+[SF_ele_trigger, Tau21SFWeight],#+[PileupWeight],
    #weights={"common": {"inclusive": ["genWeight", "lumi", "XS", "PileupWeight", "sf_mu_id", "sf_mu_iso", "sf_ele_id", "sf_ele
    #weights={"common": {"inclusive": ["genWeight", "lumi", "XS", "pileup", "sf_mu_id", "sf_mu_iso", "sf_ele_id", "sf_ele_reco","sf_mu_trigger","sf_ele_trigger","sf_btag","sf_btag_calib"]}},
    weights={"common": {"inclusive": ["genWeight", "lumi", "XS", "pileup", "sf_mu_id", "sf_mu_iso", "sf_ele_id", "sf_ele_reco","sf_mu_trigger","sf_ele_trigger","sf_btag", "sf_partonshower_isr","sf_partonshower_fsr","sf_tau21"]}},
    #variations={"weights": {"common": {"inclusive": ["pileup", "sf_mu_id","sf_mu_iso","sf_ele_id","sf_ele_reco","sf_mu_trigger","sf_ele_trigger","sf_btag"]}}}, #"pileup"
    variations={
     "weights": {
          "common": {
               "inclusive": ["pileup","sf_btag","sf_partonshower_isr","sf_partonshower_fsr","sf_mu_id","sf_mu_iso","sf_ele_id","sf_ele_reco","sf_mu_trigger","sf_ele_trigger","sf_tau21"]
               }
          },
          "shape": {
            "common": {
                "inclusive": ['jet_calibration','electron_scale_and_smearing','muons_scale_and_resolution']
            },
        }
    },
    variables={

        "nJets":      HistConf([Axis(coll="events", field="nJetGood", bins=12, start=0, stop=12, label="N(jets)")]),
        "nMuonGood":     HistConf([Axis(coll="events", field="nMuonGood", bins=6, start=0, stop=6, label="N(muon good)")]),
        "nElectronGood":      HistConf([Axis(coll="events", field="nElectronGood", bins=6, start=0, stop=6, label="N(electron good)")]),
        "nLeptonGood":    HistConf([Axis(coll="events", field="nLeptonGood", bins=6, start=0, stop=6, label="N(lepton good)")]),    
        # MET and mT
        "met":        HistConf([Axis(coll="MET", field="pt", bins=50, start=0, stop=250, label=r"$p_T^{miss}$ [GeV]")]),
        "met_phi":    HistConf([Axis(coll="MET", field="phi", bins=50, start=-4, stop=4, label=r"$\phi^{miss}$ [GeV]")]),
        "puppimet_phi":    HistConf([Axis(coll="PuppiMET", field="phi", bins=50, start=-4, stop=4, label=r"$\phi^{miss}$ [GeV]")]),
        "puppimet":        HistConf([Axis(coll="PuppiMET", field="pt", bins=50, start=0, stop=250, label=r"$p_T^{miss}$ [GeV]")]),
        "deepmet_resolution_tune_phi":    HistConf([Axis(coll="DeepMETResolutionTune", field="phi", bins=50, start=-4, stop=4, label=r"deep $ \phi^{miss}$ resolution tune [GeV]")]),
        "deepmet_resolution_tune":        HistConf([Axis(coll="DeepMETResolutionTune", field="pt", bins=50, start=0, stop=250, label=r"deep $p_T^{miss}$ resolution tune [GeV]")]),
        "deepmet_response_tune_phi":    HistConf([Axis(coll="DeepMETResponseTune", field="phi", bins=50, start=-4, stop=4, label=r"deep $ \phi^{miss}$ response tune [GeV]")]),
        "deepmet_response_tune":        HistConf([Axis(coll="DeepMETResponseTune", field="pt", bins=50, start=0, stop=250, label=r"deep $p_T^{miss}$ response tune [GeV]")]),
        "mt_w_lep":   HistConf([Axis(coll="events", field="mt_w_leptonic", bins=30, start=0, stop=200, label=r"$m_T(W_{lep})$ [GeV]")]),
        "mt_w_lep_deepresolution": HistConf([Axis(coll="events", field="mt_w_leptonic_deepMET_resolutiontune", bins=30, start=0, stop=200, label=r"$m_T(W_{lep})$ (deep MET resolution tune) [GeV]")]),
        "mt_w_lep_deepresponse": HistConf([Axis(coll="events", field="mt_w_leptonic_deepMET_responsetune", bins=30, start=0, stop=200, label=r"$m_T(W_{lep})$ (deep MET response tune) [GeV]")]),
        # lead lepton
        "eta_w_lep":   HistConf([Axis(coll="events", field="w_lep_eta", bins=32, start=-4.0, stop=4.0, label=r"$\eta^{lead\ lep}$ ")]),
        "pt_w_lep":   HistConf([Axis(coll="events", field="w_lep_pt", bins=40, start=0.0, stop=300.0, label=r"$p_T^{lead\ lep}$ [GeV]")]),
        "phi_w_lep":   HistConf([Axis(coll="events", field="w_lep_phi", bins=32, start=-4.0, stop=4.0, label=r"$\phi^{lead\ lep}$ ")]),
        "m_ll":   HistConf([Axis(coll="ll", field="m_ll", bins=150, start=0, stop=200.0, label=r"$m_{ll}$ [GeV]")]),
        # # W fat jet
        "fj_pt":    HistConf([Axis(coll="candidate_boost", field="pt",  bins=50, start=200, stop=1000, label=r"$p_T(J^{W})$ [GeV]")]),
        "fj_eta":   HistConf([Axis(coll="candidate_boost", field="eta", bins=48, start=-2.4, stop=2.4,   label=r"$\eta(J^{W})$")]),
        "fj_msd":   HistConf([Axis(coll="candidate_boost", field="msoftdrop", bins=40, start=0,   stop=200,   label=r"$m_{SD}(J^{W})$ [GeV]")]),
        "fj_t21":   HistConf([Axis(coll="candidate_boost", field="tau21", bins=32, start=0, stop=1.1,   label=r"$\tau_{21}$")]),

        # "fj_XqqVsQCD":   HistConf([Axis(coll="candidate_boost", field="particleNet_XqqVsQCD", bins=40, start=0, stop=1,   label=r"fatjet XqqVsQCD")]),

        "fj_WvsQCD":   HistConf([Axis(coll="candidate_boost", field="particleNetWithMass_WvsQCD", bins=40, start=0, stop=1,   label=r"fatjet WvsQCD")]),
        "fj_ZvsQCD":   HistConf([Axis(coll="candidate_boost", field="particleNetWithMass_ZvsQCD", bins=40, start=0, stop=1,   label=r"fatjet ZvsQCD")]),
        "fj_tau21cut_WvsQCD":   HistConf([Axis(coll="candidate_boost_tau21cut_lead", field="particleNetWithMass_WvsQCD", bins=40, start=0, stop=1,   label=r"fatjet (tau21 < 0.45) WvsQCD")]),
        "fj_tau21cut_ZvsQCD":   HistConf([Axis(coll="candidate_boost_tau21cut_lead", field="particleNetWithMass_ZvsQCD", bins=40, start=0, stop=1,   label=r"fatjet (tau21 < 0.45) ZvsQCD")]),
        "fj_tau21cut_WvsQCD_WvsQCDSF_nominal":   HistConf([Axis(coll="candidate_boost_tau21cut_lead", field="particleNetWithMass_WvsQCD", bins=40, start=0, stop=1,   label=r"fatjet (tau21 < 0.45) WvsQCD")],       extra_weight="sf_wvsqcd_nominal"),

        **{f"fj_tau21cut_WvsQCD_WvsQCDSF_{k}": HistConf(
            [Axis(coll="candidate_boost_tau21cut_lead", field="particleNetWithMass_WvsQCD", bins=40, start=0, stop=1, label=r"fatjet (tau21 < 0.45) WvsQCD")],
            extra_weight=f"sf_wvsqcd_{k}", variations=False)
           for k in _WVSQCD_SYST_KEYS if k != "nominal"},

        "fj_tau21cut_ZvsQCD_WvsQCDSF_nominal":   HistConf([Axis(coll="candidate_boost_tau21cut_lead", field="particleNetWithMass_ZvsQCD", bins=40, start=0, stop=1,   label=r"fatjet (tau21 < 0.45) ZvsQCD")],       extra_weight="sf_wvsqcd_nominal"),

        **{f"fj_tau21cut_ZvsQCD_WvsQCDSF_{k}": HistConf(
            [Axis(coll="candidate_boost_tau21cut_lead", field="particleNetWithMass_ZvsQCD", bins=40, start=0, stop=1, label=r"fatjet (tau21 < 0.45) ZvsQCD")],
            extra_weight=f"sf_wvsqcd_{k}", variations=False)
           for k in _WVSQCD_SYST_KEYS if k != "nominal"},

        "fj_tau21cut_ZvsQCD_ZvsQCDSF_nominal":   HistConf([Axis(coll="candidate_boost_tau21cut_lead", field="particleNetWithMass_ZvsQCD", bins=40, start=0, stop=1,   label=r"fatjet (tau21 < 0.45) ZvsQCD")],       extra_weight="sf_zvsqcd_nominal"),

        **{f"fj_tau21cut_ZvsQCD_ZvsQCDSF_{k}": HistConf(
            [Axis(coll="candidate_boost_tau21cut_lead", field="particleNetWithMass_ZvsQCD", bins=40, start=0, stop=1, label=r"fatjet (tau21 < 0.45) ZvsQCD")],
            extra_weight=f"sf_zvsqcd_{k}", variations=False)
           for k in _ZVSQCD_SYST_KEYS if k != "nominal"},

        # "fj_WvsQCD_pt_eta": HistConf([
        #     Axis(coll="candidate_boost", field="particleNetWithMass_WvsQCD",
        #          bins=_SCORE_BINS,
        #          label=r"fatjet WvsQCD"),
        #     Axis(coll="candidate_boost", field="pt",
        #          bins=_PT_BINS,
        #          label=r"$p_T$"),
        #     Axis(coll="candidate_boost", field="abseta",
        #          bins=_ETA_BINS,
        #          label=r"$|\eta|$"),
        #     Axis(coll="candidate_boost", field="msoftdrop",
        #          bins=_MASS_BINS,
        #          label=r"$m_{SD}(J^{W})$ [GeV]"),
        #     Axis(coll="candidate_boost", field="tau21",
        #          bins=_T21_COARSE_BINS,
        #          label=r"$\tau_{21}$"),
        # ]),
        # "fj_ZvsQCD_pt_eta": HistConf([
        #     Axis(coll="candidate_boost", field="particleNetWithMass_ZvsQCD",
        #          bins=_SCORE_BINS,
        #          label=r"fatjet ZvsQCD"),
        #     Axis(coll="candidate_boost", field="pt",
        #          bins=_PT_BINS,
        #          label=r"$p_T$"),
        #     Axis(coll="candidate_boost", field="abseta",
        #          bins=_ETA_BINS,
        #          label=r"$|\eta|$"),
        #     Axis(coll="candidate_boost", field="msoftdrop",
        #          bins=_MASS_BINS,
        #          label=r"$m_{SD}(J^{W})$ [GeV]"),
        #     Axis(coll="candidate_boost", field="tau21",
        #          bins=_T21_COARSE_BINS,
        #          label=r"$\tau_{21}$"),
        # ]),
        # "fj_XqqVsQCD_pt_eta": HistConf([
        #     Axis(coll="candidate_boost", field="particleNet_XqqVsQCD",
        #          bins=_SCORE_BINS,
        #          label=r"fatjet XqqVsQCD"),
        #     Axis(coll="candidate_boost", field="pt",
        #          bins=_PT_BINS,
        #          label=r"$p_T$"),
        #     Axis(coll="candidate_boost", field="abseta",
        #          bins=_ETA_BINS,
        #          label=r"$|\eta|$"),
        #     Axis(coll="candidate_boost", field="msoftdrop",
        #          bins=_MASS_BINS,
        #          label=r"$m_{SD}(J^{W})$ [GeV]"),
        #     Axis(coll="candidate_boost", field="tau21",
        #          bins=_T21_COARSE_BINS,
        #          label=r"$\tau_{21}$"),
        # ]),
        # "fj_WvsQCD_tau21": HistConf([
        #     Axis(coll="candidate_boost", field="particleNetWithMass_WvsQCD",
        #          bins=_SCORE_BINS,
        #          label=r"fatjet WvsQCD"),
        #     Axis(coll="candidate_boost", field="tau21",
        #          bins=_T21_BINS,
        #          label=r"$\tau_{21}$"),
        # ]),
        # "fj_ZvsQCD_tau21": HistConf([
        #     Axis(coll="candidate_boost", field="particleNetWithMass_ZvsQCD",
        #          bins=_SCORE_BINS,
        #          label=r"fatjet ZvsQCD"),
        #     Axis(coll="candidate_boost", field="tau21",
        #          bins=_T21_BINS,
        #          label=r"$\tau_{21}$"),
        # ]),
        # "fj_XqqVsQCD_tau21": HistConf([
        #     Axis(coll="candidate_boost", field="particleNet_XqqVsQCD",
        #          bins=_SCORE_BINS,
        #          label=r"fatjet XqqVsQCD"),
        #     Axis(coll="candidate_boost", field="tau21",
        #          bins=_T21_BINS,
        #          label=r"$\tau_{21}$"),
        # ]),
    },
)
