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
import warnings


import workflow_evaluate_qvgcal_WvsQCDcal_v8, custom_cut_functions
from workflow_evaluate_qvgcal_WvsQCDcal_v8 import VBSSemileptonicProcessor, _WVSQCD_SYST_KEYS
from custom_cut_functions import (
    nLepton_skim_cut,
    nJet_skim_cut,
    vbs_semileptonic_ptg_stitch_presel,
    whad_window_cut_e,
    met_skim_cut,
    qcd_validate,
    whad_window_cut_bveto_e,
    msd_window_cut_bveto_e,
    whad_windowinvert_cut_bveto_e,
    msd_windowinvert_cut_bveto_e,
    whad_window_cut_baccept_e,
    msd_window_cut_baccept_e,
    whad_window_cut_mu,
    whad_window_cut_bveto_mu,
    msd_window_cut_bveto_mu,
    whad_windowinvert_cut_bveto_mu,
    msd_windowinvert_cut_bveto_mu,
    whad_window_cut_baccept_mu,
    msd_window_cut_baccept_mu
)

class LHEScaleWeightWrapper(WeightWrapper):
    """LHE renormalization and factorization scale uncertainties.
    LHEScaleWeight is already normalized as w_var/w_nominal in NanoAOD.
      renorm_scale: down=LHEScaleWeight[:,1], up=LHEScaleWeight[:,7]
      fact_scale:   down=LHEScaleWeight[:,3], up=LHEScaleWeight[:,5]
    """
    name = "LHEScaleWeight"
    has_variations = True
    isMC_only = True
    _variations = ["renorm_scale", "fact_scale"]

    def __init__(self, parameters, metadata):
        super().__init__(parameters, metadata)

    def compute(self, events, size, shape_variation):
        if shape_variation == "nominal":
            if not hasattr(events, "LHEScaleWeight"):
                ones = np.ones(size)
                return WeightDataMultiVariation(
                    name=self.name,
                    nominal=ones,
                    variations=self._variations,
                    up=[ones, ones],
                    down=[ones, ones],
                )
            w = events.LHEScaleWeight
            return WeightDataMultiVariation(
                name=self.name,
                nominal=np.ones(size),
                variations=self._variations,
                up=[ak.to_numpy(w[:, 7]), ak.to_numpy(w[:, 5])],
                down=[ak.to_numpy(w[:, 1]), ak.to_numpy(w[:, 3])],
            )
        else:
            return WeightData(name=self.name, nominal=np.ones(size))


_REPL_LO, _REPL_HI = 1, 101
_N_REPL = _REPL_HI - _REPL_LO


def replica_envelope(vals, n_members):
    """Per-event mean and RMS over the PDF replica members.

    vals      : (n_events, 100) replica weights, already padded with 1.0
    n_members : (n_events,) how many LHEPdfWeight members the event really has

    Members the sample does not have are excluded rather than counted as 1.0 --
    a 33-member sample padded to 100 would otherwise get 68 identical entries
    at exactly 1.0, which pulls the mean toward 1 and shrinks the RMS by roughly
    sqrt(32/100). The padding still has to happen for the indexing to work, so
    the mask is what makes the reduction correct.

    Returns (mean, rms) with mean=1, rms=0 for events with fewer than two
    usable replicas, where a spread is not defined.
    """
    vals = np.asarray(vals, dtype=float)
    n_members = np.asarray(n_members)

    idx = np.arange(_REPL_LO, _REPL_HI)[None, :]
    valid = (idx < n_members[:, None]) & np.isfinite(vals)
    count = valid.sum(axis=1)

    masked = np.where(valid, vals, np.nan)
    # An event with 0 or 1 usable replicas makes nanmean/nanstd emit
    # "Mean of empty slice" / "Degrees of freedom <= 0". Those rows are
    # replaced below, and left unsuppressed they are printed once per chunk
    # for every short-member sample.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = np.nanmean(masked, axis=1)
        # ddof=1: the replicas are a sample from the PDF distribution.
        rms = np.nanstd(masked, axis=1, ddof=1)

    enough = count >= 2
    mean = np.where(enough & np.isfinite(mean), mean, 1.0)
    rms = np.where(enough & np.isfinite(rms), rms, 0.0)
    return mean, rms


class LHEPdfWeightWrapper(WeightWrapper):
    """LHE PDF and alpha_S uncertainties from LHEPdfWeight.

    For the standard 103-member set:
      [1]-[100]: PDF replicas
      [101]/[102]: alpha_S up/down.

    The 100 replicas are reduced to a SINGLE 'pdf' variation per event, from
    their mean and RMS:

        up   = mean + rms
        down = mean - rms

    rather than being stored as 100 independent variations. They are replicas
    drawn from one PDF distribution, not orthogonal eigenvectors, so treating
    each as its own nuisance both overcounts the uncertainty and gives the fit
    100 knobs that are not independent.

    Note this is a PER-EVENT reduction, so a bin's uncertainty comes out as
    sum_i w_i * rms_i. That is the fully-correlated limit -- it assumes every
    event in a bin moves together under a replica. The per-bin replica RMS,
    RMS_k(sum_i w_i r_i^(k)), is smaller wherever the replicas decorrelate
    across events, so this is the conservative direction.

    Samples with shorter sets (101 members: no alpha_S; 33 members: fewer
    replicas) use only the members they have; alpha_S gets unit weights when
    absent.
    """
    name = "LHEPdfWeight"
    has_variations = True
    isMC_only = True
    _variations = ["pdf", "alpha_S"]

    def __init__(self, parameters, metadata):
        super().__init__(parameters, metadata)

    def compute(self, events, size, shape_variation):
        if shape_variation != "nominal":
            return WeightData(name=self.name, nominal=np.ones(size))

        ones = np.ones(size)
        if not hasattr(events, "LHEPdfWeight"):
            return WeightDataMultiVariation(
                name=self.name, nominal=ones, variations=self._variations,
                up=[ones] * len(self._variations),
                down=[ones] * len(self._variations),
            )

        w_raw = events.LHEPdfWeight
        n = ak.to_numpy(ak.num(w_raw))
        # pad so indices up to 102 always exist; padded members -> 1.0
        w = ak.fill_none(ak.pad_none(w_raw, 103, axis=1, clip=False), 1.0)

        def member(i):
            # only trust members the sample actually has
            return np.where(n > i, ak.to_numpy(w[:, i]), 1.0)

        replicas = ak.to_numpy(w[:, _REPL_LO:_REPL_HI])
        mean, rms = replica_envelope(replicas, n)

        pdf_up = mean + rms
        pdf_down = np.maximum(mean - rms, 0.0)

        return WeightDataMultiVariation(
            name=self.name,
            nominal=ones,
            variations=self._variations,
            up=[pdf_up, member(101)],
            down=[pdf_down, member(102)],
        )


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


cloudpickle.register_pickle_by_value(workflow_evaluate_qvgcal_WvsQCDcal_v8)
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
    f"{localdir}/params/jets_calibration_fullvar.yaml",
    f"{localdir}/params/pileup.yaml",
    f"{localdir}/params/classifiers_v8.yaml",
    update=True,
)

#PileupWeight = WeightLambda.wrap_func(
#    name="PileupWeight",
#    function=lambda params, metadata, events, size, shape_variations:
#        sf_pileup_reweight(params, events, metadata["year"]),
#    has_variations=True  # no list of variations it means only up and down
#    )

class QvGSFWeight(WeightWrapper):
    """Per-event QvG scale factor: product over leading 4 jets of btagPNetQvG_SF.
    Variations: stat (correctionlib), isr, fsr, jes, jer, pu (from diag.npz).
    """
    name = "sf_qvg"
    has_variations = True

    def __init__(self, parameters, metadata):
        super().__init__(parameters, metadata)
        self._variations = ["stat", "isr", "fsr", "jes", "jer", "pu"]

    def compute(self, events, size, shape_variation):
        if shape_variation == "nominal":
            return WeightDataMultiVariation(
                name=self.name,
                nominal=ak.to_numpy(events.sf_qvg_central),
                variations=["stat", "isr", "fsr", "jes", "jer", "pu"],
                up=[ak.to_numpy(events.sf_qvg_stat_up),
                    ak.to_numpy(events.sf_qvg_isr_up),
                    ak.to_numpy(events.sf_qvg_fsr_up),
                    ak.to_numpy(events.sf_qvg_jes_up),
                    ak.to_numpy(events.sf_qvg_jer_up),
                    ak.to_numpy(events.sf_qvg_pu_up)],
                down=[ak.to_numpy(events.sf_qvg_stat_dn),
                      ak.to_numpy(events.sf_qvg_isr_dn),
                      ak.to_numpy(events.sf_qvg_fsr_dn),
                      ak.to_numpy(events.sf_qvg_jes_dn),
                      ak.to_numpy(events.sf_qvg_jer_dn),
                      ak.to_numpy(events.sf_qvg_pu_dn)],
            )
        else:
            return WeightData(name=self.name, nominal=ak.to_numpy(events.sf_qvg_central))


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


_RESOLVED_BINS = [0.0, 0.15, 0.3, 0.45, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0]
_BOOSTED_BINS = [0.0, 0.15, 0.3, 0.45, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 1.0]
_BOOSTED_WWvsWZ_BINS = [0.0, 0.075, 0.15, 0.25, 0.4, 0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 1.0]
_RESOLVED_WWvsWZ_BINS = [0.0, 0.35, 0.4, 0.425, 0.45, 0.5, 0.55, 0.575, 0.6, 0.625, 0.65, 1.0]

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
            #f"{localdir}/datasets/TT_TuneCP5_13p6TeV_powheg-pythia8.json",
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
            f"{localdir}/datasets/WGtoLNuG-1Jets_PTG-10to100_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json",
            f"{localdir}/datasets/WGtoLNuG-1Jets_PTG-100to200_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json",
            f"{localdir}/datasets/WGtoLNuG-1Jets_PTG-200to400_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json",
            f"{localdir}/datasets/WGtoLNuG-1Jets_PTG-400to600_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json",
            f"{localdir}/datasets/WGtoLNuG-1Jets_PTG-600_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json",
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

            # #########
            # ## RUN 3 QCD-VV BKG
            # ########
            f"{localdir}/datasets/ssWWunpolarized_QCD_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json",
            f"{localdir}/datasets/osWWunpolarized_Wptojj_Wmtolv_QCD_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json",
            f"{localdir}/datasets/osWWunpolarized_Wptolv_Wmtojj_QCD_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json",
            f"{localdir}/datasets/WZunpolarized_Wmtolv_Ztojj_QCD_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json",
            f"{localdir}/datasets/WZunpolarized_Wptolv_Ztojj_QCD_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.json",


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
            "WGtoLNuG-1Jets_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
            #"WGtoLNuG-1Jets_PTG-10to100_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
            #"WGtoLNuG-1Jets_PTG-100to200_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
            #"WGtoLNuG-1Jets_PTG-200to400_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
            #"WGtoLNuG-1Jets_PTG-400to600_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
            #"WGtoLNuG-1Jets_PTG-600_TuneCP5_13p6TeV_amcatnloFXFX-pythia8"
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

            # #######
            # # RUN 3 QCD-VV BKG
            # #######
            #"ssWWunpolarized_QCD_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
            #"osWWunpolarized_Wptojj_Wmtolv_QCD_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
            #"osWWunpolarized_Wptolv_Wmtojj_QCD_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
            #"WZunpolarized_Wmtolv_Ztojj_QCD_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
            #"WZunpolarized_Wptolv_Ztojj_QCD_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
            #"WpWpJJ-EWK_TuneCP5_13p6TeV-powheg-pythia8",
            #"WmWmJJ-EWK_TuneCP5_13p6TeV-powheg-pythia8",

            #########
            ## SOME DATA
            #########
            #"SingleMuon", ## 2017B Single Muon dataset
            #"EGamma",
            #"Muon"
            ],
            "year": ["2022_postEE"]
        },
    },
    workflow=VBSSemileptonicProcessor,


    skim=[
        get_nPVgood(1),    # nPV>0
        eventFlags,        # PileupID
        goldenJson,
        nLepton_skim_cut,
        nJet_skim_cut,
        met_skim_cut,
        get_HLTsel(primaryDatasets=["SingleMuon", "EGamma"]),
        get_JetVetoMap()
    ],

    # 2) preselections
    preselections=[vbs_semileptonic_ptg_stitch_presel],


    categories={
        "baseline": [passthrough],
        # # "whad_peak_e": [whad_window_cut_e],  # |mjj^W - 80.4| < window
        "boosted_e": [msd_window_cut_bveto_e],
        "boosted_e_WCR": [msd_windowinvert_cut_bveto_e],
        "boosted_e_TTCR": [msd_window_cut_baccept_e],
        "resolved_e":  [whad_window_cut_bveto_e],
        "resolved_e_WCR" :[whad_windowinvert_cut_bveto_e],
        "resolved_e_TTCR" :[whad_window_cut_baccept_e],
        #"whad_peak_mu": [whad_window_cut_mu],  # |mjj^W - 80.4| < window
        "boosted_mu": [msd_window_cut_bveto_mu],
        "resolved_mu":  [whad_window_cut_bveto_mu],
        "resolved_mu_WCR" :[whad_windowinvert_cut_bveto_mu],
        "resolved_mu_TTCR" :[whad_window_cut_baccept_mu],
        "boosted_mu_WCR": [msd_windowinvert_cut_bveto_mu],
        "boosted_mu_TTCR": [msd_window_cut_baccept_mu],
    },


    weights_classes=common_weights+[SF_ele_trigger, LHEScaleWeightWrapper, LHEPdfWeightWrapper, QvGSFWeight, Tau21SFWeight],#+[PileupWeight],
    #weights={"common": {"inclusive": ["genWeight", "lumi", "XS", "PileupWeight", "sf_mu_id", "sf_mu_iso", "sf_ele_id", "sf_ele
    #weights={"common": {"inclusive": ["genWeight", "lumi", "XS", "pileup", "sf_mu_id", "sf_mu_iso", "sf_ele_id", "sf_ele_reco","sf_mu_trigger","sf_ele_trigger","sf_btag","sf_btag_calib"]}},
    weights={"common": {"inclusive": ["genWeight", "lumi", "XS", "pileup", "sf_mu_id", "sf_mu_iso", "sf_ele_id", "sf_ele_reco","sf_mu_trigger","sf_ele_trigger","sf_btag","LHEScaleWeight","LHEPdfWeight","sf_partonshower_isr","sf_partonshower_fsr","sf_qvg","sf_tau21"]}},
    #variations={"weights": {"common": {"inclusive": ["pileup", "sf_mu_id","sf_mu_iso","sf_ele_id","sf_ele_reco","sf_mu_trigger","sf_ele_trigger","sf_btag"]}}}, #"pileup"
   variations={"weights": {"common": {"inclusive": ["pileup", "sf_mu_id","sf_mu_iso","sf_ele_id","sf_ele_reco","sf_mu_trigger","sf_ele_trigger","sf_btag","LHEScaleWeight","LHEPdfWeight","sf_partonshower_isr","sf_partonshower_fsr","sf_qvg","sf_tau21"]}},
               "shape": {"common": {"inclusive": ['jet_calibration', 'electron_scale_and_smearing', 'muons_scale_and_resolution']}}
           }, #"pileup"
    variables={
        # "psweight":     HistConf([Axis(coll="events", field="PSWeight", bins=30, start=-1.0, stop=12, label="PSWeight")]),
        # "lheweight":        HistConf([Axis(coll="events", field="LHEWeight", bins=30, start=-1.0, stop=12, label="LHEWeight")]),
        # "LHEReweightingWeight":     HistConf([Axis(coll="events", field="LHEReweightingWeight", bins=50, start=-1.0, stop=40, label="LHEReweightingWeight")]),
        # "LHEPdfWeight":     HistConf([Axis(coll="events", field="LHEPdfWeight", bins=50, start=-1, stop=40, label="LHEpdfweight")]),
        # "LHEScaleWeight":       HistConf([Axis(coll="events", field="LHEScaleWeight", bins=50, start=-1, stop=40, label="(LHEScaleWeight)")]),
        "nJets":      HistConf([Axis(coll="events", field="nJetGood", bins=12, start=0, stop=12, label="N(jets)")]),
        "nBJetTight":     HistConf([Axis(coll="events", field="nBJetTight", bins=8, start=0, stop=8, label="N(bjets deepflav tight)")]),
        "nBJetLoose":    HistConf([Axis(coll="events", field="nBJetLoose", bins=8, start=0, stop=8, label="N(bjets deepflav loose)")]),
        "nCentralJets": HistConf([Axis(coll="events", field="nCentralJetsGood", bins=12, start=0, stop=12, label="N(Central Jets)")]),
        "nFatJets": HistConf([Axis(coll="events", field="nFatJetGood", bins=4, start=0, stop=4, label="N(Fat Jets)")]),
        "nLeptonLoose":      HistConf([Axis(coll="events", field="nLeptonLoose", bins=4, start=0, stop=4, label="N(Lepton Loose)")]),
        "nFatJetCandidate": HistConf([Axis(coll="events", field="nFatJetCandidate", bins=4, start=0, stop=4, label="N(Candidate Fat Jets)")]),
        "nMuonGood":     HistConf([Axis(coll="events", field="nMuonGood", bins=6, start=0, stop=6, label="N(muon good)")]),
        "nElectronGood":      HistConf([Axis(coll="events", field="nElectronGood", bins=6, start=0, stop=6, label="N(electron good)")]),
        "nLeptonGood":    HistConf([Axis(coll="events", field="nLeptonGood", bins=6, start=0, stop=6, label="N(lepton good)")]),

        #PV check
        'npvs':   HistConf([Axis(coll="PV", field="npvs", bins=20, start=0, stop=100, label="nPV")]),
        'npvsGood':   HistConf([Axis(coll="PV", field="npvsGood", bins=20, start=0, stop=100, label=r"$nPV_{good}$")]),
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
        "neutrino_pz":  HistConf([Axis(coll="events", field="neutrino_pz", bins=50, start=0, stop=250, label=r"$p_z^{\nu}$ [GeV]")]),
        "neutrino_eta":  HistConf([Axis(coll="events", field="neutrino_eta", bins=32, start=-4.0, stop=4.0, label=r"$\eta^{\nu}$ [GeV]")]),

        # Tagging jets (VBS)
        "mjj_vbs":    HistConf([Axis(coll="vbsjets", field="mass", bins=50, start=0, stop=4000, label=r"$M_{jj}^{VBS}$ [GeV]")]),
        "deta_vbs":   HistConf([Axis(coll="vbsjets", field="delta_eta", bins=36, start=0, stop=9.0, label=r"$|\Delta\eta_{jj}^{VBS}|$")]),

        "jet_id":   HistConf([Axis(coll="JetGood", field="jetId", bins=10, start=0, stop=10, label="Jet id")]),
        "jet_rel_iso":  HistConf([Axis(coll="LeptonGood", field="jetRelIso", bins=50, start=0, stop=2, label="Jet iso in lep")]),
        #"lepton pdg":  HistConf([Axis(coll="LeptonGood", field="pdgId", bins=50, start=-15, stop=15, label="lepton id")]),
        "dxy_mu":   HistConf([Axis(coll="LeptonGood", field="dxy", bins=50, start=0, stop=0.5, label="dxy mu")]),
        "dxy_ele":  HistConf([Axis(coll="LeptonGood", field="dxy", bins=50, start=0, stop=0.2, label="dxy ele")]),
        "dz_mu":    HistConf([Axis(coll="LeptonGood", field="dz", bins=50, start=0, stop=1, label="dz mu")]),
        "dz_ele":   HistConf([Axis(coll="LeptonGood", field="dz", bins=50, start=0, stop=0.5, label="dz ele")]),

        # W hadronic
        "m_jj_w":     HistConf([Axis(coll="w_had_jets", field="mass", bins=80, start=0, stop=150, label=r"$M_{jj}^{W\,had}$ [GeV]")]),
        "pt_jj_w":     HistConf([Axis(coll="w_had_jets", field="pt", bins=40, start=0, stop=210, label=r"$p_T(jj^{W\,had})$ [GeV]")]),
        "dR_w_had":   HistConf([Axis(coll="w_had_jets", field="dR", bins=40, start=0.0, stop=4.0, label=r"$\Delta R(jj)^{W\,had}$")]),
        "eta_w_had1":   HistConf([Axis(coll="w_had_jet1", field="eta", bins=48, start=-4.0, stop=4.0, label=r"$\eta(j2_{W\,had})$ [GeV]")]),
        "eta_w_had2":   HistConf([Axis(coll="w_had_jet2", field="eta", bins=48, start=-4.0, stop=4.0, label=r"$\eta(j2_{W\,had})$ [GeV]")]),
        "pt_w_had1":   HistConf([Axis(coll="w_had_jet1", field="pt", bins=60, start=0.0, stop=300.0, label=r"$p_T(j1_{W\,had})$ [GeV]")]),
        "pt_w_had2":   HistConf([Axis(coll="w_had_jet2", field="pt", bins=60, start=0.0, stop=300.0, label=r"$p_T(j2_{W\,had})$ [GeV]")]),
        "phi_w_had1":   HistConf([Axis(coll="w_had_jet1", field="phi", bins=48, start=-4.0, stop=4.0, label=r"$\phi(j2_{W\,had})$ [GeV]")]),
        "phi_w_had2":   HistConf([Axis(coll="w_had_jet2", field="phi", bins=48, start=-4.0, stop=4.0, label=r"$\phi(j2_{W\,had})$ [GeV]")]),
        # jets leading
        "pt_tag1":    HistConf([Axis(coll="jet1", field="pt", bins=60, start=0, stop=300, label=r"$p_T(j_1)$ [GeV]")]),
        "pt_tag2":    HistConf([Axis(coll="jet2", field="pt", bins=60, start=0, stop=300, label=r"$p_T(j_2)$ [GeV]")]),
        "eta_tag1":   HistConf([Axis(coll="jet1", field="eta", bins=48, start=-4.8, stop=4.8, label=r"$\eta(j_1)$")]),
        "eta_tag2":   HistConf([Axis(coll="jet2", field="eta", bins=48, start=-4.8, stop=4.8, label=r"$\eta(j_2)$")]),
        "phi_tag1":   HistConf([Axis(coll="jet1", field="phi", bins=48, start=-4., stop=4., label=r"$\phi(j_1)$")]),
        "phi_tag2":   HistConf([Axis(coll="jet2", field="phi", bins=48, start=-4., stop=4., label=r"$\phi(j_2)$")]),
        # lead lepton
        "eta_lead_lep":   HistConf([Axis(coll="lead_lep", field="eta", bins=32, start=-4.0, stop=4.0, label=r"$\eta^{lead\ lep}$ ")]),
        "pt_lead_lep":   HistConf([Axis(coll="lead_lep", field="pt", bins=40, start=0.0, stop=300.0, label=r"$p_T^{lead\ lep}$ [GeV]")]),
        "phi_lead_lep":   HistConf([Axis(coll="lead_lep", field="phi", bins=32, start=-4.0, stop=4.0, label=r"$\phi^{lead\ lep}$ ")]),

        # leptonic W
        "wleptonic_eta":    HistConf([Axis(coll="events", field="wleptonic_eta", bins=48, start=-2.4, stop=2.4,   label=r"$\eta(W_{lep})$")]),
        "wleptonic_pt":    HistConf([Axis(coll="events", field="wleptonic_pt", bins=40, start=0.0, stop=300.0,   label=r"$p_T(W_{lep})$")]),
        "wleptonic_phi":    HistConf([Axis(coll="events", field="wleptonic_phi", bins=32, start=-4.0, stop=4.0,   label=r"$\phi(W_{lep})$")]),
        # # W fat jet
        "fj_pt":    HistConf([Axis(coll="candidate_boost1", field="pt",  bins=60, start=150, stop=1000, label=r"$p_T(J^{W})$ [GeV]")]),
        "fj_eta":   HistConf([Axis(coll="candidate_boost1", field="eta", bins=48, start=-2.4, stop=2.4,   label=r"$\eta(J^{W})$")]),
        "fj_msd":   HistConf([Axis(coll="candidate_boost1", field="msoftdrop", bins=40, start=0,   stop=200,   label=r"$m_{SD}(J^{W})$ [GeV]")]),
        "fj_t21":   HistConf([Axis(coll="candidate_boost1", field="tau21", bins=32, start=0, stop=1.1,   label=r"$\tau_{21}$")]),


        "fj_XqqVsQCD":   HistConf([Axis(coll="candidate_boost1", field="particleNet_XqqVsQCD", bins=40, start=0, stop=1,   label=r"J^{W} XqqVsQCD")]),

        "fj_WvsQCD_nocal":   HistConf([Axis(coll="candidate_boost1", field="particleNetWithMass_WvsQCD", bins=40, start=0, stop=1,   label=r"J^{W} WvsQCD")]),
        "fj_ZvsQCD_nocal":   HistConf([Axis(coll="candidate_boost1", field="particleNetWithMass_ZvsQCD", bins=40, start=0, stop=1,   label=r"J^{W} ZvsQCD")]),


        #"ak8_ak4_separation":       HistConf([Axis(coll="events", field="separation", bins=40, start=0.0, stop=4.0, label=r"$\Delta R(AK8 to AK4)$")]),

        "z_lep":   HistConf([Axis(coll="events", field="z_lep", bins=40, start=-1.0, stop=1.0, label=r"$Zepp. lepton$")]),
        "z_fat":      HistConf([Axis(coll="events", field="z_fat", bins=40, start=-1.0, stop=1.0, label=r"$Zepp. boosted jet$")]),

        "centrality_resolved":  HistConf([Axis(coll="events", field="centrality_resolved", bins=40, start=-5.0, stop=5.0, label=r"$Centrality_{resolved}$")]),
        "centrality_boosted":   HistConf([Axis(coll="events", field="centrality_boosted", bins=40, start=-5.0, stop=5.0, label=r"$Centrality_{boosted}$")]),

        #"qgl_vbs1_resolved":  HistConf([Axis(coll="events", field="qgl_vbs1_resolved", bins=40, start=0, stop=1.0, label=r"$QGL VBS jet1 (resolved)$")]),
        #"qgl_vbs2_resolved":  HistConf([Axis(coll="events", field="qgl_vbs2_resolved", bins=40, start=0, stop=1.0, label=r"$QGL VBS jet2 (resolved)$")]),

        #"qgl_vbs1_boost":  HistConf([Axis(coll="events", field="qgl_vbs1_boost", bins=40, start=0, stop=1.0, label=r"$QGL VBS jet1 (boosted) $")]),
        #"qgl_vbs2_boost":  HistConf([Axis(coll="events", field="qgl_vbs2_boost", bins=40, start=0, stop=1.0, label=r"$QGL VBS jet2 (boosted)$")]),

        #"qgl_wjet1_resolved":  HistConf([Axis(coll="events", field="qgl_wjet1_resolved", bins=40, start=0, stop=1.0, label=r"$QGL had. W jet 1 $")]),
        #"qgl_wjet1_resolved":  HistConf([Axis(coll="events", field="qgl_wjet2_resolved", bins=40, start=0, stop=1.0, label=r"$QGL had. W jet 2 $")]),
        #"qgl_fatjet":  HistConf([Axis(coll="events", field="qgl_fatjet", bins=40, start=0, stop=1.0, label=r"$QGL AK8 W jet $")]),

        #"w_had_jet1_resolved_RobustParTAK4QG": HistConf([Axis(coll="events", field="w_had_jet1_resolved_RobustParTAK4QG", bins=40, start=0, stop=1.0, label=r"$RobustParTAK4GvQ(W^{had.} j_1)$")]),
        #"w_had_jet2_resolved_RobustParTAK4QG": HistConf([Axis(coll="events", field="w_had_jet2_resolved_RobustParTAK4QG", bins=40, start=0, stop=1.0, label=r"$RobustParTAK4GvQ(W^{had.} j_2)$")]),
        "w_had_jet1_resolved_PNetQvG": HistConf([Axis(coll="w_had_jet1", field="btagPNetQvG", bins=40, start=0, stop=1.0, label=r"$ParticleNetQvG(W^{had.} j_1)$")]),
        "w_had_jet2_resolved_PNetQvG": HistConf([Axis(coll="w_had_jet2", field="btagPNetQvG", bins=40, start=0, stop=1.0, label=r"$ParticleNetQvG(W^{had.} j_2)$")]),
        "w_had_jet1_resolved_DeepFlavQG": HistConf([Axis(coll="w_had_jet1", field="btagDeepFlavQG", bins=40, start=0, stop=1.0, label=r"$DeepJetGvQ(W^{had.} j_1)$")]),
        "w_had_jet2_resolved_DeepFlavQG": HistConf([Axis(coll="w_had_jet2", field="btagDeepFlavQG", bins=40, start=0, stop=1.0, label=r"$DeepJetGvQ(W^{had.} j_2)$")]),

        # VBS jet kinematics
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
        #"RobustParTAK4QG_vbsjet1":  HistConf([Axis(coll="events", field="vbsjet1_RobustParTAK4QG", bins=50, start=0, stop=1, label=r"$RobustParTAK4GvQ(j_1)^{VBS}$")]),
        #"RobustParTAK4QG_vbsjet2":  HistConf([Axis(coll="events", field="vbsjet1_RobustParTAK4QG", bins=50, start=0, stop=1, label=r"$RobustParTAK4GvQ(j_2)^{VBS}$")]),
        # STUPID B JETS CAUSING PROBLEMS

        "bjet_pt":    HistConf([Axis(coll="BJetLoose", field="pt", bins=60, start=0, stop=300, label=r"$p_T(b loose)$ [GeV]")]),
        "bjet_eta":   HistConf([Axis(coll="BJetLoose", field="eta", bins=48, start=-4.8, stop=4.8, label=r"$\eta(b loose)$")]),
        "bjet_phi":   HistConf([Axis(coll="BJetLoose", field="phi", bins=48, start=-4., stop=4., label=r"$\phi(b loose)$")]),

        "bdt_boosted_mu_2D":       HistConf([
            Axis(coll="events", field="bdt_boosted_mu", bins=_BOOSTED_BINS, label="BDT mu boosted"),
            Axis(coll="events", field="bdt_boosted_WW_WZ", bins=_BOOSTED_WWvsWZ_BINS, label="BDT boosted WW vs WZ")],
            extra_weight="sf_wvsqcd_nominal"),
        "bdt_resolved_mu_2D":       HistConf([
            Axis(coll="events", field="bdt_resolved_mu", bins=_RESOLVED_BINS, label="BDT mu resolved (WW)"),
            Axis(coll="events", field="bdt_resolved_WW_WZ", bins=_RESOLVED_WWvsWZ_BINS, label="BDT resolved WW vs WZ")]),
        "bdt_boosted_e_2D":       HistConf([
            Axis(coll="events", field="bdt_boosted_e", bins=_BOOSTED_BINS, label="BDT e boosted (WW)"),
            Axis(coll="events", field="bdt_boosted_WW_WZ", bins=_BOOSTED_WWvsWZ_BINS, label="BDT boosted WW vs WZ")],
            extra_weight="sf_wvsqcd_nominal"),
        "bdt_resolved_e_2D":       HistConf([
            Axis(coll="events", field="bdt_resolved_e", bins=_RESOLVED_BINS, label="BDT e resolved (WW)"),
            Axis(coll="events", field="bdt_resolved_WW_WZ", bins=_RESOLVED_WWvsWZ_BINS, label="BDT resolved WW vs WZ")]),
        "bdt_boosted_mu":       HistConf([Axis(coll="events", field="bdt_boosted_mu", bins=_BOOSTED_BINS, label="BDT mu boosted")],       extra_weight="sf_wvsqcd_nominal"),
        "bdt_resolved_mu":       HistConf([Axis(coll="events", field="bdt_resolved_mu", bins=_RESOLVED_BINS, label="BDT mu resolved")]),
        "bdt_boosted_e":       HistConf([Axis(coll="events", field="bdt_boosted_e", bins=_BOOSTED_BINS, label="BDT e boosted")],         extra_weight="sf_wvsqcd_nominal"),
        "bdt_resolved_e":       HistConf([Axis(coll="events", field="bdt_resolved_e", bins=_RESOLVED_BINS, label="BDT e resolved")]),
        # ── WvsQCD systematic variations for boosted WW BDT histograms ────────
        **{f"bdt_boosted_mu_2D_{k}": HistConf(
            [
                Axis(coll="events", field="bdt_boosted_mu", bins=_BOOSTED_BINS, label="BDT mu boosted"),
                Axis(coll="events", field="bdt_boosted_WW_WZ", bins=_BOOSTED_WWvsWZ_BINS, label="BDT boosted WW vs WZ")
            ],
            extra_weight=f"sf_wvsqcd_{k}", variations=False)
           for k in _WVSQCD_SYST_KEYS if k != "nominal"},
        **{f"bdt_boosted_e_2D_{k}": HistConf(
            [
                Axis(coll="events", field="bdt_boosted_e", bins=_BOOSTED_BINS, label="BDT e boosted"),
                Axis(coll="events", field="bdt_boosted_WW_WZ", bins=_BOOSTED_WWvsWZ_BINS, label="BDT boosted WW vs WZ")
            ],
            extra_weight=f"sf_wvsqcd_{k}", variations=False)
           for k in _WVSQCD_SYST_KEYS if k != "nominal"},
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
        "bdt_boosted_mu_2D_nocal":  HistConf([
            Axis(coll="events", field="bdt_boosted_mu",  bins=_BOOSTED_BINS, label="BDT mu boosted (no QvG+WvsQCD SF)"),
            Axis(coll="events", field="bdt_boosted_WW_WZ",  bins=_BOOSTED_WWvsWZ_BINS, label="BDT boosted (WW vs WZ, no QvG+WvsQCD SF)")
            ],  extra_weight="sf_qvg_central_inv", variations=False),
        "bdt_resolved_mu_2D_nocal": HistConf([
            Axis(coll="events", field="bdt_resolved_mu", bins=_RESOLVED_BINS, label="BDT mu resolved (no QvG SF)"),
            Axis(coll="events", field="bdt_resolved_WW_WZ", bins=_RESOLVED_WWvsWZ_BINS, label="BDT resolved (WW vs WZ, no QvG SF)")
            ], extra_weight="sf_qvg_central_inv", variations=False),
        "bdt_boosted_e_2D_nocal":  HistConf([
            Axis(coll="events", field="bdt_boosted_e",  bins=_BOOSTED_BINS, label="BDT e boosted (no QvG+WvsQCD SF)"),
            Axis(coll="events", field="bdt_boosted_WW_WZ",  bins=_BOOSTED_WWvsWZ_BINS, label="BDT boosted (WW vs WZ, no QvG+WvsQCD SF)")
            ],  extra_weight="sf_qvg_central_inv", variations=False),
        "bdt_resolved_e_2D_nocal": HistConf([
            Axis(coll="events", field="bdt_resolved_e", bins=_RESOLVED_BINS, label="BDT e resolved (no QvG SF)"),
            Axis(coll="events", field="bdt_resolved_WW_WZ", bins=_RESOLVED_WWvsWZ_BINS, label="BDT resolved (WW vs WZ, no QvG SF)")
            ], extra_weight="sf_qvg_central_inv", variations=False),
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
        # ── Note: renorm-QvG histograms are not needed here. ──────────────────
        # The per-process renorm factor C = sumw_noqvgcal[cat] / sumw[cat] is
        # saved in the coffea output and can be applied to any regular histogram
        # in post-processing to restore the pre-SF yield while keeping the shape.
    },
)
