# config_fiducial_v4_genonly.py
#
# TRUE gen-level yields of the v4 fiducial region, for the fiducial cross
# section fit: sigma_fid(predicted) and N_fid(variation)/N_fid(nominal) for
# every theory weight variation (read by make_fiducial_gen_yields.py).
#
# Same fiducial categories as config_fiducial_v4.py, with the two things
# removed that make its fid_* yields a reco-level quantity:
#
#   1. NO reco skim. config_fiducial_v4.py skims on nPV / event flags /
#      nLepton / nJet / MET / HLT before any category is evaluated, so its
#      fid_* categories count fiducial events THAT ALSO PASS THE RECO SKIM AND
#      TRIGGER (sum_genweights is taken before the skim, so the loss shows up
#      as a smaller acceptance). The v4 fiducial has no MET or jet-count cut
#      at all, so the reco MET/jet skim removes events it is meant to keep.
#   2. Generator-side weights only (genWeight, lumi, XS + the theory weights).
#      No pileup, lepton, b-tag, prefiring, tagger or trigger scale factors:
#      they belong to the reconstruction, not to the fiducial cross section.
#
# IT MUST RUN ON UNSKIMMED SIGNAL NANOAOD. rare_skim.json is already skimmed:
# the events that fail that skim are not in the files, and no config can
# bring them back. Point DATASET_JSON at the unskimmed dipoleRecoil datasets.
#
# The reco object preselection of the parent workflow still runs (the gen
# workflow subclasses it), but no cut and no weight uses a reco quantity.
from config_gen_signal import *
from config_gen_signal import parameters, localdir
import config_gen_signal, cloudpickle
cloudpickle.register_pickle_by_value(config_gen_signal)
from custom_cut_functions_gen import make_gen_v4

DATASET_JSON = f"{localdir}/datasets/rare_unskimmed.json"   # <-- set to the unskimmed signal datasets

categories = {"baseline": [passthrough]}
for c in ("mu", "e"):
    categories[f"fid_boo_{c}"] = [make_gen_v4("v4_boosted_kin", c)]
    categories[f"fid_res_{c}"] = [make_gen_v4("v4_resolved_kin", c)]

cfg = Configurator(
    parameters=parameters,
    datasets={
        "jsons": [DATASET_JSON],
        "filter": {
            "samples": [
                "WminusTo2JZTo2LJJ_dipoleRecoil_EWK_LO_SM_MJJ100PTJ10_TuneCP5_13TeV-madgraph-pythia8",
                "WminusToLNuWminusTo2JJJ_dipoleRecoil_EWK_LO_SM_MJJ100PTJ10_TuneCP5_13TeV-madgraph-pythia8",
                "WminusToLNuZTo2JJJ_dipoleRecoil_EWK_LO_SM_MJJ100PTJ10_TuneCP5_13TeV-madgraph-pythia8",
                "WplusTo2JWminusToLNuJJ_dipoleRecoil_EWK_LO_SM_MJJ100PTJ10_TuneCP5_13TeV-madgraph-pythia8",
                "WplusTo2JZTo2LJJ_dipoleRecoil_EWK_LO_SM_MJJ100PTJ10_TuneCP5_13TeV-madgraph-pythia8",
                "WplusToLNuWminusTo2JJJ_dipoleRecoil_EWK_LO_SM_MJJ100PTJ10_TuneCP5_13TeV-madgraph-pythia8",
                "WplusToLNuWplusTo2JJJ_dipoleRecoil_EWK_LO_SM_MJJ100PTJ10_TuneCP5_13TeV-madgraph-pythia8",
                "WplusToLNuZTo2JJJ_dipoleRecoil_EWK_LO_SM_MJJ100PTJ10_TuneCP5_13TeV-madgraph-pythia8",
                "ZTo2LZTo2JJJ_dipoleRecoil_EWK_LO_SM_MJJ100PTJ10_TuneCP5_13TeV-madgraph-pythia8",
            ],
            "year": ["2018"],
        },
    },
    workflow=VBSGenLevelProcessor,
    skim=[passthrough],
    preselections=[passthrough],
    categories=categories,
    weights_classes=common_weights + [LHEScaleWeightWrapper, LHEPdfWeightWrapper],
    weights={
        "common": {
            "inclusive": ["genWeight", "lumi", "XS",
                          "sf_partonshower_isr", "sf_partonshower_fsr",
                          "LHEScaleWeight", "LHEPdfWeight"],
        },
        "bysample": {},
    },
    calibrators=default_calibrators_sequence+[MuonsRochesterCalibrator]+[ElectronsScaleSmearingLegacyCalibrator],
    variations={
        "weights": {"common": {"inclusive": ["sf_partonshower_isr", "sf_partonshower_fsr", "LHEScaleWeight", "LHEPdfWeight"]}, "bysample": {}},
    },
    variables={
        # any one histogram: make_fiducial_gen_yields.py integrates it with
        # flow, per category and per variation (-1 = no reco pair -> underflow)
        "reco_mjj_vbs": HistConf([Axis(coll="events", field="reco_mjj_vbs", bins=60, start=0, stop=3000, label=r"reco $m_{jj}$ [GeV]")]),
    },
)
