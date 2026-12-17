# config_btag_eff_2022.py
#
# MC b-tagging efficiency pass for the 2022 postEE fixed-working-point b-tag weight
# (BTV method 1a, btag_fixedwp_2022.py). BTV provides only the SFs
# (deepJet_comb / deepJet_light); the MC efficiencies eps_L, eps_T(flavour, pT, |eta|)
# of btagDeepFlavB must come from our own MC. 2022 counterpart of config_btag_eff_2024.py.
#
# Selection: object definitions, skim and preselection of the 2022 production config
# (config_semilep_evaluateMC_qvgcal_addscaleweight_v10.py; no b-tag requirement --
# the b-veto / b-accept cuts are only in the categories), all jets of JetGoodBtagAcc
# (= the jets counted by nBJetLoose / nBJetTight). Nominal only.
#
# Only FILE_FRACTION of the files of each MC dataset is processed. The datasets are
# skims (isSkim) or private samples without pre-skim sum_genweights metadata, so
# PocketCoffea normalises each dataset with the sum of weights of the processed
# events: the relative weights between datasets (needed when several samples are
# combined into one map) stay correct.
#
# Samples: the 2022 postEE v10 production set (VBSfit config/inputs_2022postEE_v10.yaml)
# + WGtoLNuG-1Jets. The W/DY 1J/2J jet-binned samples are only used below the pT(V)
# slices, with the stitching preselection: config_btag_eff_2022_stitch.py.
#
# Run (as the 2024 one, e.g. with the dask/condor runner options), then:
#   python derive_btag_eff_2024.py output_btageff_2022/output_all.coffea \
#       output_btageff_2022_stitch/output_all.coffea \
#       -o params/btag_eff_2022_postEE.json --map-name btag_eff_2022_postEE \
#       --label "btagDeepFlavB (2022 postEE Summer22EE)"
# The production config picks up params/btag_eff_2022_postEE.json automatically.
import os, json, math
import cloudpickle
import config_semilep_evaluateMC_qvgcal_addscaleweight_v10 as main_cfg
from pocket_coffea.utils.configurator import Configurator
from pocket_coffea.parameters.cuts import passthrough
from pocket_coffea.parameters.histograms import HistConf, Axis
from pocket_coffea.lib.weights.common import common_weights
from pocket_coffea.lib.weights.common.weights_run3 import SF_ele_trigger
from custom_cut_functions import vbs_semileptonic_presel

cloudpickle.register_pickle_by_value(main_cfg)

localdir = os.path.dirname(os.path.abspath(__file__))
YEAR = "2022_postEE"

FILE_FRACTION = 0.05   # fraction of each dataset's files to process
MIN_FILES = 3          # ...but at least this many (or all, if fewer)

_T = "_TuneCP5_13p6TeV_amcatnloFXFX-pythia8"
# jet-binned W/DY: only with the low-pT(V) stitching preselection (config_btag_eff_2022_stitch.py)
STITCH_SAMPLES = [f"WtoLNu-2Jets_{j}J{_T}" for j in (1, 2)] + \
                 [f"DYto2L-2Jets_MLL-50_{j}J{_T}" for j in (1, 2)]
MC_SAMPLES = (
    [f"WtoLNu-2Jets_0J{_T}"]
    + [f"WtoLNu-2Jets_PTLNu-{b}_{j}J{_T}" for j in (1, 2)
       for b in ("40to100", "100to200", "200to400", "400to600", "600")]
    + [f"DYto2L-2Jets_MLL-50_0J{_T}"]
    + [f"DYto2L-2Jets_MLL-50_PTLL-{b}_{j}J{_T}" for j in (1, 2)
       for b in ("40to100", "100to200", "200to400", "400to600", "600")]
    + ["TTto2L2Nu_TuneCP5_13p6TeV_powheg-pythia8", "TTtoLNu2Q_TuneCP5_13p6TeV_powheg-pythia8",
       "TbarBQ_t-channel_4FS_TuneCP5_13p6TeV_powheg-madspin-pythia8",
       "TBbarQ_t-channel_4FS_TuneCP5_13p6TeV_powheg-madspin-pythia8",
       "TBbartoLplusNuBbar-s-channel-4FS_TuneCP5_13p6TeV_amcatnlo-pythia8",
       "TbarBtoLminusNuB-s-channel-4FS_TuneCP5_13p6TeV_amcatnlo-pythia8",
       "TbarWplus_DR_AtLeastOneLepton_TuneCP5_13p6TeV_powheg-pythia8",
       "TWminus_DR_AtLeastOneLepton_TuneCP5_13p6TeV_powheg-pythia8"]
    + [f"{p}{_T}" for p in ("ssWWunpolarized", "osWWunpolarized_Wptojj_Wmtolv",
                            "osWWunpolarized_Wptolv_Wmtojj", "WZunpolarized_Wmtolv_Ztojj",
                            "WZunpolarized_Wptolv_Ztojj")]
    + [f"{p}_QCD{_T}" for p in ("ssWWunpolarized", "osWWunpolarized_Wptojj_Wmtolv",
                                "osWWunpolarized_Wptolv_Wmtojj", "WZunpolarized_Wmtolv_Ztojj",
                                "WZunpolarized_Wptolv_Ztojj")]
    + ["ZZZ_TuneCP5_13p6TeV_amcatnlo-pythia8",
       "WGtoLNuG-1Jets_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
       "ZGto2LG-1Jets_ntgc_5f_TuneCP5_13p6TeV_madgraphMLM-pythia8",
       "VBFtoLNu_TuneCP5_13p6TeV_madgraph-pythia8"]
)

# Binning of the maps (as 2024). eta is filled signed and folded into |eta| by
# derive_btag_eff_2024.py; pT overflow goes to the last bin.
PT_BINS = [30, 50, 70, 100, 140, 200, 300, 600, 1000]
ABSETA_BINS = [0.0, 0.6, 1.2, 1.8, 2.5]
ETA_BINS = sorted({-x for x in ABSETA_BINS} | set(ABSETA_BINS))

_btag = main_cfg.parameters.btagging.working_point[YEAR]
BTAG_ALGO = _btag["btagging_algorithm"]                   # btagDeepFlavB
WP_L, WP_T = float(_btag["btagging_WP"]["L"]), float(_btag["btagging_WP"]["T"])
SCORE_BINS = [0.0, WP_L, WP_T, 1.0]   # fail L | pass L, fail T | pass T

WEIGHTS = ["genWeight", "lumi", "XS", "pileup",
           "sf_mu_id", "sf_mu_iso", "sf_mu_trigger",
           "sf_ele_id", "sf_ele_reco", "sf_ele_trigger"]

VARIABLES = {
    "btag_eff": HistConf(
        [
            # numeric bins: [0,4) udsg, [4,5) c, [5,6) b
            Axis(coll="JetGoodBtagAcc", field="hadronFlavour", type="variable", bins=[0, 4, 5, 6],
                 label="hadron flavour"),
            Axis(coll="JetGoodBtagAcc", field="pt", type="variable", bins=PT_BINS,
                 label=r"jet $p_T$ [GeV]"),
            Axis(coll="JetGoodBtagAcc", field="eta", type="variable", bins=ETA_BINS,
                 label=r"jet $\eta$"),
            Axis(coll="JetGoodBtagAcc", field=BTAG_ALGO, type="variable", bins=SCORE_BINS,
                 label=f"{BTAG_ALGO} (fail L / L not T / T)"),
        ],
        variations=False,
    ),
    # event-level cross-check of the region b-tag multiplicities
    "nBJetLoose": HistConf([Axis(coll="events", field="nBJetLoose", bins=6, start=0, stop=6,
                                 label="N(b jets DeepJet loose)")], variations=False),
    "nBJetTight": HistConf([Axis(coll="events", field="nBJetTight", bins=6, start=0, stop=6,
                                 label="N(b jets DeepJet tight)")], variations=False),
}


def eff_dataset_json(samples, tag):
    """Subset of the 2022 postEE MC datasets of `samples` (per-sample jsons in datasets/):
    FILE_FRACTION of the files (at least MIN_FILES), evenly spread over each dataset."""
    out = {}
    for sample in samples:
        path = f"{localdir}/datasets/{sample}.json"
        with open(path) as f:
            content = json.load(f)
        for name, ds in content.items():
            md = ds["metadata"]
            if md.get("year") != YEAR or str(md.get("isMC")) != "True":
                continue
            files = ds["files"]
            n = min(len(files), max(MIN_FILES, math.ceil(FILE_FRACTION * len(files))))
            step = len(files) / n
            md = {k: v for k, v in md.items() if k not in ("sum_genweights", "sum_signOf_genweights")}
            out[name] = {**ds, "metadata": md, "files": [files[int(i * step)] for i in range(n)]}
    missing = sorted(set(samples) - {ds["metadata"]["sample"] for ds in out.values()})
    if missing:
        raise ValueError(f"No {YEAR} MC dataset for: {missing}")
    os.makedirs(f"{localdir}/datasets/subsets", exist_ok=True)
    path = f"{localdir}/datasets/subsets/{YEAR}_btageff_{tag}.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=4)
    return path


def make_eff_cfg(samples, preselection, tag):
    return Configurator(
        parameters=main_cfg.parameters,
        datasets={
            "jsons": [eff_dataset_json(samples, tag)],
            "filter": {"samples": list(samples), "year": [YEAR]},
        },
        workflow=main_cfg.VBSSemileptonicProcessor,
        skim=main_cfg.SKIM,
        preselections=[preselection],
        categories={"baseline": [passthrough]},
        weights_classes=common_weights + [SF_ele_trigger],
        weights={"common": {"inclusive": WEIGHTS}},
        variations={"weights": {"common": {"inclusive": []}},
                    "shape": {"common": {"inclusive": []}}},
        variables=VARIABLES,
    )


cfg = make_eff_cfg(MC_SAMPLES, vbs_semileptonic_presel, tag="main")
