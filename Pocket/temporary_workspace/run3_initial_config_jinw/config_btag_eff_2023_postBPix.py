# config_btag_eff_2023_postBPix.py
#
# MC b-tagging efficiency pass for the 2023 postBPix fixed-working-point b-tag weight (BTV method 1a,
# btag_fixedwp_2023.py). BTV provides only the SFs (particleNet_comb / particleNet_light); the MC
# efficiencies eps_L, eps_T(flavour, pT, |eta|) of btagPNetB must come from our own MC.
# 2023 counterpart of config_btag_eff_2022.py / config_btag_eff_2024.py.
#
# Selection: objects, skim and preselection of the 2023 postBPix analysis config
# (config_semilep_evaluateMC_2023_postBPix.py, incl. the corrected-MET preselection; no b-tag requirement --
# the b-veto / b-accept cuts are only in the categories), all jets of JetGoodBtagAcc (= the jets counted by
# nBJetLoose / nBJetTight). Nominal only, no b-tag weight.
#
# Inputs: the UNSKIMMED per-sample 2023 NanoAODv12 JSONs (datasets/<sample>_2023.json), FILE_FRACTION of the
# files of each MC dataset, without the sum_genweights metadata: PocketCoffea normalises each dataset with the
# sum of weights of its processed events, so the relative weights between datasets (several samples are
# combined into one map) stay correct.
#
# Samples: the MC of the analysis config; the W 1J/2J jet-binned samples only below pT(W) = 40 GeV, with the
# stitching preselection (config_btag_eff_2023_postBPix_stitch.py).
#
# Run (as the analysis config), then:
#   python derive_btag_eff_2024.py output_btageff_2023_postBPix/output_all.coffea \
#       output_btageff_2023_postBPix_stitch/output_all.coffea \
#       -o params/btag_eff_2023_postBPix.json --map-name btag_eff_2023_postBPix \
#       --label "btagPNetB (2023 postBPix Summer23BPix)"
# The analysis config picks up params/btag_eff_2023_postBPix.json automatically.
import os, json, math
import cloudpickle
import config_semilep_evaluateMC_2023_postBPix as main_cfg
from pocket_coffea.utils.configurator import Configurator
from pocket_coffea.parameters.cuts import passthrough
from pocket_coffea.parameters.histograms import HistConf, Axis
from pocket_coffea.lib.weights.common import common_weights
from pocket_coffea.lib.weights.common.weights_run3 import SF_ele_trigger
from custom_cut_functions_2024 import vbs_semileptonic_corrmet_presel

cloudpickle.register_pickle_by_value(main_cfg)

localdir = os.path.dirname(os.path.abspath(__file__))
YEAR = main_cfg.YEAR

FILE_FRACTION = 0.05   # fraction of each dataset's files to process
MIN_FILES = 3          # ...but at least this many (or all, if fewer)

MC_SAMPLES = main_cfg.MC_SAMPLES
STITCH_SAMPLES = main_cfg.W_LOWPT_SAMPLES

# Binning of the maps (as 2022 / 2024). eta is filled signed and folded into |eta| by
# derive_btag_eff_2024.py; pT overflow goes to the last bin.
PT_BINS = [30, 50, 70, 100, 140, 200, 300, 600, 1000]
ABSETA_BINS = [0.0, 0.6, 1.2, 1.8, 2.5]
ETA_BINS = sorted({-x for x in ABSETA_BINS} | set(ABSETA_BINS))

_btag = main_cfg.parameters.btagging.working_point[YEAR]
BTAG_ALGO = _btag["btagging_algorithm"]                   # btagPNetB
WP_L, WP_T = float(_btag["btagging_WP"][BTAG_ALGO]["L"]), float(_btag["btagging_WP"][BTAG_ALGO]["T"])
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
                                 label="N(b jets PNet loose)")], variations=False),
    "nBJetTight": HistConf([Axis(coll="events", field="nBJetTight", bins=6, start=0, stop=6,
                                 label="N(b jets PNet tight)")], variations=False),
}


def eff_dataset_json(samples, tag):
    """Subset of the unskimmed YEAR MC datasets of `samples` (datasets/<sample>_2023.json): FILE_FRACTION of
    the files (at least MIN_FILES), evenly spread over each dataset, without sum_genweights metadata."""
    out = {}
    for sample in samples:
        with open(f"{localdir}/datasets/{sample}_2023.json") as f:
            content = json.load(f)
        for name, ds in content.items():
            md = ds["metadata"]
            if md.get("year") != YEAR or str(md.get("isMC")) != "True":
                continue
            files = ds["files"]
            n = min(len(files), max(MIN_FILES, math.ceil(FILE_FRACTION * len(files))))
            step = len(files) / n
            md = {k: v for k, v in md.items() if k not in ("sum_genweights", "sum_signOf_genweights", "isSkim")}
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
        workflow_options=main_cfg.WORKFLOW_OPTIONS,
        skim=main_cfg.SKIM,
        preselections=[preselection],
        categories={"baseline": [passthrough]},
        weights_classes=common_weights + [SF_ele_trigger],
        weights={"common": {"inclusive": WEIGHTS}},
        variations={"weights": {"common": {"inclusive": []}},
                    "shape": {"common": {"inclusive": []}}},
        variables=VARIABLES,
    )


cfg = make_eff_cfg(MC_SAMPLES, vbs_semileptonic_corrmet_presel, tag="main")
