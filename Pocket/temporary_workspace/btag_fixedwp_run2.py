# btag_fixedwp_run2.py
#
# Fixed-working-point b-tagging event weight for Run 2 UL (BTV method 1a, two
# WPs), replacing the deepJet shape SF (sf_btag) in the Run 2 configs.
# Same method as btag_fixedwp_2024.py:
#   pass T          : P_MC = eT          P_data = SF_T eT
#   pass L, fail T  : P_MC = eL - eT     P_data = SF_L eL - SF_T eT
#   fail L          : P_MC = 1 - eL      P_data = 1 - SF_L eL
#   w = prod_jets P_data / P_MC
# Run 2 specifics:
#   tagger btagDeepFlavB, jets = CentralJets (JetGood, |eta| < 2.5): the jets
#     BJetGood (WP L, b-veto) and BJetTight (WP "H" = BTV "T") are selected from
#     in workflow_v9 / workflow_invertlepton_noiso / workflow_boosted_control
#   WP cuts per era from parameters.btagging.working_point[<era>] (L, H)
#   SFs: BTV Run2-<era>-UL-NanoAODv9 btagging.json.gz, deepJet_comb (b/c) and
#     deepJet_incl (udsg); valid for |eta| < 2.5 (pT clamped to 20-1000)
#   MC efficiencies: params/btag_eff_<era>.json, correction btag_eff_<era>,
#     from config_btag_eff_run2.py (+ _stitch) and derive_btag_eff_run2.sh
#   process groups: params/plotting.yaml samples_groups (the plotting groups)
#
# Variations (SFs shifted at both WPs together), as for 2024:
#   bc_correlated, bc_uncorrelated, light_correlated, light_uncorrelated
# 'uncorrelated' = statistical part, to be decorrelated between eras in the
# datacards (the variation names are the same for every era).
#
# The weight name is "sf_btag_fixedwp", as in 2024, so this module and
# btag_fixedwp_2024.py cannot be imported into the same process (PocketCoffea
# refuses two weight classes with one name). The method-1a code is therefore a
# copy of btag_fixedwp_2024.btag_fixedwp_weight with the group passed in:
# keep the two in step.
import os
import json
import gzip
import numpy as np
import awkward as ak
import correctionlib
import yaml
from pocket_coffea.lib.weights import WeightWrapper, WeightData, WeightDataMultiVariation

_here = os.path.dirname(os.path.abspath(__file__))

ERAS = ["2016_PreVFP", "2016_PostVFP", "2017", "2018"]

# BTV Run 2 UL files pinned to a release (2025-08-19 == "latest" on 2026-12-09)
_BTV_ERA = {"2016_PreVFP": "2016preVFP", "2016_PostVFP": "2016postVFP",
            "2017": "2017", "2018": "2018"}
BTV_FILE = {y: ("/cvmfs/cms-griddata.cern.ch/cat/metadata/BTV/"
                f"Run2-{e}-UL-NanoAODv9/2025-08-19/btagging.json.gz")
            for y, e in _BTV_ERA.items()}
SF_COMB, SF_LIGHT = "deepJet_comb", "deepJet_incl"
TAGGER = "btagDeepFlavB"
JET_COLLECTION = "CentralJets"
# BTAG_EFF_DIR (read when the config is loaded, shipped to the workers with the
# pickled module) overrides the directory of the maps, e.g. for tests
EFF_DIR = os.environ.get("BTAG_EFF_DIR", os.path.join(_here, "params"))
EFF_FILE = {y: os.path.join(EFF_DIR, f"btag_eff_{y}.json") for y in ERAS}
EFF_NAME = {y: f"btag_eff_{y}" for y in ERAS}

SF_PT_RANGE = (20.0, 1000.0)     # validity of the BTV SFs
SF_ABSETA_MAX = 2.5
# Floor of the per-jet MC class probability (2024: 1e-3). The deepJet T WP is
# defined at ~0.1% light mistag, so 1e-3 would floor the pass-T probability of
# most light jets and bias their weight low; 1e-4 = the lower clip of the maps
# (derive_btag_eff_2024.py EPS_CLIP), so it only acts on a vanishing L-not-T class.
P_MC_MIN = 1e-4

VARIATIONS = ["bc_correlated", "bc_uncorrelated", "light_correlated", "light_uncorrelated"]


# ---------------------------------------------------------------- groups
def _load_plotting_groups(path=os.path.join(_here, "params", "plotting.yaml")):
    with open(path) as f:
        groups = yaml.safe_load(f)["plotting_style"]["samples_groups"]
    return {g: list(samples) for g, samples in groups.items()}


PLOTTING_GROUPS = _load_plotting_groups()     # read once, pickled with the module
GROUPS = list(PLOTTING_GROUPS) + ["other"]    # derive_btag_eff_2024.py --group-module


def group_of(sample):
    """Plotting group (params/plotting.yaml samples_groups) of a sample: exact
    match first, then the longest group entry the sample name starts with (some
    entries are truncated, e.g. WplusTo2JWminusToLNuJJ_QCD_..._13TeV); "other"
    if none."""
    for g, samples in PLOTTING_GROUPS.items():
        if sample in samples:
            return g
    best, best_len = "other", 0
    for g, samples in PLOTTING_GROUPS.items():
        for s in samples:
            if sample.startswith(s) and len(s) > best_len:
                best, best_len = g, len(s)
    return best


# ---------------------------------------------------------------- weight
_csets = {}
_eff_groups = {}


def _cset(path):
    if path not in _csets:
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"{path} missing: run run_btag_eff_run2.sh and derive_btag_eff_run2.sh first")
        _csets[path] = correctionlib.CorrectionSet.from_file(path)
    return _csets[path]


def _groups_in_map(path, name):
    """Group keys of an efficiency map (a group absent from the map -> 'all')."""
    if (path, name) not in _eff_groups:
        op = gzip.open if path.endswith(".gz") else open
        with op(path, "rt") as f:
            corr = next(c for c in json.load(f)["corrections"] if c["name"] == name)
        _eff_groups[(path, name)] = {item["key"] for item in corr["data"]["content"]}
    return _eff_groups[(path, name)]


def _flat(jets, field, dtype=float):
    return ak.to_numpy(ak.flatten(jets[field])).astype(dtype)


def btag_fixedwp_weight(jets, group, eff_file, eff_name, wp_L, wp_T, tagger,
                        btv_file, sf_comb, sf_light, variations=()):
    """Per-event weight for `jets` (jagged). Returns {name: np.array} with
    "nominal" and "<var>Up"/"<var>Down" for each requested variation.
    (copy of btag_fixedwp_2024.btag_fixedwp_weight, group given directly)"""
    counts = ak.to_numpy(ak.num(jets))
    flav = _flat(jets, "hadronFlavour", int)
    pt = _flat(jets, "pt")
    abseta = np.abs(_flat(jets, "eta"))
    score = np.nan_to_num(_flat(jets, tagger), nan=-1.0)
    passL = score > wp_L          # same comparison as pocket_coffea.lib.jets.btagging
    passT = score > wp_T

    effmap = _cset(eff_file)[eff_name]
    if group not in _groups_in_map(eff_file, eff_name):
        group = "all"
    eL = np.asarray(effmap.evaluate(group, "L", flav, abseta, pt))
    eT = np.asarray(effmap.evaluate(group, "T", flav, abseta, pt))
    eT = np.minimum(eT, eL * (1 - 1e-6))   # T is a subset of L

    pt_sf = np.clip(pt, SF_PT_RANGE[0] + 1e-3, SF_PT_RANGE[1] - 1e-3)
    abseta_sf = np.clip(abseta, 0.0, SF_ABSETA_MAX - 1e-4)
    btv = _cset(btv_file)
    light = flav == 0
    heavy = ~light

    def sf(wp, syst_bc, syst_light):
        out = np.ones_like(pt)
        if heavy.any():
            out[heavy] = btv[sf_comb].evaluate(syst_bc, wp, flav[heavy], abseta_sf[heavy], pt_sf[heavy])
        if light.any():
            out[light] = btv[sf_light].evaluate(syst_light, wp, flav[light], abseta_sf[light], pt_sf[light])
        return out

    p_mc = np.maximum(np.where(passT, eT, np.where(passL, eL - eT, 1.0 - eL)), P_MC_MIN)

    def event_weight(syst_bc="central", syst_light="central"):
        sL, sT = sf("L", syst_bc, syst_light), sf("T", syst_bc, syst_light)
        p_data = np.where(passT, sT * eT, np.where(passL, sL * eL - sT * eT, 1.0 - sL * eL))
        ratio = np.clip(p_data, 0.0, None) / p_mc
        return ak.to_numpy(ak.prod(ak.unflatten(ratio, counts), axis=1))

    out = {"nominal": event_weight()}
    for var in variations:
        kind, scheme = var.split("_", 1)            # bc|light, correlated|uncorrelated
        for d, label in (("up", "Up"), ("down", "Down")):
            syst = f"{d}_{scheme}"
            out[f"{var}{label}"] = (event_weight(syst, "central") if kind == "bc"
                                    else event_weight("central", syst))
    return out


class BTagFixedWPWeightRun2(WeightWrapper):
    """sf_btag_fixedwp: Run 2 UL fixed-WP (L, H/T) deepJet b-tagging weight,
    BTV method 1a, era from the chunk metadata. Replaces sf_btag (shape SF)."""
    name = "sf_btag_fixedwp"
    has_variations = True
    isMC_only = True
    _variations = list(VARIATIONS)

    def __init__(self, params=None, metadata=None):
        super().__init__(params, metadata)
        self._variations = list(VARIATIONS)

    def _weight(self, jets, sample, year, variations=()):
        wp = self._params.btagging.working_point[year]
        if wp["btagging_algorithm"] != TAGGER:
            raise ValueError(f"{year}: b-tagging algorithm {wp['btagging_algorithm']} != {TAGGER}")
        return btag_fixedwp_weight(
            jets, group_of(sample), EFF_FILE[year], EFF_NAME[year],
            float(wp["btagging_WP"]["L"]), float(wp["btagging_WP"]["H"]), TAGGER,
            BTV_FILE[year], SF_COMB, SF_LIGHT, variations=variations)

    def compute(self, events, size, shape_variation):
        jets = events[JET_COLLECTION]
        sample = events.metadata["sample"]
        year = events.metadata["year"]
        if shape_variation == "nominal":
            w = self._weight(jets, sample, year, variations=VARIATIONS)
            return WeightDataMultiVariation(
                name=self.name,
                nominal=w["nominal"],
                variations=list(VARIATIONS),
                up=[w[f"{v}Up"] for v in VARIATIONS],
                down=[w[f"{v}Down"] for v in VARIATIONS],
            )
        # shape variations (JES/JER, lepton scale): nominal weight recomputed
        # with the varied jets, no SF variations
        w = self._weight(jets, sample, year)
        return WeightData(name=self.name, nominal=w["nominal"])
