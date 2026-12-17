# btag_fixedwp_2023.py
#
# Fixed-working-point b-tagging event weight for 2023 (BTV method 1a, two WPs), one class per period.
# Same code as 2022 / 2024 (btag_fixedwp_2024.py): the analysis only cuts on two WPs of one tagger
# (nBJetLoose == 0 for the b-veto in SR/WCR, nBJetTight > 0 in the TTCR), for which BTV provides
# fixed-WP SFs.
#
#   tagger  btagPNetB (default 2023 b tagger of the parameters, params.btagging.working_point[year]);
#           WPs L / T from there (preBPix 0.0358 / 0.6172, postBPix 0.0359 / 0.6133)
#   SFs     particleNet_comb (b, c) and particleNet_light (udsg) from the BTV 2023 files, pinned to the
#           release identical to "latest" on 2026-12-09; systematics central / up|down_(un)correlated
#   effs    params/btag_eff_2023_<period>.json, correction btag_eff_2023_<period>, made by
#           config_btag_eff_2023_<period>.py (+ _stitch) and
#           derive_btag_eff_2024.py --map-name btag_eff_2023_<period>
# Variations: bc_correlated, bc_uncorrelated, light_correlated, light_uncorrelated.
from btag_fixedwp_2024 import BTagFixedWPWeight, VARIATIONS, group_of  # noqa: F401

_BTV = "/cvmfs/cms-griddata.cern.ch/cat/metadata/BTV"
BTV_FILE = {
    "2023_preBPix": f"{_BTV}/Run3-23CSep23-Summer23-NanoAODv12/2025-08-20/btagging.json.gz",
    "2023_postBPix": f"{_BTV}/Run3-23DSep23-Summer23BPix-NanoAODv12/2026-11-05/btagging.json.gz",
}
EFF_NAME = {y: f"btag_eff_{y}" for y in BTV_FILE}
TAGGER = "btagPNetB"


class BTagFixedWPWeight2023PreBPix(BTagFixedWPWeight):
    """sf_btag_fixedwp for 2023 preBPix (PNet, L/T). Set eff_file, wp_L, wp_T in the config."""
    name = "sf_btag_fixedwp"
    tagger = TAGGER
    jet_collection = "JetGoodBtagAcc"
    btv_file = BTV_FILE["2023_preBPix"]
    sf_comb = "particleNet_comb"
    sf_light = "particleNet_light"
    eff_name = EFF_NAME["2023_preBPix"]


class BTagFixedWPWeight2023PostBPix(BTagFixedWPWeight):
    """sf_btag_fixedwp for 2023 postBPix (PNet, L/T). Set eff_file, wp_L, wp_T in the config."""
    name = "sf_btag_fixedwp"
    tagger = TAGGER
    jet_collection = "JetGoodBtagAcc"
    btv_file = BTV_FILE["2023_postBPix"]
    sf_comb = "particleNet_comb"
    sf_light = "particleNet_light"
    eff_name = EFF_NAME["2023_postBPix"]
