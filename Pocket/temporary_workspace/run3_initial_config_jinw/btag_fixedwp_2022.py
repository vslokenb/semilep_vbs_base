# btag_fixedwp_2022.py
#
# Fixed-working-point b-tagging event weight for 2022 postEE (BTV method 1a,
# two WPs), replacing the deepJet shape SF "sf_btag" used up to v10.
#
# Why: the analysis only cuts on DeepJet working points (nBJetLoose == 0 for the
# b-veto in SR/WCR, nBJetTight > 0 in the TTCR), for which BTV recommends the
# fixed-WP SFs. The shape (reshaping) SFs are meant for using the full
# discriminant and do not conserve the normalization: they need an
# analysis-specific correction (PocketCoffea "sf_btag_calib", never derived
# here), and their cferr/lf sources act mostly as rate uncertainties
# (cferr1 ~ -12%/+20% on ttbar in the TTCR in v10).
#
# Same code as 2024 (btag_fixedwp_2024.py), with
#   tagger  btagDeepFlavB, WPs L = 0.0614, T = 0.73 (PocketCoffea btagging params)
#   SFs     deepJet_comb (b, c) and deepJet_light (udsg) from the BTV 2022 postEE
#           file, systematics central / up|down_(un)correlated
#   effs    params/btag_eff_2022_postEE.json, correction "btag_eff_2022_postEE",
#           made by config_btag_eff_2022.py (+ _stitch) and
#           derive_btag_eff_2024.py --map-name btag_eff_2022_postEE
# Variations: bc_correlated, bc_uncorrelated, light_correlated, light_uncorrelated.
from btag_fixedwp_2024 import BTagFixedWPWeight, VARIATIONS, group_of  # noqa: F401

# BTV 2022 postEE file pinned to a release date (== "latest" on 2026-11-28)
BTV_FILE_2022_POSTEE = ("/cvmfs/cms-griddata.cern.ch/cat/metadata/BTV/"
                        "Run3-22EFGSep23-Summer22EE-NanoAODv12/2025-08-20/btagging.json.gz")
EFF_NAME_2022_POSTEE = "btag_eff_2022_postEE"


class BTagFixedWPWeight2022(BTagFixedWPWeight):
    """sf_btag_fixedwp for 2022 postEE (deepJet, L/T). Set eff_file, wp_L, wp_T
    in the config (see config_semilep_evaluateMC_qvgcal_addscaleweight_v10.py)."""
    name = "sf_btag_fixedwp"
    tagger = "btagDeepFlavB"
    jet_collection = "JetGoodBtagAcc"
    btv_file = BTV_FILE_2022_POSTEE
    sf_comb = "deepJet_comb"
    sf_light = "deepJet_light"
    eff_name = EFF_NAME_2022_POSTEE
