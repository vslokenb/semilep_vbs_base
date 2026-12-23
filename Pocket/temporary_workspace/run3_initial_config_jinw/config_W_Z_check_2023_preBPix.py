# config_W_Z_check_2023_preBPix.py (2026-12-17): generic preBPix (era C) W/Z data/MC validation, unskimmed, leading backgrounds
# (W 0/1/2J, DY MLL-10to50 + MLL-50 0/1/2J, TT), all corrections: pileup + lepton ID/iso/reco/trigger SFs, JEC/JER, jet veto map,
# DeepMET xy + MC recoil maps of preBPix (*_corr histograms, wjets_*_reference_corrMET) next to the uncorrected DeepMET.
# Module: w_z_reference_2023_postbpix_check.py (MC 50 files/sample, data full).
import cloudpickle
import w_z_reference_2023_postbpix_check as common

cloudpickle.register_pickle_by_value(common)
common.DEEPMET_CORR_FROM = "2023_preBPix"
cfg = common.make_cfg(["C"])
