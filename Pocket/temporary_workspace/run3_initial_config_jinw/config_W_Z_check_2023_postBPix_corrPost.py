# config_W_Z_check_2023_postBPix_corrPost.py (2026-12-16): postBPix (era D) W/Z reference regions, unskimmed, leading backgrounds;
# uncorrected DeepMET (deepmet_resolution_tune, mt_w_lep_deepresolution, wjets_*_reference) and DeepMET corrected with the
# 2023_postBPix xy + recoil maps (*_corr histograms, wjets_*_reference_corrMET). Module: w_z_reference_2023_postbpix_check.py.
import cloudpickle
import w_z_reference_2023_postbpix_check as common

cloudpickle.register_pickle_by_value(common)
common.DEEPMET_CORR_FROM = "2023_postBPix"
cfg = common.make_cfg(["D"])
