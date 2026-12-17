# config_btag_eff_2023_postBPix_stitch.py
#
# b-tag efficiency pass (config_btag_eff_2023_postBPix.py) for the jet-binned W 1J/2J samples, with the
# low-pT(W) stitching preselection of config_semilep_evaluateMC_2023_postBPix_stitch.py.
import cloudpickle
import config_btag_eff_2023_postBPix as eff_cfg
from custom_cut_functions_2024 import vbs_semileptonic_w_pt_corrmet_stitch_presel

cloudpickle.register_pickle_by_value(eff_cfg)

cfg = eff_cfg.make_eff_cfg(eff_cfg.STITCH_SAMPLES, vbs_semileptonic_w_pt_corrmet_stitch_presel, tag="stitch")
