# config_semilep_evaluateMC_2023_preBPix_v2_blinded_fullvar_stitch.py: W 1J/2J at gen pT(W) < 40 GeV, MC only, full-variation config.
import cloudpickle
import config_semilep_evaluateMC_2023_preBPix_v2_blinded_fullvar_j50eta13 as main_cfg
from custom_cut_functions_2024 import vbs_semileptonic_w_pt_corrmet_stitch_presel

cloudpickle.register_pickle_by_value(main_cfg)

cfg = main_cfg.make_cfg(main_cfg.W_LOWPT_SAMPLES, vbs_semileptonic_w_pt_corrmet_stitch_presel, include_data=False, tag="v2full_stitch")
