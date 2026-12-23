# config_invertlepton_2023_preBPix_v2_stitch.py (2026-12-15): W 1J/2J pT(lnu) < 40, MC only, inverted region v2.
import cloudpickle
import config_invertlepton_2023_preBPix_v2_j50eta13 as main_cfg
from custom_cut_functions_2024 import vbs_semileptonic_w_pt_corrmet_stitch_presel

cloudpickle.register_pickle_by_value(main_cfg)

cfg = main_cfg.make_cfg(main_cfg.W_LOWPT_SAMPLES, vbs_semileptonic_w_pt_corrmet_stitch_presel, include_data=False, tag="v2_invert_stitch")
