# config_semilep_evaluateMC_2023_postBPix_stitch.py
#
# W+jets stitching companion of config_semilep_evaluateMC_2023_postBPix.py (as the 2024 / 2022 v10 _stitch
# configs): WtoLNu-2Jets_1J/2J restricted to gen pT(W) < 40 GeV, which the pT(lnu)-binned 1J/2J samples
# of the main config do not cover. MC only; the main config runs the data.
import cloudpickle
import config_semilep_evaluateMC_2023_postBPix as main_cfg
from custom_cut_functions_2024 import vbs_semileptonic_w_pt_corrmet_stitch_presel

cloudpickle.register_pickle_by_value(main_cfg)

cfg = main_cfg.make_cfg(
    main_cfg.W_LOWPT_SAMPLES,
    vbs_semileptonic_w_pt_corrmet_stitch_presel,
    include_data=False,
    tag="stitch",
)
