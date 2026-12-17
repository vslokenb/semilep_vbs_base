# config_invertlepton_2023_preBPix_stitch.py (2026-12-14): W 1J/2J at gen pT(W) < 40 GeV, MC only, inverted-lepton region
# (same parameters/weights as config_invertlepton_2023_preBPix.py).
import cloudpickle
import config_invertlepton_2023_preBPix as main_cfg
from custom_cut_functions_2024 import vbs_semileptonic_w_pt_corrmet_stitch_presel

cloudpickle.register_pickle_by_value(main_cfg)

cfg = main_cfg.make_cfg(
    main_cfg.W_LOWPT_SAMPLES,
    vbs_semileptonic_w_pt_corrmet_stitch_presel,
    include_data=False,
    tag="invert_stitch",
)
