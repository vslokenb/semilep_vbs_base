# config_semilep_evaluateMC_2023_preBPix_blinded_stitch.py
#
# Same as Jin's config_semilep_evaluateMC_2023_preBPix_stitch.py (W 1J/2J, gen pT(W) < 40 GeV, MC only), but
# built from the blinded main config so it shares its parameters (incl. params_2023_latest_overrides.yaml:
# newest EGM electron HLT SF). The data-blinding cut is a no-op for MC.
import cloudpickle
import config_semilep_evaluateMC_2023_preBPix_blinded as main_cfg
from custom_cut_functions_2024 import vbs_semileptonic_w_pt_corrmet_stitch_presel

cloudpickle.register_pickle_by_value(main_cfg)

cfg = main_cfg.make_cfg(
    main_cfg.W_LOWPT_SAMPLES,
    vbs_semileptonic_w_pt_corrmet_stitch_presel,
    include_data=False,
    tag="stitch",
)
