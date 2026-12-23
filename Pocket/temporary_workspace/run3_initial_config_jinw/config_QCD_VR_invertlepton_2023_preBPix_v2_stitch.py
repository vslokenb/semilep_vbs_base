# config_QCD_VR_invertlepton_2023_preBPix_v2_stitch.py: W 1J/2J at gen pT(W) < 40 GeV, MC only, QCD VR.
import cloudpickle
import config_QCD_VR_invertlepton_2023_preBPix_v2 as main_cfg
from vr_cuts_2023 import qcd_vr_w_pt_stitch_presel

cloudpickle.register_pickle_by_value(main_cfg)

cfg = main_cfg.make_cfg(main_cfg.W_LOWPT_SAMPLES, qcd_vr_w_pt_stitch_presel, include_data=False, tag="v2_vr_invert_stitch")
