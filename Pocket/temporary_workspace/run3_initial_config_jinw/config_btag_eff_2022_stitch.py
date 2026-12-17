# config_btag_eff_2022_stitch.py
#
# b-tag efficiency pass (config_btag_eff_2022.py) for the jet-binned W/DY 1J/2J
# samples, with the low-pT(V) stitching preselection of
# config_semilep_evaluateMC_qvgcal_addscaleweight_v10_stitch.py.
import cloudpickle
import config_btag_eff_2022 as eff_cfg
from custom_cut_functions import vbs_semileptonic_w_pt_stitch_presel

cloudpickle.register_pickle_by_value(eff_cfg)

cfg = eff_cfg.make_eff_cfg(eff_cfg.STITCH_SAMPLES, vbs_semileptonic_w_pt_stitch_presel,
                           tag="stitch")
