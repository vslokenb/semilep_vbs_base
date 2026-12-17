# config_W_Z_reference_2023.py
#
# 2023 W+jets / DY reference check with BOTH periods in one run (outputs still separated
# by dataset name *_2023_preBPix / *_2023_postBPix). For separate runs use
# config_W_Z_reference_2023_preBPix.py / config_W_Z_reference_2023_postBPix.py.
# Everything is defined in w_z_reference_2023_common.py.
import cloudpickle
import w_z_reference_2023_common as common

cloudpickle.register_pickle_by_value(common)

cfg = common.make_cfg(["C", "D"])
