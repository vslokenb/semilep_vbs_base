# config_W_Z_reference_2023_postBPix.py
#
# 2023 postBPix (Run2023D, Run3Summer23BPix MC, 9.68 fb-1) W+jets / DY reference check: inclusive W and DY MC, original
# (unskimmed) NanoAODv12, no DeepMET corrections. Everything is defined in
# w_z_reference_2023_common.py (shared with config_W_Z_reference_2023_*BPix.py).
# Run: bash run_W_Z_reference_2023.sh postBPix
import cloudpickle
import config_METcorr_2023_common as common

cloudpickle.register_pickle_by_value(common)

cfg = common.make_cfg(["D"])
