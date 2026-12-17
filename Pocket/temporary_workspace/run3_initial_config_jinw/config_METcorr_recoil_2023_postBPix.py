# config_METcorr_recoil_2023_postBPix.py
#
# STEP 2 of the 2023 postBPix DeepMET calibration (Run2023D, Run3Summer23BPix MC, 9.68 fb-1): recoil u_par / u_perp vs q_T in
# Z->mumu, after the xy offset of output_METcorr_2023_postBPix/deepmet_xy/ (step 1, required).
# Everything is defined in config_METcorr_recoil_2023_common.py.
# Run (new output directory, do not overwrite step 1):
#   pocket-coffea run --cfg config_METcorr_recoil_2023_postBPix.py -o output_METcorr_recoil_2023_postBPix \
#     --executor dask@lxplus --custom-run-options custom_run_options_2024.yaml --process-separately
import cloudpickle
import config_METcorr_recoil_2023_common as common

cloudpickle.register_pickle_by_value(common)

cfg = common.make_cfg(["D"])
