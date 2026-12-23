# config_semilep_evaluateMC_2023_preBPix_v2_blinded_fullvar_j50eta13_stitch_split.py (2026-12-22): W 2J inclusive low-pT stitch of config_semilep_evaluateMC_2023_preBPix_v2_blinded_fullvar_j50eta13.py split into
# split_stitch_2023.NPARTS datasets with the full-dataset sum_genweights (see split_stitch_2023.py). Run one part per
# invocation with --filter-datasets (run_split_stitch.sh).
import cloudpickle
import config_semilep_evaluateMC_2023_preBPix_v2_blinded_fullvar_j50eta13 as main_cfg
import split_stitch_2023
from custom_cut_functions_2024 import vbs_semileptonic_w_pt_corrmet_stitch_presel

cloudpickle.register_pickle_by_value(main_cfg)
main_cfg._skimmed_dataset_json = lambda samples, tag, data_samples=None: split_stitch_2023.make_split_json(main_cfg, tag)
cfg = main_cfg.make_cfg([split_stitch_2023.W2J], vbs_semileptonic_w_pt_corrmet_stitch_presel, include_data=False, tag="v2full_j50_stitch_split")
