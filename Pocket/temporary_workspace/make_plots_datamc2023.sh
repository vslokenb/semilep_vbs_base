#!/usr/bin/env bash
# $1 = era tag (2023_preBPix | 2023_postBPix | 2023_all)
source /usr/local/etc/profile.d/conda.sh
conda activate /work/users/vsloken-fnal/envs/my-env
export PYTHONPATH=/work/users/vsloken-fnal/latest_poco/PocketCoffea
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd /work/users/vsloken-fnal/semilep_vbs_base/Pocket/temporary_workspace
D=datamc2023_$1
# -i on the merged file only: -inp would glob the per-dataset outputs as well
# and every sample would be counted twice.
pocket-coffea make-plots \
  -i "$D/output_merged_$D.coffea" \
  --cfg "$D/parameters_dump.yaml" \
  -o "plots_datamc2023_$1" \
  -op plotting_override_datamc2023.yaml -j 8 -ns --overwrite
