#!/usr/bin/env bash
source /usr/local/etc/profile.d/conda.sh
conda activate /work/users/vsloken-fnal/envs/my-env
export PYTHONPATH='/work/users/vsloken-fnal/latest_poco/PocketCoffea'
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
cd /work/users/vsloken-fnal/semilep_vbs_base/Pocket/temporary_workspace
pocket-coffea run --cfg config_datamc_2023.py -o smoke_datamc2023 -e dask@purdue-af \
  --custom-run-options custom_v30_2018.yaml --process-separately --scaleout 8 \
  --limit-files 1 --filter-years 2023_preBPix \
  --filter-datasets "WtoLNu-2Jets_TuneCP5_13p6TeV_amcatnloFXFX-pythia8_2023_preBPix,Muon0_2023_preBPix_EraC"
