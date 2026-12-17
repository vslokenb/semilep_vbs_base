#!/usr/bin/env bash
# $1=outdir  $2=dataset keys (csv)  $3=opts yaml  $4=scaleout  $5=year
source /usr/local/etc/profile.d/conda.sh
conda activate /work/users/vsloken-fnal/envs/my-env
export PYTHONPATH='/work/users/vsloken-fnal/latest_poco/PocketCoffea'
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
cd /work/users/vsloken-fnal/semilep_vbs_base/Pocket/temporary_workspace
pocket-coffea run --cfg config_datamc_2023.py -o "$1" -e dask@purdue-af \
  --custom-run-options "$3" --process-separately --scaleout "${4:-50}" \
  --filter-years "$5" --filter-datasets "$2"
