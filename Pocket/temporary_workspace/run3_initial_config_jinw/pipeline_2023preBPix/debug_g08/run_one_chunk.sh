#!/usr/bin/env bash
source /usr/local/etc/profile.d/conda.sh; conda activate /work/users/vsloken-fnal/envs/my-env
export PYTHONPATH=/work/users/vsloken-fnal/latest_poco/PocketCoffea_upstream_20261210 X509_USER_PROXY=/work/users/vsloken-fnal/x509up_u2070155 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
cd /work/users/vsloken-fnal/semilep_vbs_base/Pocket/temporary_workspace/run3_initial_config_jinw
python pipeline_2023preBPix/debug_g08/one_chunk.py "$@"
