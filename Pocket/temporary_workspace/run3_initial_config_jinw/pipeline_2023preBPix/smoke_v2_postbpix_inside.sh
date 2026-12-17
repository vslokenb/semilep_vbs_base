#!/usr/bin/env bash
# Inside the PocketCoffea image: 1-chunk local smoke of a v2 POSTBPIX config. $1 = config, $2 = outdir
source /usr/local/etc/profile.d/conda.sh; conda activate /work/users/vsloken-fnal/envs/my-env
export PYTHONPATH=/work/users/vsloken-fnal/latest_poco/PocketCoffea_upstream_20261210 X509_USER_PROXY=/work/users/vsloken-fnal/x509up_u2070155
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
cd /work/users/vsloken-fnal/semilep_vbs_base/Pocket/temporary_workspace/run3_initial_config_jinw
pocket-coffea run --cfg "$1" -o "$2" -e futures --scaleout 4 --test --limit-files 1 --limit-chunks 1 \
  --filter-years 2023_postBPix --filter-samples "Muon0,TTtoLNu2Q_TuneCP5_13p6TeV_powheg-pythia8" --process-separately
