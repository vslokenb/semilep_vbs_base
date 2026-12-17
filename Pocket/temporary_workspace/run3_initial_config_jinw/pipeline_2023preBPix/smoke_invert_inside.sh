#!/usr/bin/env bash
# Inside the PocketCoffea image: build + 1-chunk local smoke of the 2023 inverted-lepton config.
source /usr/local/etc/profile.d/conda.sh; conda activate /work/users/vsloken-fnal/envs/my-env
export PYTHONPATH=/work/users/vsloken-fnal/latest_poco/PocketCoffea_upstream_20261210 X509_USER_PROXY=/work/users/vsloken-fnal/x509up_u2070155
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
cd /work/users/vsloken-fnal/semilep_vbs_base/Pocket/temporary_workspace/run3_initial_config_jinw
OUT=smoke_invert_2023_preBPix
pocket-coffea run --cfg config_invertlepton_2023_preBPix.py -o $OUT -e futures --scaleout 8 --test --limit-files 1 --limit-chunks 1 \
  --filter-years 2023_preBPix --filter-samples "Muon0,EGamma0,TTtoLNu2Q_TuneCP5_13p6TeV_powheg-pythia8" --process-separately
