#!/usr/bin/env bash
# Smoke test of config_nonprompt_2023_preBPix.py: UNSKIMMED input + lnujj-skim diagnostic, local futures
# executor (no Dask Gateway), 1 file per dataset. $1 = outdir
source /usr/local/etc/profile.d/conda.sh; conda activate /work/users/vsloken-fnal/envs/my-env
export PYTHONPATH=/work/users/vsloken-fnal/latest_poco/PocketCoffea LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export X509_USER_PROXY=/work/users/vsloken-fnal/x509up_u2070155
export NONPROMPT_INPUT=unskimmed NONPROMPT_SKIMDIAG=1
cd /work/users/vsloken-fnal/semilep_vbs_base/Pocket/temporary_workspace/run3_initial_config_jinw
T=_TuneCP5_13p6TeV_amcatnloFXFX-pythia8; Y=2023_preBPix
DS="Muon0_${Y}_EraC,EGamma0_${Y}_EraC,WtoLNu-2Jets_1J${T}_${Y},TTtoLNu2Q_TuneCP5_13p6TeV_powheg-pythia8_${Y},DYto2L-2Jets_MLL-50_1J${T}_${Y}"
pocket-coffea run --cfg config_nonprompt_2023_preBPix.py -o "$1" -e futures --scaleout 4 --chunksize 100000 \
  --limit-files 1 --process-separately --filter-years $Y --filter-datasets "$DS"
