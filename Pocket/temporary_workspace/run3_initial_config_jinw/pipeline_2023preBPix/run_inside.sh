#!/usr/bin/env bash
# Inside the PocketCoffea apptainer image.
# $1=config  $2=outdir  $3=dataset keys csv ("__ALL__" = no filter)  $4=run-options yaml  $5=scaleout  $6=limit-files (0 = all)
source /usr/local/etc/profile.d/conda.sh
conda activate /work/users/vsloken-fnal/envs/my-env
# POCO: PocketCoffea checkout (default = the nonprompt fork the FR campaign used; main/stitch 2023 set the
# upstream-merged worktree). Dask workers inherit PYTHONPATH (executors_purdue_af propagate_env).
export PYTHONPATH=${POCO:-/work/users/vsloken-fnal/latest_poco/PocketCoffea}
echo "PocketCoffea: $PYTHONPATH ($(git -C $PYTHONPATH log -1 --format='%h %ad' --date=short 2>/dev/null))"
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
cd /work/users/vsloken-fnal/semilep_vbs_base/Pocket/temporary_workspace/run3_initial_config_jinw
ARGS=(--cfg "$1" -o "$2" -e dask@purdue-af --custom-run-options "$4" --process-separately
      --scaleout "${5:-50}" --filter-years "${RUN_YEAR:-2023_preBPix}")
[ "$3" != "__ALL__" ] && ARGS+=(--filter-datasets "$3")
[ "${6:-0}" != "0" ] && ARGS+=(--limit-files "$6")
echo "pocket-coffea run ${ARGS[*]}"
pocket-coffea run "${ARGS[@]}"
