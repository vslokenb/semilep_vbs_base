#!/usr/bin/env bash
# Inside the PocketCoffea image. $1=config $2=outdir $3=run-options yaml (with group-samples) $4=scaleout $5=samples csv
source /usr/local/etc/profile.d/conda.sh
conda activate /work/users/vsloken-fnal/envs/my-env
export PYTHONPATH=${POCO:?POCO unset}
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
cd /work/users/vsloken-fnal/semilep_vbs_base/Pocket/temporary_workspace/run3_initial_config_jinw
echo "PocketCoffea: $PYTHONPATH ($(git -C $PYTHONPATH log -1 --format='%h %ad' --date=short 2>/dev/null))"
ARGS=(--cfg "$1" -o "$2" -e dask@purdue-af --custom-run-options "$3" --process-separately
      --scaleout "$4" --filter-years "${PLAN_YEAR:-2023_preBPix}" --filter-samples "$5")
[ -n "${6:-}" ] && ARGS+=(--limit-files "$6")
echo "pocket-coffea run ${ARGS[*]}"
pocket-coffea run "${ARGS[@]}"
