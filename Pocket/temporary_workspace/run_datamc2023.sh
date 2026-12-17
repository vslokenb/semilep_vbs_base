#!/usr/bin/env bash
# Basic 2023 data/MC checks, both eras, sequential (one dask cluster per user).
# -ps with per-dataset resume, same shape as the v31 Run 2 campaign.
set -u
WORKDIR=/work/users/vsloken-fnal/semilep_vbs_base/Pocket/temporary_workspace
IMG=/cvmfs/unpacked.cern.ch/gitlab-registry.cern.ch/cms-analysis/general/pocketcoffea:lxplus-el9-latest
BINDS=(-B /work/users/vsloken-fnal/ -B /cvmfs -B /cvmfs/cms-griddata.cern.ch -B /cvmfs/cms.cern.ch -B /tmp -B /etc/sysconfig/)
PY=/work/users/vsloken-fnal/envs/my-env/bin/python3.11
export X509_USER_PROXY=/work/users/vsloken-fnal/x509up_u2070155
cd "$WORKDIR"
OPTS=custom_v30_2018.yaml
# The Geddes gateway hostname drifts; pin it from the live env before each run.
bash "$WORKDIR/sync_gateway_opts.sh" "$WORKDIR/$OPTS"          # 50 workers x 1 core, chunksize 20000, retries 3
SCALEOUT=${SCALEOUT:-50}
MAX_ATTEMPTS=3

stop_clusters() {
  timeout 150 "$PY" -c "
from dask_gateway import Gateway
g=Gateway()
for c in g.list_clusters():
    try: g.connect(c.name).shutdown()
    except Exception: pass
" >/dev/null 2>&1
}

for YEAR in 2023_preBPix 2023_postBPix; do
  OUT="datamc2023_${YEAR}"
  mkdir -p "$OUT"
  echo "########## ERA $YEAR  $(TZ=America/Chicago date +'%m-%d %H:%M %Z') ##########"
  TS=$(TZ=America/Chicago date +%Y%m%d_%H%M%S); RUNLOG="logs/run_datamc2023_${YEAR}_${TS}.log"
  echo "$RUNLOG" > .current_log_datamc2023
  {
    for ATTEMPT in $(seq 1 $MAX_ATTEMPTS); do
      MISS=$("$PY" datamc2023_missing.py config_datamc_2023.py "$OUT" "$YEAR")
      NMISS=$(echo "$MISS" | tr ',' '\n' | grep -c .)
      [ "$NMISS" -eq 0 ] && break
      echo "=== config_datamc_2023 | $YEAR | attempt $ATTEMPT | $NMISS datasets left | $(TZ=America/Chicago date +'%m-%d %H:%M %Z') ==="
      stop_clusters
      apptainer exec "${BINDS[@]}" "$IMG" bash "$WORKDIR/run_inside_datamc2023.sh" "$OUT" "$MISS" "$OPTS" "$SCALEOUT" "$YEAR"
      stop_clusters
      echo "=== after attempt $ATTEMPT: $("$PY" datamc2023_missing.py config_datamc_2023.py "$OUT" "$YEAR" --count) ==="
    done
    FIN=$("$PY" datamc2023_missing.py config_datamc_2023.py "$OUT" "$YEAR")
    [ -z "$FIN" ] && echo "=== OK $YEAR ($("$PY" datamc2023_missing.py config_datamc_2023.py "$OUT" "$YEAR" --count)) ===" \
                  || echo "=== INCOMPLETE $YEAR -- missing: $FIN ==="
  } > "$RUNLOG" 2>&1
  echo "########## ERA $YEAR DONE: $("$PY" datamc2023_missing.py config_datamc_2023.py "$OUT" "$YEAR" --count) ##########"
done
echo "=== DATAMC 2023 COMPLETE ==="
