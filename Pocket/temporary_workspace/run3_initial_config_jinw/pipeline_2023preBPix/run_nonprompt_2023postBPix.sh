#!/usr/bin/env bash
# Full FR-measurement campaign for 2023 POSTBPIX: config_nonprompt_2023_postBPix.py (UNSKIMMED input; data full, MC capped 30 files)
# -> output_nonprompt_2023_postBPix/. Dask Gateway, -ps, data first (FR inputs early), then MC; resume loop.
#   setsid nohup pipeline_2023preBPix/run_nonprompt_2023preBPix.sh > pipeline_2023preBPix/logs/nonprompt_full_$TS.log 2>&1 < /dev/null &
# Gate: no other Dask Gateway cluster alive (FORCE_STOP_CLUSTERS=1 to override).
set -u
J=/work/users/vsloken-fnal/semilep_vbs_base/Pocket/temporary_workspace/run3_initial_config_jinw
P=$J/pipeline_2023preBPix; WS=$(dirname "$J")
IMG=/cvmfs/unpacked.cern.ch/gitlab-registry.cern.ch/cms-analysis/general/pocketcoffea:lxplus-el9-latest
BINDS=(-B /work/users/vsloken-fnal/ -B /cvmfs -B /cvmfs/cms-griddata.cern.ch -B /cvmfs/cms.cern.ch -B /tmp -B /etc/sysconfig/)
PY=/work/users/vsloken-fnal/envs/my-env/bin/python3.11
export X509_USER_PROXY=/work/users/vsloken-fnal/x509up_u2070155
export NONPROMPT_INPUT=unskimmed NONPROMPT_SKIMDIAG=0 NONPROMPT_MC_MAX_FILES=${NONPROMPT_MC_MAX_FILES:-30}
export MISSING_YEAR=2023_postBPix RUN_YEAR=2023_postBPix   # user 2026-12-16: data full, prompt MC limited (30 files/sample)
export NONPROMPT_XCACHE=0   # user 2026-12-16: global redirector (XCache returned "Item not found" for postBPix MC after the outage)
OPTS=$P/run_options_2023preBPix.yaml
SCALEOUT=${SCALEOUT:-50}; MAX_ATTEMPTS=${MAX_ATTEMPTS:-3}
CFG=config_nonprompt_2023_postBPix.py; OUT=output_nonprompt_2023_postBPix
cd "$J"; mkdir -p "$P/logs"
echo "=== nonprompt full -> $OUT  MC_MAX_FILES=$NONPROMPT_MC_MAX_FILES  $(TZ=America/Chicago date +'%F %T %Z') ==="
echo "proxy: $(voms-proxy-info -file $X509_USER_PROXY -timeleft 2>/dev/null) s left"
NCL=$(timeout 150 "$PY" -c "from dask_gateway import Gateway; print(len(Gateway().list_clusters()))" 2>/dev/null || echo "?")
if [ "$NCL" != "0" ] && [ "${FORCE_STOP_CLUSTERS:-0}" != 1 ]; then
  echo "REFUSING: $NCL Dask Gateway cluster(s) alive. Stop it or set FORCE_STOP_CLUSTERS=1."; exit 4; fi
bash "$WS/sync_gateway_opts.sh" "$OPTS"
stop_own_cluster() { timeout 150 "$PY" -c "
from dask_gateway import Gateway
g=Gateway()
for c in g.list_clusters():
    try: g.connect(c.name).shutdown()
    except Exception: pass" >/dev/null 2>&1; }
[ "$NCL" != "0" ] && stop_own_cluster

for PART in --data --mc; do
  for ATTEMPT in $(seq 1 "$MAX_ATTEMPTS"); do
    MISS=$("$PY" "$P/missing.py" nonprompt "$OUT" $PART)
    [ -z "$MISS" ] && break
    echo "=== $PART attempt $ATTEMPT | done $("$PY" "$P/missing.py" nonprompt "$OUT" $PART --count) | $(TZ=America/Chicago date +'%m-%d %H:%M %Z') ==="
    if ls "$OUT"/error/*.err >/dev/null 2>&1; then
      mkdir -p "$OUT/old_err${PART}_attempt$ATTEMPT"; mv "$OUT"/error/*.err "$OUT/old_err${PART}_attempt$ATTEMPT/"; fi
    apptainer exec "${BINDS[@]}" "$IMG" bash "$P/run_inside.sh" "$CFG" "$OUT" "$MISS" "$OPTS" "$SCALEOUT" 0
    stop_own_cluster
  done
done
FIN=$("$PY" "$P/missing.py" nonprompt "$OUT")
if [ -z "$FIN" ]; then echo "=== OK nonprompt ($("$PY" "$P/missing.py" nonprompt "$OUT" --count)) $(TZ=America/Chicago date +'%F %T %Z') ==="
else echo "=== INCOMPLETE nonprompt ($("$PY" "$P/missing.py" nonprompt "$OUT" --count)) missing: $FIN ==="; fi
