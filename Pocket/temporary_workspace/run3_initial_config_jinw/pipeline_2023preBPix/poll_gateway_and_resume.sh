#!/usr/bin/env bash
# After the Geddes outage (RCAC 7961, 2026-12-11): wait until the Dask gateway answers twice in a row (1 min apart),
# then resume the capped campaign (run_planned.sh reruns only groups whose output is missing). Only starts things.
J=/work/users/vsloken-fnal/semilep_vbs_base/Pocket/temporary_workspace/run3_initial_config_jinw; P=$J/pipeline_2023preBPix
PY=/work/users/vsloken-fnal/envs/my-env/bin/python3.11
ok=0
while true; do
  if timeout 90 "$PY" -c "from dask_gateway import Gateway; Gateway().list_clusters()" >/dev/null 2>&1; then ok=$((ok+1)); else ok=0; fi
  echo "$(TZ=America/Chicago date +'%m-%d %H:%M %Z') gateway ok streak $ok"
  [ $ok -ge 2 ] && break
  sleep 60
done
cd "$J"
TS=$(TZ=America/Chicago date +%Y%m%d_%H%M%S); mkdir -p $P/logs/planned_preoutage_$TS; mv $P/logs/planned/* $P/logs/planned_preoutage_$TS/ 2>/dev/null
for d in output_semilep_2023_preBPix output_semilep_stitch_2023_preBPix; do
  if ls $d/error/*.err >/dev/null 2>&1; then mkdir -p $d/old_err_preoutage_$TS; mv $d/error/*.err $d/old_err_preoutage_$TS/; fi; done
L=$P/logs/planned_campaign_capped_resume_$TS.log; echo $L > $P/.current_main_log
LIMIT_FILES_MAIN=22 LIMIT_FILES_STITCH=22 setsid nohup $P/run_planned.sh "main stitch" > $L 2>&1 < /dev/null &
sleep 30
pgrep -f "[r]un_planned.sh" >/dev/null && echo "$(TZ=America/Chicago date +'%m-%d %H:%M %Z') RESUMED -> $L" || echo "$(TZ=America/Chicago date +'%m-%d %H:%M %Z') LAUNCH FAILED"
