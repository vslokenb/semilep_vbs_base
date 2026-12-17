#!/usr/bin/env bash
# Waits for the current run_nonprompt_mc_bysize pass (its log prints "=== MC done"), then reruns the driver
# for the still-missing MC datasets, at most RETRY_PASSES more times. Only starts things; never kills/deletes.
set -u
J=/work/users/vsloken-fnal/semilep_vbs_base/Pocket/temporary_workspace/run3_initial_config_jinw
P=$J/pipeline_2023preBPix; PY=/work/users/vsloken-fnal/envs/my-env/bin/python3.11
RETRY_PASSES=${RETRY_PASSES:-2}
cd "$J"
L=$(cat "$P/.current_nonprompt_log")
until grep -q "=== MC done" "$L"; do sleep 60; done
for i in $(seq 1 "$RETRY_PASSES"); do
  MISS=$("$PY" "$P/missing.py" nonprompt output_nonprompt_2023_preBPix --mc)
  [ -z "$MISS" ] && { echo "$(TZ=America/Chicago date +'%H:%M %Z') all MC done"; break; }
  if ls output_nonprompt_2023_preBPix/error/*.err >/dev/null 2>&1; then
    mkdir -p output_nonprompt_2023_preBPix/old_err_mcpass$i; mv output_nonprompt_2023_preBPix/error/*.err output_nonprompt_2023_preBPix/old_err_mcpass$i/; fi
  TS=$(TZ=America/Chicago date +%Y%m%d_%H%M%S); L=$P/logs/nonprompt_mc_bysize_retry${i}_$TS.log; echo "$L" > "$P/.current_nonprompt_log"
  echo "$(TZ=America/Chicago date +'%H:%M %Z') retry pass $i: $(echo $MISS | tr , '\n' | wc -l) datasets -> $L"
  bash "$P/run_nonprompt_mc_bysize.sh" > "$L" 2>&1 < /dev/null
done
echo "$(TZ=America/Chicago date +'%H:%M %Z') chain end: $("$PY" "$P/missing.py" nonprompt output_nonprompt_2023_preBPix --count) done; missing: $("$PY" "$P/missing.py" nonprompt output_nonprompt_2023_preBPix)"
