#!/usr/bin/env bash
# Wait for the direct-start main attempt (pid $1) to end, then run main retries (only missing groups) + stitch, capped.
J=/work/users/vsloken-fnal/semilep_vbs_base/Pocket/temporary_workspace/run3_initial_config_jinw; P=$J/pipeline_2023preBPix
while kill -0 $1 2>/dev/null; do sleep 60; done
cd $J; TS=$(TZ=America/Chicago date +%Y%m%d_%H%M%S); mkdir -p $P/logs/planned_directstart_$TS; mv $P/logs/planned/* $P/logs/planned_directstart_$TS/ 2>/dev/null
L=$P/logs/planned_campaign_capped_chain_$TS.log; echo $L > $P/.current_main_log
LIMIT_FILES_MAIN=22 LIMIT_FILES_STITCH=22 RETRY_PASSES=2 exec $P/run_planned.sh "main stitch" > $L 2>&1 < /dev/null
