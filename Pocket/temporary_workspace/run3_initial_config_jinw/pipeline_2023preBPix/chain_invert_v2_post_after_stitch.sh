#!/usr/bin/env bash
# 2026-12-18: queue the 2023 postBPix (Era D) inverted-lepton v2 run (nonprompt estimate for Era D) behind the
# running main_v2_full/stitch_v2_full campaign (PID given as $1): one Dask cluster per user. Only starts things.
set -u
P=/work/users/vsloken-fnal/semilep_vbs_base/Pocket/temporary_workspace/run3_initial_config_jinw/pipeline_2023preBPix
WAITPID=${1:?pid of running campaign}
echo "chain start $(TZ=America/Chicago date +'%F %T %Z'), waiting for PID $WAITPID"
while kill -0 "$WAITPID" 2>/dev/null; do sleep 60; done
echo "PID $WAITPID gone $(TZ=America/Chicago date +'%F %T %Z'); settling 120 s for its cluster shutdown"
sleep 120
if voms-proxy-info -file /work/users/vsloken-fnal/x509up_u2070155 -exists -valid 12:00 >/dev/null 2>&1; then
  echo "proxy OK (>12h left)"
else
  echo "PROXY has <12h left or is invalid -> NOT launching"; exit 4
fi
PLAN_YEAR=2023_postBPix bash "$P/run_planned.sh" "invert_v2_post invert_v2_post_stitch"
echo "chain done $(TZ=America/Chicago date +'%F %T %Z')"
