#!/usr/bin/env bash
# 2026-12-23: if chain_j50eta13_b.sh stops with a split part still missing (all its attempts lost to transient gateway drops),
# relaunch it (only missing parts run, saved ones are skipped), up to 3 times. Only starts things; stops when the chain reaches the
# inverted stage or finishes.
J=/work/users/vsloken-fnal/semilep_vbs_base/Pocket/temporary_workspace/run3_initial_config_jinw; P=$J/pipeline_2023preBPix; cd $J
for R in 1 2 3; do
  while pgrep -f "[c]hain_j50eta13_b.sh" >/dev/null; do sleep 60; done
  grep -q "SPLIT INCOMPLETE" $P/logs/chain_j50eta13_b.log || { echo "chain ended without a split failure -- nothing to do $(TZ=America/Chicago date +'%F %T %Z')"; exit 0; }
  mv $P/logs/chain_j50eta13_b.log $P/logs/chain_j50eta13_b_stopped_$(date +%s).log
  echo "relaunch $R $(TZ=America/Chicago date +'%F %T %Z')"
  setsid nohup bash $P/chain_j50eta13_b.sh > $P/logs/chain_j50eta13_b.log 2>&1 < /dev/null &
  sleep 120
done
echo "relaunch budget used up $(TZ=America/Chicago date +'%F %T %Z')"
