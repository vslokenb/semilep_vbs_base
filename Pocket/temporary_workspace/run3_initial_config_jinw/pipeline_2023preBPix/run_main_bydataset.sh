#!/usr/bin/env bash
# Full 2023 preBPix campaign of the main (blinded) config and then the W-stitch config,
# ONE dataset per pocket-coffea invocation, fewest files first, with a hang guard and retry passes.
# Same scheme that carried the FR campaign through the intermittent gateway CommClosedError drops
# (run_nonprompt_mc_bysize.sh). Full systematics as configured: weight variations (pileup, lepton SFs,
# LHE scale/PDF, PS ISR/FSR, QvG, tau21, b-tag fixedWP) + shape variations jet_calibration
# (11 regrouped JES + JER, AK4 & AK8 Puppi), electron_scale_and_smearing, muons_scale_and_resolution.
#
#   run_main_bydataset.sh [stages]      default "main stitch"
# Env: RETRY_PASSES (2), HANG_MIN (25), FROZEN_MIN (40), SCALEOUT (75, pass 0), SCALEOUT_RETRY (50).
# After each dataset: counts FNAL 'Operation expired' lines in its log (concurrency-limit signature).
# Only starts things; never deletes. Moves stale error/*.err to old_err_passN before each retry.
set -u
J=/work/users/vsloken-fnal/semilep_vbs_base/Pocket/temporary_workspace/run3_initial_config_jinw
P=$J/pipeline_2023preBPix; WS=$(dirname "$J")
IMG=/cvmfs/unpacked.cern.ch/gitlab-registry.cern.ch/cms-analysis/general/pocketcoffea:lxplus-el9-latest
BINDS=(-B /work/users/vsloken-fnal/ -B /cvmfs -B /cvmfs/cms-griddata.cern.ch -B /cvmfs/cms.cern.ch -B /tmp -B /etc/sysconfig/)
PY=/work/users/vsloken-fnal/envs/my-env/bin/python3.11
export X509_USER_PROXY=/work/users/vsloken-fnal/x509up_u2070155
export POCO=/work/users/vsloken-fnal/latest_poco/PocketCoffea_upstream_20261210   # upstream main 2026-12-10 merged (branch nonprompt-upstream-20261210)
OPTS=$P/run_options_main_2023preBPix.yaml   # chunksize 15000
SCALEOUT=${SCALEOUT:-75}             # pass 0: push FNAL EOS concurrency
SCALEOUT_RETRY=${SCALEOUT_RETRY:-50} # retry passes: back to the measured-safe level
HANG_MIN=${HANG_MIN:-25}; FROZEN_MIN=${FROZEN_MIN:-40}; RETRY_PASSES=${RETRY_PASSES:-2}
STAGES=${1:-"main stitch"}
cd "$J"
stop_own_cluster() { timeout 150 "$PY" -c "
from dask_gateway import Gateway
g=Gateway()
for c in g.list_clusters():
    try: g.connect(c.name).shutdown()
    except Exception: pass" >/dev/null 2>&1; }
killtree() { for c in $(pgrep -P $1); do killtree $c; done; kill $1 2>/dev/null; }

run_one() {  # $1 cfg  $2 out  $3 key (or __ALL__)  $4 logfile
  apptainer exec "${BINDS[@]}" "$IMG" bash "$P/run_inside.sh" "$1" "$2" "$3" "$OPTS" "$CUR_SCALEOUT" 0 > "$4" 2>&1 &
  local RP=$! T0=$(date +%s); STATUS=""
  while kill -0 $RP 2>/dev/null; do
    sleep 30; local NOW=$(date +%s)
    if ! tr '\r' '\n' < "$4" | grep -q "Completed"; then
      [ $(( NOW - T0 )) -gt $(( HANG_MIN * 60 )) ] && STATUS="HUNG (no progress in ${HANG_MIN} min)"
    else
      [ $(( NOW - $(stat -c %Y "$4") )) -gt $(( FROZEN_MIN * 60 )) ] && STATUS="HUNG (log frozen ${FROZEN_MIN} min)"
    fi
    if [ -n "$STATUS" ]; then killtree $RP; sleep 5; break; fi
  done
  wait $RP 2>/dev/null
  stop_own_cluster
}

for STAGE in $STAGES; do
  case $STAGE in
    main)   CFG=config_semilep_evaluateMC_2023_preBPix_blinded.py; OUT=output_semilep_2023_preBPix ;;
    stitch) CFG=config_semilep_evaluateMC_2023_preBPix_blinded_stitch.py;  OUT=output_semilep_stitch_2023_preBPix ;;
    *) echo "unknown stage $STAGE"; exit 2 ;;
  esac
  mkdir -p "$P/logs/${STAGE}_bydataset" "$OUT"
  "$PY" "$P/preflight.py" --stage main > "$P/logs/preflight_${STAGE}_last.txt" 2>&1 \
    || { echo "PREFLIGHT FAILED for $STAGE"; exit 3; }
  bash "$WS/sync_gateway_opts.sh" "$OPTS"
  for PASS in $(seq 0 "$RETRY_PASSES"); do
    MISS=$("$PY" "$P/missing.py" "$STAGE" "$OUT")
    [ -z "$MISS" ] && break
    CUR_SCALEOUT=$([ "$PASS" = 0 ] && echo "$SCALEOUT" || echo "$SCALEOUT_RETRY")
    if ls "$OUT"/error/*.err >/dev/null 2>&1; then mkdir -p "$OUT/old_err_pass$PASS"; mv "$OUT"/error/*.err "$OUT/old_err_pass$PASS/"; fi
    echo "=== $STAGE pass $PASS | done $("$PY" "$P/missing.py" "$STAGE" "$OUT" --count) | ${CUR_SCALEOUT} workers | $(TZ=America/Chicago date +'%F %T %Z') ==="
    if [ "$MISS" = "__ALL__" ]; then   # subset json not written yet: one invocation builds it
      echo "--- __ALL__ start $(TZ=America/Chicago date +'%H:%M %Z')"; run_one "$CFG" "$OUT" __ALL__ "$P/logs/${STAGE}_bydataset/ALL_pass$PASS.log"
      echo "    end $(TZ=America/Chicago date +'%H:%M %Z') ${STATUS}"; continue
    fi
    KEYS=$("$PY" - "$J" "$STAGE" "$MISS" <<'PY'
import json, sys
J, stage, miss = sys.argv[1], sys.argv[2], [k for k in sys.argv[3].split(",") if k]
d = json.load(open(f"{J}/datasets/subsets/skimmed_2023_preBPix_{stage}.json"))
print(" ".join(sorted(miss, key=lambda k: len(d.get(k, {}).get("files", [])))))
PY
)
    for K in $KEYS; do
      [ -e "$OUT/output_$K.coffea" ] && continue
      DL=$P/logs/${STAGE}_bydataset/${K}_pass$PASS.log
      echo "--- $K  start $(TZ=America/Chicago date +'%H:%M %Z')"
      run_one "$CFG" "$OUT" "$K" "$DL"
      NEXP=$(grep -c "Operation expired" "$DL" "$OUT/error/run_$K.err" 2>/dev/null | awk -F: '{s+=$NF} END{print s+0}')
      if [ -e "$OUT/output_$K.coffea" ]; then echo "    OK   $(TZ=America/Chicago date +'%H:%M %Z')  $(tr '\r' '\n' < "$DL" | grep -m1 'Total processing time')" "[expired-opens: $NEXP]"
      else echo "    FAIL $(TZ=America/Chicago date +'%H:%M %Z')  ${STATUS:-see $OUT/error/run_$K.err}"; fi
    done
  done
  echo "=== $STAGE end: $("$PY" "$P/missing.py" "$STAGE" "$OUT" --count); missing: $("$PY" "$P/missing.py" "$STAGE" "$OUT") | $(TZ=America/Chicago date +'%F %T %Z') ==="
done
echo "=== CAMPAIGN DONE $(TZ=America/Chicago date +'%F %T %Z') -- next: post_2023preBPix.sh main ==="
