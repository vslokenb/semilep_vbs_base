#!/usr/bin/env bash
# Planner-scheduled 2023 preBPix campaign (dask_planner_bundle/plan_scaling.py, adapted to Purdue AF):
# ONE Dask cluster at a time (one per user), all remaining samples of a stage in ONE pocket-coffea invocation,
# samples packed into groups (run option group-samples) so every group keeps all workers busy, shortest first.
#   stages: main  (config_semilep_evaluateMC_2023_preBPix_blinded.py,        run_options_planned_main_2023preBPix.yaml)
#           stitch (config_semilep_evaluateMC_2023_preBPix_blinded_stitch.py, run_options_planned_stitch_2023preBPix.yaml)
# Pass 0 at SCALEOUT (150, pushes FNAL EOS); retry passes at SCALEOUT_RETRY (75, 0 open errors measured) over the
# groups whose output_<group>_2023_preBPix.coffea is missing (failed or killed groups).
# Hang guard: whole invocation killed if no progress bar within HANG_MIN, or log frozen FROZEN_MIN; its missing
# groups go to the next pass. Only starts things; never deletes (stale error files moved to old_err_planned_passN).
#   run_planned.sh [stages]    default "main stitch"
set -u
J=/work/users/vsloken-fnal/semilep_vbs_base/Pocket/temporary_workspace/run3_initial_config_jinw
P=$J/pipeline_2023preBPix; WS=$(dirname "$J")
IMG=/cvmfs/unpacked.cern.ch/gitlab-registry.cern.ch/cms-analysis/general/pocketcoffea:lxplus-el9-latest
BINDS=(-B /work/users/vsloken-fnal/ -B /cvmfs -B /cvmfs/cms-griddata.cern.ch -B /cvmfs/cms.cern.ch -B /tmp -B /etc/sysconfig/)
PY=/work/users/vsloken-fnal/envs/my-env/bin/python3.11
GPY=/work/pixi/global/.pixi/envs/default/bin/python
export X509_USER_PROXY=/work/users/vsloken-fnal/x509up_u2070155
export POCO=/work/users/vsloken-fnal/latest_poco/PocketCoffea_upstream_20261210
SCALEOUT=${SCALEOUT:-150}; SCALEOUT_RETRY=${SCALEOUT_RETRY:-75}; RETRY_PASSES=${RETRY_PASSES:-2}
HANG_MIN=${HANG_MIN:-25}; FROZEN_MIN=${FROZEN_MIN:-40}
STAGES=${1:-"main stitch"}
# Preliminary iterations only (user 2026-12-11): cap heavy MC at ~ the Run-2 mean post-skim WJets HT-200To400 statistics
# (7.34 M events = 22 files of the 2023 skim). --limit-files is global to an invocation: use it only when every missing
# group is heavy MC. Empty = no cap (required for final processing).
LIMIT_FILES_MAIN=${LIMIT_FILES_MAIN:-}; LIMIT_FILES_STITCH=${LIMIT_FILES_STITCH:-}
YEAR=2023_preBPix
cd "$J"; mkdir -p "$P/logs/planned"

stop_own_cluster() { timeout 150 "$PY" -c "
from dask_gateway import Gateway
g=Gateway()
for c in g.list_clusters():
    try: g.connect(c.name).shutdown()
    except Exception: pass" >/dev/null 2>&1; }
killtree() { for c in $(pgrep -P $1); do killtree $c; done; kill $1 2>/dev/null; }

for STAGE in $STAGES; do
  case $STAGE in
    main)   CFG=config_semilep_evaluateMC_2023_preBPix_blinded.py;        OUT=output_semilep_2023_preBPix ;;
    stitch) CFG=config_semilep_evaluateMC_2023_preBPix_blinded_stitch.py; OUT=output_semilep_stitch_2023_preBPix ;;
    invert|invert_capped) CFG=config_invertlepton_2023_preBPix.py;   OUT=output_invertlepton_2023_preBPix ;;
    invert_stitch)        CFG=config_invertlepton_2023_preBPix_stitch.py; OUT=output_invertlepton_stitch_2023_preBPix ;;
    main_v2|main_v2_capped) CFG=config_semilep_evaluateMC_2023_preBPix_v2_blinded.py;        OUT=output_semilep_v2_2023_preBPix ;;
    stitch_v2)              CFG=config_semilep_evaluateMC_2023_preBPix_v2_blinded_stitch.py; OUT=output_semilep_v2_stitch_2023_preBPix ;;
    invert_v2)              CFG=config_invertlepton_2023_preBPix_v2.py;        OUT=output_invertlepton_v2_2023_preBPix ;;
    invert_v2_stitch)       CFG=config_invertlepton_2023_preBPix_v2_stitch.py; OUT=output_invertlepton_v2_stitch_2023_preBPix ;;
    *) echo "unknown stage $STAGE"; exit 2 ;;
  esac
  OPTS=$P/run_options_planned_${STAGE}_2023preBPix.yaml
  LIMVAR="LIMIT_FILES_$(echo "$STAGE" | tr a-z A-Z)"; LIM=${!LIMVAR:-}   # LIMIT_FILES_MAIN / _STITCH / _INVERT_CAPPED / ...
  mkdir -p "$OUT"
  "$PY" "$P/preflight.py" --stage main > "$P/logs/preflight_${STAGE}_last.txt" 2>&1 || { echo "PREFLIGHT FAILED for $STAGE"; exit 3; }
  for PASS in $(seq 0 "$RETRY_PASSES"); do
    N=$([ "$PASS" = 0 ] && echo "$SCALEOUT" || echo "$SCALEOUT_RETRY")
    PASSOPTS=$P/logs/planned/run_options_${STAGE}_pass${PASS}.yaml
    # run options for this pass: the stage options with only the groups still missing; prints their samples csv
    SAMPLES=$("$GPY" - "$OPTS" "$PASSOPTS" "$J/$OUT" "$YEAR" "$N" <<'PY'
import os, re, sys, yaml
opts, passopts, out, year, n = sys.argv[1:]
raw = open(opts).read()
cfg = yaml.safe_load(raw)
miss = {g: s for g, s in cfg["group-samples"].items() if not os.path.exists(f"{out}/output_{g}_{year}.coffea")}
if not miss:
    sys.exit(0)
head = raw.split("\n# group-samples from")[0]
head = re.sub(r"^scaleout:.*$", f"scaleout: {n}", head, flags=re.M)
if os.path.basename(passopts).split("_pass")[1].split(".")[0] != "0":
    head = re.sub(r"^chunksize:.*$", "chunksize: 7500   # retry pass", head, flags=re.M)
with open(passopts, "w") as f:
    f.write(head.rstrip() + "\n\n")
    yaml.safe_dump({"group-samples": miss}, f, sort_keys=False, default_flow_style=False)
print(",".join(s for ss in miss.values() for s in ss))
PY
)
    [ -z "$SAMPLES" ] && break
    if ls "$OUT"/error/*.err >/dev/null 2>&1; then mkdir -p "$OUT/old_err_planned_pass$PASS"; mv "$OUT"/error/*.err "$OUT/old_err_planned_pass$PASS/"; fi
    NG=$(grep -c "^  c01_g" "$PASSOPTS")
    L=$P/logs/planned/${STAGE}_pass${PASS}.log
    [ -n "$LIM" ] && grep "^  c01_g" "$PASSOPTS" | sed "s/[: ]//g" | while read g; do echo "$g limit-files $LIM $(TZ=America/Chicago date +%F)" >> "$OUT/CAPPED_GROUPS_PRELIMINARY.txt"; done
    echo "=== $STAGE pass $PASS | $NG groups | $N workers | limit-files ${LIM:-none} | $(TZ=America/Chicago date +'%F %T %Z') -> $L"
    bash "$WS/sync_gateway_opts.sh" "$PASSOPTS" >/dev/null
    apptainer exec "${BINDS[@]}" "$IMG" bash "$P/run_planned_inside.sh" "$CFG" "$OUT" "$PASSOPTS" "$N" "$SAMPLES" "$LIM" > "$L" 2>&1 &
    RP=$!; T0=$(date +%s); STATUS=""; SEEN=""
    while kill -0 $RP 2>/dev/null; do
      sleep 60; NOW=$(date +%s)
      # report each group as it is saved
      for g in $(grep -ao "Saving output to [^ ]*" "$L" | sed 's/.*output_//; s/\.coffea//'); do
        case " $SEEN " in *" $g "*) ;; *) SEEN="$SEEN $g"; echo "    saved $g  $(TZ=America/Chicago date +'%H:%M %Z')";; esac
      done
      if ! tr '\r' '\n' < "$L" | grep -aq "Completed"; then
        [ $(( NOW - T0 )) -gt $(( HANG_MIN * 60 )) ] && STATUS="HUNG (no progress in ${HANG_MIN} min)"
      else
        [ $(( NOW - $(stat -c %Y "$L") )) -gt $(( FROZEN_MIN * 60 )) ] && STATUS="HUNG (log frozen ${FROZEN_MIN} min)"
      fi
      if [ -n "$STATUS" ]; then echo "    $STATUS -> kill, missing groups go to the next pass"; killtree $RP; sleep 5; break; fi
    done
    wait $RP 2>/dev/null
    stop_own_cluster
    for g in $(grep -ao "Saving output to [^ ]*" "$L" | sed 's/.*output_//; s/\.coffea//'); do
      case " $SEEN " in *" $g "*) ;; *) SEEN="$SEEN $g"; echo "    saved $g";; esac
    done
    echo "    pass $PASS end $(TZ=America/Chicago date +'%H:%M %Z')  failed groups: $(grep -ao 'Processing of dataset [^ ]* failed' "$L" | awk '{print $4}' | tr '\n' ' ')  expired-opens: $(grep -ac 'Operation expired' "$L")"
  done
  echo "=== $STAGE end $(TZ=America/Chicago date +'%F %T %Z'): missing groups: $("$GPY" -c "
import os,yaml,sys
c=yaml.safe_load(open('$OPTS'))['group-samples']
print([g for g in c if not os.path.exists('$J/$OUT/output_'+g+'_$YEAR.coffea')])") ==="
done
echo "=== CAMPAIGN DONE $(TZ=America/Chicago date +'%F %T %Z') -- next: post_2023preBPix.sh main ==="
