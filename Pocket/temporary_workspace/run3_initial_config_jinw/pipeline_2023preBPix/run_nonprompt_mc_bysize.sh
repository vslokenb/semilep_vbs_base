#!/usr/bin/env bash
# MC pass of the FR campaign, ONE dataset per pocket-coffea invocation, smallest (fewest files) first.
# Why: twice the first MC job (DY MLL-10to50, 657 files) died with client->scheduler CommClosedError
# right after submission and the run hung with idle workers; data (<= 328 files) never did.
# Hang guard: a dataset with no progress bar within HANG_MIN minutes, or a log frozen for FROZEN_MIN
# minutes, has ITS OWN run killed and its cluster stopped; recorded, then the next dataset starts.
# Never deletes anything. Outputs: output_nonprompt_2023_preBPix/output_<key>.coffea (resume = missing.py).
set -u
J=/work/users/vsloken-fnal/semilep_vbs_base/Pocket/temporary_workspace/run3_initial_config_jinw
P=$J/pipeline_2023preBPix; WS=$(dirname "$J")
IMG=/cvmfs/unpacked.cern.ch/gitlab-registry.cern.ch/cms-analysis/general/pocketcoffea:lxplus-el9-latest
BINDS=(-B /work/users/vsloken-fnal/ -B /cvmfs -B /cvmfs/cms-griddata.cern.ch -B /cvmfs/cms.cern.ch -B /tmp -B /etc/sysconfig/)
PY=/work/users/vsloken-fnal/envs/my-env/bin/python3.11
export X509_USER_PROXY=/work/users/vsloken-fnal/x509up_u2070155
export NONPROMPT_INPUT=unskimmed NONPROMPT_SKIMDIAG=0 NONPROMPT_MC_MAX_FILES=${NONPROMPT_MC_MAX_FILES:-0}
OPTS=$P/run_options_2023preBPix.yaml; SCALEOUT=${SCALEOUT:-50}
HANG_MIN=${HANG_MIN:-20}; FROZEN_MIN=${FROZEN_MIN:-30}
CFG=config_nonprompt_2023_preBPix.py; OUT=output_nonprompt_2023_preBPix
cd "$J"; mkdir -p "$P/logs/mc_bysize"
stop_own_cluster() { timeout 150 "$PY" -c "
from dask_gateway import Gateway
g=Gateway()
for c in g.list_clusters():
    try: g.connect(c.name).shutdown()
    except Exception: pass" >/dev/null 2>&1; }
killtree() { for c in $(pgrep -P $1); do killtree $c; done; kill $1 2>/dev/null; }
bash "$WS/sync_gateway_opts.sh" "$OPTS"
# missing MC keys, sorted by file count
KEYS=$("$PY" - "$J" <<'PY'
import glob, json, os, sys, subprocess
J = sys.argv[1]
miss = subprocess.run([sys.executable, f"{J}/pipeline_2023preBPix/missing.py", "nonprompt",
                       "output_nonprompt_2023_preBPix", "--mc"], capture_output=True, text=True, cwd=J).stdout.strip()
miss = [k for k in miss.split(",") if k]
n = {}
for f in glob.glob(f"{J}/datasets/subsets/nonprompt_*_2023_preBPix_unskim.json") + glob.glob(f"{J}/datasets/subsets/nonprompt_ZZZ*_skim.json"):
    for k, v in json.load(open(f)).items():
        n[k] = len(v["files"])
print(" ".join(sorted(miss, key=lambda k: n.get(k, 0))))
PY
)
echo "=== MC by size: $(echo $KEYS | wc -w) datasets  $(TZ=America/Chicago date +'%F %T %Z') ==="
for K in $KEYS; do
  [ -e "$OUT/output_$K.coffea" ] && continue
  DL=$P/logs/mc_bysize/$K.log
  echo "--- $K  start $(TZ=America/Chicago date +'%H:%M %Z')"
  apptainer exec "${BINDS[@]}" "$IMG" bash "$P/run_inside.sh" "$CFG" "$OUT" "$K" "$OPTS" "$SCALEOUT" 0 > "$DL" 2>&1 &
  RP=$!; T0=$(date +%s); STATUS=""
  while kill -0 $RP 2>/dev/null; do
    sleep 30; NOW=$(date +%s)
    if ! tr '\r' '\n' < "$DL" | grep -q "Completed"; then
      [ $(( NOW - T0 )) -gt $(( HANG_MIN * 60 )) ] && STATUS="HUNG (no progress in ${HANG_MIN} min)"
    else
      [ $(( NOW - $(stat -c %Y "$DL") )) -gt $(( FROZEN_MIN * 60 )) ] && STATUS="HUNG (log frozen ${FROZEN_MIN} min)"
    fi
    if [ -n "$STATUS" ]; then killtree $RP; sleep 5; break; fi
  done
  wait $RP 2>/dev/null
  stop_own_cluster
  if [ -e "$OUT/output_$K.coffea" ]; then echo "    OK   $(TZ=America/Chicago date +'%H:%M %Z')  $(tr '\r' '\n' < "$DL" | grep -m1 'Total processing time')"
  else echo "    FAIL $(TZ=America/Chicago date +'%H:%M %Z')  ${STATUS:-see $OUT/error/run_$K.err}"; fi
done
echo "=== MC done: $("$PY" "$P/missing.py" nonprompt "$OUT" --count) total; missing: $("$PY" "$P/missing.py" nonprompt "$OUT") ==="
