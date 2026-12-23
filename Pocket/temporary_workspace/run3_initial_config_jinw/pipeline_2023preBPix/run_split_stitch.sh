#!/usr/bin/env bash
# 2026-12-22: process the W 2J inclusive low-pT stitch group as split_stitch_2023.NPARTS separate parts (one pocket-coffea
# invocation = one fresh Dask cluster per part, up to ATTEMPTS each, hang guard as run_planned.sh), then merge the parts
# into <final_out>/output_c01_g01_<year>.coffea (the file run_planned.sh would have written). Only starts things.
#   run_split_stitch.sh <split config> <parts outdir> <final stitch outdir> <base run-options yaml>
set -u
J=/work/users/vsloken-fnal/semilep_vbs_base/Pocket/temporary_workspace/run3_initial_config_jinw; P=$J/pipeline_2023preBPix; WS=$(dirname "$J")
IMG=/cvmfs/unpacked.cern.ch/gitlab-registry.cern.ch/cms-analysis/general/pocketcoffea:lxplus-el9-latest
BINDS=(-B /work/users/vsloken-fnal/ -B /cvmfs -B /cvmfs/cms-griddata.cern.ch -B /cvmfs/cms.cern.ch -B /tmp -B /etc/sysconfig/)
PY=/work/users/vsloken-fnal/envs/my-env/bin/python3.11
export X509_USER_PROXY=/work/users/vsloken-fnal/x509up_u2070155 POCO=/work/users/vsloken-fnal/latest_poco/PocketCoffea_upstream_20261210
CFG=$1; PARTS=$2; FINAL=$3; BASEOPTS=$4
YEAR=${PLAN_YEAR:-2023_preBPix}; NPARTS=${SPLIT_NPARTS:-4}; SCALEOUT=${SCALEOUT:-150}; ATTEMPTS=${ATTEMPTS:-3}
HANG_MIN=${HANG_MIN:-25}; FROZEN_MIN=${FROZEN_MIN:-40}
W2J=WtoLNu-2Jets_2J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8
cd "$J"; mkdir -p "$PARTS" "$P/logs/split"
stop_own_cluster() { timeout 150 "$PY" -c "
from dask_gateway import Gateway
g=Gateway()
for c in g.list_clusters():
    try: g.connect(c.name).shutdown()
    except Exception: pass" >/dev/null 2>&1; }
wait_no_cluster() {  # 2026-12-23: the gateway allows 1 cluster per user and a stopped one takes minutes to disappear;
  # submitting before it is gone fails at once ("You may only have 1 active Dask Gateway cluster"). Wait up to 15 min.
  for i in $(seq 1 30); do
    N=$(timeout 120 "$PY" -c "
from dask_gateway import Gateway
print(len([c for c in Gateway().list_clusters()]))" 2>/dev/null)
    [ "$N" = "0" ] && return 0
    [ $i -gt 6 ] && stop_own_cluster
    sleep 30
  done
  echo "    WARNING: a Dask cluster is still listed after 15 min"; }
killtree() { for c in $(pgrep -P $1); do killtree $c; done; kill $1 2>/dev/null; }
OPTS=$P/logs/split/run_options_$(basename "$PARTS").yaml
# base options without the group-samples block; full chunksize (no retry halving: more tasks = longer exposure)
sed '/^# group-samples from/,$d; /^group-samples:/,$d' "$BASEOPTS" | sed "s/^scaleout:.*/scaleout: $SCALEOUT/; s/^chunksize:.*/chunksize: 15000/" > "$OPTS"
bash "$WS/sync_gateway_opts.sh" "$OPTS" >/dev/null
for K in $(seq 1 $NPARTS); do
  KEY=${W2J}_part${K}_${YEAR}
  for A in $(seq 1 $ATTEMPTS); do
    [ -f "$PARTS/output_${KEY}.coffea" ] && break
    if ls "$PARTS"/error/*.err >/dev/null 2>&1; then mkdir -p "$PARTS/old_err"; mv "$PARTS"/error/*.err "$PARTS/old_err/"; fi
    wait_no_cluster
    L=$P/logs/split/$(basename "$PARTS")_part${K}_try${A}.log
    echo "=== part $K/$NPARTS attempt $A | $SCALEOUT workers | $(TZ=America/Chicago date +'%F %T %Z') -> $L"
    apptainer exec "${BINDS[@]}" "$IMG" bash "$P/run_split_inside.sh" "$CFG" "$PARTS" "$OPTS" "$SCALEOUT" "$KEY" > "$L" 2>&1 &
    RP=$!; T0=$(date +%s); STATUS=""
    while kill -0 $RP 2>/dev/null; do
      sleep 60; NOW=$(date +%s)
      if ! tr '\r' '\n' < "$L" | grep -aq "Completed"; then
        [ $(( NOW - T0 )) -gt $(( HANG_MIN * 60 )) ] && STATUS="HUNG (no progress in ${HANG_MIN} min)"
      else
        [ $(( NOW - $(stat -c %Y "$L") )) -gt $(( FROZEN_MIN * 60 )) ] && STATUS="HUNG (log frozen ${FROZEN_MIN} min)"
      fi
      if [ -n "$STATUS" ]; then echo "    $STATUS -> kill"; killtree $RP; sleep 5; break; fi
    done
    wait $RP 2>/dev/null; stop_own_cluster
    [ -f "$PARTS/output_${KEY}.coffea" ] && echo "    saved part $K $(TZ=America/Chicago date +'%H:%M %Z')" || echo "    part $K attempt $A FAILED $(TZ=America/Chicago date +'%H:%M %Z')"
  done
done
MISSING=$(for K in $(seq 1 $NPARTS); do [ -f "$PARTS/output_${W2J}_part${K}_${YEAR}.coffea" ] || echo $K; done)
[ -n "$MISSING" ] && { echo "=== SPLIT INCOMPLETE: missing parts $MISSING -- not merged"; exit 4; }
mkdir -p "$FINAL"
PYTHONPATH=$POCO "$PY" - "$PARTS" "$FINAL/output_c01_g01_${YEAR}.coffea" <<'PY'
import glob, sys
from coffea.util import load, save
from coffea import processor
parts, out = sys.argv[1:]
fs = sorted(glob.glob(f"{parts}/output_*_part*_*.coffea"))
acc = None
for f in fs:
    h = load(f); acc = h if acc is None else processor.accumulate([acc, h]); del h
save(acc, out)
print(f"merged {len(fs)} parts -> {out}; sum_genweights per part: {sorted(set(acc['sum_genweights'].values()))}")
PY
echo "=== SPLIT DONE $(TZ=America/Chicago date +'%F %T %Z')"
