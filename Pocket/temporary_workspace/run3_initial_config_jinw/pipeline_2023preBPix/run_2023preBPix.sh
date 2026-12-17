#!/usr/bin/env bash
# Pipeline driver for the 2023 preBPix workflow (Jin's config_semilep_evaluateMC_2023_preBPix.py).
#
#   run_2023preBPix.sh <stage> <mode>
#     stage: metxy      step 1  config_METcorr_2023_preBPix.py        -> output_METcorr_2023_preBPix/
#            metrecoil  step 2  config_METcorr_recoil_2023_preBPix.py -> output_METcorr_recoil_2023_preBPix/
#            main       step 3  config_semilep_evaluateMC_2023_preBPix_blinded.py (Jin config + data blinded in baseline/SRs) -> output_semilep_2023_preBPix/
#            stitch     step 3b config_semilep_evaluateMC_2023_preBPix_stitch.py (W 1J/2J, gen pT(W) < 40, MC only)
#                               -> output_semilep_stitch_2023_preBPix/   (post main merges 3 + 3b)
#     mode:  smoke  1 file of 3 datasets (one MC + Muon0 + EGamma0) into smoke_<stage>_2023_preBPix/
#            full   every dataset, -ps, resume loop (<= MAX_ATTEMPTS passes over the missing keys)
#   after each stage:  post_2023preBPix.sh <stage>   (merge + derive / cutflow / CR plots)
#
# Launch detached:
#   cd run3_initial_config_jinw; TS=$(TZ=America/Chicago date +%Y%m%d_%H%M%S)
#   setsid nohup pipeline_2023preBPix/run_2023preBPix.sh main full > pipeline_2023preBPix/logs/main_full_$TS.log 2>&1 < /dev/null &
#   pgrep -f "[r]un_2023preBPix.sh"            # confirm it took
#
# Gates (refuses to start otherwise): preflight blockers for the stage pass; no other Dask
# Gateway cluster of this user is alive (one per user -- another session's campaign may own it;
# set FORCE_STOP_CLUSTERS=1 only if you know it is an orphan).
set -u
STAGE=${1:?stage: metxy|metrecoil|main|stitch}; MODE=${2:?mode: smoke|full}
J=/work/users/vsloken-fnal/semilep_vbs_base/Pocket/temporary_workspace/run3_initial_config_jinw
P=$J/pipeline_2023preBPix
WS=$(dirname "$J")
IMG=/cvmfs/unpacked.cern.ch/gitlab-registry.cern.ch/cms-analysis/general/pocketcoffea:lxplus-el9-latest
BINDS=(-B /work/users/vsloken-fnal/ -B /cvmfs -B /cvmfs/cms-griddata.cern.ch -B /cvmfs/cms.cern.ch -B /tmp -B /etc/sysconfig/)
PY=/work/users/vsloken-fnal/envs/my-env/bin/python3.11
export X509_USER_PROXY=/work/users/vsloken-fnal/x509up_u2070155
export POCO=/work/users/vsloken-fnal/latest_poco/PocketCoffea_upstream_20261210   # upstream main 2026-12-10 merged (branch nonprompt-upstream-20261210)
OPTS=$P/run_options_2023preBPix.yaml          # 50w x 1c, 6 GB, chunksize 20000, tree-reduction 4, retries 3
SCALEOUT=${SCALEOUT:-50}
MAX_ATTEMPTS=${MAX_ATTEMPTS:-3}
cd "$J"; mkdir -p "$P/logs"

case $STAGE in
  metxy)     CFG=config_METcorr_2023_preBPix.py;            BASE=output_METcorr_2023_preBPix
             SMOKE_DS="DYto2L-2Jets_MLL-50_TuneCP5_13p6TeV_amcatnloFXFX-pythia8_2023_preBPix,Muon0_2023_preBPix_EraC,EGamma0_2023_preBPix_EraC" ;;
  metrecoil) CFG=config_METcorr_recoil_2023_preBPix.py;     BASE=output_METcorr_recoil_2023_preBPix
             SMOKE_DS="DYto2L-2Jets_MLL-50_TuneCP5_13p6TeV_amcatnloFXFX-pythia8_2023_preBPix,Muon0_2023_preBPix_EraC,EGamma0_2023_preBPix_EraC" ;;
  main)      CFG=config_semilep_evaluateMC_2023_preBPix_blinded.py; BASE=output_semilep_2023_preBPix
             SMOKE_DS="WtoLNu-2Jets_PTLNu-100to200_2J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8_2023_preBPix,Muon0_2023_preBPix_EraC,EGamma0_2023_preBPix_EraC" ;;
 stitch)    CFG=config_semilep_evaluateMC_2023_preBPix_blinded_stitch.py; BASE=output_semilep_stitch_2023_preBPix
             SMOKE_DS="WtoLNu-2Jets_1J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8_2023_preBPix" ;;
  *) echo "unknown stage $STAGE"; exit 2 ;;
esac
[ "$MODE" = smoke ] && OUT=smoke_${STAGE}_2023_preBPix || OUT=$BASE

echo "=== $STAGE / $MODE -> $OUT  $(TZ=America/Chicago date +'%F %T %Z') ==="
# ---- gate 1: preflight
"$PY" "$P/preflight.py" --stage "${STAGE/stitch/main}" > "$P/logs/preflight_${STAGE}_last.txt" 2>&1 \
  || { echo "PREFLIGHT FAILED -- see $P/preflight_status_${STAGE/stitch/main}.md"; grep "| FAIL |" "$P/preflight_status_${STAGE/stitch/main}.md" | grep BLOCKER; exit 3; }
# ---- gate 2: one Dask cluster per user
NCL=$(timeout 150 "$PY" -c "from dask_gateway import Gateway; print(len(Gateway().list_clusters()))" 2>/dev/null || echo "?")
if [ "$NCL" != "0" ]; then
  if [ "${FORCE_STOP_CLUSTERS:-0}" = 1 ]; then
    timeout 150 "$PY" -c "
from dask_gateway import Gateway
g=Gateway()
for c in g.list_clusters():
    try: g.connect(c.name).shutdown()
    except Exception: pass" >/dev/null 2>&1
  else
    echo "REFUSING: $NCL Dask Gateway cluster(s) alive (another campaign?). Stop it or set FORCE_STOP_CLUSTERS=1."; exit 4
  fi
fi
bash "$WS/sync_gateway_opts.sh" "$OPTS"       # gateway hostname drifts

stop_own_cluster() {   # only ever called after OUR run finished
  timeout 150 "$PY" -c "
from dask_gateway import Gateway
g=Gateway()
for c in g.list_clusters():
    try: g.connect(c.name).shutdown()
    except Exception: pass" >/dev/null 2>&1
}

if [ "$MODE" = smoke ]; then
  apptainer exec "${BINDS[@]}" "$IMG" bash "$P/run_inside.sh" "$CFG" "$OUT" "$SMOKE_DS" "$OPTS" "${SMOKE_SCALEOUT:-50}" 1   # user 2026-12-10: 8 workers too few, use 50
  stop_own_cluster
  echo "=== smoke outputs: $(ls $OUT/output_*.coffea 2>/dev/null | wc -l)/$(echo $SMOKE_DS | tr , "\n" | wc -l) ; errors: $(ls $OUT/error/*.err 2>/dev/null | wc -l) ==="
  ls $OUT/error/*.err 2>/dev/null && tail -n 30 $OUT/error/*.err
  "$PY" "$P/check_yields.py" "$OUT" || true
  exit 0
fi

for ATTEMPT in $(seq 1 "$MAX_ATTEMPTS"); do
  MISS=$("$PY" "$P/missing.py" "$STAGE" "$OUT")
  [ -z "$MISS" ] && break
  echo "=== attempt $ATTEMPT | missing: $("$PY" "$P/missing.py" "$STAGE" "$OUT" --count) | $(TZ=America/Chicago date +'%m-%d %H:%M %Z') ==="
  if [ -d "$OUT/error" ] && ls "$OUT"/error/*.err >/dev/null 2>&1; then
    mkdir -p "$OUT/old_err_attempt$ATTEMPT"; mv "$OUT"/error/*.err "$OUT/old_err_attempt$ATTEMPT/"
  fi
  apptainer exec "${BINDS[@]}" "$IMG" bash "$P/run_inside.sh" "$CFG" "$OUT" "$MISS" "$OPTS" "$SCALEOUT" 0
  stop_own_cluster
done
FIN=$("$PY" "$P/missing.py" "$STAGE" "$OUT")
if [ -z "$FIN" ]; then echo "=== OK $STAGE ($("$PY" "$P/missing.py" "$STAGE" "$OUT" --count)) -- next: pipeline_2023preBPix/post_2023preBPix.sh $STAGE ==="
else echo "=== INCOMPLETE $STAGE ($("$PY" "$P/missing.py" "$STAGE" "$OUT" --count)) missing: $FIN ==="; fi
