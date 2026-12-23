#!/usr/bin/env bash
# 2026-12-21 (user): preBPix full-variation CR rerun with AK4 pT > 50 GeV also for 1.3 < |eta| < 2.5 (tag j50eta13), incl. its
# inverted region -> own nonprompt template; then the missing postBPix inverted W 2J stitch group -> rebuild postBPix nonprompt + plots.
# Waits for the smoke tests (pid $1). Only starts things.
set -u
J=/work/users/vsloken-fnal/semilep_vbs_base/Pocket/temporary_workspace/run3_initial_config_jinw; P=$J/pipeline_2023preBPix; cd $J
IMG=/cvmfs/unpacked.cern.ch/gitlab-registry.cern.ch/cms-analysis/general/pocketcoffea:lxplus-el9-latest
BINDS=(-B /work/users/vsloken-fnal/ -B /cvmfs -B /cvmfs/cms-griddata.cern.ch -B /cvmfs/cms.cern.ch -B /tmp -B /etc/sysconfig/)
PY=/work/users/vsloken-fnal/envs/my-env/bin/python3.11; PCPATH=/work/users/vsloken-fnal/latest_poco/PocketCoffea_upstream_20261210
export X509_USER_PROXY=/work/users/vsloken-fnal/x509up_u2070155
CRS="-oc resolved_mu_WCR -oc resolved_e_WCR -oc boosted_mu_WCR -oc boosted_e_WCR -oc resolved_mu_TTCR -oc resolved_e_TTCR -oc boosted_mu_TTCR -oc boosted_e_TTCR"
merge() { PYTHONPATH=$PCPATH "$PY" - "$@" <<'PY'
import glob, os, sys
from coffea.util import load, save
from coffea import processor
out = sys.argv[1]; fs = sorted(f for d in sys.argv[2:] for f in glob.glob(f"{d}/output_*.coffea") if not os.path.basename(f).startswith("output_all"))
acc = None
for f in fs:
    h = load(f); acc = h if acc is None else processor.accumulate([acc, h]); del h
save(acc, out); print(f"merged {len(fs)} -> {out}")
PY
}
plots() { local IN=$1 CFGD=$2 OD=$3; shift 3
  [ -d $OD ] && mv $OD stale_${OD}_$(date +%s)
  apptainer exec "${BINDS[@]}" "$IMG" bash -c "source /usr/local/etc/profile.d/conda.sh; conda activate /work/users/vsloken-fnal/envs/my-env
    export PYTHONPATH=$PCPATH; cd $J
    pocket-coffea make-plots -i $IN --cfg $CFGD -o $OD $* -op $P/plotting_override_2023preBPix.yaml -j 8 --overwrite" > $P/logs/$(basename $OD).log 2>&1
  echo "plots $OD: $(find $OD -name '*.png' 2>/dev/null | wc -l) png"; }
newlogs() { local T=$(TZ=America/Chicago date +%Y%m%d_%H%M%S); mkdir -p $P/logs/planned_before_$1_$T; mv $P/logs/planned/* $P/logs/planned_before_$1_$T/ 2>/dev/null; }


# ---- 0. gate on the smoke tests ----
while kill -0 $1 2>/dev/null; do sleep 30; done
for s in smoke_j50_main smoke_j50_invert; do grep -q "All jobs completed successfully" $P/logs/$s.log || { echo "$s FAILED -- stopping"; exit 5; }; done
echo "smokes ok $(TZ=America/Chicago date +'%F %T %Z')"

# ---- 1. preBPix j50eta13: CR full variations (priority) + inverted region ----
newlogs j50eta13_pre; unset PLAN_YEAR
bash $P/run_planned.sh "main_v2_full_j50eta13 stitch_v2_full_j50eta13 invert_v2_j50eta13 invert_v2_stitch_j50eta13" > $P/logs/j50eta13_prebpix_campaign.log 2>&1
grep "end\|DONE" $P/logs/j50eta13_prebpix_campaign.log | tail -5
D=output_semilep_v2full_j50eta13_2023_preBPix; N=nonprompt_v2full_j50eta13_2023_preBPix; mkdir -p $N
merge $D/output_all.coffea $D output_semilep_v2full_j50eta13_stitch_2023_preBPix
PYTHONPATH=$PCPATH "$PY" $P/check_yields.py $D/output_all.coffea --csv $P/yields_main_v2full_j50eta13_2023_preBPix.csv > $P/yields_main_v2full_j50eta13_2023_preBPix.txt
PYTHONPATH=$PCPATH "$PY" $P/build_nonprompt_2023.py params/nonprompt_subtraction_factors_2023.yaml $N/nonp_v2_j50eta13_2023_preBPix.coffea \
   output_invertlepton_v2_j50eta13_2023_preBPix output_invertlepton_v2_j50eta13_stitch_2023_preBPix | tail -9
PYTHONPATH=$PCPATH "$PY" $P/merge_with_nonprompt.py $D/output_all.coffea $N/nonp_v2_j50eta13_2023_preBPix.coffea $N/output_all_withnonp.coffea
plots $D/output_all.coffea $D/parameters_dump.yaml plots_semilep_v2full_j50eta13_2023_preBPix_CR $CRS
plots $N/output_all_withnonp.coffea $D/parameters_dump.yaml plots_semilep_v2full_j50eta13_2023_preBPix_CR_withnonp $CRS
echo "PREBPIX J50ETA13 DONE $(TZ=America/Chicago date +'%F %T %Z')"

# ---- 2. postBPix: missing inverted W 2J stitch group -> rebuild nonprompt template + withnonp plots ----
newlogs post_invstitch; export PLAN_YEAR=2023_postBPix
bash $P/run_planned.sh "invert_v2_post_stitch" > $P/logs/postbpix_invstitch_campaign.log 2>&1
grep "end\|DONE" $P/logs/postbpix_invstitch_campaign.log | tail -3; unset PLAN_YEAR
D=output_semilep_v2full_2023_postBPix; N=nonprompt_v2_2023_postBPix
ls output_invertlepton_v2_stitch_2023_postBPix/output_c01_g01_2023_postBPix.coffea || { echo "postBPix inverted stitch g01 STILL MISSING -- template not rebuilt"; exit 6; }
TS=$(date +%Y%m%d_%H%M%S); mkdir -p $N/stale_missing_w2jstitch_$TS; mv $N/nonp_v2_2023_postBPix.coffea $N/output_all_withnonp_fullvar.coffea $N/stale_missing_w2jstitch_$TS/
PYTHONPATH=$PCPATH "$PY" $P/build_nonprompt_2023.py params/nonprompt_subtraction_factors_2023.yaml $N/nonp_v2_2023_postBPix.coffea \
   output_invertlepton_v2_2023_postBPix output_invertlepton_v2_stitch_2023_postBPix | tail -9
PYTHONPATH=$PCPATH "$PY" $P/merge_with_nonprompt.py $D/output_all.coffea $N/nonp_v2_2023_postBPix.coffea $N/output_all_withnonp_fullvar.coffea
plots $N/output_all_withnonp_fullvar.coffea $D/parameters_dump.yaml plots_semilep_v2full_2023_postBPix_CR_withnonp $CRS
echo "ALL DONE $(TZ=America/Chicago date +'%F %T %Z')"
