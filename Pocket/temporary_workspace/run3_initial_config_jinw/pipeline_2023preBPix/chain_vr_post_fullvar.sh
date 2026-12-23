#!/usr/bin/env bash
# 2026-12-17 (user): finish the preBPix QCD VR (driver pid $1) + its plots; then FULL-VARIATION CR rerun, preBPix first (priority),
# then postBPix (incl. its inverted region for the nonprompt template, with the measured postBPix FR). Only starts things.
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

# ---- 1. preBPix QCD VR: wait for the driver, then post ----
while kill -0 $1 2>/dev/null; do sleep 60; done
echo "VR driver ended $(TZ=America/Chicago date +'%F %T %Z')"
mkdir -p QCD_VR_2023_preBPix
merge QCD_VR_2023_preBPix/output_all_tight.coffea output_QCD_VR_tight_2023_preBPix output_QCD_VR_tight_stitch_2023_preBPix
PYTHONPATH=$PCPATH "$PY" $P/build_nonprompt_2023.py params/nonprompt_subtraction_factors_2023.yaml QCD_VR_2023_preBPix/nonp_vr_2023_preBPix.coffea \
   output_QCD_VR_invert_2023_preBPix output_QCD_VR_invert_stitch_2023_preBPix | tail -7
PYTHONPATH=$PCPATH "$PY" $P/merge_with_nonprompt.py QCD_VR_2023_preBPix/output_all_tight.coffea QCD_VR_2023_preBPix/nonp_vr_2023_preBPix.coffea QCD_VR_2023_preBPix/output_all_withnonp.coffea
plots QCD_VR_2023_preBPix/output_all_withnonp.coffea output_QCD_VR_tight_2023_preBPix/parameters_dump.yaml plots_QCD_VR_2023_preBPix_withnonp \
   -oc qcd_vr_incl_mu -oc qcd_vr_incl_e -oc qcd_vr_resolved_mu -oc qcd_vr_resolved_e -oc qcd_vr_boosted_mu -oc qcd_vr_boosted_e
echo "VR DONE $(TZ=America/Chicago date +'%F %T %Z')"

# ---- 2. preBPix full-variation CR rerun (priority) ----
while pgrep -f "[s]moke_v2_inside.sh config_semilep_evaluateMC_2023_preBPix_v2_blinded_fullvar" >/dev/null; do sleep 60; done
grep -q "All jobs completed successfully" $P/logs/smoke_v2full_main_2023_preBPix.log || { echo "fullvar smoke FAILED -- stopping before the preBPix rerun"; exit 5; }
newlogs fullvar_pre; unset PLAN_YEAR
bash $P/run_planned.sh "main_v2_full stitch_v2_full" > $P/logs/fullvar_prebpix_campaign.log 2>&1; grep "end\|DONE" $P/logs/fullvar_prebpix_campaign.log | tail -3
D=output_semilep_v2full_2023_preBPix
merge $D/output_all.coffea $D output_semilep_v2full_stitch_2023_preBPix
PYTHONPATH=$PCPATH "$PY" $P/check_yields.py $D/output_all.coffea --csv $P/yields_main_v2full_2023_preBPix.csv > $P/yields_main_v2full_2023_preBPix.txt
mkdir -p nonprompt_v2full_2023_preBPix
PYTHONPATH=$PCPATH "$PY" $P/merge_with_nonprompt.py $D/output_all.coffea nonprompt_v2_2023_preBPix/nonp_v2_2023_preBPix.coffea nonprompt_v2full_2023_preBPix/output_all_withnonp.coffea
plots $D/output_all.coffea $D/parameters_dump.yaml plots_semilep_v2full_2023_preBPix_CR $CRS
plots nonprompt_v2full_2023_preBPix/output_all_withnonp.coffea $D/parameters_dump.yaml plots_semilep_v2full_2023_preBPix_CR_withnonp $CRS
echo "PREBPIX FULLVAR DONE $(TZ=America/Chicago date +'%F %T %Z')"

# ---- 3. postBPix: inverted region (nonprompt, measured postBPix FR) + full-variation CR ----
newlogs fullvar_post; export PLAN_YEAR=2023_postBPix
bash $P/run_planned.sh "invert_v2_post invert_v2_post_stitch main_v2_full_post stitch_v2_full_post" > $P/logs/fullvar_postbpix_campaign.log 2>&1
grep "end\|DONE" $P/logs/fullvar_postbpix_campaign.log | tail -5; unset PLAN_YEAR
D=output_semilep_v2full_2023_postBPix; N=nonprompt_v2_2023_postBPix; mkdir -p $N
PYTHONPATH=$PCPATH "$PY" $P/build_nonprompt_2023.py params/nonprompt_subtraction_factors_2023.yaml $N/nonp_v2_2023_postBPix.coffea \
   output_invertlepton_v2_2023_postBPix output_invertlepton_v2_stitch_2023_postBPix | tail -7
merge $D/output_all.coffea $D output_semilep_v2full_stitch_2023_postBPix
PYTHONPATH=$PCPATH "$PY" $P/check_yields.py $D/output_all.coffea --csv $P/yields_main_v2full_2023_postBPix.csv > $P/yields_main_v2full_2023_postBPix.txt
PYTHONPATH=$PCPATH "$PY" $P/merge_with_nonprompt.py $D/output_all.coffea $N/nonp_v2_2023_postBPix.coffea $N/output_all_withnonp_fullvar.coffea
plots $D/output_all.coffea $D/parameters_dump.yaml plots_semilep_v2full_2023_postBPix_CR $CRS
plots $N/output_all_withnonp_fullvar.coffea $D/parameters_dump.yaml plots_semilep_v2full_2023_postBPix_CR_withnonp $CRS
echo "ALL DONE $(TZ=America/Chicago date +'%F %T %Z')"
