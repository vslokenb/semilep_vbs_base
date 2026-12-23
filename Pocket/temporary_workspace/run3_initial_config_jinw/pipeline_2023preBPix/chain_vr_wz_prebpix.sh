#!/usr/bin/env bash
# 2023 preBPix: QCD VR (tight + inverted, v2) -> VR plots with nonprompt; then generic W/Z validation (unskimmed, all corrections).
set -u
J=/work/users/vsloken-fnal/semilep_vbs_base/Pocket/temporary_workspace/run3_initial_config_jinw; P=$J/pipeline_2023preBPix; WS=$(dirname $J); cd $J
IMG=/cvmfs/unpacked.cern.ch/gitlab-registry.cern.ch/cms-analysis/general/pocketcoffea:lxplus-el9-latest
BINDS=(-B /work/users/vsloken-fnal/ -B /cvmfs -B /cvmfs/cms-griddata.cern.ch -B /cvmfs/cms.cern.ch -B /tmp -B /etc/sysconfig/)
PY=/work/users/vsloken-fnal/envs/my-env/bin/python3.11; PCPATH=/work/users/vsloken-fnal/latest_poco/PocketCoffea_upstream_20261210
export X509_USER_PROXY=/work/users/vsloken-fnal/x509up_u2070155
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
plots() {  # $1 input coffea, $2 cfg dump, $3 outdir, rest: -oc args
  local IN=$1 CFGD=$2 OD=$3; shift 3
  apptainer exec "${BINDS[@]}" "$IMG" bash -c "source /usr/local/etc/profile.d/conda.sh; conda activate /work/users/vsloken-fnal/envs/my-env
    export PYTHONPATH=$PCPATH; cd $J
    pocket-coffea make-plots -i $IN --cfg $CFGD -o $OD $* -op $P/plotting_override_2023preBPix.yaml -j 8 --overwrite" > $P/logs/$(basename $OD).log 2>&1
  echo "plots $OD: $(find $OD -name '*.png' 2>/dev/null | wc -l) png"
}
# ---- QCD VR ----
TS=$(TZ=America/Chicago date +%Y%m%d_%H%M%S); mkdir -p $P/logs/planned_before_vr_$TS; mv $P/logs/planned/* $P/logs/planned_before_vr_$TS/ 2>/dev/null
bash $P/run_planned.sh "vr_tight vr_tight_stitch vr_invert vr_invert_stitch" > $P/logs/vr_campaign_$TS.log 2>&1
grep "end\|DONE" $P/logs/vr_campaign_$TS.log | tail -6
mkdir -p QCD_VR_2023_preBPix
merge QCD_VR_2023_preBPix/output_all_tight.coffea output_QCD_VR_tight_2023_preBPix output_QCD_VR_tight_stitch_2023_preBPix
PYTHONPATH=$PCPATH "$PY" $P/build_nonprompt_2023.py params/nonprompt_subtraction_factors_2023.yaml QCD_VR_2023_preBPix/nonp_vr_2023_preBPix.coffea \
   output_QCD_VR_invert_2023_preBPix output_QCD_VR_invert_stitch_2023_preBPix | tail -8
PYTHONPATH=$PCPATH "$PY" $P/merge_with_nonprompt.py QCD_VR_2023_preBPix/output_all_tight.coffea QCD_VR_2023_preBPix/nonp_vr_2023_preBPix.coffea QCD_VR_2023_preBPix/output_all_withnonp.coffea
OCVR="-oc qcd_vr_incl_mu -oc qcd_vr_incl_e -oc qcd_vr_resolved_mu -oc qcd_vr_resolved_e -oc qcd_vr_boosted_mu -oc qcd_vr_boosted_e"
plots QCD_VR_2023_preBPix/output_all_withnonp.coffea output_QCD_VR_tight_2023_preBPix/parameters_dump.yaml plots_QCD_VR_2023_preBPix_withnonp $OCVR
echo "VR DONE $(TZ=America/Chicago date +'%F %T %Z')"
# ---- preBPix W/Z validation ----
export RUN_YEAR=2023_preBPix; OPTS=$P/run_options_2023preBPix.yaml; bash "$WS/sync_gateway_opts.sh" "$OPTS" >/dev/null
OUT=output_W_Z_check_2023_preBPix
missing() { "$PY" - "$OUT" <<'PY'
import glob, json, os, sys
out = sys.argv[1]; keys = []
for f in glob.glob("datasets/subsets/wzcheck_*_2023_erasC*.json"):
    keys += [k for k, v in json.load(open(f)).items() if v["metadata"].get("year") == "2023_preBPix"]
print(",".join(sorted(k for k in set(keys) if not os.path.exists(f"{out}/output_{k}.coffea"))) if keys else "__ALL__")
PY
}
for A in 1 2 3; do
  MISS=$(missing); [ -z "$MISS" ] && break
  echo "=== W/Z preBPix attempt $A | $(TZ=America/Chicago date +'%m-%d %H:%M %Z')"
  ls $OUT/error/*.err >/dev/null 2>&1 && { mkdir -p $OUT/old_err_attempt$A; mv $OUT/error/*.err $OUT/old_err_attempt$A/; }
  apptainer exec "${BINDS[@]}" "$IMG" bash "$P/run_inside.sh" config_W_Z_check_2023_preBPix.py "$OUT" "$MISS" "$OPTS" 50 0 > $P/logs/wzcheck_prebpix_attempt$A.log 2>&1
  timeout 150 "$PY" -c "
from dask_gateway import Gateway
g=Gateway()
for c in g.list_clusters():
    try: g.connect(c.name).shutdown()
    except Exception: pass" >/dev/null 2>&1
done
echo "=== W/Z preBPix missing: $(missing)"
merge $OUT/output_all.coffea $OUT
plots $OUT/output_all.coffea $OUT/parameters_dump.yaml plots_W_Z_check_2023_preBPix -oc wjets_e_reference -oc wjets_mu_reference -oc wjets_e_reference_corrMET -oc wjets_mu_reference_corrMET -oc zjets_e_reference -oc zjets_mu_reference
echo "ALL DONE $(TZ=America/Chicago date +'%F %T %Z')"
