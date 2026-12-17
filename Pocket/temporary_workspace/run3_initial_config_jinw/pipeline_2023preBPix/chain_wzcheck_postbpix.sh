#!/usr/bin/env bash
# After the postBPix FR campaign (pid $1): postBPix W/Z DeepMET-applicability check (user 2026-12-16).
#   corrPost: postBPix events, postBPix DeepMET maps;  corrPre: postBPix events, preBPix maps. Both carry the uncorrected DeepMET too.
# Per config: up to 3 attempts over missing dataset keys, merge -> output_all.coffea, CR plots (W/Z categories, all variables).
set -u
J=/work/users/vsloken-fnal/semilep_vbs_base/Pocket/temporary_workspace/run3_initial_config_jinw; P=$J/pipeline_2023preBPix; WS=$(dirname $J); cd $J
IMG=/cvmfs/unpacked.cern.ch/gitlab-registry.cern.ch/cms-analysis/general/pocketcoffea:lxplus-el9-latest
BINDS=(-B /work/users/vsloken-fnal/ -B /cvmfs -B /cvmfs/cms-griddata.cern.ch -B /cvmfs/cms.cern.ch -B /tmp -B /etc/sysconfig/)
PY=/work/users/vsloken-fnal/envs/my-env/bin/python3.11; export X509_USER_PROXY=/work/users/vsloken-fnal/x509up_u2070155 RUN_YEAR=2023_postBPix
OPTS=$P/run_options_2023preBPix.yaml
while kill -0 $1 2>/dev/null; do sleep 60; done
echo "FR campaign ended $(TZ=America/Chicago date +'%F %T %Z')"; tail -2 "$(cat $P/.current_nonprompt_postbpix_log)"
stop_own_cluster() { timeout 150 "$PY" -c "
from dask_gateway import Gateway
g=Gateway()
for c in g.list_clusters():
    try: g.connect(c.name).shutdown()
    except Exception: pass" >/dev/null 2>&1; }
missing() {  # dataset keys of the subset jsons (wzcheck_*_2023_erasD*.json) without output_<key>.coffea in $1
  "$PY" - "$1" <<'PY'
import glob, json, os, sys
out = sys.argv[1]; keys = []
for f in glob.glob("datasets/subsets/wzcheck_*_2023_erasD*.json"):
    keys += [k for k, v in json.load(open(f)).items() if v["metadata"].get("year") == "2023_postBPix"]
print(",".join(sorted(k for k in set(keys) if not os.path.exists(f"{out}/output_{k}.coffea"))) if keys else "__ALL__")
PY
}
bash "$WS/sync_gateway_opts.sh" "$OPTS" >/dev/null
OC="-oc wjets_e_reference -oc wjets_mu_reference -oc wjets_e_reference_corrMET -oc wjets_mu_reference_corrMET -oc zjets_e_reference -oc zjets_mu_reference"
for TAG in corrPost corrPre; do
  CFG=config_W_Z_check_2023_postBPix_$TAG.py; OUT=output_W_Z_check_2023_postBPix_$TAG
  for A in 1 2 3; do
    MISS=$(missing $OUT); [ -z "$MISS" ] && break
    echo "=== $TAG attempt $A | missing: $(echo $MISS | tr ',' '\n' | wc -l) keys | $(TZ=America/Chicago date +'%m-%d %H:%M %Z')"
    ls $OUT/error/*.err >/dev/null 2>&1 && { mkdir -p $OUT/old_err_attempt$A; mv $OUT/error/*.err $OUT/old_err_attempt$A/; }
    apptainer exec "${BINDS[@]}" "$IMG" bash "$P/run_inside.sh" "$CFG" "$OUT" "$MISS" "$OPTS" 50 0 > $P/logs/wzcheck_${TAG}_attempt$A.log 2>&1
    stop_own_cluster
  done
  MISS=$(missing $OUT); echo "=== $TAG done, missing: ${MISS:-none}"
  "$PY" - $OUT <<'PY'
import glob, os, sys
from coffea.util import load, save
from coffea import processor
d = sys.argv[1]; fs = sorted(f for f in glob.glob(f"{d}/output_*.coffea") if not os.path.basename(f).startswith("output_all"))
acc = None
for f in fs:
    h = load(f); acc = h if acc is None else processor.accumulate([acc, h]); del h
save(acc, f"{d}/output_all.coffea"); print(f"merged {len(fs)} -> {d}/output_all.coffea")
PY
  apptainer exec "${BINDS[@]}" "$IMG" bash -c "source /usr/local/etc/profile.d/conda.sh; conda activate /work/users/vsloken-fnal/envs/my-env
    export PYTHONPATH=/work/users/vsloken-fnal/latest_poco/PocketCoffea_upstream_20261210; cd $J
    pocket-coffea make-plots -i $OUT/output_all.coffea --cfg $OUT/parameters_dump.yaml -o plots_W_Z_check_2023_postBPix_$TAG $OC -op $P/plotting_override_2023preBPix.yaml -j 8 --overwrite" > $P/logs/plots_wzcheck_$TAG.log 2>&1
  echo "plots $TAG: $(find plots_W_Z_check_2023_postBPix_$TAG -name '*.png' 2>/dev/null | wc -l) png"
done
echo "WZCHECK DONE $(TZ=America/Chicago date +'%F %T %Z')"
