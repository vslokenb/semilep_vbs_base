#!/usr/bin/env bash
# Post-processing after run_2023preBPix.sh <stage> full finished OK.
#   post_2023preBPix.sh metxy      merge -> derive_deepmet_xy_corrections.py  -> output_METcorr_2023_preBPix/deepmet_xy/deepmet_xy_corrections_2023_preBPix.json
#   post_2023preBPix.sh metrecoil  derive_deepmet_recoil.py (2023 nominal = deepmet_recoil_v2 settings)
#                                  -> output_METcorr_recoil_2023_preBPix/deepmet_recoil_v2/deepmet_recoil_nominal_2023_preBPix.json
#   post_2023preBPix.sh main       merge main + stitch, cutflow/yield table (data blinded in SR + baseline), CR-only plots
# Merging excludes output_merged_* (mix_years.py globs *.coffea and would double count on a rerun).
set -u
STAGE=${1:?stage}
J=/work/users/vsloken-fnal/semilep_vbs_base/Pocket/temporary_workspace/run3_initial_config_jinw
P=$J/pipeline_2023preBPix
PY=/work/users/vsloken-fnal/envs/my-env/bin/python3.11
IMG=/cvmfs/unpacked.cern.ch/gitlab-registry.cern.ch/cms-analysis/general/pocketcoffea:lxplus-el9-latest
BINDS=(-B /work/users/vsloken-fnal/ -B /cvmfs -B /cvmfs/cms-griddata.cern.ch -B /cvmfs/cms.cern.ch -B /tmp -B /etc/sysconfig/)
YEAR=2023_preBPix
cd "$J"

merge() {  # $1 = outdir -> $1/output_all.coffea ; extra args = more dirs to fold in (stitch)
  local D=$1
  [ -e "$D/output_all.coffea" ] && mv "$D/output_all.coffea" "$D/output_all.coffea.prev_$(TZ=America/Chicago date +%Y%m%d_%H%M%S)"
  "$PY" - "$@" <<'PY'
import glob, os, sys
from coffea.util import load, save
from coffea import processor
d = sys.argv[1]
fs = sorted(f for dd in sys.argv[1:] for f in glob.glob(f"{dd}/output_*.coffea")
            if not os.path.basename(f).startswith(("output_all", "output_merged")))
acc = None
for i, f in enumerate(fs, 1):
    h = load(f); acc = h if acc is None else processor.accumulate([acc, h]); del h
    print(f"  [{i}/{len(fs)}] {os.path.basename(f)}")
save(acc, f"{d}/output_all.coffea"); print(f"merged {len(fs)} -> {d}/output_all.coffea")
PY
}

case $STAGE in
  metxy)
    D=output_METcorr_$YEAR; merge "$D"
    "$PY" derive_deepmet_xy_corrections.py -i "$D/output_all.coffea" -o "$D/deepmet_xy" \
        --category zjets_mu_reference --year-label "$YEAR"
    ls -la "$D/deepmet_xy/deepmet_xy_corrections_$YEAR.json" ;;
  metrecoil)
    D=output_METcorr_recoil_$YEAR
    "$PY" derive_deepmet_recoil.py -i "$D" -o "$D/deepmet_recoil_v2" --year-label "$YEAR" --label nominal \
        --binning qt_njets --njets-merge-from 4 --coarse-qt-upar 4:0,20,60,100,150,300,500
    ls -la "$D/deepmet_recoil_v2/deepmet_recoil_nominal_$YEAR.json" ;;
  main)
    D=output_semilep_$YEAR
    S=output_semilep_stitch_$YEAR
    # completeness: planner groups (run_planned.sh) -> output_<group>_2023_preBPix.coffea must exist for main and stitch
    MISS=$("$PY" - "$J" <<'PY'
import os, sys, yaml
J = sys.argv[1]; miss = []
for stage, out in (("main", "output_semilep_2023_preBPix"), ("stitch", "output_semilep_stitch_2023_preBPix")):
    for g in yaml.safe_load(open(f"{J}/pipeline_2023preBPix/run_options_planned_{stage}_2023preBPix.yaml"))["group-samples"]:
        if not os.path.exists(f"{J}/{out}/output_{g}_2023_preBPix.coffea"): miss.append(f"{stage}:{g}")
print(" ".join(miss))
PY
)
    [ -z "$MISS" ] || { echo "incomplete: $MISS"; exit 5; }
    merge "$D" "$S"     # main + W low-pT stitch -> output_semilep_2023_preBPix/output_all.coffea
    "$PY" "$P/check_yields.py" "$D/output_all.coffea" --csv "$P/yields_main_$YEAR.csv" | tee "$P/yields_main_$YEAR.txt"
    # CR-only plots (blinding: upstream -oc is an EXACT match -> the 8 WCR / TTCR categories listed; ratio pad 0.5-1.5)
    apptainer exec "${BINDS[@]}" "$IMG" bash -c "
      source /usr/local/etc/profile.d/conda.sh; conda activate /work/users/vsloken-fnal/envs/my-env
      export PYTHONPATH=/work/users/vsloken-fnal/latest_poco/PocketCoffea_upstream_20261210; cd $J
      pocket-coffea make-plots -i $D/output_all.coffea --cfg $D/parameters_dump.yaml -o plots_semilep_${YEAR}_CR \
        -oc resolved_mu_WCR -oc resolved_e_WCR -oc boosted_mu_WCR -oc boosted_e_WCR -oc resolved_mu_TTCR -oc resolved_e_TTCR -oc boosted_mu_TTCR -oc boosted_e_TTCR -op $P/plotting_override_2023preBPix.yaml -j 8 --overwrite"
    echo "plots: $J/plots_semilep_${YEAR}_CR  -- open a rendered PNG and check the ratio pad is 0.5-1.5" ;;
  *) echo "unknown stage"; exit 2 ;;
esac
