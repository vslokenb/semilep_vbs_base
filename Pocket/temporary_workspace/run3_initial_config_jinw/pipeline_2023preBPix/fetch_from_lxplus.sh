#!/usr/bin/env bash
# Pull the 2023 preBPix inputs (checklist A1-A6) from Jin's lxplus area into the layout the config expects.
#
#   bash pipeline_2023preBPix/fetch_from_lxplus.sh check     # list what exists remotely (no copy)
#   bash pipeline_2023preBPix/fetch_from_lxplus.sh fetch     # copy A1-A5 (needed by the main stage)
#   bash pipeline_2023preBPix/fetch_from_lxplus.sh fetch-a6  # also the 20 unskimmed datasets/<sample>_2023.json
#
# Remote layout (from paths hard-coded in Jin's code):
#   $RBASE/run3/          == our run3_initial_config_jinw/   (localdir of the config)
#   $RBASE/run3_QvGSF/    == our temporary_workspace/run3_QvGSF/   (config uses ../run3_QvGSF)
# One SSH login (ControlMaster) is reused by every scp, so you authenticate once.
# Never writes datasets/skimmed_dataset_definition_hadd_2023.json: locally that is a symlink to
# ../../datasets/skimmed_2023.json and scp would overwrite the target. Jin's copy goes to datasets/jin_*.
set -euo pipefail
MODE=${1:-check}
RUSER=${RUSER:-vslokenb}                       # CERN username (from the proxy DN)
RHOST=${RHOST:-lxplus.cern.ch}
RBASE=${RBASE:-/afs/cern.ch/work/j/jinw/public/semilep_vbs_base/Pocket}
J=/work/users/vsloken-fnal/semilep_vbs_base/Pocket/temporary_workspace/run3_initial_config_jinw
WS=$(dirname "$J")
YEAR=2023_preBPix
R="$RUSER@$RHOST"
CTL="$HOME/.ssh/cm-%r@%h:%p"
SSHO=(-o ControlMaster=auto -o ControlPath="$CTL" -o ControlPersist=15m)

# remote path (relative to $RBASE)  ->  local destination directory
A15=(
  "run3/output_METcorr_${YEAR}/deepmet_xy/deepmet_xy_corrections_${YEAR}.json|$J/output_METcorr_${YEAR}/deepmet_xy"
  "run3/output_METcorr_recoil_${YEAR}/deepmet_recoil_v2/deepmet_recoil_nominal_${YEAR}.json|$J/output_METcorr_recoil_${YEAR}/deepmet_recoil_v2"
  "run3/bdt_withforwardqvg_fixssWW|$J"
  "run3/bdt_22EElumi_v5_WWvsWZ_merged|$J"
  "run3_QvGSF/qvgsf_2022_postEE_dj.json|$WS/run3_QvGSF"
  "run3_QvGSF/qvgsf_2022_postEE_dj_diag.npz|$WS/run3_QvGSF"
  "run3/output_boosted_control/fj_WvsQCD_SF_tau21cut.json|$J/output_boosted_control"
  "run3/output_boosted_control/fj_tau21_SF.json|$J/output_boosted_control"
  "run3/datasets/skimmed_dataset_definition_hadd_2023.json|$J/datasets/jin_skimmed_dataset_definition_hadd_2023.json"
)
T=_TuneCP5_13p6TeV_amcatnloFXFX-pythia8
A6S=("DYto2L-2Jets_MLL-50$T" "DYto2L-2Jets_MLL-10to50$T" "WtoLNu-2Jets$T"
     TTtoLNu2Q_TuneCP5_13p6TeV_powheg-pythia8 TTto2L2Nu_TuneCP5_13p6TeV_powheg-pythia8
     TbarBQ_t-channel_4FS_TuneCP5_13p6TeV_powheg-madspin-pythia8 TBbarQ_t-channel_4FS_TuneCP5_13p6TeV_powheg-madspin-pythia8
     TBbartoLplusNuBbar-s-channel-4FS_TuneCP5_13p6TeV_amcatnlo-pythia8 TbarBtoLminusNuB-s-channel-4FS_TuneCP5_13p6TeV_amcatnlo-pythia8
     TWminusto2L2Nu_TuneCP5_13p6TeV_powheg-pythia8 TbarWplusto2L2Nu_TuneCP5_13p6TeV_powheg-pythia8
     TWminustoLNu2Q_TuneCP5_13p6TeV_powheg-pythia8 TbarWplustoLNu2Q_TuneCP5_13p6TeV_powheg-pythia8
     ZZZ_TuneCP5_13p6TeV_amcatnlo-pythia8 "WGtoLNuG-1Jets$T" VBFtoLNu_TuneCP5_13p6TeV_madgraph-pythia8
     Muon0 Muon1 EGamma0 EGamma1)
A6=(); for s in "${A6S[@]}"; do A6+=("run3/datasets/${s}_2023.json|$J/datasets"); done

ITEMS=("${A15[@]}"); [ "$MODE" = fetch-a6 ] || [ "$MODE" = check ] && ITEMS+=("${A6[@]}")

ssh "${SSHO[@]}" -fN "$R"                      # open the shared connection (one login)
trap 'ssh -o ControlPath="$CTL" -O exit "$R" 2>/dev/null || true' EXIT

if [ "$MODE" = check ]; then
  LIST=""; for it in "${ITEMS[@]}"; do LIST+=" $RBASE/${it%%|*}"; done
  ssh "${SSHO[@]}" "$R" "for p in $LIST; do if [ -e \$p ]; then echo \"OK   \$(du -sh \$p | cut -f1)  \$p\"; else echo \"MISS        \$p\"; fi; done"
  exit 0
fi

for it in "${ITEMS[@]}"; do
  src=${it%%|*}; dst=${it#*|}
  case $dst in *.json) mkdir -p "$(dirname "$dst")" ;; *) mkdir -p "$dst" ;; esac
  echo ">> $src -> $dst"
  scp "${SSHO[@]}" -p -r "$R:$RBASE/$src" "$dst" || echo "!! FAILED: $src"
done
echo "done -- now: /work/users/vsloken-fnal/envs/my-env/bin/python $J/pipeline_2023preBPix/preflight.py --stage main"
