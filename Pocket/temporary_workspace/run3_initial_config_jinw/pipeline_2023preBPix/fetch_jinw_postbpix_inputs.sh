#!/usr/bin/env bash
# 2023 postBPix inputs the v2 postBPix configs need but that only exist on Jin's lxplus area (period-specific):
#   DeepMET xy offsets + MC recoil map, and the b-tag MC efficiencies. Copied straight to the paths the config reads
#   (none of them exist locally, so nothing is overwritten; refuses to overwrite if they appear).
#   bash pipeline_2023preBPix/fetch_jinw_postbpix_inputs.sh check|fetch
set -euo pipefail
MODE=${1:-check}
RUSER=${RUSER:-vslokenb}; RHOST=${RHOST:-lxplus.cern.ch}
RBASE=${RBASE:-/afs/cern.ch/work/j/jinw/public/semilep_vbs_base/Pocket/run3}
J=/work/users/vsloken-fnal/semilep_vbs_base/Pocket/temporary_workspace/run3_initial_config_jinw
Y=2023_postBPix
R="$RUSER@$RHOST"; CTL="$HOME/.ssh/cm-%r@%h:%p"; SSHO=(-o ControlMaster=auto -o ControlPath="$CTL" -o ControlPersist=15m)
ITEMS=(
  "output_METcorr_${Y}/deepmet_xy/deepmet_xy_corrections_${Y}.json"
  "output_METcorr_recoil_${Y}/deepmet_recoil_v2/deepmet_recoil_nominal_${Y}.json"
  "params/btag_eff_${Y}.json"
)
ssh "${SSHO[@]}" -fN "$R"; trap 'ssh -o ControlPath="$CTL" -O exit "$R" 2>/dev/null || true' EXIT
for it in "${ITEMS[@]}"; do
  if [ "$MODE" = check ]; then ssh "${SSHO[@]}" "$R" "[ -e $RBASE/$it ] && echo \"OK   \$(du -sh $RBASE/$it | cut -f1)  $it\" || echo \"MISS        $it\""; continue; fi
  [ -e "$J/$it" ] && { echo "exists locally, skipped: $it"; continue; }
  mkdir -p "$J/$(dirname "$it")"; echo ">> $it"; scp "${SSHO[@]}" -p "$R:$RBASE/$it" "$J/$it" || echo "!! FAILED: $it"
done
