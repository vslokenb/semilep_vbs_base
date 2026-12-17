#!/usr/bin/env bash
# Pull Jin's UPDATED 2023 workflow (v2, 2026-12-15 request) from lxplus into a STAGING dir, so the local copies the current
# pipeline uses (config_semilep_evaluateMC_2023_preBPix.py, workflow_evaluate_2023.py, params/...) are NOT overwritten:
#   run3_initial_config_jinw/jinw_v2_<YYYYMMDD>/   mirrors Jin's run3/ layout (params/ and the BDT dirs inside it).
#
#   bash pipeline_2023preBPix/fetch_jinw_v2.sh check   # list remote files + what classifiers_2023_v2.yaml and the configs reference
#   bash pipeline_2023preBPix/fetch_jinw_v2.sh fetch   # copy configs, v2 workflows, classifiers yaml, its BDT dirs, QvG/WvsQCD/tau21 SFs
#
# What is fetched (remote base $RBASE = /afs/cern.ch/work/j/jinw/public/semilep_vbs_base/Pocket/run3):
#   config_semilep_evaluateMC_2023_preBPix.py, config_semilep_evaluateMC_2023_postBPix.py
#   workflow_evaluate_2023_preBPix_v2.py, workflow_evaluate_2023_postBPix_v2.py
#   params/classifiers_2023_v2.yaml + every BDT directory it points to (paths parsed from the yaml on lxplus)
#   params/*: every file/dir whose name matches qvg / WvsQCD / tau21 (case-insensitive) = the updated tagger SFs
# One SSH login (ControlMaster) is reused by every scp, so you authenticate once.
set -euo pipefail
MODE=${1:-check}   # NB: default is check (copies nothing); use: fetch_jinw_v2.sh fetch
RUSER=${RUSER:-vslokenb}                       # CERN username (from the proxy DN)
RHOST=${RHOST:-lxplus.cern.ch}
RBASE=${RBASE:-/afs/cern.ch/work/j/jinw/public/semilep_vbs_base/Pocket/run3}
J=/work/users/vsloken-fnal/semilep_vbs_base/Pocket/temporary_workspace/run3_initial_config_jinw
DEST=${DEST:-$J/jinw_v2_$(TZ=America/Chicago date +%Y%m%d)}
R="$RUSER@$RHOST"
CTL="$HOME/.ssh/cm-%r@%h:%p"
SSHO=(-o ControlMaster=auto -o ControlPath="$CTL" -o ControlPersist=15m)

FILES=(
  config_semilep_evaluateMC_2023_preBPix.py
  config_semilep_evaluateMC_2023_postBPix.py
  workflow_evaluate_2023_preBPix_v2.py
  workflow_evaluate_2023_postBPix_v2.py
  params/classifiers_2023_v2.yaml
  # local modules the v2 workflow/config import that Jin changed recently (check output 2026-12-15) -> staged for diffing
  tagger_sfs_2024.py
  custom_cut_functions_2024.py
  deepmet_corrections.py
  btag_fixedwp_2023.py
)

ssh "${SSHO[@]}" -fN "$R"                      # open the shared connection (one login)
trap 'ssh -o ControlPath="$CTL" -O exit "$R" 2>/dev/null || true' EXIT
rsh() { ssh "${SSHO[@]}" "$R" "$@"; }

# BDT directories referenced by classifiers_2023_v2.yaml (any token containing "bdt" that looks like a path), resolved to the
# top-level directory under run3/ (relative paths and ${config_dir:...}/localdir prefixes are taken relative to run3/).
BDT_DIRS=$(rsh "cd $RBASE && grep -oE '[A-Za-z0-9_./\${}:-]*bdt[A-Za-z0-9_./-]*' params/classifiers_2023_v2.yaml \
  | sed -E 's#^.*\}/?##; s#^'$RBASE'/##; s#^\./##' | grep -v '^\$' | awk -F/ 'NF>1{print \$1} NF==1{print \$1}' | sort -u \
  | grep -vE '^\.{1,2}$' | grep -i bdt | while read d; do [ -d \"\$d\" ] && echo \"\$d\"; done")
# safety: never copy anything bigger than 2 GB as a "BDT dir" (a bad parse once returned '..' = 30 GB)
for d in $BDT_DIRS; do sz=$(rsh "du -sm $RBASE/$d | cut -f1"); [ "$sz" -gt 2048 ] && { echo "refusing BDT dir $d ($sz MB)"; exit 4; }; done
# updated tagger SFs in params/
SF_FILES=$(rsh "cd $RBASE/params && ls -1d * | grep -iE 'qvg|wvsqcd|tau21' || true")

if [ "$MODE" = check ]; then
  echo "== classifiers_2023_v2.yaml model paths"; rsh "grep -nE \"bdt|model|json\" $RBASE/params/classifiers_2023_v2.yaml | head -20"
  echo "== files"; for f in "${FILES[@]}"; do rsh "[ -e $RBASE/$f ] && echo \"OK   \$(du -sh $RBASE/$f | cut -f1)  $f\" || echo \"MISS        $f\""; done
  echo "== BDT dirs referenced by params/classifiers_2023_v2.yaml"; for d in $BDT_DIRS; do rsh "echo \"OK   \$(du -sh $RBASE/$d | cut -f1)  $d\""; done
  echo "== QvG / WvsQCD / tau21 SF files in params/"; for f in $SF_FILES; do rsh "echo \"OK   \$(du -sh $RBASE/params/$f | cut -f1)  params/$f\""; done
  echo "== local modules the configs/workflows import (fetch too if Jin changed them)"
  rsh "cd $RBASE && grep -hE '^(import|from) ' ${FILES[*]:0:4} | sed -E 's/^from ([^ ]+).*/\1/; s/^import //; s/ as .*//' | tr ',' '\n' | sed 's/ //g' | sort -u \
       | while read m; do [ -f \"\$m.py\" ] && echo \"     \$m.py  (modified \$(date -r \$m.py +%F))\"; done"
  echo "== files the configs/workflows read (json/yaml/root paths)"
  rsh "cd $RBASE && grep -hoE '[A-Za-z0-9_./{}-]+\.(json|json\.gz|yaml|root|npz)' ${FILES[*]:0:4} | sort -u"
  exit 0
fi

mkdir -p "$DEST/params"
for f in "${FILES[@]}"; do echo ">> $f"; scp "${SSHO[@]}" -p "$R:$RBASE/$f" "$DEST/$f" || echo "!! FAILED: $f"; done
for d in $BDT_DIRS; do echo ">> BDT $d/"; scp "${SSHO[@]}" -p -r "$R:$RBASE/$d" "$DEST/" || echo "!! FAILED: $d"; done
for f in $SF_FILES; do echo ">> SF params/$f"; scp "${SSHO[@]}" -p -r "$R:$RBASE/params/$f" "$DEST/params/" || echo "!! FAILED: params/$f"; done
echo "done -> $DEST   (nothing outside it was written; diff against the local copies before switching the pipeline over)"
