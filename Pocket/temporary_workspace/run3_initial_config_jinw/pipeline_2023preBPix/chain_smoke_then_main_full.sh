#!/usr/bin/env bash
# Smoke (main, 50 workers, workflow_semilep_2023_varsafe) -> if 3/3 outputs, 0 errors and the MC shape variations
# are sane (|var/nom - 1| < 0.25 in baseline for JES/JER/lepton calibrations), launch run_main_bydataset.sh (main + stitch).
# Only starts things; never deletes (old smoke dir moved aside first).
set -u
J=/work/users/vsloken-fnal/semilep_vbs_base/Pocket/temporary_workspace/run3_initial_config_jinw; P=$J/pipeline_2023preBPix
PY=/work/users/vsloken-fnal/envs/my-env/bin/python3.11
cd "$J"
[ -d smoke_main_2023_preBPix ] && mv smoke_main_2023_preBPix stale_smoke_main_2023_preBPix_varbug_$(TZ=America/Chicago date +%H%M)
SMOKE_SCALEOUT=50 bash "$P/run_2023preBPix.sh" main smoke
N=$(ls smoke_main_2023_preBPix/output_*.coffea 2>/dev/null | wc -l); E=$(ls smoke_main_2023_preBPix/error/*.err 2>/dev/null | wc -l)
echo "=== chain: smoke outputs $N/3, errors $E  $(TZ=America/Chicago date +'%F %T %Z') ==="
"$PY" - <<'PY'
import glob, sys
from coffea.util import load
f = glob.glob("smoke_main_2023_preBPix/output_WtoLNu*.coffea")
if not f: print("CHAIN: no MC smoke output"); sys.exit(1)
h = list(list(load(f[0])["variables"]["mjj_vbs"].values())[0].values())[0]
n = h[{"cat": "baseline", "variation": "nominal"}].values(flow=True).sum()
bad = []
for v in h.axes["variation"]:
    if any(s in v for s in ("JES", "JER", "ele_scale", "ele_smear", "muon_scale")):
        r = h[{"cat": "baseline", "variation": v}].values(flow=True).sum() / n
        if abs(r - 1) > 0.25: bad.append((v, round(r, 3)))
print("CHAIN: shape-variation check baseline:", "OK" if not bad else f"BAD {bad[:6]}")
sys.exit(1 if bad else 0)
PY
OKVAR=$?
if [ "$N" = 3 ] && [ "$E" = 0 ] && [ "$OKVAR" = 0 ]; then
  TS=$(TZ=America/Chicago date +%Y%m%d_%H%M%S); L=$P/logs/main_full_bydataset_$TS.log; echo "$L" > "$P/.current_main_log"
  echo "=== chain: launching full campaign -> $L ==="
  bash "$P/run_main_bydataset.sh" "main stitch" > "$L" 2>&1 < /dev/null
  echo "=== chain: full campaign finished $(TZ=America/Chicago date +'%F %T %Z') ==="
else
  echo "=== chain: NOT launching full (smoke gate failed) ==="
fi
