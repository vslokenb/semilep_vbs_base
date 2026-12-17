#!/usr/bin/env bash
# v2 post-processing (preBPix): merge main + stitch -> output_semilep_v2_2023_preBPix/output_all.coffea, yields, nonprompt merge,
# CR plots with and without nonprompt (channel/year labels, 0.5-1.5 ratio). Blinded categories are never plotted (-oc = the 8 CRs).
set -eu
J=/work/users/vsloken-fnal/semilep_vbs_base/Pocket/temporary_workspace/run3_initial_config_jinw; P=$J/pipeline_2023preBPix; cd $J
PY=/work/users/vsloken-fnal/envs/my-env/bin/python3.11; export PYTHONPATH=/work/users/vsloken-fnal/latest_poco/PocketCoffea_upstream_20261210
D=output_semilep_v2_2023_preBPix; S=output_semilep_v2_stitch_2023_preBPix; N=nonprompt_v2_2023_preBPix
[ -e $D/output_all.coffea ] && mv $D/output_all.coffea $D/output_all.coffea.prev_$(date +%s)
$PY - $D $S <<'PY'
import glob, os, sys
from coffea.util import load, save
from coffea import processor
fs = sorted(f for d in sys.argv[1:] for f in glob.glob(f"{d}/output_*.coffea") if not os.path.basename(f).startswith(("output_all", "output_merged")))
acc = None
for f in fs:
    h = load(f); acc = h if acc is None else processor.accumulate([acc, h]); del h
save(acc, f"{sys.argv[1]}/output_all.coffea"); print(f"merged {len(fs)} -> {sys.argv[1]}/output_all.coffea")
PY
$PY $P/check_yields.py $D/output_all.coffea --csv $P/yields_main_v2_2023_preBPix.csv > $P/yields_main_v2_2023_preBPix.txt
$PY $P/merge_with_nonprompt.py $D/output_all.coffea $N/nonp_v2_2023_preBPix.coffea $N/output_all_withnonp.coffea
OC="-oc resolved_mu_WCR -oc resolved_e_WCR -oc boosted_mu_WCR -oc boosted_e_WCR -oc resolved_mu_TTCR -oc resolved_e_TTCR -oc boosted_mu_TTCR -oc boosted_e_TTCR"
for x in "$D/output_all.coffea plots_semilep_v2_2023_preBPix_CR" "$N/output_all_withnonp.coffea plots_semilep_v2_2023_preBPix_CR_withnonp"; do
  set -- $x
  apptainer exec -B /work/users/vsloken-fnal/ -B /cvmfs -B /cvmfs/cms-griddata.cern.ch -B /cvmfs/cms.cern.ch -B /tmp -B /etc/sysconfig/ \
    /cvmfs/unpacked.cern.ch/gitlab-registry.cern.ch/cms-analysis/general/pocketcoffea:lxplus-el9-latest bash -c "
    source /usr/local/etc/profile.d/conda.sh; conda activate /work/users/vsloken-fnal/envs/my-env
    export PYTHONPATH=$PYTHONPATH; cd $J
    pocket-coffea make-plots -i $1 --cfg $D/parameters_dump.yaml -o $2 $OC -op $P/plotting_override_2023preBPix.yaml -j 8 --overwrite" > $P/logs/$(basename $2).log 2>&1
  echo "plots $2: $(find $2 -name '*.png' | wc -l) png"
done
echo "POST V2 DONE $(TZ=America/Chicago date +'%F %T %Z')"
