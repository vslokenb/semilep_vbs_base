#!/usr/bin/env bash
# Wait for the higher-statistics driver (pid $1), then: post_2023preBPix.sh main (merge main+stitch, yields, CR plots WITHOUT nonprompt),
# merge the (uncapped) nonprompt template in, and render the CR plots WITH nonprompt. Only starts things; old plot dirs moved aside.
J=/work/users/vsloken-fnal/semilep_vbs_base/Pocket/temporary_workspace/run3_initial_config_jinw; P=$J/pipeline_2023preBPix; cd $J
while kill -0 $1 2>/dev/null; do sleep 60; done
echo "driver ended $(TZ=America/Chicago date +'%F %T %Z')"; tail -4 "$(cat $P/.current_morestats_log)"
MISS=$(/work/pixi/global/.pixi/envs/default/bin/python -c "
import os,yaml
J='$J'; m=[]
for st,out in (('main','output_semilep_2023_preBPix'),('stitch','output_semilep_stitch_2023_preBPix')):
    for g in yaml.safe_load(open(f'{J}/pipeline_2023preBPix/run_options_planned_{st}_2023preBPix.yaml'))['group-samples']:
        if not os.path.exists(f'{J}/{out}/output_{g}_2023_preBPix.coffea'): m.append(st+':'+g)
print(' '.join(m))")
[ -n "$MISS" ] && { echo "MISSING $MISS -- not post-processing"; exit 5; }
TS=$(TZ=America/Chicago date +%Y%m%d_%H%M)
for d in plots_semilep_2023_preBPix_CR plots_semilep_2023_preBPix_CR_withnonp; do [ -d $d ] && mv $d stale_${d}_capped22_$TS; done
bash $P/post_2023preBPix.sh main || { echo "post failed"; exit 6; }
PYTHONPATH=/work/users/vsloken-fnal/latest_poco/PocketCoffea_upstream_20261210 /work/users/vsloken-fnal/envs/my-env/bin/python3.11 \
  $P/merge_with_nonprompt.py output_semilep_2023_preBPix/output_all.coffea nonprompt_2023_preBPix/nonp_2023_preBPix.coffea nonprompt_2023_preBPix/output_all_withnonp.coffea || exit 7
OC="-oc resolved_mu_WCR -oc resolved_e_WCR -oc boosted_mu_WCR -oc boosted_e_WCR -oc resolved_mu_TTCR -oc resolved_e_TTCR -oc boosted_mu_TTCR -oc boosted_e_TTCR"
apptainer exec -B /work/users/vsloken-fnal/ -B /cvmfs -B /cvmfs/cms-griddata.cern.ch -B /cvmfs/cms.cern.ch -B /tmp -B /etc/sysconfig/ \
  /cvmfs/unpacked.cern.ch/gitlab-registry.cern.ch/cms-analysis/general/pocketcoffea:lxplus-el9-latest bash -c "
  source /usr/local/etc/profile.d/conda.sh; conda activate /work/users/vsloken-fnal/envs/my-env
  export PYTHONPATH=/work/users/vsloken-fnal/latest_poco/PocketCoffea_upstream_20261210; cd $J
  pocket-coffea make-plots -i nonprompt_2023_preBPix/output_all_withnonp.coffea --cfg output_semilep_2023_preBPix/parameters_dump.yaml \
    -o plots_semilep_2023_preBPix_CR_withnonp $OC -op $P/plotting_override_2023preBPix.yaml -j 8 --overwrite" > $P/logs/plots_CR_withnonp_final_$TS.log 2>&1
echo "POST DONE $(TZ=America/Chicago date +'%F %T %Z'): plots_semilep_2023_preBPix_CR, plots_semilep_2023_preBPix_CR_withnonp ($(find plots_semilep_2023_preBPix_CR_withnonp -name '*.png' | wc -l) png)"
