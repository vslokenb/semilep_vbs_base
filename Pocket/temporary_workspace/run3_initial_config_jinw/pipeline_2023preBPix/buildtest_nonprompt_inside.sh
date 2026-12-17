#!/usr/bin/env bash
# Build test of config_nonprompt_2023_preBPix.py (construct + load) for INPUT=$1, SKIMDIAG=$2
source /usr/local/etc/profile.d/conda.sh; conda activate /work/users/vsloken-fnal/envs/my-env
export PYTHONPATH=/work/users/vsloken-fnal/latest_poco/PocketCoffea LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
cd /work/users/vsloken-fnal/semilep_vbs_base/Pocket/temporary_workspace/run3_initial_config_jinw
NONPROMPT_INPUT=$1 NONPROMPT_SKIMDIAG=$2 python - <<'PY'
import sys, os; sys.path.insert(0, ".")
import config_nonprompt_2023_preBPix as m
cfg = m.cfg; cfg.load()
print(f"BUILD OK input={m.INPUT} diag={m.SKIM_DIAGNOSTIC} datasets={len(cfg.filesets)} categories={len(list(cfg.categories.keys()))}")
nf = {k: len(v['files']) for k, v in cfg.filesets.items()}
print("files:", sum(nf.values()), "| e.g.", {k[:28]: n for k, n in list(nf.items())[:4]})
print("first file of Muon0:", [v['files'][0] for k, v in cfg.filesets.items() if k.startswith('Muon0')][0][:90])
print("weights:", cfg.weights_config[next(s for s in m.SAMPLES if s not in m.DATA_SAMPLES)]["inclusive"])
print("lumi tot:", m.parameters.lumi.picobarns[m.YEAR].tot, "| e-SF coll:", m.parameters.lepton_scale_factors.electron_sf.collection, "| mu trig SF:", m.parameters.lepton_scale_factors.muon_sf.sf_name[m.YEAR].trigger)
PY
