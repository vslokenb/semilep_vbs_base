#!/usr/bin/env bash
# Build-test of config_semilep_evaluateMC_2023_preBPix.py inside the PocketCoffea container,
# with the DeepMET FileNotFoundError downgraded to a warning (so every OTHER config-level
# problem - imports, params merge, weight names, dataset subset - is surfaced now).
# The patched copy is written next to the original (localdir must be run3_initial_config_jinw)
# and removed afterwards. The original config is never modified.
source /usr/local/etc/profile.d/conda.sh
conda activate /work/users/vsloken-fnal/envs/my-env
export PYTHONPATH=/work/users/vsloken-fnal/latest_poco/PocketCoffea
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
J=/work/users/vsloken-fnal/semilep_vbs_base/Pocket/temporary_workspace/run3_initial_config_jinw
cd "$J"
T=_buildtest_config_2023_preBPix.py
sed 's/^        raise FileNotFoundError(f"DeepMET correction file missing/        print("BUILDTEST WARNING DeepMET correction file missing:", DEEPMET_CORRECTIONS[YEAR][_f]); continue; raise FileNotFoundError(f"DeepMET correction file missing/' \
    config_semilep_evaluateMC_2023_preBPix_blinded.py > "$T"
python - <<'PY'
import sys, traceback
sys.path.insert(0, ".")
try:
    import _buildtest_config_2023_preBPix as m
    cfg = m.cfg
    cfg.load()
    print("BUILDTEST CONFIG OK (constructed + load())")
    print("datasets:", len(cfg.filesets))
    for k in sorted(cfg.filesets): print("   ", k, len(cfg.filesets[k]["files"]), "files")
    print("categories:", list(cfg.categories.keys()))
    print("weights per sample (first MC):", {k: v for k, v in list(cfg.weights_config.items())[:1]})
    print("weights:", m.WEIGHTS)
    print("btag fixedWP applied:", m.APPLY_BTAG_FIXEDWP, m.BTAG_EFF_JSON)
    import pocket_coffea.lib.jets as j; print("pocket_coffea from", j.__file__)
except Exception:
    traceback.print_exc(); print("BUILDTEST CONFIG FAILED")
PY
rm -f "$T"
