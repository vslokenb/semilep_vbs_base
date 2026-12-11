#!/bin/bash
# Asimov (-t -1) fits of NOMINAL card sets.
# NOMINAL cards carry REAL data in the SRs: they are only ever fitted with -t -1 here
# (Asimov replaces every bin). Hybrid sets belong in fit_loop_hybrid.sh.
#
# CARDSETS: directories holding <category>/datacard.txt. Tensors are converted on first
# use (rateParams as lnN with kappa = e, so theta = ln(norm)) into <set>_<cat>.hdf5.
#
# MODE=hesse : Hessian-only fit + traditional (symmetric) impacts -- fast, for relative comparisons
# MODE=full  : + r likelihood scan (asymmetric interval, Z) + per-nuisance contour scans (asymmetric impacts) -- slow
# Usage: MODE=full ./fit_loop.sh          (then the same MODE/TAG/CARDSETS for plot_loop.sh)
#        CARDSETS="/path/a /path/b" ./fit_loop.sh
TAG=getting_started   # change per study/config
MODE=${MODE:-hesse}
VBSFIT=/eos/user/v/vslokenb/vbs_semilep/sensitivities/VBSfit
CARDSETS=${CARDSETS:-"${VBSFIT}/cards_run2_merged"}
CATS="combined resolved_e resolved_mu boosted_e boosted_mu"

# Fail fast on a broken python env (e.g. CMSSW/LCG PYTHONPATH leaking into the rabbit venv:
# numpy "relaunch your python interpreter" / "ImportError: initialization failed").
if ! envcheck=$(python3 -c "import numpy, matplotlib, h5py, rabbit" 2>&1); then
    echo "ERROR: rabbit python env is broken -- fix it before running this loop:"
    echo "$envcheck" | tail -3 | sed 's/^/    /'
    echo "  try: unset PYTHONPATH; source /eos/home-v/vslokenb/vbs_semilep/rabbit/env/bin/activate"
    exit 1
fi

COMMON=(-t -1 --expectSignal r 1 --paramModel SharedMu --allowNegativeParam
        --binByBinStatMode lite --binByBinStatType normal-additive
        --doImpacts
        --saveHists --saveHistsPerProcess --computeHistErrors)

case "$MODE" in
    hesse) EXTRA=() ;;
    full)  EXTRA=(--scan r --scanPoints 41 --scanRange 5 --contourScan --contourLevels 1) ;;
           # scanRange in Hessian sigmas: must exceed 1/sigma(r) for the scan to reach r = 0 (Z)
    *) echo "unknown MODE=$MODE (hesse|full)"; exit 1 ;;
esac

for set in ${CARDSETS}; do
    s=$(basename "$set")
    case "$s" in *crdata_srasimov*)
        echo "[warn] $s is a HYBRID set: -t -1 discards its CR data -- use fit_loop_hybrid.sh" ;;
    esac
    for i in ${CATS}; do
        card="$set/$i/datacard.txt"
        h5="${s}_${i}.hdf5"
        outdir="results/${TAG}_${MODE}_${s}_${i}"
        [ -f "$card" ] || { echo "skip: $card not found"; continue; }
        mkdir -p "$outdir"

        if [ ! -f "$h5" ]; then
            echo "=== converting $card -> $h5 ==="
            rabbit_text2hdf5.py "$card" --outname "$h5" --rateParamKappa 2.718281828 \
                > "$outdir/convert.log" 2>&1 \
                || { echo "    conversion FAILED ($outdir/convert.log):"; tail -3 "$outdir/convert.log" | sed 's/^/      /'; continue; }
        fi

        echo "=== [$MODE] fitting $h5 -> $outdir ==="
        if rabbit_fit.py "$h5" -o "$outdir" "${COMMON[@]}" "${EXTRA[@]}" > "$outdir/fit.log" 2>&1; then
            echo "    ok"
        else
            echo "    FAILED (see $outdir/fit.log): $(tail -1 "$outdir/fit.log")"
        fi
    done
done
