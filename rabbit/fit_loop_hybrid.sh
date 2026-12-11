#!/bin/bash
# fit_loop.sh for HYBRID card sets (real CR data + SR pseudo-data), fitted with -t 0
# (the dataset stored in the card -- NOT Asimov, which would overwrite the CR data).
#
# Every fit is gated by check_hybrid_blinding.py: the SR pseudo-data must be an exact
# MC combination and the tensor must carry exactly the hybrid card's data. A failing
# check SKIPS the fit. Tensors are converted on first use from the hybrid card
# (rateParams as lnN with kappa = e, so theta = ln(norm)) into hybrid_<set>_<cat>.hdf5.
#
# MODE=hesse : Hessian-only fit + traditional (symmetric) impacts -- fast
# MODE=full  : + r likelihood scan (asymmetric interval, Z) + contour (asymmetric) impacts -- slow
# Usage: MODE=full ./fit_loop_hybrid.sh   (then the same MODE/TAG/CARDSETS for plot_loop_hybrid.sh)
#        CARDSETS="/path/a /path/b" ./fit_loop_hybrid.sh
TAG=getting_started   # change per study/config
MODE=${MODE:-hesse}
VBSFIT=/eos/user/v/vslokenb/vbs_semilep/sensitivities/VBSfit
CARDSETS=${CARDSETS:-"${VBSFIT}/cards_run2_crdata_srasimov_merged"}
CATS="combined resolved_e resolved_mu boosted_e boosted_mu"

# Fail fast on a broken python env (e.g. CMSSW/LCG PYTHONPATH leaking into the rabbit venv:
# numpy "relaunch your python interpreter" / "ImportError: initialization failed").
if ! envcheck=$(python3 -c "import numpy, matplotlib, h5py, rabbit" 2>&1); then
    echo "ERROR: rabbit python env is broken -- fix it before running this loop:"
    echo "$envcheck" | tail -3 | sed 's/^/    /'
    echo "  try: unset PYTHONPATH; source /eos/home-v/vslokenb/vbs_semilep/rabbit/env/bin/activate"
    exit 1
fi
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
BLINDCHECK="$HERE/check_hybrid_blinding.py"

# --unblind: rabbit BLINDS the POIs of every fit to data (-t 0) by adding a hidden random
# offset to r -- without it every category returns the same shifted r (seen: r ~ -4.3).
# Safe here ONLY because each fit is gated by check_hybrid_blinding.py (SR = pseudo-data).
COMMON=(-t 0 --unblind --expectSignal r 1 --paramModel SharedMu --allowNegativeParam
        --binByBinStatMode lite --binByBinStatType normal-additive
        --doImpacts
        --saveHists --saveHistsPerProcess --computeHistErrors)

case "$MODE" in
    hesse) EXTRA=() ;;
    full)  EXTRA=(--scan r --scanPoints 41 --scanRange 5 --contourScan --contourLevels 1) ;;
           # scanRange in Hessian sigmas: must exceed 1/sigma(r) for the scan to reach r = 0 (Z);
           # Run-2 combined has sigma ~0.24 -> needs > 4.2
    *) echo "unknown MODE=$MODE (hesse|full)"; exit 1 ;;
esac

for set in ${CARDSETS}; do
    s=$(basename "$set")
    for i in ${CATS}; do
        card="$set/$i/datacard.txt"
        h5="hybrid_${s}_${i}.hdf5"
        outdir="results/hybrid_${TAG}_${MODE}_${s}_${i}"
        [ -f "$card" ] || { echo "skip: $card not found"; continue; }
        mkdir -p "$outdir"

        if [ ! -f "$h5" ]; then
            echo "=== converting $card -> $h5 ==="
            rabbit_text2hdf5.py "$card" --outname "$h5" --rateParamKappa 2.718281828 \
                > "$outdir/convert.log" 2>&1 \
                || { echo "    conversion FAILED ($outdir/convert.log):"; tail -3 "$outdir/convert.log" | sed 's/^/      /'; continue; }
        fi

        echo "=== [$MODE] blinding check $h5 ==="
        if ! python3 "$BLINDCHECK" "$card" "$h5" > "$outdir/blinding_check.log" 2>&1; then
            echo "    BLINDING CHECK FAILED -- fit skipped (see $outdir/blinding_check.log):"
            grep -E '^\[FAIL\]|^RESULT|^ERROR' "$outdir/blinding_check.log" | sed 's/^/      /'
            continue
        fi
        grep -E 'recovered|^RESULT' "$outdir/blinding_check.log" | sed 's/^/    /'

        echo "=== [$MODE] fitting $h5 -> $outdir ==="
        if rabbit_fit.py "$h5" -o "$outdir" "${COMMON[@]}" "${EXTRA[@]}" > "$outdir/fit.log" 2>&1; then
            echo "    ok"
        else
            echo "    FAILED (see $outdir/fit.log): $(tail -1 "$outdir/fit.log")"
        fi
    done
done
