#!/bin/bash
# plot_loop.sh for the HYBRID fits made by fit_loop_hybrid.sh (same TAG, MODE, CARDSETS).
# The fits are -t 0 (data) fits, so every reader uses the DATA result (no --result asimov).
# Only fit directories whose blinding check passed are plotted.
#   MODE=hesse : pulls, traditional impacts, pre/postfit hists, uncertainty breakdown
#   MODE=full  : + asymmetric (contour) impacts, likelihood scan, scan interval and Z
# Usage: MODE=full ./plot_loop_hybrid.sh
TAG=getting_started
MODE=${MODE:-hesse}
VBSFIT=/eos/user/v/vslokenb/vbs_semilep/sensitivities/VBSfit
CARDSETS=${CARDSETS:-"${VBSFIT}/cards_run2_crdata_srasimov_merged"}   # must match fit_loop_hybrid.sh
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
BREAKDOWN="$HERE/rabbit_uncertainty_breakdown.py"

mkdir -p results
for set in ${CARDSETS}; do
    s=$(basename "$set")
    SUMMARY="results/hybrid_${TAG}_${MODE}_${s}_summary.txt"
    echo "# hybrid ${TAG} ${MODE} ${s} (CR data + SR pseudo-data, -t 0)  $(date)" > "$SUMMARY"

    for i in ${CATS}; do
        outdir="results/hybrid_${TAG}_${MODE}_${s}_${i}"
        fitres="$outdir/fitresults.hdf5"
        [ -f "$fitres" ] || { echo "skip: $fitres not found"; continue; }
        if ! grep -q '^RESULT: BLIND' "$outdir/blinding_check.log" 2>/dev/null; then
            echo "skip: $outdir has no passing blinding check -- not plotting"
            continue
        fi

        log="$outdir/plot.log"
        : > "$log"
        echo "=== [$MODE] plotting $fitres ==="
        run() { "$@" >> "$log" 2>&1 || echo "    FAILED: $1 $(tail -1 "$log")"; }

        run rabbit_plot_pulls_and_impacts.py "$fitres" -o "$outdir"

        if [ "$MODE" = full ]; then
            run rabbit_plot_pulls_and_impacts.py "$fitres" --asymImpacts \
                --mode ungrouped -p asym -o "$outdir"
            run rabbit_plot_likelihood_scan.py "$fitres" --param r -o "$outdir"
        fi

        run rabbit_plot_hists.py "$fitres" -m BaseMapping -o "$outdir" \
            --legCols 1 --rrange 0.8 1.2 --extraTextLoc 0.05 0.82

        if python3 "$BREAKDOWN" "$fitres" --result "" --label "hybrid ${s} ${i}" \
               --out "$outdir/uncertainty_breakdown.txt" >> "$log" 2>&1; then
            grep '^SUMMARY' "$log" | tail -1 | sed 's/^SUMMARY //' | tee -a "$SUMMARY"
        else
            echo "    FAILED: breakdown $(tail -1 "$log")"
        fi
    done
    echo "summary table: $SUMMARY"
done
