#!/bin/bash
# Plots + Combine-style tables for every fit made by fit_loop.sh (same TAG, MODE, CARDSETS).
#   MODE=hesse : pulls, traditional impacts (ungrouped + grouped stat/binByBinStat),
#                pre/postfit hists, uncertainty breakdown table (Hessian)
#   MODE=full  : + asymmetric (contour) impacts, likelihood scan of r,
#                scan interval and Z in the breakdown table
# Usage: MODE=full ./plot_loop.sh
TAG=getting_started
MODE=${MODE:-hesse}
VBSFIT=/eos/user/v/vslokenb/vbs_semilep/sensitivities/VBSfit
CARDSETS=${CARDSETS:-"${VBSFIT}/cards_run2_merged"}     # must match fit_loop.sh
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
    SUMMARY="results/${TAG}_${MODE}_${s}_summary.txt"
    echo "# ${TAG} ${MODE} ${s} (Asimov)  $(date)" > "$SUMMARY"

    for i in ${CATS}; do
        outdir="results/${TAG}_${MODE}_${s}_${i}"
        fitres="$outdir/fitresults.hdf5"
        [ -f "$fitres" ] || { echo "skip: $fitres not found"; continue; }

        log="$outdir/plot.log"
        : > "$log"
        echo "=== [$MODE] plotting $fitres ==="
        run() { "$@" >> "$log" 2>&1 || echo "    FAILED: $1 $(tail -1 "$log")"; }

        # pulls + traditional (Hessian) impacts; grouped plot shows stat / binByBinStat
        run rabbit_plot_pulls_and_impacts.py "$fitres" --result asimov -o "$outdir"

        if [ "$MODE" = full ]; then
            # likelihood-based asymmetric impacts (contour scans have no groups -> ungrouped)
            run rabbit_plot_pulls_and_impacts.py "$fitres" --result asimov --asymImpacts \
                --mode ungrouped -p asym -o "$outdir"
            run rabbit_plot_likelihood_scan.py "$fitres" --result asimov --param r -o "$outdir"
        fi

        run rabbit_plot_hists.py "$fitres" -m BaseMapping -o "$outdir" \
            --legCols 1 --rrange 0.8 1.2 --extraTextLoc 0.05 0.82

        # uncertainty breakdown table (Combine's groups) + one summary line per fit
        if python3 "$BREAKDOWN" "$fitres" --result asimov --label "${s} ${i}" \
               --out "$outdir/uncertainty_breakdown.txt" >> "$log" 2>&1; then
            grep '^SUMMARY' "$log" | tail -1 | sed 's/^SUMMARY //' | tee -a "$SUMMARY"
        else
            echo "    FAILED: breakdown $(tail -1 "$log")"
        fi
    done
    echo "summary table: $SUMMARY"
done
