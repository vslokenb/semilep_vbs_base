#!/bin/bash
# quicklook_hybrid.sh -- one hybrid card (real CR data + SR pseudo-data), end to end:
#   convert -> blinding check (gate) -> fit (-t 0 --unblind) -> plots -> breakdown table
# Everything goes to ONE log file; the summary line is also printed at the end.
#
# Usage: ./quicklook_hybrid.sh [card] [name]
#        MODE=full ./quicklook_hybrid.sh ...     (+ r scan, Z, contour (asymmetric) impacts -- slow)
#   card defaults to the Run-2 hybrid combined card; name defaults to <parent dir>_<category>.
CARD=${1:-/eos/user/v/vslokenb/vbs_semilep/sensitivities/VBSfit/cards_run2_crdata_srasimov/combined/datacard.txt}
NAME=${2:-$(basename "$(dirname "$(dirname "$CARD")")")_$(basename "$(dirname "$CARD")")}
MODE=${MODE:-hesse}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

OUT="results/quicklook_${MODE}_${NAME}"
H5="hybrid_${NAME}.hdf5"
LOG="$OUT/quicklook.log"
mkdir -p "$OUT"
: > "$LOG"

say()  { echo "$*" | tee -a "$LOG"; }
step() { say ""; say "=== $1 [$(date +%H:%M:%S)] ==="; }
run()  {   # run a command, log everything, report failure without stopping the plots
    echo "\$ $*" >> "$LOG"
    "$@" >> "$LOG" 2>&1 || { say "    FAILED: $1 (see $LOG)"; return 1; }
}

say "quicklook: $CARD"
say "  name $NAME, mode $MODE, output $OUT"

if ! envcheck=$(python3 -c "import numpy, matplotlib, h5py, rabbit" 2>&1); then
    say "ERROR: rabbit python env is broken:"; echo "$envcheck" | tail -3 | tee -a "$LOG"
    say "  try: unset PYTHONPATH; source /eos/home-v/vslokenb/vbs_semilep/rabbit/env/bin/activate"
    exit 1
fi
[ -f "$CARD" ] || { say "ERROR: card not found: $CARD"; exit 1; }

step "card rates vs templates"
run python3 "$HERE/check_card_rates.py" "$CARD" && say "    rates match templates"

step "convert -> $H5"
if [ -f "$H5" ]; then
    say "    reusing existing $H5 (delete it to reconvert)"
else
    run rabbit_text2hdf5.py "$CARD" --outname "$H5" --rateParamKappa 2.718281828 || exit 1
fi

step "blinding check"
if ! run python3 "$HERE/check_hybrid_blinding.py" "$CARD" "$H5"; then
    say "    BLINDING CHECK FAILED -- not fitting:"
    grep -E '^\[FAIL\]|^RESULT' "$LOG" | sed 's/^/      /'
    exit 1
fi
grep -E 'recovered|^RESULT' "$LOG" | sed 's/^/    /'

step "fit (-t 0 --unblind, $MODE)"
FIT=(-t 0 --unblind --expectSignal r 1 --paramModel SharedMu --allowNegativeParam
     --binByBinStatMode lite --binByBinStatType normal-additive --doImpacts
     --saveHists --saveHistsPerProcess --computeHistErrors)
[ "$MODE" = full ] && FIT+=(--scan r --scanPoints 41 --scanRange 5 --contourScan --contourLevels 1)
run rabbit_fit.py "$H5" -o "$OUT" "${FIT[@]}" || exit 1
R="$OUT/fitresults.hdf5"

step "plots"
run rabbit_plot_pulls_and_impacts.py "$R" -o "$OUT"
run rabbit_plot_hists.py "$R" -m BaseMapping -o "$OUT" --legCols 1 --rrange 0.8 1.2 --extraTextLoc 0.05 0.82
if [ "$MODE" = full ]; then
    run rabbit_plot_pulls_and_impacts.py "$R" --asymImpacts --mode ungrouped -p asym -o "$OUT"
    run rabbit_plot_likelihood_scan.py "$R" --param r -o "$OUT"
fi

step "pulls and constraints"
run rabbit_print_pulls_and_constraints.py "$R"
[ "$MODE" = full ] && run rabbit_print_pulls_and_constraints.py "$R" --asym

step "uncertainty breakdown"
run python3 "$HERE/rabbit_uncertainty_breakdown.py" "$R" --result "" --label "$NAME" \
    --out "$OUT/uncertainty_breakdown.txt"

say ""
say "=== done [$(date +%H:%M:%S)] ==="
say "$(grep '^SUMMARY' "$LOG" | tail -1 | sed 's/^SUMMARY /    /')"
say "    log:   $LOG"
say "    table: $OUT/uncertainty_breakdown.txt"
say "    plots: $OUT/"
