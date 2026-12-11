#!/bin/bash
# run_run2_stats.sh -- impact plots + uncertainty breakdowns on the Run-2
# combination cards (cards_run2/), MC Asimov, reusing the pipeline's own
# helpers unchanged: run_impacts_one_cr.sh (2-arg form = its default
# "-t -1 --expectSignal 1") and python/uncertainty_breakdown.py (default
# --toys is the same Asimov).
#
# Run in tmux (sets up the CMSSW environment itself if combine is not already
# in PATH) -- the combined-card breakdown is ~20 likelihood scans x 61 points
# on a 48-channel workspace. For a first pass: --points=41 (contributions
# reproduce to ~2%, see uncertainty_breakdown.py's own notes).
#
# Breakdown targets run BREAKDOWN_JOBS at a time (default 5), the procedure
# imported from run_all.sh's run_breakdowns_parallel: safe because the targets
# are independent cards and every combine call inside uncertainty_breakdown.py
# runs with cwd=<that target's own outdir>, so jobs never share a working
# directory or an output file. Success is judged by per-target .ok marker
# files, NOT per-pid wait (the throttle's 'wait -n' reaps whichever job
# finishes first, after which 'wait $pid' errors and a successful target
# would be reported as failed). Wall time drops from the sum of the targets
# to the slowest one (the combined card).
#
#   ./run_run2_stats.sh                         # everything
#   ./run_run2_stats.sh --targets=combined      # just the combination
#   ./run_run2_stats.sh --breakdown-only --targets=combined --points=41
#   ./run_run2_stats.sh --impacts-only
#   ./run_run2_stats.sh --breakdown-only --breakdown-jobs=1   # old sequential
#   ./run_run2_stats.sh --tag=flat6           # a binning variant's cards
#   ./run_run2_stats.sh --crdata             # on the CR-data hybrid cards
#                                            # (run_run2_fits.sh steps 6-8)
set -e

VBSFIT_DIR="/eos/user/v/vslokenb/vbs_semilep/sensitivities/VBSfit"
CARDS="${VBSFIT_DIR}/cards_run2"
OUT="${VBSFIT_DIR}/plots_run2"
IMPACTS_SCRIPT="${VBSFIT_DIR}/run_impacts_one_cr.sh"
BREAKDOWN_SCRIPT="${VBSFIT_DIR}/python/uncertainty_breakdown.py"
MASS=125
LABEL="Run 2 combination, MC Asimov"

TARGETS="combined resolved_mu resolved_e boosted_mu boosted_e"
BREAKDOWN_EXTRA=""
BREAKDOWN_JOBS=5
# Strategy 0 is the run_run2_fits.sh speed-up, safe here because these are
# MC-Asimov grid scans (crossings from the deltaNLL curve, not HESSE).
FIT_STRATEGY=0
FIT_STRATEGY_SET=0
CRDATA=0
TAG=""
RUN_IMPACTS=1
RUN_BREAKDOWN=1
for arg in "$@"; do
    case "${arg}" in
        --impacts-only)       RUN_BREAKDOWN=0 ;;
        --breakdown-only)     RUN_IMPACTS=0 ;;
        --targets=*)          TARGETS="$(echo "${arg#*=}" | tr ',' ' ')" ;;
        --points=*)           BREAKDOWN_EXTRA="--points ${arg#*=}" ;;
        --breakdown-jobs=*)   BREAKDOWN_JOBS="${arg#*=}" ;;
        --fit-strategy=*)     FIT_STRATEGY="${arg#*=}"; FIT_STRATEGY_SET=1 ;;
        --crdata)             CRDATA=1 ;;
        --tag=*)              TAG="${arg#*=}" ;;
        *) echo "Unknown option: ${arg}"; exit 1 ;;
    esac
done
case "${BREAKDOWN_JOBS}" in
    ''|*[!0-9]*|0) echo "Bad --breakdown-jobs '${BREAKDOWN_JOBS}' (positive integer)"; exit 1 ;;
esac

# Dataset handling, explicit in both modes:
#   MC Asimov : impacts helper 2-arg form (its "-t -1 --expectSignal 1"
#               default), breakdown default --toys.
#   CR data   : the hybrid cards carry the dataset (CR = real data, SR =
#               pseudo-data at the CR-fit norms). The impacts helper gets
#               EMPTY 3rd/4th arguments (no --setParameters, no toys --
#               omitting them restores Asimov and discards the CR data) and
#               the breakdown gets --toys= (empty). Strategy 0 is NOT the
#               default here: it under-converges the CR-data minimum (the
#               run_all.sh 5c lesson); pass --fit-strategy=0 to force it.
case "${TAG}" in
    *[!A-Za-z0-9_-]*) echo "Bad --tag '${TAG}' (letters, digits, _ and - only)"; exit 1 ;;
esac
# --tag=<variant>: the run_run2_fits.sh --tag trees (cards_run2_<tag>/ ...).
SFX="${TAG:+_${TAG}}"
CARDS="${VBSFIT_DIR}/cards_run2${SFX}"
OUT="${VBSFIT_DIR}/plots_run2${SFX}"
IMPACT_DATA_ARGS=()
BREAKDOWN_DATA_ARGS=()
if [ "${CRDATA}" = "1" ]; then
    CARDS="${VBSFIT_DIR}/cards_run2_crdata_srasimov${SFX}"
    OUT="${VBSFIT_DIR}/plots_run2${SFX}/crdata_srasimov"
    LABEL="Run 2 combination, CR data + SR Asimov"
    IMPACT_DATA_ARGS=("" "")
    BREAKDOWN_DATA_ARGS=("--toys=")
    [ "${FIT_STRATEGY_SET}" = "1" ] || FIT_STRATEGY=""
fi
if [ -n "${FIT_STRATEGY}" ]; then
    BREAKDOWN_DATA_ARGS+=("--fit-strategy" "${FIT_STRATEGY}")
fi

cd "${VBSFIT_DIR}"

# The 48-channel Run-2 expression tree overflows the default 8MB stack:
# text2workspace segfaults (exit 139) right after the last autoMCStats block,
# and combine walks the same tree. Verified 2026-10-31: 8MB stack = segv,
# unlimited = clean 14.5MB workspace. Applies to every child process below.
ulimit -s unlimited 2>/dev/null || ulimit -s 65532 2>/dev/null || {
    echo "  [warn] could not raise the stack limit (ulimit -s);"
    echo "         text2workspace may segfault on the combined card."; }
if ! command -v combine >/dev/null 2>&1; then
    source /cvmfs/cms.cern.ch/cmsset_default.sh 2>/dev/null || true
    if [ -d "${VBSFIT_DIR}/CMSSW_14_1_0_pre4/src" ] && command -v scramv1 >/dev/null 2>&1; then
        cd "${VBSFIT_DIR}/CMSSW_14_1_0_pre4/src"
        eval $(scramv1 runtime -sh)
        cd "${VBSFIT_DIR}"
    fi
    command -v combine >/dev/null 2>&1 || {
        echo "ERROR: combine not in PATH and the CMSSW setup failed."
        exit 1; }
fi

# Same version guards run_all.sh uses, plus the year-tolerance check: with the
# old literal GROUPS, the Rate-params and lumi rows on year-suffixed
# nuisances freeze nothing and read as fake zeros/N-A.
grep -q "IMPACTS_TOY_OPTS_SUPPORTED" "${IMPACTS_SCRIPT}" || {
    echo "ERROR: ${IMPACTS_SCRIPT} is the old version that hardcodes the toy options."
    exit 1; }
grep -q "UNCERTAINTY_TOYS_SUPPORTED" "${BREAKDOWN_SCRIPT}" || {
    echo "ERROR: ${BREAKDOWN_SCRIPT} is the old version that hardcodes -t -1."
    exit 1; }
grep -q 'rgx{norm_top_resolved' "${BREAKDOWN_SCRIPT}" || {
    echo "ERROR: ${BREAKDOWN_SCRIPT} still carries the literal norm_* GROUPS --"
    echo "       apply the year-tolerant patch before running on these cards."
    exit 1; }
grep -q "FIT_STRATEGY_SUPPORTED" "${BREAKDOWN_SCRIPT}" || {
    echo "ERROR: ${BREAKDOWN_SCRIPT} predates the --fit-strategy speed-up --"
    echo "       sync the updated uncertainty_breakdown.py to python/ first."
    exit 1; }

# --- Preflight: every file the run needs, checked before any fit ------------
echo "Preflight:"
command -v text2workspace.py >/dev/null 2>&1 || {
    echo "ERROR: text2workspace.py not in PATH (CMSSW/combine env incomplete)."
    exit 1; }
python3 -m py_compile "${BREAKDOWN_SCRIPT}" || {
    echo "ERROR: ${BREAKDOWN_SCRIPT} does not compile -- truncated copy?"
    exit 1; }
PREFLIGHT_FAIL=0
for t in ${TARGETS}; do
    card="${CARDS}/${t}/datacard.txt"
    if [ ! -s "${card}" ]; then
        echo "  [missing] ${t}: ${card}"
        PREFLIGHT_FAIL=1
        continue
    fi
    # Every shapes file the card references, resolved relative to the card
    # dir. A card with zero shapes lines is a husk (empty combineCards merge)
    # and would segfault text2workspace.
    n_shapes=0
    n_missing=0
    for f in $(awk '$1 == "shapes" {print $4}' "${card}" | sort -u); do
        n_shapes=$((n_shapes + 1))
        case "${f}" in
            /*) p="${f}" ;;
            *)  p="${CARDS}/${t}/${f}" ;;
        esac
        if [ ! -s "${p}" ]; then
            echo "  [missing] ${t}: shapes file ${p}"
            n_missing=$((n_missing + 1))
        fi
    done
    if [ "${n_shapes}" = "0" ]; then
        echo "  [bad]  ${t}: ${card} has no shapes lines (husk card)"
        PREFLIGHT_FAIL=1
    elif [ "${n_missing}" = "0" ]; then
        echo "  [ok]   ${t}: card + ${n_shapes} shapes file(s)"
    else
        PREFLIGHT_FAIL=1
    fi
done
if [ "${PREFLIGHT_FAIL}" != "0" ]; then
    echo "ERROR: preflight failed -- fix the missing files above before running."
    exit 1
fi

echo "========================================"
echo "Run-2 statistics: impacts=${RUN_IMPACTS} breakdown=${RUN_BREAKDOWN}"
echo "  cards:   ${CARDS}"
echo "  targets: ${TARGETS}"
echo "  output:  ${OUT}/impacts_run2_<t>, ${OUT}/uncertainty_breakdown/<t>"
echo "========================================"

if [ "${RUN_IMPACTS}" = "1" ]; then
    for t in ${TARGETS}; do
        card="${CARDS}/${t}/datacard.txt"
        if [ ! -f "${card}" ]; then
            echo "  [skip] impacts ${t}: ${card} not found"
            continue
        fi
        echo ""
        echo "--- Impacts (${LABEL}): ${t} ---"
        bash "${IMPACTS_SCRIPT}" \
            "${card}" \
            "${OUT}/impacts_run2_${t}" \
            "${IMPACT_DATA_ARGS[@]}"
    done
fi

if [ "${RUN_IMPACTS}" = "1" ]; then
    # Summary pull plots from the impacts JSONs just written (no extra fit).
    # Non-fatal: a plotting failure must not cost the breakdown below.
    if [ -f "${VBSFIT_DIR}/python/plot_pulls_summary.py" ]; then
        echo ""
        echo "--- Summary pull plots: ${OUT}/pulls/ ---"
        python3 "${VBSFIT_DIR}/python/plot_pulls_summary.py" \
            --base "${OUT}" \
            --targets ${TARGETS} \
            --label "${LABEL}${TAG:+, ${TAG}}" \
            || echo "  [warn] pull plots failed (rerun: python3 python/plot_pulls_summary.py --base ${OUT})"
    fi
fi

if [ "${RUN_BREAKDOWN}" = "1" ]; then
    echo ""
    echo "--- Uncertainty breakdowns (${LABEL}), ${BREAKDOWN_JOBS} at a time ---"
    LAUNCHED=""
    for t in ${TARGETS}; do
        card="${CARDS}/${t}/datacard.txt"
        if [ ! -f "${card}" ]; then
            echo "  [skip] breakdown ${t}: ${card} not found"
            continue
        fi
        while [ "$(jobs -rp | wc -l)" -ge "${BREAKDOWN_JOBS}" ]; do
            wait -n || true   # frees a slot; success is judged by .ok files
        done
        outdir="${OUT}/uncertainty_breakdown/${t}"
        mkdir -p "${outdir}"
        rm -f "${outdir}/.breakdown.ok"
        echo "  launching breakdown ${t}  (log: ${outdir}/breakdown.log)"
        { python3 "${BREAKDOWN_SCRIPT}" \
              --datacard "${card}" \
              --outdir "${outdir}" \
              --mass ${MASS} \
              --label "${LABEL} (${t})" \
              --tag "run2_${t}" \
              "${BREAKDOWN_DATA_ARGS[@]}" \
              ${BREAKDOWN_EXTRA} \
              > "${outdir}/breakdown.log" 2>&1 \
          && touch "${outdir}/.breakdown.ok"; } &
        LAUNCHED="${LAUNCHED} ${t}"
    done
    wait || true
    for t in ${LAUNCHED}; do
        outdir="${OUT}/uncertainty_breakdown/${t}"
        if [ -f "${outdir}/.breakdown.ok" ]; then
            echo "  [done] breakdown ${t} -> ${outdir}/uncertainty_breakdown_run2_${t}.txt"
        else
            echo "  [FAIL] breakdown ${t} -- last 15 lines of ${outdir}/breakdown.log:"
            tail -15 "${outdir}/breakdown.log" | sed 's/^/    /'
        fi
    done
fi

echo ""
echo "Done. Outputs:"
for t in ${TARGETS}; do
    [ -d "${OUT}/impacts_run2_${t}" ] && echo "  ${OUT}/impacts_run2_${t}/" || true
    f="${OUT}/uncertainty_breakdown/${t}/uncertainty_breakdown_run2_${t}.txt"
    [ -f "${f}" ] && echo "  ${f}" || true
done
