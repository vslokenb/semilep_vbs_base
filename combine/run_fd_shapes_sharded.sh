#!/bin/bash
# run_fd_shapes_sharded.sh -- the production shape-saving FitDiagnostics with
# the covariance-toy band sampling spread over K parallel combine jobs.
#
# WHY: profiling the 2018 pipeline put the --numToysForShapes sampler at
# 42 s/toy on the combined card -- 2 x 200 toys = ~4.7h per shape-saving fit,
# while the fit itself takes ~4 minutes. The sampler is a single-threaded
# loop inside combine with no threading option, but the toys are independent
# draws from the same covariance: K jobs each redo the IDENTICAL fit with a
# different -s seed (the seed steers ONLY the toy sampler; the minimizer is
# deterministic and with -t -1 the Asimov dataset is seed-independent) and
# sample NTOYS/K toys each. merge_fd_shapes.py then pools the per-bin bands
# in toy-weighted quadrature and averages the sampled covariance matrices --
# statistically the single-run 200-toy band up to an O(1/M) small-sample term
# per shard (~2% at 8 x 25 toys, on a plotting-only quantity). Fit results,
# r, significances pass through from shard 0 verbatim; the merge aborts if
# any shard's fit differs.
#
# At 8 shards the combined-card wall time drops ~4.7h -> ~40min (fit + 2x25
# toys x 42s). Memory: 8 concurrent combine processes on one card -- a few
# GB each at most, nothing like the coffea loads; lower --shards on a loaded
# node.
#
# OUTPUT: <outdir>/fitDiagnostics<name>.root -- same name and layout as the
# unsharded step-5 / step-5e call, so plot_postfit.py, report_postfit_norms,
# extract_postfit_params.py and check_band_saved-style log greps downstream
# consume it unchanged. Shard files and logs stay in <outdir>/shards<name>/
# for inspection (delete the directory once happy with the merge).
#
# Usage (from VBSFIT_DIR; sources the same CMSSW as run_all.sh):
#   step-5 equivalent (MC Asimov, combined card):
#     ./run_fd_shapes_sharded.sh \
#         --card=cards_cr_2018/combined/datacard.txt \
#         --outdir=plots_cr_2018/fitdiagnostics \
#         --name=_simfit
#   step-5e equivalent (hybrid: the dataset comes from the card -- the
#   explicit EMPTY --toy-opts matters, omitting it restores the Asimov
#   default and discards the CR data, same trap as run_all's step 5e):
#     ./run_fd_shapes_sharded.sh \
#         --card=cards_crdata_srasimov_2018/combined/datacard.txt \
#         --outdir=plots_cr_2018/crdata_srasimov/fitdiagnostics \
#         --name=_hybrid --toy-opts=""
set -uo pipefail

VBSFIT_DIR="/eos/user/v/vslokenb/vbs_semilep/sensitivities/VBSfit"
MASS=125

# run_all.sh production fit settings, mirrored exactly.
FIT_STRATEGY=0
FD_RRANGE="--rMin -2 --rMax 2"

CARD=""
OUTDIR=""
NAME="_simfit"
NTOYS=200               # total toys pooled across shards (= FD_SHAPES_NTOYS)
SHARDS=8
SEED_BASE=123456        # shard i runs with -s $((SEED_BASE + i))
TOY_OPTS="-t -1 --expectSignal 1"
EXTRA_OPTS=""           # appended verbatim to every shard's combine call

for arg in "$@"; do
    case "${arg}" in
        --card=*)      CARD="${arg#*=}" ;;
        --outdir=*)    OUTDIR="${arg#*=}" ;;
        --name=*)      NAME="${arg#*=}" ;;
        --ntoys=*)     NTOYS="${arg#*=}" ;;
        --shards=*)    SHARDS="${arg#*=}" ;;
        --seed-base=*) SEED_BASE="${arg#*=}" ;;
        --toy-opts=*)  TOY_OPTS="${arg#*=}" ;;
        --extra=*)     EXTRA_OPTS="${arg#*=}" ;;
        *) echo "Unknown option: ${arg}"; exit 1 ;;
    esac
done

[ -n "${CARD}" ]   || { echo "ERROR: --card= is required"; exit 1; }
[ -n "${OUTDIR}" ] || { echo "ERROR: --outdir= is required"; exit 1; }
case "${NTOYS}" in  ''|*[!0-9]*|0) echo "Bad --ntoys '${NTOYS}'";  exit 1 ;; esac
case "${SHARDS}" in ''|*[!0-9]*|0) echo "Bad --shards '${SHARDS}'"; exit 1 ;; esac

# --- CMSSW setup (for combine + PyROOT), exactly as run_all.sh ---
source /cvmfs/cms.cern.ch/cmsset_default.sh 2>/dev/null || true
cd "${VBSFIT_DIR}/CMSSW_14_1_0_pre4/src" || { echo "ERROR: no CMSSW at ${VBSFIT_DIR}"; exit 1; }
eval $(scramv1 runtime -sh)
cd "${VBSFIT_DIR}"

# Relative paths are relative to VBSFIT_DIR, like everything in run_all.sh.
case "${CARD}"   in /*) ;; *) CARD="${VBSFIT_DIR}/${CARD}" ;; esac
case "${OUTDIR}" in /*) ;; *) OUTDIR="${VBSFIT_DIR}/${OUTDIR}" ;; esac
[ -f "${CARD}" ] || { echo "ERROR: card not found: ${CARD}"; exit 1; }
MERGE_PY="${VBSFIT_DIR}/python/merge_fd_shapes.py"
[ -f "${MERGE_PY}" ] || { echo "ERROR: ${MERGE_PY} not found -- copy merge_fd_shapes.py into python/ first."; exit 1; }

SHARD_BASE="${OUTDIR}/shards${NAME}"
mkdir -p "${SHARD_BASE}"
OUTFILE="${OUTDIR}/fitDiagnostics${NAME}.root"

echo "========================================"
echo "Sharded shape-saving FitDiagnostics"
echo "  Card:    ${CARD}"
echo "  Dataset: ${TOY_OPTS:-<from card>}"
echo "  Toys:    ${NTOYS} total over ${SHARDS} shards"
echo "  Output:  ${OUTFILE}"
echo "  Shards:  ${SHARD_BASE}/shard_<i>/"
echo "========================================"

# --- the model is built ONCE; every shard fits the same workspace ---------
if [ "${CARD##*.}" = "root" ]; then
    WS="${CARD}"
    echo "Using prebuilt workspace: ${WS}"
else
    WS="${SHARD_BASE}/workspace.root"
    echo "Building workspace (once, shared by all shards) ..."
    # run from the card's directory so relative shapes paths resolve exactly
    # as in production; only the output goes to the shard directory.
    rm -f "${WS}"
    ( cd "$(dirname "${CARD}")" && \
      text2workspace.py "$(basename "${CARD}")" -o "${WS}" -m ${MASS} ) \
        > "${SHARD_BASE}/text2workspace.log" 2>&1
    if [ ! -f "${WS}" ]; then
        echo "ERROR: text2workspace produced no workspace -- last 20 lines of"
        echo "       ${SHARD_BASE}/text2workspace.log:"
        tail -20 "${SHARD_BASE}/text2workspace.log" | sed 's/^/    /'
        exit 1
    fi
fi

# --- launch the shards; each in its own directory (combine writes its
# higgsCombine/robustHesse scratch into cwd) with its own seed and toy share.
# Success is judged by per-shard .ok marker files, NOT by per-pid wait (the
# same reason as everywhere else: 'wait -n' would reap the pids).
BASE_TOYS=$((NTOYS / SHARDS))
REM_TOYS=$((NTOYS % SHARDS))
LAUNCHED=""
for i in $(seq 0 $((SHARDS - 1))); do
    m=$((BASE_TOYS + (i < REM_TOYS ? 1 : 0)))
    [ "${m}" -gt 0 ] || continue   # more shards than toys: skip empty ones
    sdir="${SHARD_BASE}/shard_${i}"
    mkdir -p "${sdir}"
    rm -f "${sdir}/.shard.ok"
    echo "  launching shard ${i}: ${m} toys, seed $((SEED_BASE + i))"
    { ( cd "${sdir}" && \
        combine -M FitDiagnostics -d "${WS}" -m ${MASS} ${TOY_OPTS} \
            --saveShapes --saveWithUncertainties --numToysForShapes "${m}" \
            --cminDefaultMinimizerStrategy ${FIT_STRATEGY} \
            --robustHesse 1 --robustFit 1 ${FD_RRANGE} \
            -s $((SEED_BASE + i)) -n _shard ${EXTRA_OPTS} \
      ) > "${sdir}/shard.log" 2>&1 \
      && touch "${sdir}/.shard.ok"; } &
    LAUNCHED="${LAUNCHED} ${i}:${m}"
done
wait || true

# --- verify every shard before merging: a partial merge would silently
# change the pooled toy count, and a shard where combine dropped
# --saveWithUncertainties would dilute the band with zeros (same mid-log
# trap check_band_saved exists for in run_all.sh).
FAILED=""
MERGE_ARGS=""
for entry in ${LAUNCHED}; do
    i="${entry%%:*}"; m="${entry##*:}"
    sdir="${SHARD_BASE}/shard_${i}"
    fdfile="${sdir}/fitDiagnostics_shard.root"
    if [ ! -f "${sdir}/.shard.ok" ] || [ ! -f "${fdfile}" ]; then
        FAILED="${FAILED} ${i}"
        echo "  [FAIL] shard ${i} -- last 15 lines of ${sdir}/shard.log:"
        tail -15 "${sdir}/shard.log" | sed 's/^/    /'
    elif grep -q "saveWithUncertainties will be ignored" "${sdir}/shard.log"; then
        FAILED="${FAILED} ${i}"
        echo "  [FAIL] shard ${i}: combine dropped --saveWithUncertainties:"
        grep -m1 "saveWithUncertainties will be ignored" "${sdir}/shard.log" | sed 's/^/    /'
    else
        echo "  [done] shard ${i} (${m} toys)"
        MERGE_ARGS="${MERGE_ARGS} ${fdfile}:${m}"
    fi
done
if [ -n "${FAILED}" ]; then
    echo ""
    echo "ERROR: shard(s)${FAILED} failed -- refusing a partial merge."
    exit 1
fi

# --- pool the bands ---------------------------------------------------------
echo ""
echo "Merging shards ..."
if ! python3 "${MERGE_PY}" --out "${OUTFILE}" ${MERGE_ARGS}; then
    echo "ERROR: merge failed; shard files kept in ${SHARD_BASE}"
    exit 1
fi

echo ""
echo "Done: ${OUTFILE}"
echo "  (drop-in for the unsharded output; shard scratch kept in"
echo "   ${SHARD_BASE} -- delete it once the merged bands look right)"
