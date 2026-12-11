#!/bin/bash
# rabbit_xsec_breakdown.sh -- rabbit equivalent of the Combine workflow's
# run_xsec_breakdown.sh: uncertainty breakdown tables for the signal strength,
# the inclusive cross section and the fiducial cross section of a card set.
#
#   ./rabbit_xsec_breakdown.sh <cards_dir> [options]
#   ./rabbit_xsec_breakdown.sh cards_run2_crdata_srasimov_flat_r12_b10_merged \
#         --sigma-incl-pred=<fb> --sigma-fid-pred=<fb>               # fast (Hessian)
#   ./rabbit_xsec_breakdown.sh ... --mode=full --jobs=6               # likelihood scans
#
# Per target (default: combined):
#   1. fiducial card: reuses <cards_dir>_fid_<signal-theory>/<target>/ from the
#      Combine flow when it is there and newer than the input card; otherwise
#      builds it with VBSfit/python/make_fiducial_cards.py into this run's own
#      area (input cards are only read).
#   2. both cards -> rabbit tensors (rateParams as lnN with kappa = e).
#   3. hybrid sets (name contains "crdata"): check_hybrid_blinding.py on both;
#      a failure stops the target. Fitted with -t 0 --unblind; other sets with -t -1.
#   4. nominal fit of both cards (impacts + scan of r), in parallel.
#   5. breakdown of both, with the signal theory nuisances as their own row
#      (lists from make_fiducial_cards.py):
#        --mode=fast  rabbit_uncertainty_breakdown.py (Hessian, seconds, symmetric)
#        --mode=full  rabbit_breakdown_full.py (one frozen scan per row, asymmetric)
#   6. rabbit_make_xsec_tables.py -> xsec_tables.txt (signal strength, inclusive
#      and fiducial cross section; signal theory split into shape / normalisation).
#
# Output: results/xsec_breakdown/<cards_dir>/<target>/{mu,fid}/uncertainty_breakdown_<mode>.{txt,json},
#         .../<target>/xsec_tables_<mode>.txt, and xsec_breakdown_<mode>.log (everything).
#
# Options
#   --targets="a b"       default: combined
#   --mode=fast|full      default: fast
#   --sigma-incl-pred=FB  inclusive signal cross section the MC is normalised to
#   --sigma-fid-pred=FB   predicted fiducial cross section (or sigma_fid_fb in --gen-yields)
#   --lumi=FB-1           default 138
#   --signal-theory=MODE  shape (default) | gen   (make_fiducial_cards.py)
#   --gen-yields=FILE     for --signal-theory=gen
#   --jobs=N              parallel scans in --mode=full (default 4)
#   --points=N            scan points per frozen fit in --mode=full (default 31)
#   --rebuild             rebuild the fiducial card and the tensors
#   --tables-only         only step 6, from existing breakdown outputs
set -uo pipefail

VBSFIT_DIR="/eos/user/v/vslokenb/vbs_semilep/sensitivities/VBSfit"
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
TARGETS="combined"; MODE="fast"; ST="shape"; GEN_YIELDS=""
SIGMA_INCL=""; SIGMA_FID=""; LUMI=138; JOBS=4; POINTS=31
REBUILD=0; TABLES_ONLY=0
POS=()
for arg in "$@"; do
    case "${arg}" in
        --targets=*)         TARGETS="${arg#*=}" ;;
        --mode=*)            MODE="${arg#*=}" ;;
        --sigma-incl-pred=*) SIGMA_INCL="${arg#*=}" ;;
        --sigma-fid-pred=*)  SIGMA_FID="${arg#*=}" ;;
        --lumi=*)            LUMI="${arg#*=}" ;;
        --signal-theory=*)   ST="${arg#*=}" ;;
        --gen-yields=*)      GEN_YIELDS="${arg#*=}" ;;
        --jobs=*)            JOBS="${arg#*=}" ;;
        --points=*)          POINTS="${arg#*=}" ;;
        --rebuild)           REBUILD=1 ;;
        --tables-only)       TABLES_ONLY=1 ;;
        --*) echo "Unknown option: ${arg}"; exit 1 ;;
        *)   POS+=("${arg}") ;;
    esac
done
[ ${#POS[@]} -eq 1 ] || { echo "usage: $0 <cards_dir> [--mode=fast|full] [--targets=\"...\"] [--sigma-incl-pred=FB] [--sigma-fid-pred=FB] ..."; exit 1; }
case "${MODE}" in fast|full) ;; *) echo "ERROR: --mode must be fast or full"; exit 1 ;; esac
case "${ST}" in shape|gen) ;; *) echo "ERROR: --signal-theory must be shape or gen"; exit 1 ;; esac

abspath() { case "$1" in /*) echo "$1" ;; *) echo "${VBSFIT_DIR}/$1" ;; esac; }
CARDS="$(abspath "${POS[0]%/}")"
[ -d "${CARDS}" ] || { echo "ERROR: no such card directory: ${CARDS}"; exit 1; }
[ -z "${GEN_YIELDS}" ] || GEN_YIELDS="$(abspath "${GEN_YIELDS}")"
if [ "${ST}" = "gen" ] && [ ! -s "${GEN_YIELDS}" ]; then echo "ERROR: --signal-theory=gen needs --gen-yields"; exit 1; fi
if [ -z "${SIGMA_FID}" ] && [ -s "${GEN_YIELDS}" ]; then
    SIGMA_FID=$(awk '/^sigma_fid_fb:/ {print $2; exit}' "${GEN_YIELDS}" || true)
fi
base="$(basename "${CARDS}")"
case "${base}" in
    *crdata*) HYBRID=1; DATA=(-t 0 --unblind); RESULT=""; DLABEL="CR data + SR pseudo-data" ;;
    *)        HYBRID=0; DATA=(-t -1);          RESULT="asimov"; DLABEL="MC Asimov" ;;
esac
FIT=("${DATA[@]}" --expectSignal r 1 --paramModel SharedMu --allowNegativeParam
     --binByBinStatMode lite --binByBinStatType normal-additive)
FIT_STR="${FIT[*]}"
ROOT_OUT="results/xsec_breakdown/${base}"
mkdir -p "${ROOT_OUT}"
LOG="${ROOT_OUT}/xsec_breakdown_${MODE}.log"
: > "${LOG}"
say() { echo "$*" | tee -a "${LOG}"; }
run() { echo "\$ $*" >> "${LOG}"; "$@" >> "${LOG}" 2>&1; }

if ! envcheck=$(python3 -c "import numpy, matplotlib, h5py, uproot, yaml, rabbit" 2>&1); then
    say "ERROR: rabbit python env is broken (needs numpy matplotlib h5py uproot yaml rabbit):"
    echo "${envcheck}" | tail -3 | tee -a "${LOG}"
    say "  try: unset PYTHONPATH; source /eos/home-v/vslokenb/vbs_semilep/rabbit/env/bin/activate"
    exit 1
fi
for f in rabbit_uncertainty_breakdown.py rabbit_breakdown_full.py rabbit_make_xsec_tables.py check_hybrid_blinding.py; do
    [ -f "${HERE}/${f}" ] || { say "ERROR: ${f} not next to this script"; exit 1; }
done

say "========================================"
say "rabbit cross section uncertainty breakdowns (${DLABEL}, mode ${MODE})"
say "  Cards:   ${CARDS}"
say "  Targets: ${TARGETS}    signal theory: ${ST}"
say "  sigma_incl(pred): ${SIGMA_INCL:-not given}   sigma_fid(pred): ${SIGMA_FID:-not given}   L = ${LUMI} fb^-1"
say "  Output:  ${ROOT_OUT}/<target>/    log: ${LOG}"
say "========================================"

FAILED=""
for T in ${TARGETS}; do
    SRC="${CARDS}/${T}/datacard.txt"
    OUT="${ROOT_OUT}/${T}"
    mkdir -p "${OUT}/mu" "${OUT}/fid" "${OUT}/tensors"
    say ""; say "=== ${T} [$(date +%H:%M:%S)] ==="
    [ -s "${SRC}" ] || { say "ERROR: no datacard at ${SRC}"; FAILED="${FAILED} ${T}"; continue; }

    # ---- 1. fiducial card ---------------------------------------------------
    SHARED_FID="${CARDS}_fid_${ST}/${T}"
    LOCAL_FID="${OUT}/fidcard_${ST}"
    fid_ok() { [ -s "$1/datacard.txt" ] && [ -s "$1/signal_theory_nuisances.txt" ] \
               && [ -s "$1/signal_theory_nuisances_input.txt" ] && [ "$1/datacard.txt" -nt "${SRC}" ]; }
    if [ "${REBUILD}" != "1" ] && fid_ok "${SHARED_FID}"; then
        FIDDIR="${SHARED_FID}"; say "  fiducial card: reusing ${FIDDIR}"
    elif [ "${REBUILD}" != "1" ] && fid_ok "${LOCAL_FID}"; then
        FIDDIR="${LOCAL_FID}"; say "  fiducial card: reusing ${FIDDIR}"
    else
        FIDDIR="${LOCAL_FID}"; mkdir -p "${FIDDIR}"
        say "  fiducial card: building in ${FIDDIR}"
        if ! run python3 "${VBSFIT_DIR}/python/make_fiducial_cards.py" --card "${SRC}" \
                --outdir "${FIDDIR}" --signal-theory "${ST}" ${GEN_YIELDS:+--gen-yields "${GEN_YIELDS}"}; then
            say "  ERROR: make_fiducial_cards.py failed (see ${LOG})"; FAILED="${FAILED} ${T}"; continue
        fi
    fi
    FIDCARD="${FIDDIR}/datacard.txt"

    if [ "${TABLES_ONLY}" != "1" ]; then
        # ---- 2.-4. tensors, blinding, nominal fits ---------------------------
        prep() {   # $1 = mu|fid, $2 = card
            local w="$1" card="$2" h5="${OUT}/tensors/$1.hdf5"
            if [ "${REBUILD}" = "1" ] || [ ! -s "${h5}" ] || [ "${card}" -nt "${h5}" ]; then
                run rabbit_text2hdf5.py "${card}" --outname "${h5}" --rateParamKappa 2.718281828 \
                    || { say "  [${w}] conversion FAILED (see ${LOG})"; return 1; }
            fi
            if [ "${HYBRID}" = "1" ]; then
                if ! python3 "${HERE}/check_hybrid_blinding.py" "${card}" "${h5}" > "${OUT}/${w}/blinding_check.log" 2>&1; then
                    say "  [${w}] BLINDING CHECK FAILED -- not fitting:"
                    grep -E '^\[FAIL\]|^RESULT' "${OUT}/${w}/blinding_check.log" | sed 's/^/      /' | tee -a "${LOG}"
                    return 1
                fi
                say "  [${w}] $(grep '^RESULT' "${OUT}/${w}/blinding_check.log")"
            fi
            local od="${OUT}/${w}/fit"
            if [ "${REBUILD}" = "1" ] || [ ! -s "${od}/fitresults.hdf5" ] || [ "${h5}" -nt "${od}/fitresults.hdf5" ]; then
                mkdir -p "${od}"
                rabbit_fit.py "${h5}" -o "${od}" "${FIT[@]}" --doImpacts \
                    --scan r --scanPoints 41 --scanRange 5 > "${od}/fit.log" 2>&1 \
                    || { say "  [${w}] nominal fit FAILED: $(tail -1 "${od}/fit.log")"; return 1; }
            fi
            say "  [${w}] nominal fit ok"
        }
        prep mu "${SRC}" & p1=$!
        prep fid "${FIDCARD}" & p2=$!
        wait ${p1}; r1=$?; wait ${p2}; r2=$?
        [ ${r1} = 0 ] && [ ${r2} = 0 ] || { FAILED="${FAILED} ${T}"; continue; }

        # ---- 5. breakdowns ----------------------------------------------------
        for w in mu fid; do
            if [ "${w}" = mu ]; then SIG="${FIDDIR}/signal_theory_nuisances_input.txt"; CARD="${SRC}"
            else SIG="${FIDDIR}/signal_theory_nuisances.txt"; CARD="${FIDCARD}"; fi
            say "  [${w}] ${MODE} breakdown ..."
            if [ "${MODE}" = fast ]; then
                run python3 "${HERE}/rabbit_uncertainty_breakdown.py" "${OUT}/${w}/fit/fitresults.hdf5" \
                    --result "${RESULT}" --signal-nuisances "${SIG}" --datacard "${CARD}" \
                    --label "${T} ${w}" --out "${OUT}/${w}/uncertainty_breakdown_fast.txt"
            else
                run python3 "${HERE}/rabbit_breakdown_full.py" --tensor "${OUT}/tensors/${w}.hdf5" \
                    --nominal "${OUT}/${w}/fit/fitresults.hdf5" --result "${RESULT}" \
                    --fit-args "${FIT_STR}" --outdir "${OUT}/${w}/full" --jobs "${JOBS}" \
                    --points "${POINTS}" --signal-nuisances "${SIG}" --datacard "${CARD}" \
                    --label "${T} ${w}" \
                && cp "${OUT}/${w}/full/uncertainty_breakdown.json" "${OUT}/${w}/uncertainty_breakdown_full.json" \
                && cp "${OUT}/${w}/full/uncertainty_breakdown.txt" "${OUT}/${w}/uncertainty_breakdown_full.txt"
            fi || { say "  [${w}] breakdown FAILED (see ${LOG})"; FAILED="${FAILED} ${T}"; continue 2; }
            say "    $(grep '^SUMMARY' "${LOG}" | tail -1 | sed 's/^SUMMARY //')"
        done
    fi

    # ---- 6. tables -------------------------------------------------------------
    for w in mu fid; do
        [ -s "${OUT}/${w}/uncertainty_breakdown_${MODE}.json" ] || { say "  ERROR: ${OUT}/${w}/uncertainty_breakdown_${MODE}.json missing"; FAILED="${FAILED} ${T}"; continue 2; }
    done
    TAB="${OUT}/xsec_tables_${MODE}.txt"
    if run python3 "${HERE}/rabbit_make_xsec_tables.py" \
            --mu-json "${OUT}/mu/uncertainty_breakdown_${MODE}.json" \
            --fid-json "${OUT}/fid/uncertainty_breakdown_${MODE}.json" \
            --card "${SRC}" --lumi "${LUMI}" \
            ${SIGMA_INCL:+--sigma-incl-pred "${SIGMA_INCL}"} \
            ${SIGMA_FID:+--sigma-fid-pred "${SIGMA_FID}"} --out "${TAB}"; then
        say "  tables: ${TAB}"
    else
        say "  ERROR: table step failed (see ${LOG})"; FAILED="${FAILED} ${T}"
    fi
done

say ""
[ -z "${FAILED}" ] || { say "FAILED targets:${FAILED}"; exit 1; }
say "Done [$(date +%H:%M:%S)]. Tables: ${ROOT_OUT}/<target>/xsec_tables_${MODE}.txt"
