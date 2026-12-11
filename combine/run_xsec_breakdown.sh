#!/bin/bash
# run_xsec_breakdown.sh -- uncertainty breakdown tables for the signal
# strength, the inclusive cross section and the fiducial cross section, on an
# existing (year-merged) card set.
#
#   ./run_xsec_breakdown.sh <cards_dir> [options]
#   ./run_xsec_breakdown.sh cards_run2_crdata_srasimov_flat_r20_b12_merged \
#         --sigma-incl-pred=<fb> --sigma-fid-pred=<fb>
#
# Per target (default: combined):
#   1. fiducial card  <cards_dir>_fid_<mode>/<target>/  via
#      python/make_fiducial_cards.py (reused when newer than the input card;
#      --rebuild forces). Input cards are only read.
#   2. python/uncertainty_breakdown.py on BOTH cards, in parallel:
#        standard card  -> signal strength (and inclusive cross section)
#        fiducial card  -> fiducial cross section
#      each with the signal theory nuisances reported as their own row.
#   3. python/make_xsec_tables.py -> three tables in
#        <plots>/xsec_breakdown/<target>/xsec_tables.txt
#      with signal theory split into shape and normalisation and the norm_*
#      parameters shown as the CR-statistics part of the data statistical row.
#
# <plots>: cards_run2_crdata_srasimov_<tag> -> plots_run2_<tag>/crdata_srasimov,
#          cards_run2_<tag> -> plots_run2_<tag>.
#
# Dataset: a directory name containing "crdata" is fitted with the card's own
# dataset (CR data + SR pseudo-data); anything else with MC Asimov.
#
# Options
#   --targets="a b"         default: combined
#   --sigma-incl-pred=FB    inclusive signal cross section the MC is
#                           normalised to (table 2 in fb; needed for N=L*sigma*eps)
#   --sigma-fid-pred=FB     predicted fiducial cross section (table 3 in fb);
#                           taken from sigma_fid_fb in --gen-yields if given
#   --acceptance-unc=REL    relative uncertainty of the gen-level fiducial
#                           acceptance (0.10, or DOWN,UP as 0.08,0.12): added
#                           to table 3 as the uncertainty of the prediction
#                           and in a "TOTAL incl. acceptance" row. Without it,
#                           taken from the variations in --gen-yields if given.
#   --lumi=FB-1             default 138
#   --signal-theory=MODE    shape (default) | gen   (see make_fiducial_cards.py)
#   --gen-yields=FILE       for --signal-theory=gen
#   --points=N              grid points per likelihood scan (default 41)
#   --rmin=X --rmax=Y       scan range (default -1 / 3)
#   --rebuild               rebuild the fiducial card
#   --tables-only           only step 3, from existing breakdown outputs
set -uo pipefail

VBSFIT_DIR="/eos/user/v/vslokenb/vbs_semilep/sensitivities/VBSfit"
TARGETS="combined"
MODE="shape"
GEN_YIELDS=""
SIGMA_INCL=""
SIGMA_FID=""
LUMI=138
ACC_UNC=""
POINTS=41
RMIN=-1
RMAX=3
REBUILD=0
TABLES_ONLY=0

POS=()
for arg in "$@"; do
    case "${arg}" in
        --targets=*)         TARGETS="${arg#*=}" ;;
        --sigma-incl-pred=*) SIGMA_INCL="${arg#*=}" ;;
        --sigma-fid-pred=*)  SIGMA_FID="${arg#*=}" ;;
        --lumi=*)            LUMI="${arg#*=}" ;;
        --acceptance-unc=*)  ACC_UNC="${arg#*=}" ;;
        --signal-theory=*)   MODE="${arg#*=}" ;;
        --gen-yields=*)      GEN_YIELDS="${arg#*=}" ;;
        --points=*)          POINTS="${arg#*=}" ;;
        --rmin=*)            RMIN="${arg#*=}" ;;
        --rmax=*)            RMAX="${arg#*=}" ;;
        --rebuild)           REBUILD=1 ;;
        --tables-only)       TABLES_ONLY=1 ;;
        --*) echo "Unknown option: ${arg}"; exit 1 ;;
        *)   POS+=("${arg}") ;;
    esac
done
[ ${#POS[@]} -eq 1 ] || { echo "usage: $0 <cards_dir> [--targets=\"...\"] [--sigma-incl-pred=FB] [--sigma-fid-pred=FB] ..."; exit 1; }
case "${MODE}" in shape|gen) ;; *) echo "ERROR: --signal-theory must be shape or gen (drop leaves no signal theory row to split)"; exit 1 ;; esac

abspath() { case "$1" in /*) echo "$1" ;; *) echo "${VBSFIT_DIR}/$1" ;; esac; }
CARDS="$(abspath "${POS[0]%/}")"
[ -d "${CARDS}" ] || { echo "ERROR: no such card directory: ${CARDS}"; exit 1; }
[ -z "${GEN_YIELDS}" ] || GEN_YIELDS="$(abspath "${GEN_YIELDS}")"
if [ "${MODE}" = "gen" ] && [ ! -s "${GEN_YIELDS}" ]; then
    echo "ERROR: --signal-theory=gen needs --gen-yields=<yaml>"; exit 1
fi
if [ -z "${SIGMA_FID}" ] && [ -s "${GEN_YIELDS}" ]; then
    SIGMA_FID=$(awk '/^sigma_fid_fb:/ {print $2; exit}' "${GEN_YIELDS}" || true)
fi

base="$(basename "${CARDS}")"
case "${base}" in
    cards_run2_crdata_srasimov_*) PLOTS="${VBSFIT_DIR}/plots_run2_${base#cards_run2_crdata_srasimov_}/crdata_srasimov" ;;
    cards_run2_crdata_srasimov)   PLOTS="${VBSFIT_DIR}/plots_run2/crdata_srasimov" ;;
    *)                            PLOTS="${VBSFIT_DIR}/plots_${base#cards_}" ;;
esac
case "${base}" in
    *crdata*) DATA_ARGS=("--toys=");  DATA_LABEL="CR data + SR pseudo-data" ;;
    *)        DATA_ARGS=();           DATA_LABEL="MC Asimov" ;;
esac
FID="${CARDS}_fid_${MODE}"

ulimit -s unlimited 2>/dev/null || ulimit -s 65532 2>/dev/null || true
if ! command -v combine >/dev/null 2>&1; then
    source /cvmfs/cms.cern.ch/cmsset_default.sh 2>/dev/null || true
    cd "${VBSFIT_DIR}/CMSSW_14_1_0_pre4/src" || { echo "ERROR: no CMSSW under ${VBSFIT_DIR}"; exit 1; }
    eval $(scramv1 runtime -sh)
fi
command -v combine >/dev/null 2>&1 || { echo "ERROR: combine not in PATH"; exit 1; }
cd "${VBSFIT_DIR}"

for f in python/uncertainty_breakdown.py python/make_fiducial_cards.py python/make_xsec_tables.py; do
    [ -f "${f}" ] || { echo "ERROR: ${f} not found in ${VBSFIT_DIR}"; exit 1; }
done
grep -q "SIGNAL_NUISANCES_SUPPORTED" python/uncertainty_breakdown.py || {
    echo "ERROR: python/uncertainty_breakdown.py predates --signal-nuisances -- copy the new one."; exit 1; }

# A file just written through the EOS FUSE mount can be served truncated over
# xrootd, which is how text2workspace reads the shapes file.
wait_eos() {
    local f="$1" a b i
    for i in $(seq 1 60); do
        a=$(stat -c %s "${f}" 2>/dev/null || echo 0)
        b=$(python3 - "${f}" <<'PYEOF' 2>/dev/null
import sys
import ROOT
ROOT.gErrorIgnoreLevel = ROOT.kFatal
try:
    f = ROOT.TFile.Open(sys.argv[1])
    print(f.GetSize() if f and not f.IsZombie() else -1)
except OSError:
    print(-1)
PYEOF
        )
        [ -n "${b}" ] && [ "${a}" = "${b}" ] && return 0
        [ "${i}" = "1" ] && echo "    waiting for EOS to serve $(basename "${f}") ..."
        sleep 5
    done
    echo "ERROR: ${f} is not readable through ROOT after 5 minutes"; return 1
}

echo "========================================"
echo "Cross section uncertainty breakdowns (${DATA_LABEL})"
echo "  Standard cards: ${CARDS}"
echo "  Fiducial cards: ${FID}   (signal theory: ${MODE})"
echo "  Targets:        ${TARGETS}"
echo "  sigma_incl(pred): ${SIGMA_INCL:-not given}   sigma_fid(pred): ${SIGMA_FID:-not given}   L = ${LUMI} fb^-1"
echo "  Output:         ${PLOTS}/xsec_breakdown/<target>/"
echo "========================================"

FAILED=""
for T in ${TARGETS}; do
    SRC="${CARDS}/${T}/datacard.txt"
    DST="${FID}/${T}"
    OUT="${PLOTS}/xsec_breakdown/${T}"
    mkdir -p "${OUT}/mu" "${OUT}/fid"
    echo ""
    echo "=== ${T} ==="
    [ -s "${SRC}" ] || { echo "ERROR: no datacard at ${SRC}"; FAILED="${FAILED} ${T}"; continue; }

    if [ "${TABLES_ONLY}" != "1" ]; then
        # ---- 1. fiducial card ------------------------------------------
        if [ "${REBUILD}" != "1" ] && [ -s "${DST}/datacard.txt" ] \
                && [ -s "${DST}/signal_theory_nuisances_input.txt" ] \
                && [ "${DST}/datacard.txt" -nt "${SRC}" ]; then
            echo "--- reusing the fiducial card in ${DST} ---"
        else
            echo "--- building the fiducial card (${MODE}) ---"
            mkdir -p "${DST}"
            if ! python3 python/make_fiducial_cards.py --card "${SRC}" --outdir "${DST}" \
                    --signal-theory "${MODE}" ${GEN_YIELDS:+--gen-yields "${GEN_YIELDS}"} \
                    > "${OUT}/make_fiducial_cards.log" 2>&1; then
                echo "ERROR: make_fiducial_cards.py failed -- tail of ${OUT}/make_fiducial_cards.log:"
                tail -15 "${OUT}/make_fiducial_cards.log"; FAILED="${FAILED} ${T}"; continue
            fi
            grep -v '^\s*$' "${OUT}/make_fiducial_cards.log" | tail -20
            ok=1
            for f in "${DST}"/fid_shapes*.root; do
                [ -e "${f}" ] || continue
                wait_eos "${f}" || ok=0
            done
            [ "${ok}" = "1" ] || { FAILED="${FAILED} ${T}"; continue; }
        fi
        for f in signal_theory_nuisances_input.txt signal_theory_nuisances.txt; do
            [ -s "${DST}/${f}" ] || { echo "ERROR: ${DST}/${f} is missing or empty -- no signal theory nuisance to split."; FAILED="${FAILED} ${T}"; continue 2; }
        done

        # ---- 2. the two breakdowns, in parallel ------------------------
        echo "--- breakdowns (logs: ${OUT}/mu/breakdown.log, ${OUT}/fid/breakdown.log) ---"
        rm -f "${OUT}/mu/.ok" "${OUT}/fid/.ok"
        ( python3 python/uncertainty_breakdown.py --datacard "${SRC}" \
              --outdir "${OUT}/mu" "${DATA_ARGS[@]}" --points "${POINTS}" \
              --rmin "${RMIN}" --rmax "${RMAX}" \
              --signal-nuisances "${DST}/signal_theory_nuisances_input.txt" \
              --label "signal strength, ${DATA_LABEL}" \
              > "${OUT}/mu/breakdown.log" 2>&1 && touch "${OUT}/mu/.ok" ) &
        ( python3 python/uncertainty_breakdown.py --datacard "${DST}/datacard.txt" \
              --outdir "${OUT}/fid" "${DATA_ARGS[@]}" --points "${POINTS}" \
              --rmin "${RMIN}" --rmax "${RMAX}" \
              --signal-nuisances "${DST}/signal_theory_nuisances.txt" \
              --label "fiducial cross section, ${DATA_LABEL}" \
              > "${OUT}/fid/breakdown.log" 2>&1 && touch "${OUT}/fid/.ok" ) &
        wait
        bad=0
        for w in mu fid; do
            if [ ! -f "${OUT}/${w}/.ok" ]; then
                echo "ERROR: the ${w} breakdown failed -- tail of ${OUT}/${w}/breakdown.log:"
                tail -20 "${OUT}/${w}/breakdown.log"; bad=1
            fi
        done
        [ "${bad}" = "0" ] || { FAILED="${FAILED} ${T}"; continue; }
    fi

    # ---- 3. tables -----------------------------------------------------
    for w in mu fid; do
        [ -s "${OUT}/${w}/uncertainty_breakdown.json" ] || {
            echo "ERROR: ${OUT}/${w}/uncertainty_breakdown.json not found"; FAILED="${FAILED} ${T}"; continue 2; }
    done
    python3 python/make_xsec_tables.py \
        --mu-json "${OUT}/mu/uncertainty_breakdown.json" \
        --fid-json "${OUT}/fid/uncertainty_breakdown.json" \
        --card "${SRC}" --lumi "${LUMI}" \
        ${SIGMA_INCL:+--sigma-incl-pred "${SIGMA_INCL}"} \
        ${SIGMA_FID:+--sigma-fid-pred "${SIGMA_FID}"} \
        ${ACC_UNC:+--acceptance-unc "${ACC_UNC}"} \
        ${GEN_YIELDS:+--gen-yields "${GEN_YIELDS}"} \
        --out "${OUT}/xsec_tables.txt" || FAILED="${FAILED} ${T}"
done

echo ""
if [ -n "${FAILED}" ]; then
    echo "FAILED targets:${FAILED}"
    exit 1
fi
echo "Done. Tables: ${PLOTS}/xsec_breakdown/<target>/xsec_tables.txt"
