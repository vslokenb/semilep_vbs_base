#!/bin/bash
# run_run2_binning_scan.sh -- Run-2 BDT binning variants: ONE edge set per
# signal region, flat in the RUN-2 SUMMED signal, applied identically to every
# year; resolved and boosted take their own bin counts.
#
#   0. native-binned (40 BDT bins) histograms per year       (reused if fresh)
#   1. make_binning_scan.py over the SUM of the four years
#        -> config/binning_scan_run2/flat_r<R>_b<B>.yaml
#   2. per variant, per year: run_all.sh --binning=<that one yaml>
#        --tag=flat_r<R>_b<B> --cards-only --skip-cr
#        -> histograms/histograms_cr_<y>_flat_r<R>_b<B>.root (+ per-year cards)
#   3. per variant: run_run2_fits.sh --tag=flat_r<R>_b<B> --cards-only
#        -> cards_run2_flat_r<R>_b<B>/ (Asimov) and
#           cards_run2_crdata_srasimov_flat_r<R>_b<B>/ (hybrid)
#      or, with --fits, the full run_run2_fits.sh (all fits) instead.
#
# Steps 0 and 2 are the coffea-heavy part and run one at a time (the lxplus
# user memory cgroup fits one -- see run_binning_scan.sh); step 3's card
# building is uproot + combineCards plus the quick CR-only fits.
#
# Usage (lxplus, inside tmux):
#   ./run_run2_binning_scan.sh --nbins-resolved="6 8" --nbins-boosted="10"
#   ./run_run2_binning_scan.sh --nbins-resolved=6 --nbins-boosted=10 --fits
#   ./run_run2_binning_scan.sh ... --edges-only     # stop after step 1
set -eo pipefail

VBSFIT_DIR="/eos/user/v/vslokenb/vbs_semilep/sensitivities/VBSfit"
YEARS="2018 2017 2016_PreVFP 2016_PostVFP"
NB_RES="6"
NB_BOO="10"
FITS=0
EDGES_ONLY=0

for arg in "$@"; do
    case "${arg}" in
        --nbins-resolved=*) NB_RES="${arg#*=}" ;;
        --nbins-boosted=*)  NB_BOO="${arg#*=}" ;;
        --years=*)          YEARS="${arg#*=}" ;;
        --fits)             FITS=1 ;;
        --edges-only)       EDGES_ONLY=1 ;;
        *) echo "Unknown option: ${arg}"; exit 1 ;;
    esac
done
NB_RES="$(echo "${NB_RES}" | tr ',' ' ')"
NB_BOO="$(echo "${NB_BOO}" | tr ',' ' ')"

cd "${VBSFIT_DIR}"
CFG_DIR="config/binning_scan_run2"
LOG_DIR="${VBSFIT_DIR}/logs_binning_scan_run2"
mkdir -p "${LOG_DIR}"

for f in python/make_binning_scan.py run_all.sh run_run2_fits.sh; do
    [ -f "${f}" ] || { echo "ERROR: ${f} not found in ${VBSFIT_DIR}"; exit 1; }
done
grep -q -- "--nbins-resolved" python/make_binning_scan.py || {
    echo "ERROR: python/make_binning_scan.py predates --nbins-resolved/--nbins-boosted."
    exit 1; }
grep -q -- "--cards-only)" run_all.sh || {
    echo "ERROR: run_all.sh predates --cards-only."; exit 1; }
grep -q -- "--tag=\*)" run_run2_fits.sh || {
    echo "ERROR: run_run2_fits.sh predates --tag."; exit 1; }

# --- Apptainer environment (same image as run_all.sh) for the python steps ---
_APT_IMG="/cvmfs/unpacked.cern.ch/gitlab-registry.cern.ch/cms-analysis/general/pocketcoffea:lxplus-el9-latest"
pyrun() {
    apptainer exec \
        -B /eos -B /afs -B /cvmfs/cms.cern.ch -B /tmp -B /eos/cms/ \
        -B /etc/sysconfig/ngbauth-submit \
        -B "${XDG_RUNTIME_DIR}" \
        -B /cvmfs/cms-griddata.cern.ch \
        --env KRB5CCNAME="FILE:${XDG_RUNTIME_DIR}/krb5cc" \
        "${_APT_IMG}" bash -c "cd '${VBSFIT_DIR}' && $*"
}

VARIANTS=""
for r in ${NB_RES}; do
    for b in ${NB_BOO}; do
        VARIANTS="${VARIANTS} flat_r${r}_b${b}"
    done
done
VARIANTS="${VARIANTS# }"

echo "========================================"
echo "Run-2 binning scan (edges flat in the Run-2 summed signal)"
echo "  Years:    ${YEARS}"
echo "  Variants: ${VARIANTS}"
echo "  Mode:     $( [ "${FITS}" = "1" ] && echo 'cards + all Run-2 fits' || echo 'cards only (Asimov + hybrid)')"
echo "  Logs:     ${LOG_DIR}"
echo "========================================"

# -------------------------------------------------------------------
# Step 0: native-binned histograms per year
# -------------------------------------------------------------------
NATIVE_FILES=""
for y in ${YEARS}; do
    cfg="config/inputs_${y}.yaml"
    nat="histograms/histograms_native_${y}.root"
    [ -f "${cfg}" ] || { echo "ERROR: inputs config not found: ${cfg}"; exit 1; }
    if [ ! -f "${nat}" ] || [ "${cfg}" -nt "${nat}" ]; then
        echo ""
        echo "--- Step 0: native-binned histograms for ${y} ---"
        pyrun python3 python/make_histograms.py \
            --config "${cfg}" \
            --output "${nat}" \
            2>&1 | tee "${LOG_DIR}/make_native_${y}.log"
    else
        echo "Native histfile up to date: ${nat}"
    fi
    NATIVE_FILES="${NATIVE_FILES} ${nat}"
done

# -------------------------------------------------------------------
# Step 1: one edge set per variant from the SUM over the years
# -------------------------------------------------------------------
echo ""
echo "--- Step 1: deriving Run-2 flat-signal binnings ---"
pyrun python3 python/make_binning_scan.py \
    --histfile ${NATIVE_FILES} \
    --outdir "${CFG_DIR}" \
    --plotdir "plots_binning_scan_run2" \
    --nbins-resolved ${NB_RES} \
    --nbins-boosted ${NB_BOO} \
    2>&1 | tee "${LOG_DIR}/make_binning_scan.log"
for v in ${VARIANTS}; do
    [ -f "${CFG_DIR}/${v}.yaml" ] || {
        echo "ERROR: ${CFG_DIR}/${v}.yaml was not written (see ${LOG_DIR}/make_binning_scan.log)"
        exit 1; }
done
if [ "${EDGES_ONLY}" = "1" ]; then
    echo ""
    echo "Edges written (--edges-only): ${CFG_DIR}/<variant>.yaml"
    exit 0
fi

# -------------------------------------------------------------------
# Steps 2-3 per variant. A failing variant is reported and skipped; the
# others still run.
# -------------------------------------------------------------------
FAILED=""
for v in ${VARIANTS}; do
    yaml="${CFG_DIR}/${v}.yaml"
    ok=1
    for y in ${YEARS}; do
        echo ""
        echo "--- Step 2: ${v} / ${y}: histograms + per-year cards (same edges every year) ---"
        if ! ./run_all.sh --year="${y}" --binning="${yaml}" --tag="${v}" \
                --cards-only --skip-cr \
                > "${LOG_DIR}/${v}_${y}.log" 2>&1; then
            echo "  [FAIL] -- last 15 lines of ${LOG_DIR}/${v}_${y}.log:"
            tail -15 "${LOG_DIR}/${v}_${y}.log" | sed 's/^/    /'
            ok=0
            break
        fi
        echo "  [done] histograms/histograms_cr_${y}_${v}.root"
    done
    if [ "${ok}" != "1" ]; then
        FAILED="${FAILED} ${v}"
        continue
    fi

    echo ""
    echo "--- Step 3: ${v}: Run-2 cards$( [ "${FITS}" = "1" ] && echo ' + fits') ---"
    if [ "${FITS}" = "1" ]; then
        r2args=(--tag="${v}" --years="${YEARS}")
    else
        r2args=(--tag="${v}" --years="${YEARS}" --cards-only)
    fi
    if ! ./run_run2_fits.sh "${r2args[@]}" > "${LOG_DIR}/${v}_run2.log" 2>&1; then
        echo "  [FAIL] -- last 15 lines of ${LOG_DIR}/${v}_run2.log:"
        tail -15 "${LOG_DIR}/${v}_run2.log" | sed 's/^/    /'
        FAILED="${FAILED} ${v}"
        continue
    fi
    echo "  [done] cards_run2_${v}/  cards_run2_crdata_srasimov_${v}/"
done

echo ""
echo "==================================================================="
echo "Run-2 binning scan done. Edges: ${CFG_DIR}/<variant>.yaml"
echo "  per-bin Run-2 signal/background: ${LOG_DIR}/make_binning_scan.log"
echo "  per-bin s/sqrt(b) plots:         plots_binning_scan_run2/"
for v in ${VARIANTS}; do
    echo "  ${v}: cards_run2_${v}/  cards_run2_crdata_srasimov_${v}/"
done
if [ -n "${FAILED}" ]; then
    echo "FAILED variants:${FAILED}"
    exit 1
fi
