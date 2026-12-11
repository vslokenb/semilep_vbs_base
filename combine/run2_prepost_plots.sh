#!/bin/bash
# run2_prepost_plots.sh -- prefit and postfit BDT distributions for an
# already-built YEAR-MERGED Run-2 card directory (make_run2_merged_cards.py).
#
#   ./run2_prepost_plots.sh <cards_dir> [target ...]      (default: combined)
#
#   ./run2_prepost_plots.sh cards_run2_crdata_srasimov_flat_r12_b10_merged
#   ./run2_prepost_plots.sh cards_run2_flat_r12_b10_merged combined boosted_mu
#
# Per target:
#   1. workspace.root is reused when newer than the card, else rebuilt.
#   2. ONE shape-saving FitDiagnostics (--saveShapes --saveWithUncertainties)
#      -> <plots>/fitdiagnostics/fitDiagnostics_prepost_<target>.root, reused
#      on a rerun when newer than the workspace (--refit forces a new fit).
#      Dataset follows the directory name, as in run2_expected_sig.sh:
#        *crdata*  the card's own hybrid dataset (CR data + SR pseudo-data)
#        else      MC Asimov, -t -1 --expectSignal 1
#      The band toys are sharded over --shards=N combine jobs (default 8)
#      when run_fd_shapes_sharded.sh + python/merge_fd_shapes.py are present.
#   3. python/plot_postfit.py twice, on shapes_prefit and on shapes_fit_s,
#      with the Run-2 luminosity label:
#        <plots>/prefit/<target>/   <plots>/postfit/<target>/
#
# <plots> follows the stats driver: cards_run2_<tag> -> plots_run2_<tag>,
# cards_run2_crdata_srasimov_<tag> -> plots_run2_<tag>/crdata_srasimov.
#
# Options: --shards=N (0 = one inline combine job)  --ntoys=N (default 200)
#          --refit   --plots-only   --lumi-label=...   --blind-above=X
set -uo pipefail

VBSFIT_DIR="/eos/user/v/vslokenb/vbs_semilep/sensitivities/VBSfit"
MASS=125
FIT_STRATEGY=0
FD_RRANGE="--rMin -2 --rMax 2"
NTOYS=200
SHARDS=8
REFIT=0
PLOTS_ONLY=0
BLIND_ABOVE=0
LUMI_LABEL='138 fb$^{-1}$ (13 TeV)'

POS=()
for arg in "$@"; do
    case "${arg}" in
        --shards=*)      SHARDS="${arg#*=}" ;;
        --ntoys=*)       NTOYS="${arg#*=}" ;;
        --refit)         REFIT=1 ;;
        --plots-only)    PLOTS_ONLY=1 ;;
        --lumi-label=*)  LUMI_LABEL="${arg#*=}" ;;
        --blind-above=*) BLIND_ABOVE="${arg#*=}" ;;
        --*) echo "Unknown option: ${arg}"; exit 1 ;;
        *)   POS+=("${arg}") ;;
    esac
done
[ ${#POS[@]} -ge 1 ] || { echo "usage: $0 <cards_dir> [target ...] [--shards=N] [--ntoys=N] [--refit] [--plots-only]"; exit 1; }
CARDS="${POS[0]}"
TARGETS="${POS[*]:1}"
TARGETS="${TARGETS:-combined}"
case "${CARDS}" in /*) ;; *) CARDS="${VBSFIT_DIR}/${CARDS}" ;; esac
CARDS="${CARDS%/}"
[ -d "${CARDS}" ] || { echo "ERROR: ${CARDS} not found"; exit 1; }

base="$(basename "${CARDS}")"
case "${base}" in
    cards_run2_crdata_srasimov_*) MODE=hybrid; TOY_OPTS=""; DATASET=crdata
        PLOTS="${VBSFIT_DIR}/plots_run2_${base#cards_run2_crdata_srasimov_}/crdata_srasimov" ;;
    cards_run2_crdata_srasimov)   MODE=hybrid; TOY_OPTS=""; DATASET=crdata
        PLOTS="${VBSFIT_DIR}/plots_run2/crdata_srasimov" ;;
    *crdata*)                     MODE=hybrid; TOY_OPTS=""; DATASET=crdata
        PLOTS="${VBSFIT_DIR}/plots_${base#cards_}" ;;
    *)                            MODE=asimov; TOY_OPTS="-t -1 --expectSignal 1"; DATASET=asimov
        PLOTS="${VBSFIT_DIR}/plots_${base#cards_}" ;;
esac

# Large combined workspaces overflow the default 8MB stack.
ulimit -s unlimited 2>/dev/null || ulimit -s 65532 2>/dev/null || true
if ! command -v combine >/dev/null 2>&1; then
    source /cvmfs/cms.cern.ch/cmsset_default.sh 2>/dev/null || true
    cd "${VBSFIT_DIR}/CMSSW_14_1_0_pre4/src" || { echo "ERROR: no CMSSW under ${VBSFIT_DIR}"; exit 1; }
    eval $(scramv1 runtime -sh)
fi
command -v combine >/dev/null 2>&1 || { echo "ERROR: combine not in PATH"; exit 1; }
cd "${VBSFIT_DIR}"

PLOT_PY="${VBSFIT_DIR}/python/plot_postfit.py"
[ -f "${PLOT_PY}" ] || { echo "ERROR: ${PLOT_PY} not found"; exit 1; }
SHARD_SH="${VBSFIT_DIR}/run_fd_shapes_sharded.sh"
[ -f "${SHARD_SH}" ] && [ -f "${VBSFIT_DIR}/python/merge_fd_shapes.py" ] || SHARDS=0

echo "========================================"
echo "Prefit + postfit distributions (${MODE})"
echo "  Cards:   ${CARDS}"
echo "  Targets: ${TARGETS}"
echo "  Plots:   ${PLOTS}"
echo "  Band:    ${NTOYS} toys, $( [ "${SHARDS}" -gt 0 ] && echo "${SHARDS} shards" || echo inline )"
echo "========================================"

FAILED=""
for t in ${TARGETS}; do
    dir="${CARDS}/${t}"
    card="${dir}/datacard.txt"
    if [ ! -s "${card}" ]; then
        echo "  [skip] ${t}: no datacard at ${card}"; FAILED="${FAILED} ${t}"; continue
    fi
    # A year-merged card has ONE generic shapes line with $CHANNEL in it, and
    # its channels carry the plain names plot_postfit.py knows. An unmerged
    # Run-2 card (bins Y<year>_<channel>) would be drawn with guessed edges
    # and every CR treated as a blinded SR -- refuse it.
    histfile="$(awk '$1=="shapes" && $2=="*" && $3=="*" && $5 ~ /\$CHANNEL/ {print $4; exit}' "${card}")"
    if [ -z "${histfile}" ]; then
        echo "ERROR: ${t}: ${card} is not a year-merged card (no 'shapes * * <file> \$CHANNEL/\$PROCESS' line)."
        echo "       Build it first with python/make_run2_merged_cards.py."
        FAILED="${FAILED} ${t}"; continue
    fi
    case "${histfile}" in /*) ;; *) histfile="${dir}/${histfile}" ;; esac
    [ -s "${histfile}" ] || { echo "ERROR: ${t}: shapes file missing: ${histfile}"; FAILED="${FAILED} ${t}"; continue; }

    fddir="${PLOTS}/fitdiagnostics"
    name="_prepost_${t}"
    fdfile="${fddir}/fitDiagnostics${name}.root"
    mkdir -p "${fddir}"

    if [ "${PLOTS_ONLY}" != "1" ]; then
        if [ ! -s "${dir}/workspace.root" ] || [ "${card}" -nt "${dir}/workspace.root" ]; then
            echo "--- ${t}: compiling workspace ---"
            ( cd "${dir}" && text2workspace.py datacard.txt -o workspace.root -m ${MASS} > t2w.log 2>&1 ) || {
                echo "ERROR: text2workspace failed for ${t} -- tail of ${dir}/t2w.log:"
                tail -10 "${dir}/t2w.log"; FAILED="${FAILED} ${t}"; continue
            }
            sleep 20    # EOS: let the fresh write become visible through xrootd
        fi
        if [ "${REFIT}" = "1" ] || [ ! -s "${fdfile}" ] || [ "${dir}/workspace.root" -nt "${fdfile}" ]; then
            echo "--- ${t}: shape-saving FitDiagnostics ---"
            if [ "${SHARDS}" -gt 0 ]; then
                bash "${SHARD_SH}" --card="${dir}/workspace.root" --outdir="${fddir}" \
                    --name="${name}" --ntoys="${NTOYS}" --shards="${SHARDS}" \
                    --toy-opts="${TOY_OPTS}" || {
                    echo "ERROR: sharded FitDiagnostics failed for ${t} (try --shards=0)."
                    FAILED="${FAILED} ${t}"; continue
                }
            else
                log="${fddir}/fitdiag${name}.log"
                ( cd "${fddir}" && combine -M FitDiagnostics "${dir}/workspace.root" \
                    -m ${MASS} ${TOY_OPTS} --saveShapes --saveWithUncertainties \
                    --numToysForShapes ${NTOYS} \
                    --cminDefaultMinimizerStrategy ${FIT_STRATEGY} \
                    --robustHesse 1 --robustFit 1 ${FD_RRANGE} -n "${name}" ) > "${log}" 2>&1 || {
                    echo "ERROR: combine failed for ${t} -- tail of ${log}:"
                    tail -20 "${log}"; FAILED="${FAILED} ${t}"; continue
                }
                if grep -q "saveWithUncertainties will be ignored" "${log}"; then
                    echo "ERROR: ${t}: combine ignored --saveWithUncertainties (no band) -- see ${log}"
                    FAILED="${FAILED} ${t}"; continue
                fi
            fi
            sleep 20
        else
            echo "--- ${t}: reusing ${fdfile} (--refit to redo) ---"
        fi
    fi
    [ -s "${fdfile}" ] || { echo "ERROR: ${t}: no fit file at ${fdfile}"; FAILED="${FAILED} ${t}"; continue; }

    for stage in prefit postfit; do
        [ "${stage}" = "prefit" ] && fitdir=shapes_prefit || fitdir=shapes_fit_s
        out="${PLOTS}/${stage}/${t}"
        echo "--- ${t}: ${stage} plots -> ${out} ---"
        # plot_postfit.py is run unmodified; only its module-level
        # luminosity label (2018 by default) is rebound to the Run-2 one.
        LUMI_LABEL="${LUMI_LABEL}" python3 - "${VBSFIT_DIR}/python" \
            --fitfile "${fdfile}" --histfile "${histfile}" --fitdir "${fitdir}" \
            --outdir "${out}" --dataset "${DATASET}" --blind-above "${BLIND_ABOVE}" \
            --channels auto --tag "${stage}" <<'PYEOF' || FAILED="${FAILED} ${t}:${stage}"
import os, sys
sys.path.insert(0, sys.argv[1])
import plot_postfit
if not isinstance(getattr(plot_postfit, "LUMI_LABEL", None), str):
    sys.exit("ERROR: plot_postfit.py has no LUMI_LABEL string to override")
plot_postfit.LUMI_LABEL = os.environ["LUMI_LABEL"]
sys.argv = ["plot_postfit.py"] + sys.argv[2:]
plot_postfit.main()
PYEOF
    done
done

echo ""
if [ -n "${FAILED}" ]; then
    echo "FAILED:${FAILED}"
    exit 1
fi
echo "Done. Plots under ${PLOTS}/prefit and ${PLOTS}/postfit"
