#!/bin/bash
# run2_expected_sig.sh -- expected significance on EXISTING Run-2 cards.
# Builds nothing: no histograms, no cards, no hybrids. Only text2workspace
# (skipped when workspace.root is newer than the card) and one fit per target.
#
#   ./run2_expected_sig.sh cards_run2_crdata_srasimov_flat_r12_b10
#   ./run2_expected_sig.sh cards_run2_flat_r12_b10 combined resolved_mu
#
# The method follows the card type, as in run_run2_fits.sh:
#   hybrid cards (directory name contains "crdata"): the dataset is baked in
#       (CR data + SR pseudo-data), so no -t. Significance from a shapeless
#       FitDiagnostics, q0 = 2*(NLL_b - NLL_sb) -- plain -M Significance once
#       reported 11.7 for a true 4.2 on a hybrid card.
#   MC-Asimov cards: -M Significance -t -1 --expectSignal 1.
set -eo pipefail

VBSFIT_DIR="/eos/user/v/vslokenb/vbs_semilep/sensitivities/VBSfit"
MASS=125
FIT_STRATEGY=0
FD_RRANGE="--rMin -2 --rMax 2"
SIG_MINIMIZER="--cminDefaultMinimizerStrategy 2 --cminFallbackAlgo Minuit2,Migrad,2:0.1 --cminFallbackAlgo Minuit2,Migrad,1:0.1"

[ $# -ge 1 ] || { echo "usage: $0 <cards_dir> [target ...]"; exit 1; }
CARDS="$1"; shift
case "${CARDS}" in /*) ;; *) CARDS="${VBSFIT_DIR}/${CARDS}" ;; esac
TARGETS="${*:-combined resolved_mu resolved_e boosted_mu boosted_e}"
[ -d "${CARDS}" ] || { echo "ERROR: ${CARDS} not found"; exit 1; }
case "$(basename "${CARDS}")" in
    *crdata*) MODE=hybrid ;;
    *)        MODE=asimov ;;
esac

# The 48-channel expression tree overflows the default 8MB stack.
ulimit -s unlimited 2>/dev/null || ulimit -s 65532 2>/dev/null || true
if ! command -v combine >/dev/null 2>&1; then
    source /cvmfs/cms.cern.ch/cmsset_default.sh 2>/dev/null || true
    cd "${VBSFIT_DIR}/CMSSW_14_1_0_pre4/src"
    eval $(scramv1 runtime -sh)
fi
command -v combine >/dev/null 2>&1 || { echo "ERROR: combine not in PATH"; exit 1; }

SUMMARY="${CARDS}/expected_significance_m${MASS}.txt"
: > "${SUMMARY}"
echo "Expected significance (${MODE}) on ${CARDS}"
for t in ${TARGETS}; do
    dir="${CARDS}/${t}"
    if [ ! -s "${dir}/datacard.txt" ]; then
        echo "  [skip] ${t}: no datacard"
        continue
    fi
    cd "${dir}"
    if [ ! -s workspace.root ] || [ datacard.txt -nt workspace.root ]; then
        echo "--- ${t}: compiling workspace ---"
        text2workspace.py datacard.txt -o workspace.root -m ${MASS} > t2w.log 2>&1 || {
            echo "ERROR: text2workspace failed for ${t} -- tail of t2w.log:"
            tail -10 t2w.log
            continue
        }
        sleep 20    # EOS: let the fresh write become visible through xrootd
    fi
    echo "--- ${t}: fit ---"
    if [ "${MODE}" = "asimov" ]; then
        if ! combine -M Significance workspace.root -m ${MASS} -t -1 --expectSignal 1 \
                ${SIG_MINIMIZER} -n "_expsig_${t}" > expsig.log 2>&1; then
            echo "ERROR: combine failed for ${t} -- tail of expsig.log:"
            tail -10 expsig.log
            continue
        fi
        grep -h "Significance:" expsig.log | sed "s/^/${t}: /" | tee -a "${SUMMARY}"
    else
        if ! combine -M FitDiagnostics workspace.root -m ${MASS} \
                --cminDefaultMinimizerStrategy ${FIT_STRATEGY} --robustFit 1 ${FD_RRANGE} \
                -n "_expsig_${t}" > expsig.log 2>&1; then
            echo "ERROR: combine failed for ${t} -- tail of expsig.log:"
            tail -10 expsig.log
            continue
        fi
        sleep 10
        python3 - "${dir}/fitDiagnostics_expsig_${t}.root" "${t}" <<'PYEOF' | tee -a "${SUMMARY}"
import sys
import ROOT
ROOT.gErrorIgnoreLevel = ROOT.kError
path, target = sys.argv[1], sys.argv[2]
try:
    f = ROOT.TFile.Open(path)
except OSError:
    f = None
if not f or f.IsZombie():
    print("%s: ERROR -- no fitDiagnostics file at %s" % (target, path))
    sys.exit(0)
rhat = None
fr = f.Get("fit_s")
if fr:
    p = fr.floatParsFinal().find("r")
    if p:
        rhat = p.getVal()
        print("%s: r = %.4f +/- %.4f" % (target, rhat, p.getError()))
ts, tb = f.Get("tree_fit_sb"), f.Get("tree_fit_b")
if not ts or not tb:
    print("%s: ERROR -- fit trees missing" % target)
    sys.exit(0)
ts.GetEntry(0)
tb.GetEntry(0)
q0 = 2.0 * (tb.nll_min - ts.nll_min)
note = ("   [r_hat < 0: deficit -- NOT a discovery significance]"
        if rhat is not None and rhat < 0.0 else "")
print("%s: q0 = %.3f  Significance: %.3f%s" % (target, q0, max(q0, 0.0) ** 0.5, note))
PYEOF
    fi
done
echo ""
echo "Summary: ${SUMMARY}"
cat "${SUMMARY}"
