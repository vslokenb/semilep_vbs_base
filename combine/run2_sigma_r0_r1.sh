#!/bin/bash
# run2_sigma_r0_r1.sh -- validate "signal-theory uncertainties widen the error
# on r at r=1 but not the significance (tested at r=0)".
#
#   ./run2_sigma_r0_r1.sh <cards_dir> [target]            (default: combined)
#   ./run2_sigma_r0_r1.sh cards_run2_crdata_srasimov_flat_r12_b10_merged
#
# 1. One s+b fit to the card's own dataset, saved as a snapshot (reused on a
#    rerun when newer than the workspace).
# 2. Four likelihood-crossing fits of r (MultiDimFit --algo singles) on
#    post-fit Asimov datasets generated FROM THAT SNAPSHOT
#    (-t -1 --toysFrequentist --bypassFrequentistFit: nuisances and their
#    constraint centres stay at the fitted values, only r is set):
#        r=1, all nuisances floating        r=1, signal theory frozen
#        r=0, all nuisances floating        r=0, signal theory frozen
#    "signal theory" = every nuisance matching SIG_REGEX (default: any name
#    containing "_signal"); override with --sig-regex='...'.
#
# Expected if the explanation holds:
#    sigma(r=1, all)  ~ the impact-plot error
#    sigma(r=0, all)  ~ sigma(r=0, frozen) ~ sigma(r=1, frozen) ~ r_hat / Z
#    sqrt(sigma(r=1,all)^2 - sigma(r=1,frozen)^2) = the signal-theory part
set -uo pipefail

VBSFIT_DIR="/eos/user/v/vslokenb/vbs_semilep/sensitivities/VBSfit"
MASS=125
STRATEGY=1
RRANGE="--rMin -2 --rMax 3"
SIG_REGEX='.*_signal.*'

POS=()
for arg in "$@"; do
    case "${arg}" in
        --sig-regex=*)    SIG_REGEX="${arg#*=}" ;;
        --fit-strategy=*) STRATEGY="${arg#*=}" ;;
        --*) echo "Unknown option: ${arg}"; exit 1 ;;
        *)   POS+=("${arg}") ;;
    esac
done
[ ${#POS[@]} -ge 1 ] || { echo "usage: $0 <cards_dir> [target] [--sig-regex=RE] [--fit-strategy=N]"; exit 1; }
CARDS="${POS[0]%/}"; T="${POS[1]:-combined}"
case "${CARDS}" in /*) ;; *) CARDS="${VBSFIT_DIR}/${CARDS}" ;; esac
DIR="${CARDS}/${T}"
[ -s "${DIR}/datacard.txt" ] || { echo "ERROR: no datacard in ${DIR}"; exit 1; }

ulimit -s unlimited 2>/dev/null || ulimit -s 65532 2>/dev/null || true
if ! command -v combine >/dev/null 2>&1; then
    source /cvmfs/cms.cern.ch/cmsset_default.sh 2>/dev/null || true
    cd "${VBSFIT_DIR}/CMSSW_14_1_0_pre4/src" || { echo "ERROR: no CMSSW under ${VBSFIT_DIR}"; exit 1; }
    eval $(scramv1 runtime -sh)
fi
command -v combine >/dev/null 2>&1 || { echo "ERROR: combine not in PATH"; exit 1; }

WORK="${DIR}/sigma_r0_r1"
mkdir -p "${WORK}"
cd "${DIR}"
if [ ! -s workspace.root ] || [ datacard.txt -nt workspace.root ]; then
    echo "--- compiling workspace ---"
    text2workspace.py datacard.txt -o workspace.root -m ${MASS} > t2w.log 2>&1 || {
        echo "ERROR: text2workspace failed -- tail of t2w.log:"; tail -10 t2w.log; exit 1; }
    sleep 20
fi
cd "${WORK}"

FIT_OPTS="--cminDefaultMinimizerStrategy ${STRATEGY} --robustFit 1 ${RRANGE}"
SNAP="${WORK}/higgsCombine_snap.MultiDimFit.mH${MASS}.root"
if [ ! -s "${SNAP}" ] || [ "${DIR}/workspace.root" -nt "${SNAP}" ]; then
    echo "--- s+b fit to the card's dataset (snapshot) ---"
    combine -M MultiDimFit "${DIR}/workspace.root" -m ${MASS} --algo none \
        --saveWorkspace ${FIT_OPTS} -n _snap > snap.log 2>&1 || {
        echo "ERROR: snapshot fit failed -- tail of ${WORK}/snap.log:"; tail -20 snap.log; exit 1; }
    sleep 20
else
    echo "--- reusing snapshot ${SNAP} ---"
fi

echo "--- 4 fits in parallel (logs in ${WORK}) ---"
for r in 1 0; do
    for mode in all frozen; do
        frz=""
        [ "${mode}" = "frozen" ] && frz="--freezeParameters rgx{${SIG_REGEX}}"
        combine -M MultiDimFit "${SNAP}" --snapshotName MultiDimFit -m ${MASS} \
            -t -1 --toysFrequentist --bypassFrequentistFit --expectSignal ${r} \
            --algo singles ${FIT_OPTS} ${frz} -n "_r${r}_${mode}" \
            > "fit_r${r}_${mode}.log" 2>&1 &
    done
done
wait

python3 - "${WORK}" "${MASS}" "${SIG_REGEX}" "${SNAP}" <<'PYEOF' | tee "${WORK}/sigma_r0_r1.txt"
import math, re, sys
import ROOT
ROOT.gErrorIgnoreLevel = ROOT.kError
work, mass, rx, snap = sys.argv[1:5]

# which nuisances the regex actually freezes
try:
    f = ROOT.TFile.Open(snap)
    w = f.Get("w")
    names = [v.GetName() for v in w.set("nuisances")] if w and w.set("nuisances") else []
    hit = sorted(n for n in names if re.fullmatch(rx, n))
    print("signal-theory regex %r freezes %d of %d nuisances:" % (rx, len(hit), len(names)))
    for n in hit:
        print("    " + n)
    if not hit:
        print("    WARNING: nothing matched -- the 'frozen' rows equal the 'all' rows")
except Exception as e:
    print("(could not list frozen nuisances: %s)" % e)

res = {}
for r in (1, 0):
    for mode in ("all", "frozen"):
        p = "%s/higgsCombine_r%d_%s.MultiDimFit.mH%s.root" % (work, r, mode, mass)
        try:
            g = ROOT.TFile.Open(p)
            t = g.Get("limit")
            vals = [(e.quantileExpected, e.r) for e in t]
        except Exception:
            vals = []
        if len(vals) < 3:
            print("r=%d %-6s: FAILED (see fit_r%d_%s.log)" % (r, mode, r, mode))
            continue
        best = [v for q, v in vals if q < -0.9][0]
        others = [v for q, v in vals if q >= -0.9]
        lo, hi = best - min(others), max(others) - best
        res[(r, mode)] = (best, lo, hi)

print("")
print("%-28s %8s %9s %9s %9s" % ("case", "r_hat", "-err", "+err", "avg"))
for k in ((1, "all"), (1, "frozen"), (0, "all"), (0, "frozen")):
    if k in res:
        b, lo, hi = res[k]
        lab = "r=%d, %s" % (k[0], "all floating" if k[1] == "all" else "signal theory frozen")
        print("%-28s %8.4f %9.4f %9.4f %9.4f" % (lab, b, -lo, hi, 0.5 * (lo + hi)))

avg = lambda k: 0.5 * (res[k][1] + res[k][2])
if (1, "all") in res and (1, "frozen") in res:
    d = avg((1, "all")) ** 2 - avg((1, "frozen")) ** 2
    print("\nsignal-theory part at r=1: sqrt(%.4f^2 - %.4f^2) = %s"
          % (avg((1, "all")), avg((1, "frozen")),
             "%.4f" % math.sqrt(d) if d > 0 else "n/a (difference <= 0)"))
if (0, "all") in res and (0, "frozen") in res:
    d = avg((0, "all")) ** 2 - avg((0, "frozen")) ** 2
    print("signal-theory part at r=0: %s"
          % ("%.4f" % math.sqrt(d) if d > 0 else "0 (difference <= 0)"))
if (0, "all") in res:
    print("1 / sigma(r=0, upper error) = %.2f   <- compare to the significance"
          % (1.0 / res[(0, "all")][2]))
PYEOF
