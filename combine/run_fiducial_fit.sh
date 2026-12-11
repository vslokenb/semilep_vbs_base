#!/bin/bash
# run_fiducial_fit.sh -- fiducial cross section fit on an existing card set.
#
#   ./run_fiducial_fit.sh <cards_dir> [options]
#   ./run_fiducial_fit.sh cards_crdata_srasimov_2018 --sigma-pred=12.3
#   ./run_fiducial_fit.sh cards_run2_crdata_srasimov_flat_r12_b10_merged \
#         --targets="combined resolved_mu" --with-reference
#
# <cards_dir>/<target>/datacard.txt must exist (any card set: per-year,
# hybrid, Run-2). The input cards are only READ; everything is written to
#   <cards_dir>_fid_<mode>/<target>/
#
# Per target:
#   1. python/make_fiducial_cards.py builds the fiducial card: the signal
#      theory nuisances (QCD scales, PDF, parton shower) lose their effect on
#      sigma_tot x acceptance, which belongs to the PREDICTION, not to the
#      measured fiducial yield (see that script's docstring). In the result
#          r = sigma_fid / sigma_fid(predicted).
#   2. text2workspace, one s+b fit saved as a snapshot, then likelihood-
#      crossing fits of r (MultiDimFit --algo singles) from that snapshot:
#          total | stat only (all constrained nuisances frozen) |
#          signal theory frozen (what is LEFT of it in the measurement)
#   3. summary: r with its total / stat / syst errors, and sigma_fid in fb
#      when the prediction is known (--sigma-pred, or sigma_fid_fb in the
#      --gen-yields file).
#
# Options
#   --targets="a b"        default: combined
#   --signal-theory=MODE   shape (default) | gen | drop
#                            shape: keep the total reco signal yield fixed
#                            gen:   divide out the gen-level fiducial yield
#                                   variation (needs --gen-yields)
#                            drop:  no theory nuisance on the signal at all
#   --gen-yields=FILE      YAML from python/make_fiducial_gen_yields.py
#   --sigma-pred=FB        predicted fiducial cross section [fb]
#   --sigma-pred-unc=FB    its theory uncertainty [fb] (printed alongside)
#   --asimov               fit the MC Asimov dataset (-t -1 --expectSignal 1)
#                          instead of the card's own data_obs. NOT for the
#                          hybrid cards: their data_obs already is the
#                          CR-data + SR-pseudo-data set.
#   --with-reference       also fit the UNCHANGED input card (the
#                          signal-strength measurement, full signal theory),
#                          to show what the fiducial treatment removes
#   --reuse-cards          do not rebuild a fiducial card that is already in
#                          the output directory (e.g. after a fit or EOS
#                          failure); it must come from the same input card
#                          and --signal-theory mode
#   --theory-patterns=P    passed to make_fiducial_cards.py
#   --fit-strategy=N       default 1
#   --rmin=X --rmax=Y      default -2 / 3
set -uo pipefail

VBSFIT_DIR="/eos/user/v/vslokenb/vbs_semilep/sensitivities/VBSfit"
MASS=125
STRATEGY=1
RMIN=-2
RMAX=3
TARGETS="combined"
MODE="shape"
GEN_YIELDS=""
SIGMA_PRED=""
SIGMA_PRED_UNC=""
ASIMOV=0
WITH_REF=0
REUSE=0
THEORY_PATTERNS=""

POS=()
for arg in "$@"; do
    case "${arg}" in
        --targets=*)         TARGETS="${arg#*=}" ;;
        --signal-theory=*)   MODE="${arg#*=}" ;;
        --gen-yields=*)      GEN_YIELDS="${arg#*=}" ;;
        --sigma-pred=*)      SIGMA_PRED="${arg#*=}" ;;
        --sigma-pred-unc=*)  SIGMA_PRED_UNC="${arg#*=}" ;;
        --asimov)            ASIMOV=1 ;;
        --with-reference)    WITH_REF=1 ;;
        --reuse-cards)       REUSE=1 ;;
        --theory-patterns=*) THEORY_PATTERNS="${arg#*=}" ;;
        --fit-strategy=*)    STRATEGY="${arg#*=}" ;;
        --rmin=*)            RMIN="${arg#*=}" ;;
        --rmax=*)            RMAX="${arg#*=}" ;;
        --*) echo "Unknown option: ${arg}"; exit 1 ;;
        *)   POS+=("${arg}") ;;
    esac
done
[ ${#POS[@]} -eq 1 ] || { echo "usage: $0 <cards_dir> [--targets=\"...\"] [--signal-theory=shape|gen|drop] ..."; exit 1; }
case "${MODE}" in shape|gen|drop) ;; *) echo "ERROR: --signal-theory must be shape, gen or drop"; exit 1 ;; esac

abspath() { case "$1" in /*) echo "$1" ;; *) echo "${VBSFIT_DIR}/$1" ;; esac; }
CARDS="$(abspath "${POS[0]%/}")"
[ -d "${CARDS}" ] || { echo "ERROR: no such card directory: ${CARDS}"; exit 1; }
[ -z "${GEN_YIELDS}" ] || GEN_YIELDS="$(abspath "${GEN_YIELDS}")"
if [ "${MODE}" = "gen" ] && [ ! -s "${GEN_YIELDS}" ]; then
    echo "ERROR: --signal-theory=gen needs --gen-yields=<yaml> (python/make_fiducial_gen_yields.py)"
    exit 1
fi
[ -f "${VBSFIT_DIR}/python/make_fiducial_cards.py" ] || {
    echo "ERROR: python/make_fiducial_cards.py not found in ${VBSFIT_DIR}"; exit 1; }
if [ -z "${SIGMA_PRED}" ] && [ -s "${GEN_YIELDS}" ]; then
    SIGMA_PRED=$(awk '/^sigma_fid_fb:/ {print $2; exit}' "${GEN_YIELDS}" || true)
fi

OUT="${CARDS}_fid_${MODE}"
SUMMARY="${OUT}/fiducial_xsec_summary.txt"
TOYS=""
[ "${ASIMOV}" = "1" ] && TOYS="-t -1 --expectSignal 1"
FIT_OPTS="--cminDefaultMinimizerStrategy ${STRATEGY} --robustFit 1 --rMin ${RMIN} --rMax ${RMAX}"

ulimit -s unlimited 2>/dev/null || ulimit -s 65532 2>/dev/null || true
if ! command -v combine >/dev/null 2>&1; then
    source /cvmfs/cms.cern.ch/cmsset_default.sh 2>/dev/null || true
    cd "${VBSFIT_DIR}/CMSSW_14_1_0_pre4/src" || { echo "ERROR: no CMSSW under ${VBSFIT_DIR}"; exit 1; }
    eval $(scramv1 runtime -sh)
fi
command -v combine >/dev/null 2>&1 || { echo "ERROR: combine not in PATH"; exit 1; }
cd "${VBSFIT_DIR}"

_APT_IMG="/cvmfs/unpacked.cern.ch/gitlab-registry.cern.ch/cms-analysis/general/pocketcoffea:lxplus-el9-latest"
pyrun() {
    ${PYRUN_LOCK:+flock "${PYRUN_LOCK}"} \
    apptainer exec \
        -B /eos -B /afs -B /cvmfs/cms.cern.ch -B /tmp -B /eos/cms/ \
        -B /etc/sysconfig/ngbauth-submit \
        -B "${XDG_RUNTIME_DIR}" \
        -B /cvmfs/cms-griddata.cern.ch \
        --env KRB5CCNAME="FILE:${XDG_RUNTIME_DIR}/krb5cc" \
        "${_APT_IMG}" bash -c "cd '${VBSFIT_DIR}' && $*"
}

# Same barrier as run_all.sh: a file just written through the EOS FUSE mount
# can be opened truncated by combine through the xrootd redirect. Probe with
# TFile::Open on the xrootd URL until it has the local size.
wait_eos_xrootd_sync() {
    local f="$1" url size_local i seen=""
    [ -f "${f}" ] || { echo "ERROR: wait_eos_xrootd_sync: missing file ${f}"; return 1; }
    url=$(getfattr --only-values -n eos.url.xroot "${f}" 2>/dev/null) || url=""
    [ -n "${url}" ] || return 0
    url="${url%%\?*}"
    url="${url%/*}/$(basename "${f}")"
    # Up to EOS_SYNC_WAIT seconds (default 900): the Run-2 shapes file took
    # longer than the 120 s that is enough for the per-year files.
    for i in $(seq 1 $(( ${EOS_SYNC_WAIT:-900} / 5 ))); do
        size_local=$(stat -c %s "${f}")
        if seen=$(python3 - "${url}" "${size_local}" 2>&1 <<'PYEOF'
import sys
import ROOT
ROOT.gErrorIgnoreLevel = ROOT.kFatal
url, want = sys.argv[1], int(sys.argv[2])
try:
    f = ROOT.TFile.Open(url)
except OSError as e:
    print("open failed: %s" % str(e).strip().splitlines()[-1])
    sys.exit(1)
if not f or f.IsZombie():
    print("open failed (null or zombie file)")
    sys.exit(1)
got = f.GetSize()
f.Close()
print("xrootd size %d, local size %d" % (got, want))
sys.exit(0 if got == want else 1)
PYEOF
        ); then
            return 0
        fi
        [ "${i}" = "1" ] && echo "    waiting for EOS to serve $(basename "${f}") over xrootd ..."
        sleep 5
    done
    echo "ERROR: xrootd view of ${f} is not consistent after ${EOS_SYNC_WAIT:-900}s"
    echo "       url        : ${url}"
    echo "       last probe : ${seen}"
    return 1
}

# $1 = work dir, $2 = datacard (absolute), $3 = with stat-only fit (0/1),
# $4 = comma list of signal theory nuisances to freeze ("" = skip that fit)
fit_set() {
    local work="$1" card="$2" do_stat="$3" frz="$4"
    mkdir -p "${work}"
    cd "${work}" || return 1
    echo "    text2workspace ..."
    text2workspace.py "${card}" -o "${work}/workspace.root" -m ${MASS} > t2w.log 2>&1 || {
        echo "ERROR: text2workspace failed -- tail of ${work}/t2w.log:"; tail -15 t2w.log; return 1; }
    wait_eos_xrootd_sync "${work}/workspace.root" || return 1

    local snap="${work}/higgsCombine_snap.MultiDimFit.mH${MASS}.root"
    echo "    s+b fit (snapshot) ..."
    stdbuf -oL -eL combine -M MultiDimFit "${work}/workspace.root" -m ${MASS} --algo none \
        --saveWorkspace ${FIT_OPTS} ${TOYS} -n _snap > snap.log 2>&1 || {
        echo "ERROR: snapshot fit failed -- tail of ${work}/snap.log:"; tail -20 snap.log; return 1; }
    wait_eos_xrootd_sync "${snap}" || return 1

    echo "    likelihood-crossing fits of r (logs in ${work}) ..."
    local common="-M MultiDimFit ${snap} --snapshotName MultiDimFit -m ${MASS} --algo singles ${FIT_OPTS} ${TOYS}"
    stdbuf -oL -eL combine ${common} -n _total > fit_total.log 2>&1 &
    if [ "${do_stat}" = "1" ]; then
        stdbuf -oL -eL combine ${common} --freezeParameters allConstrainedNuisances \
            -n _stat > fit_stat.log 2>&1 &
    fi
    if [ -n "${frz}" ]; then
        stdbuf -oL -eL combine ${common} --freezeParameters "${frz}" \
            -n _sigtheoryfrozen > fit_sigtheoryfrozen.log 2>&1 &
    fi
    wait
    cd "${VBSFIT_DIR}"
}

mkdir -p "${OUT}"
{
    echo ""
    echo "Fiducial cross section fit   (targets: ${TARGETS})"
    echo "  input cards     : ${CARDS}"
    echo "  signal theory   : ${MODE}$([ -n "${GEN_YIELDS}" ] && echo "  (gen yields: ${GEN_YIELDS})")"
    echo "  dataset         : $([ "${ASIMOV}" = "1" ] && echo "MC Asimov (-t -1 --expectSignal 1)" || echo "the cards' own data_obs")"
    echo "  r               : sigma_fid / sigma_fid(predicted)"
    echo "  sigma_fid(pred) : ${SIGMA_PRED:-not given}${SIGMA_PRED:+ fb}${SIGMA_PRED_UNC:+ +- ${SIGMA_PRED_UNC} fb}"
    echo "  generated       : $(date)"
    echo "======================================================================"
} >> "${SUMMARY}"

FAILED=""
for T in ${TARGETS}; do
    SRC="${CARDS}/${T}/datacard.txt"
    DST="${OUT}/${T}"
    echo ""
    echo "=== ${T} ==="
    if [ ! -s "${SRC}" ]; then
        echo "ERROR: no datacard at ${SRC}"; FAILED="${FAILED} ${T}"; continue
    fi

    if [ "${REUSE}" = "1" ] && [ -s "${DST}/datacard.txt" ] \
            && [ -f "${DST}/signal_theory_nuisances_input.txt" ]; then
        echo "--- reusing the fiducial card already in ${DST} (--reuse-cards) ---"
    else
        echo "--- building the fiducial card (${MODE}) ---"
        if ! pyrun python3 python/make_fiducial_cards.py \
                --card "'${SRC}'" --outdir "'${DST}'" --signal-theory "${MODE}" \
                ${GEN_YIELDS:+--gen-yields "'${GEN_YIELDS}'"} \
                ${THEORY_PATTERNS:+--theory-patterns "'${THEORY_PATTERNS}'"} \
                > "${OUT}/make_fiducial_cards_${T}.log" 2>&1; then
            echo "ERROR: make_fiducial_cards.py failed -- tail of ${OUT}/make_fiducial_cards_${T}.log:"
            tail -15 "${OUT}/make_fiducial_cards_${T}.log"
            FAILED="${FAILED} ${T}"; continue
        fi
        grep -v '^\s*$' "${OUT}/make_fiducial_cards_${T}.log" | tail -25
    fi
    ok=1
    for f in "${DST}"/fid_shapes*.root; do
        [ -e "${f}" ] || continue
        wait_eos_xrootd_sync "${f}" || ok=0
    done
    [ "${ok}" = "1" ] || { FAILED="${FAILED} ${T}"; continue; }

    FRZ=""
    [ -s "${DST}/signal_theory_nuisances.txt" ] && FRZ=$(paste -sd, "${DST}/signal_theory_nuisances.txt")

    echo "--- fiducial fits ---"
    fit_set "${DST}/fit" "${DST}/datacard.txt" 1 "${FRZ}" || { FAILED="${FAILED} ${T}"; cd "${VBSFIT_DIR}"; continue; }

    if [ "${WITH_REF}" = "1" ]; then
        echo "--- reference fits (unchanged input card) ---"
        # The input-card list is filled in every mode (in drop mode the
        # fiducial card itself has no signal theory nuisance left to freeze).
        REF_FRZ=""
        [ -s "${DST}/signal_theory_nuisances_input.txt" ] && REF_FRZ=$(paste -sd, "${DST}/signal_theory_nuisances_input.txt")
        fit_set "${DST}/reference" "${SRC}" 0 "${REF_FRZ}" || { FAILED="${FAILED} ${T}"; cd "${VBSFIT_DIR}"; continue; }
    fi

    python3 - "${DST}" "${T}" "${MASS}" "${SIGMA_PRED:-}" "${SIGMA_PRED_UNC:-}" <<'PYEOF' | tee -a "${SUMMARY}"
import math, os, sys
import ROOT
ROOT.gErrorIgnoreLevel = ROOT.kError
dst, target, mass, spred, spred_unc = sys.argv[1:6]
spred = float(spred) if spred else None

def read(work, name):
    p = "%s/higgsCombine_%s.MultiDimFit.mH%s.root" % (work, name, mass)
    if not os.path.exists(p):
        return None
    try:
        f = ROOT.TFile.Open(p)
        vals = [(e.quantileExpected, e.r) for e in f.Get("limit")]
    except Exception:
        return "FAILED"
    best = [v for q, v in vals if q < -0.9]
    others = [v for q, v in vals if q >= -0.9]
    if not best or len(others) < 2:
        return "FAILED"
    return best[0], best[0] - min(others), max(others) - best[0]

rows = [("fiducial: total",                 read(dst + "/fit", "total")),
        ("fiducial: stat only",             read(dst + "/fit", "stat")),
        ("fiducial: signal theory frozen",  read(dst + "/fit", "sigtheoryfrozen")),
        ("reference card: total",           read(dst + "/reference", "total")),
        ("reference: signal theory frozen", read(dst + "/reference", "sigtheoryfrozen"))]
print("")
print("--- %s ---" % target)
print("%-34s %8s %9s %9s" % ("fit", "r", "-err", "+err"))
res = {}
for lab, r in rows:
    if r is None:
        continue
    if r == "FAILED":
        print("%-34s   FAILED (crossing not found -- see the fit log, or widen --rmin/--rmax)" % lab)
        continue
    res[lab] = r
    print("%-34s %8.4f %9.4f %9.4f" % (lab, r[0], -r[1], r[2]))

def quad(a, b):
    lo = a[1] ** 2 - b[1] ** 2
    hi = a[2] ** 2 - b[2] ** 2
    return (math.sqrt(lo) if lo > 0 else 0.0, math.sqrt(hi) if hi > 0 else 0.0)

tot = res.get("fiducial: total")
stat = res.get("fiducial: stat only")
frz = res.get("fiducial: signal theory frozen")
if tot and stat:
    s = quad(tot, stat)
    print("r(fid) = %.4f  -%.4f/+%.4f (stat)  -%.4f/+%.4f (syst)   [total -%.4f/+%.4f]"
          % (tot[0], stat[1], stat[2], s[0], s[1], tot[1], tot[2]))
if tot and frz:
    s = quad(tot, frz)
    print("signal theory left in the fiducial measurement: -%.4f/+%.4f on r" % s)
ref, reff = res.get("reference card: total"), res.get("reference: signal theory frozen")
if ref and reff:
    s = quad(ref, reff)
    print("signal theory in the signal-strength (reference) fit: -%.4f/+%.4f on r" % s)
if tot and spred:
    line = "sigma_fid = %.3f  -%.3f/+%.3f fb" % (tot[0] * spred, tot[1] * spred, tot[2] * spred)
    if stat:
        s = quad(tot, stat)
        line += "   = %.3f  -%.3f/+%.3f (stat)  -%.3f/+%.3f (syst) fb" % (
            tot[0] * spred, stat[1] * spred, stat[2] * spred, s[0] * spred, s[1] * spred)
    print(line)
    print("prediction: %.3f%s fb" % (spred, (" +- %s" % spred_unc) if spred_unc else ""))
elif tot:
    print("sigma_fid = r x sigma_fid(predicted): pass --sigma-pred=<fb> for the number in fb")
PYEOF
done

echo ""
echo "Summary: ${SUMMARY}"
if [ -n "${FAILED}" ]; then
    echo "FAILED targets:${FAILED}"
    exit 1
fi
