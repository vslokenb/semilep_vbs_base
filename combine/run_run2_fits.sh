#!/bin/bash
# run_run2_fits.sh -- cross-year (full Run 2) combination fits per category:
# resolved_mu across all year-eras, resolved_e across all year-eras, etc.,
# plus the all-category all-year combination.
#
# CORRELATION SCHEME (the whole point of this pipeline):
#   - experimental nuisances whose names natively carry a year label
#     (AK4PFchs_JES_Regrouped_*_2017, AK4PFchs_JER_2018, lumi_<year>, ...)
#     -> DEcorrelated across years (distinct names never merge)
#   - experimental nuisances without year labels (sf_btag_*, triggers, ...)
#     -> correlated across years (one shared nuisance)
#   - theory uncertainties (LHE scales, PDF, parton shower -- including their
#     per-MC-group split) -> correlated across years
#   - norm_top / norm_wjet rateParams -> correlated across years: one
#     parameter per topology floats that background in every year, and the
#     '*resolved*'/'*boosted*' wildcard bins deliberately span all years.
#
# The standard per-year cards (cards_cr_<year>) CANNOT be combined for this:
# they are year-tagged on every nuisance (the per-year default is full
# decorrelation), which would decorrelate everything. So step 1 regenerates
# lightweight per-year INPUT cards from the existing histogram files with
# make_datacards.py --decorrelate-years none -- exactly the scheme above --
# without touching the per-year trees or rerunning any coffea step.
#
# Steps:
#   1. per-year input cards (uproot only, fast)      -> cards_run2_input_<y>/
#   2. combineCards.py Y<year>=... per category      -> cards_run2/<cat>/
#   3. mechanical correlation-scheme check (aborts on violation)
#   4. fits per category, --jobs at a time:
#        text2workspace + Asimov Significance (+ FitDiagnostics unless
#        --sig-only), with the strategy-0 + robustHesse + robustFit method
#        and the zero-error-band guard from run_all.sh
#   5. significance summary                          -> plots_run2/
#   6. CR-only fits to DATA, all years' SRs masked   -> plots_run2/crdata_srasimov/cr_only/
#   7. hybrid cards: per-year make_hybrid_data.py at the step-6 norms,
#      then combineCards Y<year>=...                 -> cards_run2_crdata_srasimov/<cat>/
#   8. fits on the hybrid cards (q0 significance; shapes FD on combined)
#                                                    -> plots_run2/crdata_srasimov/
#
# Usage (lxplus, inside tmux):
#   ./run_run2_fits.sh                        # all 4 year-eras, all categories
#   ./run_run2_fits.sh --years="2018 2017"    # subset (>= 2 years)
#   ./run_run2_fits.sh --jobs=2 --sig-only    # significances only, no FitDiag
#   ./run_run2_fits.sh --cards-only           # card producers only: steps 1-3
#                                             # + 6-7 (CR-only fits, hybrid
#                                             # cards); no other fit. Add
#                                             # --skip-crdata for Asimov only.
#   ./run_run2_fits.sh --tag=flat6            # binning variant: reads
#       histograms/histograms_cr_<y>_flat6.root (run_all.sh --tag=flat6
#       output) and writes cards_run2_flat6/, cards_run2_input_<y>_flat6/,
#       cards_run2_crdata_srasimov_flat6/, plots_run2_flat6/, logs_run2_flat6/
#   ./run_run2_fits.sh --crdata-only          # cards + CR-data flow only
#   ./run_run2_fits.sh --skip-crdata          # MC-Asimov fits only
#   ./run_run2_fits.sh --fd-shards=0          # FitDiagnostics unsharded
#   ./run_run2_fits.sh --fd-shards-combined=8 # more shards for the 4x card
set -eo pipefail

VBSFIT_DIR="/eos/user/v/vslokenb/vbs_semilep/sensitivities/VBSfit"
MASS=125

YEARS="2018 2017 2016_PreVFP 2016_PostVFP"
CATEGORIES="resolved_mu resolved_e boosted_mu boosted_e combined"
JOBS=2
SIG_ONLY=0
CARDS_ONLY=0
TAG=""
# --allow-lumi-fallback: build cards even for years missing a
# LUMI_UNC_BY_YEAR entry, using the 2018 placeholder value. The resulting
# lumi_<year> constraints are WRONG for those years -- structure checks and
# timing studies only, never quotable numbers.
LUMI_FLAG="--require-lumi"

# Fit method settings, matching run_all.sh (see its history comments: plain
# HESSE cannot produce an acceptable covariance on these cards; judge fits
# by values and errors, not status words).
FIT_STRATEGY=0
FD_SHAPES_NTOYS=200
FD_RRANGE="--rMin -2 --rMax 2"

# Sharded band sampling (the run_all.sh --fd-shards speed-up): the
# --numToysForShapes loop is single-threaded inside combine (~42 s/toy on a
# 12-channel card, 2x200 toys = ~4.7h per fit). run_fd_shapes_sharded.sh runs
# K combine jobs that redo the IDENTICAL fit with different seeds and
# FD_SHAPES_NTOYS/K toys each; python/merge_fd_shapes.py pools the bands and
# passes the fit results through from shard 0 (aborting if any shard's fit
# differs). Sized to run_all.sh's proven load of 8 concurrent combine
# processes on a 12-channel card: each per-category Run-2 card is 12
# channels, and JOBS=2 categories x 4 shards = 8. The 48-channel combined
# card runs alone (the queue drains first) with its own count. 0 = the
# single inline FitDiagnostics call.
FD_SHAPES_SHARDS=4
FD_SHAPES_SHARDS_COMBINED=4

# CR-data flow (steps 6-8, the Run-2 version of run_all.sh's 5c-5e /
# crdata_srasimov): CR-only fits to REAL DATA with every year's SRs masked,
# hybrid cards (CR = data, SR = MC pseudo-data at those norms), fits on them.
RUN_CRDATA=1
RUN_MCFITS=1
INJECT_SIGNAL=1.0
CRFIT_MINOS="--minos all"
SIG_MINIMIZER="--cminDefaultMinimizerStrategy 2 --cminFallbackAlgo Minuit2,Migrad,2:0.1 --cminFallbackAlgo Minuit2,Migrad,1:0.1"

for arg in "$@"; do
    case "${arg}" in
        --years=*)      YEARS="${arg#*=}" ;;
        --categories=*) CATEGORIES="${arg#*=}" ;;
        --jobs=*)       JOBS="${arg#*=}" ;;
        --sig-only)     SIG_ONLY=1 ;;
        --allow-lumi-fallback) LUMI_FLAG="" ;;
        --cards-only)   CARDS_ONLY=1 ;;
        --tag=*)        TAG="${arg#*=}" ;;
        --fd-shards=*)  FD_SHAPES_SHARDS="${arg#*=}" ;;
        --skip-crdata)  RUN_CRDATA=0 ;;
        --crdata-only)  RUN_MCFITS=0 ;;
        --fd-shards-combined=*) FD_SHAPES_SHARDS_COMBINED="${arg#*=}" ;;
        *) echo "Unknown option: ${arg}"; exit 1 ;;
    esac
done

for _n in "${FD_SHAPES_SHARDS}" "${FD_SHAPES_SHARDS_COMBINED}"; do
    case "${_n}" in
        ''|*[!0-9]*) echo "Bad --fd-shards value '${_n}' (integer, 0 = unsharded)"; exit 1 ;;
    esac
done

# --- CMSSW setup (for combine) ---
source /cvmfs/cms.cern.ch/cmsset_default.sh 2>/dev/null || true
cd "${VBSFIT_DIR}/CMSSW_14_1_0_pre4/src"
eval $(scramv1 runtime -sh)
cd "${VBSFIT_DIR}"

# The combined Run-2 card (48 channels x O(130) shape nuisances) overflows
# the default 8 MB stack inside text2workspace's recursive RooFit model
# building -- it segfaults mid-autoMCStats. The per-category cards fit; the
# 4x card needs a bigger stack.
ulimit -s unlimited 2>/dev/null || ulimit -s 65532 2>/dev/null || true

# --- Apptainer environment (for the uproot card-making step) ---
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

# The card maker must be the updated one: an older copy without
# --require-lumi makes argparse exit 2 inside the tee pipe and, under
# set -eo pipefail, the whole script dies right after the first card log
# with the real error buried at its end.
if ! grep -q -- "--require-lumi" python/make_datacards.py; then
    echo "ERROR: python/make_datacards.py has no --require-lumi support --"
    echo "       install the updated make_datacards.py first."
    exit 1
fi

case "${TAG}" in
    *[!A-Za-z0-9_-]*) echo "Bad --tag '${TAG}' (letters, digits, _ and - only)"; exit 1 ;;
esac
# Same convention as run_all.sh's RUNTAG (<year>_<tag>): a variant reads its
# own per-year histograms and every output tree carries the tag, so variants
# never overwrite each other or the nominal cards_run2/.
SFX="${TAG:+_${TAG}}"
OUT_CARDS="${VBSFIT_DIR}/cards_run2${SFX}"
OUT_PLOTS="${VBSFIT_DIR}/plots_run2${SFX}"
LOG_DIR="${VBSFIT_DIR}/logs_run2${SFX}"
mkdir -p "${OUT_CARDS}" "${OUT_PLOTS}" "${LOG_DIR}"

# ROOT cross-protocol redirect guard (see run_all.sh): a file written via the
# EOS FUSE mount can be opened by combine through xrootd before the flush has
# committed. Wait until the xrootd view matches the local file.
wait_eos_xrootd_sync() {
    local f="$1"
    if [ ! -f "${f}" ]; then
        echo "ERROR: wait_eos_xrootd_sync: missing file ${f}"
        exit 1
    fi
    local url size_local i
    url=$(getfattr --only-values -n eos.url.xroot "${f}" 2>/dev/null) || url=""
    if [ -z "${url}" ]; then
        return 0   # not on EOS: nothing to check
    fi
    # The xattr can still carry the file's CREATION name after a rename:
    # make_datacards.py writes histograms_decorrelated.root.tmp and
    # os.replace()s it, and the FUSE mount then keeps reporting the .tmp URL
    # -- probing that would fail all 60 rounds on a file that no longer
    # exists. A rename here never changes the directory, so keep the URL's
    # host/directory and put the real file name back.
    url="${url%%\?*}"
    url="${url%/*}/$(basename "${f}")"
    size_local=$(stat -c %s "${f}")
    # Probe through the SAME client ROOT/combine will use: TFile::Open on the
    # xrootd URL. xrdfs stat is NOT used -- on lxplus it cannot always
    # authenticate where combine can (seen in the binning scan), and a barrier
    # that cannot measure is a barrier that silently lets the truncated-read
    # race through (seen again on the hybrid topology cards).
    for i in $(seq 1 60); do
        if python3 - "${url}" "${size_local}" <<'PYEOF'
import sys
import ROOT
ROOT.gErrorIgnoreLevel = ROOT.kFatal
url, want = sys.argv[1], int(sys.argv[2])
try:
    f = ROOT.TFile.Open(url)
except OSError:     # PyROOT raises instead of returning null: just retry
    sys.exit(1)
ok = bool(f) and not f.IsZombie() and f.GetSize() == want
if f:
    f.Close()
sys.exit(0 if ok else 1)
PYEOF
        then
            return 0
        fi
        sleep 2
    done
    echo "ERROR: xrootd view of ${f}"
    echo "       is still truncated or unreadable after 120s (local size:"
    echo "       ${size_local}). Combine would read it truncated through the"
    echo "       cross-protocol redirect. Check EOS health, then rerun."
    exit 1
}

run_combine_logged() {
    local logf="$1"; shift
    if ! stdbuf -oL -eL combine "$@" > "${logf}" 2>&1; then
        echo "ERROR: combine failed -- last 20 lines of ${logf}:"
        tail -20 "${logf}"
        return 1
    fi
    tail -3 "${logf}"
}

check_band_saved() {
    local logf="$1"
    if grep -q "saveWithUncertainties will be ignored" "${logf}"; then
        echo "ERROR: combine ignored --saveWithUncertainties in ${logf}"
        grep -m1 "saveWithUncertainties will be ignored" "${logf}"
        return 1
    fi
}

# Abort at card-building time if any shapes file a card references does not
# exist (absolute paths checked as-is; relative ones against the card's dir).
check_shapes_resolve() {
    local card="$1" dir f missing=0
    dir=$(dirname "${card}")
    while read -r f; do
        case "${f}" in
            /*) [ -f "${f}" ] || { echo "ERROR: shapes file not found: ${f} (referenced by ${card})"; missing=1; } ;;
            *)  [ -f "${dir}/${f}" ] || { echo "ERROR: shapes file not found: ${dir}/${f} (referenced by ${card})"; missing=1; } ;;
        esac
    done < <(awk '$1=="shapes" {for(i=2;i<=NF;i++) if ($i ~ /\.root$/) {print $i; break}}' "${card}" | sort -u)
    [ "${missing}" = "0" ] || exit 1
}

echo "========================================"
echo "Run-2 cross-year combination"
echo "  Years:      ${YEARS}"
echo "  Categories: ${CATEGORIES}"
echo "  Fits:       Significance$( [ "${SIG_ONLY}" = "1" ] || echo ' + FitDiagnostics' )  (${JOBS} parallel)"
echo "  Cards:      ${OUT_CARDS}"
echo "  Output:     ${OUT_PLOTS}"
echo "========================================"

# -------------------------------------------------------------------
# Step 1: per-year input cards with the cross-year naming scheme
# -------------------------------------------------------------------
AVAILABLE_YEARS=""
for y in ${YEARS}; do
    hist="histograms/histograms_cr_${y}${SFX}.root"
    cfg="config/inputs_${y}.yaml"
    if [ ! -f "${hist}" ] || [ ! -f "${cfg}" ]; then
        echo "  [skip] ${y}: missing ${hist} or ${cfg} (run ./run_all.sh --year=${y}${TAG:+ --tag=${TAG}} first)"
        continue
    fi
    echo ""
    echo "--- Step 1: input cards for ${y} (--decorrelate-years none) ---"
    rm -rf "${VBSFIT_DIR}/cards_run2_input_${y}${SFX}"   # never combine stale cards
    if ! pyrun python3 python/make_datacards.py \
            --histfile "${hist}" \
            --config "${cfg}" \
            --year "${y}" \
            --outdir "cards_run2_input_${y}${SFX}" \
            --decorrelate-years none \
            ${LUMI_FLAG} \
            2>&1 | tee "${LOG_DIR}/make_cards_${y}.log"; then
        echo ""
        echo "ERROR: card building FAILED for ${y} -- last 5 lines of" \
             "${LOG_DIR}/make_cards_${y}.log:"
        tail -5 "${LOG_DIR}/make_cards_${y}.log" | sed 's/^/    /'
        echo "If it says 'no luminosity uncertainty set', fill in this"
        echo "year's value in LUMI_UNC_BY_YEAR (python/make_datacards.py)."
        echo "To proceed anyway with the WRONG 2018 placeholder (structure"
        echo "tests only, numbers not quotable): --allow-lumi-fallback"
        exit 1
    fi
    if [ -f "cards_run2_input_${y}${SFX}/histograms_decorrelated.root" ]; then
        wait_eos_xrootd_sync "${VBSFIT_DIR}/cards_run2_input_${y}${SFX}/histograms_decorrelated.root"
    fi
    AVAILABLE_YEARS="${AVAILABLE_YEARS} ${y}"
done
AVAILABLE_YEARS="${AVAILABLE_YEARS# }"
N_YEARS=$(echo "${AVAILABLE_YEARS}" | wc -w)
if [ "${N_YEARS}" -lt 2 ]; then
    echo "ERROR: need input cards for at least 2 years, have: '${AVAILABLE_YEARS}'"
    exit 1
fi
echo ""
echo "Combining year-eras: ${AVAILABLE_YEARS}"

# -------------------------------------------------------------------
# Step 2: cross-year card per category. The Y<year>= labels make
# combineCards prefix every bin with its year, which the correlation
# checker and the per-year channel bookkeeping both rely on. Nuisances
# correlate purely by name: the scheme set in step 1 carries through.
# -------------------------------------------------------------------
for cat in ${CATEGORIES}; do
    inputs=()
    for y in ${AVAILABLE_YEARS}; do
        # ABSOLUTE input paths: combineCards rewrites each shapes line by
        # prefixing the input card's directory exactly as given here, so
        # relative inputs would produce a combined card whose shapes paths
        # only resolve from this cwd -- and step 4 cd's into the card dir.
        card="${VBSFIT_DIR}/cards_run2_input_${y}${SFX}/${cat}/datacard.txt"
        if [ ! -f "${card}" ]; then
            echo "ERROR: missing ${card}"
            exit 1
        fi
        inputs+=("Y${y}=${card}")
    done
    mkdir -p "${OUT_CARDS}/${cat}"
    echo "--- Step 2: ${cat}: combineCards over ${N_YEARS} year-eras ---"
    combineCards.py "${inputs[@]}" > "${OUT_CARDS}/${cat}/datacard.txt"
    check_shapes_resolve "${OUT_CARDS}/${cat}/datacard.txt"
done

# -------------------------------------------------------------------
# Step 3: verify the correlation scheme mechanically; abort on violation
# -------------------------------------------------------------------
echo ""
for cat in ${CATEGORIES}; do
    python3 python/check_run2_correlations.py \
        --card "${OUT_CARDS}/${cat}/datacard.txt" \
        --years "${AVAILABLE_YEARS}"
done

if [ "${CARDS_ONLY}" = "1" ]; then
    if [ "${RUN_CRDATA}" != "1" ]; then
        echo ""
        echo "Cards built and checked (--cards-only --skip-crdata). Fits not run."
        exit 0
    fi
    RUN_MCFITS=0     # straight on to steps 6-7 (hybrid cards); step 8 skipped
fi

# -------------------------------------------------------------------
# Step 4: fits per category, JOBS at a time
# -------------------------------------------------------------------
# Shard count for a category: the 48-channel combined card has its own.
shards_for() {
    if [ "$1" = "combined" ]; then echo "${FD_SHAPES_SHARDS_COMBINED}"
    else echo "${FD_SHAPES_SHARDS}"; fi
}

# Shape-saving FitDiagnostics, sharded when the helpers are installed.
# $1 = workspace, $2 = output dir, $3 = combine --name, $4 = toy options
# (passed EXPLICITLY: "" = fit the card's own dataset, i.e. the hybrid;
# omitting it would silently mean Asimov), $5 = shards (0 = inline).
# Output: $2/fitDiagnostics$3.root in both modes.
run2_fd_shapes() {
    local ws="$1" outdir="$2" name="$3" toys="$4" shards="$5"
    mkdir -p "${outdir}"
    if [ "${shards}" -gt 0 ] \
        && [ -f "${VBSFIT_DIR}/run_fd_shapes_sharded.sh" ] \
        && [ -f "${VBSFIT_DIR}/python/merge_fd_shapes.py" ]; then
        echo "  (sharded: ${FD_SHAPES_NTOYS} band toys over ${shards} combine jobs)"
        # Same fit options as the inline call below (the sharded driver
        # mirrors run_all.sh's: strategy 0, robustHesse/robustFit, the same
        # r range); it checks every shard log for the band and refuses
        # partial merges.
        bash "${VBSFIT_DIR}/run_fd_shapes_sharded.sh" \
            --card="${ws}" \
            --outdir="${outdir}" \
            --name="${name}" \
            --ntoys="${FD_SHAPES_NTOYS}" \
            --shards="${shards}" \
            --toy-opts="${toys}" || {
            echo "ERROR: sharded FitDiagnostics failed for ${name}" \
                 "(rerun with --fd-shards=0 for the inline call)."
            return 1
        }
    else
        if [ "${shards}" -gt 0 ]; then
            echo "  [warn] sharding requested but run_fd_shapes_sharded.sh /"
            echo "         python/merge_fd_shapes.py not installed -- running unsharded."
        fi
        ( cd "${outdir}" && \
          run_combine_logged "fitdiag${name}.log" -M FitDiagnostics "${ws}" \
            -m ${MASS} ${toys} \
            --saveShapes --saveWithUncertainties \
            --numToysForShapes ${FD_SHAPES_NTOYS} \
            --cminDefaultMinimizerStrategy ${FIT_STRATEGY} \
            --robustHesse 1 --robustFit 1 ${FD_RRANGE} \
            -n "${name}" && \
          check_band_saved "fitdiag${name}.log" ) || return 1
    fi
    wait_eos_xrootd_sync "${outdir}/fitDiagnostics${name}.root"
}

# r and every norm_* from a FitDiagnostics fit_s. $1 = file, $2 = title.
print_run2_norms() {
    python3 - "$1" "$2" <<'PYEOF' || true
import sys
import ROOT
ROOT.gROOT.SetBatch(True)
f = ROOT.TFile.Open(sys.argv[1])
fr = f.Get('fit_s')
if fr:
    pars = fr.floatParsFinal()
    rows = []
    for i in range(pars.getSize()):
        p = pars.at(i)
        if p.GetName().startswith(('norm_top', 'norm_wjet')) or p.GetName() == 'r':
            rows.append(f"  {p.GetName():<24} = {p.getVal():+.4f} +/- {p.getError():.4f}")
    print(sys.argv[2] + ':')
    for r in sorted(rows):
        print(r)
PYEOF
}

fit_one_category() {
    local cat="$1"
    local dir="${OUT_CARDS}/${cat}"
    cd "${dir}"

    text2workspace.py datacard.txt -o workspace.root -m ${MASS} \
        > t2w.log 2>&1 || {
        echo "ERROR: text2workspace failed for ${cat} -- tail of t2w.log:"
        tail -10 t2w.log
        return 1
    }
    wait_eos_xrootd_sync "${dir}/workspace.root"

    echo "--- Expected significance (MC Asimov, Run 2): ${cat} ---"
    run_combine_logged sig.log -M Significance workspace.root \
        -m ${MASS} -t -1 --expectSignal 1 ${SIG_MINIMIZER} \
        -n "_run2_${cat}" || return 1
    grep -h "Significance:" sig.log \
        | sed "s/^/${cat}: /" >> "${OUT_PLOTS}/significances_run2_m${MASS}.txt"

    if [ "${SIG_ONLY}" != "1" ]; then
        echo "--- FitDiagnostics (MC Asimov, Run 2): ${cat} ---"
        run2_fd_shapes "${dir}/workspace.root" "${dir}" "_run2_${cat}" \
            "-t -1 --expectSignal 1" "$(shards_for "${cat}")" || return 1
        print_run2_norms "${dir}/fitDiagnostics_run2_${cat}.root" \
            "Run-2 correlated normalizations (fit_s, MC Asimov)"
    fi
    cd "${VBSFIT_DIR}"
}

FAILED=""
if [ "${RUN_MCFITS}" = "1" ]; then
echo ""
: > "${OUT_PLOTS}/significances_run2_m${MASS}.txt"
# Success is judged by per-category .ok marker files, NOT by per-pid wait:
# the throttle's 'wait -n' reaps whichever job finishes first, after which
# 'wait $pid' on that job errors ("not a child") and a SUCCESSFUL category
# would be reported as failed.
for cat in ${CATEGORIES}; do
    if [ "${cat}" = "combined" ]; then
        # The combined card is ~4x any per-category one: never let its
        # text2workspace/FitDiagnostics share the user memory cgroup with
        # another fit job -- drain the queue and run it alone.
        wait || true
    fi
    while [ "$(jobs -rp | wc -l)" -ge "${JOBS}" ]; do
        wait -n || true
    done
    echo "  launching fits: ${cat}  (log: ${LOG_DIR}/fit_${cat}.log)"
    rm -f "${LOG_DIR}/fit_${cat}.ok"
    { fit_one_category "${cat}" > "${LOG_DIR}/fit_${cat}.log" 2>&1 \
        && touch "${LOG_DIR}/fit_${cat}.ok"; } &
done
wait || true

for cat in ${CATEGORIES}; do
    if [ ! -f "${LOG_DIR}/fit_${cat}.ok" ]; then
        FAILED="${FAILED} ${cat}"
        echo "  [FAIL] ${cat} -- last 15 lines of its log:"
        tail -15 "${LOG_DIR}/fit_${cat}.log" | sed 's/^/    /'
    else
        echo "  [done] ${cat}"
    fi
done
fi   # RUN_MCFITS

# -------------------------------------------------------------------
# Steps 6-8: CR DATA -- the Run-2 version of run_all.sh's 5c-5e
# (crdata_srasimov). Same method, same settings:
#   6. CR-only FitDiagnostics on REAL DATA, every year's SR masked via
#      --channel-masks, r + all constrained nuisances frozen, only the
#      shared norm_* float (--minos all, strategy 0, robustHesse).
#   7. Hybrid cards. make_hybrid_data.py takes ONE shapes file per card,
#      so the hybrid is built per year on cards_run2_input_<y>/<cat> (same
#      shared norm names as the Run-2 card, so the step-6 norms apply
#      verbatim; its blinding check runs per year) and the per-year hybrids
#      are combined with the same Y<year>= labels as step 2.
#   8. Fits on the hybrid cards: no -t, no --expectSignal (the dataset is
#      baked in). Significance from a shapeless FitDiagnostics,
#      q0 = 2*(NLL_b - NLL_sb), as in run_all.sh (-M Significance once
#      reported 11.7 for a true 4.2 on a hybrid card). Shape-saving FD on
#      the combined hybrid, sharded like step 4.
# -------------------------------------------------------------------
CR_R2_DIR="${OUT_PLOTS}/crdata_srasimov/cr_only"
CRDATA_CARDS_R2="${VBSFIT_DIR}/cards_run2_crdata_srasimov${SFX}"
CRDATA_OUT_R2="${OUT_PLOTS}/crdata_srasimov"
HYBRID_SCRIPT="${VBSFIT_DIR}/python/make_hybrid_data.py"

# Comma list of mask_<bin> for every bin holding a signal process (index
# <= 0), i.e. every year's SR -- derived from the card, never hardcoded.
run2_sr_masks() {
    python3 - "$1" "${VBSFIT_DIR}/python" <<'PYEOF'
import sys
sys.path.insert(0, sys.argv[2])
from make_hybrid_data import Card
bins = Card(sys.argv[1]).signal_bins()
if not bins:
    sys.exit("ERROR: no signal-region bin found in %s" % sys.argv[1])
print(",".join("mask_" + b for b in bins))
PYEOF
}

# Blinding guard: combine only WARNS on an unknown mask name and then fits
# that SR with real data. Abort instead.
run2_check_masks() {
    python3 - "$1" "$2" <<'PYEOF'
import sys
import ROOT
ROOT.gErrorIgnoreLevel = ROOT.kError
f = ROOT.TFile.Open(sys.argv[1])
w = f.Get("w")
if not w:
    sys.exit("ERROR: no RooWorkspace 'w' in %s" % sys.argv[1])
missing = [m for m in sys.argv[2].split(",") if not w.var(m)]
if missing:
    sys.exit("ERROR: mask parameter(s) not in workspace: %s" % ", ".join(missing))
print("  mask check OK (%d SR bins masked)" % len(sys.argv[2].split(",")))
PYEOF
}

run2_cr_fit() {
    local cat="$1"
    local card="${OUT_CARDS}/${cat}/datacard.txt"
    local outdir="${CR_R2_DIR}/${cat}"
    local ws="${outdir}/workspace_crmask.root"
    local masks y set_masks
    mkdir -p "${outdir}"
    masks=$(run2_sr_masks "${card}") || return 1
    for y in ${AVAILABLE_YEARS}; do
        case ",${masks}" in
            *",mask_Y${y}_"*) ;;
            *) echo "ERROR: ${cat}: no SR mask for ${y} (${masks}) -- refusing to fit (would unblind)."
               return 1 ;;
        esac
    done
    echo "  SR masks: ${masks}"
    rm -f "${ws}"
    ( cd "${OUT_CARDS}/${cat}" && \
      text2workspace.py datacard.txt --channel-masks -o "${ws}" -m ${MASS} ) \
        > "${outdir}/t2w.log" 2>&1 || {
        echo "ERROR: text2workspace --channel-masks failed for ${cat}:"
        tail -10 "${outdir}/t2w.log"
        return 1
    }
    wait_eos_xrootd_sync "${ws}"
    run2_check_masks "${ws}" "${masks}" || return 1
    set_masks=$(echo "${masks}" | tr ',' '\n' | sed 's/$/=1/' | paste -sd, -)
    ( cd "${outdir}" && \
      run_combine_logged crfit.log -M FitDiagnostics -d "${ws}" -m ${MASS} \
        --setParameters "${set_masks}" \
        --freezeParameters "r,${masks},allConstrainedNuisances" \
        ${CRFIT_MINOS} \
        --cminDefaultMinimizerStrategy ${FIT_STRATEGY} \
        --robustHesse 1 \
        --name "_cronly_${cat}" ) || return 1
    [ -f "${outdir}/fitDiagnostics_cronly_${cat}.root" ] || {
        echo "ERROR: ${cat}: CR-only fit wrote no fitDiagnostics file."
        return 1
    }
    wait_eos_xrootd_sync "${outdir}/fitDiagnostics_cronly_${cat}.root"
}

run2_build_hybrid() {
    local cat="$1" setpars="$2"
    local base="${CRDATA_CARDS_R2}/${cat}"
    local inputs=() y src out
    [ -n "${cat}" ] || return 1
    rm -rf "${base}"          # never combine a stale per-year hybrid
    mkdir -p "${base}"
    for y in ${AVAILABLE_YEARS}; do
        src="${VBSFIT_DIR}/cards_run2_input_${y}${SFX}/${cat}/datacard.txt"
        out="${base}/Y${y}"
        [ -f "${src}" ] || { echo "ERROR: missing ${src}"; return 1; }
        echo "  -- ${cat} / ${y}"
        python3 "${HYBRID_SCRIPT}" \
            --datacard "${src}" \
            --norms "${setpars}" \
            --inject-signal "${INJECT_SIGNAL}" \
            --mass ${MASS} \
            --outdir "${out}" || {
            echo "ERROR: make_hybrid_data.py failed for ${cat} ${y}"
            return 1
        }
        if [ ! -s "${out}/datacard.txt" ] || [ ! -s "${out}/histograms_hybrid.root" ]; then
            echo "ERROR: hybrid build left no datacard/shapes file in ${out}"
            return 1
        fi
        wait_eos_xrootd_sync "${out}/histograms_hybrid.root"
        inputs+=("Y${y}=${out}/datacard.txt")
    done
    combineCards.py "${inputs[@]}" > "${base}/datacard.txt" || {
        echo "ERROR: combineCards.py failed for the ${cat} hybrid"
        rm -f "${base}/datacard.txt"
        return 1
    }
    ( check_shapes_resolve "${base}/datacard.txt" ) || return 1
    python3 python/check_run2_correlations.py \
        --card "${base}/datacard.txt" --years "${AVAILABLE_YEARS}" || return 1
}

run2_hybrid_fit() {
    local cat="$1"
    local dir="${CRDATA_CARDS_R2}/${cat}"
    cd "${dir}"
    text2workspace.py datacard.txt -o workspace.root -m ${MASS} > t2w.log 2>&1 || {
        echo "ERROR: text2workspace failed for the ${cat} hybrid -- tail of t2w.log:"
        tail -10 t2w.log
        return 1
    }
    wait_eos_xrootd_sync "${dir}/workspace.root"

    echo "--- Significance (hybrid, Run 2): ${cat} ---"
    run_combine_logged sig_hybrid.log -M FitDiagnostics workspace.root -m ${MASS} \
        --cminDefaultMinimizerStrategy ${FIT_STRATEGY} --robustFit 1 ${FD_RRANGE} \
        -n "_sig_${cat}" || return 1
    python3 - "${dir}/fitDiagnostics_sig_${cat}.root" "${cat}" \
        > "${dir}/significance_hybrid.txt" <<'PYEOF'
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
        lo, hi = abs(p.getErrorLo()), abs(p.getErrorHi())
        err = ("+/- %.4f (Hessian)" % p.getError() if lo == 0.0 or hi == 0.0
               else "-%.4f/+%.4f" % (lo, hi))
        print("%s: r = %.4f %s" % (target, rhat, err))
    norms = [fr.floatParsFinal().at(i) for i in range(fr.floatParsFinal().getSize())]
    for q in sorted(norms, key=lambda v: v.GetName()):
        if q.GetName().startswith("norm_"):
            print("%s:   %-22s = %.4f +/- %.4f" % (target, q.GetName(), q.getVal(), q.getError()))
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
    cat "${dir}/significance_hybrid.txt"

    if [ "${cat}" = "combined" ] && [ "${SIG_ONLY}" != "1" ]; then
        echo "--- FitDiagnostics (hybrid, Run 2): combined ---"
        # 4th argument EMPTY, not omitted: the dataset is the hybrid one.
        run2_fd_shapes "${dir}/workspace.root" "${CRDATA_OUT_R2}/fitdiagnostics" \
            "_hybrid_run2" "" "$(shards_for combined)" || return 1
        print_run2_norms "${CRDATA_OUT_R2}/fitdiagnostics/fitDiagnostics_hybrid_run2.root" \
            "Run-2 normalizations constrained by CR DATA (fit_s)" \
            | tee "${CRDATA_OUT_R2}/postfit_norms_combined.txt"
    fi
    cd "${VBSFIT_DIR}"
}

CRDATA_BUILT=""
if [ "${RUN_CRDATA}" = "1" ]; then
    [ -f "${HYBRID_SCRIPT}" ] || { echo "ERROR: ${HYBRID_SCRIPT} not found."; exit 1; }
    mkdir -p "${CR_R2_DIR}" "${CRDATA_CARDS_R2}" "${CRDATA_OUT_R2}"
    CR_NORMS_FILE="${CR_R2_DIR}/cr_only_norms.txt"
    {
        echo "Run-2 CR-only fits to DATA, all years' SRs masked (--channel-masks)"
        echo "Years: ${AVAILABLE_YEARS}"
        echo "Generated: $(date)"
        echo "========================================================"
    } > "${CR_NORMS_FILE}"

    echo ""
    echo "========================================"
    echo "Steps 6-7: Run-2 CR-only data fits + hybrid cards"
    echo "========================================"
    for cat in ${CATEGORIES}; do
        echo ""
        echo "--- Step 6: CR-only fit to data: ${cat} ---"
        if ! run2_cr_fit "${cat}" > "${LOG_DIR}/crfit_${cat}.log" 2>&1; then
            echo "  [FAIL] ${cat} -- last 15 lines of ${LOG_DIR}/crfit_${cat}.log:"
            tail -15 "${LOG_DIR}/crfit_${cat}.log" | sed 's/^/    /'
            FAILED="${FAILED} crfit_${cat}"
            continue
        fi
        # read_cr_norms refuses (nonzero, nothing on stdout) on a missing,
        # zero-error or range-pinned norm, so a bad fit skips this target
        # instead of building pseudo-data at 1.0.
        if ! setpars=$(python3 python/read_cr_norms.py \
                "${CR_R2_DIR}/${cat}/fitDiagnostics_cronly_${cat}.root"); then
            echo "  [FAIL] ${cat}: CR-only norms not usable (see read_cr_norms output above)"
            FAILED="${FAILED} crnorms_${cat}"
            continue
        fi
        echo "  norms: ${setpars}"
        echo "${cat}: ${setpars}" >> "${CR_NORMS_FILE}"

        echo "--- Step 7: hybrid card: ${cat} ---"
        if ! run2_build_hybrid "${cat}" "${setpars}" > "${LOG_DIR}/hybrid_${cat}.log" 2>&1; then
            echo "  [FAIL] ${cat} -- last 15 lines of ${LOG_DIR}/hybrid_${cat}.log:"
            tail -15 "${LOG_DIR}/hybrid_${cat}.log" | sed 's/^/    /'
            FAILED="${FAILED} hybrid_${cat}"
            continue
        fi
        grep "BLINDING CHECK" "${LOG_DIR}/hybrid_${cat}.log" | sed 's/^/  /' || true
        CRDATA_BUILT="${CRDATA_BUILT} ${cat}"
    done

    if [ "${CARDS_ONLY}" = "1" ]; then
        echo ""
        echo "[--cards-only] done. Hybrid cards built:${CRDATA_BUILT}"
        echo "  Asimov cards:  ${OUT_CARDS}/<category>/datacard.txt"
        echo "  Hybrid cards:  ${CRDATA_CARDS_R2}/<category>/datacard.txt"
        echo "  CR-only norms: ${CR_R2_DIR}/cr_only_norms.txt"
        [ -z "${FAILED}" ] || { echo "  FAILED:${FAILED}"; exit 1; }
        exit 0
    fi

    echo ""
    echo "========================================"
    echo "Step 8: fits on the Run-2 hybrid cards (CR data + SR Asimov)"
    echo "========================================"
    for cat in ${CRDATA_BUILT}; do
        if [ "${cat}" = "combined" ]; then
            wait || true      # the 4x card runs alone, as in step 4
        fi
        while [ "$(jobs -rp | wc -l)" -ge "${JOBS}" ]; do
            wait -n || true
        done
        echo "  launching hybrid fits: ${cat}  (log: ${LOG_DIR}/hybridfit_${cat}.log)"
        rm -f "${LOG_DIR}/hybridfit_${cat}.ok"
        { run2_hybrid_fit "${cat}" > "${LOG_DIR}/hybridfit_${cat}.log" 2>&1 \
            && touch "${LOG_DIR}/hybridfit_${cat}.ok"; } &
    done
    wait || true

    CRSENS_FILE="${CRDATA_OUT_R2}/significances_crdata_run2_m${MASS}.txt"
    {
        echo "Run-2 significances on the hybrid dataset"
        echo "  control regions : REAL DATA (all years)"
        echo "  signal regions  : MC expectation at the step-6 CR-fit norms,"
        echo "                    signal injected at r = ${INJECT_SIGNAL}"
        echo "  the norm_* rateParams float in the fit; no -t, no --expectSignal"
        echo "Generated: $(date)"
        echo "========================================================"
    } > "${CRSENS_FILE}"
    for cat in ${CRDATA_BUILT}; do
        if [ -f "${LOG_DIR}/hybridfit_${cat}.ok" ]; then
            echo "  [done] hybrid ${cat}"
            { echo ""; cat "${CRDATA_CARDS_R2}/${cat}/significance_hybrid.txt"; } >> "${CRSENS_FILE}"
        else
            FAILED="${FAILED} hybridfit_${cat}"
            echo "  [FAIL] hybrid ${cat} -- last 15 lines of its log:"
            tail -15 "${LOG_DIR}/hybridfit_${cat}.log" | sed 's/^/    /'
        fi
    done
fi

# -------------------------------------------------------------------
# Step 5: summary
# -------------------------------------------------------------------
echo ""
echo "==================================================================="
echo "Run-2 combination summary (years: ${AVAILABLE_YEARS})"
echo "==================================================================="
echo "Expected significances (MC Asimov, -t -1 --expectSignal 1):"
sed 's/^/  /' "${OUT_PLOTS}/significances_run2_m${MASS}.txt" 2>/dev/null \
    || echo "  (none recorded)"
echo ""
echo "Cards:            ${OUT_CARDS}/<category>/datacard.txt"
echo "Fit logs/results: ${OUT_CARDS}/<category>/  and  ${LOG_DIR}/"
if [ "${SIG_ONLY}" != "1" ]; then
    echo "Correlated norms: grep 'norm_' ${LOG_DIR}/fit_<category>.log"
fi
if [ "${RUN_CRDATA}" = "1" ]; then
    echo ""
    echo "CR-data flow (CR = real data, SR = pseudo-data at the CR-fit norms):"
    echo "  CR-only norms:    ${CR_R2_DIR}/cr_only_norms.txt"
    sed 's/^/    /' "${CR_R2_DIR}/cr_only_norms.txt" 2>/dev/null | tail -n +5 || true
    echo "  Hybrid cards:     ${CRDATA_CARDS_R2}/<category>/datacard.txt"
    echo "  Significances:    ${CRDATA_OUT_R2}/significances_crdata_run2_m${MASS}.txt"
    grep -h "Significance:" ${CRDATA_CARDS_R2}/*/significance_hybrid.txt 2>/dev/null \
        | sed 's/^/    /' || true
fi

if [ -n "${FAILED}" ]; then
    echo ""
    echo "FAILED categories:${FAILED}"
    exit 1
fi
