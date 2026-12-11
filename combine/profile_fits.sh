#!/bin/bash
# profile_fits.sh -- find where the O(1 day) per-year fit pipeline goes.
#
# Uses EXISTING datacards (read-only: cards are referenced in place, every
# output lands in a tagged sandbox), times each cost component of the combine
# workflow in isolation, and extrapolates the measured unit costs to the full
# run_all.sh call graph. The output is a ranked table: estimated hours per
# pipeline bucket, so the bottleneck is named, not guessed.
#
# What is isolated, and why these stages:
#   t2w     text2workspace alone. run_all.sh passes datacard.txt directly to
#           combine for every Significance / FitDiagnostics call, so the model
#           is REBUILT inside every one of those ~20 calls. This stage prices
#           that hidden tax; if it is large, build workspaces once and fit the
#           .root instead.
#   fit0    FitDiagnostics, strategy 0, no robust options, no shapes: the
#           floor cost of one minimization pair (s+b and b-only) + Asimov gen.
#   rfit    + --robustFit 1            -> the robustFit increment.
#   rhesse  + --robustHesse 1          -> the robustHesse increment.
#   shapes  + --saveShapes --saveWithUncertainties --numToysForShapes N_SAMPLE
#           (default 20). The covariance-toy sampling is documented in
#           run_all.sh as DOMINATING the shape-saving fits (1000 toys ran 12h+
#           on the combined card) and is linear in the toy count; the per-toy
#           cost measured here is extrapolated to the production
#           FD_SHAPES_NTOYS=200 (prefit + postfit each get N toys).
#   sig     -M Significance with run_all's strategy-2 + fallback minimizer.
#   imp     combineTool.py -M Impacts: the initial fit, then --doFits on a
#           small --named sample -> per-nuisance cost, extrapolated to the
#           full nuisance count x 10 impacts runs (5 MC Asimov + 5 hybrid).
#   scan    MultiDimFit --algo grid on a few points -> per-scan-point cost,
#           extrapolated to the uncertainty breakdown (~17 scans x 61 points
#           per target x 5 targets, run_all steps 5b/5f).
#   plots   (when available) plot_stacked.py + plot_postfit.py through the
#           same apptainer image run_all uses, on the sandbox fit output.
#
# Everything heavy runs on the combined card AND one per-category card, so
# the extrapolation can price combined-card ops and channel-card ops
# separately (topology cards are counted at half a combined card).
#
# Usage (inside tmux on lxplus; sources the same CMSSW as run_all.sh):
#   ./profile_fits.sh                              # year 2018, untagged cards
#   ./profile_fits.sh --year=2017 --tag=flat6
#   ./profile_fits.sh --cards-dir=cards_crdata_srasimov_2018 --data-from-card
#   ./profile_fits.sh --categories="resolved_mu"   # skip the combined card
#   ./profile_fits.sh --timeout=7200               # cap any one stage at 2h
#   ./profile_fits.sh --report-only                # re-print from the TSV
#
# Expected profiler runtime: the rhesse and shapes stages on the combined
# card run at full production cost (that IS the measurement), so budget a few
# hours. Start with --categories="resolved_mu" for a fast first look.
#
# SAFE TO RUN while a standard-workflow iteration is going on another node:
# the cards are only read, and the sandbox (profile_fits_<year>[_<tag>]/) is
# a tagged tree nothing else writes to.
set -uo pipefail

VBSFIT_DIR="/eos/user/v/vslokenb/vbs_semilep/sensitivities/VBSfit"
MASS=125

YEAR="2018"
TAG=""
CARDS_DIR=""            # default: cards_cr_<RUNTAG>, set after arg parse
CATEGORIES="resolved_mu combined"
NTOYS_SAMPLE=20         # shape-band toys for the sample (production: 200)
NNAMED=5                # nuisances in the impacts --doFits sample
NPOINTS=7               # grid points in the breakdown scan sample
STAGE_TIMEOUT=14400     # seconds per stage; 0 = no limit. 124 in the table
                        # means the stage hit this cap (itself a finding).
DATA_OPTS="-t -1 --expectSignal 1"   # --data-from-card clears this (hybrid cards)
SANDBOX=""              # default: ${VBSFIT_DIR}/profile_fits_<RUNTAG>
WITH_PLOTS="auto"       # auto: on when the histfile + plot scripts exist
REPORT_ONLY=0
STAGES="t2w fit0 rfit rhesse shapes sig imp scan"   # --stages= to trim

for arg in "$@"; do
    case "${arg}" in
        --year=*)        YEAR="${arg#*=}" ;;
        --tag=*)         TAG="${arg#*=}" ;;
        --cards-dir=*)   CARDS_DIR="${arg#*=}" ;;
        --categories=*)  CATEGORIES="${arg#*=}" ;;
        --ntoys=*)       NTOYS_SAMPLE="${arg#*=}" ;;
        --nnamed=*)      NNAMED="${arg#*=}" ;;
        --npoints=*)     NPOINTS="${arg#*=}" ;;
        --timeout=*)     STAGE_TIMEOUT="${arg#*=}" ;;
        --sandbox=*)     SANDBOX="${arg#*=}" ;;
        --stages=*)      STAGES="${arg#*=}" ;;
        --data-from-card) DATA_OPTS="" ;;
        --with-plots)    WITH_PLOTS=1 ;;
        --no-plots)      WITH_PLOTS=0 ;;
        --report-only)   REPORT_ONLY=1 ;;
        *) echo "Unknown option: ${arg}"; exit 1 ;;
    esac
done

RUNTAG="${YEAR}${TAG:+_${TAG}}"
[ -n "${CARDS_DIR}" ] || CARDS_DIR="cards_cr_${RUNTAG}"
[ -n "${SANDBOX}" ]   || SANDBOX="${VBSFIT_DIR}/profile_fits_${RUNTAG}"
# Keep the sandbox clear of the card tree so nothing live is ever written to.
case "${SANDBOX}" in
    "${VBSFIT_DIR}/cards_"*|*"/cards_"*)
        echo "ERROR: refusing a sandbox inside a cards_* tree: ${SANDBOX}"
        exit 1 ;;
esac
RESULTS="${SANDBOX}/profile_results.tsv"

# run_all.sh production settings this must mirror (same values, same names).
FIT_STRATEGY=0
FD_RRANGE="--rMin -2 --rMax 2"
FD_SHAPES_NTOYS_PROD=200
SIG_MINIMIZER="--cminDefaultMinimizerStrategy 2 --cminFallbackAlgo Minuit2,Migrad,2:0.1 --cminFallbackAlgo Minuit2,Migrad,1:0.1"
BREAKDOWN_POINTS_PROD=61

# --- CMSSW setup (for combine), exactly as run_all.sh ---
source /cvmfs/cms.cern.ch/cmsset_default.sh 2>/dev/null || true
cd "${VBSFIT_DIR}/CMSSW_14_1_0_pre4/src" || { echo "ERROR: no CMSSW at ${VBSFIT_DIR}"; exit 1; }
eval $(scramv1 runtime -sh)
cd "${VBSFIT_DIR}"

# --- Apptainer environment (for the optional plotting stages) ---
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

HISTFILE_REL="histograms/histograms_cr_${RUNTAG}.root"
if [ "${WITH_PLOTS}" = "auto" ]; then
    if [ -f "${VBSFIT_DIR}/${HISTFILE_REL}" ] && [ -f "python/plot_postfit.py" ]; then
        WITH_PLOTS=1
    else
        WITH_PLOTS=0
    fi
fi

mkdir -p "${SANDBOX}"

# GNU time gives CPU and peak-RSS columns; without it only wall time is kept.
TIME_BIN=""
if /usr/bin/time -f '%e' true >/dev/null 2>&1; then
    TIME_BIN="/usr/bin/time"
fi

# One TSV row per stage. wall_s is always from date (robust); user/sys/rss
# come from GNU time when available. status 124 = hit --timeout.
record() {  # label stage wall user sys rss_mb status extra
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$@" >> "${RESULTS}"
}

# run_stage <card_label> <stage> <workdir> <extra_kv> -- command...
run_stage() {
    local label="$1" stage="$2" workdir="$3" extra="$4"; shift 4
    [ "$1" = "--" ] && shift
    local logdir="${SANDBOX}/${label}"
    mkdir -p "${logdir}"
    local logf="${logdir}/log_${stage}.log"
    local timef="${logdir}/log_${stage}.time"
    local tcmd=()
    [ "${STAGE_TIMEOUT}" -gt 0 ] 2>/dev/null && tcmd=(timeout -k 60 "${STAGE_TIMEOUT}")

    echo -n "  [${label}] ${stage} ... "
    local t0 t1 status user="" sys="" rss=""
    t0=$(date +%s)
    if [ -n "${TIME_BIN}" ]; then
        ( cd "${workdir}" && "${tcmd[@]}" ${TIME_BIN} -f '%e %U %S %M' -o "${timef}" \
            "$@" ) > "${logf}" 2>&1
        status=$?
        if [ -s "${timef}" ]; then
            # last line, in case the command itself wrote to the file's fd
            read -r _ user sys rss < <(tail -1 "${timef}") || true
            rss=$(( ${rss:-0} / 1024 ))
        fi
    else
        ( cd "${workdir}" && "${tcmd[@]}" "$@" ) > "${logf}" 2>&1
        status=$?
    fi
    t1=$(date +%s)
    local wall=$((t1 - t0))
    if [ "${status}" -eq 0 ]; then
        echo "${wall}s  ok"
    elif [ "${status}" -eq 124 ]; then
        echo "${wall}s  TIMEOUT (cap ${STAGE_TIMEOUT}s)"
    else
        echo "${wall}s  FAILED (status ${status}) -- last lines of ${logf}:"
        tail -5 "${logf}" | sed 's/^/      /'
    fi
    record "${label}" "${stage}" "${wall}" "${user:-}" "${sys:-}" "${rss:-}" "${status}" "${extra}"
    return "${status}"
}

# ---------------------------------------------------------------------------
# The report: measured table, derived unit costs, and the extrapolation of
# those units over run_all.sh's call graph. Lives in a function so
# --report-only can re-print it from an existing TSV without refitting.
# ---------------------------------------------------------------------------
print_report() {
    python3 - "${RESULTS}" "${NTOYS_SAMPLE}" "${FD_SHAPES_NTOYS_PROD}" \
        "${NPOINTS}" "${BREAKDOWN_POINTS_PROD}" "${NNAMED}" <<'PYEOF'
import sys
from collections import defaultdict

tsv, ntoys_s, ntoys_p, npts_s, npts_p, nnamed = sys.argv[1:7]
ntoys_s, ntoys_p = int(ntoys_s), int(ntoys_p)
npts_s, npts_p, nnamed = int(npts_s), int(npts_p), int(nnamed)

rows = []
for line in open(tsv):
    f = line.rstrip('\n').split('\t')
    if len(f) < 8:
        continue
    rows.append(dict(label=f[0], stage=f[1],
                     wall=float(f[2]) if f[2] else 0.0,
                     user=f[3], sys=f[4], rss=f[5],
                     status=int(f[6]) if f[6] else -1, extra=f[7]))

# keep the LAST measurement of each (label, stage): reruns overwrite
meas = {}
for r in rows:
    meas[(r['label'], r['stage'])] = r

def hms(s):
    s = int(round(s))
    return f"{s//3600:d}h{(s%3600)//60:02d}m" if s >= 3600 else (
        f"{s//60:d}m{s%60:02d}s" if s >= 60 else f"{s:d}s")

print()
print("=" * 74)
print("Measured stages")
print("=" * 74)
print(f"{'card':<14}{'stage':<10}{'wall':>10}{'cpu(u+s)':>12}{'maxRSS':>10}"
      f"{'status':>8}  extra")
for (lab, st), r in sorted(meas.items()):
    cpu = ''
    try:
        cpu = hms(float(r['user']) + float(r['sys']))
    except (ValueError, TypeError):
        pass
    rss = f"{r['rss']}MB" if r['rss'] else ''
    flag = {0: 'ok', 124: 'TIMEOUT'}.get(r['status'], f"FAIL({r['status']})")
    print(f"{lab:<14}{st:<10}{hms(r['wall']):>10}{cpu:>12}{rss:>10}"
          f"{flag:>8}  {r['extra']}")

def W(label, stage):
    r = meas.get((label, stage))
    if r is None or r['status'] not in (0,):
        # a TIMEOUT still bounds the cost from below -- use it, flagged
        if r is not None and r['status'] == 124:
            return r['wall'], True
        return None, False
    return r['wall'], False

labels = sorted({l for l, s in meas if s in ('fit0', 't2w')})
chan = next((l for l in labels if l != 'combined'), None)
comb = 'combined' if 'combined' in {l for l, _ in meas} else chan
if comb is None and chan is None:
    print("\nNo fit stages measured -- nothing to extrapolate.")
    sys.exit(0)
if chan is None:
    chan = comb
if comb is None:
    comb = chan
proxy_note = []
if comb == chan:
    proxy_note.append("only one card measured: it prices BOTH card classes")

def unit(label):
    """Per-class unit costs (seconds). None where the stage is missing."""
    u, lb = {}, {}
    for st in ('t2w', 'fit0', 'rfit', 'rhesse', 'shapes', 'sig', 'scan',
               'imp_init', 'imp_named'):
        u[st], lb[st] = W(label, st)
    out = dict(u)
    out['d_rfit'] = (u['rfit'] - u['fit0']) if None not in (u['rfit'], u['fit0']) else None
    out['d_rhesse'] = (u['rhesse'] - u['rfit']) if None not in (u['rhesse'], u['rfit']) else None
    if None not in (u['shapes'], u['rhesse']):
        out['per_toy'] = max(u['shapes'] - u['rhesse'], 0.0) / (2.0 * ntoys_s)
    else:
        out['per_toy'] = None
    out['per_point'] = (u['scan'] / npts_s) if u['scan'] else None
    out['per_impact'] = (u['imp_named'] / nnamed) if u['imp_named'] else None
    # nuisance counts stored on the 'size' pseudo-stage
    r = meas.get((label, 'size'))
    out['nnuis'] = out['nprop'] = None
    if r:
        kv = dict(p.split('=', 1) for p in r['extra'].split() if '=' in p)
        out['nnuis'] = int(kv.get('nonprop', 0)) or None
        out['nprop'] = int(kv.get('prop', 0)) or None
    return out

U = {'c': unit(comb), 'ch': unit(chan)}

print()
print("=" * 74)
print("Derived unit costs (seconds)")
print("=" * 74)
names = [('t2w', 'text2workspace (inside EVERY card-based call)'),
         ('fit0', 'plain FitDiagnostics (Asimov + sb/b fits)'),
         ('d_rfit', '--robustFit 1 increment'),
         ('d_rhesse', '--robustHesse 1 increment'),
         ('per_toy', 'one covariance toy of the postfit band'),
         ('sig', '-M Significance, strategy 2 + fallbacks'),
         ('imp_init', 'impacts initial fit'),
         ('per_impact', 'impacts, one nuisance (--doFits)'),
         ('per_point', 'one likelihood-scan point (breakdown)')]
print(f"{'unit':<46}{comb+' (c)':>13}{chan+' (ch)':>17}")
for k, desc in names:
    def fmt(v):
        return f"{v:,.1f}" if isinstance(v, (int, float)) else '--'
    print(f"{desc:<46}{fmt(U['c'].get(k)):>13}{fmt(U['ch'].get(k)):>17}")
for cls in ('c', 'ch'):
    if U[cls]['nnuis']:
        lab = comb if cls == 'c' else chan
        print(f"  {lab}: {U[cls]['nnuis']} non-BB nuisances"
              f" + {U[cls]['nprop']} prop_bin (autoMCStats) params")

# --------------------------------------------------------------------------
# Extrapolation over run_all.sh's call graph (full default run: MC Asimov +
# CR-data pipelines, BREAKDOWN_RUNS=crdata, no mjj). Topology cards
# (resolved/boosted) are priced at HALF a combined card. Counts below are
# read off run_all.sh steps 4/5/5c/5e/5f/8.
# --------------------------------------------------------------------------
def val(cls, key, default=0.0):
    v = U[cls].get(key)
    return v if v is not None else default

def fd_full(cls):  # production FitDiagnostics with 200-toy bands
    return val(cls, 'rhesse') + 2 * ntoys_p * val(cls, 'per_toy')

def impacts_run(cls):
    n = U[cls]['nnuis'] or 0
    return val(cls, 'imp_init') + n * val(cls, 'per_impact')

def breakdown_target(cls):
    # snapshot fit + ~17 grid scans x 61 points (run_all's own estimate)
    return val(cls, 'fit0') + 17 * npts_p * val(cls, 'per_point')

buckets = []
def add(name, cost_s, detail):
    buckets.append((name, cost_s, detail))

# model-build (t2w) tax: every combine call that takes datacard.txt
t2w_c, t2w_ch = val('c', 't2w'), val('ch', 't2w')
n_t2w_c  = 1+2*0.5 + 2 + 1+2*0.5 + 2 + 1 + 1 + 2   # sig, fd_full, fd_shapeless,
n_t2w_ch = 4 + 4 + 4 + 4 + 8                        # cr-only, rp-check, bkdn, impacts
add("text2workspace rebuilds (inside every card-based call)",
    n_t2w_c * t2w_c + n_t2w_ch * t2w_ch,
    f"~{n_t2w_c:.0f} combined-equiv + {n_t2w_ch:.0f} channel builds")

add("Significance, MC Asimov (step 4: combined+2 topo+4 ch)",
    2 * val('c', 'sig') + 4 * val('ch', 'sig'), "strategy 2 + fallbacks")

add("FitDiagnostics w/ 200-toy postfit bands (steps 5 + 5e, combined x2)",
    2 * fd_full('c'),
    f"robustHesse+robustFit fit {hms(val('c','rhesse'))} "
    f"+ 400 toys x {val('c','per_toy'):.1f}s each")

add("Shapeless FitDiagnostics, hybrid targets (step 5e: combined+2 topo+4 ch)",
    2 * val('c', 'rfit') + 4 * val('ch', 'rfit'), "robustFit, no shapes")

add("CR-only fits (step 5c: 7 frozen fits)",
    7 * val('ch', 'fit0'), "nuisances frozen -> priced as plain channel fits")

add("Impacts (step 8 + hybrid: 2 combined + 8 channel runs, serial)",
    2 * impacts_run('c') + 8 * impacts_run('ch'),
    f"{U['c']['nnuis'] or '?'} / {U['ch']['nnuis'] or '?'} nuisances per run "
    f"x {val('c','per_impact'):.1f}/{val('ch','per_impact'):.1f}s")

add("Uncertainty breakdown (step 5f: combined + 4 ch, ~17x61-pt scans each)",
    breakdown_target('c') + 4 * breakdown_target('ch'),
    f"{17*npts_p} scan points/target x "
    f"{val('c','per_point'):.1f}/{val('ch','per_point'):.1f}s")

w_st, _ = W('plots', 'stacked')
w_pf, _ = W('plots', 'postfit')
if w_pf or w_st:
    add("Plotting sample (step 6/7-like: 1 stacked + 2 postfit + 4 closure)",
        (w_st or 0.0) + 2 * (w_pf or 0.0) + 4 * (w_pf or 0.0),
        "closure plots priced at postfit cost (coffea load not included)")

total = sum(c for _, c, _ in buckets)
print()
print("=" * 74)
print("Extrapolated full-year pipeline (run_all.sh defaults, fits+plots only)")
print("=" * 74)
for name, cost, detail in sorted(buckets, key=lambda b: -b[1]):
    pct = 100.0 * cost / total if total else 0.0
    print(f"{hms(cost):>9}  {pct:5.1f}%  {name}")
    print(f"{'':>18}{detail}")
print("-" * 74)
print(f"{hms(total):>9}  100.0%  TOTAL (excludes steps 1-3: coffea histogram/")
print(f"{'':>18}card/kinematics production, and hybrid-build python)")

for n in proxy_note:
    print(f"\n[note] {n}")
helper = meas.get(('env', 'impacts_helper'))
if helper:
    print(f"[note] run_impacts_one_cr.sh: {helper['extra']}")
    if '--parallel' not in helper['extra']:
        print("       no --parallel flag detected -> the impacts estimate above"
              " is serial;")
        print("       combineTool.py supports --parallel N, which divides it"
              " by ~N.")

# automatic findings: anything worth >25% of the total gets a suggestion
print()
print("Suggested levers (for buckets > 25% of the total):")
sugg = {
 "text2workspace": " -> build each workspace ONCE per card and pass the .root"
                   " to every combine call (run_all currently passes"
                   " datacard.txt, rebuilding the model every time).",
 "200-toy":        " -> FD_SHAPES_NTOYS is linear: 200->50 while iterating"
                   " cuts this bucket 4x (final plots only need the full 200).",
 "Impacts":        " -> add --parallel N to combineTool in"
                   " run_impacts_one_cr.sh, and/or trim the 10 runs"
                   " (impacts per channel AND per dataset is 10x the combined"
                   " pair).",
 "breakdown":      " -> lower --points 61->41 (~2% bias, run_all's own note)"
                   " and trim BREAKDOWN_TARGETS while iterating"
                   " (--skip-breakdown already exists).",
 "Significance":   " -> strategy 2 is needed on CR-data cards; for MC Asimov"
                   " iteration a strategy-0 first attempt with fallback may"
                   " recover most of it.",
 "Shapeless":      " -> these scale with robustFit; check whether all 7"
                   " hybrid targets are needed every iteration (--targets=).",
 "Plotting":       " -> plots rerun even when only fit settings changed;"
                   " skip with a flag while iterating on fits.",
 "CR-only":        " -> already cheap; nothing to do.",
}
hit = False
for name, cost, _ in buckets:
    if total and cost / total > 0.25:
        for key, s in sugg.items():
            if key in name:
                print(f"  {name.split('(')[0].strip()}:{s}")
                hit = True
                break
if not hit:
    print("  no single bucket exceeds 25% -- the day is spread; the two"
          " largest rows above are still the place to start.")
PYEOF
}

if [ "${REPORT_ONLY}" = "1" ]; then
    [ -f "${RESULTS}" ] || { echo "ERROR: no ${RESULTS} to report from."; exit 1; }
    print_report
    exit 0
fi

echo "========================================"
echo "Fit-pipeline profiler"
echo "  Cards:    ${CARDS_DIR}  (read-only)"
echo "  Cats:     ${CATEGORIES}"
echo "  Dataset:  ${DATA_OPTS:-<from card>}"
echo "  Sandbox:  ${SANDBOX}"
echo "  Stages:   ${STAGES}"
echo "  Timeout:  ${STAGE_TIMEOUT}s/stage   Plots: ${WITH_PLOTS}"
echo "========================================"
[ -n "${TIME_BIN}" ] || echo "  [note] GNU time not found: CPU/RSS columns will be empty."

# Fresh TSV per invocation unless stages are being added piecemeal: keep old
# rows (the report uses the LAST row per stage) so partial reruns accumulate.
touch "${RESULTS}"

# Record what the impacts helper would actually do (parallelism, robustFit),
# so the report can say whether its serial estimate applies.
if [ -f "${VBSFIT_DIR}/run_impacts_one_cr.sh" ]; then
    _opts=$(grep -ho -- '--parallel[= ][0-9]*\|--robustFit[= ][0-9]*\|--exclude[= ][^ "]*' \
            "${VBSFIT_DIR}/run_impacts_one_cr.sh" 2>/dev/null | sort -u | paste -sd' ' -)
    record "env" "impacts_helper" 0 "" "" "" 0 "${_opts:-no parallel/robustFit/exclude flags found}"
fi

want() { case " ${STAGES} " in *" $1 "*) return 0 ;; *) return 1 ;; esac; }

for cat in ${CATEGORIES}; do
    card="${VBSFIT_DIR}/${CARDS_DIR}/${cat}/datacard.txt"
    if [ ! -f "${card}" ]; then
        echo ""
        echo "[${cat}] SKIPPED: no datacard at ${card}"
        continue
    fi
    wdir="${SANDBOX}/${cat}"
    mkdir -p "${wdir}"
    ws="${wdir}/workspace.root"
    echo ""
    echo "=== card: ${cat} (${CARDS_DIR}) ==="

    # --- t2w: run from the card's own directory so relative shapes paths
    # resolve exactly as in production; only the output goes to the sandbox.
    if want t2w; then
        run_stage "${cat}" t2w "$(dirname "${card}")" "" -- \
            text2workspace.py "$(basename "${card}")" -o "${ws}" -m ${MASS}
    fi
    if [ ! -f "${ws}" ]; then
        echo "  [${cat}] no workspace -- skipping the fit stages for this card."
        continue
    fi

    # --- problem size + the impacts sample list, read from the workspace.
    size_out=$(python3 - "${ws}" "${NNAMED}" <<'PYEOF'
import sys
import ROOT
ROOT.gErrorIgnoreLevel = ROOT.kError
f = ROOT.TFile.Open(sys.argv[1])
w = f.Get("w")
mc = w.genobj("ModelConfig")
nuis = mc.GetNuisanceParameters()
names = sorted(p.GetName() for p in nuis) if nuis else []
prop = [n for n in names if n.startswith("prop_bin")]
nonprop = [n for n in names if not n.startswith("prop_bin")]
k = int(sys.argv[2])
print(len(nonprop), len(prop), ",".join(nonprop[:k]))
PYEOF
    ) || size_out=""
    NNONPROP=$(echo "${size_out}" | awk '{print $1}')
    NPROP=$(echo "${size_out}" | awk '{print $2}')
    NAMED=$(echo "${size_out}" | awk '{print $3}')
    record "${cat}" size 0 "" "" "" 0 "nonprop=${NNONPROP:-0} prop=${NPROP:-0}"
    echo "  [${cat}] size: ${NNONPROP:-?} nuisances + ${NPROP:-?} prop_bin params"

    # --- the FitDiagnostics ladder: each rung adds ONE production option.
    want fit0 && run_stage "${cat}" fit0 "${wdir}" "" -- \
        combine -M FitDiagnostics -d "${ws}" -m ${MASS} ${DATA_OPTS} \
            --cminDefaultMinimizerStrategy ${FIT_STRATEGY} ${FD_RRANGE} \
            -n _p_fit0

    want rfit && run_stage "${cat}" rfit "${wdir}" "" -- \
        combine -M FitDiagnostics -d "${ws}" -m ${MASS} ${DATA_OPTS} \
            --cminDefaultMinimizerStrategy ${FIT_STRATEGY} ${FD_RRANGE} \
            --robustFit 1 -n _p_rfit

    want rhesse && run_stage "${cat}" rhesse "${wdir}" "" -- \
        combine -M FitDiagnostics -d "${ws}" -m ${MASS} ${DATA_OPTS} \
            --cminDefaultMinimizerStrategy ${FIT_STRATEGY} ${FD_RRANGE} \
            --robustFit 1 --robustHesse 1 -n _p_rhesse

    want shapes && run_stage "${cat}" shapes "${wdir}" "ntoys=${NTOYS_SAMPLE}" -- \
        combine -M FitDiagnostics -d "${ws}" -m ${MASS} ${DATA_OPTS} \
            --cminDefaultMinimizerStrategy ${FIT_STRATEGY} ${FD_RRANGE} \
            --robustFit 1 --robustHesse 1 \
            --saveShapes --saveWithUncertainties \
            --numToysForShapes ${NTOYS_SAMPLE} -n _p_shapes

    # --- Significance exactly as step 4 (always Asimov there; keep it so
    # even under --data-from-card, matching production).
    want sig && run_stage "${cat}" sig "${wdir}" "" -- \
        combine -M Significance -d "${ws}" -m ${MASS} \
            -t -1 --expectSignal 1 ${SIG_MINIMIZER} -n _p_sig

    # --- impacts: initial fit, then a small named sample -> per-nuisance cost.
    if want imp; then
        if ! command -v combineTool.py >/dev/null 2>&1; then
            echo "  [${cat}] imp: combineTool.py not in PATH -- skipped."
        else
            run_stage "${cat}" imp_init "${wdir}" "" -- \
                combineTool.py -M Impacts -d "${ws}" -m ${MASS} ${DATA_OPTS} \
                    --cminDefaultMinimizerStrategy ${FIT_STRATEGY} ${FD_RRANGE} \
                    --robustFit 1 --doInitialFit
            if [ -n "${NAMED}" ]; then
                run_stage "${cat}" imp_named "${wdir}" "nnamed=${NNAMED}" -- \
                    combineTool.py -M Impacts -d "${ws}" -m ${MASS} ${DATA_OPTS} \
                        --cminDefaultMinimizerStrategy ${FIT_STRATEGY} ${FD_RRANGE} \
                        --robustFit 1 --doFits --named "${NAMED}" --parallel 1
            else
                echo "  [${cat}] imp_named: no nuisance list from the workspace -- skipped."
            fi
        fi
    fi

    # --- one short grid scan -> per-point cost of the uncertainty breakdown.
    want scan && run_stage "${cat}" scan "${wdir}" "npoints=${NPOINTS}" -- \
        combine -M MultiDimFit -d "${ws}" -m ${MASS} ${DATA_OPTS} \
            --algo grid --points ${NPOINTS} ${FD_RRANGE} \
            --cminDefaultMinimizerStrategy ${FIT_STRATEGY} -n _p_scan
done

# --- plotting sample through the same apptainer image run_all uses ---------
if [ "${WITH_PLOTS}" = "1" ]; then
    echo ""
    echo "=== plotting sample (apptainer) ==="
    mkdir -p "${SANDBOX}/plots"
    if [ -f "python/plot_stacked.py" ]; then
        run_stage plots stacked "${VBSFIT_DIR}" "" -- \
            bash -c "$(declare -f pyrun); _APT_IMG='${_APT_IMG}'; VBSFIT_DIR='${VBSFIT_DIR}'; \
                pyrun python3 python/plot_stacked.py \
                    --rootfile '${HISTFILE_REL}' \
                    --outdir '${SANDBOX}/plots/stacked' --blind-above 0"
    fi
    FDSHAPES="${SANDBOX}/combined/fitDiagnostics_p_shapes.root"
    if [ -f "${FDSHAPES}" ] && [ -f "python/plot_postfit.py" ]; then
        run_stage plots postfit "${VBSFIT_DIR}" "" -- \
            bash -c "$(declare -f pyrun); _APT_IMG='${_APT_IMG}'; VBSFIT_DIR='${VBSFIT_DIR}'; \
                pyrun python3 python/plot_postfit.py \
                    --fitfile '${FDSHAPES}' \
                    --histfile '${HISTFILE_REL}' \
                    --outdir '${SANDBOX}/plots/postfit' \
                    --dataset asimov --channels auto --blind-above 0"
    else
        echo "  [plots] postfit: needs the combined 'shapes' stage output -- skipped."
    fi
fi

print_report
echo ""
echo "Raw numbers: ${RESULTS}"
echo "Stage logs:  ${SANDBOX}/<card>/log_<stage>.log"
echo "Re-print without refitting:  ./profile_fits.sh --year=${YEAR}${TAG:+ --tag=${TAG}} --report-only"
