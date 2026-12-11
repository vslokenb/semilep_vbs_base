# Fitting the VBS semileptonic datacards with rabbit

How to run the VBS semileptonic Combine datacards through **rabbit**, the TensorFlow-based binned
likelihood fitter. This setup is **independent of the standard Combine workflow**: it reads the
same datacards but nothing in the standard pipeline depends on it.

Status markers used below:
**[verified]** — seen working on the real cards/outputs; **[assumed]** — inferred, not yet confirmed
on real files.

---

## Contents

1. [Environment](#1-environment)
2. [Which datacards to use](#2-which-datacards-to-use)
3. [Converting a datacard to a rabbit tensor](#3-converting-a-datacard-to-a-rabbit-tensor)
4. [Inspecting the tensor](#4-inspecting-the-tensor)
5. [The signal parameterization: one shared POI](#5-the-signal-parameterization-one-shared-poi)
6. [Running fits](#6-running-fits)
7. [Uncertainty on r: Hessian, scans, contours](#7-uncertainty-on-r-hessian-scans-contours)
8. [Pulls, constraints, impacts](#8-pulls-constraints-impacts)
9. [Validation against Combine](#9-validation-against-combine)
10. [Local patches to rabbit](#10-local-patches-to-rabbit)
11. [Troubleshooting](#11-troubleshooting)
12. [Open items](#12-open-items)

---

## 1. Environment

| Item | Value |
|---|---|
| rabbit checkout used for fits | `/eos/user/v/vslokenb/vbs_semilep/rabbit/` |
| second checkout | `/eos/user/v/vslokenb/vbs_semilep/rabbit/push_to_rabbit/rabbit/` |
| python env | `/eos/home-v/vslokenb/vbs_semilep/rabbit/env` (python 3.9) |
| commands | `rabbit_text2hdf5.py`, `rabbit_fit.py`, `rabbit_print_pulls_and_constraints.py`, `rabbit_plot_pulls_and_impacts.py` |

* **Use one checkout for everything.** The two checkouts write/read result keys under different names
  (`contour_scan` vs `contour_scans`, §10). Fitting with one and reading with the other produces
  `KeyError`s. Check which one is active with
  `which rabbit_fit.py` and `python3 -c "import rabbit; print(rabbit.__file__)"`.
* **`import hdf5plugin`** before reading any rabbit hdf5 file with plain `h5py`: the datasets are
  compressed with a plugin filter, and without the import h5py fails with
  `OSError: Can't synchronously read data (can't open directory (/usr/local/hdf5/lib/plugin)…`.
* The TensorFlow messages at startup (`Could not find cuda drivers`, `cuInit … UNKNOWN ERROR (303)`,
  oneDNN notices) are harmless on lxplus CPU nodes.

---

## 2. Which datacards to use

All under `/eos/user/v/vslokenb/vbs_semilep/sensitivities/VBSfit/` (`<RUNTAG>` = `<YEAR>` or
`<YEAR>_<tag>`):

| Set | Cards | What `data_obs` contains |
|---|---|---|
| per year, nominal | `cards_cr_<RUNTAG>/<cat>/datacard.txt` | **real data in every bin, signal regions included** |
| per year, hybrid | `cards_crdata_srasimov_<RUNTAG>/<target>/datacard.txt` | real data in the CRs, MC pseudo-data in the SRs |
| Run 2, nominal | `cards_run2/<cat>/datacard.txt` | real data everywhere |
| Run 2, hybrid | `cards_run2_crdata_srasimov/<cat>/datacard.txt` | real CR data, SR pseudo-data |

`<cat>` = `resolved_mu resolved_e boosted_mu boosted_e combined`.

> **Blinding.** A tensor converted from a *nominal* card carries real signal-region data
> (seen directly: `hdata_obs` = 28013, 6480, 3421, 915, 367 in the 2018 `resolved_mu` SR bins).
> Fit such tensors **only with `-t -1`** (Asimov). For fits to CR data use a tensor converted from a
> **hybrid** card, whose SR observation is pseudo-data by construction.

What the cards contain, relevant for any new fitter:

* channels per category: `{sr}` (multi-bin BDT), `ttbar_cr_{sr}`, `w_cr_{sr}` (one bin each);
* nine signal processes (four WW, four WZ, one ZZ `*_dipoleRecoil_EWK_*`), process index ≤ 0;
* shape systematics (`shape 1`), already-symmetrized templates for the families symmetrized upstream,
  theory scale/shower rate components already removed on `TTbar`/`WJets` (all baked into the
  templates, not visible in the card);
* luminosity as three shared-name `lnN` rows (`lumi_13TeV_1516_l`, `_151617_l`, `_15161718_l`);
* `norm_top_<topology>` / `norm_wjet_<topology>` `rateParam`s with wildcard bins (`*resolved*`) and
  range `[0.2,5]` — optional, see §3;
* `* autoMCStats 10`;
* per-year cards point at their shapes file with a **relative** path, Run-2 combined cards with
  **absolute** `/eos/...` paths.

---

## 3. Converting a datacard to a rabbit tensor

```bash
rabbit_text2hdf5.py /eos/user/v/vslokenb/vbs_semilep/sensitivities/VBSfit/cards_cr_2018/resolved_mu/datacard.txt --outname datacard.hdf5
```

Converter options and defaults:

| Option | Default | Recommendation |
|---|---|---|
| `--outname` | card basename + `.hdf5` | name per card/variant |
| `--sparse` | off (dense) | dense is fine at these sizes, and the inspection one-liners below assume dense |
| `--symmetrize` | `None` | **leave unset** — closest to Combine (one nuisance per systematic, asymmetry kept). `average` drops asymmetries; `linear`/`quadratic` split each systematic into two nuisances (a different, more conservative model) |
| `--mass` | `125.38` | irrelevant: the cards contain no `$MASS` |
| `--root` | off (uproot) | default fine |
| `--rateParamKappa` | `1.01` | **only matters if the card has `rateParam`s.** Each rateParam becomes an *unconstrained lnN nuisance* θ with rate = κ^θ. With κ = 1.01 the norms (which move by 10–35 %) sit at θ ≈ −40…+20 — badly conditioned. Use `--rateParamKappa 2.718281828` (rate = e^θ) |

Notes:

* The `[0.2,5]` rateParam range is not carried over (rate = κ^θ is positive anyway).
* Combine scales the norm linearly, rabbit exponentially: the profile likelihood in `r` is unchanged,
  but the norm parameters' Hessian errors and impacts are in θ = ln(rate)/ln κ units.
* Negative-content bins (amc@NLO samples, e.g. ZZZ) cannot be represented by a multiplicative
  (log-ratio) variation; see §9 for how to find them.
* Rate parameters were removed from the cards for the first validation round (§9); re-adding them is
  an open item.

---

## 4. Inspecting the tensor

All one-liners need the rabbit env and `hdf5plugin`.

Every key with shape and dtype:

```bash
python3 -c "import hdf5plugin, h5py; f=h5py.File('datacard.hdf5','r'); f.visititems(lambda n,o: print(f'{n:40s} {str(getattr(o,\"shape\",\"(group)\")):15s} {getattr(o,\"dtype\",\"\")}'))"
```

With the contents of the name lists (processes, signals, systematics):

```bash
python3 -c "import hdf5plugin, h5py, numpy as np; f=h5py.File('datacard.hdf5','r'); f.visititems(lambda n,o: print(n, o.shape, [x.decode() if isinstance(x,bytes) else x for x in np.ravel(o[()])] if isinstance(o,h5py.Dataset) and o.dtype.kind in 'SO' else getattr(o,'dtype','(group)')))"
```

Layout facts:

* `hdata_obs` — observed data per bin, all channels concatenated in card order **[verified]**.
  For `resolved_mu`: bins 0–4 = SR, 5 = `ttbar_cr_resolved_mu`, 6 = `w_cr_resolved_mu`
  (rabbit prints the start/stop per channel at fit start).
* `hnorm` — expected yield per (bin, process), stored **flattened**, bin-major,
  shape `nbins × nproc` (259 = 7 × 37 for 2018 `resolved_mu`) **[verified]**. The nine signals are
  the first nine processes **[verified by the yields]**.
* `hprocs`, `hsysts`, `hlogk` (log-ratio variations), `hsumw2` (template variances) **[assumed names]**.

Per-bin data and expected totals, plus per-channel sums:

```bash
python3 -c "import hdf5plugin,h5py,numpy as np; f=h5py.File('datacard.hdf5','r'); d=f['hdata_obs'][()]; n=f['hnorm'][()].reshape(len(d),-1); print('nproc =',n.shape[1]); [print(f'bin {i}: data {d[i]:10.1f}  expected {n[i].sum():12.3f}  signal(first 9) {n[i,:9].sum():8.3f}') for i in range(len(d))]; [print(f'{c:22s} data {d[a:b].sum():10.1f}  expected {n[a:b].sum():12.3f}') for c,(a,b) in {'resolved_mu':(0,5),'ttbar_cr_resolved_mu':(5,6),'w_cr_resolved_mu':(6,7)}.items()]"
```

Matching numbers from the text card (per channel; combine's "bins" are channels):

```bash
awk '/^bin/{n++; if(n==2) for(i=2;i<=NF;i++) b[i]=$i} /^rate/{for(i=2;i<=NF;i++) t[b[i]]+=$i} END{for(k in t) printf "%-28s %.3f\n",k,t[k]}' datacard.txt
```

```bash
awk '/^bin/{n++; if(n==1) for(i=2;i<=NF;i++) b[i]=$i} /^observation/{for(i=2;i<=NF;i++) printf "%-28s %s\n",b[i],$i}' datacard.txt
```

> Observation: in the 2018 `resolved_mu` tensor the nine signal entries are 0 in both CR bins (no
> signal contamination modeled in the CRs). Confirm the card's CR columns agree.

---

## 5. The signal parameterization: one shared POI

**Default behaviour.** rabbit's default param model `Mu` creates **one free signal strength per
signal process**: `npoi = nsignals`, `params = signals` **[verified from the source]**. For these
cards that is nine POIs. A single category has only ~7 informative bins, so nine free strengths
(plus norms) are not all constrained: the Hessian is singular and the fit stops with

```
numpy.linalg.LinAlgError: 7-th leading minor of the array is not positive definite
ValueError: Cholesky decomposition failed, Hessian is not positive-definite
```

`--paramModel Mu` does not help — it *is* the default.

**Fix: `SharedMu`**, one parameter `r` multiplying all signal processes (or a chosen subset). Add it
to rabbit's param-model file, right after `class Mu` (it reuses that file's `np`, `tf`, `ParamModel`):

```python
class SharedMu(ParamModel):
    """
    one unconstrained parameter 'r' multiplying ALL signal processes
    (or only the processes given as a comma-separated argument), and ones otherwise

        --paramModel SharedMu                 # every signal process shares r
        --paramModel SharedMu procA,procB     # only these processes
    """

    @classmethod
    def parse_args(cls, indata, *args, **kwargs):
        if len(args) > 1:
            raise ValueError(
                f"SharedMu takes at most 1 argument (comma-separated processes), got {args}"
            )
        procs = args[0].split(",") if args else None
        return cls(indata, procs, **kwargs)

    def __init__(self, indata, procs=None, expectSignal=None, allowNegativeParam=False, **kwargs):
        self.indata = indata

        if procs is None:
            targets = np.asarray(self.indata.signals)
        else:
            targets = np.array(procs).astype("S")
            missing = [p for p in targets if p not in self.indata.procs]
            if missing:
                raise ValueError(f"{missing} not found in processes {self.indata.procs}")
        if len(targets) == 0:
            raise ValueError("SharedMu: no processes to scale")

        # 1 for the tied processes, 0 otherwise -- independent of process ordering
        self.mask = tf.constant(
            np.isin(self.indata.procs, targets).astype(np.float64), dtype=self.indata.dtype
        )

        self.npoi = 1
        self.npou = 0
        self.params = np.array([b"r"])  # bytes: set_param_default compares signal.encode()

        self.allowNegativeParam = allowNegativeParam
        self.is_linear = self.nparams == 0 or self.allowNegativeParam

        self.set_param_default(expectSignal, allowNegativeParam)

    def compute(self, param, full=False):
        # r on the tied processes, 1 everywhere else
        rnorm = 1.0 + (param[0] - 1.0) * self.mask
        return tf.reshape(rnorm, [1, -1])
```

Design notes:

* `set_param_default` compares `signal.encode()` against `self.params`, so the name is stored as
  bytes (`b"r"`); `--expectSignal r 1` then matches.
* `compute` receives the physical POI value (the fitter applies the √-storage/squaring for
  non-negative POIs), and the rates are linear in `r`, so `is_linear` follows the same rule as `Mu`.
* Unlike `Mu`, it does not assume the signals come first in the process list.

`--expectSignal` keys: with the default `Mu` they are the **process names**
(error on a wrong key lists them, e.g. `b'resolved_mu' not in list of params: [b'WminusTo2JZTo2LJJ_…', …]`);
with `SharedMu` the key is `r`.

---

## 6. Running fits

Asimov fit with postfit histograms, impacts and diagnostics:

```bash
rabbit_fit.py datacard.hdf5 -t -1 -o results/getting_started/ --paramModel SharedMu --expectSignal r 1 --allowNegativeParam --binByBinStatMode lite --saveHists --saveHistsPerProcess --computeHistErrors --computeVariations --doImpacts --globalImpacts --diagnostics
```

| Option | Why |
|---|---|
| `-t -1` | Asimov (also the default). Required for nominal-card tensors (real SR data inside) |
| `--paramModel SharedMu --expectSignal r 1` | one shared signal strength at its SM value (§5) |
| `--allowNegativeParam` | otherwise `r ≥ 0` is enforced, which clips scans and the lower side of intervals for the weaker categories (the Combine pipeline allows `r` down to −2) |
| `--binByBinStatMode lite` | closest to Combine's `autoMCStats 10`. `full` adds one parameter per (bin, process) — fragile with tiny/negative-content processes. rabbit adds bin-by-bin statistics by default; `--noBinByBinStat` turns them off |
| `--diagnostics` | prints condition number and EDM — the first thing to read when a fit misbehaves |

Looping over card sets and categories: `fit_loop.sh` then `plot_loop.sh` (this folder), with the
same `TAG`, `MODE` and `CARDSETS`. `CARDSETS` lists directories that hold `<cat>/datacard.txt`
(default: `cards_run2_merged`). Each card is converted on first use to `<set>_<cat>.hdf5`, with
`--rateParamKappa e`. Fits go to `results/${TAG}_${MODE}_<set>_<cat>/`. Nominal cards hold real SR
data, so this loop only fits them with `-t -1`.

```bash
MODE=hesse ./fit_loop.sh && MODE=hesse ./plot_loop.sh   # fast: Hessian sigma, symmetric impacts
MODE=full  ./fit_loop.sh && MODE=full  ./plot_loop.sh   # + r scan (asym interval, Z) + contour (asym) impacts
CARDSETS="$V/cards_cr_2018 $V/cards_run2" ./fit_loop.sh  # any other nominal set(s)
```

| Combine workflow output | rabbit equivalent from `plot_loop.sh` |
|---|---|
| likelihood scan of r (`plot1DScan.py`) | `rabbit_plot_likelihood_scan.py` (full) |
| impacts (`combineTool.py -M Impacts`) | traditional impacts (hesse) and `-p asym` asymmetric contour impacts (full) |
| `uncertainty_breakdown.py` table | `rabbit_uncertainty_breakdown.py` → `uncertainty_breakdown.txt/.json` per fit |
| significances file | `results/${TAG}_${MODE}_summary.txt`, one line per fit |

`rabbit_uncertainty_breakdown.py` uses the same nuisance groups as the Combine script, but takes every
row from the stored covariance: freezing a group G at the best fit removes C_rG C_GG⁻¹ C_Gr from
σ²(r), which is Combine's frozen-fit quadrature difference in the Gaussian limit. Each row is
therefore one symmetric number, where Combine's grid-scan rows are −/+. "Data statistical" freezes
the constrained nuisances and floats `norm_*`, as Combine does. "MC stat" is rabbit's grouped
`binByBinStat` impact. Nuisances matched by no group are listed under the table. This was checked
against brute-force freezing on a mock covariance; **[untested on real files]**.

**Hybrid cards** (real CR data + SR pseudo-data): `fit_loop_hybrid.sh` / `plot_loop_hybrid.sh` are the
same loops, with these differences:
- They fit with `-t 0`, the dataset stored in the card. `-t -1` would replace the CR data with Asimov.
- They read the data result: no `--result asimov`, and `--result ""` for the breakdown.
- They add `--unblind`, which is safe only because of the blinding gate below.
- `CARDSETS` defaults to `cards_run2_crdata_srasimov_merged`.
- Tensors are named `hybrid_<set>_<cat>.hdf5`, and outputs go to
  `results/hybrid_${TAG}_${MODE}_<set>_<cat>/`.

Every fit is gated by `check_hybrid_blinding.py <card> <tensor>`, which reads only the hybrid card,
its shapes and the tensor. It never reads the real SR data. A failure skips the fit and its plots.
The checks:
1. The SR data_obs must be an exact linear combination of the MC templates (r_inj and one coefficient
   per rateParam, solved by least squares, residual < 1e-4). The recovered injection values are
   printed.
2. The SR bins must not all be integers.
3. The CR bins should be integers (a warning only).
4. The tensor's data must equal the card's data_obs bin for bin.

Tested on synthetic cards: blind passes and recovers the injected values exactly; real SR data and a
tensor from another card both fail. **[untested on real files]**.

---

## 7. Uncertainty on r: Hessian, scans, contours

**The Hessian σ(r) agrees with the scan** once the POI is `r` itself (`--allowNegativeParam`).
Without that flag rabbit fits x = √r, and `parms` holds σ_x = σ_r/(2√r̂), which is half of σ_r at
r = 1. That is the most likely source of the early "factor 2" readout. On 2018 `resolved_mu` (Asimov,
no rateParams), the Hessian gives ±0.409, the average of rabbit's own scan crossings is 0.400, and the
average of Combine's is 0.399. Use the Hessian for fast, relative comparisons (binning variants,
configurations). Quote the scan for the final asymmetric interval (−0.37/+0.43) and for Z.

Hessian-only fast fit (the covariance is computed by default; the scan, contour, global impacts and
per-process/variation histograms are what cost time):

```bash
rabbit_fit.py datacard.hdf5 -t -1 -o results/hesse_r --binByBinStatMode lite --binByBinStatType normal-additive --expectSignal r 1 --paramModel SharedMu --allowNegativeParam
```

```bash
python3 -c "from rabbit import io_tools; h=io_tools.get_fitresult('results/hesse_r/fitresults.hdf5','asimov')['parms'].get(); i=list(h.axes[0]).index('r'); v,s=h.values()[i],h.variances()[i]**0.5; print(f'r = {v:.4f} +/- {s:.4f}   approx Z = {v/s:.3f} (Hessian; quote the scan for Z)')"
```

Check the covariance once per new configuration with `check_rabbit_hessian.py` (§9).

Likelihood scan of `r` (works even when the covariance step fails, and needs no Hessian):

```bash
rabbit_fit.py datacard.hdf5 -t -1 -o results/scan_r --binByBinStatMode lite --expectSignal r 1 --paramModel SharedMu --allowNegativeParam --scan r --scanPoints 41
```

(if the Hessian itself fails, add `--noHessian --scanRangeUsePrefit`, since the default scan range is
set in Hessian units).

Reading the scan (`nll_scan_r` in the result) has two traps:

* **The axis is a category axis whose labels are the scanned r values**, stored as strings. Its
  `.centers` are bin indices (0.5, 1.5, …), so a reader that uses them reports r = 20.5 for a 41-point
  scan and gives widths in scan steps. Take `x = [float(v) for v in h.axes[0]]` instead.
* **The stored value is ΔNLL**, not 2ΔNLL (`reduced_nll − nll_best`, the same convention as Combine's
  `deltaNLL`). The 1σ crossings are at 2ΔNLL = 1, and Z = √(2ΔNLL(r=0)).

The points are spaced `scanRange·σ_Hesse/(scanPoints//2)` apart around the best fit, so the scan
reaches r = 0 only if `scanRange ≳ 1/σ_Hesse`; use `--scanRange 3.5` or more for Z.

```bash
python3 -c "import numpy as np; from rabbit import io_tools; h=io_tools.get_fitresult('results/scan_r/fitresults.hdf5','asimov')['nll_scan_r'].get(); x=np.array([float(v) for v in h.axes[0]]); y=2*h.values(); o=np.argsort(x); [print(f'{a:8.4f} {b:9.4f}') for a,b in zip(x[o],y[o])]"
```

Asymmetric 1σ interval from a contour scan:

```bash
rabbit_fit.py datacard.hdf5 -t -1 -o results/contour_r --binByBinStatMode lite --expectSignal r 1 --paramModel SharedMu --allowNegativeParam --contourScan r --contourLevels 1
```

Read it directly from the result (the key is `contour_scan` in the fitting checkout, §10):

```bash
python3 -c "from rabbit import io_tools; r=io_tools.get_fitresult('results/contour_r/fitresults.hdf5','asimov'); h=r['contour_scan']; h=h.get() if hasattr(h,'get') else h; print(h)"
```

or with the pulls printer (needs the §10 patch in the reading checkout):

```bash
rabbit_print_pulls_and_constraints.py results/contour_r/fitresults.hdf5 --result asimov --asym --keepNuisances '^r$'
```

The result key is `asimov` for `-t -1` fits; leaving `--result` empty means the data fit.

---

## 8. Pulls, constraints, impacts

**Pulls and constraints**, all nuisances, to a file:

```bash
rabbit_print_pulls_and_constraints.py results/getting_started/fitresults.hdf5 --result asimov -s label > results/getting_started/pulls_constraints.txt
```

* On an Asimov fit every pull is 0 by construction; the information is the **constraint** column
  (postfit σ relative to prefit; < 1 = constrained by the fit). `-s constraint` lists the most
  constrained first. Quote sort options containing spaces (`-s "abs pull"`).
* `--asym` needs contour scans (§7).
* Completeness check: printed rows vs `len(hsysts)` in the tensor.
* A local `--relative` option (pull relative to prefit, (θ̂ − θ_pre)/σ_pre) is described in §10.

**Impact plots**:

```bash
rabbit_plot_pulls_and_impacts.py results/getting_started/fitresults.hdf5 --result asimov --poi r --impactType traditional --mode ungrouped -s absimpact -d -n 30 --showNumbers --lumi 59.8 -o results/getting_started/impacts --otherExtensions png
```

* `--result asimov` is required for `-t -1` fits; `--mode ungrouped` because the cards define no
  nuisance groups.
* `traditional` is the closest to Combine's impact plots; `global` decomposes via the constraint
  terms. **Both are Hessian-based and therefore symmetric.** Likelihood-based asymmetric impacts
  (`--asymImpacts`) need contour scans of the nuisances in the fit (`--contourScan`, two constrained
  minimizations per nuisance — comparable to Combine's impacts in cost) **[assumed input]**.
* Unconstrained parameters (rateParam-derived `norm_*`) have no global observable and may show up
  differently under `global`.
* Two impact definitions in the same directory: add `-p _global` / `-p _traditional`.

---

### 8.1 Cross-section uncertainty breakdowns (signal strength, inclusive, fiducial)

`rabbit_xsec_breakdown.sh` is the rabbit equivalent of the Combine workflow's `run_xsec_breakdown.sh`.
It writes the same three tables (signal strength, inclusive cross section, fiducial cross section),
with the signal theory split into shape and normalisation.

```bash
./rabbit_xsec_breakdown.sh cards_run2_crdata_srasimov_flat_r12_b10_merged --sigma-incl-pred=<fb> --sigma-fid-pred=<fb>
./rabbit_xsec_breakdown.sh cards_run2_crdata_srasimov_flat_r12_b10_merged --mode=full --jobs=6 --sigma-incl-pred=<fb> --sigma-fid-pred=<fb>
```

| Step | Combine flow | rabbit flow |
|---|---|---|
| fiducial card | `make_fiducial_cards.py` → `<cards>_fid_<mode>/<target>/` | reuses that card if it exists and is newer than the input; otherwise builds it in `results/xsec_breakdown/<cards>/<target>/fidcard_<mode>/` |
| blinding | — | hybrid sets: `check_hybrid_blinding.py` on both cards, then `-t 0 --unblind` |
| breakdown | `uncertainty_breakdown.py --signal-nuisances` (scans) | `--mode=fast`: `rabbit_uncertainty_breakdown.py` (Hessian, seconds); `--mode=full`: `rabbit_breakdown_full.py` (one frozen scan per row) |
| tables | `make_xsec_tables.py` | `rabbit_make_xsec_tables.py` (local copy, same JSON format) |

Output goes to `results/xsec_breakdown/<cards>/<target>/`: `xsec_tables_<mode>.txt`, plus
`{mu,fid}/uncertainty_breakdown_<mode>.{txt,json}`. Every command and its output is in
`xsec_breakdown_<mode>.log`.

- **Fast:** the rows are conditional variances of the stored covariance, so they are symmetric.
  Data statistical and MC statistical come from rabbit's grouped `stat` and `binByBinStat` impacts,
  which are defined in the same stat-only regime as Combine's. The norm_* CR/SR split uses the
  covariance form (R²), as Combine does. Because that split has MC statistics profiled, it differs
  slightly from the full mode's split.
- **Full:** one `rabbit_fit.py --scan r` per row. The groups are frozen with an anchored regex of the
  exact names. On fits to data the frozen fits start from the nominal post-fit (`--externalPostfit`,
  if offered), so the frozen parameters stay at their best fit. A row is marked BROKEN if its best fit
  r moved by more than 0.1σ, or if its interval came out wider than the total. Scans are cached in
  `{mu,fid}/full/scans/<row>/` and reused on reruns.
- **Groups:** Combine's `GROUPS`, plus `sf_L1prefiring` (in Other experimental) and `top_pt_reweight`
  (own row), which Combine leaves out. With `--signal-nuisances` (the lists from
  `make_fiducial_cards.py`), the listed nuisances form the "Signal theory" row and their groups
  become "<label> (backgrounds)". Without a list, `_signal` shower and ME-scale names are used.
- **Tested:** on a synthetic Gaussian model the fast and full modes agree to 2e-3 on every row
  (exactly on the group rows). Both modes of the driver ran end to end with stubbed rabbit commands.
  **[untested on real files]**

## 9. Validation against Combine

**Result so far** (2018 `resolved_mu`, rateParams removed from both, Asimov):

| | σ(r) |
|---|---|
| Combine, `MultiDimFit --algo grid` scan | −0.373 / +0.425 |
| rabbit (`SharedMu`, scan) | ±0.409 |

The two likelihoods agree (rabbit is within ~3 % of Combine's average interval; the residual is
expected from the different bin-by-bin and template-morphing conventions). An earlier factor-2
discrepancy was a readout problem, not a model difference. The rabbit scan read correctly (§7: r
values from the category labels, ΔNLL × 2) also gives asymmetric errors comparable to Combine's. An
initial read gave "r = 20.5", which was the axis-index bug, not the fit.

The Combine grid scan printed "status 1 (covariance matrix forced positive definite)" warnings near
the minimum. Check that the curve is smooth (no non-monotonic steps) before trusting its crossings.
`plot1DScan.py` can fail with `AssertionError` (`bestfit is None`) on Asimov scans; read the `limit`
tree directly instead, and keep the `TFile` in a variable (`f = ROOT.TFile.Open(...); t =
f.Get('limit')`), since a chained `ROOT.TFile.Open(...).Get('limit')` closes the file and returns None.

Combine reference scan for the same card:

```bash
combine -M MultiDimFit -d ws_asimov.root -m 125 -t -1 --expectSignal 1 --algo grid --points 41 --setParameterRanges r=-1,3 -n _scan
```

```bash
plot1DScan.py higgsCombine_scan.MultiDimFit.mH125.root
```

Diagnostics to localize a disagreement (run both sides, compare σ(r)):

| Test | Combine | rabbit |
|---|---|---|
| MC statistics off | `--freezeParameters 'rgx{prop_bin.*}'` | `--noBinByBinStat` |
| data statistics only | `--freezeParameters allConstrainedNuisances` | `--noBinByBinStat --freezeParameters '^(?!r$).*'` **[assumed regex semantics]** |

**Bin-by-bin card ↔ tensor check**: `compare_card_tensor.py` (in this folder's parent,
`/Users/sloks/Desktop/compare_card_tensor.py`; copy to lxplus) rebuilds what Combine sees from the
card and its ROOT shapes and compares, bin by bin: data, nominal yields (template × rate / integral),
every Up/Down variation (shape templates, lnN κ, rateParam κ^±1), systematics present on one side
only, tensor variations where the card has `-`, and entries a log-ratio tensor cannot represent
(nominal ≤ 0 with a nonzero variation). The `hlogk` layout and sign convention are chosen by scoring
every candidate against the card (the symmetric lumi lnN rows pin it) and printed.

```bash
python3 compare_card_tensor.py /eos/user/v/vslokenb/vbs_semilep/sensitivities/VBSfit/cards_cr_2018_flat_r12_b10_rateParam/resolved_mu/datacard.txt test_rate_param_sym.hdf5 --rate-param-kappa 1.01
```

Exit 0 = identical within tolerance (`--rtol 1e-5`, `--atol 1e-6` events). If the tensor's dataset
names differ from the assumed ones, the script stops and lists them. **[untested on real files]**

**Hessian health check**: `check_rabbit_hessian.py` (`/Users/sloks/Desktop/check_rabbit_hessian.py`)
flags, per nuisance, non-finite or non-positive postfit σ, numerically pinned σ, postfit σ wider than
prefit, and (with `--asimov`) nuisances pulled away from prefit on an Asimov fit; and checks the
stored covariance for positive definiteness, |ρ| ≤ 1 and finiteness. It also prints any status/EDM
entries the result carries.

```bash
python3 check_rabbit_hessian.py results/getting_started/fitresults.hdf5 --result asimov --asimov
```

**[untested on real files]** — rabbit has no per-parameter Minuit-style HESSE status; this checks what
such a status would protect against.

### 9.1 Recipe: 1:1 comparable numbers on one Asimov card

Same card on both sides (rateParams either removed from both or present in both), Asimov at r = 1
with nuisances at prefit, `r` allowed negative on both sides. Quantities are paired so each
comparison is like-for-like: scan vs scan, Hessian vs Hessian.

| Quantity | Combine | rabbit |
|---|---|---|
| model build | `text2workspace.py datacard.txt -o ws_asimov.root -m 125` | `rabbit_text2hdf5.py datacard.txt --outname datacard.hdf5` |
| r and asymmetric σ (likelihood scan) | `MultiDimFit --algo grid --points 41 --setParameterRanges r=-1,3`, then `plot1DScan.py` | `--scan r --scanPoints 41 --scanRange 3`, crossings read off the scan |
| expected significance | `sqrt(2·deltaNLL)` at the r = 0 grid point of the same scan (and `-M Significance` as a cross-check) | `sqrt(2ΔNLL)` at r = 0 interpolated from the same scan |
| r and symmetric σ (Hessian) | `FitDiagnostics --robustHesse 1`, error of `r` in `fit_s` | the fit's own printout of `r` ± σ |
| constraints | `diffNuisances.py --abs --all` on that FitDiagnostics file | `rabbit_print_pulls_and_constraints.py --result asimov` |
| impacts | `combineTool.py -M Impacts` (refits, asymmetric) | `--doImpacts`, `--impactType traditional` (Hessian, symmetric) — not 1:1 unless rabbit's likelihood-based impacts are used |

Settings that make the two models as close as possible:

| Setting | Combine | rabbit |
|---|---|---|
| Asimov | `-t -1 --expectSignal 1` | `-t -1 --paramModel SharedMu --expectSignal r 1` |
| r range | `--setParameterRanges r=-1,3` / `--rMin -2 --rMax 2` | `--allowNegativeParam` |
| MC statistics | `autoMCStats 10` (one Gaussian, additive parameter per bin above threshold) | `--binByBinStatMode lite --binByBinStatType normal-additive` |
| symmetrization | none | `--symmetrize` unset at conversion |

Irreducible difference: template morphing (Combine interpolates additively with a smooth step,
rabbit multiplicatively per bin), so expect agreement at the few-percent level, not to machine
precision. Bins with zero or negative nominal yield are where the two can differ most (§9 checker).

---

## 10. Local patches to rabbit

**`contour_scan` vs `contour_scans`.** The fitting checkout writes the contour result as
`contour_scan`; `io_tools.py` in `push_to_rabbit` reads `contour_scans` (two places:
`h_intervals = …` in `get_pulls_and_constraints`, and `h_impacts = …[{"confidence_level": "1.0"}]`).
Patch every occurrence to accept both:

```bash
grep -rl 'fitresult\["contour_scans"\]' /eos/user/v/vslokenb/vbs_semilep/rabbit/push_to_rabbit/rabbit/ | xargs -r sed -i 's/fitresult\["contour_scans"\]/fitresult["contour_scans" if "contour_scans" in fitresult else "contour_scan"]/g'
```

Verify nothing else still reads the old key:

```bash
grep -rn '"contour_scans"' /eos/user/v/vslokenb/vbs_semilep/rabbit/push_to_rabbit/rabbit/
```

The `"1.0"` confidence-level label matches `--contourLevels 1`; other levels need that string changed.

**`SharedMu`** — §5.

**`--relative` pulls in `rabbit_print_pulls_and_constraints.py`** (optional). In `make_parser()`:

```python
    parser.add_argument(
        "--relative",
        default=False,
        action="store_true",
        help="Print pulls relative to prefit: (postfit - prefit) / prefit uncertainty",
    )
```

and in `main()`, right after the `prefit=True` call to `get_pulls_and_constraints` and before the
sorting block:

```python
    if args.relative:
        sigma_pre = np.where(constraints_prefit > 0, constraints_prefit, 1.0)
        pulls = (pulls - pulls_prefit) / sigma_pre
```

---

## 11. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `7-th leading minor … not positive definite` / `Hessian is not positive-definite` | nine free signal strengths (default `Mu`) vs ~7 bins → use `SharedMu` (§5). If it persists with one POI: find the null direction from the Hessian eigenvectors (smallest eigenvalues, largest components) — typically a parameter no bin depends on |
| `ValueError: b'<name>' not in list of params` | wrong `--expectSignal` key; the error lists the valid ones (process names with `Mu`, `r` with `SharedMu`) |
| `fitresults.hdf5` contains only `/meta` | the run crashed in the covariance step after the fit, before results were written |
| `OSError: Can't synchronously read data (… /usr/local/hdf5/lib/plugin …)` | `import hdf5plugin` before opening the file |
| `KeyError: 'contour_scans'` | key-name mismatch between checkouts → §10 patch, or fit and read with one checkout |
| σ(r) from `parms` is ~2× smaller than Combine's | fit run without `--allowNegativeParam`: `parms` holds √r and its σ (σ_r = 2√r̂·σ_x). Rerun with the flag (§7) |
| `--asym` printout empty / failing | the fit had no `--contourScan` |
| data (`-t 0`) fit: every category returns the same far-off r (e.g. −4.3) with sensible σ | rabbit blinds POIs in fits to data with a hidden offset; add `--unblind` (only after the hybrid blinding check passes). Asimov fits are not blinded |
| scan reader reports r ≈ 20.5 (or `scanPoints//2 + 0.5`) | the reader used `.centers` of the category axis; take the float labels (§7) |
| scan widths ~√2 too wide vs Combine and vs rabbit's own Hessian | the stored ΔNLL was treated as 2ΔNLL; multiply by 2 (§7) |
| `'CPyCppyy_NoneType' object has no attribute 'GetEntries'` reading a Combine scan | chained `TFile.Open(...).Get('limit')` closed the file; keep the `TFile` in a variable |
| impacts all symmetric | expected: Hessian-based (§8) |
| `--result` errors | for `-t -1` fits the key is `asimov`; empty means data fit |
| norms behave oddly after adding rateParams | reconvert with `--rateParamKappa 2.718281828` (§3) |

---

## 12. Open items

* Re-add the `norm_*` rateParams, reconvert with `--rateParamKappa e`, confirm both parameters are in
  the tensor, and repeat the scan comparison of §9.
* Run `compare_card_tensor.py` and `check_rabbit_hessian.py` on the real outputs.
* Confirm the CR bins' zero signal yield against the card.
* Add a unit test for `SharedMu` in the style of rabbit's existing `Mu` test (mask with signals not
  first, `compute` = r on tied processes and 1 elsewhere, the subset form, `params == [b"r"]` with
  `--expectSignal r`, error cases, and equivalence with `Mu` when all strengths are equal).
* For a WW / WZ multi-POI fit, `SharedMu` would need a parameter-name argument (two instances combined
  via `--paramModel` would otherwise both be called `r`).
