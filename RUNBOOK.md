# RUNBOOK — running the latest fits, and where each systematic / preference is set

Everything below is taken from the scripts in this repo (headers, option parsing, defaults). Where a step is
**not wrapped by a driver in the collected files**, or a statement is **inferred** rather than read from a script,
it is marked *(inferred)*. Nothing here was run from the Mac: all commands are for lxplus, inside `tmux`.
Paths: `V=/eos/user/v/vslokenb/vbs_semilep/sensitivities/VBSfit` (the scripts hardcode it).

## 0. Setup

| Item | What | Source |
|---|---|---|
| Deploy | copy `combine/*.sh` to `$V/` and `combine/python/*.py` to `$V/python/` (layout mirrors `VBSfit/`). Compare `sha256_16` in `MANIFEST.tsv` first; the EOS copies may be newer. | README.md |
| Combine | drivers source CMSSW themselves: `$V/CMSSW_14_1_0_pre4/src` (`scramv1 runtime -sh`) | `run_run2_fits.sh` |
| Python steps | `pyrun` = apptainer exec of the PocketCoffea lxplus image (`/cvmfs/unpacked.cern.ch/.../pocketcoffea:lxplus-el9-latest`), with `/eos /afs /cvmfs` bound and `KRB5CCNAME`. Needs a valid kerberos ticket. Hand-run commands use plain `python3`, not `pyrun`. | `run_all.sh` |
| rabbit | `unset PYTHONPATH; source /eos/home-v/vslokenb/vbs_semilep/rabbit/env/bin/activate` (python 3.9). The rabbit loops refuse to start if `import numpy, matplotlib, h5py, rabbit` fails. | `rabbit/fit_loop.sh` |
| rabbit patches | **`SharedMu` param model must exist** in the rabbit checkout (default `Mu` gives nine POIs and a singular Hessian); `contour_scan`/`contour_scans` key patch; optional `--relative` pulls. Use one checkout for fitting *and* reading. | `rabbit/README_rabbit.md` §5, §10 |
| Large stack | the 48-channel combined card needs `ulimit -s unlimited` (set inside the drivers) | `run_run2_fits.sh` |

## 1. Choosing the dataset (decides everything downstream)

| Card set | `data_obs` | How to fit it |
|---|---|---|
| `cards_cr_<tag>` / `cards_run2*` (nominal) | **real data in every bin, signal regions included** | Combine/rabbit **only with Asimov** (`-t -1`). Never a data fit. |
| `cards_crdata_srasimov_<tag>` / `cards_run2_crdata_srasimov*` (**hybrid**) | real CR data + MC pseudo-data in the SRs, built at the CR-fit norms | the stored dataset: Combine without `-t`; rabbit `-t 0 --unblind` **after** `check_hybrid_blinding.py` passes. Never add `-t -1`: it would replace the CR data. |

The scripts pick this from the directory name (`*crdata*` → hybrid). Keep that naming.

## 2. The latest configuration: Run-2, flat binning r20_b12, years merged, hybrid

This is the card set behind the results in `results_tables/results_raw.txt`
(`cards_run2_crdata_srasimov_flat_r20_b12_merged`, fiducial card `..._merged_fid_shape`, rabbit Hessian).

```bash
cd $V
# 1. per-year histograms/cards for the binning variant, then the Run-2 combination (cards only)
./run_run2_binning_scan.sh --nbins-resolved=20 --nbins-boosted=12            # -> cards_run2_flat_r20_b12/, cards_run2_crdata_srasimov_flat_r20_b12/
#    add --fits for every Run-2 fit as well; --edges-only stops after writing the bin edges
# 2. year-merged cards (bin-by-bin merge across year-eras), per category, for the hybrid set (and the Asimov set if wanted)
for cat in combined resolved_mu resolved_e boosted_mu boosted_e; do
  python3 python/make_run2_merged_cards.py \
      --card   cards_run2_crdata_srasimov_flat_r20_b12/$cat/datacard.txt \
      --outdir cards_run2_crdata_srasimov_flat_r20_b12_merged/$cat
done                                                                           # no driver wraps this loop (inferred from the directory names used in the results)
python3 python/validate_merged_cards.py \
    --unmerged cards_run2_crdata_srasimov_flat_r20_b12/combined/datacard.txt \
    --merged   cards_run2_crdata_srasimov_flat_r20_b12_merged/combined/datacard.txt
```

`flat_r<R>_b<B>` = R resolved and B boosted BDT bins, edges flat in the Run-2 summed signal, identical in every year
(`--nbins-resolved` / `--nbins-boosted` accept several values to scan variants).
The card builders inside it can be rerun alone with `run_run2_fits.sh --tag=flat_r20_b12 --cards-only`.

### 2.1 Fits on those cards

| Goal | Command (from `$V`) | Notes |
|---|---|---|
| Expected significance | `./run2_expected_sig.sh cards_run2_crdata_srasimov_flat_r20_b12_merged [targets]` | hybrid: q0 from a shapeless FitDiagnostics; Asimov: `-M Significance -t -1 --expectSignal 1`. Do **not** use `-M Significance` on a hybrid card (reported 11.7 for a true 4.2). |
| Pre/postfit BDT plots | `./run2_prepost_plots.sh cards_run2_crdata_srasimov_flat_r20_b12_merged [targets]` | default target `combined` |
| Impacts + breakdowns (unmerged Run-2 cards) | `./run_run2_stats.sh --tag=flat_r20_b12 [--crdata] --targets=combined --points=41` | `--breakdown-only`, `--impacts-only`, `--breakdown-jobs=N`; needs `run_impacts_one_cr.sh` (not on the Mac) |
| All Run-2 fits for a binning | `./run_run2_fits.sh --tag=flat_r20_b12` | steps 1–8; `--cards-only`, `--sig-only`, `--skip-crdata` (Asimov only), `--crdata-only`, `--years="..."`, `--jobs=N`, `--fd-shards=K`, `--fd-shards-combined=K` |
| Signal-theory check | `./run2_sigma_r0_r1.sh <cards_dir> [target]` | theory unc. widen σ(r) at r=1 but not Z at r=0 |
| Per-year pipeline | `./run_all.sh --year=2018 [--binning=... --tag=...]` | `--cr-only`, `--cards-only`, `--skip-cr`, `--targets=...`, `--breakdown-only`/`--skip-breakdown`, `--fd-shards=K`. `run_all_each_year.sh` (a subset of it) is not on the Mac. |

### 2.2 Signal strength, inclusive and fiducial cross section (the three tables)

Inputs that must be supplied (they are not in the cards): **σ_pred (inclusive) = 2376.3 fb**, **σ_fid^pred = 45.7 fb**, **L = 138 fb⁻¹** (default).

```bash
# Combine (likelihood scans, asymmetric rows)
./run_xsec_breakdown.sh cards_run2_crdata_srasimov_flat_r20_b12_merged --sigma-incl-pred=2376.3 --sigma-fid-pred=45.7
# rabbit (what produced results_raw.txt: "Method: rabbit Hessian"); run from the rabbit working dir
./rabbit_xsec_breakdown.sh cards_run2_crdata_srasimov_flat_r20_b12_merged --sigma-incl-pred=2376.3 --sigma-fid-pred=45.7            # --mode=fast (Hessian, symmetric, seconds)
./rabbit_xsec_breakdown.sh cards_run2_crdata_srasimov_flat_r20_b12_merged --mode=full --jobs=6 --sigma-incl-pred=2376.3 --sigma-fid-pred=45.7   # frozen scans
# then paste the three result blocks into results_tables/results_raw.txt and:
cd results_tables && python3 make_tables.py && python3 make_equations.py
```

Both flows build the fiducial card (`make_fiducial_cards.py`, mode below) into `<cards_dir>_fid_<mode>/`, fit both cards, split the
signal theory into shape and normalisation, and write three tables. The rabbit flow reuses the Combine fiducial card if it exists and is newer.

**Current preference — acceptance uncertainty NOT included in the fiducial result.** Do not pass `--acceptance-unc` to
`run_xsec_breakdown.sh` and keep `INCLUDE_ACCEPTANCE = False` in `results_tables/make_tables.py`: the single-POI fit has no
in/out-of-fiducial migration treatment yet, so the acceptance uncertainty of σ_fid^pred is not propagated. (`--acceptance-unc` exists
in the Combine script only; the rabbit copy lags, see README.md "Known gaps".)

## 3. Rabbit fits by hand (any card)

```bash
rabbit_text2hdf5.py <card>/datacard.txt --outname card.hdf5 --rateParamKappa 2.718281828   # no --symmetrize
# Asimov (nominal cards)
rabbit_fit.py card.hdf5 -t -1 -o results/<name> --paramModel SharedMu --expectSignal r 1 --allowNegativeParam \
    --binByBinStatMode lite --binByBinStatType normal-additive --doImpacts --saveHists --saveHistsPerProcess --computeHistErrors
# hybrid cards: gate first, then fit the stored dataset
python3 rabbit/check_hybrid_blinding.py <card>/datacard.txt card.hdf5 && \
rabbit_fit.py card.hdf5 -t 0 --unblind ...same options...
# final asymmetric interval / Z: add  --scan r --scanPoints 41 --scanRange 3.5   (and --contourScan r --contourLevels 1 for asymmetric impacts)
```

Loops over card sets/categories. Run them from the rabbit working directory (`results/` and the `*.hdf5` tensors are created relative to the current directory); edit `TAG=` at the top of each script per study (`TAG=getting_started` is the shipped value); `CARDSETS` and `MODE` are environment variables and must be the same for the fit and the plot loop:

```bash
MODE=hesse ./fit_loop.sh && MODE=hesse ./plot_loop.sh                      # Asimov, nominal cards (default set cards_run2_merged)
MODE=full  ./fit_loop_hybrid.sh && MODE=full ./plot_loop_hybrid.sh         # hybrid, blinding-gated (default cards_run2_crdata_srasimov_merged)
CARDSETS="$V/cards_run2_crdata_srasimov_flat_r20_b12_merged" MODE=hesse ./fit_loop_hybrid.sh
./quicklook_hybrid.sh <path/to/datacard.txt> [name]                        # one hybrid card: convert, gate, fit, plot, breakdown -> one log (MODE=full for scan + contour impacts)
```

Quote Hessian σ only for fast relative comparisons; quote the **scan** for the final asymmetric interval and Z (`MODE=full`).
Checks worth running once per new configuration: `compare_card_tensor.py`, `check_rabbit_hessian.py`, `check_card_rates.py`.

## 4. Where each systematic / preference is configured

| What | Where | Default / current setting |
|---|---|---|
| Year correlation of the Run-2 cards | `make_datacards.py --decorrelate-years year\|none`; lists `YEAR_CORRELATED_PATTERNS` (AK4/AK8 JES, JER bases), `ALWAYS_YEAR_DECORRELATED_PATTERNS` (`*inverttight_to_fake*`) | per-year cards: `year` (everything tagged). `run_run2_fits.sh` builds its input cards with `none`: names carrying a year stay decorrelated, unlabelled names (b-tag, triggers) and theory correlate, `norm_*` correlate. Verify with `check_run2_correlations.py --card ... --years ...`. |
| Luminosity | `LUMI_SCHEME` in `make_datacards.py` (`lumi_13TeV_1516_l`, `_151617_l`, `_15161718_l`) | partially correlated; names are not year-tagged; unknown years fail |
| Parton shower | `make_datacards.py --decorrelate-shower group\|none` | `group`: one ISR/FSR nuisance per MC group |
| Background normalisation | `make_datacards.py --decorrelate-norms topology\|none`; wildcard rateParams `*resolved*`/`*boosted*`, range [0.2, 5] | `topology`: `norm_top_<resolved\|boosted>`, `norm_wjet_<...>` |
| Signal-theory treatment in the fiducial fit | `make_fiducial_cards.py --signal-theory shape\|gen\|drop`, `--theory-patterns` (default `LHEScaleWeight_*,LHEPdfWeight_*,sf_partonshower_*`), `--gen-yields` for `gen` | `shape`: each nuisance's signal templates rescaled so the total signal yield stays at nominal (one factor over all signal columns; channel migration kept). `gen` needs `make_fiducial_gen_yields.py` from `config_fiducial_v4_genonly.py` output. |
| Nuisance groups in the breakdown | `GROUPS` and `NORM_FREEZE` in `combine/python/uncertainty_breakdown.py`; the rabbit version uses the same groups plus `sf_L1prefiring` (in Other experimental) and `top_pt_reweight` (own row); signal theory row from `--signal-nuisances` | `norm_*` shown as the CR-stat part of Data statistical, plus a "frozen in full fit" row that overlaps the systematics |
| Combine fit method | `FIT_STRATEGY=0` + `--robustHesse` + `--robustFit 1` in `run_all.sh`, `run_run2_fits.sh`, `run2_expected_sig.sh`; `uncertainty_breakdown.py --fit-strategy` | strategy 0 + RobustHesse is deliberate (plain HESSE yields zero postfit bin errors); judge fits by values and errors, not status words |
| Postfit bands | `FD_SHAPES_NTOYS=200`; `--fd-shards`/`--fd-shards-combined` (sharded via `run_fd_shapes_sharded.sh` + `merge_fd_shapes.py`) | 4 shards (Run-2), 8 per-year; raise toys only for final plots (cost is linear) |
| r range and scan density | `FD_RRANGE="--rMin -2 --rMax 2"`; `uncertainty_breakdown.py --points/--rmin/--rmax`; `run_xsec_breakdown.sh --points/--rmin/--rmax` | breakdown defaults 61 points, r in [−1, 3]; `run_xsec_breakdown.sh` uses 41 |
| CR-only fits for the hybrid norms | `CRFIT_MINOS="--minos all"` (r frozen, so cheap); `INJECT_SIGNAL=1.0` in the scripts | `make_hybrid_data.py --inject-signal 0` gives a background-only pseudo-data for a null check |
| Binning | `run_binning_scan.sh --year --nbins --jobs`; `run_run2_binning_scan.sh --nbins-resolved --nbins-boosted`; `run_all.sh --binning=<yaml> --tag=<t>` | edge sets are written to `config/binning_scan_*/` |
| rabbit model | conversion: `--rateParamKappa 2.718281828`, `--symmetrize` unset; fit: `SharedMu`, `--allowNegativeParam`, `--binByBinStatMode lite --binByBinStatType normal-additive`, `-t -1` or `-t 0 --unblind` | closest to Combine's `autoMCStats 10`; the remaining few-percent difference is template morphing |

## 5. Rules that have bitten before

1. A tensor or card converted from a **nominal** set carries real SR data. Fit it only with `-t -1`.
2. `--unblind` (rabbit) is safe only because every hybrid fit is gated by `check_hybrid_blinding.py`. Do not bypass the gate.
3. Reading a rabbit scan: take the float axis labels, not `.centers`, and the stored value is ΔNLL, not 2ΔNLL.
4. Do not combine per-year cards that are year-tagged (`cards_cr_<year>`) for a Run-2 fit; regenerate input cards with `--decorrelate-years none` (what `run_run2_fits.sh` does).
5. Run `uncertainty_breakdown.py` with `-t -1` only on Asimov sets; on hybrid sets pass `--toys=""` (the xsec drivers do this from the directory name).
6. Always read nuisance names with and without the year suffix (`norm_*` and the breakdown regexes allow both).
7. Missing from the Mac and required by the drivers: see `MISSING_DEPENDENCIES.tsv` before a clean-checkout run.
