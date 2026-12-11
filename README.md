# vbs_fit_tools — rabbit and Combine tools for the CMS VBS semileptonic fit

Collected 2026-12-11 from the Mac working copies on `~/Desktop` (nothing was moved or deleted there;
files were **copied** with their modification times). This is a *local* repository: it has no remote and
nothing in it has been pushed. `MANIFEST.tsv` records, for every file, its tool, stage, status, original
Desktop path, source mtime, a short sha256 and a one-line note.

The analysis chain is: PocketCoffea (coffea histograms, **not** in this repo except one gen config)
→ `combine/` (histograms → datacards → Combine fits → breakdowns/plots) and, on the same datacards,
`rabbit/` (TensorFlow Hessian fits; independent of the Combine workflow) → `results_tables/` (LaTeX
tables and equation images from the pasted fit results).

**How to run the latest fits, with the settings for systematics and preferences: see [`RUNBOOK.md`](RUNBOOK.md).**

## Layout

| Directory | What it holds | Where it runs |
|---|---|---|
| `combine/` | Combine side. **Mirrors the `VBSfit/` layout**: drivers (`run_*.sh`, `run2_*.sh`, `profile_fits.sh`) at the top, python in `combine/python/`. Copy both into `.../sensitivities/VBSfit/` to deploy. | lxplus, apptainer image (`pyrun`) + CMSSW/Combine |
| `rabbit/` | rabbit side: fit/plot loops, hybrid blinding gate, Hessian health check, Hessian and scan-based breakdowns, tensor-vs-card comparison, `README_rabbit.md` (the operating notes). | lxplus, rabbit env (`/eos/user/v/vslokenb/vbs_semilep/rabbit/`) |
| `results_tables/` | `make_tables.py`, `make_equations.py`, `results_raw.txt` → CMS-style tables / equation images. `INCLUDE_ACCEPTANCE = False` (acceptance block switched off until a migration treatment exists). | Mac, pdflatex + PIL |
| `pocketcoffea_side/` | `config_fiducial_v4_genonly.py`, the gen-only config that feeds `make_fiducial_gen_yields.py`. | PocketCoffea env |
| `docs/` | Snapshots of the three `semilep_vbs_base` READMEs (Desktop copies, not the GitHub versions). | — |
| `legacy/` | `v28_inputs.py`, obsolete (no collected script imports it). | — |

## Combine tools by stage (`combine/`)

* **Inputs:** `python/make_histograms.py`, `make_histograms_kinematics.py`, `make_inputs_from_manifest.py`,
  `check_inputs_config.py`, `make_binning_scan.py`.
* **Cards:** `python/make_datacards.py`, `validate_datacards.py`, `make_run2_merged_cards.py`,
  `validate_merged_cards.py`, `check_run2_correlations.py`.
* **Hybrid datasets (CR data + SR pseudo-data):** `python/make_hybrid_data.py`, `check_hybrid_norms.py`, `read_cr_norms.py`.
* **Drivers:** `run_all.sh` (per-year pipeline, superset of `run_all_each_year.sh`), `run_binning_scan.sh`,
  `run_run2_fits.sh`, `run_run2_binning_scan.sh`, `run_run2_stats.sh`, `run_fd_shapes_sharded.sh`
  (+ `python/merge_fd_shapes.py`), `profile_fits.sh`, `run2_expected_sig.sh`, `run2_prepost_plots.sh`, `run2_sigma_r0_r1.sh`.
* **Cross sections / breakdowns:** `python/uncertainty_breakdown.py`, `python/make_xsec_tables.py`, `run_xsec_breakdown.sh`.
* **Fiducial:** `python/make_fiducial_cards.py`, `python/make_fiducial_gen_yields.py`, `run_fiducial_fit.sh`
  (+ `pocketcoffea_side/config_fiducial_v4_genonly.py`).
* **Fit helpers and plots:** `python/extract_postfit_params.py`, `impacts_eta.py`, `scan_combine_nuisances.py`,
  `scan_btag_ttbar.py`, `plot_postfit.py`, `plot_stacked_lumi.py`, `make_run2_plot_histfile.py`,
  `plot_pulls_summary.py`, `plot_cr_closure.py`, `plot_qvg_postfit.py`, `plot_sample_syst.py`,
  `plot_syst_ratios.py`, `quick_syst_prepost.py`.

## Rabbit tools by stage (`rabbit/`)

* **Docs:** `README_rabbit.md` (environment, tensor conversion, `--rateParamKappa`, local rabbit patches, validation vs Combine).
* **Checks:** `check_card_rates.py`, `check_hybrid_blinding.py` (gate for every hybrid fit), `check_rabbit_hessian.py`, `compare_card_tensor.py`.
* **Fits and plots:** `fit_loop.sh` (Asimov, nominal cards), `fit_loop_hybrid.sh` (data fits of hybrid cards, blinding-gated),
  `plot_loop.sh`, `plot_loop_hybrid.sh`, `quicklook_hybrid.sh`, `scan_fit_nuisances.py`.
* **Breakdowns:** `rabbit_uncertainty_breakdown.py` (fast, Hessian), `rabbit_breakdown_full.py` (likelihood scans),
  `rabbit_make_xsec_tables.py`, `rabbit_xsec_breakdown.sh`. These write the same rows and JSON format as the Combine versions.

## Known gaps and drift — read before trusting "latest"

1. **These are the Mac copies.** The production copies live in `.../sensitivities/VBSfit/` and the rabbit
   checkouts on EOS, which were not reachable from here. Anything edited on lxplus after the Mac copy
   (mtimes are in `MANIFEST.tsv`) is not in this repo. Compare the `sha256_16` column against `sha256sum | cut -c1-16`
   on lxplus before deploying from here.
2. **The rabbit xsec copies lag the Combine ones.** `rabbit/rabbit_make_xsec_tables.py` was copied from
   `combine/python/make_xsec_tables.py` on 2026-12-03 09:03; the Combine version was edited again at 23:40 and
   gained `--acceptance-unc` / `--gen-yields` (relative acceptance uncertainty of the predicted σ_fid).
   `rabbit/rabbit_xsec_breakdown.sh` also differs from the newer `combine/run_xsec_breakdown.sh`.
   The rabbit versions have not been brought up to date.
3. **Referenced but not on the Mac** (`MISSING_DEPENDENCIES.tsv`): `plot_stacked.py`, `run_impacts_one_cr.sh`,
   `check_rateparams.py`, `compare_breakdowns.py`, `run_qvg_postfit_check.sh`, `calculate_pulls.py`,
   `make_histograms_SRonly.py`, `make_v28_manifest.py`. Also `run_all_each_year.sh` (named as a current driver) and `run_all_fast.sh`
   (V's local variant) are not on the Mac at all. A Combine run from this repo alone is therefore incomplete.
4. **Not yet in the GitHub repo `semilep_vbs_base`:** most of `combine/` beyond what the committed
   `VBSfit/README.md` describes (lumi scheme, sharded FitDiagnostics, hybrid Run-2 flow, fiducial and xsec tools).
   This repo is not a clone of that one; merging the two is a separate step.
5. `combine/python/make_datacards.py` and `make_histograms.py` contain the theory-decorrelation-by-sample code
   (`--split-theory-by-sample`, `sample_split`). It is deliberately undocumented here, as in the READMEs.
6. The fiducial fit has a single POI and no in/out-of-fiducial migration treatment; the acceptance uncertainty of the
   prediction is therefore not propagated in `results_tables/` (switch: `INCLUDE_ACCEPTANCE` in `make_tables.py`).

## Not collected on purpose

PocketCoffea processing code and configs, the `*_patched.py` PocketCoffea weight modules, `condor_hadd/`,
`psweight_scan/`, `make_histograms.py.pre_validation_backup`, the old `datacard_vbs.txt`, and everything not
related to the VBS fit (SpinQuest, HGCal, screenshots, personal files).
