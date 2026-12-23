# 2023 preBPix pipeline: checklist

Config: `run3_initial_config_jinw/config_semilep_evaluateMC_2023_preBPix.py` (Jin's config; **not modified**).
Pipeline: `run3_initial_config_jinw/pipeline_2023preBPix/`. Last audit: 2026-12-09.
Re-run the automatic part at any time with:
`/work/users/vsloken-fnal/envs/my-env/bin/python pipeline_2023preBPix/preflight.py --stage main` (also `metxy`, `metrecoil`).
It rewrites `preflight_status_<stage>.md`.

## Pipeline stages (in order)

| # | stage | config | output (in run3_initial_config_jinw/) | then |
|---|---|---|---|---|
| 0 | inputs | `make_dataset_definitions_2023.py` + build-datasets | `datasets/<sample>_2023.json` (unskimmed, 20 samples) | — |
| 1 | `metxy` | `config_METcorr_2023_preBPix.py` (Z→μμ, ≤50 files per MC sample) | `output_METcorr_2023_preBPix/` | `post_2023preBPix.sh metxy` → `deepmet_xy/deepmet_xy_corrections_2023_preBPix.json` |
| 2 | `metrecoil` | `config_METcorr_recoil_2023_preBPix.py` (needs step 1 json) | `output_METcorr_recoil_2023_preBPix/` | `post_2023preBPix.sh metrecoil` → `deepmet_recoil_v2/deepmet_recoil_nominal_2023_preBPix.json` |
| 3 | `main` | `config_semilep_evaluateMC_2023_preBPix.py` (31 MC + 4 data datasets) | `output_semilep_2023_preBPix/` | — |
| 3b | `stitch` | `config_semilep_evaluateMC_2023_preBPix_stitch.py` (W 1J/2J, gen pT(W)<40, MC only) | `output_semilep_stitch_2023_preBPix/` | `post_2023preBPix.sh main`: merge 3+3b, cutflow/yields, CR-only plots |

Each stage: `run_2023preBPix.sh <stage> smoke`, check it, then `run_2023preBPix.sh <stage> full` (detached, see the script header).
The runner refuses to start if a preflight blocker fails or another Dask Gateway cluster is alive.

## A. Blockers: missing files (the main stage cannot run without these)

- [x] **A1. DeepMET xy correction json.** `output_METcorr_2023_preBPix/deepmet_xy/deepmet_xy_corrections_2023_preBPix.json`.
      Get it from Jin, or produce it with stages 0→1 (blocked by A6). The config raises `FileNotFoundError` at import without it.
- [x] **A2. DeepMET recoil map.** `output_METcorr_recoil_2023_preBPix/deepmet_recoil_v2/deepmet_recoil_nominal_2023_preBPix.json`.
      Get it from Jin, or produce it with stage 2 (needs A1). Derivation settings, from the script header: `--binning qt_njets --njets-merge-from 4 --coarse-qt-upar 4:0,20,60,100,150,300,500`.
- [x] **A3. Signal BDT models.** `run3_initial_config_jinw/bdt_withforwardqvg_fixssWW/` (20 json for 2023_preBPix: 5 folds × resolved/boosted × mu/e). Only on Jin's side.
- [x] **A4. WW-vs-WZ BDT models.** `run3_initial_config_jinw/bdt_22EElumi_v5_WWvsWZ_merged/` (18 json). Only on Jin's side.
- [x] **A5. Tagger SFs (2022 versions, applied to 2023 on purpose by the config):**
  - [x] `temporary_workspace/run3_QvGSF/qvgsf_2022_postEE_dj.json` and `qvgsf_2022_postEE_dj_diag.npz` (QvG SF + systematics)
  - [x] `run3_initial_config_jinw/output_boosted_control/fj_WvsQCD_SF_tau21cut.json` (Run 3 2022)
  - [x] `run3_initial_config_jinw/output_boosted_control/fj_tau21_SF.json` (Run 3 2022)
  - Our `output_boosted_control_{16pre,16post,17}/` copies are **Run 2**. Do not substitute them.
  - Workers open these lazily, so a missing file fails at runtime on every dataset, not when the config builds.
  - **Exception: the `_diag.npz` (the only non-JSON file of A1–A5) does NOT fail when missing.** `tagger_sfs_2022._get_diag_arrays()`
    returns `{}` and the QvG systematic variations come out wrong or empty without any error. Copy it explicitly (a `*.json` glob drops it).
- [ ] **A6. Unskimmed per-sample dataset jsons** `datasets/<sample>_2023.json` for 20 samples (DY MLL-50/10to50, inclusive W, 10 top, ZZZ, WG, VBF-W, Muon0/1, EGamma0/1).
      Needed only if A1/A2 are re-derived here. `make_dataset_definitions_2023.py <outdir>` queries DAS (`/cvmfs/cms.cern.ch/common/dasgoclient`, needs the proxy).
      Then run PocketCoffea build-datasets. Check that the output file names match `<sample>_2023.json`, the name the config expects.

## A'. Fetch validation (2026-12-09 22:08, fetch_from_lxplus.sh fetch from Jin's /afs/.../Pocket/run3 + run3_QvGSF)

- [x] Preflight main: **0 blockers** (1 warning: no private VV signal).
- [x] All 5 correctionlib files load and carry the names the code asks for: `DeepMETResolutionTune_xy_offset`, `DeepMETResolutionTune_recoil_qmap`, `btagPNetQvG_SF`, `fj_WvsQCD_SF_tau21cut`, `fj_tau21_SF`.
      All 15 WvsQCD and 15 tau21 systematic keys used by `tagger_sfs_2022.py` are in the jsons.
- [x] QvG `_diag.npz`: 10 SF_q/SF_g pairs (isr/fsr/jes/jer/pu up/dn), each (18,8,4). This matches `_QVG_SOURCES`; the code splits them by η region itself.
- [x] All 38 BDT models for 2023_preBPix load in XGBoost from their own directories: `bdt_withforwardqvg_fixssWW` (134 files fetched; models use 97 boosted / 75 resolved features) and `bdt_22EElumi_v5_WWvsWZ_merged` (60 files; 87 / 63 features).
      Feature counts not yet checked against the workflow's input lists; the smoke test will catch a mismatch.
- [x] Real config build (DeepMET files present, no bypass): builds and loads 35 datasets and 13 categories, b-tag SF applied.
- [x] Jin's `skimmed_dataset_definition_hadd_2023.json` (saved as `datasets/jin_*`) is **byte-for-byte equal to our `skimmed_2023.json.bak_sumgw`**: same 78 datasets, files and xsecs as `skimmed_2023.json`, plus `sum_genweights`.
      The config keeps using the symlink to `skimmed_2023.json` (no sum_genweights; per-chunk sum, verified equal; `--limit-files` safe). With Jin's json, every file would have to be processed.
- [ ] A6 (unskimmed `<sample>_2023.json`) not fetched. Not needed, because A1 and A2 came from Jin.
- [x] Flat upload cleaned (2026-12-09 23:07): 870 top-level json (507 MB, uploaded 21:43–22:03) moved to `run3_initial_config_jinw/_unused_flat_upload_20261209/` (list in `MANIFEST.txt`). Not deleted.
      Only Jin's helper tools read top-level json (`do_hadd*.py` hadd.json, `plotPU.py` puWeights.json), and none of them is part of this pipeline. Preflight is still at 0 blockers afterwards.
      To free the space: `rm -r run3_initial_config_jinw/_unused_flat_upload_20261209`.
- Nothing staged or launched (user instruction, 2026-12-09).

## B. Resolved during the audit (verified)

- [x] B1. Dataset json `datasets/skimmed_dataset_definition_hadd_2023.json` was missing. It is now a **symlink** to `../../datasets/skimmed_2023.json`.
      That file has all 31 MC samples and data era C (Muon0/1, EGamma0/1; 23–28 files each).
- [x] B2. Normalisation check. The config's comment says the json carries pre-skim `sum_genweights`. `skimmed_2023.json` does not.
      PocketCoffea then sums `skimRescaleGenWeight*genWeight` per chunk. For TbarBQ, WGtoLNuG and WWW this equals the pre-skim metadata total (`skimmed_2023.json.bak_sumgw`) to <1e-7.
      Jin's workflow does **not** sign-patch genWeight, unlike `workflow_run3_2023.py`, so this mode is consistent, and `--limit-files` keeps the normalisation.
      Do **not** switch to `.bak_sumgw`: its `sum_signOf_genweights` values are larger than `nevents`, which is impossible.
- [x] B3. PocketCoffea fork `latest_poco` (branch `nonprompt`) is enough for this config. With A1/A2 bypassed, the config builds and `cfg.load()` resolves 35 datasets and 13 categories in the container (`buildtest_inside.sh`, log `buildtest_last.log`).
      `get_jersmear_SFunc`, `weights_run3.SF_ele_trigger`, `get_JetVetoMap` and the `${cvmfs:...}` resolver are all present. Jin's AFS `PocketCoffea_update` is not needed.
- [x] B4. Triggers: `params/triggers.yaml` has 2023 IsoMu24 / Ele30_WPTight_Gsf. Data-stream overlap removal happens in `trigger_pd_overlap_cut` (EGamma: ele && !mu).
- [x] B5. Lepton SFs resolve in CVMFS: electron HLT `HLT_SF_Ele30_MediumID` (evaluates to 0.97 at η=0.5, pT=50), EGM ID/reco, MUO `NUM_TightID_DEN_TrackerMuons`, `NUM_TightPFIso_DEN_TightID`, `NUM_IsoMu24_DEN_CutBasedIdTight_and_PFIsoTight`.
      They match the selections (cutBased Medium electrons; tight muon ID, pfRelIso04 < 0.15).
- [x] B6. b-tag: `params/btag_eff_2023_preBPix.json` exists (correction `btag_eff_2023_preBPix`), so `sf_btag_fixedwp` **is applied**. BTV PNet json 2025-08-20 exists.
- [x] B7. Pileup, lumi (17.96 fb⁻¹), golden JSON, JEC/JER and jet veto maps come from the fork's 2023 defaults (present). Proxy: 146 h left on 2026-12-09.

## C. Physics and config flags (decide; not errors)

- [x] C1. **Blinding at the source (2026-12-10, user):** `config_semilep_evaluateMC_2023_preBPix_blinded.py` = Jin's config with `blinding_cuts_2023.mc_only_cut`
      ANDed into `baseline`, `resolved_e/mu`, `boosted_e/mu`: data never enters them, MC and the 8 CR categories unchanged (verified: build OK, 35 datasets, 17 weights,
      blind cut on exactly those 5 categories). `run_2023preBPix.sh main`, `buildtest_inside.sh` and `preflight.py` now use the blinded copy (backups `*.bak_*`);
      Jin's original is untouched. The stitch config is MC-only (imports Jin's module; same category names, so the merge still works). `check_yields.py` / CR-only plots still hide the SRs as a second layer.
      Not yet run on data: the main smoke will show it (data rows in the blinded categories must be 0).
- [ ] C2. **No signal:** `PRIVATE_VV_READY = False`. The EWK VV signal and QCD-VV samples are not in the skim, so this is a background + data run only.
- [ ] C3. **2022 tagger SFs on 2023** (QvG, WvsQCD, tau21, with 2022 uncertainties), and **2022 v5 WW-vs-WZ BDTs**. This is intended by Jin's header; flagged as a systematic to revisit.
- [ ] C4. **No nonprompt (fake-lepton) estimate for 2023 (details and options: section F).** There is no 2023 inverted-lepton config (`config_invertlepton_*` exists only for 2024 and generic v5/v7/v8), and no 2023 fakelepton weights.
      QCD is therefore missing from the CRs. Expect a data/MC excess, mainly in e channels; the earlier 2023 data/MC check showed a ~15 % μ/e gap.
- [ ] C5. **No diboson WW/WZ/ZZ background** in `skimmed_2023.json`, only VVV, WG and VBF-W. This is the same gap as in the datamc2023 check.
- [ ] C6. **Cost:** full JES/JER regrouped variations, electron/muon scale-and-smearing, LHE scale/PDF/PS and tagger variations on every MC chunk. Expect the main stage to take much longer than the 44 min of datamc2023, likely many hours.
      Histogram output only; check storage before launching (/work at 79.6 / 100 GB on 2026-12-09).
- [x] C7a. **b-veto / fixed WP verified (2026-12-10):** PNet (`btagPNetB`) fixed WPs L=0.0358 / T=0.6172 from the PocketCoffea 2023_preBPix defaults, identical to the BTV `particleNet_wp_values` in the 2025-08-20 file.
      Workflow: `BJetLoose`/`BJetTight` = `JetGood` with |eta|<2.5 (`JetGoodBtagAcc`) passing L / T. Every SR/WCR cut uses `nBJetLoose == 0`, every TTCR cut uses `nBJetTight > 0`.
      Weight `sf_btag_fixedwp` (BTV method 1a, 3 exclusive classes untagged/L-not-T/T) uses the same jets, the same tagger and WPs, `particleNet_comb` (b,c) + `particleNet_light`, and the eff map `params/btag_eff_2023_preBPix.json` (exists, PNet L/T, groups top/wjets/dy/other/all), so it is active (APPLY_BTAG_FIXEDWP=True).
      Caveat: `group_of()` maps "unpolarized" (signal VV) samples to group `vv`, which the eff map does not have; harmless now (no signal, C2), but it will fail once signal is added.
      The FR measurement (config_nonprompt_2023_preBPix, as 2024) has **no b-veto** in the QCD region, and therefore no b-tag SF.
- [ ] C7. b-tag efficiency map provenance: produced by Jin (`config_btag_eff_2023_preBPix` + `_stitch`). Not re-derived here. Re-derive if the preselection changes.
- [ ] C8. W+jets: 0J + PTLNu-binned 1J/2J (main) **plus** 1J/2J at pT<40 (stitch, stage 3b). Do not use the main output alone; `post main` refuses to merge until stitch is complete.

## D. Cutflow

- [ ] D1. There is no dedicated 2023 cutflow config. `config_semilep_cutflow.py` is a Run 2 config with UL datasets.
      Use PocketCoffea's built-in cutflow instead (initial → skim → presel → per category). `check_yields.py` prints it per dataset, plus weighted yields per category and sample group (`post main` writes `yields_main_2023_preBPix.{txt,csv}`).
      If you want an N-1 or per-cut cutflow for the 2023 preselection, that is a new item to build.

## E. Run log

| date | stage/mode | result |
|---|---|---|
| 2026-12-09 | build test (A1/A2 bypassed) | config builds; 35 datasets; 13 categories; 17 weights incl. sf_btag_fixedwp |
| 2026-12-09 | preflight main | 7 blockers (A1–A5) |
| 2026-12-09 22:01 | upload check (upload still in progress, 703 new files, all flat in run3_initial_config_jinw/) | 38/38 BDT names present at top level (not in the bdt_* subdirs; provenance not verifiable from a flat dump); A1, A2, A5 (incl. npz) not uploaded; A6: 6/20 (DY MLL-50, DY MLL-10to50, EGamma0/1, Muon0 so far) |
| 2026-12-09 22:08 | fetch from lxplus + validation | 0 blockers; all files load; real config builds (section A') |
| | metxy smoke | not needed (A1/A2 fetched) |
| | main smoke | not run (A1–A5) |
| 2026-12-10 00:18 | FR smoke #1 (unskimmed, 1 file/dataset, local futures) | data OK; 3 MC datasets failed `ConfigKeyError: Missing key cutBased_Veto` (sf_ele_id) -> fixed in params_2023nonprompt.yaml |
| 2026-12-10 00:32 | FR smoke #2 | 5/5 datasets OK, no errors; results in section G; plots in `plots_smoke_nonprompt_2023_preBPix/` (`plot_nonprompt_smoke.py`) |
| 2026-12-10 02:12 | FR full (`run_nonprompt_2023preBPix.sh`, unskimmed, MC uncapped, 50w, data first then MC) | launched; log `logs/nonprompt_full_20261210_021235.log`, out `output_nonprompt_2023_preBPix/` |
| 2026-12-10 02:16 | FR full, data pass | Muon0 failed: `scheduler-connection-lost` (2 worker processes died; worker memory <= 1.9/6 GB afterwards); retried by the resume pass. Muon1 9% after 15 min; workers ~22% CPU (reads are the bottleneck) |
| 2026-12-10 ~02:45 | XCache (user) | config reads unskimmed files via `root://xcache.cms.rcac.purdue.edu/` (`NONPROMPT_XCACHE=1`, default); 6/6 test files served. The data pass in flight keeps the global redirector; the MC pass and the Muon0 retry use XCache. ZZZ (FNAL skim) unchanged |
| 2026-12-10 03:50 | FR full, data pass 1 (global redirector) | Muon1, EGamma0 failed `XRootD Operation expired` on one file each (skip-bad-files false -> whole dataset lost); both files read fine via XCache. Killed the pass (EGamma1 at 37 pct), stopped the cluster, errors -> `output_nonprompt_2023_preBPix/old_err_globalredirector/` |
| 2026-12-10 03:53 | FR full relaunch, all reads via XCache | log `pipeline_2023preBPix/logs/nonprompt_full_20261210_034922.log` |
| 2026-12-10 06:10 | FR full, data pass done (XCache) | 4/4 data, 0 errors (Muon0 31 min / 231M ev, Muon1 31, EGamma0 42, EGamma1 36; ~123k ev/s on 50w, ~88 pct CPU). Raw data tight/loose (no prompt subtraction), cat 35: mu 0.625 (479k loose), e 0.571 (475k loose); rises with pT (mu 0.50 -> 0.89, e 0.48 -> 0.69) as expected from prompt contamination. MC pass started 06:10, 20 datasets, ~1.9G events, projected end ~11:00-12:00 UTC |
| 2026-12-10 06:10-07:25 | FR full, MC pass | twice hung at the first MC job (DY MLL-10to50): client->scheduler `CommClosedError` right after submission, workers idle, scheduler logs clean. Killed, clusters stopped |
| 2026-12-10 07:27 | MC one dataset per invocation, smallest first (`run_nonprompt_mc_bysize.sh`, hang guard 20 min no progress / 30 min frozen log) + `chain_nonprompt_mc_retries.sh` (2 retry passes for what is missing) | first results: tW 2L2Nu x2 OK; ZZZ lost the scheduler connection mid-run; TbarB s-channel (41 files) hung -> not file-count related, intermittent gateway connection drops. Facility health: only the old EOS issue |
| 2026-12-10 15:28 | FR campaign complete | 24/24; W 0J needed retry pass 2. FR chain run 15:30 (section G, G3/G4) |

## F. Nonprompt (fake-lepton) estimate for 2023 -- scan of run3_initial_config_jinw (2026-12-09)

**Not in the pipeline.** Nothing in config/workflow 2023 references fake/nonprompt weights.
There are **no 2023 FR files** anywhere: none locally, and the `fakelepton_weights*.yaml` files have only `2022_postEE` and `2024` blocks.
Every FR root file is on Jin's AFS (`/afs/.../Pocket/run3/output_nonprompt_*`); there are no local `lepton_weights*.root`.
File mtimes are all the 20:57 copy-in, so "most recent" below is judged from content (years and versions).

Most recent relevant chain = **2024**, which is the template to port:
| step | 2024 file (Jin) | 2023 equivalent needed |
|---|---|---|
| FR measurement, QCD-enriched recoil region (DeepMET-res MET<30, recoil jet pT>30/35/40/45, >=3 jets; loose leptons) | `config_nonprompt_2024.py` (workflow_evaluate_2024, 2024 DeepMET xy+smear) | `config_nonprompt_2023_preBPix.py` on workflow_evaluate_2023 + the 2023 DeepMET jsons we now have |
| FR = tight/loose, prompt-MC subtraction, contamination up/down | `compute_fake_rate_coffea.py`, `compute_fakelepton_weights_coffea.py` (`factors.yaml out.coffea in*.coffea`) | reuse as is |
| coffea -> `lepton_weights_<year>.root` (`*_pt_eta_weights_qcd_enriched_{30,35,40}_deepmet_resolution_3j_nominal`) | `coffea_to_root.py --input --output` | reuse |
| FR config block | `params/fakelepton_weights_noiso_3j.yaml` ("2024": nominal 35, kin up/down 30/40, contamination up/down files) | add a `"2023_preBPix"` block |
| application, inverted lepton (loose-not-tight: mu looseId iso<0.2, e cutBased_Veto; `object_preselection_run3_invertlepton.yaml`) | `config_semilep_evaluateMC_addscaleweight_invertlepton_2024.py` + `_stitch`, `workflow_invertlepton_2024.py` | `config_invertlepton_2023_preBPix.py` + `_stitch`: the 2024 FR wiring on top of the 2023 config (samples, tagger SFs, b-tag fixed WP, DeepMET recoil) |
| template = data - prompt MC in the inverted region | `compute_nonprompt_subtractMC.py` + `params/nonprompt_subtraction_factors*.yaml` | reuse; check the yaml has no 2023 assumptions |
Older 2022 chains (`config_invertlepton_*_v5/v7/v8`, `config_QCD_VR_invertlepton*`, `fakelepton_weights_{,3j,noiso,tighttoloose,tighttomedium}.yaml`) are superseded by `noiso_3j`.

Feasibility facts:
- The 2023 skim (`config_2023_skim.py`) cuts only on lepton pT/η (no ID/iso) and has no MET/mT cut, with the same IsoMu24 / Ele30_WPTight_Gsf triggers as 2024. **But its >=3 jet count (raw AK4 pT>30 + AK8 pT>200) loses 4-9% of the data FR region; see section G. The FR is therefore measured on UNSKIMMED inputs (as 2024).** The inverted (application) region can still use the skim.
- Jin's FR region is the same recoil-method idea as our Run 2 FR (qcd_enriched_recoil_30/35/40).

Decision options:
- [ ] F1. Ask Jin whether a 2023 FR exists on AFS. To look yourself: `ssh lxplus ls -d /afs/cern.ch/work/j/jinw/public/semilep_vbs_base/Pocket/run3/output_nonprompt_*`.
- [x] F2 (chosen 2026-12-10). Port the 2024 chain to 2023 preBPix (2 new configs + yaml block; the rest reused). Two extra campaigns: the FR region, then the inverted region (+ stitch).
- [ ] F3. Provisional: apply the 2024 (or 2022_postEE) FR to 2023 with an enlarged uncertainty. Fast, physics-weak; only for a first look.

## G. FR measurement config for 2023 preBPix (built 2026-12-10)

Files (all new; Jin's originals untouched):
| file | what |
|---|---|
| `config_nonprompt_2023_preBPix.py` | mirrors `config_nonprompt_2024.py`: same skim, preselection, 4 QCD categories, weights, histograms. Header lists every deviation |
| `custom_cut_functions_nonprompt_2023.py` | verbatim (AST-identical) copies of nLepton_skim, select_QCD_CR, qcd_enriched_cut_{30..45}_deepmet_resolution_3j, trigger_pd_overlap_cut + a diagnostic lnujj-skim tag |
| `params/params_2023nonprompt.yaml` | loose-lepton SFs: e Veto ID (0.990), HLT_SF_Ele30_LooseID, mu LooseID, IsoMu24 Medium trig SF; adds cutBased_* -> EGM WP map (latest_poco lacks it) |
| `datasets/<sample>_2023.json` (23) | unskimmed jsons copied (not moved) from `_unused_flat_upload_20261209/` |
| `pipeline_2023preBPix/buildtest_nonprompt_inside.sh`, `smoke_nonprompt_inside.sh`, `check_nonprompt_smoke.py`, `smoke_nonprompt_result.txt` | build test, smoke test, analysis |

Switches: `NONPROMPT_INPUT=unskimmed|skimmed`, `NONPROMPT_SKIMDIAG=1` (adds `<cat>_inskim` categories), `NONPROMPT_MC_MAX_FILES=N`.
Build: unskimmed 24 datasets / 8519 files; skimmed 24 / 769 files. Lumi 17960 pb-1. ZZZ always from the skim (no unskimmed json).

DeepMET (user, 2026-12-10: keep the DeepMET calibrations/corrections on for the FR): xy offset (data+MC) + MC recoil map from Jin's 2023 jsons,
as in config_semilep_evaluateMC_2023_preBPix.py; the QCD cut reads `DeepMETResolutionTuneCorr`. The smoke confirms it is active
(corrected != raw: data mean -0.3 GeV, DY +1.0 GeV, W +0.2 GeV). Two extra histograms `deepmet_resolution_tune_{corr,raw}` make a missing
corrected MET fail loudly (select_QCD_CR would otherwise silently fall back to the raw one).
- [ ] G-caveat: the recoil map subtracts `LeptonGood` (tight) to get the hadronic recoil; loose-not-tight MC events have no LeptonGood. Same in Jin's 2023 code; check with Jin whether the recoil map should use the loose lepton for the FR.

Smoke result (1 file per dataset; Muon0, EGamma0, W 1J, TTtoLNu2Q, DY MLL-50 1J):
| dataset | FR-region events (cat 30 / 35 / 40 / 45) | fraction kept by lnujj skim |
|---|---|---|
| Muon0 | 796 / 793 / 773 / 742 | 0.915 / 0.917 / 0.926 / 0.931 |
| EGamma0 | 930 / 926 / 913 / 872 | 0.960 / 0.964 / 0.972 / 0.976 |
| TT, W, DY (MC) | 2713 / 47 / 1 (cat 30) | 1.000 |
Raw data tight/loose (cat 35): mu 0.616 all vs 0.640 in-skim (+4%), e 0.510 vs 0.511. The skim drops more loose than tight muons, so it **biases the muon FR**;
MC is unaffected, so the loss is a data-only effect (cause not identified; the skim counts raw-NanoAOD jets).
- [x] G1. Decision: **unskimmed input for the FR measurement** (the config default, = 2024).
- [x] G2. Done 2026-12-10: `params/nonprompt_subtraction_factors_2023.yaml` (copy of nonprompt_subtraction_factors.yaml, which has the ratio/weight pairs) + 4 tW at -1.0 + Muon0/1, EGamma0/1 at +1.0. Was: `params/nonprompt_subtraction_factors_only.yaml` lacks the four 2023 tW samples (TWminusto2L2Nu, TbarWplusto2L2Nu, TWminustoLNu2Q, TbarWplustoLNu2Q); add them (-1.0) in a 2023 copy before compute_fake_rate_coffea.py.
- [x] G3. Full FR run DONE 2026-12-10 15:28 UTC: 24/24 outputs in `output_nonprompt_2023_preBPix/` (unskimmed, uncapped, XCache; processed event counts = json nevents for every dataset).
      Data 03:49-06:10 (one pass). MC needed one-dataset-per-run + hang guard + 2 retry passes (intermittent client->scheduler drops through the gateway: 8 of 28 single-dataset MC runs (20 + 7 + 1) hung or lost the connection).
- [x] G4. FR chain DONE (15:31): `compute_fake_rate_coffea.py` -> `fr_2023_preBPix/fakerate_2023_preBPix.coffea`; `compute_fakelepton_weights_coffea.py` -> `lepton_weights_2023_preBPix{,_contamination_up,_contamination_down}.coffea`;
      `coffea_to_root.py` -> `fr_2023_preBPix/lepton_weights{,_contamination_up,_contamination_down}_2023_preBPix.root` (100 hists each, 2024 naming).
      `params/fakelepton_weights_noiso_3j_2023.yaml` = Jin's yaml + `"2023_preBPix"` block (nominal 35, kin 30/40, contamination files); all 10 references resolve.
      Factors: `params/nonprompt_subtraction_factors_2023.yaml` (tW + Muon0/1, EGamma0/1 added to factors AND factors_up/down; checked all 24 samples in all 3 blocks).
      Results, cat 35: prompt MC = 37 pct of loose mu, 22 pct of loose e; FR raw -> subtracted: mu 0.624 -> 0.567, e 0.571 -> 0.476; weight FR/(1-FR) median mu 1.36, e 0.91 (max 3.4 / 3.7).
- [x] G4b. FR / QCD-region plots (2026-12-10): `plots_nonprompt_2023_preBPix/` (76 PNGs, `pipeline_2023preBPix/plot_nonprompt_fr_2023.py`): FR and weight pT x eta maps per region, 1D FR vs pT/eta (4 regions + contamination band + raw data FR), and per QCD region stacked data vs prompt MC for loose/tight e/mu pT, eta, phi and corrected/raw DeepMET (ratio pad 0.5-1.5; data/MC 2.7-3.2 off-scale since QCD is not in the MC). No baseline/SR data read.
- [ ] G5. Sanity-check the FR against Jin's 2024 maps (on AFS, not fetched): the 2023 FR (~0.5-0.6) looks high for loose = no-iso; check the recoil-correction caveat (LeptonGood) and per-bin stats before using it.
- [ ] G6. Inverted-region (application) config for 2023 preBPix + `_stitch`, using `params/fakelepton_weights_noiso_3j_2023.yaml`; then `compute_nonprompt_subtractMC.py`.

## Action items, in order

1. **Ask Jin** for A1–A5 (DeepMET xy + recoil jsons, the two BDT dirs, the 2022 QvG / WvsQCD / tau21 SF files). This unblocks everything at once.
   Drop them at the paths above, then run `preflight.py --stage main` until it shows 0 blockers.
2. Only if you want to re-derive DeepMET here instead: build the A6 jsons → `metxy` smoke/full → post → `metrecoil` smoke/full → post.
3. `run_2023preBPix.sh main smoke` and `stitch smoke`. Check `error/*.err` and the `check_yields.py` table.
4. `main full` and `stitch full` (sequential, one Dask cluster) → `post_2023preBPix.sh main` → look at a rendered CR plot.
5. Decide C1–C5 (blinding at the source, signal samples, nonprompt for 2023, diboson).


## H. Main campaign on the newest PocketCoffea (2026-12-10)
- [x] H1. PocketCoffea: worktree `/work/users/vsloken-fnal/latest_poco/PocketCoffea_upstream_20261210`, branch
      `nonprompt-upstream-20261210` = fork `nonprompt` (fd1114fa + uncommitted Purdue thread-env patch) merged with upstream
      main fbaf6d9f (150 commits, 2026-12-10). Conflicts: runner chunksize (upstream + 5000 floor), columns_manager
      (upstream get_weights, data keeps weight variations), legacy calibrators (upstream Rochester + fork Run-2 eleSS).
      Live fork checkout untouched (Run-2 production + FR campaign used it). run_inside.sh takes POCO (default = old fork).
- [x] H2. Newest tags resolved for 2023_preBPix: EGM reco/ID/SS/HLT 2026-12-01 (HLT via params/params_2023_latest_overrides.yaml,
      Jin's params_2023.yaml pinned 2025-12-15), MUO 2026-06-18, LUM 2024-01-31, BTV 2025-08-20, JME 2026-07-15 (all newest on
      CVMFS), lumi 17964.2 /pb, golden JSON from CVMFS. Note: the FR (G) used EGM HLT 2025-12-15 and the old fork.
- [x] H3. Variations: weights (pileup, mu id/iso/trig, ele id/reco/trig, LHE scale, PDF, PS ISR/FSR, QvG, tau21, btag fixedWP);
      shapes jet_calibration (11 regrouped JES + JER, AK4/AK8 Puppi), electron_scale_and_smearing, muons_scale_and_resolution.
- [x] H4. Stitch built from the blinded module: config_semilep_evaluateMC_2023_preBPix_blinded_stitch.py.
- [x] H5a. Smoke 1 (merged code, 8->50 workers): 3/3 outputs, 129 variations, but ALL shape variations broken (baseline
      0.10-0.87 x nominal, some negative). Cause (pre-existing, also in the old fork: local 1-chunk A/B): Jin's workflow_evaluate_2023
      with deepmet replace_met=True overwrites events.DeepMETResolutionTune in place; PocketCoffea reuses the events object across
      variation passes and resets only calibrated collections -> DeepMET re-corrected every pass (compounding). Nominal + weight
      variations unaffected; FR campaign (nominal only) unaffected. Fix: workflow_semilep_2023_varsafe.py (restores the input DeepMET
      before every pass), used by the blinded config (and the blinded stitch). 1-chunk check: shape vars 0.99-1.03 x nominal,
      nominal identical. Plots: pipeline_2023preBPix/plots_debug/ (bug) and plots_debug/fixed_1chunk/ (fixed).
      NOTE for Jin: config_semilep_evaluateMC_2023_preBPix.py (and any config with replace_met + shape variations) has this bug.
- [ ] H5b. Smoke 2 (fix, 50 workers) -> gate -> full main+stitch (run_main_bydataset.sh: 75 workers, chunksize 15000, retries at 50):
      chain_smoke_then_main_full.sh, log in .current_chain_log.

- [x] H6. 2026-12-10 22:02: per-dataset driver too slow (nevents in the skim json are post-skim: 322 M MC events left, ~80 h at
      75 workers). Killed at 22:24 (11/35 main outputs kept; TWminustoLNu2Q partial lost; WZZ had failed on a gateway drop).
- [ ] H7. Planner-scheduled campaign (user's dask_planner_bundle, unpacked in pipeline_2023preBPix/dask_planner_unpacked/,
      planner copy + plans in pipeline_2023preBPix/planner/): ONE cluster, 150 workers x 1 core x 6 GB, chunksize 15000,
      remaining 23 main samples in 19 groups (group-samples, shortest first: data, small MC, then DY2J/TTsemilep),
      stitch 2 groups. Planner rates: MC 60 s/kevt (estimated from TbarW at 75 workers, NOT yet measured per chunk),
      data 1.4 s/kevt. Predicted 39.4 h main + 5.0 h stitch. Driver pipeline_2023preBPix/run_planned.sh (retry passes at
      75 workers over missing groups; hang guard 25/40 min). Outputs output_c01_gNN_2023_preBPix.coffea next to the 11
      per-dataset outputs. Launched 22:26.
- [x] H8. 2026-12-11 14:50 user: for these PRELIMINARY iterations cap heavy MC at ~ Run-2 mean post-skim WJets HT-200To400
      statistics (skimmed_rescale.json: 3.82/3.28/9.19/13.05 M -> mean 7.34 M = 22 files of the 2023 skim). NOT for final
      processing. Uncapped pass 0 stopped 15:00 (TTtoLNu2Q ~25% lost); relaunched 15:02 with LIMIT_FILES_MAIN/STITCH=22 on the
      3 missing main groups (g08 W200to400_1J 22/27 files, g02 TTtoLNu2Q 22/147, g01 DY2J 22/167) and stitch (W 2J incl 22/88,
      W 1J 19/19 unaffected). Capped groups listed in <outdir>/CAPPED_GROUPS_PRELIMINARY.txt. Already-finished heavy groups
      (DY1J, TT2L2Nu, W 2J 40-400) stay uncapped. mem-per-worker 10 GB from now on; retry passes chunksize 7500.
- [ ] H9. Final processing: rerun the capped groups uncapped (unset LIMIT_FILES_*; move capped outputs aside first).
- [x] H10. Geddes cooling outage (RCAC 7961) killed the campaign 2026-12-11 13:53 CST (g01 DY2J at 99% lost). Gateway listing
      returned 502 until 12-14, but cluster creation worked: resumed directly 12-14 09:19 CST. Main g08 saved 10:22, g01 11:06,
      stitch W1J 12:04, W2J incl 14:00 CST. CAMPAIGN COMPLETE: 19/19 main groups (+11 per-dataset outputs), 2/2 stitch, 0 FNAL
      open errors. Capped (preliminary only, 22 files): main g01, g02, g08; stitch g01 (W 2J incl). Next: post_2023preBPix.sh main.
- [x] G6a. 2026-12-14 14:21 CST: inverted-lepton (application) region campaign LAUNCHED.
      config_invertlepton_2023_preBPix.py (+ _stitch): blinded main config minus the blinding, workflow_semilep_invertlepton_2023.py
      (workflow_invertlepton_2023.py = workflow_evaluate_2023 with the workflow_invertlepton_2024 loose-not-tight lepton block,
      + 2022 tagger SFs + DeepMET variation fix), weights = main nominal x muon_/electron_inverttight_to_fake (our 2023 FR,
      fakelepton_weights_noiso_3j_2023.yaml), variations = fake weights only (kin, contamination), no shape variations.
      params: object_preselection_run3_invertlepton_2023.yaml (mu looseId / e cutBased_Veto SF keys, msd = main), params_2023_invertlepton.yaml.
      Smoke (1 chunk Muon0/EGamma0/TT): OK; mean FR/(1-FR) per CR event mu ~1.5, e ~1.1.
      Stages (run_planned.sh): invert (data + light MC, uncapped, 12 groups incl. c01_g20 = 12 small samples),
      invert_capped (8 heavy MC groups, LIMIT_FILES_INVERT_CAPPED=22), invert_stitch (22). Out: output_invertlepton{,_stitch}_2023_preBPix/.
- [ ] G6b. compute_nonprompt_subtractMC.py (data - prompt MC in the inverted region) with nonprompt_subtraction_factors_2023.yaml -> nonp template; add to CR plots.
- [x] G6b. 2026-12-14 ~16:20 CST: inverted campaign COMPLETE (20 main + 2 stitch groups, 0 FNAL errors; data uncapped, heavy MC + stitch capped 22).
      Template nonprompt_2023_preBPix/nonp_2023_preBPix.coffea (pipeline_2023preBPix/build_nonprompt_2023.py: data +1, MC -1,
      nominal + 8 fake variations; grouped-file equivalent of compute_nonprompt_subtractMC.py). Merged into the main output with
      merge_with_nonprompt.py (MC hists on the union of variations, missing = nominal) -> nonprompt_2023_preBPix/output_all_withnonp.coffea.
      data/(MC+nonp): WCR res mu 1.195, res e 1.151, boo mu 1.086, boo e 1.146; TTCR 1.003 / 1.015 / 0.991 / 0.945.
      Contamination variation +-4-10%; kin variation <1% (2023 FR maps for recoil 30/35/40 nearly identical).
      Plots: plots_semilep_2023_preBPix_CR_withnonp/ (CR only). Remaining W CR excess ~10-20%: no WW/WZ/ZZ diboson yet + W+jets k-factor.
- [ ] H11. 2026-12-14 16:19 CST, user: "relaunch processing with increased statistics, especially in the nonprompt MC".
      Capped-22 outputs moved to <outdir>/capped22_20261214_*/ (inverted g01-g08 + inverted stitch g01; main g01, g02, g08 + stitch g01).
      Rerun: inverted heavy MC + inverted stitch UNCAPPED; main g01/g02/g08 + stitch W2J at 44 files (~2x). Driver
      run_planned.sh "invert_capped invert_stitch main stitch" (LIMIT_FILES_MAIN/STITCH=44). Afterwards: rerun post_2023preBPix.sh main,
      build_nonprompt_2023.py, merge_with_nonprompt.py, CR plots.
      H11 progress: inverted heavy MC + stitch UNCAPPED done 18:03 CST (0 failures); template rebuilt (old in nonprompt_2023_preBPix/capped22/):
      WCR yields within -4..+2% of the 22-file version, stat unc 6.1->5.1% (res mu), 2.5->2.1% (res e) -- limited by inverted DATA stats.
      Main g01/g02/g08 + stitch at 44 files running; chain_post_after_morestats.sh then runs post + nonprompt merge + labelled CR plots.
- [x] H11 DONE 2026-12-15 00:47 CST (8 GB workers, ~75 placed): main g08 (all 27 files), g02/g01 (44 files), stitch W2J (44); 0 failures.
      Post chain done 01:34 CST: output_all.coffea (33 files merged), yields_main_2023_preBPix.txt, plots_semilep_2023_preBPix_CR/ and
      plots_semilep_2023_preBPix_CR_withnonp/ (1264 png each, channel + year labels). data/(MC+nonp): WCR res mu 1.199, res e 1.154,
      boo mu 1.076, boo e 1.175; TTCR 1.008 / 1.014 / 0.964 / 0.953. Main DY2J, TTsemi, stitch W2J still capped at 44 files (final: uncapped).

## I. v2 (Jin's 2026-12-15 update), preBPix only
- [x] I1. Fetched (pipeline_2023preBPix/fetch_jinw_v2.sh fetch) into jinw_v2_20261215/; diffed vs current usage (BDTs bdt_24lumi_woforwardqvg 9-fold,
      no WW-vs-WZ; 2024 QvG/WvsQCD(pT,|eta| factorized)/tau21 SFs via tagger_sfs_2024.py; no replace_met (DeepMETResolutionTune untouched,
      METDef = DeepMETResolutionTuneCorr -> the v1 DeepMET compounding bug cannot occur); PDF eigen only on 1D BDT hists, JES/JER only on them).
- [x] I2. Installed (no local file overwritten): tagger_sfs_2024.py, params/{classifiers_2023_v2.yaml, qvgsf_2024.json, qvgsf_2024_diag.npz,
      fj_WvsQCD_SF_tau21cut_factorized_2024.json, fj_tau21_SF_2024.json}, bdt_24lumi_woforwardqvg/, deepmet_corrections_v2.py (Jin's v2 module;
      local deepmet_corrections.py kept: the v1 workflows need recoil_corrected_deepmet), workflow_evaluate_2023_preBPix_v2.py (Jin's, DeepMET import renamed).
      Configs: config_semilep_evaluateMC_2023_preBPix_v2_blinded.py (+_stitch), config_invertlepton_2023_preBPix_v2.py (+_stitch),
      workflow_invertlepton_2023_preBPix_v2.py. FR / DeepMET corrections / datasets as v1 (user).
- [x] I3. Proxy renewed 2026-12-15 (user, into /tmp) -> copied to /work/users/vsloken-fnal/x509up_u2070155 (7 days); old one kept as .old_20261209.
- [x] I4. Smoke (1 chunk Muon0 + TT, local futures): inverted v2 OK (BDT 1D filled, fake variations, QvG SF +5.4% in TTCR); main v2: see I5.
- [ ] I5. Campaign launched 13:34 CST: run_planned.sh "invert_v2 invert_v2_stitch main_v2 main_v2_capped stitch_v2"; inverted all uncapped,
      main heavy MC (g01-g07, >44 files) + stitch W2J capped 44 (preliminary). Outputs output_{semilep,invertlepton}_v2{,_stitch}_2023_preBPix/.
- [x] I4b. Main v2 smoke OK (TT 28.9 min full variations; BDT hists carry JES/JER + 100 PDF eigenvectors, others weights + lepton scale only;
      AK4 JES Absolute up on TTCR BDT = 1.036 x nominal -> no compounding).

## J. 2023 postBPix framework (user 2026-12-15: build + LOCAL smoke tests only, no campaign)
- [x] J1. pipeline_2023preBPix/make_v2_configs.py 2023_postBPix -> workflow_evaluate_2023_postBPix_v2.py, workflow_invertlepton_2023_postBPix_v2.py,
      config_semilep_evaluateMC_2023_postBPix_v2_blinded.py (+_stitch), config_invertlepton_2023_postBPix_v2.py (+_stitch). Generator reproduces the
      hand-made preBPix v2 files exactly (comments aside). Datasets: 39 postBPix entries already in the skimmed json; params cover 2023_postBPix.
- [x] J2. FR: params/fakelepton_weights_noiso_3j_2023.yaml gets a "2023_postBPix" block = the preBPix FR (user: same FR; approximation).
- [ ] J3. MISSING locally (period-specific, on Jin's AFS): output_METcorr_2023_postBPix/deepmet_xy/deepmet_xy_corrections_2023_postBPix.json,
      output_METcorr_recoil_2023_postBPix/deepmet_recoil_v2/deepmet_recoil_nominal_2023_postBPix.json, params/btag_eff_2023_postBPix.json.
      -> bash pipeline_2023preBPix/fetch_jinw_postbpix_inputs.sh fetch  (configs refuse to build without the DeepMET maps).
- [ ] J4. Local smoke (after J3): smoke_v2_postbpix_inside.sh <config> <outdir> (1 chunk Muon0 + TT).
- [x] J3 done 2026-12-15 (user fetched): postBPix DeepMET xy + recoil maps and params/btag_eff_2023_postBPix.json present.
- [x] J4 done 16:52 CST: local smoke (1 chunk Muon0 era D + TT): main v2 blinded OK (TT 29.2 min full variations; 327 BDT variations incl.
      b-tag SF; AK4 JES Absolute up on TTCR BDT 1.020 x nominal), inverted v2 OK (TT 1.1 min, Muon0 0.8 min). No campaign launched (user).
      Outputs smoke_v2_{main,invert}_2023_postBPix/. Caveat: postBPix FR = preBPix FR.
- [x] I6. preBPix v2 nonprompt template built from the inverted v2 outputs: nonprompt_v2_2023_preBPix/nonp_v2_2023_preBPix.coffea.
- [x] I5 DONE 2026-12-16 07:56 CST (all groups; g12 needed 1 retry; 0 FNAL errors). I7. post_v2_2023preBPix.sh done 15:34 CST:
      output_semilep_v2_2023_preBPix/output_all.coffea (22 files), yields_main_v2_2023_preBPix.txt, nonprompt_v2_2023_preBPix/output_all_withnonp.coffea,
      plots_semilep_v2_2023_preBPix_CR{,_withnonp}/ (1240 png each). data/(MC+nonp) v2: WCR 1.206/1.156/1.054/1.143, TTCR 1.012/1.014/0.961/0.948
      (res mu/res e/boo mu/boo e) -- within 1% of v1 in resolved, boosted W CR 2-3% better (2024 WvsQCD/tau21 SFs).
      v2 BDT (resolved mu WCR): data/pred flat ~1.2 across the score, no shape trend.
- [x] J5. 2026-12-16: postBPix FR MEASURED: config_nonprompt_2023_postBPix.py (YEAR/era D; unskimmed, global redirector -- XCache missed postBPix MC
      after the outage), run_nonprompt_2023postBPix.sh (data full, prompt MC NONPROMPT_MC_MAX_FILES=30). 24/24 at 21:52 CST (Muon0/1 needed 3 attempts).
      FR chain -> fr_2023_postBPix/ (fakerate, lepton_weights{,_contamination_up,_down}). vs preBPix: muon median ratio ~1.00, electron ~1.08.
      params/fakelepton_weights_noiso_3j_2023.yaml "2023_postBPix" block now points to fr_2023_postBPix (was the preBPix FR).
- [ ] J6. postBPix W/Z DeepMET check (chain_wzcheck_postbpix.sh, started 21:53 CST): corrPost (postBPix maps) + corrPre (preBPix maps) on postBPix
      era D, unskimmed, leading bkgs (W 0/1/2J, DY, TT), MC 50 files; W/Z CR plots + overlay of uncorrected/postBPix-corr/preBPix-corr.
- [x] J6 stopped 2026-12-17 ~11:00 CST (user: seen enough). corrPost complete (plots_W_Z_check_2023_postBPix_corrPost/), corrPre partial (8/13, unmerged).

## K. 2023 preBPix QCD validation region + generic W/Z validation (user 2026-12-17)
- [x] K1. VR = analysis preselection with mT cut removed, corrected DeepMET < 30, >=4 jets OR (>=2 jets + boosted W candidate); nonprompt as usual
      (tight data vs prompt MC + inverted loose-not-tight x 2023 FR/(1-FR), prompt-MC subtraction), v2 setup. vr_cuts_2023.py (qcd_vr_presel,
      categories qcd_vr_{incl,resolved,boosted}_{mu,e}); config_QCD_VR_2023_preBPix_v2.py (+_stitch), config_QCD_VR_invertlepton_2023_preBPix_v2.py
      (+_stitch); no shape variations, uncapped, skimmed (as the application region). Smoke OK.
- [x] K2. config_W_Z_check_2023_preBPix.py: generic preBPix W/Z validation (unskimmed, leading bkgs, MC 50 files, data full, all corrections,
      preBPix DeepMET maps + uncorrected).
- [ ] K3. chain_vr_wz_prebpix.sh launched ~11:25 CST: VR (4 stages) -> QCD_VR_2023_preBPix/ (merge, nonp template, withnonp) ->
      plots_QCD_VR_2023_preBPix_withnonp/; then W/Z -> output_W_Z_check_2023_preBPix/ -> plots_W_Z_check_2023_preBPix/.
- [x] K3 change 2026-12-17 12:30 CST (user): preBPix W/Z validation DROPPED (chain_vr_wz_prebpix.sh shell killed, its VR driver left running).
## L. Full-variation CR rerun (user 2026-12-17): preBPix first (priority), then postBPix
- [x] L1. config_semilep_evaluateMC_2023_{pre,post}BPix_v2_blinded_fullvar.py (+_stitch): v2 blinded config with ALL variations on every histogram
      (JES regrouped/JER/AK8 + lepton scale/smearing + all weights); only the 100 PDF eigenvectors stay BDT-only. Variation lists per era
      (pipeline_2023preBPix/fullvar_variation_list_<year>.txt, from the v2 smoke outputs; postBPix JES names carry _2023BPix). Uncapped.
- [x] L2. Driver: run_planned.sh is PLAN_YEAR-aware; stages main_v2_full/stitch_v2_full (preBPix), main_v2_full_post/stitch_v2_full_post,
      invert_v2_post/invert_v2_post_stitch (postBPix).
- [ ] L3. chain_vr_post_fullvar.sh (launched ~12:45 CST): VR post+plots -> preBPix fullvar (gated on smoke_v2full) -> post (merge, yields,
      v2 nonprompt, plots_semilep_v2full_2023_preBPix_CR{,_withnonp}) -> postBPix inverted + fullvar -> post (plots_semilep_v2full_2023_postBPix_CR{,_withnonp}).
- [x] K3 VR DONE 2026-12-17 15:16 CST: QCD_VR_2023_preBPix/{output_all_tight, nonp_vr_2023_preBPix, output_all_withnonp}.coffea,
      plots_QCD_VR_2023_preBPix_withnonp/ (930 png, 6 cats), yields pipeline_2023preBPix/qcd_vr_2023_preBPix_yields.txt.
      data/(MC+NP): incl mu 1.088, incl e 1.083, resolved mu 1.094, resolved e 1.085, boosted mu 0.967, boosted e 1.036.
      NP fraction 27% (mu) / 42% (e) resolved. Ratio rises with mT (e resolved: ~1.03 at low mT -> ~1.2 at 120+ GeV).
