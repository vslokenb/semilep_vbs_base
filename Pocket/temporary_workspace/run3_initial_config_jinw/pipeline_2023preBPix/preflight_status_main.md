# Preflight 2023_preBPix stage=main  (2026-12-16 12:06)

| level | check | status | detail |
|---|---|---|---|
| BLOCKER | VOMS proxy on /work (worker-visible) | PASS | 151.2 h left (/work/users/vsloken-fnal/x509up_u2070155) |
| BLOCKER | PocketCoffea fork has get_jersmear_SFunc (2023 JER SF format) | PASS | /work/users/vsloken-fnal/latest_poco/PocketCoffea/pocket_coffea |
| BLOCKER | PocketCoffea fork: weights_run3.SF_ele_trigger importable | PASS |  |
| BLOCKER | PocketCoffea fork: get_JetVetoMap | PASS |  |
| BLOCKER | params/object_preselection_run3.yaml | PASS |  |
| BLOCKER | params/triggers.yaml | PASS |  |
| BLOCKER | params/plotting.yaml | PASS |  |
| BLOCKER | params/jets_calibration.yaml | PASS |  |
| BLOCKER | params/jets_calibration_fullvar.yaml | PASS |  |
| BLOCKER | params/classifiers_2023.yaml | PASS |  |
| BLOCKER | params/params_2023.yaml | PASS |  |
| BLOCKER | triggers.yaml has 2023_preBPix Muon/EGamma block (IsoMu24, Ele30_WPTight_Gsf) | PASS |  |
| BLOCKER | EGM electronHlt.json.gz (2025-12-15) has Electron-HLT-SF | PASS | /cvmfs/cms-griddata.cern.ch/cat/metadata/EGM/Run3-23CSep23-Summer23-NanoAODv12/2025-12-15/electronHlt.json.gz |
| BLOCKER | EGM electron.json.gz (ID/reco) | PASS | /cvmfs/cms-griddata.cern.ch/cat/metadata/EGM/Run3-23CSep23-Summer23-NanoAODv12/2025-12-15/electron.json.gz |
| BLOCKER | MUO muon_Z.json.gz has TightID / TightPFIso / IsoMu24 SFs | PASS | /cvmfs/cms-griddata.cern.ch/cat/metadata/MUO/Run3-23CSep23-Summer23-NanoAODv12/2026-06-18/muon_Z.json.gz |
| BLOCKER | DeepMET xy correction json (step 1 output) | PASS | output_METcorr_2023_preBPix/deepmet_xy/deepmet_xy_corrections_2023_preBPix.json |
| BLOCKER | DeepMET recoil map json, RECOIL_MAP=nominal (step 2 output) | PASS | output_METcorr_recoil_2023_preBPix/deepmet_recoil_v2/deepmet_recoil_nominal_2023_preBPix.json |
| BLOCKER | datasets/skimmed_dataset_definition_hadd_2023.json | PASS | /work/users/vsloken-fnal/semilep_vbs_base/Pocket/temporary_workspace/datasets/skimmed_2023.json |
| BLOCKER | data streams Muon0/1, EGamma0/1 era C present | PASS |  |
| INFO | dataset json normalisation mode | info | 0/78 entries carry sum_genweights (0 = per-chunk sum(skimRescaleGenWeight*genWeight): --limit-files is safe; >0 = full pre-skim total: every file must be processed) |
| WARN | private EWK VV signal + QCD-VV samples (PRIVATE_VV_READY) | FAIL | PRIVATE_VV_READY = False -> background-only run; no signal histograms |
| WARN | b-tag MC efficiency map params/btag_eff_2023_preBPix.json (else b-tag SF silently OFF) | PASS | present |
| BLOCKER | BTV btagging.json.gz (2025-08-20) particleNet_comb/light | PASS | /cvmfs/cms-griddata.cern.ch/cat/metadata/BTV/Run3-23CSep23-Summer23-NanoAODv12/2025-08-20/btagging.json.gz |
| BLOCKER | BTV 2024 btagging.json.gz (module-level path in btag_fixedwp_2024.py) | PASS | /cvmfs/cms-griddata.cern.ch/cat/metadata/BTV/Run3-24CDEReprocessingFGHIPrompt-Summer24-NanoAODv15/2026-10-20/btagging.json.gz |
| BLOCKER | tagger SF: QvG SF (2022 postEE) | PASS | run3_QvGSF/qvgsf_2022_postEE_dj.json |
| BLOCKER | tagger SF: QvG SF systematics (diag.npz) | PASS | run3_QvGSF/qvgsf_2022_postEE_dj_diag.npz |
| BLOCKER | tagger SF: fat-jet WvsQCD SF (2022) | PASS | run3_initial_config_jinw/output_boosted_control/fj_WvsQCD_SF_tau21cut.json |
| BLOCKER | tagger SF: fat-jet tau21 SF (2022) | PASS | run3_initial_config_jinw/output_boosted_control/fj_tau21_SF.json |
| BLOCKER | BDT models in classifiers_2023.yaml (38 files) | PASS | all present |

**0 blocker(s) failing, 1 warning(s).**
