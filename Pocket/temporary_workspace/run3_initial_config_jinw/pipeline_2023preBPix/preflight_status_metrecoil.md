# Preflight 2023_preBPix stage=metrecoil  (2026-12-09 21:36)

| level | check | status | detail |
|---|---|---|---|
| BLOCKER | VOMS proxy on /work (worker-visible) | PASS | 146.2 h left (/work/users/vsloken-fnal/x509up_u2070155) |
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
| BLOCKER | unskimmed per-sample jsons datasets/<sample>_2023.json for DeepMET steps (20 samples) | FAIL | missing 20: DYto2L-2Jets_MLL-10to50, DYto2L-2Jets_MLL-50, EGamma0, EGamma1, Muon0, Muon1 ... |
| BLOCKER | DeepMET xy json (needed by the recoil step) | FAIL | output_METcorr_2023_preBPix/deepmet_xy/deepmet_xy_corrections_2023_preBPix.json |

**2 blocker(s) failing, 0 warning(s).**
