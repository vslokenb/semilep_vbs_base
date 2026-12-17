#!/usr/bin/env python3
"""Preflight for config_semilep_evaluateMC_2023_preBPix.py (Jin's 2023 preBPix analysis config).

Checks every external input the config / workflow / weight classes load, and prints a
PASS/FAIL table. Writes the same table to pipeline_2023preBPix/preflight_status.md.
Exit code 0 only if every BLOCKER passes.

Run on the host (no container needed):
    /work/users/vsloken-fnal/envs/my-env/bin/python pipeline_2023preBPix/preflight.py [--stage main|metxy|metrecoil]

Stages: metxy / metrecoil only check the inputs of the DeepMET derivation steps;
main (default) checks everything the analysis config needs.
"""
import argparse, glob, gzip, json, os, re, subprocess, sys, datetime

HERE = os.path.dirname(os.path.abspath(__file__))
J = os.path.dirname(HERE)                         # run3_initial_config_jinw (= localdir of the config)
WS = os.path.dirname(J)                           # temporary_workspace
YEAR = "2023_preBPix"
POCO = "/work/users/vsloken-fnal/latest_poco/PocketCoffea/pocket_coffea"
PROXY = "/work/users/vsloken-fnal/x509up_u2070155"
CVMFS = "/cvmfs/cms-griddata.cern.ch/cat/metadata"

rows = []   # (level, item, ok, detail)


def check(level, item, ok, detail=""):
    rows.append((level, item, bool(ok), detail))


def exists(p):
    return os.path.exists(p)


def corr_names(path):
    try:
        import correctionlib
        return set(correctionlib.CorrectionSet.from_file(path).keys())
    except Exception as e:  # noqa: BLE001
        return {f"<unreadable: {e}>"}


# ---------------------------------------------------------------- inputs
def check_common():
    # proxy
    try:
        tl = int(subprocess.run(["voms-proxy-info", "-file", PROXY, "-timeleft"],
                                capture_output=True, text=True, timeout=30).stdout.strip() or 0)
    except Exception:  # noqa: BLE001
        tl = 0
    check("BLOCKER", "VOMS proxy on /work (worker-visible)", tl > 12 * 3600, f"{tl/3600:.1f} h left ({PROXY})")
    # PocketCoffea fork features Jin's config needs
    jets = open(f"{POCO}/lib/jets.py").read()
    check("BLOCKER", "PocketCoffea fork has get_jersmear_SFunc (2023 JER SF format)", "def get_jersmear_SFunc" in jets, POCO)
    check("BLOCKER", "PocketCoffea fork: weights_run3.SF_ele_trigger importable",
          "SF_ele_trigger" in open(f"{POCO}/lib/weights/common/weights_run3.py").read())
    check("BLOCKER", "PocketCoffea fork: get_JetVetoMap", "def get_JetVetoMap" in open(f"{POCO}/lib/cut_functions.py").read())
    # params files loaded by merge_parameters_from_files
    for y in ["object_preselection_run3.yaml", "triggers.yaml", "plotting.yaml", "jets_calibration.yaml",
              "jets_calibration_fullvar.yaml", "classifiers_2023.yaml", "params_2023.yaml"]:
        check("BLOCKER", f"params/{y}", exists(f"{J}/params/{y}"))
    trig = open(f"{J}/params/triggers.yaml").read()
    check("BLOCKER", "triggers.yaml has 2023_preBPix Muon/EGamma block (IsoMu24, Ele30_WPTight_Gsf)",
          re.search(r'"2023_preBPix":\s*\n(\s+\w+:\s*\n\s+- \S+\s*\n)*?\s+Muon:\s*\n\s+- IsoMu24', trig) and "Ele30_WPTight_Gsf" in trig)
    # CVMFS SFs actually used (lepton SFs; electron HLT path overridden in params_2023.yaml)
    hlt = f"{CVMFS}/EGM/Run3-23CSep23-Summer23-NanoAODv12/2025-12-15/electronHlt.json.gz"
    check("BLOCKER", "EGM electronHlt.json.gz (2025-12-15) has Electron-HLT-SF", "Electron-HLT-SF" in corr_names(hlt), hlt)
    eid = f"{CVMFS}/EGM/Run3-23CSep23-Summer23-NanoAODv12/2025-12-15/electron.json.gz"
    check("BLOCKER", "EGM electron.json.gz (ID/reco)", "Electron-ID-SF" in corr_names(eid), eid)
    muo = f"{CVMFS}/MUO/Run3-23CSep23-Summer23-NanoAODv12/2026-06-18/muon_Z.json.gz"
    need = {"NUM_TightID_DEN_TrackerMuons", "NUM_TightPFIso_DEN_TightID", "NUM_IsoMu24_DEN_CutBasedIdTight_and_PFIsoTight"}
    check("BLOCKER", "MUO muon_Z.json.gz has TightID / TightPFIso / IsoMu24 SFs", need <= corr_names(muo), muo)


def check_metcorr_inputs():
    # config_METcorr_2023_common.py / _recoil_: UNSKIMMED per-sample jsons datasets/<sample>_2023.json
    src = open(f"{J}/config_METcorr_2023_common.py").read()
    tail = "_TuneCP5_13p6TeV_amcatnloFXFX-pythia8"
    blk = src[src.index("DY_SAMPLES ="):src.index("SAMPLES = DY_SAMPLES")]
    blk = blk.replace("{TAIL}", tail).replace("f\"", "\"")
    samples = sorted(set(re.findall(r'"([A-Za-z0-9_.\-]+)"', blk)))
    miss = [s for s in samples if not exists(f"{J}/datasets/{s}_2023.json")]
    check("BLOCKER", f"unskimmed per-sample jsons datasets/<sample>_2023.json for DeepMET steps ({len(samples)} samples)",
          not miss, f"missing {len(miss)}: {', '.join(m.split('_TuneCP5')[0] for m in miss[:6])}{' ...' if len(miss) > 6 else ''}")


def check_main():
    dm_xy = f"{J}/output_METcorr_{YEAR}/deepmet_xy/deepmet_xy_corrections_{YEAR}.json"
    dm_rc = f"{J}/output_METcorr_recoil_{YEAR}/deepmet_recoil_v2/deepmet_recoil_nominal_{YEAR}.json"
    check("BLOCKER", "DeepMET xy correction json (step 1 output)", exists(dm_xy), os.path.relpath(dm_xy, J))
    check("BLOCKER", "DeepMET recoil map json, RECOIL_MAP=nominal (step 2 output)", exists(dm_rc), os.path.relpath(dm_rc, J))

    # dataset json
    dj = f"{J}/datasets/skimmed_dataset_definition_hadd_2023.json"
    ok = exists(dj)
    detail = os.path.realpath(dj) if ok else "missing"
    check("BLOCKER", "datasets/skimmed_dataset_definition_hadd_2023.json", ok, detail)
    if ok:
        d = json.load(open(dj))
        src = open(f"{J}/config_semilep_evaluateMC_2023_preBPix_blinded.py").read()
        have = {v["metadata"]["sample"] for v in d.values() if v["metadata"].get("year") == YEAR}
        data_c = {v["metadata"]["sample"] for v in d.values()
                  if v["metadata"].get("year") == YEAR and v["metadata"].get("era") == "C"}
        check("BLOCKER", "data streams Muon0/1, EGamma0/1 era C present", {"Muon0", "Muon1", "EGamma0", "EGamma1"} <= data_c)
        has_sumgw = sum("sum_genweights" in v["metadata"] for v in d.values())
        check("INFO", "dataset json normalisation mode",
              True, f"{has_sumgw}/{len(d)} entries carry sum_genweights "
              "(0 = per-chunk sum(skimRescaleGenWeight*genWeight): --limit-files is safe; "
              ">0 = full pre-skim total: every file must be processed)")
        # private VV signal
        check("WARN", "private EWK VV signal + QCD-VV samples (PRIVATE_VV_READY)",
              "PRIVATE_VV_READY = True" in src,
              "PRIVATE_VV_READY = False -> background-only run; no signal histograms")

    # b-tag
    eff = f"{J}/params/btag_eff_{YEAR}.json"
    check("WARN", "b-tag MC efficiency map params/btag_eff_2023_preBPix.json (else b-tag SF silently OFF)",
          f"btag_eff_{YEAR}" in corr_names(eff) if exists(eff) else False,
          "present" if exists(eff) else "missing: run config_btag_eff_2023_preBPix(+_stitch) + derive_btag_eff_2024.py")
    btv = f"{CVMFS}/BTV/Run3-23CSep23-Summer23-NanoAODv12/2025-08-20/btagging.json.gz"
    check("BLOCKER", "BTV btagging.json.gz (2025-08-20) particleNet_comb/light", {"particleNet_comb", "particleNet_light"} <= corr_names(btv), btv)
    btv24 = f"{CVMFS}/BTV/Run3-24CDEReprocessingFGHIPrompt-Summer24-NanoAODv15/2026-10-20/btagging.json.gz"
    check("BLOCKER", "BTV 2024 btagging.json.gz (module-level path in btag_fixedwp_2024.py)", exists(btv24), btv24)

    # tagger SFs (tagger_sfs_2022.py, lazily opened on the workers)
    for rel, what in [("../run3_QvGSF/qvgsf_2022_postEE_dj.json", "QvG SF (2022 postEE)"),
                      ("../run3_QvGSF/qvgsf_2022_postEE_dj_diag.npz", "QvG SF systematics (diag.npz)"),
                      ("output_boosted_control/fj_WvsQCD_SF_tau21cut.json", "fat-jet WvsQCD SF (2022)"),
                      ("output_boosted_control/fj_tau21_SF.json", "fat-jet tau21 SF (2022)")]:
        p = os.path.normpath(os.path.join(J, rel))
        check("BLOCKER", f"tagger SF: {what}", exists(p), os.path.relpath(p, WS))

    # BDT models referenced by classifiers_2023.yaml
    cy = open(f"{J}/params/classifiers_2023.yaml").read()
    blk = cy[cy.index(f'"{YEAR}":'):]
    nxt = blk.find('"2023_postBPix":')
    blk = blk[:nxt] if nxt > 0 else blk
    paths = [p.replace("${config_dir:}", f"{J}/params") for p in re.findall(r"- (\S+\.json)", blk)]
    miss = [p for p in paths if not exists(p)]
    dirs = sorted({os.path.basename(os.path.dirname(p)) for p in miss})
    check("BLOCKER", f"BDT models in classifiers_2023.yaml ({len(paths)} files)", not miss,
          f"missing {len(miss)} (dirs: {', '.join(dirs)})" if miss else "all present")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["main", "metxy", "metrecoil"], default="main")
    a = ap.parse_args()
    check_common()
    if a.stage in ("metxy", "metrecoil"):
        check_metcorr_inputs()
        if a.stage == "metrecoil":
            p = f"{J}/output_METcorr_{YEAR}/deepmet_xy/deepmet_xy_corrections_{YEAR}.json"
            check("BLOCKER", "DeepMET xy json (needed by the recoil step)", exists(p), os.path.relpath(p, J))
    else:
        check_main()

    sym = {True: "PASS", False: "FAIL"}
    lines = [f"# Preflight {YEAR} stage={a.stage}  ({datetime.datetime.now():%Y-%m-%d %H:%M})", "",
             "| level | check | status | detail |", "|---|---|---|---|"]
    for lvl, item, ok, det in rows:
        st = sym[ok] if lvl != "INFO" else "info"
        lines.append(f"| {lvl} | {item} | {st} | {det} |")
    nblock = sum(1 for l, _, ok, _ in rows if l == "BLOCKER" and not ok)
    nwarn = sum(1 for l, _, ok, _ in rows if l == "WARN" and not ok)
    lines += ["", f"**{nblock} blocker(s) failing, {nwarn} warning(s).**"]
    out = "\n".join(lines)
    print(out)
    with open(os.path.join(HERE, f"preflight_status_{a.stage}.md"), "w") as f:
        f.write(out + "\n")
    sys.exit(1 if nblock else 0)


if __name__ == "__main__":
    main()
