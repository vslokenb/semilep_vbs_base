# Build the PocketCoffea dataset definitions for 2023 (NanoAODv12):
# MC from Run3Summer23NanoAODv12 (2023_preBPix) + Run3Summer23BPixNanoAODv12 (2023_postBPix),
# data 22Sep2023 Run2023C (preBPix) / Run2023D (postBPix). Signal and QCD-VV not included.
import json, subprocess, sys
OUT_DIR = sys.argv[1]
T = "_TuneCP5_13p6TeV_amcatnloFXFX-pythia8"

# tW: 2023 has the decay-split samples instead of DR_AtLeastOneLepton.
# sigma(tW, per charge) from the 2022 value: 24.2 pb = sigma x (1 - BR_had^2), BR_had = 0.6741
BR_HAD = 0.6741
S_TW = 24.2 / (1 - BR_HAD**2)
XS_TW_2L2NU = round(S_TW * (1 - BR_HAD)**2, 4)
XS_TW_LNU2Q = round(S_TW * 2 * BR_HAD * (1 - BR_HAD), 4)
# DY PTLL-X (jet-inclusive, open-ended): sum of the 2022 1J+2J PTLL bins above X
# (0-jet events have LHE pT(ll)=0); cross-checked with the LHE pT(ll) spectrum
# of the 2023 inclusive DYto2L-2Jets_MLL-50 sample.
DY_PTLL_2022 = {"40to100": (43.2867, 15.657), "100to200": (41.832, 47.597), "200to400": (3.1148, 6.5934),
                "400to600": (0.10701, 0.38286), "600": (0.01282, 0.064645)}
def dy_above(bins): return round(sum(sum(DY_PTLL_2022[b]) for b in bins), 6)
XS_DY_PTLL_FROM_2022_BINS = {"100": dy_above(["100to200", "200to400", "400to600", "600"]),
                             "200": dy_above(["200to400", "400to600", "600"]),
                             "400": dy_above(["400to600", "600"]),
                             "600": dy_above(["600"])}
# USED: measured from the 2023 inclusive DYto2L-2Jets_MLL-50 sample (preBPix, 26.2M events):
# sigma(PTLL>X) = 6244.8 pb x genWeight-weighted fraction of events with LHE_Vpt > X.
# This is consistent with the normalisation of the inclusive and 0J/1J/2J samples
# (0J+1J+2J = 6244.8 pb), so the PTLL samples stitch without a step. The 2022-bin sums
# above are 3-10% lower (99.70 / 10.28 / 0.567 / 0.0775 pb).
#   >100: 102.75 +- 0.31, >200: 10.731 +- 0.098, >400: 0.6275 +- 0.023, >600: 0.0827 +- 0.0083 (stat.)
XS_DY_PTLL = {"100": 102.75, "200": 10.731, "400": 0.62753, "600": 0.082692}

MC = {  # sample -> xsec [pb]  (2022 values unless noted)
    f"DYto2L-2Jets_MLL-10to50{T}": 19317.5,
    f"DYto2L-2Jets_MLL-50{T}": 6244.8,
    f"DYto2L-2Jets_MLL-50_0J{T}": 4953.11,
    f"DYto2L-2Jets_MLL-50_1J{T}": 936.65,
    f"DYto2L-2Jets_MLL-50_2J{T}": 355.043,
    # DY PTLL-100/200/400/600 (2023-only, jet-inclusive) not used: DY is a small
    # background, inclusive + 0J/1J/2J are enough (XS_DY_PTLL kept above for reference).
    f"WtoLNu-2Jets{T}": 62552.7,
    f"WtoLNu-2Jets_0J{T}": 50681.31,
    f"WtoLNu-2Jets_1J{T}": 8661.087,
    f"WtoLNu-2Jets_2J{T}": 3210.3,
    f"WtoLNu-2Jets_PTLNu-40to100_1J{T}": 4023.7835,
    f"WtoLNu-2Jets_PTLNu-100to200_1J{T}": 334.6639,
    f"WtoLNu-2Jets_PTLNu-200to400_1J{T}": 21.149,
    f"WtoLNu-2Jets_PTLNu-400to600_1J{T}": 0.798485,
    f"WtoLNu-2Jets_PTLNu-600_1J{T}": 0.09571,
    f"WtoLNu-2Jets_PTLNu-40to100_2J{T}": 1452.4522,
    f"WtoLNu-2Jets_PTLNu-100to200_2J{T}": 383.47284,
    f"WtoLNu-2Jets_PTLNu-200to400_2J{T}": 49.7815,
    f"WtoLNu-2Jets_PTLNu-400to600_2J{T}": 2.8349,
    f"WtoLNu-2Jets_PTLNu-600_2J{T}": 0.47818,
    "TTtoLNu2Q_TuneCP5_13p6TeV_powheg-pythia8": 403.2549,
    "TTto2L2Nu_TuneCP5_13p6TeV_powheg-pythia8": 96.9,
    "TbarBQ_t-channel_4FS_TuneCP5_13p6TeV_powheg-madspin-pythia8": 87.2,
    "TBbarQ_t-channel_4FS_TuneCP5_13p6TeV_powheg-madspin-pythia8": 145.0,
    "TBbartoLplusNuBbar-s-channel-4FS_TuneCP5_13p6TeV_amcatnlo-pythia8": 2.278,
    "TbarBtoLminusNuB-s-channel-4FS_TuneCP5_13p6TeV_amcatnlo-pythia8": 1.43,
    "TWminusto2L2Nu_TuneCP5_13p6TeV_powheg-pythia8": XS_TW_2L2NU,
    "TbarWplusto2L2Nu_TuneCP5_13p6TeV_powheg-pythia8": XS_TW_2L2NU,
    "TWminustoLNu2Q_TuneCP5_13p6TeV_powheg-pythia8": XS_TW_LNU2Q,
    "TbarWplustoLNu2Q_TuneCP5_13p6TeV_powheg-pythia8": XS_TW_LNU2Q,
    # WW/WZ/ZZ (pythia8) not used: they overlap with the QCD-VV background samples.
    "WWZ_4F_TuneCP5_13p6TeV_amcatnlo-pythia8": 0.1851,
    "WWW_4F_TuneCP5_13p6TeV_amcatnlo-madspin-pythia8": 0.2328,
    "WZZ_TuneCP5_13p6TeV_amcatnlo-pythia8": 0.06206,
    "ZZZ_TuneCP5_13p6TeV_amcatnlo-pythia8": 0.01591,
    f"WGtoLNuG-1Jets{T}": 671.5,
    "VBFtoLNu_TuneCP5_13p6TeV_madgraph-pythia8": 41.02,
}
CAMPAIGNS = {"2023_preBPix": "Run3Summer23NanoAODv12", "2023_postBPix": "Run3Summer23BPixNanoAODv12"}

def das(query):
    out = subprocess.run(["dasgoclient", f"-query={query}"], capture_output=True, text=True, timeout=300)
    if out.returncode:
        raise RuntimeError(out.stderr)
    return sorted(l for l in out.stdout.split() if l.startswith("/"))

problems = []
mc_defs = {}
for sample, xsec in MC.items():
    files = []
    for year, camp in CAMPAIGNS.items():
        names = [d for d in das(f"dataset=/{sample}/{camp}-*/NANOAODSIM") if "JMENano" not in d]
        if not names:
            problems.append(f"{sample}: no {camp} dataset")
            continue
        files.append({"das_names": names, "metadata": {"year": year, "isMC": True, "xsec": xsec}})
    mc_defs[sample] = {"sample": sample, "json_output": f"datasets/{sample}_2023.json", "files": files}

ERAS = {"C": ("2023_preBPix", ["v1", "v2", "v3", "v4"]), "D": ("2023_postBPix", ["v1", "v2"])}
data_defs = {}
for pd in ["Muon0", "Muon1", "EGamma0", "EGamma1"]:
    files = []
    for era, (year, versions) in ERAS.items():
        names = []
        for v in versions:
            found = das(f"dataset=/{pd}/Run2023{era}-22Sep2023_{v}-*/NANOAOD")
            if len(found) != 1:
                problems.append(f"{pd} {era} {v}: {found}")
            names += found
        files.append({"das_names": names,
                      "metadata": {"year": year, "isMC": False, "primaryDataset": pd, "era": era}})
    data_defs[pd] = {"sample": pd, "json_output": f"datasets/{pd}_2023.json", "files": files}

json.dump(mc_defs, open(f"{OUT_DIR}/datasets_definitions_2023_bkg.json", "w"), indent=2)
json.dump(data_defs, open(f"{OUT_DIR}/datasets_definitions_2023_data.json", "w"), indent=2)
print(f"MC samples: {len(mc_defs)}, data PDs: {len(data_defs)}")
print(f"tW 2L2Nu {XS_TW_2L2NU} pb, LNu2Q {XS_TW_LNU2Q} pb (per charge); DY PTLL {XS_DY_PTLL}")
print("PROBLEMS:" if problems else "no problems", *problems, sep="\n  ")
