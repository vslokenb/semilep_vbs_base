# make_dataset_definitions_2022postEE_skim.py
#
# Dataset definitions of the ORIGINAL (unskimmed) 2022 postEE background MC, input of the
# 2022 postEE re-skim (config_2022postEE_skim.py).
#
# The production jsons datasets/<sample>.json now point their 2022_postEE MC entries to the
# v1 skim (lnujj/semilep_vbs_skim_run3, mu pT > 30), so the original file lists are rebuilt
# from the DAS names stored in their metadata (same samples as the v1 skim, same xsec).
# Output: datasets_definitions_2022postEE_skim.json, then
#   pocket-coffea build-datasets --cfg datasets_definitions_2022postEE_skim.json -d -o \
#       -rs 'T[123]_(CH|DE|FR|IT|UK|ES|BE)_\w+' -ir
# which writes datasets/skiminput_2022postEE/<sample>.json (production jsons untouched).
# Data (Muon / EGamma eras E, F, G) and the private ssWW samples are taken directly from
# datasets/{Muon,EGamma}.json and datasets/ssWWunpolarized*.json.
import ast
import json
import os

localdir = os.path.dirname(os.path.abspath(__file__))
YEAR = "2022_postEE"
T = "_TuneCP5_13p6TeV_amcatnloFXFX-pythia8"

# the 45 MC samples of the v1 2022 postEE skim
SAMPLES = (
    [f"WtoLNu-2Jets{T}"] + [f"WtoLNu-2Jets_{j}J{T}" for j in (0, 1, 2)]
    + [f"WtoLNu-2Jets_PTLNu-{b}_{j}J{T}" for j in (1, 2)
       for b in ("40to100", "100to200", "200to400", "400to600", "600")]
    + [f"DYto2L-2Jets_MLL-10to50{T}", f"DYto2L-2Jets_MLL-50{T}"]
    + [f"DYto2L-2Jets_MLL-50_{j}J{T}" for j in (0, 1, 2)]
    + [f"DYto2L-2Jets_MLL-50_PTLL-{b}_{j}J{T}" for j in (1, 2)
       for b in ("40to100", "100to200", "200to400", "400to600", "600")]
    + ["TTto2L2Nu_TuneCP5_13p6TeV_powheg-pythia8", "TTtoLNu2Q_TuneCP5_13p6TeV_powheg-pythia8",
       "TbarBQ_t-channel_4FS_TuneCP5_13p6TeV_powheg-madspin-pythia8",
       "TBbarQ_t-channel_4FS_TuneCP5_13p6TeV_powheg-madspin-pythia8",
       "TBbartoLplusNuBbar-s-channel-4FS_TuneCP5_13p6TeV_amcatnlo-pythia8",
       "TbarBtoLminusNuB-s-channel-4FS_TuneCP5_13p6TeV_amcatnlo-pythia8",
       "TBbarto2Q-s-channel_TuneCP5_13p6TeV_powheg-pythia8",
       "TbarWplus_DR_AtLeastOneLepton_TuneCP5_13p6TeV_powheg-pythia8",
       "TWminus_DR_AtLeastOneLepton_TuneCP5_13p6TeV_powheg-pythia8",
       "WW_TuneCP5_13p6TeV_pythia8", "WZ_TuneCP5_13p6TeV_pythia8", "ZZ_TuneCP5_13p6TeV_pythia8",
       "ZZZ_TuneCP5_13p6TeV_amcatnlo-pythia8",
       f"WGtoLNuG-1Jets{T}",
       "ZGto2LG-1Jets_ntgc_5f_TuneCP5_13p6TeV_madgraphMLM-pythia8",
       "VBFtoLNu_TuneCP5_13p6TeV_madgraph-pythia8"]
)

if __name__ == "__main__":
    assert len(SAMPLES) == 45, len(SAMPLES)
    defs = {}
    for sample in SAMPLES:
        content = json.load(open(f"{localdir}/datasets/{sample}.json"))
        md = content[f"{sample}_{YEAR}"]["metadata"]
        defs[sample] = {
            "sample": sample,
            "json_output": f"datasets/skiminput_2022postEE/{sample}.json",
            "files": [{"das_names": ast.literal_eval(md["das_names"]),
                       "metadata": {"year": YEAR, "isMC": True, "xsec": float(md["xsec"])}}],
        }
    os.makedirs(f"{localdir}/datasets/skiminput_2022postEE", exist_ok=True)
    out = f"{localdir}/datasets_definitions_2022postEE_skim.json"
    json.dump(defs, open(out, "w"), indent=2)
    print(f"{len(defs)} MC samples -> {out}")
