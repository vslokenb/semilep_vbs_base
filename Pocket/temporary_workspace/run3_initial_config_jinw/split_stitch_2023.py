# split_stitch_2023.py (2026-12-22): run the heavy W 2J inclusive low-pT stitch dataset (88 files, 33 M events) as N
# separate datasets (<sample>_partK_<year>), each processed in its OWN short pocket-coffea invocation, so a lost Dask
# scheduler/worker costs one part instead of the whole 2.5-7 h group (failed 3x with scheduler-connection-lost).
#
# Normalisation: the skim json carries no sum_genweights, so PocketCoffea would normalise each part by its own
# per-chunk sum -> each part scaled to the full cross section (N x too large when summed). Every part therefore gets
# metadata sum_genweights = the FULL-dataset pre-skim total (from a complete earlier run of all 88 files; independent
# of the jet selection, verified on W 1J: identical with/without j50eta13), and isSkim=True, so
# pocket_coffea.utils.skim.apply_skim_sumgenweights_override applies the full denominator to every part and the parts
# sum exactly to the unsplit result.
import json, os

W2J = "WtoLNu-2Jets_2J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8"
# sum over all 88 files of skimRescaleGenWeight*genWeight (output_semilep_v2full_stitch_2023_preBPix/output_c01_g01 and
# output_invertlepton_v2_stitch_2023_preBPix/output_c01_g01, both complete: 4999230026299.714)
FULL_SUMGENW = {"2023_preBPix": {W2J: 4999230026299.714}}
NPARTS = int(os.environ.get("SPLIT_NPARTS", "4"))


def part_key(year, k):
    return f"{W2J}_part{k}_{year}"


def make_split_json(main_cfg, tag):
    """Replacement for main_cfg._skimmed_dataset_json: W 2J only, split into NPARTS datasets."""
    year = main_cfg.YEAR
    with open(main_cfg.SKIMMED_DATASETS_JSON) as f:
        content = json.load(f)
    src = [ds for ds in content.values() if ds["metadata"]["sample"] == W2J and ds["metadata"].get("year") == year]
    assert len(src) == 1, f"expected one {W2J} dataset for {year}, found {len(src)}"
    ds = src[0]
    files = list(ds["files"])
    out = {}
    for k in range(NPARTS):
        md = dict(ds["metadata"])
        md["sum_genweights"] = str(FULL_SUMGENW[year][W2J])
        md["isSkim"] = "True"
        md["split_part"] = f"{k + 1}/{NPARTS}"
        out[part_key(year, k + 1)] = {**ds, "files": files[k::NPARTS], "metadata": md}
    assert sum(len(v["files"]) for v in out.values()) == len(files)
    path = f"{main_cfg.localdir}/datasets/subsets/skimmed_{year}_{tag}.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=4)
    return path
