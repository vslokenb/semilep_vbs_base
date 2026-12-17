# add_data_to_smear_output.py
#
# The MC smearing of config_METcorr_smear_2024.py does not change data, so the data does not
# need to be reprocessed: copy the data outputs of config_METcorr_applied_2024.py into the
# smear output directory and add the histograms that only exist there,
#   deepmet_resolution_tune_xycorr_smear*  =  deepmet_resolution_tune_xycorr*  (data: no smearing)
# built on the axes of the MC histogram of the same name (same axis names and labels), so that
# data and MC merge and plot together.
#
# Usage (PocketCoffea env):
#   python add_data_to_smear_output.py --data-dir output_METcorr_applied_2024 \
#       --mc-output output_METcorr_smear_2024/output_DYto2Mu-2Jets_Bin-0J-MLL-50_TuneCP5_13p6TeV_amcatnloFXFX-pythia8_2024.coffea \
#       --outdir output_METcorr_smear_2024
import argparse, glob, os
import numpy as np
from coffea.util import load, save

SMEAR_TAG = "_xycorr_smear"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--mc-output", required=True, help="an MC output of the smear config (axis templates)")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--pattern", default="output_Muon*_2024_Era*.coffea")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    mc = load(args.mc_output)
    templates = {n: next(iter(v[next(iter(v))].values())) for n, v in mc["variables"].items()}

    files = sorted(glob.glob(f"{args.data_dir}/{args.pattern}"))
    if not files:
        raise FileNotFoundError(f"no {args.pattern} in {args.data_dir}")
    for f in files:
        out = f"{args.outdir}/{os.path.basename(f)}"
        if os.path.exists(out) and not args.overwrite:
            raise FileExistsError(f"{out} exists (use --overwrite)")
        o = load(f)
        by_ds = o["datasets_metadata"]["by_dataset"]
        assert all(m["isMC"] in (False, "False") for m in by_ds.values()), f"{f} contains MC"
        missing = [n for n in mc["variables"] if n not in o["variables"]]
        for name in missing:
            if SMEAR_TAG not in name:
                raise KeyError(f"{f}: histogram {name} missing and is not a smear histogram")
            src_name = name.replace(SMEAR_TAG, "_xycorr")
            o["variables"][name] = {}
            for sample, dd in o["variables"][src_name].items():
                o["variables"][name][sample] = {}
                for ds, hsrc in dd.items():
                    t = templates[name]
                    # same binning, categories and storage as the MC histogram
                    for a_s, a_t in zip(hsrc.axes, t.axes):
                        assert type(a_s) is type(a_t) and len(a_s) == len(a_t), (name, a_s, a_t)
                        if a_s.name in ("cat", "variation"):
                            assert list(a_s) == list(a_t), (name, list(a_s), list(a_t))
                        else:
                            assert np.allclose(a_s.edges, a_t.edges), (name, a_s.name)
                    h = t.copy(); h.reset()
                    h.view(flow=True)[...] = hsrc.view(flow=True)
                    o["variables"][name][sample][ds] = h
        extra = [n for n in o["variables"] if n not in mc["variables"]]
        assert not extra, f"{f}: histograms not in the MC output: {extra}"
        save(o, out)
        print(f"{os.path.basename(f)}: added {len(missing)} histograms -> {out}")


if __name__ == "__main__":
    main()
