# scale_mc_to_eras_2024.py
#
# Build per-era data/MC outputs for 2024 from
#   - an output_all.coffea with MC normalised to one reference era (e.g. era C), and
#   - per-era data outputs (output_<PD>_2024_Era<X>.coffea).
# For each requested era X the MC is rescaled by lumi[X] / lumi_ref and merged with
# the data of era X, giving <outdir>/era<X>/output_all.coffea plus a
# parameters_dump.yaml whose 2024 lumi "tot" is lumi[X] (used by make-plots).
#
# Usage (PocketCoffea env):
#   python scale_mc_to_eras_2024.py \
#       --mc-output output_W_Z_val_2024_v10/output_all.coffea \
#       --mc-params output_W_Z_val_2024_v10/parameters_dump.yaml \
#       --data-dir  output_W_Z_val_2024_v10_otherera \
#       --eras D E F G H I --lumi I=11453 \
#       --outdir    output_W_Z_val_2024_v10_otherera
# Full year in one file: --data-dir <eraC dir> <other-era dir> --eras C D E F G H I --combine all2024
import argparse, copy, glob, os
import yaml
from coffea.util import load, save
from coffea.processor import accumulate
from pocket_coffea.utils.filter_output import remove_datasets_from_output


def scale_numbers(node, factor):
    """Multiply every number in a nested dict by factor, in place."""
    for k, v in node.items():
        if isinstance(v, dict):
            scale_numbers(v, factor)
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            node[k] = v * factor


def scaled_mc(mc, factor):
    out = copy.deepcopy(mc)
    for var in out["variables"].values():
        for sample in var.values():
            for ds in list(sample):
                sample[ds] = sample[ds] * factor   # weights x f, variances x f^2
    scale_numbers(out["sumw"], factor)
    scale_numbers(out["sumw2"], factor ** 2)
    if "sumw_scale_variations" in out:
        scale_numbers(out["sumw_scale_variations"], factor)
    return out


def data_files_for_era(data_dirs, year, era):
    # an era can be split in parts, e.g. output_Muon0_2024_EraI.coffea + output_Muon0_2024_EraI_part1.coffea
    files = []
    for d in data_dirs:
        files += glob.glob(f"{d}/output_*_{year}_Era{era}.coffea") + glob.glob(f"{d}/output_*_{year}_Era{era}_*.coffea")
    if not files:
        raise FileNotFoundError(f"No data outputs for era {era} in {data_dirs}")
    return sorted(files)


def write(merged, params, year, lumi_tot, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    save(merged, f"{out_dir}/output_all.coffea")
    out_params = copy.deepcopy(params)
    out_params["lumi"]["picobarns"][year]["tot"] = float(lumi_tot)
    with open(f"{out_dir}/parameters_dump.yaml", "w") as f:
        yaml.safe_dump(out_params, f, sort_keys=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mc-output", required=True)
    ap.add_argument("--mc-params", required=True, help="parameters_dump.yaml of the MC run")
    ap.add_argument("--data-dir", nargs="+", required=True, help="directories with the per-era data outputs")
    ap.add_argument("--eras", nargs="+", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--year", default="2024")
    ap.add_argument("--lumi", nargs="*", default=[], metavar="ERA=PB",
                    help="override the lumi of an era (pb-1), e.g. I=11453")
    ap.add_argument("--combine", default=None, metavar="NAME",
                    help="instead of one output per era, write <outdir>/<NAME>/output_all.coffea with the data "
                         "of all --eras and the MC scaled to their summed lumi")
    args = ap.parse_args()

    params = yaml.safe_load(open(args.mc_params))
    lumi = {k: float(v) for k, v in params["lumi"]["picobarns"][args.year].items()}
    lumi_ref = lumi["tot"]  # lumi the MC was normalised to
    for o in args.lumi:
        era, val = o.split("="); lumi[era] = float(val)
    for era in args.eras:
        params["lumi"]["picobarns"][args.year][era] = lumi[era]
    print(f"MC normalised to {lumi_ref} pb-1")

    mc = load(args.mc_output)
    by_dataset = mc["datasets_metadata"]["by_dataset"]
    data_datasets = [d for d, m in by_dataset.items() if m["isMC"] in (False, "False")]
    print(f"Removing data datasets from the MC output: {data_datasets}")
    remove_datasets_from_output(mc, data_datasets)
    assert all(m["isMC"] in (True, "True") for m in mc["datasets_metadata"]["by_dataset"].values())

    if args.combine:
        lumi_tot = sum(lumi[e] for e in args.eras)
        factor = lumi_tot / lumi_ref
        data_files = [f for e in args.eras for f in data_files_for_era(args.data_dir, args.year, e)]
        merged = accumulate([scaled_mc(mc, factor)] + [load(f) for f in data_files])
        out_dir = f"{args.outdir}/{args.combine}"
        write(merged, params, args.year, lumi_tot, out_dir)
        print(f"{args.combine}: eras {args.eras}, lumi {lumi_tot} pb-1, MC x {factor:.4f}, "
              f"{len(data_files)} data files -> {out_dir}/output_all.coffea")
        return

    for era in args.eras:
        factor = lumi[era] / lumi_ref
        data_files = data_files_for_era(args.data_dir, args.year, era)
        merged = accumulate([scaled_mc(mc, factor)] + [load(f) for f in data_files])
        out_dir = f"{args.outdir}/era{era}"
        write(merged, params, args.year, lumi[era], out_dir)
        print(f"era {era}: lumi {lumi[era]} pb-1, MC x {factor:.4f}, data files: "
              f"{[os.path.basename(f) for f in data_files]} -> {out_dir}/output_all.coffea")


if __name__ == "__main__":
    main()
