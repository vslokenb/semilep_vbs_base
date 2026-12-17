#!/usr/bin/env python3
"""Plan dask@lpc clusters and sample groups for a target wall time.

The work of one year is split into a few clusters that run at the same time
(one run_lpc.sh invocation each). Inside a cluster, samples are packed into
groups (run option ``group-samples`` with --process-separately) so that every
group holds at least ``--min-rounds`` chunks per worker: no group leaves most
of the cluster idle, and a failure costs one group, not the whole year.

Costs come from the measured LPC rates (run
dask_syst_2018_full_20k_400_fd8192_sep_001, 55 shape variations):
about 46 s per 1000 MC events and 1.1 s per 1000 data events on one core.

Nothing is submitted: the script writes <outdir>/<cluster>.yaml files and
<outdir>/commands.sh.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import math
import shlex
from collections import defaultdict
from pathlib import Path

PRODUCTION_DATASETS = (
    "rare_skim.json",
    "skimmed_rescale.json",
    "skimmed_dataset_definition_rare1617_fixed.json",
    "skimmed_dataset_definition_top1617.json",
    "TTToSemiLeptonic_2016_PreVFP_skim.json",
)


def load_samples(datasets_dir: Path, filenames, year: str):
    """Return {sample: {events, files, is_mc, datasets}} for one year."""
    samples = {}
    seen = set()
    for filename in filenames:
        for dataset, entry in json.loads((datasets_dir / filename).read_text()).items():
            meta = entry.get("metadata", {})
            if str(meta.get("year")) != year or dataset in seen:
                continue
            seen.add(dataset)
            sample = samples.setdefault(
                meta["sample"],
                {"events": 0, "files": 0, "datasets": [],
                 "is_mc": str(meta.get("isMC")).lower() == "true"},
            )
            sample["events"] += int(meta["nevents"])
            sample["files"] += len(entry.get("files", []))
            sample["datasets"].append(dataset)
    return samples


def add_costs(samples, chunksize, mc_rate, data_rate):
    for sample in samples.values():
        rate = mc_rate if sample["is_mc"] else data_rate
        # Chunks never span files: each file adds about half a chunk on average.
        sample["chunks"] = math.ceil(sample["events"] / chunksize + sample["files"] / 2)
        sample["hours"] = sample["events"] / 1000.0 * rate / 3600.0
        sample["chunk_hours"] = chunksize / 1000.0 * rate / 3600.0


def make_clusters(samples, target_hours, efficiency, max_workers, min_workers):
    """Heavy samples get their own cluster; the rest are packed together."""
    capacity = max_workers * target_hours * efficiency
    order = sorted(samples, key=lambda name: -samples[name]["hours"])
    clusters = []
    light = []
    for name in order:
        if samples[name]["hours"] >= 0.5 * capacity:
            clusters.append([name])
        else:
            light.append(name)
    bins = []
    for name in light:  # first-fit decreasing
        for members in bins:
            if sum(samples[m]["hours"] for m in members) + samples[name]["hours"] <= capacity:
                members.append(name)
                break
        else:
            bins.append([name])
    clusters.extend(bins)

    plans = []
    for members in clusters:
        hours = sum(samples[m]["hours"] for m in members)
        chunks = sum(samples[m]["chunks"] for m in members)
        workers = math.ceil(hours / (target_hours * efficiency))
        workers = max(min_workers, min(max_workers, workers, chunks))
        plans.append({"samples": members, "hours": hours, "chunks": chunks, "workers": workers})
    return plans


def make_groups(samples, cluster, min_rounds):
    """Pack samples so each group has >= min_rounds chunk-times of work per worker.

    Data and MC are kept apart: their chunk times differ by a factor ~40.
    """
    groups = []
    for is_mc in (True, False):
        members = [m for m in cluster["samples"] if samples[m]["is_mc"] == is_mc]
        if not members:
            continue
        chunk_hours = samples[members[0]]["chunk_hours"]
        need = min_rounds * cluster["workers"] * chunk_hours
        current, current_hours, kind_groups = [], 0.0, []
        for name in members:  # already sorted by decreasing cost
            current.append(name)
            current_hours += samples[name]["hours"]
            if current_hours >= need:
                kind_groups.append(current)
                current, current_hours = [], 0.0
        if current:
            if kind_groups:
                kind_groups[-1].extend(current)
            else:
                kind_groups.append(current)
        groups.extend(kind_groups)
    out = []
    for members in groups:
        hours = sum(samples[m]["hours"] for m in members)
        chunks = sum(samples[m]["chunks"] for m in members)
        busy = min(cluster["workers"], chunks)
        # One extra chunk-time accounts for the unfilled tail of the group.
        wall = hours / busy + samples[members[0]]["chunk_hours"]
        out.append({"samples": members, "hours": hours, "chunks": chunks, "wall": wall})
    return out


def pick_memory(cluster_samples, default, overrides):
    for pattern, memory in overrides:
        if any(fnmatch.fnmatch(name, pattern) for name in cluster_samples):
            return memory
    return default


def main() -> int:
    workspace = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--year", default="2018")
    p.add_argument("--config", default="config_validation_systematics.py")
    p.add_argument("--datasets-dir", type=Path, default=workspace / "datasets")
    p.add_argument("--jsons", nargs="+", default=list(PRODUCTION_DATASETS))
    p.add_argument("--chunksize", type=int, default=20000)
    p.add_argument("--target-hours", type=float, default=3.0)
    p.add_argument("--mc-sec-per-kevt", type=float, default=46.0)
    p.add_argument("--data-sec-per-kevt", type=float, default=1.1)
    p.add_argument("--efficiency", type=float, default=0.85,
                   help="expected busy fraction of a well-packed cluster")
    p.add_argument("--max-workers", type=int, default=600, help="per cluster")
    p.add_argument("--min-workers", type=int, default=10, help="per cluster")
    p.add_argument("--min-rounds", type=float, default=3.0,
                   help="minimum chunks per worker in one group")
    p.add_argument("--memory", default="8GB")
    p.add_argument("--memory-for", action="append", default=[], metavar="PATTERN=SIZE",
                   help="memory per worker for a cluster holding a matching sample, e.g. 'TTTo*=12GB'")
    p.add_argument("--exclude", action="append", default=[], metavar="PATTERN",
                   help="sample name pattern the config does not process (repeatable)")
    p.add_argument("--queue", default="workday")
    p.add_argument("--tag-prefix", required=True)
    p.add_argument("--outdir", type=Path, required=True)
    args = p.parse_args()

    overrides = [tuple(item.split("=", 1)) for item in args.memory_for]
    samples = load_samples(args.datasets_dir, args.jsons, args.year)
    samples = {name: value for name, value in samples.items()
               if not any(fnmatch.fnmatch(name, pattern) for pattern in args.exclude)}
    if not samples:
        raise SystemExit(f"No datasets for year {args.year} in {args.datasets_dir}")
    add_costs(samples, args.chunksize, args.mc_sec_per_kevt, args.data_sec_per_kevt)
    clusters = make_clusters(samples, args.target_hours, args.efficiency,
                             args.max_workers, args.min_workers)

    args.outdir.mkdir(parents=True, exist_ok=True)
    commands = ["#!/usr/bin/env bash",
                "# One line per cluster. Run each in its own tmux window: they are",
                "# independent and meant to run at the same time.", ""]
    total_hours = sum(s["hours"] for s in samples.values())
    print(f"year {args.year}: {len(samples)} samples, "
          f"{sum(s['events'] for s in samples.values()) / 1e6:.1f}M events, "
          f"{sum(s['chunks'] for s in samples.values())} chunks, "
          f"{total_hours:.0f} worker-hours")
    print(f"{'cluster':10s} {'workers':>7} {'mem':>6} {'samples':>7} {'chunks':>7} "
          f"{'wk-h':>6} {'groups':>6} {'wall_h':>6}")
    seen = defaultdict(int)
    total_workers, longest = 0, 0.0
    for index, cluster in enumerate(clusters, 1):
        name = f"c{index:02d}"
        groups = make_groups(samples, cluster, args.min_rounds)
        wall = sum(g["wall"] for g in groups)
        memory = pick_memory(cluster["samples"], args.memory, overrides)
        total_workers += cluster["workers"]
        longest = max(longest, wall)
        flag = "  <-- over target" if wall > 1.15 * args.target_hours else ""
        print(f"{name:10s} {cluster['workers']:7d} {memory:>6} {len(cluster['samples']):7d} "
              f"{cluster['chunks']:7d} {cluster['hours']:6.0f} {len(groups):6d} {wall:6.2f}{flag}")
        lines = [f"# {name}: {cluster['workers']} workers, {cluster['hours']:.0f} worker-hours, "
                 f"predicted wall {wall:.2f} h", "group-samples:"]
        for gindex, group in enumerate(groups, 1):
            lines.append(f"  # {group['chunks']} chunks, {group['hours']:.0f} worker-hours, "
                         f"about {group['wall'] * 60:.0f} min")
            lines.append(f"  {name}_g{gindex:02d}:")
            for sample in group["samples"]:
                seen[sample] += 1
                lines.append(f"    - {sample}")
        options = args.outdir / f"{name}.yaml"
        options.write_text("\n".join(lines) + "\n")
        command = [
            "./lpc/run_lpc.sh", "--executor", "dask", "--config", args.config,
            "--tag", f"{args.tag_prefix}_{name}", "--filter-years", args.year,
            "--filter-samples", ",".join(cluster["samples"]),
            "--chunksize", str(args.chunksize), "--scaleout", str(cluster["workers"]),
            "--cores-per-worker", "1", "--memory", memory, "--queue", args.queue,
            "--extra-options", str(options), "--process-separately", "--submit",
        ]
        commands.append(f"# {name}: {cluster['workers']} workers, predicted {wall:.2f} h")
        commands.append(" ".join(shlex.quote(part) for part in command))
        commands.append("")
    (args.outdir / "commands.sh").write_text("\n".join(commands))

    wrong = {s: n for s, n in seen.items() if n != 1}
    missing = set(samples) - set(seen)
    if wrong or missing:
        raise SystemExit(f"Plan is inconsistent: repeated {wrong}, missing {sorted(missing)}")
    print(f"total: {total_workers} workers at once, longest cluster {longest:.2f} h, "
          f"packing {total_hours / (total_workers * longest):.0%}")
    print(f"wrote {args.outdir}/commands.sh and {len(clusters)} option files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
