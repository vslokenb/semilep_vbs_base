#!/usr/bin/env python3
"""
merge_fd_shapes.py -- pool the covariance-toy postfit bands of several seeded
FitDiagnostics shards into ONE drop-in fitDiagnostics file.

WHY
---
With --saveShapes --saveWithUncertainties, the per-bin band in the shapes_*
directories is the RMS over --numToysForShapes covariance toys, sampled in a
single-threaded loop inside combine. Profiling put that loop at 42 s/toy on
the combined card: 2 x 200 toys = ~4.7h per fit while the fit itself takes
~4 minutes. run_fd_shapes_sharded.sh therefore runs K combine jobs that each
redo the IDENTICAL fit with a different -s seed and sample NTOYS/K toys; this
script merges the shards.

WHAT IS MERGED, AND HOW
-----------------------
The output starts as a byte copy of the FIRST shard, so the fit results
(fit_s/fit_b, the trees, covariances) come through verbatim -- the fits are
deterministic, the seed only steers the toy sampler, so every shard holds the
same fit. Then, in each shapes_prefit / shapes_fit_b / shapes_fit_s tree:
  - TH1 bin ERRORS (the sampled band) are pooled in weighted quadrature:
      err^2 = sum_k( ntoys_k * err_k^2 ) / sum_k ntoys_k
    Bin CONTENTS must agree across shards (same fit); any mismatch beyond
    --content-rtol aborts the merge, because pooling bands drawn around
    different central values would be meaningless.
  - TH2 bin CONTENTS (the sampled total_covar covariance matrices) are the
    toy-weighted mean across shards.
  - Everything else (data TGraphs, ...) is kept from the first shard.

Pooling per-shard RMS values this way is statistically the single-run band up
to an O(1/M) small-sample term per shard (~2% on the band at 8 x 25 toys) --
a plotting-only quantity; nothing the fit measures passes through here.

The POI is also read from every shard's fit_s and must agree, as a cheap
end-to-end check that the shards really ran the same fit on the same card.

Usage:
  python3 merge_fd_shapes.py --out fitDiagnostics_simfit.root \
      shard_0/fitDiagnostics_shard.root:25 shard_1/fitDiagnostics_shard.root:25 ...
Each positional argument is <file>:<ntoys-in-that-shard>; the toy count is
the pooling weight (omit the :N for equal weights).
"""
import argparse
import os
import shutil
import sys

import ROOT

ROOT.gROOT.SetBatch(True)
ROOT.gErrorIgnoreLevel = ROOT.kWarning
# EOS fuse: ROOT >= 6.28 silently redirects TFile opens on fuse paths to
# xrootd, which can serve a stale view of a file another process wrote
# moments ago -- the truncated-read failure class run_all.sh's
# wait_eos_xrootd_sync barriers exist for. This script reads the shard files
# right after the fits close them, so kill the redirect for this process.
ROOT.gEnv.SetValue("TFile.CrossProtocolRedirects", 0)

SHAPE_DIRS = ("shapes_prefit", "shapes_fit_b", "shapes_fit_s")


def parse_shard_arg(tok):
    """'<file>:<ntoys>' -> (file, ntoys); a bare file gets weight 1."""
    path, sep, n = tok.rpartition(":")
    if sep and n.isdigit():
        return path, int(n)
    return tok, 1


def key_names(d):
    """Key names of a directory, deduplicated (cycles) in listing order."""
    seen = []
    for k in d.GetListOfKeys():
        n = k.GetName()
        if n not in seen:
            seen.append(n)
    return seen


def fetch(shard_dirs, name, path):
    objs = [sd.Get(name) for sd in shard_dirs]
    for i, o in enumerate(objs):
        if not o:
            raise SystemExit(
                f"ERROR: shard {i} has no object at {path}/{name} -- the "
                f"shards do not share a structure; was one run on a "
                f"different card or without --saveShapes?")
    return objs


def merge_dir(out_dir, shard_dirs, weights, path, rtol, stats):
    """Recursively pool one directory level. out_dir is a copy of shard 0."""
    wsum = float(sum(weights))
    for name in key_names(out_dir):
        obj = out_dir.Get(name)
        if not obj:
            continue
        here = f"{path}/{name}"
        if obj.InheritsFrom("TDirectory"):
            merge_dir(obj, fetch(shard_dirs, name, path), weights, here,
                      rtol, stats)
        elif obj.InheritsFrom("TH2"):
            # sampled covariance matrices: toy-weighted mean of the contents
            shs = fetch(shard_dirs, name, path)
            for c in range(obj.GetNcells()):
                avg = sum(w * h.GetBinContent(c)
                          for h, w in zip(shs, weights)) / wsum
                obj.SetBinContent(c, avg)
            out_dir.WriteTObject(obj, name, "Overwrite")
            stats["th2"] += 1
        elif obj.InheritsFrom("TH1"):
            shs = fetch(shard_dirs, name, path)
            for c in range(obj.GetNcells()):
                c0 = obj.GetBinContent(c)
                for i, h in enumerate(shs):
                    ck = h.GetBinContent(c)
                    if abs(ck - c0) > rtol * max(abs(c0), abs(ck)) + 1e-9:
                        raise SystemExit(
                            f"ERROR: {here} bin {c}: content {ck:g} in shard "
                            f"{i} vs {c0:g} in shard 0. The shards did NOT "
                            f"run the same fit -- refusing to pool their "
                            f"bands. (Same card? Same combine options apart "
                            f"from -s/--numToysForShapes?)")
                e2 = sum(w * h.GetBinError(c) ** 2
                         for h, w in zip(shs, weights)) / wsum
                obj.SetBinError(c, e2 ** 0.5)
                if name == "total":
                    stats["max_total_err"] = max(stats["max_total_err"],
                                                 e2 ** 0.5)
            out_dir.WriteTObject(obj, name, "Overwrite")
            stats["th1"] += 1
        else:
            stats["kept"] += 1  # data TGraphs etc.: shard 0's copy stands


def poi_value(f, path):
    fr = f.Get("fit_s")
    if not fr:
        return None
    p = fr.floatParsFinal().find("r")
    return p.getVal() if p else None


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True,
                    help="merged fitDiagnostics file to write")
    ap.add_argument("shards", nargs="+", metavar="FILE[:NTOYS]",
                    help="shard fitDiagnostics files with their toy counts")
    ap.add_argument("--content-rtol", type=float, default=1e-4,
                    help="max relative bin-content disagreement between "
                         "shards before the merge aborts (default 1e-4)")
    args = ap.parse_args(argv)

    shards = [parse_shard_arg(t) for t in args.shards]
    out_real = os.path.realpath(args.out)
    for p, _ in shards:
        if not os.path.exists(p):
            raise SystemExit(f"ERROR: shard file not found: {p}")
        if os.path.realpath(p) == out_real:
            raise SystemExit(f"ERROR: --out would overwrite shard input {p}")

    # the merged file starts as shard 0, fit results and all
    shutil.copyfile(shards[0][0], args.out)

    files = []
    for p, _ in shards:
        f = ROOT.TFile.Open(p)
        if not f or f.IsZombie():
            raise SystemExit(f"ERROR: cannot read shard file: {p}")
        files.append(f)
    out = ROOT.TFile.Open(args.out, "UPDATE")
    if not out or out.IsZombie():
        raise SystemExit(f"ERROR: cannot open output for update: {args.out}")

    # cheap end-to-end identity check before touching anything
    pois = [poi_value(f, p) for f, (p, _) in zip(files, shards)]
    known = [v for v in pois if v is not None]
    if known and (max(known) - min(known)) > 1e-4:
        raise SystemExit(
            "ERROR: fitted r differs between shards "
            f"({min(known):.6f} .. {max(known):.6f}) -- they did not run the "
            "same fit; refusing to merge.")

    weights = [n for _, n in shards]
    stats = {"th1": 0, "th2": 0, "kept": 0, "max_total_err": 0.0}
    merged_any = False
    for top in SHAPE_DIRS:
        d = out.Get(top)
        if not d:
            continue
        merged_any = True
        shard_tops = fetch(files, top, "")
        merge_dir(d, shard_tops, weights, top, args.content_rtol, stats)
    if not merged_any:
        raise SystemExit(
            "ERROR: no shapes_* directory in the shards -- were they run "
            "with --saveShapes --saveWithUncertainties?")

    out.Close()
    for f in files:
        f.Close()

    if stats["max_total_err"] <= 0.0:
        raise SystemExit(
            "ERROR: every 'total' band in the merged file is ZERO -- the "
            "shards carried no toy uncertainties (combine drops "
            "--saveWithUncertainties when the covariance is not accurate; "
            "check the shard logs for 'will be ignored').")

    ntoys = sum(weights)
    print(f"Merged {len(shards)} shards ({ntoys} toys pooled) -> {args.out}")
    print(f"  {stats['th1']} histogram bands pooled, "
          f"{stats['th2']} covariance matrices averaged, "
          f"{stats['kept']} objects kept from shard 0")
    if known:
        print(f"  fitted r (identical across shards): {known[0]:.4f}")


if __name__ == "__main__":
    main()
