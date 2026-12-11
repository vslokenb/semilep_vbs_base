#!/usr/bin/env python3
"""
check_card_rates.py -- list every (bin, process) whose rate column differs from its
shape template's integral.

Combine silently rescales such a template to the rate; rabbit_text2hdf5.py refuses
("Mismatch in normalizations"). A mismatch means the card and its shapes file do
not belong together (different generations, or the file was modified after the
card was written).

Usage (rabbit env): python3 check_card_rates.py card1.txt [card2.txt ...] [--rtol 1e-4]
Exit 1 if any card has a mismatch.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from check_hybrid_blinding import Shapes, parse_card  # noqa: E402

# the rate column is written with 6 decimals (make_datacards: f"{r:.6f}")
ATOL = 1e-6


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cards", nargs="+")
    ap.add_argument("--rtol", type=float, default=1e-4)
    ap.add_argument("--mass", default="125")
    args = ap.parse_args()

    nbad_total = 0
    for path in args.cards:
        card = parse_card(path)
        shp = Shapes(card["shapes"], os.path.dirname(os.path.abspath(path)), args.mass)
        bad = []
        for b, p, _, rate in card["cols"]:
            if rate < 0:      # -1: template integral is used, nothing to compare
                continue
            h, _ = shp.hist(p, b)
            v = np.asarray(h.values(), dtype=np.float64)
            vf = np.asarray(h.values(flow=True), dtype=np.float64)
            cand = {"raw": v.sum(),                       # combine's TH1::Integral()
                    "clipped": np.maximum(v, 0).sum(),    # make_datacards hist_integral
                    "raw+flow": vf.sum(),
                    "clipped+flow": np.maximum(vf, 0).sum()}
            if abs(rate - cand["raw"]) > max(args.rtol * abs(cand["raw"]), ATOL):
                match = [k for k, x in cand.items() if abs(rate - x) <= max(args.rtol * abs(x), ATOL)]
                bad.append((b, p, rate, cand, match, int((v < 0).sum()), vf.size - v.size))
        files = sorted(set(shp.files))
        print(f"{path}: {len(card['cols'])} columns, {len(bad)} with rate != raw integral  "
              f"(shapes: {files})")
        for b, p, rate, cand, match, nneg, nflow in bad:
            print(f"    {b:<28} {p:<24} rate {rate:.6f}  | " +
                  "  ".join(f"{k} {x:.6f}" for k, x in cand.items()) +
                  f"  | negative bins {nneg}, rate matches: {match or 'NONE (stale file?)'}")
        nbad_total += len(bad)
    sys.exit(1 if nbad_total else 0)


if __name__ == "__main__":
    main()
