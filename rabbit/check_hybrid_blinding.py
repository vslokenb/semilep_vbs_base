#!/usr/bin/env python3
"""
check_hybrid_blinding.py -- refuse to fit unless a hybrid (CR data + SR pseudo-data)
card and its rabbit tensor are provably blind in every signal region.

Reads ONLY the hybrid card, its shapes file and the tensor. The real SR data
(nominal cards) is never opened.

Checks
  1. SR pseudo-data is a deterministic MC combination (the decisive check).
     make_hybrid_data.py writes, per SR bin,
         data_obs = r_inj * sum(signal) + sum_k norm_k * sum(procs under rateParam k)
                    + sum(all other procs)
     with templates normalized to the card's rate column. The free coefficients
     (r_inj and one norm per rateParam) are solved for by least squares over all
     SR bins; the residual must vanish to float precision. Real data never fits
     such a combination exactly, so a non-zero residual means the SR is NOT blind.
     Needs more SR bins than coefficients (otherwise only checks 2-4 apply).
  2. SR data_obs is not all-integer (real counts are integers; pseudo-data is not).
  3. CR data_obs is all-integer (real data) -- warning only.
  4. The tensor's data equals the hybrid card's data_obs bin for bin, so the fit
     input really is this blind dataset and not a tensor made from another card.

A channel is a signal region if a signal process (index <= 0, Combine's convention,
as in make_hybrid_data.py) has nonzero yield in it; signals listed with zero yield
in a CR do not count. --sr-pattern overrides this with a glob on channel names.

Usage (rabbit env: numpy, uproot, h5py, hdf5plugin):
  python3 check_hybrid_blinding.py <hybrid datacard.txt> [<tensor.hdf5>]
Exit 0 = blind; 1 = blinding check failed; 2 = could not check.
"""
import argparse
import fnmatch
import os
import sys

import numpy as np
import uproot


def parse_card(path):
    shapes, binrows, procrows, rates, rateparams = [], [], [], None, []
    for raw in open(path):
        line = raw.split("#")[0].strip()
        if not line or line.startswith("-"):
            continue
        t = line.split()
        if t[0] == "shapes":
            shapes.append(t[1:])
        elif t[0] == "bin":
            binrows.append(t[1:])
        elif t[0] == "process":
            procrows.append(t[1:])
        elif t[0] == "rate":
            rates = [float(x) for x in t[1:]]
        elif len(t) >= 4 and t[1] == "rateParam":
            rateparams.append((t[0], t[2], t[3]))
    if len(binrows) < 2 or len(procrows) < 2 or rates is None:
        sys.exit(f"ERROR: could not parse the bin/process/rate block of {path}")

    def numeric(row):
        try:
            [int(x) for x in row]
            return True
        except ValueError:
            return False

    if numeric(procrows[0]):
        idx, names = [int(x) for x in procrows[0]], procrows[1]
    else:
        names, idx = procrows[0], [int(x) for x in procrows[1]]
    cols = list(zip(binrows[1], names, idx, rates))
    return dict(channels=binrows[0], cols=cols, shapes=shapes, rateparams=rateparams)


class Shapes:
    def __init__(self, specs, carddir, mass):
        self.specs, self.dir, self.mass, self.files = specs, carddir, mass, {}

    def get(self, proc, chan):
        h, path = self.hist(proc, chan)
        return np.asarray(h.values(), dtype=np.float64), path

    def hist(self, proc, chan):
        best, score = None, -1
        for s in self.specs:
            if fnmatch.fnmatchcase(proc, s[0]) and fnmatch.fnmatchcase(chan, s[1]):
                sc = 2 * (s[0] != "*") + (s[1] != "*")
                if sc > score:
                    best, score = s, sc
        if best is None:
            sys.exit(f"ERROR: no shapes line for {proc}/{chan}")
        path = best[2].replace("$MASS", self.mass)
        if not os.path.isabs(path):
            path = os.path.join(self.dir, path)
        key = best[3].replace("$CHANNEL", chan).replace("$PROCESS", proc).replace("$MASS", self.mass)
        if path not in self.files:
            self.files[path] = uproot.open(path)
        try:
            return self.files[path][key], path
        except KeyError:
            sys.exit(f"ERROR: {key} not found in {path}")


def read_tensor_data(path):
    try:
        import hdf5plugin  # noqa: F401
    except ImportError:
        pass
    import h5py
    with h5py.File(path, "r") as f:
        if "hdata_obs" not in f:
            sys.exit(f"ERROR: no hdata_obs in {path}; keys {sorted(f.keys())}")
        return np.asarray(f["hdata_obs"][()], dtype=np.float64).ravel()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("card")
    ap.add_argument("tensor", nargs="?")
    ap.add_argument("--mass", default="125")
    ap.add_argument("--sr-pattern", default=None,
                    help="glob of SR channel names, overriding the signal-yield rule")
    ap.add_argument("--rtol", type=float, default=1e-4,
                    help="max relative residual of the SR pseudo-data reconstruction "
                         "(float32 templates: ~1e-6 expected)")
    args = ap.parse_args()

    card = parse_card(args.card)
    shp = Shapes(card["shapes"], os.path.dirname(os.path.abspath(args.card)), args.mass)
    fails, warns = [], []

    if args.sr_pattern:
        sr = [c for c in card["channels"] if fnmatch.fnmatchcase(c, args.sr_pattern)]
    else:
        # a signal column with zero yield (signals listed in a CR) does not make an SR
        sr = []
        for c in card["channels"]:
            for b, p, i, rate in card["cols"]:
                if b == c and i <= 0 and rate != 0 and shp.get(p, c)[0].sum() != 0:
                    sr.append(c)
                    break
    cr = [c for c in card["channels"] if c not in sr]
    print(f"card: {args.card}")
    print(f"  SR channels ({len(sr)}): {sr}")
    print(f"  CR channels ({len(cr)}): {cr}")
    if not sr:
        print("RESULT: CANNOT CHECK -- no channel has a signal process (index <= 0)")
        sys.exit(2)
    if not cr:
        warns.append("no control-region channel: this is not a hybrid card")

    data = {c: shp.get("data_obs", c)[0] for c in card["channels"]}
    files = {shp.get("data_obs", c)[1] for c in card["channels"]}
    print(f"  data_obs from: {sorted(files)}")

    # ---- 2 / 3: integrality ----------------------------------------------------
    def is_int(v):
        return np.abs(v - np.round(v)) < 1e-6

    for c in sr:
        if is_int(data[c]).all():
            fails.append(f"SR {c}: every data_obs bin is an integer -- looks like REAL data")
    for c in cr:
        if not is_int(data[c]).all():
            warns.append(f"CR {c}: non-integer data_obs -- CR is not real data")

    # ---- 1: SR pseudo-data = deterministic MC combination ----------------------
    rp_names = sorted({n for n, _, _ in card["rateparams"]})
    coef = ["r_inj"] + rp_names
    rows_A, rows_b, obs_all = [], [], []
    for c in sr:
        A = np.zeros((len(data[c]), len(coef)))
        fixed = np.zeros(len(data[c]))
        for b, p, i, rate in card["cols"]:
            if b != c:
                continue
            tmpl, _ = shp.get(p, c)
            integ = tmpl.sum()
            nom = tmpl * (rate / integ) if (rate >= 0 and integ != 0) else tmpl
            covering = [n for n, bp, pp in card["rateparams"]
                        if fnmatch.fnmatchcase(c, bp) and fnmatch.fnmatchcase(p, pp)]
            if i <= 0:
                A[:, 0] += nom
            elif len(covering) == 1:
                A[:, coef.index(covering[0])] += nom
            elif len(covering) > 1:
                warns.append(f"{c}/{p}: covered by several rateParams {covering}; "
                             f"product not linear, using {covering[0]}")
                A[:, coef.index(covering[0])] += nom
            else:
                fixed += nom
        rows_A.append(A)
        rows_b.append(data[c] - fixed)
        obs_all.append(data[c])
    A, bvec, obs = np.vstack(rows_A), np.concatenate(rows_b), np.concatenate(obs_all)
    used = np.where(np.abs(A).sum(axis=0) > 0)[0]
    A = A[:, used]
    names_used = [coef[k] for k in used]
    if A.shape[0] <= A.shape[1]:
        warns.append(f"only {A.shape[0]} SR bins for {A.shape[1]} coefficients: "
                     f"reconstruction check is not decisive, skipped")
    else:
        sol, *_ = np.linalg.lstsq(A, bvec, rcond=None)
        resid = np.abs(A @ sol - bvec) / np.maximum(np.abs(obs), 1.0)
        print(f"\n[SR reconstruction] {A.shape[0]} SR bins, {A.shape[1]} coefficients; "
              f"max relative residual {resid.max():.2e} (tolerance {args.rtol:.0e})")
        for n, v in zip(names_used, sol):
            print(f"    recovered {n:<28} = {v:.6f}")
        if resid.max() > args.rtol:
            fails.append(f"SR data_obs is NOT an exact MC combination (residual "
                         f"{resid.max():.2e}) -- SR may contain REAL data")

    # ---- 4: tensor carries exactly this data ------------------------------------
    if args.tensor:
        td = read_tensor_data(args.tensor)
        cd = np.concatenate([data[c] for c in card["channels"]])
        if td.size != cd.size:
            fails.append(f"tensor has {td.size} data bins, card {cd.size}: different card")
        else:
            d = np.abs(td - cd) / np.maximum(np.abs(cd), 1.0)
            print(f"\n[tensor] {args.tensor}: max relative |tensor - card data_obs| = {d.max():.2e}")
            if d.max() > 1e-6:
                fails.append("tensor data differs from the hybrid card's data_obs -- "
                             "the tensor was not built from this card")

    print("")
    for w in warns:
        print(f"[warn] {w}")
    for f in fails:
        print(f"[FAIL] {f}")
    print("RESULT: " + ("BLINDING CHECK FAILED -- do not fit" if fails else "BLIND (SR is pseudo-data)"))
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
