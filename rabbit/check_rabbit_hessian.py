#!/usr/bin/env python3
"""
check_rabbit_hessian.py -- health check of the Hessian-based uncertainties in a
rabbit fit result: per nuisance, and for the covariance matrix as a whole.

Rabbit has no per-parameter Minuit-style HESSE status, so this checks what such
a status would protect against:

  per nuisance (from io_tools.get_pulls_and_constraints, as the pulls printer):
    NONFINITE   postfit value or sigma is NaN/inf
    NONPOS      postfit sigma <= 0
    PINNED      postfit sigma < --tiny (numerically frozen / degenerate direction)
    WIDER       postfit sigma > prefit sigma * (1 + --overtol): a constrained
                nuisance cannot become LESS certain than its prior in a sane fit
                -- the Hessian is not at a minimum or is ill-conditioned there
    PULLED      (--asimov only) postfit value moved from prefit by > --pulltol:
                on an Asimov fit every nuisance must stay at its prefit value,
                so a shift means the minimizer did not converge
  covariance matrix (if stored in the result):
    eigenvalues > 0 (positive definite), condition number, |correlation| <= 1,
    non-negative diagonal
  plus any status / EDM entries the result carries.

Usage (rabbit env):
  python3 check_rabbit_hessian.py results/getting_started/fitresults.hdf5 --result asimov --asimov
Exit status 1 if anything is flagged.
"""
import argparse

import numpy as np

from rabbit import io_tools


def as_array(obj):
    obj = obj.get() if hasattr(obj, "get") and not isinstance(obj, dict) else obj
    if hasattr(obj, "values") and callable(obj.values) and not isinstance(obj, dict):
        try:
            return np.asarray(obj.values(), dtype=np.float64)
        except (TypeError, ValueError):
            pass
    return np.asarray(obj, dtype=np.float64)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("infile")
    ap.add_argument("--result", default=None, help="e.g. 'asimov'; empty = data fit")
    ap.add_argument("--asimov", action="store_true",
                    help="also flag nuisances pulled away from prefit (expected 0 on Asimov)")
    ap.add_argument("--tiny", type=float, default=1e-3, help="PINNED threshold on postfit sigma")
    ap.add_argument("--overtol", type=float, default=1e-3, help="WIDER tolerance (relative)")
    ap.add_argument("--pulltol", type=float, default=1e-3, help="PULLED threshold (prefit-sigma units)")
    ap.add_argument("--all", action="store_true", help="print every nuisance, not only flagged ones")
    args = ap.parse_args()

    fr = io_tools.get_fitresult(args.infile, args.result)
    keys = sorted(fr.keys()) if hasattr(fr, "keys") else []
    print(f"result keys: {keys}")

    # ---- fit-level status / EDM, whatever this version stores ------------------
    for k in keys:
        if any(s in k.lower() for s in ("status", "edm", "cond", "covqual")):
            try:
                v = as_array(fr[k])
                print(f"  {k}: {v if v.size > 1 else v.item()}")
            except Exception as e:  # noqa: BLE001 -- informational only
                print(f"  {k}: (unreadable: {e})")

    # ---- per nuisance -----------------------------------------------------------
    labels, pulls, cons = io_tools.get_pulls_and_constraints(fr)
    _, pulls_pre, cons_pre = io_tools.get_pulls_and_constraints(fr, prefit=True)
    labels = np.asarray(labels).astype(str)
    pulls, cons = np.asarray(pulls, float), np.asarray(cons, float)
    pulls_pre, cons_pre = np.asarray(pulls_pre, float), np.asarray(cons_pre, float)

    flags = {lab: [] for lab in labels}
    nonfinite = ~np.isfinite(cons) | ~np.isfinite(pulls)
    with np.errstate(invalid="ignore"):
        nonpos = np.isfinite(cons) & (cons <= 0)
        pinned = np.isfinite(cons) & (cons > 0) & (cons < args.tiny)
        ref_ok = np.isfinite(cons_pre) & (cons_pre > 0)
        wider = ref_ok & np.isfinite(cons) & (cons > cons_pre * (1 + args.overtol))
        shift = np.abs(pulls - pulls_pre) / np.where(ref_ok, cons_pre, 1.0)
        pulled = (args.asimov & np.isfinite(shift) & (shift > args.pulltol))
    for name, mask in (("NONFINITE", nonfinite), ("NONPOS", nonpos), ("PINNED", pinned),
                       ("WIDER", wider), ("PULLED", pulled)):
        for lab in labels[mask]:
            flags[lab].append(name)

    nflag = sum(1 for v in flags.values() if v)
    print(f"\n{len(labels)} nuisances; {nflag} flagged "
          f"(NONFINITE {nonfinite.sum()}, NONPOS {nonpos.sum()}, PINNED {pinned.sum()}, "
          f"WIDER {wider.sum()}" + (f", PULLED {pulled.sum()}" if args.asimov else "") + ")")
    w = max([len(lab) for lab in labels] + [10])
    print(f"   {'nuisance':<{w}} {'pull':>9} {'sigma post':>11} {'sigma pre':>10} {'ratio':>7}  flags")
    for i, lab in enumerate(labels):
        if flags[lab] or args.all:
            ratio = cons[i] / cons_pre[i] if ref_ok[i] else np.nan
            print(f"   {lab:<{w}} {pulls[i] - pulls_pre[i]:9.4f} {cons[i]:11.5f} "
                  f"{cons_pre[i]:10.5f} {ratio:7.3f}  {','.join(flags[lab]) or 'ok'}")

    # ---- covariance matrix ------------------------------------------------------
    cov_key = next((k for k in keys if k.lower() in ("cov", "covariance", "hessian_cov")), None)
    bad_cov = False
    if cov_key is None:
        print("\n[cov] no covariance entry found among the result keys -- matrix checks skipped")
    else:
        C = as_array(fr[cov_key])
        if C.ndim != 2 or C.shape[0] != C.shape[1]:
            print(f"\n[cov] '{cov_key}' has shape {C.shape}, not a square matrix -- skipped")
        else:
            d = np.diag(C)
            ev = np.linalg.eigvalsh(0.5 * (C + C.T))
            with np.errstate(invalid="ignore", divide="ignore"):
                corr = C / np.sqrt(np.outer(np.abs(d), np.abs(d)))
            nbadcorr = int(np.sum(np.abs(corr[np.isfinite(corr)]) > 1 + 1e-6))
            cond = ev.max() / ev.min() if ev.min() > 0 else np.inf
            bad_cov = (ev.min() <= 0) or (d < 0).any() or nbadcorr > 0 or not np.isfinite(C).all()
            print(f"\n[cov] '{cov_key}' {C.shape[0]}x{C.shape[0]}: "
                  f"min eigenvalue {ev.min():.3g}, max {ev.max():.3g}, condition {cond:.3g}; "
                  f"negative diagonal {int((d < 0).sum())}, |corr|>1 {nbadcorr}, "
                  f"non-finite {int((~np.isfinite(C)).sum())} -> "
                  f"{'NOT positive definite / invalid' if bad_cov else 'positive definite'}")

    status = "OK" if (nflag == 0 and not bad_cov) else "PROBLEMS FOUND"
    print(f"\nRESULT: {status}")
    raise SystemExit(0 if status == "OK" else 1)


if __name__ == "__main__":
    main()
