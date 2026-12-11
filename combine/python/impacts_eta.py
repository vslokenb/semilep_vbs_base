#!/usr/bin/env python3
"""
impacts_eta.py -- progress and ETA of a running combineTool impacts scan.

  python3 impacts_eta.py [impacts_dir] [--total N]

Counts the finished per-nuisance fits (higgsCombine_paramFit_Test_*.root, one
written per nuisance when its fit completes), measures the completion rate
since the scan started (initial-fit file mtime), and extrapolates. The total
is the number of nuisance parameters in workspace.root (needs PyROOT, i.e.
the CMSSW env); pass --total N to skip that.
"""
import glob
import os
import sys
import time

DEFAULT = ("/eos/user/v/vslokenb/vbs_semilep/sensitivities/VBSfit/"
           "plots_run2/impacts_run2_combined")


def main():
    args = sys.argv[1:]
    total = None
    if "--total" in args:
        i = args.index("--total")
        total = int(args[i + 1])
        del args[i:i + 2]
    d = args[0] if args else DEFAULT
    os.chdir(d)

    allfits = sorted(glob.glob("higgsCombine_paramFit_Test_*.root"),
                     key=os.path.getmtime)
    init = glob.glob("higgsCombine_initialFit_Test.MultiDimFit.mH*.root")
    t0 = os.path.getmtime(init[0]) if init else None
    if t0 is None:
        sys.exit("no initial-fit file yet -- the scan has not started")
    # Only fits written AFTER this scan's initial fit count: files left over
    # from an earlier run in the same directory are not progress.
    done = [f for f in allfits if os.path.getmtime(f) > t0]
    stale = len(allfits) - len(done)
    if stale:
        print(f"[note] {stale} paramFit file(s) predate this scan's initial "
              f"fit (leftovers from an earlier run) -- not counted")

    if total is None:
        # Child process with the stack raised: the 48-channel workspace's
        # expression tree overflows the default 8MB stack (same segfault as
        # text2workspace), and a crash here must not take the script down.
        import subprocess
        code = ("import ROOT; ROOT.gErrorIgnoreLevel = ROOT.kFatal; "
                "f = ROOT.TFile.Open('workspace.root'); "
                "print(f.Get('w').genobj('ModelConfig')"
                ".GetNuisanceParameters().getSize())")
        res = subprocess.run(
            ["bash", "-c", "ulimit -s unlimited 2>/dev/null || "
             "ulimit -s 65532 2>/dev/null; python3 -c \"$0\"", code],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        try:
            total = int(res.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError):
            sys.exit("could not read the nuisance count from workspace.root "
                     f"(child exit {res.returncode}); rerun with --total N")
        print(f"total nuisances in workspace: {total} (approximate: "
              f"combineTool scans these plus any floating rateParams)")

    n = len(done)
    now = time.time()
    el = (now - t0) / 3600.0
    print(f"scan running for {el:.1f} h; {n}/{total} nuisance fits finished "
          f"({100.0 * n / max(total, 1):.0f}%)")
    if n == 0:
        print("none finished yet -- cannot extrapolate")
        return
    rate = n / el
    left = max(total - n, 0)
    print(f"overall rate {rate:.1f} fits/h  ->  ETA ~ {left / rate:.1f} h "
          f"({time.strftime('%a %H:%M', time.localtime(now + 3600 * left / rate))} local)")
    # Recent rate (last 10% of finished fits, >= 10) catches slowdowns/speedups
    k = max(10, n // 10)
    if n > k:
        span = (os.path.getmtime(done[-1]) - os.path.getmtime(done[-k - 1])) / 3600.0
        if span > 0:
            r2 = k / span
            print(f"recent rate  {r2:.1f} fits/h  ->  ETA ~ {left / r2:.1f} h")


if __name__ == "__main__":
    main()
