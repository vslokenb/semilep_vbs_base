#!/usr/bin/env python3
"""
plot_stacked_lumi.py -- run plot_stacked.py with an overridden luminosity
label (e.g. the Run-2 "138 fb-1") without modifying plot_stacked.py itself.

  python3 python/plot_stacked_lumi.py --lumi-label "138 fb$^{-1}$ (13 TeV)" \
      --rootfile plots_run2/histograms_run2_plotonly.root \
      --outdir plots_run2/stacked --blind-above 0

Every argument except --lumi-label is forwarded to plot_stacked.main()
unchanged. The override works by rebinding plot_stacked's module-level
lumi-label string(s) before main() runs; if the script turns out to hardcode
its label inline instead of in a module constant, this aborts with a clear
message rather than silently plotting the wrong label.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_stacked

DEFAULT_LABEL = "138 fb$^{-1}$ (13 TeV)"


def main():
    label = DEFAULT_LABEL
    argv = []
    it = iter(sys.argv[1:])
    for a in it:
        if a == "--lumi-label":
            label = next(it, DEFAULT_LABEL)
        elif a.startswith("--lumi-label="):
            label = a.split("=", 1)[1]
        else:
            argv.append(a)

    hit = []
    for name in dir(plot_stacked):
        val = getattr(plot_stacked, name)
        if isinstance(val, str) and "LUMI" in name.upper() and "fb" in val:
            setattr(plot_stacked, name, label)
            hit.append(f"{name} ({val!r} -> {label!r})")
    if not hit:
        raise SystemExit(
            "ERROR: plot_stacked.py has no module-level lumi-label string "
            "to override\n       (no str attribute with 'LUMI' in its name "
            "containing 'fb').\n       Its label is hardcoded inline -- it "
            "needs a real --lumi-label argument\n       added in "
            "plot_stacked.py itself.")
    for h in hit:
        print(f"  lumi label override: {h}")

    sys.argv = [sys.argv[0]] + argv
    plot_stacked.main()


if __name__ == "__main__":
    main()
