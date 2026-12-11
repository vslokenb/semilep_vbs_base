#!/usr/bin/env python3
"""
scan_btag_ttbar.py -- every b-tag uncertainty on the TTbar templates, channel
by channel, exactly as the fit sees them.

Input is a datacard (the templates are then the ones its shapes lines resolve
to, with the year-tagged names the fit uses, on the fit binning) or a
histogram ROOT file (raw names, every channel directory in the file).

Per (nuisance, channel), for the TTbar column:
  card       what the card's row says for that column ('1', '-', a scale)
  yield      signed nominal integral
  kUp/kDn    Up/Down integral over nominal -- the normalization kappas combine
             extracts from the templates
  shapeUp/Dn largest per-bin deviation once the normalization is divided out:
             (var_i/sum var) / (nom_i/sum nom) - 1 -- the pure shape effect
  maxUp/Dn   largest per-bin |var_i/nom_i - 1|
  d/stat     largest |var_i - nom_i| / (MC-stat error of nom_i). Below 1
             everywhere the variation is inside the MC-stat band of the
             template (reweighting variations share the events with the
             nominal, so this is a conservative yardstick)
  same       bins where Up and Down move the SAME way, out of the bins moved
  zero       bins with nominal > 0 where Up or Down is <= 0 (combine's
             vertical morphing goes to 0 linearly there, a log-normal tensor
             such as rabbit's has to clamp)
Flags: NULL (no effect at all), ONESIDED (both kappas on the same side of 1),
SAMESIGN (most moved bins same-sign), ZERO, LARGE (a bin moves by more than
--large AND above MC stat), BELOWSTAT (never above the MC-stat error),
UNUSED (template present, card gives '-' or has no such row), MISSING (card
uses it, template absent).

Run in the combine area after cmsenv:
  python3 python/scan_btag_ttbar.py cards_cr_2018/combined/datacard.txt
  python3 python/scan_btag_ttbar.py cards_cr_2018/resolved_mu/datacard.txt --bins
  python3 python/scan_btag_ttbar.py histograms/histograms_cr_2018.root
  python3 python/scan_btag_ttbar.py cards_cr_2018/combined/datacard.txt \
      --syst '(?i)btag' --proc TTbar --csv btag_ttbar_2018.csv
"""
import argparse
import fnmatch
import os
import re
import sys

import numpy as np

SHAPE_KINDS = ("shape", "shapeN", "shapeN2", "shape?", "shapeU")
NORM_KINDS = ("lnN", "lnU")


# ---------------------------------------------------------------------------
# ROOT access

_ROOT = None


def root():
    global _ROOT
    if _ROOT is None:
        import ROOT
        ROOT.gROOT.SetBatch(True)
        ROOT.gErrorIgnoreLevel = ROOT.kWarning
        # EOS fuse: no redirect to a possibly stale xrootd view
        ROOT.gEnv.SetValue("TFile.CrossProtocolRedirects", 0)
        _ROOT = ROOT
    return _ROOT


class Files:
    def __init__(self):
        self.open = {}

    def get(self, path):
        if path not in self.open:
            f = root().TFile.Open(path)
            if not f or f.IsZombie():
                sys.exit(f"ERROR: cannot open {path}")
            self.open[path] = f
        return self.open[path]

    def hist(self, path, key):
        """(values, errors) of a TH1, without under/overflow; None if absent."""
        h = self.get(path).Get(key)
        if not h or not h.InheritsFrom("TH1"):
            return None
        n = h.GetNbinsX()
        return (np.array([h.GetBinContent(i) for i in range(1, n + 1)], dtype=float),
                np.array([h.GetBinError(i) for i in range(1, n + 1)], dtype=float))

    def keys(self, path, directory):
        d = self.get(path).Get(directory) if directory else self.get(path)
        if not d or not d.InheritsFrom("TDirectory"):
            return []
        return sorted({k.GetName() for k in d.GetListOfKeys()})


# ---------------------------------------------------------------------------
# datacard

def parse_card(path):
    shapes, binrows, procrows, nuis = [], [], [], []
    for raw in open(path):
        line = raw.split("#")[0].strip()
        if not line or line.startswith("-"):
            continue
        t = line.split()
        if t[0] in ("imax", "jmax", "kmax", "observation", "rate"):
            continue
        if t[0] == "shapes":
            shapes.append(t[1:])
        elif t[0] == "bin":
            binrows.append(t[1:])
        elif t[0] == "process":
            procrows.append(t[1:])
        elif len(t) >= 3 and t[1] in SHAPE_KINDS + NORM_KINDS:
            nuis.append((t[0], t[1], t[2:]))
    if len(binrows) < 2 or len(procrows) < 2:
        sys.exit(f"ERROR: no bin/process block in {path}")

    def numeric(row):
        try:
            [int(x) for x in row]
            return True
        except ValueError:
            return False

    names = procrows[1] if numeric(procrows[0]) else procrows[0]
    return dict(channels=binrows[0], cols=list(zip(binrows[1], names)),
                shapes=shapes, nuis=nuis, dir=os.path.dirname(os.path.abspath(path)))


def resolve(card, proc, chan, syst=None):
    """(file, key) the card's shapes lines give for proc/chan[/syst]."""
    best, score = None, -1
    for s in card["shapes"]:
        if fnmatch.fnmatchcase(proc, s[0]) and fnmatch.fnmatchcase(chan, s[1]):
            sc = 2 * (s[0] != "*") + (s[1] != "*")
            if sc > score:
                best, score = s, sc
    if best is None or len(best) < 4:
        return None, None
    pat = best[3] if syst is None else (best[4] if len(best) > 4 else None)
    if pat is None:
        return None, None
    key = (pat.replace("$CHANNEL", chan).replace("$PROCESS", proc)
              .replace("$SYSTEMATIC", syst or "").replace("$MASS", "125"))
    path = best[2]
    if not os.path.isabs(path):
        path = os.path.join(card["dir"], path)
    return path, key


# ---------------------------------------------------------------------------
# metrics

def metrics(nom, err, up, dn, args):
    n_sum, u_sum, d_sum = nom.sum(), up.sum(), dn.sum()
    pos = nom > 0
    out = dict(yield_=n_sum,
               kup=u_sum / n_sum if n_sum else np.nan,
               kdn=d_sum / n_sum if n_sum else np.nan)

    def rel(v):
        r = np.full_like(nom, np.nan)
        r[pos] = v[pos] / nom[pos] - 1.0
        return r

    def shape(v, vs):
        r = np.full_like(nom, np.nan)
        if vs > 0 and n_sum > 0:
            r[pos] = (v[pos] / vs) / (nom[pos] / n_sum) - 1.0
        return r

    ru, rd = rel(up), rel(dn)
    su, sd = shape(up, u_sum), shape(dn, d_sum)
    out["rel_up"], out["rel_dn"] = ru, rd
    out["maxup"] = np.nanmax(np.abs(ru)) if pos.any() else np.nan
    out["maxdn"] = np.nanmax(np.abs(rd)) if pos.any() else np.nan
    out["shapeup"] = np.nanmax(np.abs(su)) if pos.any() else np.nan
    out["shapedn"] = np.nanmax(np.abs(sd)) if pos.any() else np.nan
    ok = pos & (err > 0)
    dstat = np.zeros_like(nom)
    dstat[ok] = np.maximum(np.abs(up - nom), np.abs(dn - nom))[ok] / err[ok]
    out["dstat_bins"] = dstat
    out["dstat"] = dstat.max() if ok.any() else np.nan
    du, dd = up - nom, dn - nom
    tol = args.null_tol * max(abs(n_sum), 1e-12)
    moved = (np.abs(du) > tol) | (np.abs(dd) > tol)
    same = moved & (du * dd > 0)
    out["nmoved"], out["nsame"] = int(moved.sum()), int(same.sum())
    out["zero"] = int((pos & ((up <= 0) | (dn <= 0))).sum())
    out["nbins"] = len(nom)

    flags = []
    if not moved.any():
        flags.append("NULL")
    else:
        if (out["kup"] - 1) * (out["kdn"] - 1) > 0 and \
                min(abs(out["kup"] - 1), abs(out["kdn"] - 1)) > args.null_tol:
            flags.append("ONESIDED")
        if out["nsame"] > out["nmoved"] / 2:
            flags.append("SAMESIGN")
        if out["zero"]:
            flags.append("ZERO")
        big = pos & ((np.abs(np.nan_to_num(ru)) > args.large) |
                     (np.abs(np.nan_to_num(rd)) > args.large)) & (dstat > 1)
        if big.any():
            flags.append("LARGE")
        if np.isfinite(out["dstat"]) and out["dstat"] < 1:
            flags.append("BELOWSTAT")
    out["flags"] = flags
    return out


# ---------------------------------------------------------------------------
# collecting the entries to scan

def entries_from_card(card_path, args, F):
    card = parse_card(card_path)
    proc_re = re.compile(args.proc)
    syst_re = re.compile(args.syst)
    procs = sorted({p for _, p in card["cols"] if proc_re.fullmatch(p)})
    if not procs:
        sys.exit(f"ERROR: no process matching {args.proc!r} in {card_path}; "
                 f"processes: {sorted({p for _, p in card['cols']})}")
    out, used = [], set()
    for name, kind, vals in card["nuis"]:
        if not syst_re.search(name):
            continue
        for (chan, proc), v in zip(card["cols"], vals):
            if proc not in procs:
                continue
            e = dict(syst=name, kind=kind, chan=chan, proc=proc, card=v)
            if v != "-":
                used.add((chan, proc, name))
            # resolved for '-' columns too: a template the card dropped
            # (make_datacards' integral checks) is still worth seeing
            e["src"] = None if kind in NORM_KINDS else resolve(card, proc, chan, name)
            e["nom_src"] = resolve(card, proc, chan)
            out.append(e)
    # templates present for these processes but not used by any card row
    for chan in card["channels"]:
        for proc in procs:
            path, key = resolve(card, proc, chan)
            if path is None:
                continue
            directory, _, base = key.rpartition("/")
            prefix = base + "_"
            raw = {k[len(prefix):-2] for k in F.keys(path, directory)
                   if k.startswith(prefix) and k.endswith("Up")}
            card_names = {n for n, _, _ in card["nuis"]}
            for s in sorted(raw):
                if not syst_re.search(s) or (chan, proc, s) in used:
                    continue
                if s in card_names:
                    continue  # a row exists and gives '-': already listed
                # the raw name of a year/group-tagged nuisance the card has
                if any(n.startswith(s + "_") for n in card_names):
                    continue
                out.append(dict(syst=s, kind="shape", chan=chan, proc=proc,
                                card="(no row)",
                                src=(path, f"{directory}/{prefix}{s}" if directory
                                     else f"{prefix}{s}"),
                                nom_src=(path, key)))
    return out


def entries_from_histfile(path, args, F):
    proc_re = re.compile(args.proc)
    syst_re = re.compile(args.syst)
    out = []
    for chan in F.keys(path, ""):
        keys = F.keys(path, chan)
        if not keys:
            continue
        procs = [k for k in keys if proc_re.fullmatch(k)]
        for proc in procs:
            prefix = proc + "_"
            for k in keys:
                if k.startswith(prefix) and k.endswith("Up"):
                    s = k[len(prefix):-2]
                    if syst_re.search(s):
                        out.append(dict(syst=s, kind="shape", chan=chan, proc=proc,
                                        card="", src=(path, f"{chan}/{prefix}{s}"),
                                        nom_src=(path, f"{chan}/{proc}")))
    if not out:
        sys.exit(f"ERROR: no {args.proc!r} templates matching {args.syst!r} in {path}")
    return out


# ---------------------------------------------------------------------------

def fmt(x, f="{:7.3f}"):
    return " " * len(f.format(0.0)) if x is None or not np.isfinite(x) else f.format(x)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="datacard.txt, or a histogram .root file")
    ap.add_argument("--proc", default="TTbar",
                    help="process regex, full match (default TTbar)")
    ap.add_argument("--syst", default=r"(?i)btag",
                    help="nuisance regex, searched (default '(?i)btag')")
    ap.add_argument("--channels", default=None,
                    help="channel regex to restrict to (searched)")
    ap.add_argument("--large", type=float, default=0.2,
                    help="per-bin |var/nom - 1| above this (and above MC stat) is LARGE")
    ap.add_argument("--null-tol", type=float, default=1e-6,
                    help="relative change below which a variation counts as no change")
    ap.add_argument("--bins", action="store_true",
                    help="print the per-bin Up/Down ratios for every entry")
    ap.add_argument("--csv", default=None, help="write one row per (nuisance, channel)")
    args = ap.parse_args()

    F = Files()
    if args.input.endswith(".root"):
        entries = entries_from_histfile(args.input, args, F)
    else:
        entries = entries_from_card(args.input, args, F)
    if args.channels:
        entries = [e for e in entries if re.search(args.channels, e["chan"])]

    rows = []
    for e in entries:
        r = dict(e)
        r["flags"] = []
        nom = F.hist(*e["nom_src"]) if e["nom_src"][0] else None
        if nom is None:
            r["flags"] = ["NO-NOMINAL"]
            rows.append(r)
            continue
        if e["kind"] in NORM_KINDS:
            r["yield_"] = nom[0].sum()
            r["flags"] = ["lnN"] if e["card"] != "-" else ["UNUSED"]
            rows.append(r)
            continue
        unused = e["card"] in ("-", "(no row)")
        path, key = e["src"] if e["src"] else (None, None)
        up = F.hist(path, key + "Up") if path else None
        dn = F.hist(path, key + "Down") if path else None
        if up is None or dn is None:
            r["yield_"] = nom[0].sum()
            r["flags"] = ["UNUSED"] if unused else ["MISSING"]
            rows.append(r)
            continue
        if len(up[0]) != len(nom[0]) or len(dn[0]) != len(nom[0]):
            r["flags"] = ["BINNING"]
            rows.append(r)
            continue
        r.update(metrics(nom[0], nom[1], up[0], dn[0], args))
        if unused:
            r["flags"] = ["UNUSED"] + r["flags"]
        r["nom"], r["up"], r["dn"] = nom[0], up[0], dn[0]
        rows.append(r)

    # ---- per nuisance, per channel
    by_syst = {}
    for r in rows:
        by_syst.setdefault(r["syst"], []).append(r)
    print(f"{args.input}: {len(by_syst)} nuisances matching {args.syst!r} on "
          f"{args.proc!r}, {len(rows)} (nuisance, channel) entries")
    hdr = (f"    {'channel':30s} {'card':>8s} {'yield':>10s} {'kUp':>7s} {'kDn':>7s} "
           f"{'shapeUp':>7s} {'shapeDn':>7s} {'maxUp':>7s} {'maxDn':>7s} "
           f"{'d/stat':>7s} {'same':>7s} {'zero':>4s}  flags")
    for s in sorted(by_syst):
        rs = by_syst[s]
        sc = [r for r in rs if "kup" in r and "UNUSED" not in r["flags"]]
        tot_n = sum(r["yield_"] for r in sc)
        tot_u = sum(r["kup"] * r["yield_"] for r in sc)
        tot_d = sum(r["kdn"] * r["yield_"] for r in sc)
        kinds = sorted({r["kind"] for r in rs})
        print("\n" + "=" * 120)
        line = f"{s}  [{','.join(kinds)}]"
        if tot_n:
            line += (f"   all {len(sc)} channels: kUp {tot_u / tot_n:.4f}  "
                     f"kDn {tot_d / tot_n:.4f}")
        print(line)
        print(hdr)
        for r in sorted(rs, key=lambda r: r["chan"]):
            if "kup" not in r:
                print(f"    {r['chan']:30s} {r['card']:>8s} "
                      f"{fmt(r.get('yield_'), '{:10.1f}')} {'':63s}   "
                      + " ".join(r["flags"]))
                continue
            print(f"    {r['chan']:30s} {r['card']:>8s} {r['yield_']:10.1f} "
                  f"{fmt(r['kup'], '{:7.4f}')} {fmt(r['kdn'], '{:7.4f}')} "
                  f"{fmt(r['shapeup'])} {fmt(r['shapedn'])} "
                  f"{fmt(r['maxup'])} {fmt(r['maxdn'])} {fmt(r['dstat'], '{:7.2f}')} "
                  f"{r['nsame']:3d}/{r['nmoved']:<3d} {r['zero']:4d}  "
                  + " ".join(r["flags"]))
            if args.bins:
                print(f"      {'bin':>4s} {'nom':>10s} {'+-stat':>9s} {'Up/nom':>8s} "
                      f"{'Dn/nom':>8s} {'d/stat':>7s}")
                errs = F.hist(*r["nom_src"])[1]
                for i in range(r["nbins"]):
                    print(f"      {i + 1:4d} {r['nom'][i]:10.3f} {errs[i]:9.3f} "
                          f"{fmt(r['rel_up'][i] + 1, '{:8.4f}')} "
                          f"{fmt(r['rel_dn'][i] + 1, '{:8.4f}')} "
                          f"{r['dstat_bins'][i]:7.2f}")

    # ---- flag summary
    print("\n" + "=" * 120)
    print("flag summary (nuisance: channels)")
    seen = False
    for flag in ("MISSING", "NO-NOMINAL", "BINNING", "ZERO", "LARGE", "ONESIDED",
                 "SAMESIGN", "NULL", "BELOWSTAT", "UNUSED"):
        hit = {}
        for r in rows:
            if flag in r["flags"]:
                hit.setdefault(r["syst"], []).append(r["chan"])
        if not hit:
            continue
        seen = True
        print(f"  {flag}:")
        for s in sorted(hit):
            print(f"    {s}: {', '.join(sorted(hit[s]))}")
    if not seen:
        print("  none")

    if args.csv:
        with open(args.csv, "w") as fh:
            fh.write("nuisance,kind,channel,process,card,yield,kUp,kDown,shapeUp,"
                     "shapeDown,maxUp,maxDown,d_over_stat,same_sign_bins,moved_bins,"
                     "zero_bins,flags\n")
            for r in rows:
                g = lambda k: f"{r[k]:.6g}" if k in r and np.isfinite(r[k]) else ""
                fh.write(f"{r['syst']},{r['kind']},{r['chan']},{r['proc']},{r['card']},"
                         f"{g('yield_')},{g('kup')},{g('kdn')},{g('shapeup')},"
                         f"{g('shapedn')},{g('maxup')},{g('maxdn')},{g('dstat')},"
                         f"{r.get('nsame', '')},{r.get('nmoved', '')},{r.get('zero', '')},"
                         f"{' '.join(r['flags'])}\n")
        print(f"\nwrote {args.csv}")


if __name__ == "__main__":
    main()
