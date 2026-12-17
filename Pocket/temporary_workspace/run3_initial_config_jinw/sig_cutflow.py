#!/usr/bin/env python3
"""
Signal cutflow and efficiency tables from PocketCoffea coffea output files.

Reads all output_*.coffea files in --inputdir and groups signals as:
  ssWW             : ssWW*
  osWW             : osWW*
  WZ               : WZ*
  EWK W(lv)V(jj)   : all signals combined

Writes four files into --inputdir:
  cutflow_signal.txt       absolute yields, non-gen categories
  cutflow_signal_gen.txt   absolute yields, gen_ categories
  efficiency_signal.txt    yield / initial, non-gen categories
  efficiency_signal_gen.txt yield / initial, gen_ categories
"""
import argparse
import glob
import os
import coffea.util

LUMI_DEFAULT = 26670.0  # pb^-1

CATEGORY_LABELS = {
    "resolved_jet":     "resolved 4j, 0fj",
    "gen_resolved_jet": "gen resolved 4j, 0fj",
    "boosted_jet":      "boosted 1fj",
    "gen_boosted_jet":  "gen boosted 1fj",
}

GROUPS = ["ssWW", "osWW", "WZ", "EWK W(lv)V(jj)"]


def classify_process(proc_name):
    if proc_name.startswith("ssWW"):
        return "ssWW"
    if proc_name.startswith("osWW"):
        return "osWW"
    if proc_name.startswith("WZ"):
        return "WZ"
    return None


def fmt_cutflow(v):
    if v is None:
        return "-"
    return f"{v:,.2f}"


def fmt_eff(v):
    if v is None:
        return "-"
    return f"{v:.4e}"


def render_table(row_names, col_names, data, cell_fmt_fn):
    # row_names / data may contain None entries which render as horizontal separators
    real_names = [n for n in row_names if n is not None]
    real_data  = [r for n, r in zip(row_names, data) if n is not None]
    str_rows = [[cell_fmt_fn(v) for v in row] for row in real_data]
    col_w = [max(len(cn), max((len(r[j]) for r in str_rows), default=0))
             for j, cn in enumerate(col_names)]
    row_label_w = max(len(n) for n in [""] + real_names)
    sep = "+" + "+".join("-" * (w + 2) for w in [row_label_w] + col_w) + "+"

    def line(label, vals):
        s = "| " + label.ljust(row_label_w) + " |"
        for v, w in zip(vals, col_w):
            s += " " + v.rjust(w) + " |"
        return s

    out = [sep, line("", col_names), sep]
    str_iter = iter(str_rows)
    for name in row_names:
        if name is None:
            out.append(sep)
        else:
            out.append(line(name, next(str_iter)))
    out.append(sep)
    return "\n".join(out)


def _group_cats(cats):
    """Split cats into (intro, resolved, boosted) preserving original order within each group."""
    intro, resolved, boosted = [], [], []
    for c in cats:
        label = CATEGORY_LABELS.get(c, c)
        if "resolved" in label:
            resolved.append(c)
        elif "boosted" in label:
            boosted.append(c)
        else:
            intro.append(c)
    return intro, resolved, boosted


def write_tables(cats, suffix, initial, sumw_acc, outdir):
    intro, resolved, boosted = _group_cats(cats)

    # Build ordered sequence with None as separator sentinel
    ordered = intro[:]
    if resolved or boosted:
        ordered.append(None)
    ordered.extend(resolved)
    if resolved and boosted:
        ordered.append(None)
    ordered.extend(boosted)

    # Prepend the fixed "initial" row (no separator before it)
    all_cats_ordered = [None if c is None else c for c in ordered]

    def build_rows(value_fn):
        rows = [value_fn(None)]        # initial row
        for c in all_cats_ordered:
            if c is None:
                rows.append(None)     # separator
            else:
                rows.append(value_fn(c))
        return rows

    row_names = ["initial"] + [None if c is None else CATEGORY_LABELS.get(c, c)
                                for c in all_cats_ordered]

    cf_rows = build_rows(lambda c: [initial[g] for g in GROUPS]
                         if c is None else [sumw_acc[g][c] for g in GROUPS])
    cf_table = render_table(row_names, GROUPS, cf_rows, fmt_cutflow)
    cf_path = os.path.join(outdir, f"cutflow_signal{suffix}.txt")
    with open(cf_path, "w") as f:
        f.write(cf_table + "\n")
    print(f"Cutflow  -> {cf_path}")
    print(cf_table)

    def eff_row(c):
        if c is None:
            return [1.0 if initial[g] > 0 else None for g in GROUPS]
        return [sumw_acc[g][c] / initial[g] if initial[g] > 0 else None for g in GROUPS]

    eff_rows = [eff_row(None)] + [None if c is None else eff_row(c) for c in all_cats_ordered]
    eff_table = render_table(row_names, GROUPS, eff_rows, fmt_eff)
    eff_path = os.path.join(outdir, f"efficiency_signal{suffix}.txt")
    with open(eff_path, "w") as f:
        f.write(eff_table + "\n")
    print(f"Efficiency -> {eff_path}")
    print(eff_table)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputdir", required=True,
                        help="Directory containing output_*.coffea files")
    parser.add_argument("--lumi", type=float, default=LUMI_DEFAULT,
                        help=f"Luminosity in pb^-1 (default: {LUMI_DEFAULT})")
    args = parser.parse_args()

    coffea_files = sorted(glob.glob(os.path.join(args.inputdir, "output_*.coffea")))
    if not coffea_files:
        print(f"No output_*.coffea files found in {args.inputdir}")
        return

    all_cats = None
    initial  = {g: 0.0 for g in GROUPS}
    sumw_acc = None

    for fpath in coffea_files:
        try:
            f = coffea.util.load(fpath)
        except Exception as e:
            print(f"[warn] could not load {fpath}: {e}")
            continue

        if all_cats is None:
            all_cats = list(f["sumw"].keys())
            sumw_acc = {g: {cat: 0.0 for cat in all_cats} for g in GROUPS}

        for dataset_key, meta in f["datasets_metadata"]["by_dataset"].items():
            proc_name = meta["sample"]
            group = classify_process(proc_name)
            if group is None:
                continue

            xsec_lumi = float(meta["xsec"]) * args.lumi
            initial[group] += xsec_lumi
            initial["EWK W(lv)V(jj)"] += xsec_lumi

            for cat in all_cats:
                try:
                    val = float(f["sumw"][cat][dataset_key][proc_name]["nominal"])
                except (KeyError, TypeError):
                    val = 0.0
                sumw_acc[group][cat] += val
                sumw_acc["EWK W(lv)V(jj)"][cat] += val

    if all_cats is None:
        print("No valid coffea files loaded.")
        return

    print(f"\nLoaded {len(coffea_files)} coffea file(s), lumi = {args.lumi:.0f} pb^-1")
    print(f"Categories: {all_cats}\n")

    non_gen = [c for c in all_cats if not c.startswith("gen_")]
    gen     = [c for c in all_cats if c.startswith("gen_")]

    print("=== Non-gen categories ===")
    write_tables(non_gen, "", initial, sumw_acc, args.inputdir)
    print("\n=== Gen categories ===")
    write_tables(gen, "_gen", initial, sumw_acc, args.inputdir)


if __name__ == "__main__":
    main()
