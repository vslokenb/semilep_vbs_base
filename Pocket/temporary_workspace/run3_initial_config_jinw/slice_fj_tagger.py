#!/usr/bin/env python3
"""
Slice 4D fatjet tagger histograms (score × pt × abseta × msoftdrop) into
1D score distributions for each bin of pt, abseta, and msoftdrop,
integrating over the remaining kinematic dimensions.

Output: fj_tagger.coffea in the same directory as the input file.
"""
import argparse
import os
from collections import defaultdict

import cloudpickle as pickle
import lz4.frame


def fmt_val(v):
    """Format a float bin edge as a string safe for use in histogram names."""
    if v == int(v):
        return str(int(v))
    return str(v).replace('.', 'p')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True,
                        help='Path to input .coffea file (lz4+cloudpickle)')
    args = parser.parse_args()

    output_path = os.path.join(os.path.dirname(os.path.abspath(args.input)), 'fj_tagger_gen_match.coffea')

    print(f"Loading {args.input} ...")
    with lz4.frame.open(args.input, 'rb') as f:
        data = pickle.load(f)

    vars_ = data['variables']

    # (output_prefix, input_hist_key, object, tagger_score_axis_name)
    taggers = [
        ('fj_WvsQCD',   'fj_WvsQCD_pt_eta', 'candidate_boost', 'candidate_boost.particleNetWithMass_WvsQCD'),
        ('fj_ZvsQCD',   'fj_ZvsQCD_pt_eta', 'candidate_boost', 'candidate_boost.particleNetWithMass_ZvsQCD'),
        ('fj_XqqVsQCD', 'fj_XqqVsQCD_pt_eta', 'candidate_boost', 'candidate_boost.particleNet_XqqVsQCD'),
        ('fj_matched_WvsQCD',   'fj_matched_WvsQCD_pt_eta', 'candidate_boost_matched',   'candidate_boost_matched.particleNetWithMass_WvsQCD'),
        ('fj_matched_ZvsQCD',   'fj_matched_ZvsQCD_pt_eta', 'candidate_boost_matched',   'candidate_boost_matched.particleNetWithMass_ZvsQCD'),
        ('fj_matched_XqqVsQCD', 'fj_matched_XqqVsQCD_pt_eta', 'candidate_boost_matched', 'candidate_boost_matched.particleNet_XqqVsQCD'),
        ('fj_unmatched_WvsQCD',   'fj_unmatched_WvsQCD_pt_eta', 'candidate_boost_unmatched',   'candidate_boost_unmatched.particleNetWithMass_WvsQCD'),
        ('fj_unmatched_ZvsQCD',   'fj_unmatched_ZvsQCD_pt_eta', 'candidate_boost_unmatched',   'candidate_boost_unmatched.particleNetWithMass_ZvsQCD'),
        ('fj_unmatched_XqqVsQCD', 'fj_unmatched_XqqVsQCD_pt_eta', 'candidate_boost_unmatched', 'candidate_boost_unmatched.particleNet_XqqVsQCD'),
    ]

    # For each slicing dimension: (label, axis_name, axes_to_integrate_over)
    slice_dims = [
        ('pt',  'pt',
                ('abseta', 'msoftdrop')),
        ('eta', 'abseta',
                ('pt',    'msoftdrop')),
        ('msd', 'msoftdrop',
                ('pt',    'abseta')),
    ]

    new_vars = {}

    for prefix, src_key, obj, _ in taggers:
        if src_key not in vars_.keys(): continue

        src = vars_[src_key]

        # Retrieve bin edges from the first available Hist object
        first_h = next(iter(next(iter(src.values())).values()))

        for dim_label, ax_s, others in slice_dims:
            slice_ax = obj+'.'+ax_s
            other_axes = [obj+'.'+a for a in others]
            edges = first_h.axes[slice_ax].edges
            n_bins = len(edges) - 1

            for i in range(n_bins):
                lo, hi = edges[i], edges[i + 1]
                name = f"{prefix}_slice_{dim_label}_{fmt_val(lo)}to{fmt_val(hi)}"
                print(f"  {name}")

                out = defaultdict(dict)
                for dataset, subsamples in src.items():
                    for subsample, h in subsamples.items():
                        out[dataset][subsample] = h[{
                            slice_ax: slice(i, i + 1, sum),
                            **{ax: sum for ax in other_axes},
                        }]
                new_vars[name] = out

    out_data = dict(data)
    out_data['variables'] = new_vars

    print(f"\nSaving {len(new_vars)} histograms to {output_path} ...")
    with lz4.frame.open(output_path, 'wb') as f:
        pickle.dump(out_data, f)
    print("Done.")


if __name__ == '__main__':
    main()
