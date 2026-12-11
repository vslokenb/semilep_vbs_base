#!/usr/bin/env python3
"""
v28_inputs.py -- read v28 PocketCoffea outputs (multi-sample
output_all.coffea files) for the VBSfit pipeline.

WHY THIS MODULE EXISTS
----------------------
The v28 production (see V28_COMBINE_HANDOFF.md) differs from the old
per-sample files in three ways the pipeline's loaders must handle:

  1. MULTI-SAMPLE FILES. `--process-separately` was NOT used: one
     <stage>_<YEAR>_<GROUP>/output_all.coffea holds every sample of that
     group-year, and several processes in the inputs YAML point at the SAME
     file. A loader that iterates whatever samples it finds in the file
     would silently absorb a process's groupmates; the sample must be
     selected BY NAME: o["variables"][hist][<sample>][<dataset>].
  2. A SECOND NESTING LEVEL. Under each sample sit dataset keys
     (sample_year[_Era]); data eras must be summed, and nothing may ever be
     summed across years (handoff section 4.2 pitfall -- the per-year
     inputs YAMLs from make_inputs_from_manifest.py enforce this, and this
     module additionally guards on the dataset-name year suffix).
  3. SHARED FILES ARE EXPENSIVE. ~10-30 processes per file means a naive
     per-process coffea.util.load() would re-read a multi-GB file dozens of
     times per pass. Loads are cached (small LRU; V28_CACHE_SIZE env var).

Variation handling: labels are read per sample ('nominal', '<family>Up',
'<family>Down') and converted to arrays BEFORE any cross-sample merging, so
the handoff's axes-not-mergable trap (top_pt_reweight exists only on TT) is
avoided by construction -- samples never have their hist axes merged.

INTEGRATION (the one patch that covers every --config consumer)
---------------------------------------------------------------
make_histograms.py's load_process_hists() is the chokepoint through which
make_histograms.py, make_datacards.py (via the histfile it produces),
make_histograms_kinematics.py, plot_cr_closure.py and plot_qvg_postfit.py
all read coffea files. Delegate to this module when the file is a v28
output, keeping the old path for legacy per-sample files:

    # at the top of make_histograms.py
    from v28_inputs import is_v28_file, load_process_hists_v28

    # inside load_process_hists(flist, proc, var_name, cat, ...):
    if any(is_v28_file(f) for f in flist):
        return load_process_hists_v28(flist, proc, var_name, cat,
                                      year=YEAR_OF_THIS_CONFIG)
    ... existing legacy code ...

load_process_hists_v28 returns the same contract the pipeline already
consumes downstream (cf. plot_cr_closure._merge_group):

    { 'nominal': (values, variances, edges),
      '<family>Up': (...), '<family>Down': (...), ... }

Pass `year` from the config's single year key so the dataset-year guard is
active; omit it and every dataset under the sample is summed (with a loud
warning if more than one year is detected).

Self-test (no coffea needed; fakes mimic hist.Hist indexing):

    python3 v28_inputs.py --selftest
"""
import os
import re
import sys
from collections import OrderedDict

import numpy as np

# ---------------------------------------------------------------------------
# cached coffea loading
# ---------------------------------------------------------------------------

_CACHE = OrderedDict()
_CACHE_SIZE = int(os.environ.get("V28_CACHE_SIZE", "3"))


def is_v28_file(path):
    """v28 outputs are always named output_all.coffea (one per group-year)."""
    return os.path.basename(str(path)) == "output_all.coffea"


def load_output(path):
    """coffea.util.load with a small LRU cache.

    Many processes share one output_all.coffea; without the cache each pass
    would deserialize the same multi-GB file once per process. The cache is
    deliberately small (these objects are large): V28_CACHE_SIZE, default 3,
    is plenty because the pipeline iterates processes file-by-file in config
    order and the per-year config groups same-file processes together.
    """
    path = os.path.abspath(path)
    if path in _CACHE:
        _CACHE.move_to_end(path)
        return _CACHE[path]
    from coffea.util import load  # imported lazily: selftest runs without it
    out = load(path)
    _CACHE[path] = out
    while len(_CACHE) > _CACHE_SIZE:
        _CACHE.popitem(last=False)
    return out


def clear_cache():
    _CACHE.clear()


# ---------------------------------------------------------------------------
# sample / dataset / variation access
# ---------------------------------------------------------------------------

_YEAR_RX = re.compile(r"_(\d{4}(?:_(?:Pre|Post)VFP)?)(?:_[A-Z][A-Za-z0-9]*)?$")


def dataset_year(dataset, sample):
    """Year carried by a dataset key (sample_year[_Era]), or None."""
    tail = dataset[len(sample):] if dataset.startswith(sample) else dataset
    m = _YEAR_RX.search(tail)
    return m.group(1) if m else None


def select_datasets(by_dataset, sample, year=None):
    """Dataset keys under one sample, optionally filtered to one year."""
    keys = sorted(by_dataset)
    if year is None:
        years = {dataset_year(d, sample) for d in keys}
        if len(years - {None}) > 1:
            print(f"  [v28][WARN] sample '{sample}' spans years "
                  f"{sorted(y for y in years if y)} and no year filter was "
                  f"given -- summing across years is almost certainly a bug "
                  f"(handoff section 4.2). Pass year= from the config.",
                  file=sys.stderr)
        return keys
    want = str(year)
    picked = [d for d in keys if dataset_year(d, sample) == want]
    if not picked:
        raise KeyError(
            f"sample '{sample}': no dataset for year {want} "
            f"(have: {keys}) -- wrong file for this year's config?")
    return picked


def sample_hist(output, hist_name, sample, year=None):
    """The hist for one (histogram, sample), summed over its datasets.

    Selection is BY SAMPLE KEY -- never by iterating the file's contents --
    because v28 files hold many samples (no --process-separately).
    """
    try:
        by_sample = output["variables"][hist_name]
    except KeyError:
        raise KeyError(f"histogram '{hist_name}' not in this output "
                       f"(have e.g. {sorted(output['variables'])[:5]} ...)")
    if sample in by_sample:
        by_dataset = by_sample[sample]
    elif len(by_sample) == 1:
        # Legacy per-sample file whose single key differs from the process
        # name: keep the old behavior, loudly.
        (only,) = by_sample
        print(f"  [v28][warn] sample '{sample}' not in file; using its only "
              f"sample key '{only}' (legacy per-sample file assumption)",
              file=sys.stderr)
        by_dataset = by_sample[only]
        sample = only
    else:
        raise KeyError(
            f"sample '{sample}' not in file (a v28 file holds its whole "
            f"group: {sorted(by_sample)}); the inputs YAML and the sample "
            f"key must match the manifest's 'sample' column exactly")
    total = None
    for ds in select_datasets(by_dataset, sample, year):
        h = by_dataset[ds]
        total = h if total is None else total + h
    return total


def variation_labels(h):
    """Axis labels of the 'variation' axis ('nominal', '<fam>Up/Down')."""
    for ax in h.axes:
        if getattr(ax, "name", None) == "variation":
            return list(ax)
    raise KeyError("histogram has no 'variation' axis")


def extract(h, category, variation="nominal"):
    """(values, variances, edges) for one category x variation slice."""
    s = h[{"cat": category, "variation": variation}]
    values = np.asarray(s.values(), dtype=float)
    var = s.variances()
    variances = (np.asarray(var, dtype=float) if var is not None
                 else np.zeros_like(values))
    edges = np.asarray(s.axes[-1].edges, dtype=float)
    return values, variances, edges


# ---------------------------------------------------------------------------
# the plug-compatible loader
# ---------------------------------------------------------------------------

def load_process_hists_v28(flist, proc, var_name, cat, year=None,
                           variations=None):
    """Drop-in replacement for make_histograms.load_process_hists on v28
    inputs. Returns {variation_label: (values, variances, edges)} with the
    same key convention downstream code consumes ('nominal', '<fam>Up',
    '<fam>Down'). Returns {} when the histogram/category is absent.

    flist      files from the config entry (v28: exactly one per process)
    proc       the SAMPLE name -- must match the manifest 'sample' column
    var_name   histogram key under output['variables']
    cat        category label on the 'cat' axis (post coffea_cat override)
    year       the config's year; enables the never-mix-years guard
    variations optional whitelist of labels to extract (default: all
               present on this sample -- per-sample, so TT-only families
               like top_pt_reweight never leak onto other samples)
    """
    acc = {}
    label_sets = []
    for path in flist:
        if not path:
            continue
        try:
            out = load_output(path)
            h = sample_hist(out, var_name, proc, year=year)
        except KeyError as err:
            print(f"  [v28][skip] {proc} / {var_name}: {err}",
                  file=sys.stderr)
            continue
        labels = variation_labels(h)
        wanted = [v for v in labels if variations is None or v in variations]
        label_sets.append(set(wanted))
        for label in wanted:
            try:
                v, ve, edges = extract(h, cat, label)
            except KeyError:
                continue  # category absent from this histogram
            if label in acc:
                v0, ve0, e0 = acc[label]
                if not np.array_equal(e0, edges):
                    raise ValueError(
                        f"{proc}/{var_name}: binning differs between files "
                        f"in this process's file list -- refusing to sum")
                acc[label] = (v0 + v, ve0 + ve, e0)
            else:
                acc[label] = (v, ve, edges)
    if len(label_sets) > 1 and len(set(map(frozenset, label_sets))) > 1:
        print(f"  [v28][WARN] {proc}: variation sets differ between the "
              f"files of this process -- partial-sum templates for the "
              f"non-shared variations", file=sys.stderr)
    return acc


# ---------------------------------------------------------------------------
# self-test with fakes (no coffea / hist needed)
# ---------------------------------------------------------------------------

class _FakeAxis:
    def __init__(self, name, labels=None, edges=None):
        self.name = name
        self._labels = labels
        self.edges = edges

    def __iter__(self):
        return iter(self._labels)


class _FakeSlice:
    def __init__(self, values, variances, edges):
        self._v, self._ve = np.asarray(values), np.asarray(variances)
        self.axes = [_FakeAxis("obs", edges=np.asarray(edges))]

    def values(self):
        return self._v

    def variances(self):
        return self._ve


class _FakeHist:
    """Mimics the hist.Hist subset this module touches."""

    def __init__(self, cats, variations, edges, content):
        self.axes = [_FakeAxis("cat", cats), _FakeAxis("variation", variations)]
        self._edges = edges
        self._content = content  # {(cat, variation): (values, variances)}

    def __add__(self, other):
        merged = {}
        for key in set(self._content) | set(other._content):
            a = self._content.get(key)
            b = other._content.get(key)
            if a is None:
                merged[key] = b
            elif b is None:
                merged[key] = a
            else:
                merged[key] = (np.asarray(a[0]) + b[0],
                               np.asarray(a[1]) + b[1])
        return _FakeHist(list(self.axes[0]), list(self.axes[1]),
                         self._edges, merged)

    def __getitem__(self, sel):
        key = (sel["cat"], sel["variation"])
        if key not in self._content:
            raise KeyError(key)
        v, ve = self._content[key]
        return _FakeSlice(v, ve, self._edges)


def _selftest():
    edges = [0.0, 0.5, 1.0]
    mk = lambda scale, extra=(): _FakeHist(
        ["resolved_mu", "w_cr_mu"],
        ["nominal", "sf_btag_hfUp", "sf_btag_hfDown", *extra],
        edges,
        {("resolved_mu", lab): ([scale, 2 * scale], [scale, scale])
         for lab in ["nominal", "sf_btag_hfUp", "sf_btag_hfDown", *extra]})

    tt = "TTTo2L2Nu_TuneCP5_13TeV-powheg-pythia8"
    output = {"variables": {"bdt_resolved_mu": {
        tt: {f"{tt}_2017": mk(1.0, ("top_pt_reweightUp", "top_pt_reweightDown"))},
        "DATA_SingleMuon": {"DATA_SingleMuon_2017_B": mk(10.0),
                            "DATA_SingleMuon_2017_C": mk(20.0),
                            "DATA_SingleMuon_2018_A": mk(99.0)},
        "WJetsToLNu_HT-400To600": {"WJetsToLNu_HT-400To600_2017": mk(5.0)},
    }}}

    # 1. sample selected by key, groupmates ignored
    h = sample_hist(output, "bdt_resolved_mu", tt, year="2017")
    v, ve, e = extract(h, "resolved_mu", "nominal")
    assert list(v) == [1.0, 2.0] and list(e) == edges, (v, e)

    # 2. data eras summed, other-year era EXCLUDED by the year guard
    h = sample_hist(output, "bdt_resolved_mu", "DATA_SingleMuon", year="2017")
    v, _, _ = extract(h, "resolved_mu", "nominal")
    assert list(v) == [30.0, 60.0], v

    # 3. year guard raises on a wrong-year request
    try:
        sample_hist(output, "bdt_resolved_mu", "WJetsToLNu_HT-400To600",
                    year="2018")
        raise AssertionError("year guard did not fire")
    except KeyError:
        pass

    # 4. unknown sample in a multi-sample file is an error, not a guess
    try:
        sample_hist(output, "bdt_resolved_mu", "NoSuchSample", year="2017")
        raise AssertionError("missing-sample guard did not fire")
    except KeyError:
        pass

    # 5. per-sample variation sets: TT carries top_pt_reweight, W does not
    class _O:  # minimal shim so load_process_hists_v28 skips load_output
        pass
    globals()["load_output"] = lambda p, _o=output: _o  # monkeypatch for test
    d_tt = load_process_hists_v28(["f.coffea"], tt, "bdt_resolved_mu",
                                  "resolved_mu", year="2017")
    d_w = load_process_hists_v28(["f.coffea"], "WJetsToLNu_HT-400To600",
                                 "bdt_resolved_mu", "resolved_mu",
                                 year="2017")
    assert "top_pt_reweightUp" in d_tt and "top_pt_reweightUp" not in d_w
    assert set(d_w) == {"nominal", "sf_btag_hfUp", "sf_btag_hfDown"}
    assert list(d_tt["nominal"][0]) == [1.0, 2.0]

    # 6. dataset_year parsing incl. 2016 halves and eras
    assert dataset_year("X_2016_PostVFP", "X") == "2016_PostVFP"
    assert dataset_year("DATA_SingleMuon_2017_B", "DATA_SingleMuon") == "2017"
    print("v28_inputs selftest OK")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        _selftest()
    else:
        print(__doc__)
