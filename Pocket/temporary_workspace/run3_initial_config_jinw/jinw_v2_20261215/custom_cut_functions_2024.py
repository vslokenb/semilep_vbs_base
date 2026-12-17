# custom_cut_functions_2024.py
import awkward as ak
import numpy as np
from deepmet_corrections import corrected_deepmet   # for deepmet_corr_skim
from pocket_coffea.lib.cut_definition import Cut


def _hlt_or(events, paths):
    mask = np.zeros(len(events), dtype=bool)
    for path in paths:
        if path in events.HLT.fields:
            mask = mask | ak.to_numpy(events.HLT[path])
    return mask


def trigger_with_pd_overlap_removal(events, params, processor_params, year, isMC, sample, **kwargs):
    """Single-lepton trigger with Muon/EGamma primary-dataset overlap removal.

    MC:            OR of the muon and electron triggers.
    Muon* data:    muon triggers.
    EGamma* data:  electron triggers AND NOT muon triggers, so an event that is
                   in both primary datasets is only taken from Muon*.

    get_HLTsel(primaryDatasets=[...]) applies the OR to every data stream, which
    counts events present in both primary datasets twice.
    """
    triggers = processor_params.HLT_triggers[year]
    mu = _hlt_or(events, triggers[params["muon_pd"]])
    ele = _hlt_or(events, triggers[params["egamma_pd"]])
    if isMC:
        return mu | ele
    if sample.startswith(params["muon_pd"]):
        return mu
    if sample.startswith(params["egamma_pd"]):
        return ele & ~mu
    raise ValueError(f"Data sample {sample} is neither a {params['muon_pd']} nor an {params['egamma_pd']} stream")


trigger_pd_overlap_cut = Cut(
    name="HLT_singlelepton_PDoverlap",
    params={"muon_pd": "Muon", "egamma_pd": "EGamma"},
    function=trigger_with_pd_overlap_removal,
)


# W+jets reference selections with the MET cut on the corrected DeepMET resolution tune
# (DeepMETResolutionTuneCorr: xy offset + MC smearing; needs workflow_options["deepmet_corrections"]).
from custom_cut_functions import select_wjets, select_wjets_e, select_wjets_mu, select_vbs_semileptonic

wjets_corrmet_sel = Cut(
    name="wjet_corrmet",
    params={"met_def": "deepmet_resolution_corr", "met_pt": 30.0},
    function=select_wjets,
)
wjets_e_corrmet_sel = Cut(
    name="wjet_e_corrmet",
    params={"met_def": "deepmet_resolution_corr", "met_pt": 30.0},
    function=select_wjets_e,
)
wjets_mu_corrmet_sel = Cut(
    name="wjet_mu_corrmet",
    params={"met_def": "deepmet_resolution_corr", "met_pt": 30.0},
    function=select_wjets_mu,
)
vbs_semileptonic_corrmet_presel = Cut(
    name="vbs_semileptonic",
    params={
        "met_pt": 30.0,
        "apply_b_veto": False,
        "require_lep_central": True,
        "met_def": "deepmet_resolution_corr",
        "apply_w_pt_stitch": False,
        "apply_ptg_stitch": False
    },
    function=select_vbs_semileptonic,
)

vbs_semileptonic_w_pt_corrmet_stitch_presel = Cut(
    name="vbs_semileptonic",
    params={
        "met_pt": 30.0,
        "apply_b_veto": False,
        "require_lep_central": True,
        "met_def": "deepmet_resolution_corr",
        "apply_w_pt_stitch": True,
        "apply_ptg_stitch": False
    },
    function=select_vbs_semileptonic,
)


def deepmet_corr_skim(events, params, isMC, **kwargs):
    """Skim on the corrected DeepMET (xy offset + MC smearing, deepmet_corrections.py):
    pT > params["met_pt"], the same quantity and threshold as the met_pt cut of
    vbs_semileptonic_corrmet_presel. No calibration variation changes it (DeepMET is not
    recomputed from jets/leptons; the MC smearing uses a per-event hash), so the events it
    removes fail the preselection in every shape variation."""
    met = corrected_deepmet(events, isMC, params["xy_json"], params.get("smear_json"))
    return ak.to_numpy(met.pt) > params["met_pt"]
