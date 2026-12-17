# custom_cut_functions_nonprompt_2023.py
#
# Cut functions for config_nonprompt_2023_preBPix.py (fake-rate measurement, 2023 preBPix).
# VERBATIM copies (renamed module only) of what config_nonprompt_2024.py imports, so the 2023 FR
# derivation does not move when Jin's shared files change:
#   nLepton_skim / nLepton_skim_cut                 <- custom_cut_functions.py
#   select_QCD_CR / qcd_enriched_cut_{30,35,40,45}_deepmet_resolution_3j   <- custom_cut_functions.py
#   _hlt_or / trigger_with_pd_overlap_removal / trigger_pd_overlap_cut       <- custom_cut_functions_2024.py
# Copied 2026-12-10. Diff against the originals before trusting a change there.
#
# NEW (diagnostic only, not in the 2024 config): lnujj_skim_tag / in_lnujj_skim_cut.
#   Emulates the 2023 lnujj skim (config_2023_skim.py: nLepton_eventskim AND nJet_eventskim; the
#   skim's HLT OR is implied by trigger_pd_overlap_cut, nPV/eventFlags/goldenJson are identical).
#   lnujj_skim_tag is a SKIM step that never drops an event: it runs on the raw NanoAOD before
#   calibration (where the real skim decided) and stores the decision in events["lnujjSkimPass"].
#   in_lnujj_skim_cut then selects the tagged events in a category. Used by the smoke test on
#   UNSKIMMED inputs to measure which fraction of each FR category the skimmed inputs would keep.
import awkward as ak
import numpy as np
from pocket_coffea.lib.cut_definition import Cut


# ---------- (custom_cut_functions.py) Skim: >=1 lepton (mu/e) ----------
def nLepton_skim(events, params, **kwargs):
    good_elec = events.Electron[events.Electron.pt > 35]
    good_muon = events.Muon[events.Muon.pt > 25]

    return (ak.num(good_elec) + ak.num(good_muon) >= 1)

nLepton_skim_cut = Cut(name="nLepton_skim", params={}, function=nLepton_skim)


# ---------- (custom_cut_functions.py) QCD-enriched (fake-rate measurement) region ----------
def select_QCD_CR(events, params, **kwargs):
    one_lep = (events.nLeptonLoose >=1)
    loose_lep_veto = (events.nLeptonVeto < 2)
    recoil_jet = (events.nJetGood_recoil >= 1)
    recoil_jet_pt = (events.LeadJetGood_recoil.pt >= params["recoil_jet_pt"])
    cut_njet = (events.nJetGood >= params["njet"])
    if params["met_def"] == "deepmet_response":
        met_cut = (events.DeepMETResponseTune.pt      <  params["met_pt"])
        cut_mt_w = (events.mt_w_leptonic_deepMET_responsetune_loose < 30.0)
    elif params["met_def"] == "deepmet_resolution":
        deepmet_corr = hasattr(events, "DeepMETResolutionTuneCorr")
        if deepmet_corr:
            met_cut = (events.DeepMETResolutionTuneCorr.pt      <  params["met_pt"])
            cut_mt_w = (events.mt_w_leptonic_deepMET_resolutiontune_loose_corr < 30.0)
        else:
            met_cut = (events.DeepMETResolutionTune.pt      <  params["met_pt"])
            cut_mt_w = (events.mt_w_leptonic_deepMET_resolutiontune_loose < 30.0)
    else:
        met_cut = (events.PuppiMET.pt      <  params["met_pt"])
        cut_mt_w = (events.mt_w_leptonic_loose < 30.0)
    mask = one_lep & loose_lep_veto & met_cut & recoil_jet & cut_mt_w & recoil_jet_pt & cut_njet
    return ak.values_astype(mask, np.bool_)


qcd_enriched_cut_35_deepmet_resolution_3j = Cut(
    name="qcd_enriched",
    params={
        "met_pt": 30.0,
        "recoil_jet_pt": 35,
        "njet": 3,
        "met_def": "deepmet_resolution",
    },
    function=select_QCD_CR,
)
qcd_enriched_cut_30_deepmet_resolution_3j = Cut(
    name="qcd_enriched",
    params={
        "met_pt": 30.0,
        "recoil_jet_pt": 30,
        "njet": 3,
        "met_def": "deepmet_resolution",
    },
    function=select_QCD_CR,
)

qcd_enriched_cut_40_deepmet_resolution_3j = Cut(
    name="qcd_enriched",
    params={
        "met_pt": 30.0,
        "recoil_jet_pt": 40,
        "njet": 3,
        "met_def": "deepmet_resolution",
    },
    function=select_QCD_CR,
)

qcd_enriched_cut_45_deepmet_resolution_3j = Cut(
    name="qcd_enriched",
    params={
        "met_pt": 30.0,
        "recoil_jet_pt": 45,
        "njet": 3,
        "met_def": "deepmet_resolution",
    },
    function=select_QCD_CR,
)


# ---------- (custom_cut_functions_2024.py) single-lepton trigger + PD overlap removal ----------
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


# ---------- NEW, diagnostic: emulation of the 2023 lnujj skim (config_2023_skim.py) ----------
def _lnujj_skim_decision(events):
    # nLepton_eventskim (custom_cut_functions.py)
    good_muon = events.Muon[(events.Muon.pt > 26.0) & (np.abs(events.Muon.eta) < 2.4)]
    good_elec = events.Electron[(events.Electron.pt > 35) & (np.abs(events.Electron.eta) < 2.4)]
    lep = (ak.num(good_muon) + ak.num(good_elec) >= 1)
    # nJet_eventskim (custom_cut_functions.py), on the UNCALIBRATED NanoAOD jets
    good_jet = events.Jet[(events.Jet.pt > 30.0) & (np.abs(events.Jet.eta) < 4.7)]
    good_fatjet = events.FatJet[(events.FatJet.pt > 200.0) & (np.abs(events.FatJet.eta) < 2.4)]
    jet = (ak.num(good_jet) + ak.num(good_fatjet) >= 3)
    return ak.to_numpy(lep & jet)


def lnujj_skim_tag(events, params, **kwargs):
    """Skim step that keeps every event and stores the lnujj-skim decision as events.lnujjSkimPass."""
    events["lnujjSkimPass"] = _lnujj_skim_decision(events)
    return np.ones(len(events), dtype=bool)


lnujj_skim_tag_cut = Cut(name="lnujj_skim_tag", params={}, function=lnujj_skim_tag)


def in_lnujj_skim(events, params, **kwargs):
    return ak.values_astype(events.lnujjSkimPass, np.bool_)


in_lnujj_skim_cut = Cut(name="in_lnujj_skim", params={}, function=in_lnujj_skim)
