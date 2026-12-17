# workflow_semilep_invertlepton_2023.py (generated 2026-12-14): workflow_semilep_2023.py on the INVERTED-lepton base
# (workflow_invertlepton_2023) + the DeepMET shape-variation fix of workflow_semilep_2023_varsafe.py.
# workflow_semilep_2023.py
#
# 2023 analysis workflow = workflow_evaluate_2023.py (objects, selections, DeepMET corrections,
# BDT evaluation) + the 2022 QvG, WvsQCD and tau21 scale factors with their 2022 uncertainties
# (tagger_sfs_2022.py), computed exactly as in workflow_evaluate_2024.py (same fields:
# sf_qvg_*, sf_wvsqcd_*, sf_tau21_*, *_central_inv).
#
# Kept separate from workflow_evaluate_2023.py so that the 2023 W/Z reference check does not depend
# on tagger_sfs_2022.py. Configs using this workflow must register tagger_sfs_2022 (and this
# module) with cloudpickle.register_pickle_by_value (the dask workers cannot import from run3/).
import awkward as ak
import numpy as np
import workflow_invertlepton_2023 as _base
from tagger_sfs_2022 import (
    _QVG_SYST_KEYS, _WVSQCD_SYST_KEYS, _TAU21_SYST_KEYS,
    _compute_qvg_sf_lead4, _compute_wvsqcd_sf, _compute_tau21_sf,
)


class VBSSemileptonicProcessor(_base.VBSSemileptonicProcessor):

    def apply_object_preselection(self, variation):
        super().apply_object_preselection(variation)
        if not self._isMC:
            return                       # data: the base workflow already sets all tagger SFs to 1
        ev = self.events
        _ones = np.ones(len(ev))

        # QvG scale factor (leading 4 jets)
        _qvg_sfs = _compute_qvg_sf_lead4(ev.JetGood)
        for _k, _v in _qvg_sfs.items():
            ev[f"sf_qvg_{_k}"] = _v
        for _k in _QVG_SYST_KEYS:           # keys absent from the SF dict: 1 (as in workflow_evaluate_2024.py)
            if _k not in _qvg_sfs:
                ev[f"sf_qvg_{_k}"] = _ones
        _sf_c = _qvg_sfs["central"]
        ev["sf_qvg_central_inv"] = np.where(np.abs(_sf_c) > 1e-6, 1.0 / _sf_c, _ones)

        # WvsQCD scale factor (leading fat-jet candidate)
        _wvsqcd_sfs = _compute_wvsqcd_sf(ev.candidate_boost, ev.GenPart, True)
        for _k, _v in _wvsqcd_sfs.items():
            ev[f"sf_wvsqcd_{_k}"] = _v
        _sf_w = _wvsqcd_sfs["nominal"]
        ev["sf_wvsqcd_central_inv"] = np.where(np.abs(_sf_w) > 1e-6, 1.0 / _sf_w, _ones)
        ev["sf_qvg_wvsqcd_central_inv"] = ev["sf_qvg_central_inv"] * ev["sf_wvsqcd_central_inv"]

        # tau21 scale factor (leading fat jet without the tau21 cut)
        _tau21_sfs = _compute_tau21_sf(ev.candidate_boost_notau21, ev.GenPart, True)
        for _k, _v in _tau21_sfs.items():
            ev[f"sf_tau21_{_k}"] = _v
        _sf_t = _tau21_sfs["nominal"]
        ev["sf_tau21_central_inv"] = np.where(np.abs(_sf_t) > 1e-6, 1.0 / _sf_t, _ones)


class _TaggerSF(VBSSemileptonicProcessor):
    pass


class VBSSemileptonicProcessor(_TaggerSF):
    """DeepMET restore before every shape-variation pass (see workflow_semilep_2023_varsafe.py)."""
    def apply_object_preselection(self, variation):
        ev = self.events
        if "DeepMETResolutionTune_input" not in ev.fields:
            ev["DeepMETResolutionTune_input"] = ev.DeepMETResolutionTune
        else:
            ev["DeepMETResolutionTune"] = ev.DeepMETResolutionTune_input
        super().apply_object_preselection(variation)
