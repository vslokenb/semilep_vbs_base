# workflow_METcorr_smear_2024.py
#
# workflow_METcorr_applied_2024 (DeepMET xy offset correction) + Gaussian smearing of the
# MC px, py after the offset correction (derive_deepmet_smearing.py):
#     px_smear = px_corr + sigma("px", npvsGood) * rng("px", run, luminosityBlock, event)
#     py_smear = py_corr + sigma("py", npvsGood) * rng("py", run, luminosityBlock, event)
# rng is a per-event deterministic N(0,1) (correctionlib HashPRNG). Data are not smeared
# (px_smear = px_corr). Adds the collection DeepMETResolutionTuneXYCorrSmear (pt, phi, px, py)
# and the flat fields DeepMETResolutionTuneXYCorrSmear_px/py.
#
# workflow_options: deepmet_xy_json, deepmet_xy_correction (offset), deepmet_smear_json
import awkward as ak
import numpy as np
import correctionlib
from workflow_METcorr_applied_2024 import VBSSemileptonicProcessor as _METcorrAppliedProcessor


class VBSSemileptonicProcessor(_METcorrAppliedProcessor):

    def apply_object_preselection(self, variation):
        super().apply_object_preselection(variation)
        ev = self.events
        px = ak.to_numpy(ev.DeepMETResolutionTuneXYCorr_px)
        py = ak.to_numpy(ev.DeepMETResolutionTuneXYCorr_py)
        if self._isMC:
            cset = correctionlib.CorrectionSet.from_file(self.workflow_options["deepmet_smear_json"])
            sigma, rng = cset["DeepMETResolutionTune_xy_smear_sigma"], cset["DeepMETResolutionTune_xy_smear_rng"]
            npv = ak.to_numpy(ev.PV.npvsGood).astype(np.float64)
            ids = [ak.to_numpy(ev[f]).astype(np.int64) for f in ("run", "luminosityBlock", "event")]
            px = px + sigma.evaluate("px", npv) * rng.evaluate("px", *ids)
            py = py + sigma.evaluate("py", npv) * rng.evaluate("py", *ids)

        ev["DeepMETResolutionTuneXYCorrSmear"] = ak.zip({
            "pt": np.hypot(px, py),
            "phi": np.arctan2(py, px),
            "px": px,
            "py": py,
        })
        ev["DeepMETResolutionTuneXYCorrSmear_px"] = px
        ev["DeepMETResolutionTuneXYCorrSmear_py"] = py
