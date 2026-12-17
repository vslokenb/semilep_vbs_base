# workflow_METcorr_applied_2024.py
#
# workflow_METcorr_2024 + DeepMET (resolution tune) xy correction vs PV.npvsGood,
# derived with derive_deepmet_xy_corrections.py. Adds, next to the uncorrected
# DeepMETResolutionTune_px/py, the collection DeepMETResolutionTuneXYCorr
# (pt, phi, px, py) with
#     px_corr = px - offset(datatype, "px", npvsGood)
#     py_corr = py - offset(datatype, "py", npvsGood)
# datatype = "mc" for MC, "data" for data.
#
# The correction file and name come from the config workflow_options:
#     deepmet_xy_json, deepmet_xy_correction
import awkward as ak
import numpy as np
import correctionlib
from workflow_METcorr_2024 import VBSSemileptonicProcessor as _METcorrProcessor


class VBSSemileptonicProcessor(_METcorrProcessor):

    def apply_object_preselection(self, variation):
        super().apply_object_preselection(variation)
        ev = self.events
        opts = self.workflow_options
        cset = correctionlib.CorrectionSet.from_file(opts["deepmet_xy_json"])
        corr = cset[opts.get("deepmet_xy_correction", "DeepMETResolutionTune_xy_offset")]

        datatype = "mc" if self._isMC else "data"
        npv = ak.to_numpy(ev.PV.npvsGood).astype(np.float64)
        px = ak.to_numpy(ev.DeepMETResolutionTune_px) - corr.evaluate(datatype, "px", npv)
        py = ak.to_numpy(ev.DeepMETResolutionTune_py) - corr.evaluate(datatype, "py", npv)

        ev["DeepMETResolutionTuneXYCorr"] = ak.zip({
            "pt": np.hypot(px, py),
            "phi": np.arctan2(py, px),
            "px": px,
            "py": py,
        })
        # flat copies for 2D histograms with PV.npvsGood (same layout as DeepMETResolutionTune_px/py)
        ev["DeepMETResolutionTuneXYCorr_px"] = px
        ev["DeepMETResolutionTuneXYCorr_py"] = py
