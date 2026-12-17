# workflow_semilep_2023_varsafe.py
#
# workflow_semilep_2023.VBSSemileptonicProcessor (Jin), made safe for SHAPE variations (2026-12-10).
#
# Bug: with workflow_options deepmet_corrections replace_met=True, workflow_evaluate_2023 overwrites
# events["DeepMETResolutionTune"] in place with the corrected DeepMET. PocketCoffea runs every shape
# variation of a chunk on the SAME events object and, between passes, restores only the collections the
# calibrators replaced (CalibratorsManager.reset_events_to_original) -- DeepMETResolutionTune is not one of
# them. Each following variation therefore re-applied the xy + recoil corrections on top of the already
# corrected MET, compounding pass after pass (smoke 2026-12-10: shape variations at 0.01-0.5 x nominal,
# even negative). Weight variations and the nominal (first pass) were unaffected; the FR campaign (nominal only)
# too.
# Fix: keep the uncorrected input DeepMET of the chunk and restore it at the start of every pass.
import workflow_semilep_2023 as _jin


class VBSSemileptonicProcessor(_jin.VBSSemileptonicProcessor):

    def apply_object_preselection(self, variation):
        ev = self.events
        if "DeepMETResolutionTune_input" not in ev.fields:
            ev["DeepMETResolutionTune_input"] = ev.DeepMETResolutionTune   # first pass of this chunk (nominal)
        else:
            ev["DeepMETResolutionTune"] = ev.DeepMETResolutionTune_input  # undo the previous pass's replacement
        super().apply_object_preselection(variation)
