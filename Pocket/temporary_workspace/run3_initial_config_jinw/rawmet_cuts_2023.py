# rawmet_cuts_2023.py (2026-12-18): the analysis preselection with the MET cut and mT on the UNCORRECTED DeepMET resolution tune
# (identical to custom_cut_functions_2024.vbs_semileptonic_corrmet_presel except met_def) -- DeepMET-correction impact test.
from pocket_coffea.lib.cut_definition import Cut
from custom_cut_functions import select_vbs_semileptonic

vbs_semileptonic_rawmet_presel = Cut(
    name="vbs_semileptonic",
    params={"met_pt": 30.0, "apply_b_veto": False, "require_lep_central": True, "met_def": "deepmet_resolution",
            "apply_w_pt_stitch": False, "apply_ptg_stitch": False},
    function=select_vbs_semileptonic,
)
