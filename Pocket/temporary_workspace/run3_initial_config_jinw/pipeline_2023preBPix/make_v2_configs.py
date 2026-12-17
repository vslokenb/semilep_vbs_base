#!/usr/bin/env python3
"""Generate the local v2 files for one 2023 era from Jin's v2 files in jinw_v2_20261215/ (Jin's files are never modified).

  make_v2_configs.py <2023_preBPix|2023_postBPix>   (run from run3_initial_config_jinw/)

Writes (era E = preBPix / postBPix):
  workflow_evaluate_2023_E_v2.py              Jin's v2 workflow, DeepMET import renamed to deepmet_corrections_v2
  workflow_invertlepton_2023_E_v2.py          the same with the loose-not-tight lepton block of workflow_invertlepton_2024.py
  config_semilep_evaluateMC_2023_E_v2_blinded.py (+ _stitch)   Jin's v2 config + blinding + params_2023_latest_overrides.yaml
  config_invertlepton_2023_E_v2.py (+ _stitch)                 inverted-lepton region with our FR weights (no blinding)
Existing outputs are refused unless --force (the preBPix files were made by hand on 2026-12-15 with the same edits).
"""
import os, re, sys

era = sys.argv[1]
force = "--force" in sys.argv
E = era.split("_")[1]                       # preBPix / postBPix
STAGE = "jinw_v2_20261215"


def write(path, text):
    if os.path.exists(path) and not force:
        sys.exit(f"{path} exists (use --force)")
    open(path, "w").write(text)
    print("wrote", path)


def rep(c, old, new, n=1):
    assert c.count(old) == n, (old[:80], c.count(old))
    return c.replace(old, new)


# ---------------- workflows ----------------
wf = open(f"{STAGE}/workflow_evaluate_2023_{E}_v2.py").read()
wf = rep(wf, "from deepmet_corrections import corrected_deepmet\n",
         "from deepmet_corrections_v2 import corrected_deepmet   # LOCAL CHANGE: Jin's v2 module (local deepmet_corrections.py keeps recoil_corrected_deepmet for the v1 workflows)\n")
write(f"workflow_evaluate_2023_{E}_v2.py",
      f"# LOCAL COPY of Jin's workflow_evaluate_2023_{E}_v2.py (lxplus, fetched 2026-12-15 into {STAGE}/);\n"
      "# only change: deepmet_corrections -> deepmet_corrections_v2 import.\n" + wf)

inv = open("workflow_invertlepton_2024.py").read()
end = '        ev["ElectronVeto"]     = ev.Electron[mask_ele_veto]\n'
a = wf.index("        # Good Leptons\n        tight_criteria"); b = wf.index(end) + len(end)
ia = inv.index("        # Good Leptons\n\n        mask_muon_tight"); ib = inv.index(end) + len(end)
wi = wf[:a] + "        # INVERTED leptons (from workflow_invertlepton_2024.py): Good = loose-not-tight\n" + inv[ia:ib] + wf[b:]
wi = rep(wi, "        lead_lep = ak.firsts(ev.LeptonGood)\n        lead_lep_loose",
         '        lead_lep = ak.firsts(ev.LeptonGood)\n'
         '        ev["MuonGoodLead"] = ak.firsts(ev.MuonGood[ak.argsort(ev.MuonGood.pt, ascending=False)])\n'
         '        ev["ElectronGoodLead"] = ak.firsts(ev.ElectronGood[ak.argsort(ev.ElectronGood.pt, ascending=False)])\n'
         '        lead_lep_loose')
write(f"workflow_invertlepton_2023_{E}_v2.py",
      f"# workflow_invertlepton_2023_{E}_v2.py (make_v2_configs.py): workflow_evaluate_2023_{E}_v2.py with the loose-not-tight\n"
      "# lepton block of workflow_invertlepton_2024.py + MuonGoodLead/ElectronGoodLead for the fake-weight lookup.\n" + wi)

# ---------------- blinded main config ----------------
c = open(f"{STAGE}/config_semilep_evaluateMC_2023_{E}.py").read()
c = (f"# config_semilep_evaluateMC_2023_{E}_v2_blinded.py (make_v2_configs.py, 2026-12-15)\n"
     f"# BLINDED copy of Jin's v2 config_semilep_evaluateMC_2023_{E}.py ({STAGE}/): data never enters baseline / resolved_e /\n"
     "# resolved_mu / boosted_e / boosted_mu (blinding_cuts_2023.mc_only_cut); params_2023_latest_overrides.yaml loaded last;\n"
     "# deepmet_corrections_v2 registered for pickling; dataset subset tag v2_main. FR / DeepMET corrections / datasets as v1.\n"
     "#\n# original header:\n") + c
c = rep(c, f"import workflow_evaluate_2023_{E}_v2, deepmet_corrections, custom_cut_functions, custom_cut_functions_2024\n",
        f"import workflow_evaluate_2023_{E}_v2, deepmet_corrections, deepmet_corrections_v2, custom_cut_functions, custom_cut_functions_2024\n"
        "import blinding_cuts_2023\nfrom blinding_cuts_2023 import mc_only_cut\n")
c = rep(c, f"for _mod in (workflow_evaluate_2023_{E}_v2, deepmet_corrections, custom_cut_functions,",
        f"for _mod in (workflow_evaluate_2023_{E}_v2, deepmet_corrections, deepmet_corrections_v2, blinding_cuts_2023, custom_cut_functions,")
c = rep(c, '    f"{localdir}/params/params_2023.yaml",\n    update=True,',
        '    f"{localdir}/params/params_2023.yaml",\n    # newest CVMFS tags where Jin\'s params pin older ones (electron HLT SF EGM 2026-12-01)\n'
        '    f"{localdir}/params/params_2023_latest_overrides.yaml",\n    update=True,')
for cat, cut in [("baseline", "passthrough"), ("boosted_e", "msd_window_cut_bveto_e"), ("resolved_e", "whad_window_cut_bveto_e"),
                 ("boosted_mu", "msd_window_cut_bveto_mu"), ("resolved_mu", "whad_window_cut_bveto_mu")]:
    pat = re.compile(r'("%s":\s*\[%s)\]' % (cat, cut))
    assert len(pat.findall(c)) == 1, cat
    c = pat.sub(r'\1, mc_only_cut]', c)
c = rep(c, 'cfg = make_cfg(MC_SAMPLES, vbs_semileptonic_corrmet_presel, include_data=INCLUDE_DATA, tag="main")',
        'cfg = make_cfg(MC_SAMPLES, vbs_semileptonic_corrmet_presel, include_data=INCLUDE_DATA, tag="v2_main")')
main_name = f"config_semilep_evaluateMC_2023_{E}_v2_blinded"
write(main_name + ".py", c)
write(main_name + "_stitch.py", f'''# {main_name}_stitch.py: W 1J/2J at gen pT(W) < 40 GeV, MC only, from the v2 blinded main config.
import cloudpickle
import {main_name} as main_cfg
from custom_cut_functions_2024 import vbs_semileptonic_w_pt_corrmet_stitch_presel

cloudpickle.register_pickle_by_value(main_cfg)

cfg = main_cfg.make_cfg(main_cfg.W_LOWPT_SAMPLES, vbs_semileptonic_w_pt_corrmet_stitch_presel, include_data=False, tag="v2_stitch")
''')

# ---------------- inverted config ----------------
inv24 = open("config_semilep_evaluateMC_addscaleweight_invertlepton_2024.py").read()
ci = (f"# config_invertlepton_2023_{E}_v2.py (make_v2_configs.py): INVERTED-LEPTON region, v2 = {main_name}.py minus the\n"
      "# blinding, with workflow_invertlepton_2023_*_v2.py (loose-not-tight leptons), weights x FR/(1-FR) of the leading inverted lepton\n"
      "# (params/fakelepton_weights_noiso_3j_2023.yaml), variations = fake weights only, no shape variations, data in ALL categories.\n#\n") + c
ci = rep(ci, f"import workflow_evaluate_2023_{E}_v2, deepmet_corrections,", f"import workflow_evaluate_2023_{E}_v2, workflow_invertlepton_2023_{E}_v2, deepmet_corrections,")
ci = rep(ci, f"from workflow_evaluate_2023_{E}_v2 import VBSSemileptonicProcessor", f"from workflow_invertlepton_2023_{E}_v2 import VBSSemileptonicProcessor")
ci = rep(ci, f"for _mod in (workflow_evaluate_2023_{E}_v2, deepmet_corrections,", f"for _mod in (workflow_evaluate_2023_{E}_v2, workflow_invertlepton_2023_{E}_v2, deepmet_corrections,")
ci = rep(ci, '    f"{localdir}/params/object_preselection_run3.yaml",', '    f"{localdir}/params/object_preselection_run3_invertlepton_2023.yaml",')
a = inv24.index("from coffea.lookup_tools import extractor"); b = inv24.index("########################################################################\n# Samples")
fw = inv24[a:b].replace("for y in parameters.fakeleptonweights.keys():", "for y in [YEAR]:   # only the 2023 FR block of this era")
ci = rep(ci, '    f"{localdir}/params/params_2023_latest_overrides.yaml",\n    update=True,\n)\n',
         '    f"{localdir}/params/params_2023_latest_overrides.yaml",\n    f"{localdir}/params/fakelepton_weights_noiso_3j_2023.yaml",\n'
         '    f"{localdir}/params/params_2023_invertlepton.yaml",\n    update=True,\n)\n\n'
         "import numpy as np\nfrom pocket_coffea.lib.weights import WeightWrapper, WeightData, WeightDataMultiVariation\n" + fw)
m = re.search(r'SHAPE_VARIATIONS = \[[^\]]*\]\n', ci); assert m
ci = ci[:m.end()] + '''
# inverted region: + fake-lepton weights; only their variations; no shape variations (as Jin's 2024 inverted config)
FAKE_WEIGHTS = ["muon_inverttight_to_fake", "electron_inverttight_to_fake"]
WEIGHTS = WEIGHTS + FAKE_WEIGHTS
WEIGHT_VARIATIONS = list(FAKE_WEIGHTS)
SHAPE_VARIATIONS = []
''' + ci[m.end():]
ci = rep(ci, '    "sf_btag_fixedwp": BTagFixedWPWeight._variations,\n', '    "sf_btag_fixedwp": BTagFixedWPWeight._variations,\n'
         '    "muon_inverttight_to_fake": ["kin", "contamination"],\n    "electron_inverttight_to_fake": ["kin", "contamination"],\n')
ci = rep(ci, '        _hcfg.only_variations = OTHER_HIST_VARIATIONS\n', '        _hcfg.only_variations = OTHER_HIST_VARIATIONS\n'
         '# inverted region: every histogram gets the (fake-weight) variations, none is restricted\nfor _hcfg in VARIABLES.values():\n    _hcfg.only_variations = None\n')
ci = re.sub(r', mc_only_cut\]', ']', ci)
ci = rep(ci, "from blinding_cuts_2023 import mc_only_cut\n", "")
ci = rep(ci, "                                          QvGSFWeight, Tau21SFWeight],",
         "                                          QvGSFWeight, Tau21SFWeight, MuonGoodLeadWeight, ElectronGoodLeadWeight],")
ci = rep(ci, 'tag="v2_main")', 'tag="v2_invert")')
inv_name = f"config_invertlepton_2023_{E}_v2"
write(inv_name + ".py", ci)
write(inv_name + "_stitch.py", f'''# {inv_name}_stitch.py: W 1J/2J pT(lnu) < 40, MC only, inverted region v2.
import cloudpickle
import {inv_name} as main_cfg
from custom_cut_functions_2024 import vbs_semileptonic_w_pt_corrmet_stitch_presel

cloudpickle.register_pickle_by_value(main_cfg)

cfg = main_cfg.make_cfg(main_cfg.W_LOWPT_SAMPLES, vbs_semileptonic_w_pt_corrmet_stitch_presel, include_data=False, tag="v2_invert_stitch")
''')
