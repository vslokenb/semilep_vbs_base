# config_btag_shape_vs_fixedwp_run2_signal.py (2026-12-18): same per-event b-tag weight comparison as
# config_btag_shape_vs_fixedwp_run2.py, on the 2018 EWK VBS signal (dipoleRecoil_EWK) and QCD VV samples (all skim files).
# Validation only.
import os, json, cloudpickle
os.environ.setdefault("CLOSURE_ERAS", "2018")
import config_btag_shape_vs_fixedwp_run2 as chk
clo = chk.clo
cloudpickle.register_pickle_by_value(chk)
from pocket_coffea.utils.configurator import Configurator
from pocket_coffea.lib.columns_manager import ColOut

SIG = [s for s in clo.base.MC_SAMPLES if ("dipoleRecoil_EWK" in s or "_QCD_LO_SM" in s)]
out = {}
for p in clo.base.SKIMMED_DATASETS_JSONS:
    for k, v in json.load(open(p)).items():
        md = v["metadata"]
        if md["sample"] in SIG and md.get("year") in clo.ERAS:
            out[k] = {**v, "metadata": {x: y for x, y in md.items() if x not in ("sum_genweights", "sum_signOf_genweights")}}
path = f"{clo.localdir}/datasets/subsets/skimmed_run2_btagsignal_{'_'.join(clo.ERAS)}.json"
json.dump(out, open(path, "w"), indent=4)

cfg = Configurator(
    parameters=clo.base.parameters,
    datasets={"jsons": [path], "filter": {"samples": SIG, "year": clo.ERAS}},
    workflow=chk.BTagShapeVsFixedWP,
    skim=[clo.base.get_nPVgood(1), clo.base.eventFlags, clo.base.goldenJson, clo.base.nLepton_skim_cut,
          clo.base.nJet_skim_cut, clo.base.met_skim_cut, clo.base.get_HLTsel(primaryDatasets=["SingleMuon", "EGamma"])],
    preselections=[clo.vbs_semileptonic_presel],
    categories={"baseline": [clo.passthrough]},
    weights_classes=clo.base.common_weights + [clo.base.PileupWeight, clo.base.SF_L1prefiring, clo.base.SF_ele_trigger],
    weights={"common": {"inclusive": clo.base.WEIGHTS}},
    calibrators=clo.base.default_calibrators_sequence + [clo.base.MuonsRochesterCalibrator, clo.base.ElectronsScaleSmearingLegacyCalibrator],
    variations={"weights": {"common": {"inclusive": []}}, "shape": {"common": {"inclusive": []}}},
    variables={},
    columns={"common": {"inclusive": [ColOut("events", chk.COLS, flatten=False, store_size=False)]}},
)
