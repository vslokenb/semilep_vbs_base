# config_btag_shape_vs_fixedwp_run2.py (2026-12-18): LOCAL QUICK CHECK, Run 2 (default 2018) b-tag weights on the same events.
# Copy of the config_btag_sfcheck_run2.py setup (same closure samples/files, selection = vbs_semileptonic_presel baseline,
# jets = CentralJets |eta|<2.5) storing per event:
#   w1a     fixed-WP method-1a weight (btag_fixedwp_run2.btag_fixedwp_weight, group map) = current Run-2 production
#   wshape  deepJet_shape central SF product over CentralJets (no BTV normalisation) = what v31 (sf_btag) applied
#   genWeight, nCentralJets, nJetGood, nBJetGood (L), nBJetTight (T)
# Validation only; nothing in production uses this file.
import numpy as np
import awkward as ak
import correctionlib
import cloudpickle

import config_btag_closure_run2 as clo
import btag_fixedwp_run2 as bt
cloudpickle.register_pickle_by_value(clo)

from pocket_coffea.utils.configurator import Configurator
from pocket_coffea.lib.columns_manager import ColOut


class BTagShapeVsFixedWP(clo.BTagClosureProcessor):
    def count_objects(self, variation):
        super().count_objects(variation)
        ev = self.events
        year = self._year
        jets = ev.CentralJets
        wp = self.params.btagging.working_point[year]
        cutL, cutT = float(wp["btagging_WP"]["L"]), float(wp["btagging_WP"]["H"])
        args = dict(eff_file=f"{clo.MAP_DIR}/btag_eff_{year}.json", eff_name=f"btag_eff_{year}", wp_L=cutL, wp_T=cutT,
                    tagger=bt.TAGGER, btv_file=bt.BTV_FILE[year], sf_comb=bt.SF_COMB, sf_light=bt.SF_LIGHT)
        ev["w1a"] = bt.btag_fixedwp_weight(jets, bt.group_of(ev.metadata["sample"]), **args)["nominal"]
        counts = ak.to_numpy(ak.num(jets))
        fl = ak.to_numpy(ak.flatten(jets.hadronFlavour)).astype(int)
        pt = np.clip(ak.to_numpy(ak.flatten(jets.pt)).astype(float), 20.0 + 1e-3, 1000.0 - 1e-3)
        ae = np.clip(np.abs(ak.to_numpy(ak.flatten(jets.eta)).astype(float)), 0.0, 2.5 - 1e-4)
        disc = np.clip(np.nan_to_num(ak.to_numpy(ak.flatten(jets[bt.TAGGER])).astype(float), nan=0.0), 0.0, 1.0)
        sh = correctionlib.CorrectionSet.from_file(bt.BTV_FILE[year])["deepJet_shape"]
        sf = np.asarray(sh.evaluate("central", fl, ae, pt, disc)) if len(fl) else np.ones(0)
        ev["wshape"] = ak.to_numpy(ak.prod(ak.unflatten(sf, counts), axis=1))
        ev["gw"] = np.sign(ak.to_numpy(ev.genWeight))


COLS = ["nBJetGood", "nBJetTight", "nCentralJets", "nJetGood", "w1a", "wshape", "gw"]

cfg = Configurator(
    parameters=clo.base.parameters,
    datasets={"jsons": [clo._json], "filter": {"samples": clo.CLOSURE_SAMPLE_LIST, "year": clo.ERAS}},
    workflow=BTagShapeVsFixedWP,
    skim=[clo.base.get_nPVgood(1), clo.base.eventFlags, clo.base.goldenJson, clo.base.nLepton_skim_cut,
          clo.base.nJet_skim_cut, clo.base.met_skim_cut,
          clo.base.get_HLTsel(primaryDatasets=["SingleMuon", "EGamma"])],
    preselections=[clo.vbs_semileptonic_presel],
    categories={"baseline": [clo.passthrough]},
    weights_classes=clo.base.common_weights + [clo.base.PileupWeight, clo.base.SF_L1prefiring, clo.base.SF_ele_trigger],
    weights={"common": {"inclusive": clo.base.WEIGHTS}},
    calibrators=clo.base.default_calibrators_sequence + [clo.base.MuonsRochesterCalibrator,
                                                         clo.base.ElectronsScaleSmearingLegacyCalibrator],
    variations={"weights": {"common": {"inclusive": []}}, "shape": {"common": {"inclusive": []}}},
    variables={},
    columns={"common": {"inclusive": [ColOut("events", COLS, flatten=False, store_size=False)]}},
)
