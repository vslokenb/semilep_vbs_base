# blinding_cuts_2023.py
# Blinding at the source for the 2023 analysis configs: `mc_only_cut` is ANDed into the signal-region
# categories (and baseline, which contains them), so DATA events never enter those categories and no data
# histogram is filled there. MC is unaffected (mask all True). isMC is passed to every category cut by
# PocketCoffea's BaseProcessorABC (categories.prepare(..., isMC=self._isMC)).
import numpy as np
from pocket_coffea.lib.cut_definition import Cut


def mc_only(events, params, isMC=None, **kwargs):
    if isMC is None:                       # fallback: dataset metadata ("True"/"False" strings)
        isMC = str(events.metadata.get("isMC")) == "True"
    return np.full(len(events), bool(isMC), dtype=bool)


mc_only_cut = Cut(name="blind_data", params={}, function=mc_only)

BLINDED_CATEGORIES = ("baseline", "resolved_e", "resolved_mu", "boosted_e", "boosted_mu")
