"""Run prior to the first prediction. Needs the pinned models and tuning cache."""
import numpy as np
import pytest
import torch

from study import MODELS, TOL, private
from prefix import batches, plain
from recurrence import MODES, CACHE, confirm, intervene
from one import Predictor, OUTPUTS


@pytest.mark.parametrize("m", MODELS)
def test_forecast_api_on_dev_only(m):
    rows = private("tune")
    seq = [r["models"][m]["ids"] for r in rows]
    ix, x = next((ix[:3], ids[:3]) for ix, ids in batches(seq) if len(ix) >= 3)
    p = Predictor(m)
    y, signal = p.predict_ids(x, keep=True)
    state = plain(p.net, x)
    expected, ref = intervene(p.net, state, y["position"], y["sign"], p.params, confirm(p.design["gain"]), CACHE)
    np.testing.assert_allclose(y["edited"][:, :len(MODES)], expected, atol=TOL, rtol=0.)
    torch.testing.assert_close(signal, ref, rtol=0., atol=TOL)
    assert y["edited"].shape == (3, len(OUTPUTS))
    assert y["direct"].shape == (3, 2, 5)
    assert signal[:, :, 0, 1].abs().max() < TOL
    single, _ = p.predict_ids(x[:1])
    for key in ("position", "choices", "sign", "edited", "c", "direct"):
        np.testing.assert_allclose(y[key][:1], single[key], atol=TOL, rtol=0.)
    bad = [x.shape[1]-2]*len(x)
    with pytest.raises(ValueError):
        p.predict_ids(x, bad)
    with pytest.raises(ValueError):
        p.predict_ids(x[:, :2])
