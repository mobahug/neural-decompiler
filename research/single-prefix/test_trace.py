"""An individual prefix must reproduce the archived gated forecasts."""
import numpy as np
import pytest

from gates import MASKS
from reserve import cache
from rule import Rule
from study import MODELS, TOL, arrays
from trace_edges import ranks, trace


@pytest.mark.parametrize("model", MODELS)
def test_trace(model):
    p = Rule(model)
    order = arrays("ranked.npz")[model+"_order"]
    np.testing.assert_array_equal(ranks(model), order)
    data = arrays("masked.npz")
    subjects = cache("address")[model]
    seqs = cache("recipient")[model]
    for sign in (-1, 1):
        i = int(np.flatnonzero(data[model+"_sign"] == sign)[0])
        prefix = p.tok.decode(seqs[i])
        assert p.tok.encode(prefix, add_special_tokens=False).ids == seqs[i]
        result = trace(p, prefix, position=subjects[i])
        assert result["prediction"]["method"] == "given"
        for k, v in result["successor_only_signed_nats"].items():
            score = data[model+"_pred"][i, MASKS.index(k), 0]
            assert abs(v-sign*(data[model+"_c"][i]-score)) <= TOL
        assert len(result["selected_layer_head"]) == 16
