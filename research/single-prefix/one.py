"""Run the signed intervention with only a recipient prefix and locked parameters.

Example:
    python one.py --model pythia --prefix "the pilot near the cars"
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from study import HERE, LOCAL, MODELS, TOKEN, arrays, load, pinned, sha
from prefix import Model, L, N, advance, dictionary, plain, positions, start_query
from recurrence import Arm, MODES, coefficients, confirm, emissions, layer
from extras import EXTRA, other_picks, quadratic, whole
import baselines
import roles

MORE = ("frozen_f_gain", "live_f_gain", "live_j", "live_j_v", "live_s")
OUTPUTS = (*MODES, *MORE, "whole_p", "whole_f")
SELECTORS = roles.PICKS+EXTRA
READOUTS = baselines.DIRECT+("quadratic",)


def parameters(model):
    info = load("lock.json")
    if sha(HERE/"lock.npz") != info["run"]["artifact"]:
        raise ValueError("parameters changed")
    data = arrays("lock.npz")
    return info["summary"][model], {k: data[model+"_"+k] for k in info["parameters"]}, coefficients(data, model)


@torch.no_grad()
def edit(net, state, pos, s, params, design, keep):
    """Vectorize the locked arms with three live ablations and matched gains."""
    p = positions(pos, state.size)
    signs = torch.as_tensor(s, dtype=torch.float32)
    g = design["whole_gain"][1]
    arms = confirm(design["gain"])+[Arm("frozen", g), Arm("live", g)]
    paths = list(dict.fromkeys(a.path for a in arms if a.path is not None))
    vec = torch.stack([gain*params["orthogonal" if code == "random" else "axis"] for code, gain in paths])
    delta = torch.zeros(len(pos), len(paths), 2, N)
    delta[:, :, 0] = signs[:, None, None]*vec
    x = start_query(state, len(OUTPUTS)-2)
    cache = []
    for l in range(L):
        delta, dv, dk = layer(net, state, l, p, delta, paths, params)
        changes, keys = emissions(l, signs, paths, arms, dv, dk, params)
        if keep:
            cache.append(changes[:, :2].clone())
        live = MODES.index("live")
        def expand(z, jv):
            extra = z[:, live:live+1].repeat(1, 3, 1, 1, 1)
            extra[:, :2, 0] = 0
            extra[:, 2, 1] = 0
            if jv:
                extra[:, 1, 1] = 0
            return torch.cat((z, extra), 1)
        x = advance(net, state, l, x, p, expand(changes, False), expand(keys, True))
    gains = tuple(dict.fromkeys(design["whole_gain"]))
    all_tokens = whole(net, state.x[0], pos, signs, params["axis"], gains)
    other = all_tokens[:, [gains.index(u) for u in design["whole_gain"]]]
    result = np.column_stack((net.contrast(x).numpy(), other))
    return result, torch.stack(cache, 2) if keep else None


class Predictor:
    def __init__(self, m):
        self.m = m
        self.design, self.weights, self.params = parameters(m)
        self.words, self.net = dictionary(m), Model(m)

    def predict_ids(self, ids, supplied=None, keep=False):
        """For unpadded equal-length rows. supplied is a vector of zero-based indices."""
        if ids.ndim != 2 or ids.shape[1] < 3:
            raise ValueError("need a prefix with at least three tokens")
        w = self.weights
        state = plain(self.net, ids, self.params["axis"])
        valid, f = roles.features(ids, self.words, state)
        picks = roles.choose(self.m, valid, f, w["reader"])
        others = other_picks(ids.numpy(), self.words, valid, f, w["heads"], w["tiny"], w["small"])
        pos = picks[:, 0] if supplied is None else np.asarray(supplied)
        if (pos.shape != (len(ids),) or pos.dtype.kind not in "iu" or
                np.any(pos < 0) or np.any(pos >= state.size-2) or not valid[np.arange(len(ids)), pos].all()):
            raise ValueError("expected an alphabetic source token followed by two or more tokens")
        c = state.c.numpy()
        sign = roles.sign(ids, pos, self.words)
        gap = state.size-1-pos
        derivative = state.sensitivity.numpy()[np.arange(len(ids)), pos].astype(float)
        edited, cache = edit(self.net, state, pos, sign, self.params, self.design, keep)
        beta = {k: w["coef_"+k] for k in baselines.DIRECT}
        scores = baselines.predict(c, sign, gap, derivative, beta)
        extra = quadratic(c, sign, gap, derivative)@w["quadratic"]
        direct = c[:, None, None]-sign[:, None, None]*np.concatenate((scores, extra[..., None]), -1)
        return dict(c=c, position=pos, sign=sign, choices=np.column_stack((picks, others)), edited=edited,
                    derivative=derivative, direct=direct), cache

    def predict(self, prefix, position=None):
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(pinned(LOCAL, TOKEN[self.m])))
        ids = tok.encode(prefix, add_special_tokens=False).ids
        pred, _ = self.predict_ids(torch.tensor([ids]), None if position is None else [position])
        i = int(pred["position"][0])
        c = float(pred["c"][0])
        result = {k: float(pred["edited"][0, OUTPUTS.index(k)]) for k in ("frozen", "live", "whole_f")}
        return dict(model=self.m, supplied=position is not None, index=i, source=self.words[ids[i]],
                    successor=self.words[ids[i+1]], assumed_number="singular" if pred["sign"][0] > 0 else "plural",
                    contrast="logit(is) minus logit(are) in nats", ordinary=c, intervention=result,
                    preferred={k: "is" if v > 0 else "are" if v < 0 else "tie"
                               for k, v in dict(ordinary=c, **result).items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--prefix", required=True, help="ordinary prefix ending just before is/are")
    p.add_argument("--position", type=int, help="optional zero-based model token index of a regular subject")
    args = p.parse_args()
    print(json.dumps(Predictor(args.model).predict(args.prefix, args.position), indent=2))
