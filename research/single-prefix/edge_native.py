"""Audit the gates in Transformers by giving J and T separate full sequences.

One native row supplies S. A second row receives the gated S and computes
J. Two other native rows read J alone and both S and J, respectively.
The native code computes all attention, residual and MLP operations.
"""
import time

import numpy as np
import torch
import transformers

from study import HF, MODELS, PY, WORK, arrays, check, finish, load, rows, sha, start, verify
from reference import load as load_net, predict

FILES = [*HF, "reserve.json", "route-plan.md", "edge_native.py", "reserve-index.json",
         *(k+e for k in ("lock", "ranked", "masked", "ablation") for e in (".json", ".npz"))]


def fetch(kind):
    path = WORK/("reserve-"+kind+".json")
    if sha(path) != load("reserve.json")["private"][kind]:
        raise ValueError(kind)
    return load(path)


def sample(index):
    picked = []
    for pl in (0, 1):
        for conflict in (False, True):
            cell = [i for i, d in enumerate(index)
                    if d["labels"][d["subject"]] == pl and d["conflict"] == conflict]
            assert len(cell) >= 2
            picked.extend(cell[:2])
    return np.array(sorted(picked))


class Directed:
    def __init__(self, m, net, weight, grid):
        self.m, self.net, self.weight = m, net, weight
        self.direction = torch.from_numpy(arrays("lock.npz")[m+"_axis"])
        self.gain = load("lock.json")["summary"][m]["gain"]["live"]
        self.mask = torch.tensor(grid, dtype=torch.bool)
        self.n = len(grid)
        self.aux = torch.arange(3, 3+self.n*6, 3)
        self.donor = torch.tensor([2]*self.n+[1]*self.n)
        self.handles = [net.get_input_embeddings().register_forward_hook(self.begin)]
        for l, b in enumerate(net.layers if m == PY else net.h):
            if m == PY:
                qkv, wo = b.attention.query_key_value, b.attention.dense
            else:
                qkv, wo = b.attn.c_attn, b.attn.c_proj
            self.handles.extend((qkv.register_forward_hook(self.swap(l)),
                                 wo.register_forward_pre_hook(self.restrict)))

    def begin(self, module, args, x):
        y = x.clone()
        y[2, self.s] += self.sign*self.gain*self.direction
        return y

    def swap(self, l):
        def hook(module, inputs, outputs):
            y = outputs.clone()
            b, t = y.shape[:2]
            s, u = self.s, self.aux
            if self.m == PY:
                kv = y.view(b, t, 16, 3, 64)[:, :, :, 1:]
            else:
                kv = y.view(b, t, 3, 16, 64).transpose(2, 3)[:, :, :, 1:]
            # All coordinates of an incoming head share a binary channel mask.
            change = self.mask[:, l].repeat(2, 1, 1)[..., None]
            kv[u, s] = torch.where(change, kv[self.donor, s], kv[0, s])
            kv[u+1, s+1] = kv[u, s+1]
            kv[u+2, s+1] = kv[u, s+1]
            kv[u+2, s] = kv[self.donor, s]
            return y
        return hook

    def restrict(self, module, inputs):
        x = inputs[0]
        y = x.clone()
        y[3:, :-1] = x[0, :-1]
        y[self.aux, self.s+1] = x[self.aux, self.s+1]
        return (y,)

    @torch.no_grad()
    def run(self, tokens, pos, label, opposite):
        self.s = pos
        self.sign = 1-2*label
        x = torch.tensor(tokens)[None].repeat(3+self.n*6, 1)
        x[1, pos] = opposite
        c, _ = predict(self.net, self.weight, x)
        return c[:3], c[3:].reshape(2, self.n, 3)[:, :, 1:]


def run(m, ix, index, inputs, pos, repl, data, ref, t):
    grid = arrays("ranked.npz")[m+"_gates"]
    net, weight = load_net(m)
    solver = Directed(m, net, weight, grid)
    original, edits = [], []
    try:
        for i in ix:
            number = index[i]["labels"][index[i]["subject"]]
            base, modes = solver.run(inputs[i], pos[i], number, repl[i])
            original.append(base)
            edits.append(modes)
            print(m, "native directed", i, round(time.monotonic()-t, 1))
    finally:
        for h in solver.handles:
            h.remove()
    original, edits = np.stack(original), np.stack(edits)
    errors = dict(ordinary=check(original[:, 0], ref[m+"_c"][ix], "ordinary"),
                  donor=check(original[:, 1], ref[m+"_donor"][ix], "donor"),
                  predicted=check(edits[:, 0], data[m+"_pred"][ix], "one-prefix gates"),
                  causal=check(edits[:, 1], ref[m+"_causal"][ix], "true gates"))
    return {m+"_ordinary": original, m+"_interventions": edits}, errors


if __name__ == "__main__":
    info, t = start("directed", FILES)
    for k in ("lock", "ranked", "masked", "ablation"):
        verify(k)
    inputs, pos, repl = (fetch(k) for k in ("recipient", "address", "scoring"))
    index = rows("reserve-index")
    ix = sample(index)
    data, checks = {"indices": ix}, {}
    pred, target = arrays("masked.npz"), arrays("ablation.npz")
    for m in MODELS:
        vals, checks[m] = run(m, ix, index, inputs[m], pos[m], repl[m], pred, target, t)
        data.update(vals)
        print(m, checks[m])
    finish("directed", info, t, data, checks=checks, transformers=transformers.__version__)
