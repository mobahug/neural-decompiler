"""Directly replace a single scalar in one head. Run all later blocks live."""
import numpy as np
import torch

from contracts import H, K, L
from scalar import ARMS, donors
from transport import N, mix, projections, update
from window_rule import READER

BLOCK, HEAD = divmod(READER, H)
SECTION = slice(HEAD*K, (HEAD+1)*K)


def direct(net):
    gamma = net.final["ln.weight"].double()
    r = gamma*(net.read[0].double()-net.read[1].double())
    return ((r-r.mean())@net.layers[BLOCK]["attention.dense.weight"][:, SECTION].double()).numpy()


def local(g, bank):
    """Attention times change in value. All three candidates, no role input."""
    values = bank.kv[BLOCK][1][:, HEAD]
    a = bank.attention[BLOCK][:, HEAD]
    # In C1/C2 only, the unused third candidate precedes the final query.
    # It has no second earlier input. Never import a donor self value.
    values = torch.cat([values, torch.zeros_like(values[:, :1])], dim=1)
    a = torch.cat([a, torch.zeros_like(a[:, :1])], dim=1)
    pairs = torch.tensor([[p, p+1] for p in g["positions"]])
    v = values[:, pairs]
    ix = torch.tensor(donors(len(values)))
    delta = v[ix, torch.arange(3)]-v
    mass = a[:, pairs]
    return {"parts": (mass[..., None]*delta).numpy(), "mass": mass.double().sum(-1).numpy()}


def kv_changes(net, g, bank):
    """Use the ordinary receiver query and self, with true softmax recomputation."""
    w = net.layers[BLOCK]
    q, self_k, self_v = projections(w, bank.x[BLOCK][:, None], bank.pos)
    keys, values = (a[:, HEAD] for a in bank.kv[BLOCK])
    ix = torch.tensor(donors(len(values)))
    q = q[:, HEAD, 0]
    self_score = (q*self_k[:, HEAD, 0]).sum(-1)
    self_val = self_v[:, HEAD, 0]
    base = bank.z[BLOCK][:, SECTION]
    positions = torch.arange(keys.shape[1])
    pos = torch.tensor(g["positions"])[:, None]
    window = ((positions == pos) | (positions == pos+1))[None, :, :, None]

    def delta(k, v):
        scores = torch.einsum("bd,bctd->bct", q, k)
        p = (torch.cat([scores, self_score[:, None, None].expand(-1, 3, 1)], -1)/8).softmax(-1)
        z = (p[:, :, :-1, None]*v).sum(-2)+p[:, :, -1:]*self_val[:, None]
        return z-base[:, None]

    dk, dv = keys[ix], values[ix]
    return delta(dk, dv), delta(torch.where(window, dk, keys[:, None]),
                                torch.where(window, dv, values[:, None]))


@torch.no_grad()
def measure(net, g, bank, dirs):
    all_kv, two_kv = kv_changes(net, g, bank)
    parts = torch.from_numpy(local(g, bank)["parts"])
    pair = parts.sum(2)
    projections = []
    for u in torch.as_tensor(np.asarray(dirs), dtype=pair.dtype):
        projections.append(((pair@u)[..., None])*u)
    deltas = [all_kv, two_kv, pair, pair-projections[0], *projections,
              parts[:, :, 0], parts[:, :, 1], torch.zeros_like(pair)]
    assert len(deltas) == len(ARMS)
    z = torch.stack(deltas, 2).reshape(len(pair), -1, K)
    weight = net.layers[BLOCK]["attention.dense.weight"][:, SECTION]
    # The MLP in this block runs in parallel, so this is the exact additive
    # change after this block. Only t changes. Earlier positions stay fixed.
    x = bank.x[BLOCK+1][:, None] + z@weight.T
    for l in range(BLOCK+1, L):
        w = net.layers[l]
        x = update(w, x, mix(w, x, bank, l))
    return net.contrast(x).reshape(len(pair), 3, len(ARMS)).numpy()
