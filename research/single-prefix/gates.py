"""One directed S-to-J connection in each layer and head, with separate K/V gates."""
import numpy as np
import torch

from prefix import H, L, K, N, advance, local, positions, routing, sources, start_query
from recurrence import projections

BUDGETS = (1, 4, 8, 16, 32, 64)
RANDOM = tuple("random_"+str(j) for j in range(8))
CONTROLS = ("attention", "value_norm", "first_layer", "last_layer", "random")
MASKS = ("closed", "open", "values", "keys",
         *("keep_"+str(k) for k in BUDGETS), *("remove_"+str(k) for k in BUDGETS),
         *CONTROLS[:-1], *RANDOM)
READ = ("successor", "pair")


def masks(order):
    """Rankings are fixed on fit. Array axes are mask, layer, head, K or V."""
    shift = np.zeros((len(MASKS), L*H, 2), dtype="f4")
    shift[1] = 1
    shift[2, :, 1] = 1
    shift[3, :, 0] = 1
    def add(name, ix):
        shift[MASKS.index(name), ix] = 1
    for n in BUDGETS:
        add("keep_"+str(n), order[0, :n])
        add("remove_"+str(n), order[0, n:])
    add("attention", order[1, :16])
    add("value_norm", order[2, :16])
    add("first_layer", np.arange(H))
    add("last_layer", np.arange(L*H-H, L*H))
    rng = np.random.default_rng(20261225)
    for k in RANDOM:
        add(k, rng.choice(L*H, 16, replace=False))
    return shift.reshape(len(MASKS), L, H, 2)


def mix(state, l, p, q, dk, dv, gk, gv):
    """Only the J query's access to the shifted S can be modified by a gate."""
    b, h, count, _, k = q.shape
    address = p[:, None, None, None].expand(-1, h, count, 2, -1)
    ordinary = (q.flatten(2, 3)@state.k[l].transpose(-1, -2)).reshape(b, h, count, 2, -1)
    edge = q.new_tensor([[0., 0.], [1., 0.]])
    def factor(g):
        return 1+(g.transpose(1, 2)[..., None, None]-1)*edge
    logits = ordinary.scatter_add(-1, address, (q@dk.transpose(-1, -2))*factor(gk))
    future = torch.arange(state.size) > p[:, None, None, :, None]
    a = (logits/np.sqrt(k)).masked_fill(future, -torch.inf).softmax(-1)
    base = (a.flatten(2, 3)@state.v[l]).reshape(b, h, count, 2, k)
    z = base+(a.gather(-1, address)*factor(gv))@dv
    return z.permute(0, 2, 3, 1, 4).reshape(b, count, 2, h*k)


def simulate(net, state, subject, shift, key, value, both=False, proxies=False):
    """Score only the successor at T and optionally also both sources.

    Each gate tensor has shape [row, variant, layer, head].
    The only input perturbation is an offset to the original S embedding.
    """
    p = positions(subject, state.size)
    b, v = key.shape[:2]
    base = local(state.x[0], p)
    x = (base+torch.stack((shift, torch.zeros_like(shift)), 1))[:, None].expand(-1, v, -1, -1)
    pattern = x.new_tensor([[0., 1.], [1., 1.]] if both else [[0., 1.]])
    final = start_query(state, v*len(pattern))
    proxy = []
    def outputs(changes):
        source = changes.permute(0, 2, 3, 1, 4)
        return (source[:, :, None]*pattern[:, :, None, None]).flatten(1, 2)
    for l in range(L):
        q, k, val = projections(net, l, x, p)
        dk = k-sources(state.k[l], p).transpose(1, 2)[:, :, None]
        dv = val-sources(state.v[l], p).transpose(1, 2)[:, :, None]
        if proxies:
            a = routing(state, l, p)[:, :, 1, 0]
            proxy.append(torch.stack((a, a*dv[:, :, 0, 0].detach().norm(dim=-1)), 1))
        if l < L-1:
            z = mix(state, l, p, q, dk, dv, key[:, :, l], value[:, :, l])
            x = net.finish(l, x, z)
        final = advance(net, state, l, final, p, outputs(dv), outputs(dk))
    return net.contrast(final).reshape(b, v, -1), torch.stack(proxy, 2) if proxies else None


@torch.no_grad()
def evaluate(net, state, subject, shift, grid, cap=16):
    result = []
    for arm in grid.split(cap):
        x = arm[None].expand(len(subject), -1, -1, -1, -1)
        result.append(simulate(net, state, subject, shift, x[..., 0], x[..., 1], both=True)[0])
    return torch.cat(result, 1).numpy()
