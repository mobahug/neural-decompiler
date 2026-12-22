"""Store the one-sentence edits before the intervention phase."""
import sys
import time

import numpy as np
import torch

from contracts import L, checked, finish, load_npz, pair, start, validate, write_npz
from scalar_live import BLOCK, HEAD, SECTION, kv_changes, local
from solo_fit import ARMS, AXIS, copied, frames, single
from solo_inputs import SOLO
from transport import Network, batches, mix, update

FILES = ["solo-plan.md", "solo-lock.json", "solo-tokens.json", "solo_fit.py", "solo_inputs.py",
         "solo_run.py", "transport.py", "scalar_live.py", "scalar.py", "window_rule.py",
         "../agreement-transfer/network.py"]


@torch.no_grad()
def edit(net, g, bank, proposed, basis):
    whole = kv_changes(net, g, bank)[0][:, g["controller"]]
    projected = torch.as_tensor(proposed, dtype=torch.float32)[..., None]*basis
    changes = torch.cat([whole[:, None], projected], dim=1)
    out = net.layers[BLOCK]["attention.dense.weight"][:, SECTION]
    x = bank.x[BLOCK+1][:, None]+changes@out.T
    for l in range(BLOCK+1, L):
        w = net.layers[l]
        x = update(w, x, mix(w, x, bank, l))
    return net.contrast(x).numpy()


def main(phase, path):
    if phase not in ("forecast", "measure"):
        raise ValueError(phase)
    measure = phase == "measure"
    extra = ["solo-forecast.npz", "solo-forecast.json", "solo_score.py"] if measure else []
    name = "solo-"+phase
    info, t = start([name+".json", name+".npz"], FILES+extra)
    lock = validate("solo-lock.json")
    if measure:
        validate("solo-forecast.json")
        sealed = load_npz("solo-forecast.npz")
        basis = torch.tensor(lock["directions"], dtype=torch.float32)[list(AXIS)]
    net, grps, data, checks = Network(path), frames(), {}, {}
    for g in SOLO:
        frame = grps[g]
        j = frame["controller"]
        pos = frame["positions"][j]
        cs, ys, attention, q, first = [], [], [], [], 0
        for b in batches(net, frame):
            n = len(b.c)
            cs.append(b.c.numpy())
            if measure:
                ys.append(edit(net, frame, b, sealed[g+"_proposal"][first:first+n], basis))
            else:
                attention.append(b.attention[BLOCK][:, HEAD, pos:pos+2].double().numpy())
                # Only the paired controls need this quantity.
                q.append(local(frame, b)["parts"][:, j].astype(float).sum(1))
            first += n
        c = np.concatenate(cs)
        if measure:
            y = data[g] = np.concatenate(ys)
            checks[g] = dict(ordinary=checked(c, sealed[g+"_c"], "ordinary"),
                             zero=checked(y[:, ARMS.index("zero")], c, "zero"))
        else:
            data[g+"_c"] = c
            mass = data[g+"_attention"] = np.concatenate(attention)
            delta = data[g+"_q"] = np.concatenate(q)
            _, sign = pair(frame)
            own = single(mass, sign, lock["params"])
            paired = copied(delta, lock)
            data[g+"_proposal"] = np.column_stack([own, paired])
        print(g, len(c), round(time.monotonic()-t, 1))
    write_npz(name+".npz", data)
    finish(info, t, name+".json", [name+".npz"], checks=checks, order=ARMS if measure else ARMS[1:])


if __name__ == "__main__":
    main(*sys.argv[1:])
