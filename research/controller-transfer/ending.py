"""Bounded follow-up. No predictor calls or new model training."""
import sys

import numpy as np
import torch

from diagnose import controls
from ending_stats import GROUPS, IX, compare
from protocol import HEADS, digest, read, save
from records import arrays, guard, manifest, run, validate, write_arrays
from reader import L, N, START, Network, batches, delta_at_target, dense, info, mlp, projections


def long_controls(model, cache, p, j):
    """Controller plus earlier tokens vs controller plus the live query's own value."""
    b = len(cache["c"])
    x = cache["x"].expand(2, b, N)
    partner = torch.arange(b) ^ (1 << j)
    for l in range(START, L):
        keys, values = cache[l]
        w = model.layers[l]
        q, k, v = projections(w, x.unsqueeze(-2), torch.tensor([keys.shape[2]-1]))
        left = q @ keys[:, :, :-1].transpose(-1, -2)
        last = (q*k).sum(-1, keepdim=True)
        a = (torch.cat((left, last), -1)/8.).softmax(-1)
        z = (a[..., :-1] @ values[:, :, :-1]+a[..., -1:]*v).squeeze(-2)
        for layer, h in HEADS:
            if l != layer:
                continue
            early = values[partner, h].clone()
            early[:, -1] = v[0, :, h, 0]
            self_and_noun = values[:, h].clone()
            self_and_noun[:, p] = values[partner, h, p]
            self_and_noun[:, -1] = values[partner, h, -1]
            z[0, :, h] = (a[0, :, h] @ early).squeeze(1)
            z[1, :, h] = (a[1, :, h] @ self_and_noun).squeeze(1)
        x = (dense(w, "attention.dense", z.reshape(2, b, N))+mlp(w, x))+x
    return model.contrast(x).T.contiguous().numpy()


@torch.inference_mode()
def main(path):
    guard("ending.npz", "ending.json")
    files = ("ending-plan.md", "ending.py", "ending_stats.py", "ending_reference.py", "reader.py",
             "diagnose.py", "evaluate.py", "outcomes.npz", "channels.npz", "results.json", "channels.json")
    meta = run(files)
    validate(read("channels.json")["run"])
    if digest("outcomes.npz") != read("results.json")["outcomes_sha256"] or digest("channels.npz") != read("channels.json")["sha256"]:
        raise ValueError("unrecognized raw data")
    raw, channels = arrays("outcomes.npz"), arrays("channels.npz")
    groups, model = manifest()["groups"], Network(path)
    data, replay = {}, {}
    for g in GROUPS:
        group = dict(groups[g])
        group["tokens"] = [group["tokens"][i] for i in IX]
        j = int(g[1])-1
        pos = group["positions"]
        if not all(t[-1] in (3164, 8505) and pos[-1] == len(t)-2 and pos[j] < pos[-1] for t in group["tokens"]):
            raise ValueError("ending contract")
        original, add = [], []
        for _, cache in batches(model, group, targets=True):
            original.append(cache["c"].numpy())
            add.append(long_controls(model, cache, pos[j], j))
        replay[g] = float(np.max(np.abs(np.concatenate(original)-raw[g+"_c"][IX])))
        if replay[g] > .005:
            raise ValueError("unmatched ordinary logits", g)
        group["tokens"] = [t[:-1] for t in group["tokens"]]
        group["length"] -= 1
        new, shorter = [], []
        for x, cache in batches(model, group, targets=True):
            new.append(cache["c"].numpy())
            noun = delta_at_target(model, cache, pos, [(j, (0, 1, 2))]).numpy()
            wider = controls(model, cache, torch.from_numpy(x["z"]), j)
            shorter.append(np.column_stack([noun, wider]))
        data[g+"_additional"] = np.concatenate(add)
        data[g+"_shortened"] = np.concatenate(shorter)
        data[g+"_c"] = np.concatenate(new)
        print(g, replay[g], "original max discrepancy, 1440 new edits", flush=True)
    write_arrays("ending.npz", data)
    result = compare(raw, channels, data)
    save("ending.json", {"run": {**meta, **info()}, "sha256": digest("ending.npz"), "replay": replay, **result})
    print(result["decision"])


if __name__ == "__main__":
    main(sys.argv[1])
