"""Prespecified, separate all-values and whole-head controls on rotation 0."""
import sys

import numpy as np
import torch

from protocol import HEADS, TEST, digest, read, save
from records import arrays, guard, manifest, numbers, run, validate, write_arrays
from reader import H, L, N, START, Network, batches, dense, info, mlp, projections
from evaluate import BOOT, PANELS, ci

CHANNELS = ("noun_only", "all_values", "whole_output")
IX = (np.arange(36)[:, None]*24+np.arange(8)).ravel()


def controls(model, cache, head_z, role):
    b = len(cache["c"])
    x = cache["x"].expand(2, b, N)
    partner = torch.arange(b) ^ (1 << role)
    for l in range(START, L):
        keys, values = cache[l]
        w = model.layers[l]
        q, k, v = projections(w, x.unsqueeze(-2), torch.tensor([keys.shape[2]-1]))
        left = q @ keys[:, :, :-1].transpose(-1, -2)
        last = (q*k).sum(-1, keepdim=True)
        a = (torch.cat((left, last), -1)/8.).softmax(-1)
        z = (a[..., :-1] @ values[:, :, :-1]+a[..., -1:]*v).squeeze(-2)
        for t, (layer, h) in enumerate(HEADS):
            if l == layer:
                z[0, :, h] = (a[0, :, h] @ values[partner, h]).squeeze(1)
                z[1, :, h] = head_z[partner, t]
        x = (dense(w, "attention.dense", z.reshape(2, b, N))+mlp(w, x))+x
    return model.contrast(x).T.contiguous().numpy()


def compare(codes, raw, extra):
    shifts, gaps, full = [], [], []
    for g in codes:
        j = int(g[1])-1
        c = raw[g+"_c"][IX]
        pair = c[np.arange(len(IX)) ^ (1 << j)]
        n = numbers(len(IX), 3)[:, j]
        edits = np.column_stack([raw[g+"_patched"][IX, j], extra[g]])
        shifts.append(((c[:, None]-edits)*n[:, None]).reshape(36, 8, 3))
        gaps.append(np.abs(edits-pair[:, None]).reshape(36, 8, 3))
        full.append((c-pair)*n)
    delta = np.stack(shifts, axis=1).mean((1, 2))
    distance = np.stack(gaps).mean((0, 1, 2))
    baseline = float(np.mean(full))
    result = {"mean_full": baseline, "n": len(codes)*len(IX)}
    for i, method in enumerate(CHANNELS):
        shift = float(delta[:, i].mean())
        result[method] = {"oriented": shift, "fraction": shift/baseline if baseline else None,
                          "donor_mae": float(distance[i])}
        if i:
            added = delta[:, i]-delta[:, i-1]
            result[method]["minus_previous"] = float(added.mean())
            result[method]["ci"] = ci(BOOT @ added)
    return result


@torch.inference_mode()
def main(path):
    guard("channels.npz", "channels.json")
    meta = run(["results.json", "outcomes.npz", "diagnose.py", "lock.json"])
    validate(read("lock.json")["run"])
    scored = read("results.json")
    validate(scored["run"])
    if digest("outcomes.npz") != scored["outcomes_sha256"]:
        raise ValueError("unrecognized outcomes")
    raw, groups, model = arrays("outcomes.npz"), manifest()["groups"], Network(path)
    extra = {}
    for g in TEST:
        group = dict(groups[g])
        group["tokens"] = [group["tokens"][i] for i in IX]
        plain, arms = [], []
        for x, cache in batches(model, group, targets=True):
            plain.append(cache["c"].numpy())
            arms.append(controls(model, cache, torch.from_numpy(x["z"]), int(g[1])-1))
        if not np.allclose(np.concatenate(plain), raw[g+"_c"][IX], atol=.005, rtol=0.):
            raise ValueError("mismatch", g)
        extra[g] = np.concatenate(arms)
        print(g, extra[g].size, "additional controls", flush=True)
    write_arrays("channels.npz", extra)
    save("channels.json", {"run": {**meta, **info()}, "sha256": digest("channels.npz"),
                           "panels": {k: compare(v, raw, extra) for k, v in PANELS.items()},
                           "patterns": {g: compare([g], raw, extra) for g in TEST}})


if __name__ == "__main__":
    main(sys.argv[1])
