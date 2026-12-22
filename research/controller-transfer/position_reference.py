"""Independently replay the two position controls and verify the last-only score."""
import sys

import numpy as np

from ending_stats import GROUPS
from numpy_reference import load_model, ref
from protocol import HEADS, save
from records import arrays, guard, manifest, run


def dense(model, ids, j):
    b, t = ids.shape
    x = np.tile(model.embed[ids].astype(np.float32), (4, 1, 1))
    pos = np.broadcast_to(np.arange(t), x.shape[:2])
    causal = np.tri(t, dtype=bool)
    for l, w in enumerate(model.layers):
        q, k, v = [a.transpose(0, 2, 1, 3) for a in ref.projections(x, w, pos)]
        a = ref.attention_weights(q @ k.swapaxes(-1, -2), causal)
        mixed = (a @ v).transpose(0, 2, 1, 3)
        for layer, h in HEADS:
            if l == layer:
                for r in range(b):
                    donor = r ^ (1 << j)
                    for arm, places in enumerate(((t-1,), (t-2,), (t-2, t-1)), 1):
                        for p in places:
                            mixed[arm*b+r, p, h] = a[donor, h, p] @ v[donor, h]
        x = ref.finish(x, w, mixed)
    return model.contrast(x[:, -1]).reshape(4, b).T


def expected(raw, ch, p, g):
    return np.column_stack([raw[g+"_c"][:8], ch[g][:8, 1], p[g][:8]])


def main(path):
    guard("position-check.json")
    meta = run(["position_reference.py", "position.npz", "position.json", "numpy_reference.py",
                "../position-followup/model.py", "outcomes.npz", "channels.npz"])
    model = load_model(path)
    groups = manifest()["groups"]
    raw, channels, position = [arrays(n+".npz") for n in ("outcomes", "channels", "position")]
    result = {"run": meta, "n": 0, "max": 0.}
    for g in GROUPS:
        out = dense(model, np.asarray(groups[g]["tokens"][:8]), int(g[1])-1)
        err = float(np.abs(out-expected(raw, channels, position, g)).max())
        result[g] = {"c": out.tolist(), "max": err}
        result["max"] = max(result["max"], err)
        result["n"] += out.size
        print(g, err, flush=True)
    save("position-check.json", result)
    if result["max"] > .005:
        raise SystemExit("Failed check")


if __name__ == "__main__":
    main(sys.argv[1])
