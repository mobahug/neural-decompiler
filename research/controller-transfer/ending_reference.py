"""Cross-check shortened scores and long-source interventions in full NumPy passes."""
import sys

import numpy as np

from ending_stats import GROUPS
from numpy_reference import forward, load_model, ref
from protocol import HEADS, HERE, digest, save
from records import arrays, guard, manifest, run


def long_check(model, ids, slot, j):
    b, t = ids.shape
    x = np.tile(model.embed[ids].astype(np.float32), (3, 1, 1))
    pos = np.broadcast_to(np.arange(t), x.shape[:2])
    causal = np.tri(t, dtype=bool)
    for l, w in enumerate(model.layers):
        q, k, v = [a.transpose(0, 2, 1, 3) for a in ref.projections(x, w, pos)]
        a = ref.attention_weights(q @ k.swapaxes(-1, -2), causal)
        mixed = (a @ v).transpose(0, 2, 1, 3)
        for layer, h in HEADS:
            if l != layer:
                continue
            for i, sources in enumerate([range(t-1), (slot, t-1)], 1):
                for row in range(b):
                    r, donor = i*b+row, row ^ (1 << j)
                    delta = v[donor, h]-v[r, h]
                    change = sum(a[r, h, -1, p]*delta[p] for p in sources)
                    mixed[r, -1, h] += change
        x = ref.finish(x, w, mixed)
    return model.contrast(x[:, -1]).reshape(3, b).T


def expected(raw, end, g):
    return {"long": np.column_stack([raw[g+"_c"][:8], end[g+"_additional"][:8]]),
            "short": np.column_stack([end[g+"_c"][:8], end[g+"_shortened"][:8]])}


def main(path):
    guard("ending-check.json")
    meta = run(["ending.npz", "ending.json", "ending_reference.py", "ending_stats.py",
                "numpy_reference.py", "outcomes.npz", "../position-followup/model.py"])
    model = load_model(path)
    groups = manifest()["groups"]
    raw, end = arrays("outcomes.npz"), arrays("ending.npz")
    output = {"run": meta, "n": 0, "max": 0.}
    for g in GROUPS:
        group = groups[g]
        ids, pos, j = np.asarray(group["tokens"][:8]), group["positions"], int(g[1])-1
        plans = [(m, j, (0, 1, 2)) for m in ("noun", "values", "output")]
        new = {"long": long_check(model, ids, pos[j], j), "short": forward(model, ids[:, :-1], pos, plans)}
        output[g] = {}
        for case, target in expected(raw, end, g).items():
            err = float(np.abs(target-new[case]).max())
            output[g][case] = {"c": new[case].tolist(), "max": err}
            output["max"] = max(output["max"], err)
            output["n"] += target.size
        print(g, "worst so far", output["max"], flush=True)
    save("ending-check.json", output)
    if output["max"] > .005:
        raise SystemExit("ending reference failed")


if __name__ == "__main__":
    main(sys.argv[1])
