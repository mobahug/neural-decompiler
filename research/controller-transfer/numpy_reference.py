"""Separate full-sequence NumPy implementation for the prescribed numerical sample."""
import subprocess
import sys
import time

import numpy as np

from protocol import HEADS, HERE, ROOT, TEST, TRAIN, WEIGHTS, digest, save
from records import arrays, guard, manifest

sys.path.insert(0, str(HERE.parent/"position-followup"))
import model as ref  # noqa: E402


def load_model(weights):
    if digest(weights) != WEIGHTS:
        raise ValueError("weights")
    old = ref.nouns
    try:
        # The earlier reader averages contrast rows. Replace its output list by is, are.
        ref.nouns = lambda: [(310, 403)]
        return ref.Pythia(weights)
    finally:
        ref.nouns = old


def forward(model, ids, pos, edits):
    """Variant 0 is the ordinary donor bank. No torch operations or prefix cache."""
    b, t = ids.shape
    x = np.tile(model.embed[ids].astype(np.float32), (1+len(edits), 1, 1))
    positions = np.broadcast_to(np.arange(t), x.shape[:2])
    causal = np.tri(t, dtype=bool)
    for l, w in enumerate(model.layers):
        q, k, v = [a.transpose(0, 2, 1, 3) for a in ref.projections(x, w, positions)]
        a = ref.attention_weights(q @ k.swapaxes(-1, -2), causal)
        mixed = (a @ v).transpose(0, 2, 1, 3)
        for site, (layer, h) in enumerate(HEADS):
            if l != layer:
                continue
            for i, (kind, j, chosen) in enumerate(edits, 1):
                if site not in chosen:
                    continue
                donors = np.arange(b) ^ (1 << j)
                r = slice(i*b, (i+1)*b)
                live = v[r, h].copy()
                pattern = a[r, h, -1]
                if kind == "noun":
                    live[:, pos[j]] = v[donors, h, pos[j]]
                elif kind in ("values", "output"):
                    live[:] = v[donors, h]
                    if kind == "output":
                        pattern = a[donors, h, -1]
                else:
                    raise ValueError(kind)
                # Reconstruct a weighted sum rather than adding an analytic delta.
                mixed[r, -1, h] = (live*pattern[..., None]).sum(1)
        x = ref.finish(x, w, mixed)
    return model.contrast(x[:, -1]).reshape(len(edits)+1, b).T


def references(g, train, outcomes, channels):
    if g in TRAIN:
        edits = [("noun", j, (h,)) for j in (0, 1) for h in range(3)]
        expected = np.column_stack([train[g+"_c"][:4], train[g+"_edited"][:4].reshape(4, 6)])
    else:
        all_heads = tuple(range(3))
        edits = [("noun", j, all_heads) for j in range(3)]
        edits += [(kind, int(g[1])-1, all_heads) for kind in ("values", "output")]
        expected = np.column_stack([outcomes[g+"_c"][:8], outcomes[g+"_patched"][:8], channels[g][:8]])
    return edits, expected


def main(weights):
    guard("numerics.json")
    groups = manifest()["groups"]
    model = load_model(weights)
    train, outcomes, channels = [arrays(f+".npz") for f in ("train", "outcomes", "channels")]
    files = ("numpy_reference.py", "../position-followup/model.py", "../position-followup/inputs.py",
             "manifest.json", "train.npz", "outcomes.npz", "channels.npz")
    output = {"numpy": np.__version__, "weights": WEIGHTS,
              "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
              "files": {p: digest(HERE/p) for p in files}}
    start = time.monotonic()
    for g in TRAIN+TEST:
        plans, expected = references(g, train, outcomes, channels)
        group = groups[g]
        actual = forward(model, np.asarray(group["tokens"][:len(expected)]), group["positions"], plans)
        err = np.abs(actual-expected)
        output[g] = {"n": err.size, "max": float(err.max()), "mean": float(err.mean()),
                     "c": actual.tolist(), "columns_after_plain": plans}
        print(g, err.size, output[g]["max"], flush=True)
    output["n"] = sum(output[g]["n"] for g in TRAIN+TEST)
    output["max"] = max(output[g]["max"] for g in TRAIN+TEST)
    output["pass"] = output["max"] <= .005
    output["seconds"] = time.monotonic()-start
    save("numerics.json", output)
    if not output["pass"]:
        raise SystemExit("Numerical tolerance failed")


if __name__ == "__main__":
    main(sys.argv[1])
