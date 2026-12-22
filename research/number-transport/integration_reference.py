"""Independently locate a subject, edit the mixed output and replay the whole sequence."""
import sys
import time

import numpy as np

from contracts import digest, finish, prior, start, validate, write_npz
from integrate import NAMES, all_frames
from matched import MATCH
from reference import get_model, ref

FILES = ["integration-plan.md", "integration_reference.py", "integrate.py", "reference.py",
         "../position-followup/model.py", "../position-followup/inputs.py",
         "solo-lock.json", "matched.json", "solo-tokens.json"]


def sample(g):
    return np.r_[0:8, 128:136] if g in MATCH else np.arange(8)


def forward(net, codec, ids, lock):
    b, t = ids.shape
    x = net.embed[ids].astype(np.float32)
    choose = np.full((b, 2), -1)
    causal = np.tri(t, dtype=bool)
    direction = np.asarray(lock["directions"][0])
    params = lock["params"]
    for l, w in enumerate(net.layers):
        pos = np.broadcast_to(np.arange(t), x.shape[:2])
        q, k, v = [o.transpose(0, 2, 1, 3) for o in ref.projections(x, w, pos)]
        att = ref.attention_weights(q@k.swapaxes(-1, -2), causal)
        z = (att@v).transpose(0, 2, 1, 3)
        if l == 10:
            variants = [z.copy() for _ in range(5)]
            for i, tokens in enumerate(ids):
                words = [codec.decode([int(a)]).strip().lower() for a in tokens]
                slots = [j for j in range(1, t-1) if words[j-1] == "the" and words[j].isalpha()]
                if len(slots) != 3:
                    continue
                a = att[i, 1, -1].astype(float)
                j = max(slots, key=lambda p: a[p]+a[p+1])
                if j+1 == t-1:
                    continue
                plural = words[j][-1] == "s"
                choose[i] = [j, int(plural)]
                sign = 1 if plural else -1
                changes = [(a[j]+a[j+1])*params["sum"][0], params["constant"][0],
                           a[j]*params["two"][0]+a[j+1]*params["two"][1]]
                for changed, amount in zip(variants[1:4], changes, strict=True):
                    changed[i, -1, 1] = z[i, -1, 1]+sign*amount*direction
            z, x = np.concatenate(variants), np.tile(x, (5, 1, 1))
        x = ref.finish(x, w, z)
    return net.contrast(x[:, -1]).reshape(5, b).T, choose


def main(path, tokenizer):
    import tokenizers
    info, t = start(["integrated-check.json", "integrated-check.npz"], FILES)
    if digest(tokenizer) != prior.TOKENIZER:
        raise ValueError("tokenizer pin")
    codec = tokenizers.Tokenizer.from_file(str(tokenizer))
    info["tokenizers"] = tokenizers.__version__
    params = validate("solo-lock.json")
    net, grps, rows = get_model(path), all_frames(), {}
    for g in NAMES:
        ids = np.asarray(grps[g]["tokens"])[sample(g)]
        scores, choices = forward(net, codec, ids, params)
        rows[g+"_c"] = scores
        rows[g+"_selection"] = choices
        print(g, scores.size, round(time.monotonic()-t, 1))
    write_npz("integrated-check.npz", rows)
    finish(info, t, "integrated-check.json", ["integrated-check.npz"],
           columns=["ordinary", "sum", "constant", "two", "zero"])


if __name__ == "__main__":
    main(*sys.argv[1:])
