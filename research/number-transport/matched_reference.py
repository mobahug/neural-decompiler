"""Full-sequence cross-check of all three competing axes and all candidate edits."""
import sys
import time

import numpy as np

from contracts import TOL, finish, load_npz, start, validate, write_npz
from matched import MATCH
from reference import get_model, ref
from scalar import ARMS, groups

FILES = ["reference.py", "matched_reference.py", "matched.json", "axes.json", "matched-forecast.json",
         "matched-edits.json", "scalar.py", "../position-followup/model.py", "../position-followup/inputs.py"]
SAMPLE = np.r_[0:8, 128:136]


def forward(net, g, axes):
    ids = np.asarray(g["tokens"])[SAMPLE]
    b, t = ids.shape
    x = net.embed[ids].astype(np.float32)
    causal = np.tri(t, dtype=bool)
    # Dense through L10. Then branch on the head intervention and independently
    # run all tokens for every variant through all remaining blocks.
    for layer, w in enumerate(net.layers):
        pos = np.broadcast_to(np.arange(t), x.shape[:2])
        q, k, v = [o.transpose(0, 2, 1, 3) for o in ref.projections(x, w, pos)]
        pat = ref.attention_weights(q@k.swapaxes(-1, -2), causal)
        z = (pat@v).transpose(0, 2, 1, 3)
        if layer == 10:
            variants = [z]
            initial = z[:, -1, 1]
            for j, p in enumerate(g["positions"]):
                flip = np.arange(b) ^ (1 << j)
                take = slice(p, p+2)

                def whole_or_pair(where):
                    keys = k[:, 1].copy()
                    vals = v[:, 1].copy()
                    keys[:, where] = k[flip, 1, where]
                    vals[:, where] = v[flip, 1, where]
                    raw = q[:, 1, -1:]@keys.swapaxes(-1, -2)
                    a = ref.attention_weights(raw, causal[-1:])
                    return (a@vals)[:, 0]

                def values_only(where):
                    vals = v[:, 1].copy()
                    vals[:, where] = v[flip, 1, where]
                    return (pat[:, 1, -1, :, None]*vals).sum(1)

                target = values_only(take)
                delta = target.astype(float)-initial
                # Explicit rank-one matrices independent of the production dot product.
                ro = [delta@np.outer(u, u) for u in axes]
                replacements = dict(whole=whole_or_pair(slice(0, t-1)), pairKV=whole_or_pair(take),
                                    pairV=target, other63=target-ro[0], gradient=initial+ro[0],
                                    logit=initial+ro[1], mean=initial+ro[2], noun=values_only(p),
                                    successor=values_only(p+1), zero=initial)
                for key in ARMS:
                    edited = z.copy()
                    edited[:, -1, 1] = replacements[key]
                    variants.append(edited)
            x, z = np.tile(x, (len(variants), 1, 1)), np.concatenate(variants)
        x = ref.finish(x, w, z)
    return net.contrast(x[:, -1]).reshape(-1, b).T


def target(g, prior, raw):
    return np.column_stack([prior[g+"_c"][SAMPLE], raw[g][SAMPLE].reshape(len(SAMPLE), -1)])


def main(path):
    info, t = start(["matched-check.json", "matched-check.npz"], FILES)
    for name in ("axes", "matched-forecast", "matched-edits"):
        validate(name+".json")
    dirs = load_npz("axes.npz")["directions"]
    pred, raw = load_npz("matched-forecast.npz"), load_npz("matched-edits.npz")
    net, grps, rows, errors = get_model(path), groups(), {}, {}
    for g in MATCH:
        rows[g] = forward(net, grps[g], dirs)
        errors[g] = float(np.max(np.abs(rows[g]-target(g, pred, raw))))
        print(g, rows[g].size, errors[g], round(time.monotonic()-t, 1))
    maximum = max(errors.values())
    write_npz("matched-check.npz", rows)
    finish(info, t, "matched-check.json", ["matched-check.npz"], checks=errors,
           n=sum(v.size for v in rows.values()), maximum=maximum, passed=maximum <= TOL)
    if not maximum <= TOL:
        raise SystemExit("Full sequence check failed")


if __name__ == "__main__":
    main(sys.argv[1])
