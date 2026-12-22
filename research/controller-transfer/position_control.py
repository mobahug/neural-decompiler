"""Previous-token and two-token head clamps, both read out at the final adverb."""
import sys

import numpy as np
import torch

from ending_stats import GROUPS, IX
from position_stats import compare
from protocol import HEADS, digest, read, save
from records import arrays, guard, manifest, run, validate, write_arrays
from reader import BATCH, K, START, Network, block, dense, info, mlp


def intervene(model, tokens, role, check=False):
    """Full triangular attention over the entire prefix after editing p."""
    b = len(tokens)
    arms = [(), (-2,), (-2, -1)]+([(-1,)] if check else [])
    other = torch.arange(b) ^ (1 << role)
    x = model.emb[tokens].float()
    for l, w in enumerate(model.layers):
        if l == START:
            x = x.repeat(len(arms), 1, 1)
        ordinary, _, _, _, z = block(w, x)
        for layer, h in HEADS:
            if layer != l:
                continue
            s = slice(h*K, (h+1)*K)
            z = z.clone()
            for a, times in enumerate(arms):
                for t in times:
                    z[a*b:(a+1)*b, t, s] = z[other, t, s]
            ordinary = (dense(w, "attention.dense", z)+mlp(w, x))+x
        x = ordinary
    return model.contrast(x[:, -1]).reshape(len(arms), b).T.numpy()


@torch.inference_mode()
def main(path):
    guard("position.npz", "position.json")
    meta = run(["position-plan.md", "position_control.py", "position_stats.py", "position_reference.py",
                "reader.py", "ending_stats.py", "outcomes.npz", "channels.npz", "ending.json"])
    validate(read("ending.json")["run"])
    groups, raw, original = manifest()["groups"], arrays("outcomes.npz"), arrays("channels.npz")
    model = Network(path)
    new, checks = {}, {}
    for g in GROUPS:
        group = groups[g]
        tokens = torch.tensor(group["tokens"])[torch.as_tensor(IX)]
        role = int(g[1])-1
        if group["positions"][role] >= tokens.shape[1]-2 or group["positions"][-1] != tokens.shape[1]-2:
            raise ValueError("unexpected noun positions")
        # First batch includes a repeated last-only condition for numerical control.
        batches = [intervene(model, t, role, i == 0) for i, t in enumerate(tokens.split(BATCH))]
        result = np.concatenate([a[:, :3] for a in batches])
        checks[g] = {"plain_max": float(np.max(np.abs(result[:, 0]-raw[g+"_c"][IX]))),
                     "last_only_max": float(np.max(np.abs(batches[0][:, 3]-original[g][:BATCH, 1]))),
                     "last_only_replays": BATCH}
        if max(checks[g]["plain_max"], checks[g]["last_only_max"]) > .005:
            raise ValueError("score mismatch", g, checks[g])
        new[g] = result[:, 1:]
        print(g, checks[g], flush=True)
    write_arrays("position.npz", new)
    scores = compare(raw, original, new)
    save("position.json", {"run": {**meta, **info()}, "sha256": digest("position.npz"), "checks": checks, **scores})
    print(scores["tests"])


if __name__ == "__main__":
    main(sys.argv[1])
