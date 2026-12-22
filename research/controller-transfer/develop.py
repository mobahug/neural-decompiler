"""Evaluate the two development gates and, only on success, single-site effects."""
import sys

import numpy as np
import torch

from protocol import TRAIN, digest, save
from records import guard, manifest, run, task, write_arrays
from reader import Network, batches, delta_at_target, dense_singleton, direct, info, stack


@torch.inference_mode()
def main(path):
    guard("development.json", "train.npz")
    meta = run(["reader.py", "develop.py"])
    model = Network(path)
    groups = manifest()["groups"]
    data = {"direct": direct(model)}
    output = {"run": {**meta, **info()}, "behavior": {}, "checks": {}}
    caches = {}
    for g in TRAIN:
        features, cache = zip(*batches(model, groups[g], True))
        caches[g] = cache
        data.update({g+"_"+k: v for k, v in stack(features).items()})
        c = torch.cat([x["c"] for x in cache]).numpy()
        data[g+"_c"] = c
        output["behavior"][g] = task(g, c)
        print(g, output["behavior"][g], flush=True)
    passing = all(row["pass"] for row in output["behavior"].values())
    output["gates_pass"] = passing
    if passing:
        plans = [(j, (t,)) for j in range(2) for t in range(3)]
        for g in TRAIN:
            group, pos = groups[g], groups[g]["positions"]
            chunks = []
            for i, cache in enumerate(caches[g]):
                sets = plans+([(0, ())] if i == 0 else [])
                scores = delta_at_target(model, cache, pos, sets)
                chunks.append(scores[:, :6].reshape(-1, 2, 3))
                if i == 0:
                    null = float((scores[:, -1]-cache["c"]).abs().max())
                    dense = torch.stack([dense_singleton(model, torch.tensor(group["tokens"][:4]), pos, j, t)
                                         for j, (t,) in plans], dim=1)
                    error = float((scores[:4, :6]-dense).abs().max())
                    output["checks"][g] = {"null_max_nat": null, "dense_max_nat": error,
                                           "dense": dense.tolist(), "null_rows": len(scores)}
                    if not np.isfinite([null, error]).all() or max(null, error) > .005:
                        raise ValueError("development check", null, error)
            data[g+"_edited"] = torch.cat(chunks).numpy()
            print(g, data[g+"_edited"].size, "edited, dense discrepancy", error, flush=True)
    write_arrays("train.npz", data)
    output["train_sha256"] = digest("train.npz")
    save("development.json", output)


if __name__ == "__main__":
    main(sys.argv[1])
