"""After the forecast commit, evaluate unedited c and the joint noun interventions."""
import sys

import numpy as np
import torch

from protocol import TEST, digest, read, save
from records import arrays, guard, manifest, run, validate, write_arrays
from reader import Network, batches, delta_at_target, info, stack
from evaluate import score


@torch.inference_mode()
def main(path):
    guard("outcomes.npz", "results.json")
    meta = run(["lock.json", "measure.py", "forecast.json", "features.npz", "predictions.npz"])
    validate(read("lock.json")["run"])
    sealed = read("forecast.json")
    validate(sealed["run"])
    if any(digest(f) != h for f, h in sealed["arrays"].items()):
        raise ValueError("unsealed forecasts")
    features, predictions = arrays("features.npz"), arrays("predictions.npz")
    groups, model = manifest()["groups"], Network(path)
    data = {}
    for g in TEST:
        group = groups[g]
        completed, plain, patched = [], [], []
        for x, cache in batches(model, group, targets=True):
            completed.append(x)
            c = delta_at_target(model, cache, group["positions"], [(i, (0, 1, 2)) for i in range(3)])
            plain.append(cache["c"].numpy())
            patched.append(c.numpy())
        for k, v in stack(completed).items():
            if not np.array_equal(features[g+"_"+k], v):
                raise ValueError("ordinary features changed", g, k)
        data[g+"_c"] = np.concatenate(plain)
        data[g+"_patched"] = np.concatenate(patched)
        print(g, len(data[g+"_c"]), "ordinary and", data[g+"_patched"].size, "joint", flush=True)
    write_arrays("outcomes.npz", data)
    report = score(predictions, data)
    save("results.json", {"run": {**meta, **info()}, "outcomes_sha256": digest("outcomes.npz"), **report})
    for name, result in report["panels"].items():
        print(name, result["transfer_gates"], result["beats"])


if __name__ == "__main__":
    main(sys.argv[1])
