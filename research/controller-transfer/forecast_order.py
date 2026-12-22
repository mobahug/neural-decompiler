"""One partial ordinary run per test prompt, then lock every forecast.

The only calculated inputs are ordinary attention, head outputs, value vectors,
noun spans and number, plus surface punctuation and 'that'. No final scores.
"""
import sys

import numpy as np
import torch

from protocol import TEST, digest, read, save
from records import guard, manifest, run, validate, write_arrays
from reader import Network, batches, info, stack
from rule import collect, predict


@torch.inference_mode()
def main(path):
    guard("features.npz", "predictions.npz", "forecast.json")
    meta = run(["lock.json", "forecast_order.py"])
    freeze = read("lock.json")
    validate(freeze["run"])
    groups, model = manifest()["groups"], Network(path)
    features, forecasts = {}, {}
    for g in TEST:
        complete = []
        for batch, cache in batches(model, groups[g], targets=False):
            if cache or set(batch) != {"a", "v", "z"}:
                raise ValueError("unexpected data at inference")
            complete.append(batch)
        x = stack(complete)
        features.update({g+"_"+k: v for k, v in x.items()})
        data = collect(features, groups, [g])
        pred = predict(data, freeze["params"])
        forecasts.update({g+"_"+k: v for k, v in pred.items()})
        print(g, len(x["a"]), "unscored", flush=True)
    write_arrays("features.npz", features)
    write_arrays("predictions.npz", forecasts)
    save("forecast.json", {"run": {**meta, **info()}, "last_layer_run": 22,
                           "arrays": {f: digest(f) for f in ("features.npz", "predictions.npz")},
                           "n": sum(len(forecasts[g+"_plain"]) for g in TEST)})


if __name__ == "__main__":
    main(sys.argv[1])
