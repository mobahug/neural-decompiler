"""One unedited L/P/R run, then save every conditional forecast. No patcher import."""
import argparse
from pathlib import Path

import torch

from behavior import metrics
from features import inputs
from forecast import predict
from lock import verify_code
from network import Network, capture, run_info
from stimuli import load, save


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights")
    parser.add_argument("cache")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    info = run_info(["lock.json", "ordinary.py", "forecast.py", "features.py"])
    freeze = load("lock.json")
    verify_code(freeze)
    model = Network(args.weights)
    output = {"run": info}
    for group in freeze["groups"]:
        cache, sha = capture(model, group, args.cache)
        data = inputs(model, cache, freeze["params"]["heads"], freeze["params"]["axes"])
        output[group] = {"cache_sha256": sha, "inputs": data, "measures": metrics(data["c"]),
                         "predictions": predict(data, freeze["params"])}
        del cache
    save(args.out, output)
    for group in freeze["groups"]:
        print(group, output[group]["measures"])


if __name__ == "__main__":
    main()
