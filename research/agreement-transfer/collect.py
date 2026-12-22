"""Run only precommitted test edits, using authenticated ordinary donor values."""
import argparse
from pathlib import Path
import time

import torch

from interventions import measure
from lock import verify_code
from network import Network, cached, rows, run_info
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
    info = run_info(["lock.json", "predictions.json", "collect.py", "interventions.py"])
    freeze, forecasts = load("lock.json"), load("predictions.json")
    verify_code(freeze)
    if forecasts["run"]["files"]["lock.json"] != info["files"]["lock.json"]:
        raise ValueError("forecast lock mismatch")
    arms = [tuple(n.split("+")) for n in freeze["arms"]]
    model = Network(args.weights)
    output = {"run": info}
    start = time.monotonic()
    for group in freeze["groups"]:
        cache = cached(args.cache, group, forecasts[group]["cache_sha256"])
        if cache["c"].tolist() != forecasts[group]["inputs"]["c"]:
            raise ValueError("wrong ordinary contrasts")
        if cache["tokens"].tolist() != [t for f in rows(group) for t in f["tokens"]]:
            raise ValueError("wrong manifest")
        output[group] = measure(model, cache, arms, chunk=5)
        print(group, len(arms)*len(cache["c"]), "interventions", flush=True)
        del cache
    info["seconds"] = time.monotonic()-start
    save(args.out, output)


if __name__ == "__main__":
    main()
