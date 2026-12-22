"""Verify the tokenizer and checkpoint for one model, or fetch missing files on request."""
import argparse

from study import MODELS, TOKEN, WEIGHT, load
from sources import ensure


def setup(model, download=False):
    pins = load("../natural-transfer/sources.json")
    for path in (TOKEN[model], WEIGHT[model]):
        ensure(path, pins[path], download)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--download", action="store_true", help="download missing files after selecting the model")
    args = p.parse_args()
    setup(args.model, args.download)
