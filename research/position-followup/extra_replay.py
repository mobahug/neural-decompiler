"""Agreement check for all five archived subsets of T in each older set."""
import argparse
from pathlib import Path

from extra_sets import FILES, PANEL, archive_gate, panel
from model import Batch, Pythia
from replay import BOUND, save, stamp

PANEL_FILES = (*BOUND, "interaction-plan.md", "extra_sets.py", "extra_replay.py")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    run = stamp(PANEL_FILES)
    model = Pythia(args.weights)
    result = {}
    for name in PANEL:
        ids, seqs, _ = panel(name)
        result[name] = archive_gate(name, Batch(model, seqs), ids)
        print(name, result[name], flush=True)
    save(args.output, {"run": run, "archive": FILES, "sets": result})


if __name__ == "__main__":
    main()
