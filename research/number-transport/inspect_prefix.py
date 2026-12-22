"""Print one measured example from the archive without loading model weights."""
import argparse

import numpy as np

from compact import DIRECTION, from_prefix
from contracts import TEST, load_npz, read
from integrate import NAMES, all_frames
from matched import MATCH


def show(name, i):
    g = all_frames()[name]
    if not 0 <= i < len(g["tokens"]):
        raise ValueError(f"{name} has row indices 0 to {len(g['tokens'])-1}")
    data = load_npz("integrated.npz")
    decoder = read("integrated.json")["pieces"]
    tokens = [decoder[str(t)] for t in g["tokens"][i]]
    weights = data[name+"_row"][i]
    c = data[name+"_c"]
    j = g["controller"]
    if name in TEST:
        whole = load_npz("window-edits.npz")[name][i, 5]
    elif name in MATCH:
        whole = load_npz("matched-edits.npz")[name][i, j, 0]
    else:
        whole = load_npz("solo-measure.npz")[name][i, 0]
    print("".join(tokens), "…")
    print("Intended subject", tokens[g["positions"][j]].strip())
    if data[name+"_selection"][i, 0] >= 0:
        chosen, plural, delta = from_prefix(tokens, weights)
        print("Rule selects", tokens[chosen].strip(), "and prefers", "are" if plural else "is")
        print("Attention on the noun and next word", *np.round(weights[chosen:chosen+2], 4))
        print("Scalar added along the learned direction", round(float(delta@DIRECTION), 4))
    else:
        print("Rule declined this input. The ledger uses a zero change.")
    print("Logit(is) minus logit(are) in nats")
    for title, v in (("Unedited", c[i]), ("Subject flip", c[i ^ (1 << j)]),
                     ("Whole earlier input to L10.H1", whole),
                     ("One-sentence sum", data[name+"_y"][i, 0])):
        print(f"  {title:<31} {v:+7.3f}   {'is' if v > 0 else 'are':<3}   change {v-c[i]:+7.3f}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("frame", choices=NAMES, nargs="?", default="M2a")
    cli.add_argument("row", type=int, nargs="?", default=58)
    args = cli.parse_args()
    show(args.frame, args.row)
