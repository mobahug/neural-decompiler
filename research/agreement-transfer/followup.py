"""Descriptive analysis after testing. Read existing edits only. No new gate."""
import sys

import numpy as np

from analysis import summary
from forecast import observed
from stimuli import load, save


def extra_checks():
    pred, edited, locked = [load(p+".json") for p in ("predictions", "edits", "lock")]
    arms = {m: "+".join(a) for m, a in locked["sets"].items()}
    output = {}
    for name in ("L", "P", "R", "PR"):
        c = np.stack([np.asarray(pred[g]["inputs"]["c"]).reshape(60, 4) for g in name], axis=1)
        correct = c*[1, -1, 1, -1] > 0
        all_y = {g: observed(pred[g]["inputs"]["c"], edited[g]) for g in name}

        def toward(arm):
            return np.stack([all_y[g][arm].reshape(60, 4) for g in name], axis=1)

        result = {"originally_correct": int(correct.sum()), "flips": {}, "third": {}}
        pair = toward(arms["top_2"])
        for method in ["top_1", "top_2", "old_three", "md2", "greedy", "top", "dla", "attention"]:
            new = np.stack([np.asarray(edited[g][arms[method]]).reshape(60, 4) for g in name], axis=1)
            flip = (c*new < 0) & correct
            result["flips"][method] = int(flip.sum())
        for method in ("md2", "greedy", "top"):
            head, = sorted(set(locked["sets"][method])-set(locked["sets"]["top_2"]))
            incremental = toward(arms[method])-pair
            effect = {"head": head, "signed_increment": summary(incremental)}
            if head in all_y[name[0]]:
                single = toward(head)
                effect["alone"] = summary(single)
                effect["increment_minus_alone"] = summary(incremental-single)
            else:
                effect["alone"] = None
            result["third"][method] = effect
        output[name] = result
    return output


if __name__ == "__main__":
    save(sys.argv[1], extra_checks())
