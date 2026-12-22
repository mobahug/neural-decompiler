"""Run D once. No test prompts or edits."""
import argparse
from pathlib import Path

import numpy as np
import torch

from network import Network, capture, rows, run_info
from stimuli import HERE, save

FILES = ("design.md", "stimuli.py", "network.py", "behavior.py")


def metrics(logits):
    c = np.asarray(logits, dtype=float).reshape(-1, 4)
    if not np.isfinite(c).all():
        raise ValueError("nonfinite")
    correct = c * [1, -1, 1, -1] > 0
    sizes = c[:, ::2] - c[:, 1::2]
    a, b = correct[:, 1], correct[:, 2]
    stats = {"n_families": len(c), "prompts": c.size, "correct": int(correct.sum()),
             "match_correct": int(correct[:, [0, 3]].sum()), "conflict_correct": int(a.sum()+b.sum()),
             "plural_subject_sg_n_correct": int(a.sum()), "singular_subject_pl_n_correct": int(b.sum()),
             "right_direction": int((sizes > 0).sum()), "strong": int((sizes >= 1).sum()),
             "median_shift": float(np.median(sizes)),
             "median_by_cell": np.median(c, axis=0).tolist()}
    stats["passes"] = bool((a.mean()+b.mean())/2 >= .6 and min(a.mean(), b.mean()) >= .5 and
                           (sizes > 0).mean() >= .75 and np.median(sizes) >= 1.0)
    return stats


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights")
    parser.add_argument("cache")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    info = run_info(FILES)
    cache, sha = capture(Network(args.weights), "D", args.cache)
    scores = cache["c"].numpy().reshape(36, 4)
    result = metrics(scores)
    anchor = {f["id"]: float(scores[i, 2*f["anchor"]+1] - scores[i, 2*f["anchor"]])
              for i, f in enumerate(rows("D"))}
    result["md2_anchors_strong"] = sum(x <= -1 for x in anchor.values())
    result["md2_gate"] = result["md2_anchors_strong"] >= 30
    save(args.out, {"run": info, "cache_sha256": sha, "measures": result, "c": scores.tolist(), "anchors": anchor})
    print(result)


if __name__ == "__main__":
    main()
