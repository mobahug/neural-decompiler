"""Freeze fitted constants and selected interventions using development data only."""
import argparse
from pathlib import Path

import numpy as np

from forecast import METHODS, fit, names, panel_outcomes, predict
from network import run_info
from stimuli import digest, HERE, load, save

FILES = ("competition.md", "diagnostics.md", "discovery.json", "forecast.py", "lock.py", "features.py",
         "network.py", "interventions.py", "stimuli.py", "behavior.py", "ordinary.py", "collect.py", "analysis.py")


def lock(discovery):
    params = fit(discovery)
    y = panel_outcomes(discovery)
    fitted = predict(discovery["inputs"], params)
    pairs = [n for n in names(params["heads"]) if "+" in n]
    train = {m: float(np.mean([np.abs(y[n]-fitted[n][m]) for n in pairs])) for m in METHODS}
    train["mean_abs_I"] = float(np.mean([np.abs(y[n]-sum(y[h] for h in n.split("+"))) for n in pairs]))
    sets = {**discovery["sets"]}
    for kind, sequence in discovery["curves"].items():
        sets.update({f"{kind}_{i}": arm for i, arm in enumerate(sequence, 1)})
    arms = sorted(set(names(params["heads"])) | {"+".join(sorted(x)) for x in sets.values()})
    if not (sets["top_2"] == sets["greedy_2"] == ["L13.H10", "L22.H11"] and
            sets["md2"] == ["L04.H02", *sets["top_2"]]):
        raise ValueError("unexpected discovery, review instead of reusing this study lock")
    return {"sets": sets, "k": discovery["k"], "arms": arms,
            "params": params, "in_sample_only": train, "groups": ["L", "P", "R"]}


def verify_code(freeze):
    for f, sha in freeze["run"]["files"].items():
        if digest(HERE/f) != sha:
            raise ValueError(f"changed after freeze: {f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    info = run_info(FILES)
    result = lock(load("discovery.json"))
    save(args.out, {"run": info, **result})
    print("Fixed arms", len(result["arms"]), "per group", len(result["arms"])*240)
