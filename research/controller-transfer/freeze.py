"""Fit and seal the rule and comparator parameters using only development measurements."""
import numpy as np

from protocol import TRAIN, digest, read, save
from records import arrays, guard, manifest, run, validate
from rule import CAUSAL, PLAIN, ROLE, collect, fit, predict

LOCK = ("channel-control.md", "train.npz", "development.json", "reader.py", "develop.py",
        "rule.py", "evaluate.py", "freeze.py", "forecast_order.py", "measure.py", "diagnose.py",
        "test_controller.py")


def main():
    guard("lock.json")
    meta = run(LOCK)
    d = read("development.json")
    validate(d["run"])
    if not d["gates_pass"] or d["train_sha256"] != digest("train.npz"):
        raise ValueError("development gate")
    groups, raw = manifest()["groups"], arrays("train.npz")
    params = fit(raw, groups)
    pred = predict(collect(raw, groups, TRAIN), params)
    hit = []
    for i, block in enumerate(np.split(pred["choice"][:, :, -1], 2)):
        hit.append(int((block[:, i] > block[:, 1-i]).sum()))
    result = {"run": meta, "role": ROLE, "plain": PLAIN, "edit": CAUSAL,
              "params": params, "D_choice_correct_by_group": hit}
    save("lock.json", result)
    print("Causal slopes", params["edit"]["rule"], "D controller hits", hit)


if __name__ == "__main__":
    main()
