"""Independently replay both directions of four complete attested pairs."""
from collections import defaultdict

import numpy as np
import torch
import transformers

from common import MODELS, arrays, check, finish, start, verify
from cross_inputs import names
from reference import Reference, load
from twins import dataset


@torch.no_grad()
def main():
    job = "twins-reference"
    info, t = start(job, ["corpus.py", "proposals.py", "calibration.py", "twins-index.json", "twins.py",
                          "cross_inputs.py", "reference.py", "twins_reference.py", "development.json",
                          "twins-forecast.json", "twins-forecast.npz", "twins-measured.json", "twins-measured.npz",
                          "hf-pin.json", "sensitivity-plan.md"])
    info["transformers"] = transformers.__version__
    lock = verify("development")["lock"]
    verify("twins-forecast")
    verify("twins-measured")
    prior = arrays("twins-forecast.npz")
    raw = arrays("twins-measured.npz")
    rows = dataset()["rows"]
    result, checks = defaultdict(list), {}
    selected = list(range(8))
    for model in MODELS:
        ref = Reference(model, *load(model), lock)
        for i in selected:
            out = ref.paired(rows[i], prior, i)
            for k, v in out.items():
                result[k].append(v)
        ref.close()
        del ref
        from common import settings
        target = np.column_stack([prior[model+"_c"], prior[model+"_donor"], raw[model+"_across"],
                                  *[raw[s+"_edit"] for s in settings(model)]])
        checks[model] = check(target[selected], np.stack(result[model+"_paired"]), model)
    data = {k: np.stack(v) for k, v in result.items()}
    for key, value in data.items():
        if not key.endswith("_paired"):
            checks[key] = check(prior[key][selected], value, key)
    finish(job, info, t, data, checks=checks, pairs=selected, columns={m: names(m) for m in MODELS})
    print(checks)


if __name__ == "__main__":
    main()
