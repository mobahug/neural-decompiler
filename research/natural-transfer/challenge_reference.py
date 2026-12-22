"""Independent full-sequence check for both constructions and both numbers."""
import torch
import transformers

from common import MODELS, arrays, check, finish, start, verify
from challenge import dataset
from route_reference import NativeRoute
from reference import load

FILES = ["reference.py", "route_reference.py", "route_defs.py", "cross_inputs.py",
         "challenge.py", "challenge-plan.md", "challenge-index.json", "twins.py",
         "corpus.py", "proposals.py", "calibration.py", "hf-pin.json", "challenge_reference.py",
         "challenge-measured.json", "challenge-measured.npz"]


@torch.no_grad()
def main():
    info, t = start("challenge-reference", FILES)
    info["transformers"] = transformers.__version__
    verify("challenge-measured")
    data = arrays("challenge-measured.npz")
    audit, checks = {}, {}
    rows = dataset()["rows"]
    for m in MODELS:
        ref = NativeRoute(m, *load(m), {})
        for i in range(8):
            k = m+"_"+str(i)
            c = audit[k] = ref.contrasts(rows[i])
            checks[k] = check(c, data["challenge_"+m+"_sections"][i, :len(c)], k)
        ref.close()
        del ref
    finish("challenge-reference", info, t, audit, checks=checks)
    print(max(checks.values()))


if __name__ == "__main__":
    main()
