"""Audit one-sentence edits, paired controls, sign and scale without PyTorch."""
import sys

import numpy as np

from contracts import TOL, checked, pair, read, validate
from solo_fit import ARMS, copied, fit, frames, single
from solo_inputs import SOLO, create
from solo_reference import expected
from solo_score import evaluate
from verify import ledger, same


def main():
    if not __debug__:
        raise ValueError("use Python without optimization")
    if len(sys.argv) > 1:
        assert create(sys.argv[1]) == read("solo-tokens.json")
    grps = frames()
    original = read("tokens.json")
    old = set(sum(original["development"]+original["test"]+read("matched.json")["triples"], []))
    words = sum(read("solo-tokens.json")["triples"], [])
    assert len(set(words)) == 144 and not old.intersection(words)
    lock = validate("solo-lock.json")
    for k, x in fit().items():
        same(x, lock[k])
    validate("solo-forecast.json")
    check = validate("solo-measure.json")
    cert = validate("solo-check.json")
    f, y, ref = [ledger(k) for k in ("solo-forecast", "solo-measure", "solo-check")]
    worst, count = 0., 0
    for g in SOLO:
        frame = grps[g]
        donor, sign = pair(frame)
        ids = np.asarray(frame["tokens"])
        pos = frame["positions"][frame["controller"]]
        assert np.all((ids[donor] != ids) == (np.arange(frame["length"]) == pos))
        mass = f[g+"_attention"]
        # The first seven proposals are invariant to any changes in the other rows.
        alone = np.vstack([single(a[None], s[None], lock["params"])
                           for a, s in zip(mass, sign, strict=True)])
        paired = copied(f[g+"_q"], lock)
        same(np.column_stack([alone, paired]), f[g+"_proposal"])
        same(check["checks"][g]["zero"], checked(y[g][:, ARMS.index("zero")], f[g+"_c"], "zero"))
        assert check["checks"][g]["ordinary"] <= TOL
        diff = checked(ref[g], expected(g, f, y), "independent")
        same(cert["checks"][g], diff)
        count += ref[g].size
        worst = max(worst, diff)
    assert cert["passed"] and cert["maximum"] == worst and cert["n"] == count
    output = validate("solo-results.json")
    del output["run"]
    same(output, evaluate())
    print("All 2304 single-sentence proposals, paired gains, scores and lexical intervals verified")
    print("Dense reference", count, "max error", worst)
    print(output["criteria"])


if __name__ == "__main__":
    main()
