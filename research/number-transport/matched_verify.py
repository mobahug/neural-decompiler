"""Array-only replay of matched selection, interventions and all uncertainty."""
import sys

import numpy as np

from contracts import (DEV, HERE, TOL, checked, groups, read, validate)
import matched
import matched_reference
import matched_score
import scalar
from verify import ledger, same
from window_rule import READER, numbers


def stimuli(token_path=None):
    original = read("matched.json")
    data = scalar.groups()
    if token_path:
        assert matched.create(token_path) == original
    old = read("tokens.json")
    from stimulus import prior
    used = prior.PEOPLE + prior.OBJECTS + sum(old["development"]+old["test"], [])
    fresh = sum(original["triples"], [])
    assert len(set(fresh)) == len(fresh) == 96
    assert not {w+s for w in fresh for s in ("", "s")} & {w+s for w in used for s in ("", "s")}
    for g, group in data.items():
        ids = np.asarray(group["tokens"])
        assert ids.shape == (256, 11)
        assert not np.any(ids == 13)
        ix = scalar.donors(len(ids))
        for j in range(3):
            assert np.all((ids[ix[:, j]] != ids) == (np.arange(11) == group["positions"][j]))
        first = np.asarray(data["M1"+g[-1]]["tokens"])
        np.testing.assert_array_equal(np.sort(first, axis=1), np.sort(ids, axis=1))
        cols = [0, 1, 4, 5, 7, 8, 9, 10]
        np.testing.assert_array_equal(first[:, cols], ids[:, cols])
        assert (ids[:, [2, 3, 6][group["controller"]]] == 326).all()
    return data


def fitted():
    dev, raw, win = ledger("development"), ledger("axes"), ledger("window-forecast")
    grps, receipt = groups(), validate("axes.json")
    before = {g: scalar.bundle(g, raw) for g in DEV}
    m = []
    for g in DEV:
        j = grps[g]["controller"]
        a = before[g]
        same(a["z"], win[g+"_z"])
        m.append(a["z"]*numbers(len(a["c"]))[:, [j]])
        same(a["c"], dev[g+"_c"])
        check = dict(ordinary=0.,
                     zero=checked(a["edited"][:, :, -1], a["c"][:, None], "zero"),
                     single=checked(a["edited"][:, j, 0], dev[g+"_single"][:, READER], "single"))
        same(receipt["checks"][g], check)
    dirs = np.stack([scalar.unit(d) for d in (dev["directions"][10, 1],
                                              raw["logit"], np.concatenate(m).mean(0))])
    same(raw["directions"], dirs)
    same((dirs*dirs).sum(1), np.ones(3))
    gains = scalar.calibrate(before, grps, dev, dirs)
    same(gains, receipt["gain"])
    return dirs, gains


def main():
    if not __debug__:
        raise ValueError("use Python without optimization")
    grps = stimuli(sys.argv[1] if len(sys.argv) > 1 else None)
    dirs, gains = fitted()
    params = validate("window-forecast.json")["fit"]
    validate("matched-forecast.json")
    check = validate("matched-edits.json")
    ref = validate("matched-check.json")
    pred, raw, second = [ledger(k) for k in ("matched-forecast", "matched-edits", "matched-check")]
    worst, count = 0., 0
    for g in matched.MATCH:
        data = scalar.bundle(g, pred)
        output, roles = scalar.observe(grps[g], data, params)
        same(output, data["output"])
        same(roles, data["choice"])
        same(scalar.forecast(data, dirs, gains), data["causal"])
        assert np.all(roles[:, -1] == grps[g]["controller"])
        same(check["checks"][g]["zero"], checked(raw[g][:, :, -1], data["c"][:, None], "zero"))
        assert check["checks"][g]["ordinary"] <= TOL
        target = matched_reference.target(g, pred, raw)
        err = checked(target, second[g], "NumPy "+g)
        same(err, ref["checks"][g])
        worst = max(worst, err)
        count += target.size
    assert ref["passed"] and ref["n"] == count and ref["maximum"] == worst
    expected = validate("matched-results.json")
    del expected["run"]
    same(expected, matched_score.evaluate(), "matched result")
    print("Matched triples, all directions, calibrations, predictions and stratified summaries verified")
    print("Dense reference", count, "max error", worst)
    print(expected["criteria"])


if __name__ == "__main__":
    main()
