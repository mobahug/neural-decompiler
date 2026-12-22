"""Replay the numerical ledger and locked rules from disk, with NumPy alone."""
from __future__ import annotations

import csv
from pathlib import Path
import sys

import numpy as np

import reference
import rules
import score
import stimulus
import window_defs
import window_reference as winref
import window_rule
import window_score
from contracts import (ARMS, DEV, FORECASTS, HERE, K, MANIFEST, PRIMARY, TEST, TOL, check_edits,
                       checked, digest, groups, load_npz, pair, plans, read, validate)


def same(a, b, where=""):
    if isinstance(a, dict):
        if set(a) != set(b):
            raise ValueError((where, a.keys(), b.keys()))
        for key in a:
            same(a[key], b[key], where+"."+key)
    elif isinstance(a, (list, tuple)) and len(a) and isinstance(a[0], (dict, str)):
        if len(a) != len(b):
            raise ValueError(where)
        for i, x in enumerate(a):
            same(x, b[i], where+"."+str(i))
    elif isinstance(a, str):
        if a != b:
            raise ValueError((where, a, b))
    else:
        np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-10, err_msg=where, equal_nan=False)


def stimuli(token_path=None):
    original = read("tokens.json")
    old = read("../controller-transfer/manifest.json")
    assert original["previous"] == digest(HERE/"../controller-transfer/manifest.json")
    assert original["development"] == old["held_out"]
    assert original["tokenizer"] == stimulus.prior.TOKENIZER and digest(HERE/"tokens.json") == MANIFEST
    fresh = sum(original["test"], [])
    assert len(set(fresh)) == len(fresh) == 120
    assert not set(fresh).intersection(stimulus.prior.PEOPLE+stimulus.prior.OBJECTS+sum(old["held_out"], []))
    all_rows = set()
    for name, g in groups().items():
        ids = np.asarray(g["tokens"])
        assert ids.shape == (288 if name in DEV else 960, g["length"])
        for j, at in enumerate(g["positions"]):
            flips = np.arange(len(ids)) ^ (1 << j)
            assert np.all((ids[flips] != ids) == (np.arange(ids.shape[1]) == at))
        if name in DEV:
            old_ids = np.asarray(old["groups"][name]["tokens"]).reshape(36, 24, -1)
            np.testing.assert_array_equal(old_ids[:, :8].reshape(ids.shape), ids)
        elif name.endswith("l"):
            short = original["groups"][name[:2]+"s"]["tokens"]
            np.testing.assert_array_equal(np.delete(ids, -2, axis=1), short)
        all_rows.update(map(tuple, g["tokens"]))
    assert len(all_rows) == 8256
    if token_path:
        assert original == stimulus.make(token_path)
    print("Stimuli, donor alignment and lexical split verified", len(all_rows))


def ledger(filename):
    data = load_npz(filename+".npz")
    for k, v in data.items():
        assert np.isfinite(v).all(), (filename, k)
    return data


def main_files(grps):
    lock = validate("model.json")
    sealed = validate("forecast.json")
    measured = validate("measured.json")
    dev, f, raw = [ledger(k) for k in ("development", "forecast", "measured")]
    old = load_npz("../controller-transfer/outcomes.npz")
    lists, ranks = rules.select(grps, dev)
    same(lists, lock["heads"])
    for k, v in ranks.items():
        same(v, dev["rank_"+k])
        assert len(set(lists[k])) == len(lists[k]) == 12
    same(dev["directions"].reshape(-1, K)[lists[PRIMARY]], dev["selected_directions"])
    same(rules.fit(grps, dev, lists), lock["coefficients"])
    edits = plans(lists)
    assert [e.name for e in edits] == measured["measured"]
    assert list(FORECASTS) == sealed["methods"]
    assert [e.name for e in ARMS] == sealed["scored"] == lock["scored"]
    for g in DEV + TEST:
        group = grps[g]
        a = dev if g in DEV else raw
        c, y = a[g+"_c"], a[g+"_edits"]
        check = check_edits(group, c, y, plans() if g in DEV else edits)
        if g in DEV:
            check["previous"] = checked(c, old[g+"_c"].reshape(-1, 24)[:, :8].ravel(), g)
            check["differentiable"] = lock["checks"][g]["differentiable"]
            assert check["differentiable"] <= TOL
            same(check, lock["checks"][g])
        else:
            check["forecast"] = checked(c, f[g+"_c"], "ordinary")
            same(check, measured["checks"][g])
            features = {k: f[g+"_"+k] for k in ("transport12", "transport384", "direct12", "direct384", "mass")}
            forecast = rules.predict(group, f[g+"_c"], features, lock["coefficients"])
            same(forecast, f[g+"_predictions"])
    diag, indiv = validate("individual.json"), ledger("individual")
    for g in DEV:
        donor = pair(grps[g])[0]
        c = dev[g+"_c"]
        full, oriented = score.effects(grps[g], c, indiv[g])
        single, rest = np.split(oriented, 2, axis=1)
        for key, x in (("single", single), ("without", rest)):
            same(x.mean(0)/full.mean(), diag["metrics"][g][key])
        clean, flip = np.split(indiv[g], 2, axis=1)
        checked(clean, flip[donor], "individual symmetry")
        checked(clean[:, :grps[g]["positions"][grps[g]["controller"]]], c[:, None], "unchanged")
    print("All five ranks, 12 directions, fitted coefficients, 1,228,800 predictions and primary edits verified")
    return lock, dev, raw, indiv


def secondary(grps, dev, indiv):
    frozen, edits = validate("window-forecast.json"), validate("window-edits.json")
    pred, raw = ledger("window-forecast"), ledger("window-edits")
    assert list(window_defs.ARMS) == edits["arms"]
    assert list(window_rule.METHODS) == frozen["methods"]
    assert list(window_rule.LOCATORS) == frozen["roles"]
    feat = {}
    ordinary = ledger("forecast")
    for g in DEV + TEST:
        a = {k: pred[g+"_"+k] for k in ("one", "old", "twelve", "all", "z", "direct", "c")}
        same(a["c"], (dev if g in DEV else ordinary)[g+"_c"])
        for k, total in (("one", 1), ("old", 3), ("twelve", 12), ("all", 384)):
            np.testing.assert_allclose(a[k].sum(1), total, rtol=1e-6)
        feat[g] = window_rule.extract(grps[g], a)
    params = window_rule.train(grps, feat)
    same(params, frozen["fit"])
    for g in DEV + TEST:
        y, choice = window_rule.predict(grps[g], feat[g], params)
        same(choice, pred[g+"_choice"])
        same(y, pred[g+"_output"])
        check = window_defs.checks(grps[g], choice[:, 0], feat[g]["c"], raw[g],
                                   dev.get(g+"_single"), indiv.get(g))
        check["ordinary"] = edits["checks"][g]["ordinary"]
        same(check, edits["checks"][g])
        assert max(check.values()) < TOL
    print("All secondary fits, role, logit, and intervention arrays verified")
    return pred, raw

def independent(grps, lock, dev, raw, win_f, win_y):
    cert, results = validate("reference.json"), ledger("reference")
    cert2, results2 = validate("window-check.json"), ledger("window-check")
    n = m = 0
    worst = worst2 = 0.
    for g in DEV + TEST:
        edits, ref = reference.cases(g, lock, dev if g in DEV else raw)
        assert cert["checks"][g]["columns"] == ["plain"]+[e.name for e in edits]
        error = checked(results[g], ref, "NumPy "+g)
        same(error, cert["checks"][g]["maximum"])
        worst = max(worst, error)
        n += ref.size
        for k, expected in winref.expected(g, win_f, win_y).items():
            diff = float(np.abs(results2[g+"_"+k]-expected).max())
            same(diff, cert2["checks"][g][k])
            if k == "c":
                worst2 = max(worst2, diff)
                m += expected.size
    assert cert["passed"] and cert2["passed"]
    assert n == cert["n"] and m == cert2["n"]
    assert worst == cert["maximum"] and worst2 == cert2["maximum"] and max(worst, worst2) <= TOL
    print("Separate full-sequence scores", n, m, "max errors", worst, worst2)


def summaries():
    primary, agg = score.evaluate()
    second = window_score.evaluate()
    for path, obj in (("results.json", primary), ("window-results.json", second)):
        expected = validate(path)
        del expected["run"]
        same(expected, obj, path)
        print(path, obj["criteria"])
    with (HERE/"triples.csv").open("r", encoding="utf-8", newline="") as stream:
        data = list(csv.reader(stream))
    actual = score.table(agg)
    assert len(actual) == len(data) == 41 and actual[0] == data[0]
    for a, b in zip(actual[1:], data[1:], strict=True):
        assert a[0] == b[0]
        same(a[1:], [float(i) for i in b[1:]], "table")
    print("All stored result tables and cluster intervals verified")


def main():
    if not __debug__:
        raise ValueError("use Python without optimization")
    stimuli(sys.argv[1] if len(sys.argv) > 1 else None)
    grps = groups()
    lock, dev, raw, indiv = main_files(grps)
    win_f, win_y = secondary(grps, dev, indiv)
    summaries()
    independent(grps, lock, dev, raw, win_f, win_y)


if __name__ == "__main__":
    main()
