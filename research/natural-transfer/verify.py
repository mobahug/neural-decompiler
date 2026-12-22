"""Offline verification of the released tables, procedures and numerical checks.

Only NumPy and the bundled files are required. Add --local to validate private
token inputs, or --history inside the original Git checkout to check freezes.
"""
import argparse
import hashlib
from pathlib import Path
import subprocess

import numpy as np

from common import (HERE, OLD, ROOT, MODELS, SITES, arrays, check, read, settings, sha, verify)
from calibration import OLD_SHA, OLD_SCORE, fit, scores
from proposals import ACROSS, EDIT, LOCATORS, PROPOSE, details, make, model_for, surface
from cross_inputs import compare, names, sample
from inference import DRAWS, SEED, ordinary, causal, conclusions
from sensitivity import evaluate as sensitivities
from route_defs import SETS, index, path, validate, verify_audit
from route_score import evaluate as routes


def same(x, y, field="result"):
    if isinstance(x, dict):
        if not isinstance(y, dict) or set(x) != set(y):
            raise ValueError((field, "keys"))
        for k, v in x.items():
            same(v, y[k], field+"/"+k)
    elif isinstance(x, (list, tuple)):
        if len(x) != len(y):
            raise ValueError((field, "length"))
        for i, (a, b) in enumerate(zip(x, y, strict=True)):
            same(a, b, field+"/"+str(i))
    elif isinstance(x, (float, np.floating)):
        if not np.isclose(x, y, rtol=2e-8, atol=1e-9):
            raise ValueError((field, x, y))
    elif x != y:
        raise ValueError((field, x, y))


def history(name, info):
    commit = info["commit"]
    for k, digest in info["files"].items():
        rel = (HERE/k).resolve().relative_to(ROOT).as_posix()
        binary = subprocess.check_output(["git", "show", commit+":"+rel], cwd=ROOT)
        if hashlib.sha256(binary).hexdigest() != digest:
            raise ValueError(("git freeze", name, k))
    files = subprocess.check_output(["git", "ls-tree", "-r", "--name-only", commit, "--",
                                     HERE.relative_to(ROOT).as_posix()], cwd=ROOT, text=True)
    if {Path(p).name for p in files.splitlines()} & {name+".npz", name+".json"}:
        raise ValueError(("outputs predate collection", name))
    subprocess.run(["git", "merge-base", "--is-ancestor", commit, "HEAD"], cwd=ROOT, check=True)


def validate_index(rows, tag):
    if len({r["prefix"] for r in rows}) != len(rows) or len({r["source"] for r in rows}) != len(rows):
        raise ValueError("duplicate prefix/source")
    ix, sign = details(rows)
    if tag == "main":
        np.testing.assert_equal([len(rows), len(ix)], [3398, 1269])
        wiki = [r for r in rows if r["group"] == "wiki"]
        strata = {(r["lemma"], r["conflict"], r["labels"][r["subject"]]) for r in wiki}
        assert len(wiki) == len(strata) == 1106 and all((s, x, 1-y) in strata for s, x, y in strata)
    else:
        np.testing.assert_equal([len(rows), len(ix)], [512, 512])
        np.testing.assert_array_equal(sign, np.tile([1, -1], 256))
        assert not {r["prefix"] for r in rows} & {r["prefix"] for r in index("main")}
        for i, r in enumerate(rows):
            partner = rows[i ^ 1]
            for k in ("lemma", "cluster", "subject", *MODELS):
                assert partner[k] == r[k]
            assert [j for j, (a, b) in enumerate(zip(partner["labels"], r["labels"], strict=True))
                    if a != b] == [r["subject"]]
    for r in rows:
        j = r["subject"]
        if r["conflict"] != any(x != r["labels"][j] for x in r["labels"][j+1:]):
            raise ValueError("conflict")
        for model in MODELS:
            a = r[model]
            assert len(a["ends"]) == len(r["labels"])
            assert a["ends"] == sorted(set(a["ends"])) and 0 <= a["ends"][0] <= a["ends"][-1] < a["n"] <= 64
            if r["paired"]:
                assert a["width"] == 1 and a["ends"][j]+2 < a["n"]


def check_forecasts(rows, pred, raw, lock, private):
    ix, _ = details(rows)
    replay = {}
    for model in MODELS:
        base, donor = pred[model+"_c"][ix], pred[model+"_donor"]
        across = raw[model+"_across"]
        block = replay[model] = dict(
            ordinary=check(raw[model+"_replay"], np.column_stack([base, donor]), "ordinary"),
            none=check(across[:, ACROSS.index("none")], base, "no swap"),
            all=check(across[:, ACROSS.index("all")], donor, "donor"))
        np.testing.assert_allclose(pred[model+"_average"].sum(1), 1., atol=1e-5, rtol=0.)
        for k in settings(model):
            att = pred[k+"_att"]
            np.testing.assert_allclose(att.sum(1), 1., atol=1e-5, rtol=0.)
            if (att < 0).any() or any(v[r[model]["n"]:].any() for r, v in zip(rows, att, strict=True)):
                raise ValueError("probabilities")
            strict = pred[k+"_strict"]
            for row, (p, pl) in zip(rows, strict, strict=True):
                if not ((p == -1 and pl == -1) or (0 <= p < row[model]["n"]-2 and pl in (0, 1))):
                    raise ValueError("parser status")
            if private:
                np.testing.assert_array_equal(strict, surface(private, model, att))
            for name, array in make(rows, pred, k, lock[k]).items():
                np.testing.assert_allclose(array, pred[name], atol=2e-7, rtol=2e-7)
            block[k+"_zero"] = check(raw[k+"_edit"][:, EDIT.index("zero")], base, "zero")
    for col in ("whole", "subject_kv", "successor_kv", "both_kv"):
        j = EDIT.index(col)
        replay[col] = check(raw["gpt2_literal_edit"][:, j], raw["gpt2_refit_edit"][:, j], col)
    for suffix in ("att", "q", "choices", "strict"):
        np.testing.assert_array_equal(pred["gpt2_literal_"+suffix], pred["gpt2_refit_"+suffix])
    return replay


def twins_reference(pred, raw, ref):
    pairs = np.arange(8)
    errors = {}
    for m in MODELS:
        expected = np.column_stack([pred[m+"_c"], pred[m+"_donor"], raw[m+"_across"],
                                    *[raw[k+"_edit"] for k in settings(m)]])
        errors[m] = check(expected[pairs], ref[m+"_paired"], m)
    for k in ref:
        if not k.endswith("_paired"):
            errors[k] = check(pred[k][pairs], ref[k], k)
    return errors


def challenge_checks(logs, local):
    from challenge_score import evaluate
    from route_defs import choices, PAIR
    rows = read("challenge-index.json")["rows"]
    validate_challenge_rows(rows)
    if local:
        from challenge import dataset
        assert len(dataset()["rows"]) == len(rows)
    f = arrays("challenge-forecast.npz")
    y = arrays("challenge-measured.npz")
    ref = arrays("challenge-reference.npz")
    errors, diff = {}, {}
    for m in MODELS:
        key = "challenge_"+m
        z = y[key+"_sections"]
        pick = choices(rows, m, f)
        np.testing.assert_array_equal(f[key+"_choices"], pick)
        np.testing.assert_array_equal(f[key+"_prep"], [r["offset"][m] for r in rows])
        errors[m] = dict(none=check(z[:, 0], f[m+"_c"], "ordinary"),
                         all=check(z[:, 1], f[m+"_donor"], "donor"))
        for i in range(8):
            name = m+"_"+str(i)
            diff[name] = check(z[i, :PAIR+pick[i, 0]], ref[name], name)
    same(errors, logs["challenge-measured"]["checks"])
    same(diff, logs["challenge-reference"]["checks"])
    same(evaluate(), {k: v for k, v in logs["challenge-results"].items() if k != "run"})
    print("Matched construction contrast and preposition control verified")


def validate_challenge_rows(rows):
    old = {r["prefix"] for tag in SETS for r in index(tag)}
    assert len(rows) == len({r["prefix"] for r in rows}) == 292
    assert len({r["cluster"] for r in rows}) == 73
    for i, r in enumerate(rows):
        assert r["prefix"] not in old and r["paired"] and r["labels"][r["subject"]] == (i//2) % 2
        assert r["cluster"] == rows[(i//4)*4]["cluster"]
        for m in MODELS:
            p = r[m]["ends"][r["subject"]]
            assert 1 <= r["offset"][m] < r[m]["n"]-1-p
            assert (r["offset"][m] == 1) == (r["group"] == "preposition") == (i % 2 == 1)


def main(local=False, git=False):
    if not __debug__:
        raise ValueError("enable Python assertions")
    jobs = ("development", "forecast", "ordinary", "measured", "reference", "results",
            "twins-forecast", "twins-measured", "twins-reference", "sensitivity",
            "routes", "route-reference", "route-results", "challenge-forecast",
            "challenge-measured", "challenge-reference", "challenge-results")
    logs = {k: verify(k) for k in jobs}
    if git:
        for name, log in logs.items():
            history(name, log["run"])
        print("Verified", len(logs), "input commits and precollection file sets")
    dev = arrays("development.npz")
    lock, checks = fit(dev)
    same(lock, logs["development"]["lock"])
    same(checks, logs["development"]["checks"])
    for m in MODELS:
        np.testing.assert_allclose(dev[m+"_rank"], scores(dev, m))
    if (OLD/"development.npz").is_file():
        assert sha(OLD/"development.npz") == OLD_SHA
        with np.load(OLD/"development.npz", allow_pickle=False) as archive:
            assert archive["rank_transport"][161] == OLD_SCORE
    print("Synthetic calibration and head rankings reproduced")
    private = {}
    if local:
        from corpus import cache
        from twins import dataset
        from common import LOCAL, pinned
        for file in read("sources.json"):
            pinned(LOCAL, file)
        for file, pin in read("hf-pin.json").items():
            assert sha(LOCAL/file) == pin["sha256"]
        private.update(main=cache(), twins=dataset())
    route_data, route_ref = arrays("routes.npz"), arrays("route-reference.npz")
    route_errors, route_diff = {}, {}
    for tag in SETS:
        rows = index(tag)
        validate_index(rows, tag)
        model_runs = [path(tag, job) for job in ("forecast", "measured", "reference")]
        f, y, r = [logs[k] for k in model_runs]
        same(PROPOSE, f["edits"])
        same(LOCATORS, f["locators"])
        same(EDIT, y["labels"])
        same(ACROSS, y["across"])
        same({m: names(m) for m in MODELS}, r["columns"])
        pred, raw, ref = [arrays(k+".npz") for k in model_runs]
        same(check_forecasts(rows, pred, raw, lock, private.get(tag)), y["checks"])
        if tag == "main":
            same(sample(rows), (r["pairs"], r["plain"]))
            same(compare(rows, pred, raw, ref), r["checks"])
            table = ordinary(rows, pred)
            effects = causal(rows, pred, raw)
            for run in ("ordinary", "results"):
                assert logs[run]["seed"] == SEED and logs[run]["draws"] == DRAWS
            same(table, logs["ordinary"]["scores"])
            same(effects, logs["results"]["scores"])
            same(conclusions(table, effects), logs["results"]["conclusions"])
        else:
            assert r["pairs"] == list(range(8))
            same(twins_reference(pred, raw, ref), r["checks"])
            reverse = np.arange(len(rows)) ^ 1
            same({m: check(pred[m+"_c"][reverse], pred[m+"_donor"], "reversal") for m in MODELS},
                 f["reversal"])
        route_errors.update(validate(tag, rows, pred, raw, route_data))
        route_diff.update(verify_audit(tag, rows, route_data, route_ref))
        print(tag, "inputs, proposals, ordinary predictions, live controls and independent sample verified")
    same(route_errors, logs["routes"]["checks"])
    same(route_diff, logs["route-reference"]["checks"])
    for name, results in (("sensitivity", sensitivities()), ("route-results", routes())):
        same(results, {k: v for k, v in logs[name].items() if k != "run"})
    challenge_checks(logs, local)
    print("All recorded comparisons and 10,000-draw intervals reproduced")


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--local", action="store_true")
    args.add_argument("--history", action="store_true")
    options = args.parse_args()
    main(options.local, options.history)
