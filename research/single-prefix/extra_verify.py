"""NumPy-only verification for the three follow-up experiments."""
import argparse

import numpy as np

from study import HERE, MODELS, WORK, arrays, check, load, rows, sha, verify
from verify import history, same, sub
import challenge_controls
import locate_score
import projection_score
import strata
import verb_score

VERBS = ("verbs-raw", "verbs-given", "verbs-judge", "verbs-score", "verbs-native")
LOCATION = ("located", "located-judge", "located-score", "located-native")
DIRECTIONS = ("projected", "projection-results", "projection-audit")
EXTRA = (*VERBS, *LOCATION, *DIRECTIONS)


def sources(local):
    training = {r["lemma"] for tag in ("fit", "tune") for r in rows(tag+"-index")}
    all_test = [r for tag in ("test", "reserve", "verbs", "difficult") for r in rows(tag+"-index")]
    assert len({r["prefix"] for r in all_test}) == len(all_test) == 3166
    assert not {r["lemma"] for r in all_test} & training
    for name in ("verbs", "difficult"):
        d = load(name+".json")
        for path, digest in d["files"].items():
            if sha(HERE/path) != digest:
                raise ValueError(path)
        if local:
            for tag, digest in d["private"].items():
                if sha(WORK/(name+"-"+tag+".json")) != digest:
                    raise ValueError((name, tag))
    for k in ("have", "include", "difficult"):
        items = [r for r in all_test if r["split"] == k]
        assert len({(r["lemma"], r["labels"][r["subject"]]) for r in items}) == len(items)
        if k == "difficult":
            assert len(items) == 407 and all(r["subject"] or not r["immediate_preposition"] for r in items)
        else:
            assert len(items) == 256 and sum(r["labels"][r["subject"]] for r in items) == 128


def verb_checks():
    d = {k: arrays("verbs-"+k+".npz") for k in ("raw", "given", "judge", "native")}
    meta = load("verbs-raw.json")
    o = meta["outputs"]
    for k in ("have", "include"):
        for m in MODELS:
            prefix = k+"_"+m
            raw, given, ref, audit = (sub(d[name], prefix) for name in ("raw", "given", "judge", "native"))
            check(raw["c"], ref["c"], "ordinary")
            check(given["c"], ref["c"], "ordinary")
            for z in (given, raw):
                check(z["c"], z["edited"][:, o.index("zero")], "zero")
                assert np.isin(z["sign"], (-1, 1)).all()
            check(ref["reference"][:, 0], ref["c"], "empty swap")
            check(ref["donor"], ref["all_prefix"], "full swap")
            same_pos = raw["position"] == given["position"]
            check(raw["edited"][same_pos], given["edited"][same_pos], "same source")
            same_pos = raw["literal_position"] == raw["position"]
            check(raw["literal"][same_pos], raw["edited"][same_pos][:, [o.index(t) for t in meta["literal"]]],
                  "literal reader")
            check(given["gated"][:, 0, 0], given["c"], "closed")
            check(given["gated"][:, 1, 1], given["edited"][:, o.index("live")], "open")
            check(ref["gated"][:, 0], ref["reference"][:, :2], "true closed")
            check(ref["gated"][:, 1], ref["reference"][:, 2:4], "true open")
            reference = np.column_stack((ref["c"], ref["donor"], ref["reference"], ref["all_prefix"],
                                         given["edited"], raw["edited"]))
            ix = audit["indices"]
            assert len(ix) >= 4
            check(audit["contrast"], reference[ix], "native contrasts")
            check(audit["gated"][:, 0], given["gated"][ix], "native model predicted")
            check(audit["gated"][:, 1], ref["gated"][ix], "native model actual")
    same(verb_score.compute(False), load("verbs-score.json")["results"])
    same(challenge_controls.evaluate("verbs"), load("verbs-challenge.json"))


def location_checks():
    prediction, target, hf = (arrays(k+".npz") for k in ("located", "located-judge", "located-native"))
    idx = rows("difficult-index")
    for m in MODELS:
        p, ref, audit = [sub(d, m) for d in (prediction, target, hf)]
        ix = audit["indices"]
        assert len(ix) >= 6
        check(ref["c"], p["c"], "ordinary")
        check(ref["reference"][:, 0], ref["c"], "empty")
        check(ref["all_prefix"], ref["donor"], "all")
        assert (p["options"] >= 0).all() and (p["options"] < np.array([r[m]["n"]-2 for r in idx])[:, None]).all()
        v = np.column_stack((p["c"], ref["donor"], ref["reference"][:, 3], p["whole"], p["pair"], p["reverse"]))
        check(audit["scores"], v[ix], "native candidate changes")
        check(audit["reader"], p["reader"][ix], "native ranking")
        np.testing.assert_array_equal(audit["positions"], p["options"][ix])
    same(locate_score.compute(False), load("located-score.json")["results"])


def projection_checks():
    target, prediction, hf = [arrays(k+".npz") for k in ("judge", "projected", "projection-audit")]
    ix = hf["indices"]
    for m in MODELS:
        p, r = sub(prediction, m), sub(target, m)
        stats = r["energy"][:, :, 0].sum(2)
        beta = stats[..., 2]/stats[..., 1]
        np.testing.assert_allclose(beta, p["beta"], rtol=1e-10, atol=1e-10)
        assert np.max(abs(p["orthogonal"])/stats[..., 0]) < 1e-5
        check(p["reference"], r["reference"][:, 4:7], "value reference")
        full = np.concatenate((p["reference"][:, None], p["score"].reshape(len(beta), 6, 3)), 1)
        check(hf[m+"_score"], full[ix], "native projections")
        check(hf[m+"_beta"], p["beta"][ix], "native coefficient")
    same(projection_score.compute(False), load("projection-results.json")["results"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", action="store_true")
    parser.add_argument("--local", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("run without -O")
    for name in EXTRA:
        run = verify(name)["run"]
        if args.history:
            history(name, run)
        print("verified", name, run["commit"][:8])
    sources(args.local)
    same(challenge_controls.evaluate("main"), load("challenge.json"))
    same(strata.compute(), load("strata.json"))
    verb_checks()
    location_checks()
    projection_checks()
    print("All follow-up checks passed. There are 3,166 distinct evaluation prefixes overall.")
