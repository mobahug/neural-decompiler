"""Audit the end-to-end decisions and expose all 640 individual forecasts."""
from __future__ import annotations

import argparse

import numpy as np

from study import HERE, MODELS, WORK, arrays, check, load, rows, sha, verify
from verify import history, same, sub
from export import description, write
from blind_score import compute

STEPS = ("blind-predictions", "blind-judge", "blind-score", "blind-native")


def split(local):
    sample = load("blind-data.json")
    for k, h in sample["files"].items():
        assert sha(HERE/k) == h
    index = rows("blind-index")
    assert len({r["lemma"] for r in index}) == len({r["cluster"] for r in index}) == len(index) == 320
    assert sum(r["labels"][r["subject"]] for r in index) == 160
    assert all(not r["after_the"] and r["paired"] for r in index)
    dev = [r for k in ("fit", "tune") for r in rows(k+"-index")]
    previous = [r for k in ("test", "reserve", "verbs", "difficult") for r in rows(k+"-index")]
    assert len({r["prefix"] for r in index+previous}) == 3486
    assert not {r["prefix"] for r in index} & {r["prefix"] for r in dev}
    assert not {r["lemma"] for r in index} & {r["lemma"] for r in dev}
    seen = {r["lemma"] for r in previous+dev}
    assert all(r["new_stem"] == (r["lemma"] not in seen) for r in index)
    assert sum(r["new_stem"] for r in index) == sample["sample"]["new_stems"] == 60
    assert sum(bool(r["subject"] or not r["immediate_preposition"]) for r in index) == 147
    if local:
        for k, h in sample["private"].items():
            assert sha(WORK/("blind-"+k+".json")) == h
        for m in MODELS:
            seq = load(WORK/"blind-recipient.json")[m]
            pos = load(WORK/"blind-address.json")[m]
            alt = load(WORK/"blind-scoring.json")[m]
            for r, x, j, y in zip(index, seq, pos, alt, strict=True):
                assert len(x) == r[m]["n"] and j == r[m]["pos"] and j < len(x)-2 and x[j] != y
    return index


def select(p, i):
    ids = np.flatnonzero(p["valid"][i]).tolist()
    def effect(k, j):
        return p["sign"][i, j]*(p["c"][i]-p[k][i, j])
    top = sorted(ids, key=lambda j: p["prior"][i, j], reverse=True)[:3]
    return dict(all=max(ids, key=lambda j: effect("pair", j)),
                unrestricted=max(ids, key=lambda j: effect("full", j)),
                reader=top[0], strongest=max(top, key=lambda j: effect("pair", j)))


def ledger(index, m, p, q, native, meta, labels):
    out = []
    pos = np.array([r[m]["pos"] for r in index])
    s = np.array([1-2*r["labels"][r["subject"]] for r in index])
    ii = np.arange(len(index))
    assert p["valid"][ii, pos].all()
    np.testing.assert_array_equal(p["sign"][ii, pos], s)
    assert np.isin(p["sign"][p["valid"]], (-1, 1)).all()
    for i, r in enumerate(index):
        assert not p["valid"][i, r[m]["n"]-2:].any()
        choices = select(p, i)
        np.testing.assert_array_equal(p["choices"][i], [choices[k] for k in meta["strategies"]])
        row = description(i, r, m)
        c = q["c"][i]
        row.update(c=c, new_stem=int(r["new_stem"]), full=s[i]*(c-q["donor"][i]),
                   eligible=int(p["valid"][i].sum()))
        for j, k in enumerate(labels["truth"]):
            row[k] = s[i]*(c-q["reference"][i, j])
        for k, j in choices.items():
            row["pick_"+k] = j
            row["sign_"+k] = p["sign"][i, j]
            row["pair_"+k] = s[i]*(c-p["pair"][i, j])
            row["full_"+k] = s[i]*(c-p["full"][i, j])
        for k, v in zip(meta["controls"], p["controls"][i], strict=True):
            row[k] = s[i]*(c-v)
        for tag, a in (("blind", p["gated"]), ("assisted", q["assisted"]), ("actual", q["causal"])):
            for k, v in zip(labels["masks"], a[i, :, 0], strict=True):
                row[tag+"_J_"+k] = s[i]*(c-v)
        out.append(row)
    check(p["c"], q["c"], "ordinary")
    check(q["all_prefix"], q["donor"], "full")
    check(q["reference"][:, 0], q["c"], "empty")
    check(q["causal"][:, 1], q["reference"][:, [2, 3]], "actual open")
    check(q["causal"][:, 0], q["reference"][:, [0, 1]], "actual closed")
    for data, x in ((p["gated"], p["choices"][:, 0]), (q["assisted"], pos)):
        check(data[:, 0, 0], q["c"], "closed")
        check(data[:, 1, 1], p["pair"][ii, x], "open direct")
    check(p["controls"][:, meta["controls"].index("live")], p["gated"][:, 1, 1], "recurrent")
    good = p["choices"][:, 0] == pos
    check(p["gated"][good], q["assisted"][good], "same position")
    ix = native["indices"]
    assert len(np.unique(ix)) == len(ix) and min((s[ix] == j).sum() for j in (1, -1)) >= 2
    if not good.all():
        assert not good[ix].all()
    check(native["base"][:, 0], q["c"][ix], "native original")
    check(native["base"][:, 1], q["donor"][ix], "native real change")
    check(native["guessed"], p["gated"][ix], "native blind")
    check(native["actual"][:, 0], q["assisted"][ix], "native supplied")
    check(native["actual"][:, 1], q["causal"][ix], "native causal")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", action="store_true")
    parser.add_argument("--local", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("run without -O")
    for name in STEPS:
        run = verify(name)["run"]
        if args.history:
            history(name, run)
        print("verified", name, run["commit"][:8])
    index = split(args.local)
    p, q, native = [arrays(k+".npz") for k in (STEPS[0], STEPS[1], STEPS[3])]
    meta, labels = load(STEPS[0]+".json"), load(STEPS[1]+".json")
    out = []
    for m in MODELS:
        out.extend(ledger(index, m, sub(p, m), sub(q, m), sub(native, m), meta, labels))
    same(compute(False), load("blind-score.json")["results"])
    write("blind.csv", out)
    print("All checks passed on 320 new contexts and 3,486 unique evaluation prefixes in total.")
