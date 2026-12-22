"""Prespecified outcomes from sealed arrays. No torch or model imports."""
from __future__ import annotations

import csv
from itertools import permutations

import numpy as np

from contracts import (ARMS, DEPTH, DEV, FORECASTS, HERE, KEYVAL, L, PRIMARY, SELECTORS,
                       SOURCE, TEST, checked, columns, effects, finish, groups, load_npz,
                       pair, plans, read, start, validate)
from stimulus import BASE

SEED, DRAWS = 20261222, 10000
ROUTES = ("subject", "interior", "last_noun", "gap")
HEADS = SELECTORS + ("bypass", "old")
ARM_NAMES = [e.name for e in ARMS]


def shapley(y):
    """Average marginal shifts over the 24 orders. Keep negative contributions."""
    out = np.zeros((len(y), 4))
    for perm in permutations(range(4)):
        mask = 0
        for bit in perm:
            new = mask | 1 << bit
            out[:, bit] += y[:, new]-y[:, mask]
            mask = new
    return out/24


def frame(g, c, y, edits, pred=None):
    f, d = effects(g, c, y)
    _, sign = pair(g, len(c))
    mix = (np.arange(len(c)) % 8 != 0) & (np.arange(len(c)) % 8 != 7)
    agree = c*sign > 0
    gate = dict(n=len(c), full=float(f.mean()), positive=float((f > 0).mean()),
                accuracy=float(agree.mean()), mixed=float(agree[mix].mean()))
    gate["passed"] = gate["full"] > 1 and gate["positive"] >= .75 and gate["mixed"] >= .60
    phi = shapley(d[:, columns(edits, SOURCE)])
    gate["closure_error"] = checked(phi.sum(1), f, "Shapley closure")
    k, v = d[:, columns(edits, KEYVAL)].T
    depth = d[:, columns(edits, DEPTH)]
    rows = dict(full=f, magnitude=np.abs(f), correct=agree.astype(float),
                **dict(zip(ROUTES, phi.T, strict=True)),
                subject_only=d[:, 1], relay_only=d[:, 14], last_only=d[:, 4],
                interaction=f-d[:, 1]-d[:, 14], keys=(k+f-v)/2, values=(v+f-k)/2,
                keys_only=k, values_only=v, depth=np.diff(depth, axis=1))
    if pred is not None:
        named = {e.name: col for e, col in zip(edits, d.T, strict=True)}
        target = d[:, columns(edits, ARMS)]
        err = np.abs(pred-target[:, :, None])
        head = np.column_stack([named[n] for n in HEADS])
        rows.update(arm_err=err, errors=err.mean(1), recovered=head,
                    distance=np.abs(f[:, None]-head), target=target)
    # First collapse the 3 rotations and 8 number patterns, then resample triples.
    size = 8*g["rotations"]
    return gate, {k: v.reshape(-1, size, *v.shape[1:]).mean(1) for k, v in rows.items()}


def pool(data, names):
    return {k: np.stack([data[g][k] for g in names]).mean(0) for k in data[names[0]]}


def draws(n):
    rng = np.random.Generator(np.random.PCG64(SEED))
    sample = rng.integers(0, n, size=(DRAWS, n))
    return np.array([np.bincount(r, minlength=n) for r in sample], dtype=float)/n


def ci(sample):
    return np.quantile(sample, [.025, .975]).tolist()


def contest(errors, names, n_simple, w):
    means = errors.mean(0)
    boots = w@errors
    simple = slice(1, 1+n_simple)
    winner = int(means[simple].argmin())+1
    best = means[winner]
    delta = boots[:, simple].min(1) - boots[:, 0]
    return dict(mae=dict(zip(names, means.tolist(), strict=True)),
                best=names[winner], improvement=float(1-means[0]/best),
                advantage=float(best-means[0]), advantage_ci=ci(delta),
                primary_ci=ci(boots[:, 0]))


def report(rows, w):
    f = rows["full"].mean()
    denom = w@rows["full"]
    out = dict(full=float(f), full_ci=ci(denom), accuracy=float(rows["correct"].mean()))
    for key in ROUTES + ("subject_only", "relay_only", "last_only", "interaction",
                         "keys", "values", "keys_only", "values_only"):
        a = rows[key]
        out[key] = dict(nats=float(a.mean()), share=float(a.mean()/f), ci=ci((w@a)/denom))
    out["layer_share"] = (rows["depth"].mean(0)/f).tolist()
    if "errors" in rows:
        out["forecast"] = contest(rows["errors"], FORECASTS, len(FORECASTS)-2, w)
        select = out["selector"] = contest(rows["distance"], HEADS, len(SELECTORS)-1, w)
        select["rel_mae"] = float(rows["distance"][:, 0].mean()/rows["magnitude"].mean())
        select["arms"] = {}
        for name, a in zip(HEADS, rows["recovered"].T, strict=True):
            select["arms"][name] = dict(nats=float(a.mean()), share=float(a.mean()/f), ci=ci((w@a)/denom))
    return out


def evaluate():
    lock = validate("model.json")
    validate("forecast.json")
    validate("measured.json")
    raw = load_npz("measured.npz")
    forecasts = load_npz("forecast.npz")
    dev = load_npz("development.npz")
    grps, edits = groups(), plans(lock["heads"])
    gates, tab, data = {}, {}, {}
    for g in DEV + TEST:
        if g in DEV:
            gates[g], data[g] = frame(grps[g], dev[g+"_c"], dev[g+"_edits"], plans())
        else:
            gates[g], data[g] = frame(grps[g], raw[g+"_c"], raw[g+"_edits"], edits,
                                      forecasts[g+"_predictions"])
    w = draws(40)
    subsets = {"all": TEST, "short": TEST[::2], "long": TEST[1::2]}
    subsets.update({b: (b+"s", b+"l") for b in BASE})
    subsets.update({k: tuple(g for g in TEST if g[1] == j)
                    for k, j in [("first", "1"), ("middle", "2")]})
    subsets.update({g: (g,) for g in TEST})
    merged = {k: pool(data, subset) for k, subset in subsets.items()}
    tab = {k: report(r, w) for k, r in merged.items()}
    tab["development"] = report(pool(data, DEV), draws(36))
    a = tab["all"]
    s, l = merged["short"], merged["long"]
    drop = tab["short"]["subject"]["share"] - tab["long"]["subject"]["share"]
    interval = ci((w@s["subject"])/(w@s["full"]) - (w@l["subject"])/(w@l["full"]))
    forecasts, selector = a["forecast"], a["selector"]
    decisions = dict(
        behavior=all(v["passed"] for v in gates.values()),
        direct=(a["subject"]["ci"][0] > .50 and a["subject"]["share"] > .5 and
                all(tab[b]["subject"]["share"] > .5 for b in BASE)),
        gap_drop=(drop >= .10 and interval[0] > 0),
        forecast=(forecasts["improvement"] >= .10 and forecasts["advantage_ci"][0] > 0 and
                  all(tab[b]["forecast"]["advantage"] > 0 for b in BASE)),
        compact=(selector["arms"][PRIMARY]["share"] >= .80 and selector["rel_mae"] <= .25 and
                 selector["arms"]["bypass"]["share"] <= .20 and
                 all(tab[b]["selector"]["arms"][PRIMARY]["share"] >= .65 for b in BASE)),
        selector_advantage=(selector["improvement"] >= .10 and selector["advantage_ci"][0] > 0))
    errors = merged["all"]["arm_err"].mean(0)
    target = merged["all"]["target"].mean(0)
    arms = {name: dict(effect=float(v), mae=dict(zip(FORECASTS, row.tolist(), strict=True)))
            for name, v, row in zip(ARM_NAMES, target, errors, strict=True)}
    return dict(gates=gates, estimates=tab, arms=arms, drop=dict(value=drop, ci=interval),
                criteria=decisions, draws=DRAWS, seed=SEED), merged


def table(merged):
    rows = merged["all"]
    labels = ["full", *ROUTES, "keys", "values"]
    triples = read("tokens.json")["test"]
    out = [["triple", *labels, "short_subject", "short_full", "long_subject", "long_full",
            *["mae_"+k for k in FORECASTS], *["recovered_"+k for k in HEADS],
            *["distance_"+k for k in HEADS]]]
    for i, words in enumerate(triples):
        out.append([" ".join(words), *[rows[k][i] for k in labels],
                    *[merged[g][k][i] for g in ("short", "long") for k in ("subject", "full")],
                    *rows["errors"][i], *rows["recovered"][i], *rows["distance"][i]])
    return out


if __name__ == "__main__":
    info, t = start(["results.json", "triples.csv"], ["score.py", "model.json", "forecast.json",
                                                      "measured.json", "design.md"])
    output, agg = evaluate()
    with (HERE/"triples.csv").open("x", encoding="utf-8", newline="") as stream:
        csv.writer(stream, lineterminator="\n").writerows(table(agg))
    finish(info, t, "results.json", ["triples.csv"], **output)
    print(output["criteria"], output["drop"])
    values = output["estimates"]["all"]
    print({k: values[k]["share"] for k in ROUTES})
    print(values["forecast"])
    print(values["selector"])
