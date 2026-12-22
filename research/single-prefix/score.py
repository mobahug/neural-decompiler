"""Array-only judging of every planned control, route, verb and vector endpoint."""
from __future__ import annotations

import numpy as np

from study import MODELS, SAMPLES, SEED, arrays, finish, load, rows, start, verify
from resample import B, Bootstrap, bounds, delta

BASIC = ("zero", "only_s", "static", "hybrid")
DIRECT = ("constant", "regression", "derivative", "reflect")
ROLE = ("first", "last", "first_the", "last_the", "head", "all", "gradient")
METHODS = ("frozen", "live", "whole")
CONDITIONS = ("given", "raw")
TARGETS = ("pair", "full")
FILES = ["resample.py", "score.py", "extensions.md", "test-index.json",
         *(k+e for k in ("lock", "raw", "given", "judge") for e in (".json", ".npz"))]


def mean(x):
    return float(np.mean(x))


def interval(boot, x):
    return bounds(boot.means(x))


def recovery(sign, c, target, estimate, boot=None):
    """The sign always comes from the scored noun and never the guessed noun."""
    y = sign*(c-target)
    f = sign*(c-estimate)
    diff = np.abs(estimate-target)
    rel = mean(diff)/mean(np.abs(y))
    ratio = mean(f)/mean(y)
    by = {}
    for value, name in ((1, "singular"), (-1, "plural")):
        ix = sign == value
        by[name] = dict(n=int(ix.sum()), relative=mean(diff[ix])/mean(np.abs(y[ix])),
                        mae=mean(diff[ix]), target=mean(y[ix]), estimate=mean(f[ix]))
    agreement = np.sign(estimate) == np.sign(target)
    actual = (c*target < 0)
    predicted = (c*estimate < 0)
    switch = dict(observed=int(actual.sum()), predicted=int(predicted.sum()),
                  hit=int((predicted & actual).sum()), missed=int((actual & ~predicted).sum()),
                  false=int((~actual & predicted).sum()), either_tied=int(((c*target == 0) | (c*estimate == 0)).sum()),
                  correct_to_opposite=int(((sign*c > 0) & (sign*estimate < 0)).sum()))
    cleared = (mean(y) > 1 and .8 <= ratio <= 1.2 and rel <= .25 and
               max(s["relative"] for s in by.values()) <= .35 and mean(agreement) >= .85)
    d = dict(mean=mean(f), mae=mean(diff), relative=rel, recovery=ratio, agreement=mean(agreement),
             by_number=by, switches=switch, passed=bool(cleared))
    if boot is not None:
        pd, ay, pf, py, agree = boot.means(np.column_stack((diff, np.abs(y), f, y, agreement))).T
        d.update(mae_ci=bounds(pd), relative_ci=bounds(pd/ay), recovery_ci=bounds(pf/py), agreement_ci=bounds(agree))
    return d


def roles(forecast, names, pos, sign, boot):
    correct = forecast["choices"] == pos[:, None]
    losses = {k: 1.-correct[:, j] for j, k in enumerate(names)}
    ok = correct[:, 0]
    strength = {}
    for k, alternatives in (("primary", ROLE), ("extended", names[1:])):
        comp = delta(boot, losses, "reader", alternatives)
        strength[k] = dict(comp, passed=bool(mean(ok) >= .90 and comp["ci"][0] > 0))
    return dict(accuracy={k: 1-mean(v) for k, v in losses.items()}, subject_ci=interval(boot, ok),
                missed=int((~ok).sum()), number_correct=mean(forecast["sign"] == sign), **strength)


def vector_results(energy, meta, boot):
    result = {}
    for j, name in enumerate(meta["vectors"]):
        result[name] = {}
        for k, w in enumerate(meta["weighting"]):
            part = {}
            for pos, letter in enumerate(("S", "J")):
                # Sum squared lengths and dot products across all layers before taking ratios.
                summary = energy[:, j, k, :, pos].sum(1)
                a, b, d, loss = summary.T
                cos = np.divide(d, np.sqrt(a*b), out=np.zeros_like(d), where=a*b > 0)
                relative = float(np.sqrt(loss.sum()/a.sum()))
                bs = boot.totals(np.column_stack((a, loss, cos)))
                projection = np.divide(d*d, b, out=np.zeros_like(d), where=b > 0)
                part[letter] = dict(relative=relative, cosine=mean(cos), median_cosine=float(np.median(cos)),
                                    projection=float(projection.sum()/a.sum()), zero=int((a*b == 0).sum()),
                                    relative_ci=bounds(np.sqrt(bs[:, 1]/bs[:, 0])), cosine_ci=bounds(bs[:, 2]/boot.count),
                                    passed=bool(relative <= .5))
            result[name][w] = part
    return result


def compare(sign, c, truth, pred, output, direct, target, boot):
    p = {name: pred["edited"][:, j] for j, name in enumerate(output)}
    for j, name in enumerate(direct):
        p[name] = pred["direct"][:, TARGETS.index(target), j]
    p["whole"] = p["whole_p" if target == "pair" else "whole_f"]
    p.update({"true_"+k: v for k, v in truth.items() if k != target})
    y = truth[target]
    effect = sign*(c-y)
    estimates = {k: recovery(sign, c, y, v, boot if k in METHODS else None) for k, v in p.items()}
    losses = {k: np.abs(v-y) for k, v in p.items()}
    tests = {}
    for method in METHODS:
        sets = dict(physical=BASIC, score=DIRECT, score_extended=direct, simple=(*BASIC, *direct))
        if method != "whole":
            sets["unrestricted"] = ("whole",)
            sets["all_simple"] = (*BASIC, *direct, "whole")
        if method == "frozen":
            sets["responsive"] = ("live",)
            sets["all_controls"] = (*BASIC, *direct, "whole", "live")
        if method == "live":
            sets["fixed"] = ("frozen",)
        tests[method] = {k: delta(boot, losses, method, controls, sign) for k, controls in sets.items()}
    return dict(target=mean(effect), abs_target=mean(np.abs(effect)), target_ci=interval(boot, effect),
                positive=mean(effect > 0), observed_flip=mean(c*y < 0), methods=estimates, tests=tests)


def successor(sign, c, t, pred, output, boot):
    y = t["successor"]
    methods = ("isolate_j", "static_j", "live_j", "live_j_v")
    proposed = {k: pred["edited"][:, output.index(k)] for k in methods}
    proposed["true_j_values"] = t["successor_v"]
    stats = {k: recovery(sign, c, y, v, boot) for k, v in proposed.items()}
    effect = sign*(c-y)
    losses = {k: np.abs(y-v) for k, v in proposed.items()}
    tests = {}
    for k in ("isolate_j", "live_j", "live_j_v"):
        comp = delta(boot, losses, k, ["static_j"], sign)
        ok = (mean(effect) > .5 and stats[k]["relative"] <= .35
              and comp["reduction"] >= .1 and comp["ci"][0] > 0)
        comp["per_number_advantage"] = comp.pop("passed")
        comp["passed"] = bool(ok)
        tests[k] = comp
    return dict(target=mean(effect), abs_target=mean(np.abs(effect)), target_ci=interval(boot, effect),
                methods=stats, tests=tests)


def analyze(index, m, d, boot, settings, meta):
    pos = np.array([r[m]["pos"] for r in index])
    s = np.array([1-2*r["labels"][r["subject"]] for r in index])
    c = d["judge"]["c"]
    truth = {k: d["judge"]["reference"][:, j] for j, k in enumerate(meta["truth"])}
    truth["full"] = d["judge"]["donor"]
    f = s*(c-truth["full"])
    p = s*(c-truth["pair"])
    v = s*(c-truth["values"])
    key = s*(c-truth["keys"])
    acc = [mean(c[s == t]*t > 0) for t in (1, -1)]
    ok = mean(acc) >= .70 and mean(f) > 1 and mean(f > 0) >= .75
    observed = dict(singular=acc[0], plural=acc[1], balanced=mean(acc), correct=mean(s*c > 0),
                    full=mean(f), positive=mean(f > 0), pair=mean(p), pair_share=mean(p)/mean(f),
                    values_share=.5*mean(v+p-key)/mean(p),
                    effects={k: mean(s*(c-val)) for k, val in truth.items()}, passed=bool(ok))
    numbers = dict(observed=observed, role=roles(d["raw"], settings["picks"], pos, s, boot),
                   vectors=vector_results(d["judge"]["energy"], meta, boot))
    for cond in CONDITIONS:
        numbers[cond] = {target: compare(s, c, truth, d[cond], settings["outputs"], settings["direct"], target, boot)
                         for target in TARGETS}
        numbers[cond]["successor"] = successor(s, c, truth, d[cond], settings["outputs"], boot)
    return numbers


def datasets():
    index = rows("test-index")
    data = {k: arrays(k+".npz") for k in ("raw", "given", "judge")}
    return index, data


def subset(data, m, ix):
    return {k: {name[len(m)+1:]: a[ix] for name, a in vals.items() if name.startswith(m+"_")}
            for k, vals in data.items()}


def compute(verbose=True):
    settings = load("raw.json")
    meta = load("judge.json")
    index, data = datasets()
    result = {}
    for name in SAMPLES:
        ix = np.array([i for i, r in enumerate(index) if r["split"] == name])
        group = [index[i] for i in ix]
        boot = Bootstrap([r["cluster"] for r in group])
        result[name] = dict(rows=len(ix), clusters=boot.k)
        for m in MODELS:
            r = analyze(group, m, subset(data, m, ix), boot, settings, meta)
            result[name][m] = r
            if verbose:
                print(name, m, "BA", round(r["observed"]["balanced"], 3),
                      "reader", round(r["role"]["accuracy"]["reader"], 3))
                for k in CONDITIONS:
                    for target in TARGETS:
                        cell = r[k][target]
                        print(k, target, round(cell["target"], 3), "MAE",
                              {method: round(cell["methods"][method]["mae"], 3)
                               for method in (*METHODS, "hybrid", "static", "quadratic")})
                print("J", {k: round(a["relative"], 3) for k, a in r["given"]["successor"]["methods"].items()})
    return result


if __name__ == "__main__":
    info, t = start("score", FILES)
    for k in ("judge", "raw", "given", "lock"):
        verify(k)
    finish("score", info, t, results=compute(), seed=SEED, replicates=B)
