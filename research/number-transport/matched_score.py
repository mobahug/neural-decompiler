"""Stratified paired tests on identical bags of tokens, with every arm retained."""
import numpy as np

from contracts import finish, load_npz, start, validate
from matched import MATCH
from scalar import ARMS, FORECAST, OBS, donors, groups
from score import DRAWS, SEED, ci, contest, pool
from window_rule import LOCATORS, numbers

ROLE = LOCATORS+("syntax",)


def samples():
    rng = np.random.Generator(np.random.PCG64(SEED))
    sample = rng.integers(0, 16, size=(DRAWS, 32))
    sample[:, 16:] += 16
    return np.array([np.bincount(r, minlength=32) for r in sample], dtype=float)/32


def frame(g, c, choices, scores, preds, edited):
    n = len(c)
    j = g["controller"]
    sign = numbers(n)
    f = sign[:, j]*(c-c[donors(n)[:, j]])
    d = sign[:, :, None]*(c[:, None, None]-edited)
    target = d[:, :, 0]
    other = [k for k in range(3) if k != j]
    positions = choices == j
    decision = (scores > 0) == (c[:, None] > 0)
    expected = c*sign[:, j] > 0
    mixed = ~np.isin(np.arange(n) % 8, (0, 7))
    dev = np.abs(d-target[:, :, None])
    err = np.abs(preds-target[:, :, None])
    arrays = dict(full=f, positive=f > 0, grammar=expected, role=positions, agree=decision,
                  obs_error=np.abs(scores-c[:, None]), impact=d[:, j], magnitude=np.abs(d[:, j]),
                  distance=dev[:, j], off=dev[:, other].mean(1), causal=err[:, j],
                  off_causal=err[:, other].mean(1), off_size=np.abs(target[:, other]).mean(1))
    agg = {k: v.reshape(32, 8, *v.shape[1:]).mean(1) for k, v in arrays.items()}
    agg["mixed"] = expected[mixed].reshape(32, 6).mean(1)
    return agg


def report(rows, w):
    f = rows["full"].mean()
    a, ab = rows["impact"], rows["magnitude"]
    denom = w@a[:, 0]
    out = dict(full=float(f), positive=float(rows["positive"].mean()),
               grammar=float(rows["grammar"].mean()), mixed=float(rows["mixed"].mean()),
               role=dict(zip(ROLE, rows["role"].mean(0).tolist(), strict=True)),
               sign=dict(zip(OBS, rows["agree"].mean(0).tolist(), strict=True)),
               role_ci=ci(w@rows["role"][:, 0]),
               sign_ci=ci(w@rows["agree"][:, 0]), head=float(a[:, 0].mean()),
               abs_head=float(ab[:, 0].mean()), head_share=float(a[:, 0].mean()/f),
               head_share_ci=ci(denom/(w@rows["full"])), off_size=float(rows["off_size"].mean()),
               ordinary=contest(rows["obs_error"], OBS, len(OBS)-1, w),
               causal=contest(rows["causal"], FORECAST, len(FORECAST)-1, w),
               off_causal=dict(zip(FORECAST, rows["off_causal"].mean(0).tolist(), strict=True)))
    out["behavior"] = out["full"] > 1 and out["positive"] >= .75 and out["mixed"] >= .6
    out["arms"] = {}
    dist = rows["distance"]
    for i, key in enumerate(ARMS):
        out["arms"][key] = dict(nats=float(a[:, i].mean()), share=float(a[:, i].mean()/a[:, 0].mean()),
                                share_ci=ci((w@a[:, i])/denom), mae=float(dist[:, i].mean()),
                                relative_mae=float(dist[:, i].mean()/ab[:, 0].mean()),
                                relative_ci=ci((w@dist[:, i])/(w@ab[:, 0])),
                                off_mae=float(rows["off"][:, i].mean()))
    out["comparison"] = contest(dist[:, 4:7], ARMS[4:7], 2, w)
    return out


def joint(pred, w):
    # Compare complete three-order sets, keeping endings and masks paired.
    rows = []
    for end in ("a", "m"):
        names = [g for g in MATCH if g.endswith(end)]
        correct = np.logical_and.reduce([pred[g+"_choice"] == i for i, g in enumerate(names)])
        model = np.logical_and.reduce([(pred[g+"_output"] > 0) == (pred[g+"_c"][:, None] > 0)
                                       for g in names])
        role = correct.reshape(32, 8, -1).mean(1)
        mixed = model.reshape(32, 8, -1)[:, 1:7].mean(1)
        rows.append((role, mixed))
    roles, signs = [np.stack(x).mean(0) for x in zip(*rows, strict=True)]
    return dict(role=dict(zip(ROLE, roles.mean(0).tolist(), strict=True)), role_ci=ci(w@roles[:, 0]),
                sign_on_mixed=dict(zip(OBS, signs.mean(0).tolist(), strict=True)),
                sign_ci=ci(w@signs[:, 0]))


def evaluate():
    for name in ("axes", "matched-forecast", "matched-edits"):
        validate(name+".json")
    pred, raw = load_npz("matched-forecast.npz"), load_npz("matched-edits.npz")
    grps, data, w = groups(), {}, samples()
    for name in MATCH:
        data[name] = frame(grps[name], pred[name+"_c"], pred[name+"_choice"], pred[name+"_output"],
                           pred[name+"_causal"], raw[name])
    slots = ["first", "middle", "last"]
    subsets = {"all": MATCH, "almost": MATCH[::2], "most": MATCH[1::2]}
    subsets.update({key: MATCH[i*2:i*2+2] for i, key in enumerate(slots)})
    subsets.update({k: (k,) for k in MATCH})
    tab = {k: report(pool(data, names), w) for k, names in subsets.items()}
    for verb, ix in (("heard", slice(0, 16)), ("read", slice(16, 32))):
        for key in ["all", *MATCH]:
            r = pool(data, subsets[key])
            tab[verb if key == "all" else verb+"_"+key] = report({k: v[ix] for k, v in r.items()}, w[:, ix]*2)
    all_three = joint(pred, w)
    a = tab["all"]
    arms = a["arms"]
    prog = arms["gradient"]

    def better(k):
        return (a[k]["improvement"] >= .1 and a[k]["advantage_ci"][0] > 0 and
                all(tab[s][k]["advantage"] > 0 for s in slots))

    verdict = dict(behavior=all(tab[k]["behavior"] for k in MATCH),
                   order=(all(tab[k]["role"]["window"] >= .90 for k in slots) and
                          all_three["role"]["window"] >= .8),
                   strength=better("ordinary"),
                   scalar=(prog["relative_mae"] <= .25 and .8 <= prog["share"] <= 1.2 and
                           abs(arms["other63"]["share"]) <= .20 and
                           all(tab[k]["arms"]["gradient"]["relative_mae"] <= .35 and
                               tab[k]["abs_head"] >= .5 for k in slots)),
                   scalar_advantage=(a["comparison"]["improvement"] >= .1 and
                                     a["comparison"]["advantage_ci"][0] > 0),
                   causal_forecast=better("causal"))
    return dict(estimates=tab, criteria=verdict, matched=all_three, seed=SEED, draws=DRAWS)


if __name__ == "__main__":
    info, t = start(["matched-results.json"], ["matched_score.py", "matched-edits.json",
                                               "matched-forecast.json", "score.py", "matched-plan.md"])
    output = evaluate()
    finish(info, t, "matched-results.json", [], **output)
    tab = output["estimates"]["all"]
    print(output["criteria"])
    print(tab["role"], tab["ordinary"]["best"], tab["ordinary"]["improvement"])
    print(tab["arms"]["gradient"], tab["comparison"], tab["causal"])
