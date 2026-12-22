"""Evaluate proposed single-sentence and paired edits against true head swaps."""
import numpy as np

from contracts import effects, finish, load_npz, pair, start, validate
from score import ci, contest, draws, pool
from solo_fit import ADJUSTED, ARMS, COPIED, SINGLE, frames
from solo_inputs import SOLO


def frame(g, c, y):
    _, sign = pair(g)
    f, d = effects(g, c, y)
    mixed = ~np.isin(np.arange(len(c))%8, (0, 7))
    ok = sign*c > 0
    values = dict(full=f, positive=f > 0, correct=ok, effect=d, magnitude=np.abs(d[:, 0]),
                  error=np.abs(d-d[:, :1]))
    rows = {k: v.reshape(48, 8, *v.shape[1:]).mean(1) for k, v in values.items()}
    rows["mixed"] = ok[mixed].reshape(48, 6).mean(1)
    return rows


def compare_scaled(err, w):
    # Both sides may choose the better amplitude. Reselect on each draw.
    ours = [ARMS.index(k) for k in ("gradient", "scaled_gradient")]
    other = [ARMS.index(k) for k in ("logit", "mean", "scaled_logit", "scaled_mean")]
    means = err.mean(0)
    us, them = min(ours, key=means.__getitem__), min(other, key=means.__getitem__)
    boot = w@err
    delta = boot[:, other].min(1) - boot[:, ours].min(1)
    return dict(primary=ARMS[us], best=ARMS[them], improvement=float(1-means[us]/means[them]),
                advantage=float(means[them]-means[us]), advantage_ci=ci(delta))


def report(rows, w):
    f = rows["full"].mean()
    d, err = rows["effect"], rows["error"]
    target = rows["magnitude"]
    den = w@d[:, 0]
    out = dict(full=float(f), positive=float(rows["positive"].mean()),
               grammar=float(rows["correct"].mean()), mixed=float(rows["mixed"].mean()),
               target=float(d[:, 0].mean()), abs_target=float(target.mean()),
               head_share=float(d[:, 0].mean()/f), head_share_ci=ci(den/(w@rows["full"])))
    out["behavior"] = out["positive"] >= .75 and out["mixed"] >= .60 and out["full"] > 1
    arms = out["arms"] = {}
    for i, key in enumerate(ARMS):
        arms[key] = dict(nats=float(d[:, i].mean()), share=float(d[:, i].mean()/d[:, 0].mean()),
                         share_ci=ci((w@d[:, i])/den), relative_mae=float(err[:, i].mean()/target.mean()),
                         relative_ci=ci((w@err[:, i])/(w@target)), mae=float(err[:, i].mean()))
    for name, keys in (("single", SINGLE), ("copied", COPIED)):
        table = err[:, [ARMS.index(k) for k in keys]]
        out[name] = contest(table, keys, len(keys)-1, w)
    out["scaled"] = compare_scaled(err, w)
    return out


def evaluate():
    for name in ("solo-lock", "solo-forecast", "solo-measure"):
        validate(name+".json")
    pred = load_npz("solo-forecast.npz")
    raw = load_npz("solo-measure.npz")
    grps, w = frames(), draws(48)
    data = {g: frame(grps[g], pred[g+"_c"], raw[g]) for g in SOLO}
    slots = ["first", "middle", "last"]
    subsets = {"all": SOLO, "still": SOLO[::2], "possibly": SOLO[1::2]}
    subsets.update({key: SOLO[2*i:2*i+2] for i, key in enumerate(slots)})
    subsets.update({g: (g,) for g in SOLO})
    tab = {k: report(pool(data, names), w) for k, names in subsets.items()}
    a = tab["all"]
    primary = a["arms"]["two"]
    criteria = dict(behavior=all(tab[k]["behavior"] for k in SOLO),
                    single_recovery=(primary["relative_mae"] <= .25 and .8 <= primary["share"] <= 1.2 and
                                     all(tab[k]["arms"]["two"]["relative_mae"] <= .35 and
                                         tab[k]["abs_target"] >= .5 for k in slots)))
    for k in ("single", "copied", "scaled"):
        criteria[k+"_advantage"] = (a[k]["improvement"] >= .10 and a[k]["advantage_ci"][0] > 0 and
                                     all(tab[s][k]["advantage"] > 0 for s in slots))
    return dict(estimates=tab, criteria=criteria)


if __name__ == "__main__":
    info, t = start(["solo-results.json"], ["solo_score.py", "solo-measure.json", "solo-forecast.json",
                                             "score.py", "solo-plan.md"])
    output = evaluate()
    finish(info, t, "solo-results.json", [], **output)
    tab = output["estimates"]["all"]
    print(output["criteria"])
    print(tab["arms"]["two"], tab["single"])
    print(tab["copied"], tab["scaled"])
