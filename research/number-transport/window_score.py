"""Evaluate the secondary experiment using the prespecified lexical clusters."""
import numpy as np

from contracts import (DEV, TEST, effects, finish, groups, load_npz, start, validate)
from score import ci, contest, draws, pool
from stimulus import BASE
from window_defs import ARMS
from window_rule import LOCATORS, METHODS

PATHS = ARMS + ("S", "SP")


def frame(g, scores, choices, c, main, y):
    f, d = effects(g, c, np.column_stack([y, main[:, 1], main[:, 5]]))
    errors = np.abs(scores-c[:, None])
    agrees = (scores > 0) == (c[:, None] > 0)
    correct = choices == g["controller"]
    n = 8*g["rotations"]
    arrays = dict(full=f, magnitude=np.abs(f), effect=d, distance=np.abs(f[:, None]-d),
                  errors=errors, agrees=agrees, correct=correct)
    return {k: v.reshape(-1, n, *v.shape[1:]).mean(1) for k, v in arrays.items()}


def report(rows, w):
    f, absf = rows["full"].mean(), rows["magnitude"].mean()
    denom = w@rows["full"]
    out = dict(full=float(f), forecast=contest(rows["errors"], METHODS, len(METHODS)-1, w),
               role=dict(zip(LOCATORS, rows["correct"].mean(0).tolist(), strict=True)),
               sign=dict(zip(METHODS, rows["agrees"].mean(0).tolist(), strict=True)))
    out["role_ci"] = ci(w@rows["correct"][:, 0])
    out["sign_ci"] = ci(w@rows["agrees"][:, 0])
    controls = ["SJ", "skip", "SP"]
    compare = rows["distance"][:, [PATHS.index(k) for k in controls]]
    out["position"] = contest(compare, controls, 2, w)
    paths = out["paths"] = {}
    for i, name in enumerate(PATHS):
        a = rows["effect"][:, i]
        err = rows["distance"][:, i].mean()
        paths[name] = dict(nats=float(a.mean()), share=float(a.mean()/f), ci=ci((w@a)/denom),
                           mae=float(err), relative_mae=float(err/absf))
    return out


def evaluate():
    for name in ("model", "measured", "window-forecast", "window-edits"):
        validate(name+".json")
    dev, main, pred, raw = [load_npz(name+".npz") for name in
                            ("development", "measured", "window-forecast", "window-edits")]
    grps, data = groups(), {}
    for g in DEV + TEST:
        init = dev if g in DEV else main
        data[g] = frame(grps[g], pred[g+"_output"], pred[g+"_choice"], init[g+"_c"],
                        init[g+"_edits"], raw[g])
    w = draws(40)
    subsets = {"all": TEST, "short": TEST[::2], "long": TEST[1::2]}
    subsets.update({b: (b+"s", b+"l") for b in BASE})
    subsets.update({g: (g,) for g in TEST})
    tab = {k: report(pool(data, names), w) for k, names in subsets.items()}
    tab["development"] = report(pool(data, DEV), draws(36))
    a = tab["all"]
    paths, comp, rule = a["paths"], a["position"], a["forecast"]

    def floor(effect, threshold):
        return all(tab[b]["paths"][effect]["share"] >= threshold for b in BASE)

    verdict = dict(pair=(paths["SJ"]["share"] >= .8 and floor("SJ", .65) and
                         paths["SJ"]["relative_mae"] <= .25 and paths["rest"]["share"] <= .20 and
                         comp["improvement"] >= .1 and comp["advantage_ci"][0] > 0),
                   relay=(paths["J"]["share"] >= .2 and floor("J", .1)),
                   one_head=(paths["headSJ"]["share"] >= .35 and floor("headSJ", .25)),
                   score=(rule["improvement"] >= .1 and rule["advantage_ci"][0] > 0 and
                          all(tab[b]["forecast"]["advantage"] > 0 for b in BASE)))
    return dict(estimates=tab, criteria=verdict)


if __name__ == "__main__":
    info, t = start(["window-results.json"], ["window_score.py", "score.py", "window-plan.md",
                                               "window-edits.json", "window-forecast.json", "measured.json"])
    output = evaluate()
    finish(info, t, "window-results.json", [], **output)
    tab = output["estimates"]["all"]
    print(output["criteria"])
    print({k: round(v["share"], 3) for k, v in tab["paths"].items()})
    print(tab["forecast"])
    print(tab["role"])
