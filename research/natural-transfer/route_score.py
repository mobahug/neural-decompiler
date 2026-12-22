"""Paired position comparisons. The target here is the full number change F."""
import numpy as np

from common import MODELS, arrays, finish, start, verify
from inference import Bootstrap, interval, fraction, groups
from proposals import details
from route_defs import FIXED, SETS, PAIR, path, index

POSITION = ("subject", "second", "last", "uniform")
CONTROLS = (*POSITION, "attention")


def derive(rows, tag, model, prior, raw):
    ix, sign = details(rows)
    c = prior[model+"_c"][ix]
    full = sign[ix]*(c-prior[model+"_donor"])
    key = tag+"_"+model
    count, best, noun = raw[key+"_choices"].T
    y = sign[ix, None]*(c[:, None]-raw[key+"_sections"])
    effects = dict(zip(FIXED, y[:, :PAIR].T, strict=True))
    d = y[:, PAIR:]
    valid = np.arange(d.shape[1])[None, :] < count[:, None]
    loss = np.where(valid, np.abs(d-full[:, None]), np.inf)
    i = np.arange(len(y))
    pair = d[:, 0]
    effects.update(pair=pair, second=d[:, 1], last=d[i, count-1], attention=d[i, best-1],
                   last_noun=d[i, np.maximum(noun-1, 0)], uniform=np.where(valid, d, 0.).sum(1)/count,
                   oracle=d[i, loss.argmin(1)], necessary=full-effects["without_j"],
                   interaction=pair-effects["keys"]-effects["values"],
                   key_credit=(pair+effects["keys"]-effects["values"])/2,
                   value_credit=(pair+effects["values"]-effects["keys"])/2)
    err = {k: np.abs(v-full) for k, v in effects.items()}
    # A uniformly selected position is one intervention, not an ensemble.
    err["uniform"] = np.where(valid, loss, 0.).sum(1)/count
    diagnostic = {
        "attention_chooses_j": best == 1, "j_is_optimal": loss[:, 0] == loss.min(1),
        "j_wins_strictly": loss[:, 0] < loss[:, 1:].min(1),
        "improves_on_subject": err["pair"] < err["subject"],
    }
    return full, sign[ix], effects, err, diagnostic


def contest(error, signs, draws, keys):
    best = min(keys, key=lambda k: error[k].mean())
    mae, control = error["pair"].mean(), error[best].mean()
    reduction = float(1-mae/control) if control else None
    diff = np.stack([draws[k] for k in keys]).min(0)-draws["pair"]
    ci = interval(diff)
    by_number = {}
    for value, label in ((1, "singular"), (-1, "plural")):
        ix = signs == value
        if not ix.any():
            continue
        winner = min(keys, key=lambda k: error[k][ix].mean())
        gain = error[winner][ix].mean()-error["pair"][ix].mean()
        by_number[label] = dict(n=int(ix.sum()), best=winner, gain=float(gain),
                                mae=float(error["pair"][ix].mean()))
    passed = (reduction is not None and reduction >= .10 and ci[0] > 0 and
              len(by_number) == 2 and all(v["gain"] > 0 for v in by_number.values()))
    return dict(best=best, best_mae=float(control), improvement=reduction, advantage=float(control-mae),
                advantage_ci=ci, by_number=by_number, passes=bool(passed))


def subset(data, mask, bs, label):
    full, signs, effects, errors, diagnostic = data
    f, s = full[mask], signs[mask]
    mu, size = f.mean(), np.abs(f).mean()
    omit = set()
    if label == "all":
        omit.add("second")
    if label != "last_noun":
        omit.add("last_noun")
    names = [k for k in effects if k not in omit]
    d = {k: effects[k][mask] for k in names}
    err = {k: errors[k][mask] for k in names}
    fx = bs.means(f)
    de = dict(zip(names, bs.means(np.column_stack(list(d.values()))).T, strict=True))
    draws = dict(zip(names, bs.means(np.column_stack(list(err.values()))).T, strict=True))
    out = dict(n=len(f), clusters=bs.k, plural=int((s < 0).sum()), full=float(mu), abs_full=float(size),
               full_ci=interval(fx), indicators={k: float(v[mask].mean()) for k, v in diagnostic.items()})
    table = out["arms"] = {}
    for k in names:
        table[k] = dict(mean=float(d[k].mean()), share=fraction(d[k].mean(), mu),
                        share_ci=interval(de[k]/fx), mae=float(err[k].mean()),
                        relative_mae=fraction(err[k].mean(), size), mae_ci=interval(draws[k]))
    out["pair_absence"] = fraction(np.abs(d["rest"]).mean(), size)
    out["value_fraction_of_pair"] = fraction(d["value_credit"].mean(), d["pair"].mean())
    out["value_fraction_ci"] = interval(de["value_credit"]/de["pair"])
    if bs.k < 2:
        # A single cluster has no estimable between-cluster sampling variance.
        out["full_ci"] = out["value_fraction_ci"] = None
        for arm in table.values():
            arm["share_ci"] = arm["mae_ci"] = None
    elif label != "all":
        out["controls"] = contest(err, s, draws, CONTROLS)
        out["position"] = contest(err, s, draws, POSITION)
        if label == "last_noun":
            out["noun"] = contest(err, s, draws, ("last_noun",))
        out["recovered"] = bool(.80 <= table["pair"]["share"] <= 1.20 and
                                table["pair"]["relative_mae"] <= .25 and out["pair_absence"] <= .20)
        out["both"] = out["recovered"] and out["controls"]["passes"]
    return out


def evaluate():
    raw, results = arrays("routes.npz"), {}
    for tag in SETS:
        rows, prior = index(tag), arrays(path(tag, "forecast.npz"))
        ix, _ = details(rows)
        cluster = np.array([rows[i]["cluster"] for i in ix])
        choices = np.stack([raw[tag+"_"+m+"_choices"] for m in MODELS])
        room = choices[:, :, 0].min(0)
        has_later_noun = choices[:, :, 2].min(0) > 0
        data = {m: derive(rows, tag, m, prior, raw) for m in MODELS}
        sets = (("twins", np.ones(len(ix), bool)),) if tag == "twins" else tuple(
            (key, groups(rows)[key][ix]) for key in ("ud", "wiki"))
        for g, group in sets:
            target = results[g] = {}
            for k, mask in (("all", group), ("two", group & (room >= 2)), ("three", group & (room >= 3)),
                            ("last_noun", group & has_later_noun)):
                if not mask.any():
                    target[k] = {}
                    continue
                bs = Bootstrap(cluster[mask])
                target[k] = {m: subset(data[m], mask, bs, k) for m in MODELS}
    return dict(scores=results, primary_pass=all(results[g]["two"][m]["both"]
                                                for g in ("ud", "wiki") for m in MODELS),
                attested_pass=all(results["twins"]["two"][m]["both"] for m in MODELS))


if __name__ == "__main__":
    info, t = start("route-results", ["route-plan.md", "route_defs.py", "proposals.py",
        "route_score.py", "inference.py", "calibration.py", "index.json", "twins-index.json",
        "routes.npz", "routes.json", "route-reference.npz", "route-reference.json",
        "forecast.npz", "twins-forecast.npz"])
    verify("routes")
    verify("route-reference")
    out = evaluate()
    finish("route-results", info, t, **out)
    print("Both criteria", out["primary_pass"], out["attested_pass"])
    for g, tab in out["scores"].items():
        for m in MODELS:
            row = tab["two"][m]
            print(g, m, row["n"], row["arms"]["pair"]["mae"], row["controls"]["best"],
                  row["controls"]["improvement"], row["controls"]["advantage_ci"], row["both"])
