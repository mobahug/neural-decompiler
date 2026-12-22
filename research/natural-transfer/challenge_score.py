"""Falsification check for the immediately following position using matched stems."""
import numpy as np

from common import MODELS, arrays, finish, read, start, verify
from challenge import GROUPS
from inference import Bootstrap, behavior, interval
from route_defs import PAIR
from route_score import derive, subset, contest, CONTROLS


def evaluate():
    rows = read("challenge-index.json")["rows"]
    prior = arrays("challenge-forecast.npz")
    outputs = {**prior, **arrays("challenge-measured.npz")}
    n = len(rows)
    cluster = np.array([r["cluster"] for r in rows])
    masks = {g: np.array([r["group"] == g for r in rows]) for g in GROUPS}
    np.testing.assert_array_equal(cluster[masks[GROUPS[0]]], cluster[masks[GROUPS[1]]])
    bs = Bootstrap(cluster[masks[GROUPS[0]]])
    results, matched = {}, {}
    for model in MODELS:
        full, signs, effects, errors, diagnostic = derive(rows, "challenge", model, prior, outputs)
        k = "challenge_"+model
        score = outputs[k+"_sections"][np.arange(n), PAIR+outputs[k+"_prep"]-1]
        effect = signs*(prior[model+"_c"]-score)
        effects["preposition"] = effect
        errors["preposition"] = np.abs(effect-full)
        for group, mask in masks.items():
            label = "participle" if group == GROUPS[0] else "preposition"
            out = subset((full, signs, effects, errors, diagnostic), mask, bs, label)
            ok = behavior(prior[model+"_c"][mask], signs[mask])
            out["behavior"] = ok
            out["positive"] = float((full[mask] > 0).mean())
            out["behavior_pass"] = bool(ok["balanced"] >= .7 and out["full"] > 1 and out["positive"] >= .75)
            if group == GROUPS[0]:
                keys = (*CONTROLS, "preposition")
                err = {k: errors[k][mask] for k in ("pair", *keys)}
                means = {k: bs.means(v) for k, v in err.items()}
                out["preposition_only"] = contest(err, signs[mask], means, ("preposition",))
                out["all_controls"] = contest(err, signs[mask], means, keys)
            else:
                np.testing.assert_array_equal(errors["pair"][mask], errors["preposition"][mask])
                out["all_controls"] = out["controls"]
            out["pass_all"] = out["behavior_pass"] and out["recovered"] and out["all_controls"]["passes"]
            results.setdefault(group, {})[model] = out
        diff = errors["pair"][masks[GROUPS[0]]]-errors["pair"][masks[GROUPS[1]]]
        matched[model] = dict(extra_mae_after_participle=float(diff.mean()), ci=interval(bs.means(diff)))
    return dict(scores=results, matched=matched, passes=all(results[g][m]["pass_all"] for g in GROUPS for m in MODELS))


if __name__ == "__main__":
    jobs = ("challenge-forecast", "challenge-measured", "challenge-reference")
    info, t = start("challenge-results", ["challenge-index.json", "challenge-plan.md", "challenge.py",
        "corpus.py", "twins.py", "challenge_score.py", "inference.py", "route_defs.py",
        "route_score.py", "proposals.py", "calibration.py",
        *[r+ext for r in jobs for ext in (".json", ".npz")]])
    for r in jobs:
        verify(r)
    result = evaluate()
    finish("challenge-results", info, t, **result)
    for group, table in result["scores"].items():
        for m, r in table.items():
            print(group, m, r["pass_all"], r["all_controls"]["best"], r["all_controls"]["improvement"],
                  r["arms"]["pair"]["share"], r["arms"]["preposition"]["share"])
    print(result["matched"])
