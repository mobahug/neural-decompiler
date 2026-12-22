"""Array-only paired, cluster-level inference for role and intervention tests."""
import numpy as np

from common import SITES, MODELS, settings
from calibration import BASE, CONTROLS, EQUAL_RANK
from proposals import ACROSS, EDIT, LOCATORS, details, model_for

SEED, DRAWS = 20261223, 10000
GROUPS = ("ud", "wiki", "ewt", "gum")
PRIMARY = ("ud", "wiki")


def fraction(num, den):
    return float(num/den) if den else None


def interval(x):
    if not np.isfinite(x).all():
        raise ValueError("invalid bootstrap distribution")
    return np.percentile(x, [2.5, 97.5]).tolist()


class Bootstrap:
    """Resample clusters. Members have equal weight, even for unequal cluster sizes."""
    def __init__(self, clusters, n=DRAWS):
        _, self.group = np.unique(clusters, return_inverse=True)
        self.count = len(clusters)
        self.k = int(self.group.max()+1)
        rng = np.random.Generator(np.random.PCG64(SEED))
        ix = rng.integers(self.k, size=(n, self.k))
        freq = np.array([np.bincount(x, minlength=self.k) for x in ix], dtype=float)
        self.weight = freq/(freq@np.bincount(self.group))[:, None]

    def means(self, x):
        x = np.asarray(x)
        if len(x) != self.count:
            raise ValueError("mismatched samples")
        totals = np.zeros((self.k,)+x.shape[1:])
        np.add.at(totals, self.group, x)
        return self.weight@totals


def groups(rows):
    group = np.array([r["group"] for r in rows])
    return {k: group != "wiki" if k == "ud" else group == k for k in GROUPS}


def behavior(c, sign):
    ok = sign*c > 0
    sg, pl = sign == 1, sign == -1
    majority = max(sg.sum(), pl.sum())
    a = fraction(ok[sg].sum(), sg.sum())
    b = fraction(ok[pl].sum(), pl.sum())
    return dict(n=len(ok), majority=fraction(majority, len(ok)), majority_label="is" if sg.sum() >= pl.sum() else "are",
                accuracy=fraction(ok.sum(), len(ok)), correct=int(ok.sum()), singular=a, plural=b,
                n_plural=int(pl.sum()), balanced=(a+b)/2 if a is not None and b is not None else None,
                ties=int((c == 0).sum()))


def strict_scores(rows, model, strict, sign, group):
    truth = np.asarray([r[model]["ends"][r["subject"]] for r in rows])
    p, num = strict.T
    valid = (p >= 0) & group
    role = p == truth
    number = num == (sign < 0)
    n, attempted = int(group.sum()), int(valid.sum())
    joint = int((valid & role & number).sum())
    return dict(n=n, attempted=attempted, abstained=n-attempted,
                role=int((valid & role).sum()), number=int((valid & number).sum()),
                both=joint, wrong=attempted-joint, fraction_answered=attempted/n,
                conditional_joint=fraction(joint, attempted), joint_over_all=joint/n)


def location_scores(rows, model, locators, sign):
    truth = np.asarray([r["subject"] for r in rows])
    role = locators == truth[:, None]
    pl = np.asarray([np.asarray(r["labels"])[j] for r, j in zip(rows, locators, strict=True)])
    indicated = pl == (sign[:, None] < 0)
    eligible = np.array([r[model]["ends"][r["subject"]]+2 < r[model]["n"] for r in rows])
    return role, indicated, eligible


def locate_table(roles, verbs, idx, bs=None):
    if not idx.any():
        return dict(n=0)
    accuracy = roles[idx].mean(0)
    which = 1+int(accuracy[1:].argmax())
    out = dict(n=int(idx.sum()), role=dict(zip(LOCATORS, accuracy.tolist(), strict=True)),
               verb=dict(zip(LOCATORS, verbs[idx].mean(0).tolist(), strict=True)),
               best=LOCATORS[which], advantage=float(accuracy[0]-accuracy[which]))
    if bs is not None:
        draws = bs.means(roles[idx])
        ci = interval(draws[:, 0]-draws[:, 1:].max(1))
        out.update(clusters=bs.k, advantage_ci=ci, window_ci=interval(draws[:, 0]),
                   passes=bool(accuracy[0] >= .9 and ci[0] > 0))
    return out


def ordinary(rows, pred):
    _, sign = details(rows)
    cluster = np.array([r["cluster"] for r in rows])
    multi = np.array([len(r["labels"]) >= 2 for r in rows])
    clash = np.array([r["conflict"] for r in rows])
    paired = np.array([r["paired"] for r in rows])
    results = {}
    diagnostics = {k: location_scores(rows, model_for(k), pred[k+"_choices"], sign) for k in SITES}
    for group, members in groups(rows).items():
        out = results[group] = {}
        bs = Bootstrap(cluster[members & multi])
        for model in MODELS:
            for label, chosen in (("all", members), ("multi", members & multi), ("conflict", members & clash),
                                  ("paired", members & paired)):
                idx = model+"_"+label
                out[idx] = behavior(pred[model+"_c"][chosen], sign[chosen])
            for name in settings(model):
                role, indicated, eligible = diagnostics[name]
                block = out[name] = {}
                for label, subset in (("all", members), ("paired", members & paired)):
                    block["parser_"+label] = strict_scores(rows, model, pred[name+"_strict"], sign, subset)
                for k, mask in (("all", members), ("multi", members & multi), ("conflict", members & clash),
                                ("eligible", members & eligible), ("multi_eligible", members & multi & eligible),
                                ("paired", members & paired), ("paired_multi", members & paired & multi)):
                    block[k] = locate_table(role, indicated, mask, bs if k == "multi" else None)
    return results


def contest(error, draws, sign, target, controls):
    i = EDIT.index(target)
    js = [EDIT.index(k) for k in controls]
    avg = error.mean(0)
    best = min(js, key=avg.__getitem__)
    ci = interval(draws[:, js].min(1)-draws[:, i])
    pct = 1-avg[i]/avg[best] if avg[best] > 0 else None
    separate = {}
    for value, label in ((1, "singular"), (-1, "plural")):
        subset = error[sign == value].mean(0)
        j = min(js, key=subset.__getitem__)
        separate[label] = dict(best=EDIT[j], advantage=float(subset[j]-subset[i]),
                               versus_pooled_best=float(subset[best]-subset[i]))
    passed = (pct is not None and pct >= .1 and ci[0] > 0 and
              all(v["advantage"] > 0 for v in separate.values()))
    return dict(best=EDIT[best], best_mae=float(avg[best]), mae=float(avg[i]),
                advantage=float(avg[best]-avg[i]), improvement=None if pct is None else float(pct),
                advantage_ci=ci, numbers=separate, passes=bool(passed))


def physical(c, donor, sign, across, bs):
    raw = behavior(c, sign)
    full = sign*(c-donor)
    d = sign[:, None]*(c[:, None]-across)
    mu = full.mean()
    positive = (full > 0).mean()
    boot = bs.means(np.column_stack([full, d]))
    baseline = dict(n=len(c), clusters=bs.k, preference=raw, full=float(mu), full_ci=interval(boot[:, 0]),
                    positive=float(positive), abs_full=float(np.abs(full).mean()),
                    passes=bool(raw["balanced"] >= .7 and mu > 1 and positive >= .75))
    sources = {}
    for j, k in enumerate(ACROSS):
        sources[k] = dict(mean=float(d[:, j].mean()), share=fraction(d[:, j].mean(), mu),
                          mae_to_full=float(np.abs(d[:, j]-full).mean()),
                          mean_ci=interval(boot[:, j+1]))
    baseline["sources"] = sources
    return baseline


def breakdown(sign, d, h, tags):
    out = {}
    for k, ix in (("singular", sign == 1), ("plural", sign == -1), *tags.items()):
        if not ix.any():
            continue
        target = h[ix]
        error = np.abs(d[ix]-target[:, None]).mean(0)
        scale = np.abs(target).mean()
        out[k] = dict(n=int(ix.sum()), head=float(target.mean()), abs_head=float(scale),
                      mae=dict(zip(EDIT, error.tolist(), strict=True)),
                      relative_mae={a: fraction(e, scale) for a, e in zip(EDIT, error, strict=True)})
    return out


def interventions(c, sign, edited, baseline, tags, bs):
    d = sign[:, None]*(c[:, None]-edited)
    h = d[:, EDIT.index("whole")]
    error = np.abs(d-h[:, None])
    scale, mu = np.abs(h).mean(), h.mean()
    strong = bool(mu > 0 and scale >= .5)
    raw = breakdown(sign, d, h, tags)
    ma = error.mean(0)
    draws = bs.means(error)
    boot = bs.means(np.column_stack([np.abs(h), d]))
    summary = dict(head=float(mu), abs_head=float(scale), positive=float((h > 0).mean()),
                   head_ci=interval(boot[:, 1+EDIT.index("whole")]),
                   share_of_full=fraction(mu, baseline["full"]), substantial=strong, by_subset=raw)
    arms = summary["arms"] = {}
    for j, name in enumerate(EDIT):
        arms[name] = dict(mean=float(d[:, j].mean()), mean_ci=interval(boot[:, j+1]),
                          recovery=fraction(d[:, j].mean(), mu) if strong else None,
                          mae=float(ma[j]), mae_ci=interval(draws[:, j]),
                          relative_mae=fraction(ma[j], scale),
                          relative_ci=interval(draws[:, j]/boot[:, 0]) if strong else None)
    tests = summary["tests"] = {}
    for target, competitors in (("sum", CONTROLS), ("projection", EQUAL_RANK)):
        item = arms[target]
        fits = (baseline["passes"] and strong and item["relative_mae"] <= .25 and
                .8 <= item["recovery"] <= 1.2 and
                all(raw[v]["relative_mae"][target] <= .35 for v in ("singular", "plural")))
        test = contest(error, draws, sign, target, competitors)
        tests[target] = dict(recovered=bool(fits), contest=test, both=bool(fits and test["passes"]))
    tests["simple_only"] = contest(error, draws, sign, "sum", BASE)
    return summary


def causal(rows, pred, raw):
    ix, sign = details(rows)
    cluster = np.array([r["cluster"] for r in rows])
    conflict = np.array([r["conflict"] for r in rows])
    results = {}
    for group, members in groups(rows).items():
        take = np.flatnonzero(members[ix])
        idx = ix[take]
        bs = Bootstrap(cluster[idx])
        block = results[group] = {}
        for m in MODELS:
            c, s = pred[m+"_c"][idx], sign[idx]
            model = physical(c, pred[m+"_donor"][take], s, raw[m+"_across"][take], bs)
            block[m+"_model"] = model
            for name in settings(m):
                tags = {"conflict": conflict[idx], "no_conflict": ~conflict[idx]}
                block[name] = interventions(c, s, raw[name+"_edit"][take], model, tags, bs)
    return results


def conclusions(ordinary, causal):
    out = {}
    for k in SITES:
        out[k] = {"role": all(ordinary[g][k]["multi"]["passes"] for g in PRIMARY)}
        for rule in ("sum", "projection"):
            out[k][rule] = {prop: all(causal[g][k]["tests"][rule][prop] for g in PRIMARY)
                            for prop in ("recovered", "both")}
            out[k][rule]["advantage"] = all(causal[g][k]["tests"][rule]["contest"]["passes"]
                                             for g in PRIMARY)
    return out
