"""Locked decision code. Each draw resamples entire lexical triples."""
from __future__ import annotations

import numpy as np

from protocol import CLAUSE, FRONT, SHIFT, TEST
from records import numbers, partners, task
from rule import CAUSAL, LARGE, PLAIN, ROLE

PANELS = {"primary": CLAUSE+SHIFT, "fronted": FRONT, "marked": CLAUSE, "changed": SHIFT}
SEED = 20261223
DRAW = np.random.Generator(np.random.PCG64(SEED)).integers(36, size=(10000, 36))
BOOT = np.array([np.bincount(sample, minlength=36) for sample in DRAW])/36


def ci(sample):
    return np.percentile(sample, (2.5, 97.5), method="linear").tolist()


def join(records, codes, field):
    return np.stack([records[code+"_"+field].reshape(36, 24, *records[code+"_"+field].shape[1:])
                     for code in codes], axis=1)


def family(values, mask=None):
    """Mean over all but first (triple) and last (method) axes."""
    if mask is None:
        return values.reshape(36, -1, values.shape[-1]).mean(1)
    keep = np.broadcast_to(mask, values.shape[:-1])
    indices = keep.reshape(36, -1).sum(1)
    if not (indices == indices[0]).all() or indices[0] == 0:
        raise ValueError("unbalanced comparison")
    return values[keep].reshape(36, -1, values.shape[-1]).mean(1)


def label(means, methods):
    return {m: float(v) for m, v in zip(methods, means, strict=True)}


def contrast(values, methods, controls):
    idx = methods.index("rule")
    use = [methods.index(m) for m in controls]
    means = values.mean(0)
    best = min(use, key=lambda i: (means[i], methods[i]))
    change = float(means[best]-means[idx])
    boot = (BOOT @ (values[:, use]-values[:, [idx]])).min(1)
    return {"best": methods[best], "baseline": float(means[best]), "rule": float(means[idx]),
            "savings": change, "ci": ci(boot),
            "fraction_saved": change/float(means[best]) if means[best] else None,
            "families_rule_better": int((values[:, idx] < values[:, best]).sum())}


def comparison(errors, methods, masks):
    out = {}
    for part, mask in {"all": None, **masks}.items():
        values = family(errors, mask)
        out[part] = {"mae": label(values.mean(0), methods)}
        for scope in ("simple", "all_methods"):
            controls = [m for m in methods if m != "rule" and (scope == "all_methods" or m not in LARGE)]
            out[part][scope] = contrast(values, methods, controls)
    for scope in ("simple", "all_methods"):
        a = out["all"][scope]
        gates = {"reduction": a["fraction_saved"] is not None and a["fraction_saved"] >= .20,
                 "interval": a["ci"][0] > 0, "hard": out["hard"][scope]["savings"] > 0}
        if "controller" in masks:
            gates["controller"] = out["controller"][scope]["savings"] > 0
        out[scope+"_gates"] = {**gates, "win": all(gates.values())}
    return out


def evaluate(codes, pred, raw, behavior):
    # Axes are family, pattern, rotation/mask, then optional slot and method.
    c, e = join(raw, codes, "c"), join(raw, codes, "patched")
    plain, edit, scores = [join(pred, codes, k) for k in ("plain", "edit", "choice")]
    n = numbers(24, 3)[None, None]
    role_index = np.array([int(g[1])-1 for g in codes])
    controller = (role_index[:, None] == np.arange(3))[None, :, None, :]
    s = (n*controller).sum(-1)
    mixed = (n.min(-1) != n.max(-1))
    hard = n.sum(-1)*s == -1
    selected = (np.where(controller[..., None], scores, -np.inf).max(-2) >
                np.where(controller[..., None], -np.inf, scores).max(-2))
    alternate = partners(24, 3)
    y = e-c[..., None]
    directed = -n*y
    full = ((c[..., None]-c[:, :, alternate])*n*controller).sum(-1)
    hits = plain*c[..., None] > 0
    abs_c, abs_y = np.abs(plain-c[..., None]), np.abs(edit-y[..., None])
    plain_score = comparison(abs_c, PLAIN, {"mixed": mixed, "hard": hard})
    edit_score = comparison(abs_y, CAUSAL, {"hard": hard[..., None], "controller": controller,
                                            "other": ~controller, "hard_controller": hard[..., None] & controller})
    slots = {}
    for j in sorted(set(role_index.tolist())):
        at = (role_index == j)[None, :, None]
        slot = np.broadcast_to(at, c.shape)
        weight = float(full[slot].mean())
        shifts = directed[slot].mean(0)
        observed = float(np.abs(y[slot][:, j]).mean())
        role = label(family(selected, slot).mean(0), ROLE)
        mixed_acc = label(family(hits, slot & mixed).mean(0), PLAIN)
        hard_acc = label(family(hits, slot & hard).mean(0), PLAIN)
        fraction = float(shifts[j]/weight) if weight else None
        gates = {"select": role["rule"] >= .80, "mixed": mixed_acc["rule"] >= .80,
                 "hard": hard_acc["rule"] >= .70, "signal": observed >= .50,
                 "dominant": bool(shifts[j] > np.delete(shifts, j).max()),
                 "substantial": weight > 0 and fraction is not None and fraction >= .25}
        slots[str(j+1)] = {"choice": role, "mixed_match": mixed_acc, "hard_match": hard_acc,
                           "full": weight, "directed_by_source": shifts.tolist(),
                           "controller_abs": observed, "fraction": fraction, "gates": gates}
    magnitude = float(np.abs(y).mean())
    error = edit_score["all"]["mae"]["rule"]
    gates = {"behavior": all(behavior[g]["pass"] for g in codes),
             "selection": all(v["gates"]["select"] for v in slots.values()),
             "preference": all(v["gates"]["mixed"] and v["gates"]["hard"] for v in slots.values()),
             "source": all(v["gates"]["signal"] and v["gates"]["dominant"] and v["gates"]["substantial"]
                           for v in slots.values()),
             "accuracy": magnitude > 0 and error <= .5*magnitude}
    transfer = all(gates.values())
    wins = {scope: transfer and plain_score[scope+"_gates"]["win"] and edit_score[scope+"_gates"]["win"]
            for scope in ("simple", "all_methods")}
    aligned = selected.reshape(36, len(codes)//3, 3, 24, len(ROLE)).all(axis=2)
    return {"patterns": codes, "prefixes": c.size, "interventions": y.size, "slots": slots,
            "choice": label(family(selected).mean(0), ROLE),
            "all_three": label(family(aligned).mean(0), ROLE),
            "mixed_sign": label(family(hits, mixed).mean(0), PLAIN),
            "hard_sign": label(family(hits, hard).mean(0), PLAIN),
            "mean_abs_effect": magnitude, "relative_error": error/magnitude if magnitude else None,
            "plain": plain_score, "edit": edit_score, "transfer_gates": gates, "transfers": transfer,
            "beats": wins}


def score(pred, raw):
    behavior = {g: task(g, raw[g+"_c"]) for g in TEST}
    by_group = {}
    for g in TEST:
        c, edits = raw[g+"_c"], raw[g+"_patched"]
        n = numbers(len(c), 3)
        scores = pred[g+"_choice"][:, :, -1]
        j = int(g[1])-1
        good = scores[:, j] > np.delete(scores, j, axis=1).max(1)
        full = (c-c[partners(len(c), 3)[:, j]])*n[:, j]
        shift = ((c-edits[:, j])*n[:, j]).mean()
        by_group[g] = {"selected": int(good.sum()), "full": float(full.mean()),
                       "oriented_controller_shift": float(shift),
                       "fraction": float(shift/full.mean()) if full.mean() else None,
                       "plain_mae": float(np.abs(pred[g+"_plain"][:, -1]-c).mean()),
                       "edit_mae": float(np.abs(pred[g+"_edit"][:, :, -1]-(edits-c[:, None])).mean())}
    return {"behavior": behavior, "by_pattern": by_group,
            "panels": {name: evaluate(groups, pred, raw, behavior) for name, groups in PANELS.items()}}
