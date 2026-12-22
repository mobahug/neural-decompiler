"""One rule, eight controls. Pure NumPy, no weights or intervention runner at inference."""
from itertools import combinations

import numpy as np

PRIMARY = "product"
BASELINES = ("zero", "dla", "add_medians", "add_signals", "pair_median",
             "fraction", "constant_extra", "ridge")
METHODS = (PRIMARY, *BASELINES)


def names(heads):
    return sorted(heads) + ["+".join(t) for t in combinations(sorted(heads), 2)]


def cell(x, j):
    return np.asarray(x, dtype=np.float64).reshape(-1, 4)[:, j]


def slope(x, y):
    return float((x @ y)/(x @ x)) if x @ x > 0 else 0.


def observed(c, patched):
    """Absolute contrast to donor-oriented shift. Even rows are singular recipients."""
    c = np.asarray(c, dtype=np.float64).reshape(-1, 2)
    result = {}
    for name, new in patched.items():
        delta = np.asarray(new, dtype=np.float64).reshape(c.shape)-c
        result[name] = (delta*[-1., 1.]).reshape(-1)
    return result


def panel_outcomes(discovery):
    result = {h: np.full(144, np.nan) for h in names(discovery["panel_heads"])}
    for entry in discovery["ledger"]:
        ix = entry["rows"]
        for name, values in entry["c"].items():
            if name in result:
                if np.isfinite(result[name][ix]).any():
                    raise ValueError("duplicate panel observation")
                result[name][ix] = values
    if not all(np.isfinite(v).all() for v in result.values()):
        raise ValueError("missing development edits")
    return observed(discovery["inputs"]["c"], result)


def data(features, name, j):
    z = [features["head"][h] for h in name.split("+")]
    signals = [cell(h["x"], j) for h in z]
    contributions = [cell(h["dla"], j) for h in z]
    attn = [cell(h["attention"], j) for h in z]
    recipient, donor = cell(features["c"], j), cell(features["c"], j ^ 1)
    full = (recipient-donor) * (1 if j % 2 == 0 else -1)
    regressors = np.column_stack([*signals, *contributions, *attn, recipient, donor])
    return signals, sum(contributions), full, regressors


def ridge_fit(X, y):
    mean, std = X.mean(0), X.std(0)
    std[std == 0] = 1.
    Z = (X-mean)/std
    b = np.linalg.solve(Z.T @ Z + 10*np.eye(Z.shape[1]), Z.T @ (y-y.mean()))
    return {"xbar": mean.tolist(), "scale": std.tolist(),
            "slope": b.tolist(), "intercept": float(y.mean())}


def fit(discovery):
    features = discovery["inputs"]
    outcomes = panel_outcomes(discovery)
    heads = discovery["panel_heads"]
    parameters = {}
    for name in names(heads):
        arms = name.split("+")
        parameters[name] = []
        for j in range(4):
            x, _, full, X = data(features, name, j)
            y = cell(outcomes[name], j)
            strong = full >= 1
            if not strong.any():
                raise ValueError("no strong flips to fit fraction")
            coef = {"median": float(np.median(y)), "fraction": float(np.median(y[strong]/full[strong])),
                    "ridge": ridge_fit(X, y)}
            if len(arms) == 1:
                coef["b"] = slope(x[0], y)
            else:
                predicted_sum = sum(parameters[h][j]["b"]*t for h, t in zip(arms, x, strict=True))
                resid = y-predicted_sum
                actual_extra = y-sum(cell(outcomes[h], j) for h in arms)
                coef.update(g=slope(x[0]*x[1], resid), offset=float(np.median(resid)),
                            median_I=float(np.median(actual_extra)))
            parameters[name].append(coef)
    return {"heads": heads, "axes": {h: features["head"][h]["axis"] for h in heads},
            "cells": parameters}


def predict(features, fitted):
    """All arrays use positive = toward donor grammar. Singles have no product term."""
    if fitted["axes"] != {h: row["axis"] for h, row in features["head"].items()}:
        raise ValueError("changed number axes")
    n = len(features["c"])
    result = {}
    for name, coefs in fitted["cells"].items():
        arms = name.split("+")
        row = {method: np.full(n, np.nan) for method in METHODS}
        for j, p in enumerate(coefs):
            x, direct, full, X = data(features, name, j)
            add = sum(fitted["cells"][h][j]["b"]*t for h, t in zip(arms, x, strict=True))
            r = p["ridge"]
            ridge = ((X-r["xbar"])/r["scale"]) @ r["slope"]+r["intercept"]
            pred = {"zero": 0., "dla": direct, "add_signals": add,
                    "add_medians": sum(fitted["cells"][h][j]["median"] for h in arms),
                    "fraction": p["fraction"]*full, "pair_median": p["median"], "ridge": ridge,
                    "constant_extra": add+p.get("offset", 0.),
                    PRIMARY: add+p.get("g", 0.)*np.prod(x, axis=0)}
            for method in METHODS:
                row[method][j::4] = pred[method]
        if not all(np.isfinite(v).all() for v in row.values()):
            raise ValueError("incomplete forecasts")
        result[name] = {method: v.tolist() for method, v in row.items()}
    return result
