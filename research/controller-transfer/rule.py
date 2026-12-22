"""Learn on two-noun D, then predict from ordinary features. No logits at inference.

Dimensions throughout are row, noun slot, selected site, value coordinate.
"""
import numpy as np

from protocol import TRAIN
from records import numbers, partners

SITES = ("13.10", "16.12", "22.11")
POSITION = ("first", "middle", "last", "delimiter")
ROLE = (*POSITION, *SITES, "equal_attention", "rule")
PLAIN = ("mean", *POSITION, "majority", *SITES, "equal_attention", "number_ridge",
         "value_ridge", "direct", "z_ridge", "rule")
CAUSAL = ("zero", "uniform", *POSITION, "attention", "direct", "compact_ridge", "vector_ridge", "rule")
LARGE = ("z_ridge", "vector_ridge")


def through(x, y):
    denom = float(np.sum(x*x))
    return float(np.sum(x*y)/denom) if denom else 0.


def affine(x, y):
    slope = through(x-x.mean(), y-y.mean())
    return {"b": slope, "a": float(y.mean()-slope*x.mean())}


def ridge(x, y):
    X = x.reshape(len(y.ravel()), -1)
    center, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1.
    z = (X-center)/sd
    slopes = np.linalg.solve(z.T @ z+10*np.eye(z.shape[1]), z.T @ (y.ravel()-y.mean()))
    return {"b": slopes.tolist(), "center": center.tolist(), "sd": sd.tolist(), "a": float(y.mean())}


def linear(x, p):
    if "center" in p:
        return p["a"]+((x-p["center"])/p["sd"]) @ p["b"]
    return p["a"]+x*p["b"]


def choices(tokens, positions):
    """Delimiter sees the surface tokens only. ',' = 13 and ' that' = 326."""
    w = len(positions)
    markers = np.where(np.isin(tokens, (13, 326)), np.arange(tokens.shape[1]), -1).max(1)
    later = np.asarray(positions)[None, :] > markers[:, None]
    return np.stack([np.zeros(len(tokens), dtype=int), np.full(len(tokens), (w-1)//2, dtype=int),
                     np.full(len(tokens), w-1, dtype=int), later.argmax(1)], axis=1)


def collect(data, groups, codes):
    """Strip scoring labels and template identities. Only D has targets."""
    result = {k: [] for k in ("a", "v", "z", "number", "choice")}
    for code in codes:
        group = groups[code]
        tokens, pos = np.asarray(group["tokens"]), group["positions"]
        for k in ("a", "v", "z"):
            x = data[code+"_"+k]
            if x.shape[0] != len(tokens) or not np.isfinite(x).all():
                raise ValueError("unbalanced features")
            result[k].append(x)
        result["choice"].append(choices(tokens, pos))
        result["number"].append(numbers(len(tokens), len(pos)))
    return {k: np.concatenate(v).astype(int if k=="choice" else float) for k, v in result.items()}


def axes(values, n):
    sg, pl = [values[n == sign].mean(0) for sign in (1, -1)]
    delta, center = (sg-pl)/2, (sg+pl)/2
    ss = (delta**2).sum(-1)
    unit = np.divide(delta, ss[:, None], out=np.zeros_like(delta), where=ss[:, None] > 0)
    return unit, (unit*center).sum(-1)


def evidence(inputs, params):
    a, v, z, n = [inputs[k] for k in ("a", "v", "z", "number")]
    B, W = n.shape
    axis, offset, u = [np.asarray(params[k]) for k in ("axis", "offset", "direct")]
    q = (v*axis).sum(-1)-offset
    j = np.arange(W)[None, :]
    flip = partners(B, W)
    if not np.all(n[flip, j] == -n):
        raise ValueError("donor numbering")
    value_diff = a[..., None]*(v[flip, j]-v)
    dose = a*(q[flip, j]-q)
    direct = (value_diff*u).sum(-1)
    counts = a*n[..., None]
    zbar = (z*u).sum((1, 2))
    role = {k: (inputs["choice"][:, i, None] == j).astype(float) for i, k in enumerate(POSITION)}
    scalar = {k: (n*r).sum(1) for k, r in role.items()}
    for h, label in enumerate(SITES):
        role[label] = a[:, :, h]
        scalar[label] = counts[:, :, h].sum(1)
    role["equal_attention"] = a.sum(2)
    scalar.update(majority=np.sign(n.sum(1)), equal_attention=counts.sum((1, 2)), direct=zbar)
    matrix = {"number_ridge": counts.sum(1), "value_ridge": (q*a).sum(1), "z_ridge": z.reshape(B, -1)}
    causal = {"rule": dose, "attention": -2*counts, "direct": direct,
              "uniform": np.broadcast_to(-2*n[..., None], dose.shape),
              "compact_ridge": np.stack([-2*counts, dose, direct], axis=-1),
              "vector_ridge": value_diff}
    return role, scalar, matrix, causal, a*q


def fit(data, groups):
    inputs = collect(data, groups, TRAIN)
    y = np.concatenate([data[g+"_c"] for g in TRAIN])
    target = np.concatenate([data[g+"_edited"] for g in TRAIN])-y[:, None, None]
    axis, offset = axes(inputs["v"], inputs["number"])
    p = {"axis": axis.tolist(), "offset": offset.tolist(), "direct": data["direct"].tolist()}
    roles, scalar, matrix, causal, aq = evidence(inputs, p)
    slopes = {}
    for method, x in causal.items():
        if method.endswith("_ridge"):
            slopes[method] = [ridge(x[:, :, h], target[:, :, h]) for h in range(3)]
        else:
            slopes[method] = [through(x[:, :, h], target[:, :, h]) for h in range(3)]
    for m in POSITION:
        slopes[m] = [[through(causal["uniform"][:, :, h][roles[m] == which],
                              target[:, :, h][roles[m] == which]) for h in range(3)] for which in (0, 1)]
    scalar["rule"] = (aq*slopes["rule"]).sum((1, 2))
    params = {m: affine(x, y) for m, x in scalar.items()}
    params.update({m: ridge(x, y) for m, x in matrix.items()})
    params["mean"] = float(y.mean())
    return {**p, "plain": params, "edit": slopes}


def predict(inputs, p):
    role, scalar, matrix, causal, aq = evidence(inputs, p)
    coefs, plain = p["edit"], p["plain"]
    role["rule"] = inputs["a"] @ coefs["rule"]
    scalar["rule"] = (aq*coefs["rule"]).sum((1, 2))
    c = {m: linear(v, plain[m]) for m, v in {**scalar, **matrix}.items()}
    c["mean"] = np.full(len(aq), plain["mean"])
    edit = {"zero": np.zeros_like(inputs["number"])}
    for m, x in causal.items():
        if m.endswith("_ridge"):
            edit[m] = sum(linear(x[:, :, h], coefs[m][h]) for h in range(3))
        else:
            edit[m] = x @ coefs[m]
    for m in POSITION:
        b = np.asarray(coefs[m])[role[m].astype(int)]
        edit[m] = (causal["uniform"]*b).sum(2)
    return {"choice": np.stack([role[m] for m in ROLE], axis=-1),
            "plain": np.stack([c[m] for m in PLAIN], axis=-1),
            "edit": np.stack([edit[m] for m in CAUSAL], axis=-1)}
