"""Array-only re-estimation on the old, controlled development sentences."""
import numpy as np

from common import PY, GPT, OLD, ORIGINAL, arrays, check, read

GROUPS = ("C1", "C2")
BASE = ("zero", "constant", "noun", "successor")
CONTROLS = BASE+("two", "logit_sum", "mean_sum")
GAIN = ("sum", *CONTROLS[1:])
EQUAL_RANK = ("logit", "mean")
OLD_SCORE = 1.764120006105966  # development.npz, rank_transport[161]
OLD_SHA = "3a5dca4950e2d39cb58a4b88da6b2e510ea8f3bf099b36a9f645e6db5c027100"


def features(mass):
    a, b = mass[:, :1], mass[:, 1:]
    return {"sum": (0, a+b), "constant": (0, np.ones_like(a)), "noun": (0, a),
            "successor": (0, b), "two": (0, mass), "logit_sum": (1, a+b), "mean_sum": (2, a+b)}


def unit(x):
    norm = np.linalg.norm(x)
    if norm < 1e-10:
        raise ValueError("degenerate development direction")
    return x/norm


def estimate(site, directions, mass, q, signs):
    targets = -signs[:, None]*(q@directions.T)
    params = {name: np.linalg.lstsq(x, targets[:, j], rcond=None)[0].tolist()
              for name, (j, x) in features(mass).items()}
    return dict(site=list(site), directions=directions.tolist(), params=params)


def original():
    """Use the archived directions and coefficients verbatim. Derive new controls only."""
    saved, old, dev = read(OLD/"solo-lock.json"), arrays(OLD/"axes.npz"), read(OLD/"tokens.json")
    weights, q, signs, c = [], [], [], []
    for g in GROUPS:
        frame = dev["groups"][g]
        j = frame["controller"]
        pos = frame["positions"][j]
        c.extend(old[g+"_c"])
        signs.extend(np.where(np.arange(len(old[g+"_c"])) & (1 << j), -1., 1.))
        weights.append(old[g+"_one"][:, pos:pos+2])
        q.append(old[g+"_parts"][:, j].astype(float).sum(1))
    lock = estimate(ORIGINAL, np.asarray(saved["directions"]), np.concatenate(weights),
                    np.concatenate(q), np.array(signs))
    for k in ("constant", "noun", "sum", "two"):
        np.testing.assert_allclose(lock["params"][k], saved["params"][k], atol=1e-10, rtol=0.)
        lock["params"][k] = saved["params"][k]
    return lock, c


def scores(data, m):
    return (data[m+"_deriv"]*data[m+"_signed_change"]).sum(-1)


def top(a):
    if a.shape != (24, 16) or not np.isfinite(a).all():
        raise ValueError("head scores")
    return divmod(int(a.argmax()), 16)


def from_synthetic(data, name, model, site):
    signs = data[model+"_s"]
    mean = (data[name+"_z"]*signs[:, None]).mean(0)
    axes = np.stack([unit(x) for x in (data[model+"_deriv"][site], data[name+"_read"], mean)])
    return estimate(site, axes, data[name+"_mass"], data[name+"_q"], signs)


def fit(data):
    # All settings are fixed before loading the natural test cache.
    old, before = original()
    score = scores(data, PY)
    if top(score) != ORIGINAL:
        raise ValueError(top(score))
    rerun = from_synthetic(data, PY, PY, ORIGINAL)
    checks = {"contrast": check(before, data[PY+"_c"], "ordinary"),
              "ranking": check(OLD_SCORE, score[ORIGINAL], "previous score"),
              "directions": check(old["directions"], rerun["directions"], "previous axes")}
    for k in GAIN:
        checks[k] = check(old["params"][k], rerun["params"][k], k)
    local = top(scores(data, GPT))
    return {PY: old, "gpt2_literal": old,
            "gpt2_refit": from_synthetic(data, "gpt2_refit", GPT, ORIGINAL),
            "gpt2_local": from_synthetic(data, "gpt2_local", GPT, local)}, checks
