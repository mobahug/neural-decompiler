"""Closed-form single-sentence rule using the original 576 development rows."""
import numpy as np

from contracts import DEV, HERE, digest, finish, groups, load_npz, pair, read, start, validate
from scalar import DIRECTIONS

PIN = "3761d26b39f65ca8ea355026b738d85f602a7c8370697ff79460c0fc06fc1379"
SINGLE = ("two", "constant", "noun", "sum", "two_logit", "two_mean", "zero")
COPIED = ("gradient", "logit", "mean")
ADJUSTED = ("scaled_gradient", "scaled_logit", "scaled_mean")
ARMS = ("whole",) + SINGLE + COPIED + ADJUSTED
AXIS = (0, 0, 0, 0, 1, 2, 0, 0, 1, 2, 0, 1, 2)


def frames():
    if digest(HERE/"solo-tokens.json") != PIN:
        raise ValueError("input pin")
    return read("solo-tokens.json")["groups"]


def inputs(row):
    a, b = row.T
    return (row, np.ones_like(row[:, :1]), a[:, None], (a+b)[:, None], row, row)


def fit():
    data = load_npz("axes.npz")
    dev, axes = groups(), data["directions"]
    scores, targets, mass = [], [], []
    for g in DEV:
        j = dev[g]["controller"]
        pos = dev[g]["positions"][j]
        _, sign = pair(dev[g])
        c = data[g+"_c"]
        scores.append(sign[:, None]*(c[:, None]-data[g+"_edited"][:, j, [0, 4, 5, 6]]))
        q = data[g+"_parts"][:, j].astype(float).sum(1)
        targets.append(-sign[:, None]*(q@axes.T))
        mass.append(data[g+"_one"][:, pos:pos+2])
    y = np.concatenate(targets)
    score = np.concatenate(scores).mean(0)
    gains = score[0]/score[1:]
    params = {}
    for k, u, x in zip(SINGLE[:-1], AXIS[:6], inputs(np.concatenate(mass)), strict=True):
        params[k] = np.linalg.lstsq(x, y[:, u], rcond=None)[0].tolist()
    return dict(params=params, gains=gains.tolist(), directions=axes.tolist(),
                names=ARMS, order=DIRECTIONS, axis_index=AXIS)


def single(attention, sign, params):
    """No hidden states or predictions from other sentences enter this call."""
    pred = [x@np.asarray(params[key]) for key, x in zip(SINGLE[:-1], inputs(attention), strict=True)]
    return -sign[:, None]*np.column_stack([*pred, np.zeros(len(sign))])


def copied(q, lock):
    z = q@np.asarray(lock["directions"]).T
    return np.column_stack([z, z*np.asarray(lock["gains"])])


if __name__ == "__main__":
    info, t = start(["solo-lock.json"], ["solo_fit.py", "solo_inputs.py", "solo-plan.md", "solo-tokens.json",
                                         "axes.json", "axes.npz", "scalar.py"])
    validate("axes.json")
    lock = fit()
    finish(info, t, "solo-lock.json", [], **lock)
    print(lock["params"], lock["gains"])
