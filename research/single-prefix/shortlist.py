"""Three-candidate control logic, shared by the forecast and offline analysis."""
import numpy as np

PICKS = ("reader", "causal", "margin", "gradient_sum", "pair_only", "sym_only", "sym_sum", "whole_sum")


def short(valid, scores):
    order = np.argsort(-np.where(valid, scores, -np.inf), axis=1, kind="stable")
    if order.shape[1] < 3:
        order = np.column_stack((order, np.tile(order[:, :1], (1, 3-order.shape[1]))))
    top = order[:, :3]
    eligible = np.take_along_axis(valid, top, axis=1)
    if not eligible[:, 0].all():
        raise ValueError("no valid choice")
    return np.where(eligible, top, top[:, :1])


def choose(d):
    r, sign = d["reader"], d["sign"]
    c = d["c"][:, None]
    influence = sign*(c-d["pair"])
    symmetric = sign*(d["reverse"]-d["pair"])/2
    scores = (r, r+influence, r+sign*c, r+d["gradient"], influence, symmetric, r+symmetric, r+sign*(c-d["whole"]))
    return np.column_stack([x.argmax(1) for x in scores])
