"""Mask the earlier-to-final attention inputs in the two-token follow-up."""
import numpy as np

from contracts import H, L, checked, pair
from window_rule import READER

ARMS = ("J", "SJ", "rest", "exceptJ", "skip", "head", "headS", "headJ", "headSJ", "headRest", "blind")


def masks(g, choice, layer):
    i = g["positions"][g["controller"]]
    n = len(choice)
    t = np.arange(g["length"]-1)
    pred = np.asarray(g["positions"])[choice]
    at = np.abs(t[None, :] - pred[:, None] - .5) < 1.
    s, j = (t == i), (t == i+1)
    out = np.zeros((n, H, len(ARMS), len(t)), dtype=bool)
    out[:, :, :5] = np.stack([j, s | j, ~(s | j), ~j, s | (t == i+2)])
    l, h = divmod(READER, H)
    if layer == l:
        out[:, h, 5:10] = np.stack([np.ones_like(s), s, j, s | j, ~(s | j)])
    out[:, :, 10] = at[:, None, :]
    return out


def checks(g, choice, base, y, single=None, byword=None):
    truth = (choice == g["controller"])
    donor = pair(g)[0]
    out = dict(pair_complement=checked(y[:, 1], y[donor, 2], "pair complement"),
               j_complement=checked(y[:, 0], y[donor, 3], "successor complement"))
    if truth.any():
        out["blind"] = checked(y[truth, 1], y[truth, 10], "correct selection")
    if single is not None:
        out["single"] = checked(y[:, 5], single[:, READER], "reader alone")
    if byword is not None:
        out["j"] = checked(y[:, 0], byword[:, g["positions"][g["controller"]]+1], "prior J")
    if y.shape != (len(base), len(ARMS)) or not np.isfinite(y).all():
        raise ValueError("two-word edits")
    return out
