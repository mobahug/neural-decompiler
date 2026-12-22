"""Prediction-only score comparisons, fit separately to each reference."""
import numpy as np

DIRECT = ("constant", "regression", "derivative", "reflect")
TARGETS = ("pair", "full")


def variables(c, sign, gap, derivative):
    margin = sign*c
    return (np.ones((len(c), 1)), np.column_stack([np.ones(len(c)), margin, np.log(gap)]),
            derivative[:, None], margin[:, None])


def fit(c, sign, gap, derivative, effects):
    out = {}
    xs = variables(c, sign, gap, derivative)
    for j, name in enumerate(DIRECT):
        out[name] = (np.array([[2., 2.]]) if name == "reflect" else
                     np.linalg.lstsq(xs[j], effects, rcond=None)[0])
    return out


def predict(c, sign, gap, derivative, weights):
    x = variables(c, sign, gap, derivative)
    return np.stack([a@weights[k] for a, k in zip(x, DIRECT, strict=True)], 2)
