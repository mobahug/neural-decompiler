"""Array-only candidate selection from scores and observed surface signs."""
import numpy as np

from shortlist import short

STRATEGIES = ("reader", "combined", "strongest", "all", "all_symmetric", "gradient_three", "gradient")
SAMPLES = ("difficult", "stress", "have", "include")


def choose(d):
    valid, prior = d["valid"].astype(bool), d["prior"]
    if not valid.any(1).all():
        raise ValueError("empty candidate set")
    top = short(valid, prior)
    derivative = short(valid, d["sensitivity"])
    sign = d["sign"]
    impact = sign*(d["c"][:, None]-d["forward"])
    both = sign*(d["reverse"]-d["forward"])/2
    def select(x):
        return np.where(valid, x, -np.inf).argmax(1)
    def refine(options, score):
        winner = np.take_along_axis(score, options, axis=1).argmax(1)
        return options[np.arange(len(winner)), winner]
    selection = (top[:, 0], refine(top, prior+impact), refine(top, impact), select(impact), select(both),
                 refine(derivative, impact), derivative[:, 0])
    positions = np.column_stack(selection)
    return dict(top=top, position=positions, edited=np.take_along_axis(d["forward"], positions, axis=1))
