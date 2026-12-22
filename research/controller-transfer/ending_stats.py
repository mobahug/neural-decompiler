"""Paired ending comparison, using the same triples at both lengths."""
import numpy as np

from evaluate import BOOT, ci
from records import numbers, task

GROUPS = ("C1", "C2", "X1", "X2", "F1", "F2")
PANELS = {"clauses": GROUPS[:4], "clauses_first": ("C1", "X1"), "clauses_middle": ("C2", "X2"),
          "fronted": GROUPS[4:]}
IX = (np.arange(36)[:, None]*24+np.arange(8)).ravel()
ARMS = ("noun", "values", "output")


def effects(c, interventions, j):
    sign = numbers(len(c), 3)[:, j]
    y = (c[:, None]-interventions)*sign[:, None]
    full = (c-c[np.arange(len(c)) ^ (1 << j)])*sign
    return np.column_stack([full, y]).reshape(36, 8, -1).mean(1)


def paired(a):
    return {"mean": float(a.mean()), "ci": ci(BOOT @ a)}


def summarize(order, raw, channels, end):
    long, short = [], []
    for g in order:
        j = int(g[1])-1
        with_adverb = np.column_stack([raw[g+"_patched"][IX, j], channels[g], end[g+"_additional"]])
        long.append(effects(raw[g+"_c"][IX], with_adverb, j))
        short.append(effects(end[g+"_c"], end[g+"_shortened"], j))
    w, s = np.mean(long, 0), np.mean(short, 0)
    ans = {"n": len(order)*len(IX), "long_gap": float(w[:, 0].mean()), "short_gap": float(s[:, 0].mean())}
    for t, method in enumerate(ARMS, 1):
        if np.any(BOOT @ w[:, 0] == 0) or np.any(BOOT @ s[:, 0] == 0):
            raise ValueError("undefined recovery")
        boot = (BOOT @ s[:, t])/(BOOT @ s[:, 0])-(BOOT @ w[:, t])/(BOOT @ w[:, 0])
        a = float(w[:, t].mean()/w[:, 0].mean())
        b = float(s[:, t].mean()/s[:, 0].mean())
        ans[method] = {"long": a, "short": b, "difference": b-a, "ci": ci(boot),
                       "long_nats": float(w[:, t].mean()), "short_nats": float(s[:, t].mean())}
    _, noun, all_v, _, earlier, last = w.T
    other = .5*(earlier-noun+all_v-last)
    final = .5*(last-noun+all_v-earlier)
    np.testing.assert_allclose(other+final, all_v-noun, atol=1e-10)
    ans["long_breakdown"] = {"other_earlier": paired(other), "final": paired(final),
                             "earlier_minus_final": paired(other-final),
                             "interaction": paired(all_v-earlier-last+noun),
                             "extra": paired(all_v-noun)}
    return ans


def compare(raw, channels, end):
    gates = {g: task(g, end[g+"_c"]) for g in GROUPS}
    panels = {k: summarize(v, raw, channels, end) for k, v in PANELS.items()}
    clause = panels["clauses"]
    rem = clause["output"]
    tests = {"magnitude": rem["difference"] >= .10, "lower_bound": rem["ci"][0] > 0,
             "behavior": all(gates[g]["pass"] for g in GROUPS[:4]),
             "both": min(panels[k]["output"]["difference"] for k in ("clauses_first", "clauses_middle")) > 0}
    more = clause["long_breakdown"]["earlier_minus_final"]["ci"][0] > 0
    return {"gates": gates, "panels": panels, "decision": {"removal": all(tests.values()), "checks": tests,
                                                           "earlier_larger": more},
            "patterns": {g: summarize((g,), raw, channels, end) for g in GROUPS}}
