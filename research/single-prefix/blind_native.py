"""Cross-check the blind, assisted and real-change interventions in Transformers."""
import time

import numpy as np
import transformers

from edge_native import Directed, load_net, sample
from study import HF, MODELS, WORK, arrays, check, finish, load, rows, sha, start, verify

FILES = [*HF, "blind-plan.md", "blind-data.json", "blind-index.json", "edge_native.py", "blind_native.py",
         *(k+e for k in ("lock", "ranked", "blind-predictions", "blind-judge") for e in (".json", ".npz"))]


def fetch(kind):
    path = WORK/("blind-"+kind+".json")
    if sha(path) != load("blind-data.json")["private"][kind]:
        raise ValueError(kind)
    return load(path)


def run(m, index, inputs, pos, opposite, blind, judged, t):
    ix = sample(index)
    chosen = blind[m+"_choices"][:, 0]
    misses = np.flatnonzero(chosen != pos)
    ix = np.union1d(ix, misses[:2])
    net, weight = load_net(m)
    solver = Directed(m, net, weight, arrays("ranked.npz")[m+"_gates"])
    base, guessed, actual = [], [], []
    try:
        for i in ix:
            number = index[i]["labels"][index[i]["subject"]]
            first, edits = solver.run(inputs[i], pos[i], number, opposite[i])
            base.append(first)
            actual.append(edits)
            if chosen[i] != pos[i]:
                j = int(chosen[i])
                pl = int(blind[m+"_sign"][i, j] < 0)
                # The unused alternative row receives the unmodified token.
                _, edits = solver.run(inputs[i], j, pl, inputs[i][j])
            guessed.append(edits[0])
            print(m, "full sequences", i, round(time.monotonic()-t, 1))
    finally:
        for h in solver.handles:
            h.remove()
    base, guessed, actual = map(np.stack, (base, guessed, actual))
    checks = dict(ordinary=check(base[:, 0], judged[m+"_c"][ix], "ordinary"),
                  donor=check(base[:, 1], judged[m+"_donor"][ix], "donor"),
                  guessed=check(guessed, blind[m+"_gated"][ix], "blind"),
                  given=check(actual[:, 0], judged[m+"_assisted"][ix], "assisted"),
                  causal=check(actual[:, 1], judged[m+"_causal"][ix], "causal"))
    return {m+"_indices": ix, m+"_base": base, m+"_guessed": guessed, m+"_actual": actual}, checks


if __name__ == "__main__":
    info, t = start("blind-native", FILES)
    for k in ("lock", "ranked", "blind-predictions", "blind-judge"):
        verify(k)
    inputs, pos, opposite = (fetch(k) for k in ("recipient", "address", "scoring"))
    index = rows("blind-index")
    blind, judged = arrays("blind-predictions.npz"), arrays("blind-judge.npz")
    data, checks = {}, {}
    for m in MODELS:
        vals, checks[m] = run(m, index, inputs[m], pos[m], opposite[m], blind, judged, t)
        data.update(vals)
        print(m, checks[m])
    finish("blind-native", info, t, data, checks=checks, transformers=transformers.__version__)
