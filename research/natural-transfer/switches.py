"""Descriptive readout after the primary comparisons. No new parameters or cutoffs."""
from common import MODELS, arrays, read
from proposals import EDIT, details
from route_defs import PAIR, choices, index
import numpy as np


def observed(c, donor, sign, edited):
    """Count correct-to-opposite switches in the original full denominator."""
    initial = c*sign > 0
    full = initial & (donor*sign < 0)
    moved = initial & (edited*sign < 0)
    return dict(switches=int(moved.sum()), shared_with_full=int((moved & full).sum()),
                only_here=int((moved & ~full).sum()), missed_full=int((~moved & full).sum()),
                opposite_to_correct=int(((c*sign < 0) & (edited*sign > 0)).sum()),
                same_choice_as_donor=int((np.sign(donor) == np.sign(edited)).sum()))


def evaluate():
    out = {}
    sweep = arrays("routes.npz")
    for tag in ("main", "twins", "challenge"):
        prefix = "" if tag == "main" else tag+"-"
        rows = index(tag) if tag != "challenge" else read("challenge-index.json")["rows"]
        p, measured = (arrays(prefix+k+".npz") for k in ("forecast", "measured"))
        routes = measured if tag == "challenge" else sweep
        ix, s = details(rows)
        valid = np.minimum.reduce([choices(rows, m, p)[:, 0] for m in MODELS]) >= 2
        label = np.array([("ud" if rows[i]["group"] in ("ewt", "gum") else rows[i]["group"])
                          if tag != "twins" else "twins" for i in ix])
        for group in sorted(set(label)):
            use = valid & (label == group)
            block = out[str(group)] = {}
            for m, head in (("pythia", "pythia"), ("gpt2", "gpt2_local")):
                c, donor, sign = p[m+"_c"][ix[use]], p[m+"_donor"][use], s[ix[use]]
                raw = routes[tag+"_"+m+"_sections"][use]
                edits = {"full": donor, "subject": raw[:, 2], "pair": raw[:, PAIR], "rest": raw[:, 4]}
                if tag != "challenge":
                    for k in ("whole", "sum", "projection"):
                        edits[k] = measured[head+"_edit"][use, EDIT.index(k)]
                else:
                    prep = p["challenge_"+m+"_prep"][use]
                    edits["preposition"] = raw[np.arange(len(raw)), PAIR+prep-1]
                block[m] = dict(n=len(c), initially_correct=int((c*sign > 0).sum()),
                                edits={k: observed(c, donor, sign, y) for k, y in edits.items()})
    return out


if __name__ == "__main__":
    from common import HERE, save
    results = evaluate()
    if (HERE/"switches.json").is_file():
        assert read("switches.json") == results
    else:
        save("switches.json", results)
    for group, block in results.items():
        for model, tab in block.items():
            print(group, model, tab["n"], {k: v["switches"] for k, v in tab["edits"].items()},
                  "shared pair", tab["edits"]["pair"]["shared_with_full"])
