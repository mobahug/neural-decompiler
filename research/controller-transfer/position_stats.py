"""Descriptive shares in the same long sentences. p is the preceding noun."""
import numpy as np

from ending_stats import GROUPS, IX, PANELS, effects, paired
from evaluate import BOOT, ci


def compare(raw, original, new):
    def group(codes):
        items = []
        for g in codes:
            j = int(g[1])-1
            targets = np.column_stack([original[g][:, 1], new[g]])
            items.append(effects(raw[g+"_c"][IX], targets, j))
        full, last, prev, both = np.mean(items, axis=0).T

        def recovery(y):
            return {"mean": float(y.mean()), "fraction": float(y.mean()/full.mean()),
                    "ci": ci((BOOT @ y)/(BOOT @ full))}

        return {"rows": len(codes)*len(IX), "full": float(full.mean()),
                "last": recovery(last), "previous": recovery(prev), "both": recovery(both),
                "gain": recovery(both-last), "interaction": paired(both-last-prev)}

    panels = {k: group(v) for k, v in PANELS.items()}
    a = panels["clauses"]
    tests = {"previous_quarter": a["previous"]["fraction"] >= .25,
             "increment": a["gain"]["fraction"] >= .10, "lower": a["gain"]["ci"][0] > 0,
             "both_slots": min(panels[x]["gain"]["fraction"] for x in
                               ("clauses_first", "clauses_middle")) > 0}
    return {"panels": panels, "patterns": {g: group([g]) for g in GROUPS}, "tests": tests,
            "carried": all(tests.values()), "restored": a["both"]["fraction"] >= .75}
