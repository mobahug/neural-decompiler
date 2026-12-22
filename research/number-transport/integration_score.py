"""Descriptive audit only. All data have already been exposed in earlier tests."""
import numpy as np

from contracts import TEST, checked, finish, load_npz, pair, start, validate
from integrate import ARMS, all_frames
from matched import MATCH
from solo_inputs import SOLO


def audit():
    validate("integrated.json")
    out = load_npz("integrated.npz")
    slots = all_frames()
    result = {}
    for study, names, filename in (("primary", TEST, "window-edits"), ("matched", MATCH, "matched-edits"),
                                   ("single", SOLO, "solo-measure")):
        raw = load_npz(filename+".npz")
        rows, errors = [], {}
        for g in names:
            frame = slots[g]
            j = frame["controller"]
            c, y = out[g+"_c"], out[g+"_y"]
            index, plural = out[g+"_selection"].T
            donor, s = pair(frame)
            valid = index >= 0
            role = index == frame["positions"][j]
            number = valid & (plural == (s < 0))
            pref = valid & (plural == (c < 0))
            if g in TEST:
                target = raw[g][:, 5]
            elif g in MATCH:
                target = raw[g][:, j, 0]
            else:
                target = raw[g][:, 0]
                agree = role & number
                if agree.any():
                    errors[g] = checked(y[agree, :3], raw[g][agree][:, [4, 2, 1]], "supplied subject")
            a = s*(c-target)
            rows.append(np.column_stack([valid, role, number, pref, a, np.abs(a), s*(c-c[donor]),
                                         s[:, None]*(c[:, None]-y), np.abs(y-target[:, None])]))
        d = np.concatenate(rows)
        n = len(d)
        vals = dict(n=n, invalid=int(n-d[:, 0].sum()), role_hits=int(d[:, 1].sum()),
                    number_hits=int(d[:, 2].sum()), model_hits=int(d[:, 3].sum()),
                    role=float(d[:, 1].mean()), number=float(d[:, 2].mean()),
                    sign=float(d[:, 3].mean()), target=float(d[:, 4].mean()),
                    full=float(d[:, 6].mean()), head_share=float(d[:, 4].mean()/d[:, 6].mean()),
                    replay=errors, arms={})
        for i, key in enumerate(ARMS):
            ef, err = d[:, 7+i], d[:, 7+len(ARMS)+i]
            vals["arms"][key] = dict(mean=float(ef.mean()), share=float(ef.mean()/d[:, 4].mean()),
                                     mae=float(err.mean()), relative_mae=float(err.mean()/d[:, 5].mean()))
        result[study] = vals
    return result


if __name__ == "__main__":
    info, t = start(["integration-results.json"], ["integrated.json", "integration_score.py",
                                                   "window-edits.npz", "matched-edits.npz", "solo-measure.npz"])
    estimates = audit()
    finish(info, t, "integration-results.json", [], estimates=estimates)
    for k, v in estimates.items():
        print(k, v["n"], v["invalid"], v["role_hits"], v["model_hits"],
              v["arms"]["sum"], [round(w["mae"], 4) for w in v["arms"].values()])
