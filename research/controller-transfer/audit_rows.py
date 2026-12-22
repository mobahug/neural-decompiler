"""An independent row calculation, family-level exports and checks of frozen decisions."""
import csv
import io
import math
import sys
from pathlib import Path

import numpy as np

from protocol import CLAUSE, FRONT, HERE, SHIFT, TEST, TRAIN, digest, read, save
from records import arrays, manifest, validate
from rule import CAUSAL, LARGE, PLAIN, ROLE

PANELS = {"primary": CLAUSE+SHIFT, "marked": CLAUSE, "changed": SHIFT, "fronted": FRONT}


def near(a, b):
    if not math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-10):
        raise ValueError(f"{a} differs from {b}")


def reconstruct(g, family, normal, causal, role, original, edited):
    """Loop over rotation and bit mask. Convert predicted edits to absolute c."""
    target = int(g[1])-1
    flags = np.ones(24, dtype=bool)
    by_method = np.zeros(len(ROLE))
    plain = np.zeros(len(PLAIN))
    patch = np.zeros(len(CAUSAL))
    ctr = np.zeros(len(CAUSAL))
    matched, hard, model_hard = 0, 0, 0
    shift, full = 0., 0.
    directed = np.zeros(3)
    for r in range(24):
        i = family*24+r
        form = [1 if not r & (1 << j) else -1 for j in range(3)]
        other = [j for j in range(3) if j != target]
        ok = role[i, target] > np.maximum(*role[i, other])
        by_method += ok
        flags[r] = ok[-1]
        if len(set(form)) > 1:
            same = original[i]*normal[i, -1] > 0
            matched += same
            if form[other[0]] == form[other[1]]:
                hard += same
                model_hard += original[i]*form[target] > 0
        plain += np.abs(normal[i]-original[i])
        for j in range(3):
            abs_error = np.abs(edited[i, j]-(causal[i, j]+original[i]))
            patch += abs_error
            oriented = form[j]*(original[i]-edited[i, j])
            directed[j] += oriented
            if j == target:
                ctr += abs_error
                shift += oriented
                full += form[j]*(original[i]-original[i ^ (1 << j)])
    row = {"code": g, "id": family+1, "choice": by_method[-1]/24, "mixed_match": matched/18,
           "hard_match": hard/6, "model_hard": model_hard/6, "full": full/24,
           "source_shift": shift/24, **{f"shift_{j+1}": directed[j]/24 for j in range(3)}}
    for prefix, vals, methods in (("role", by_method/24, ROLE), ("plain", plain/24, PLAIN),
                                  ("joint", patch/72, CAUSAL), ("controller", ctr/24, CAUSAL)):
        row.update({prefix+"_"+m: val for m, val in zip(methods, vals, strict=True)})
    return row, flags


def family_rows(raw, pred):
    groups, rows, flags = read("manifest.json"), [], {}
    for g in TEST:
        flags[g] = []
        for f, names in enumerate(groups["held_out"]):
            line, indicator = reconstruct(g, f, pred[g+"_plain"], pred[g+"_edit"], pred[g+"_choice"],
                                          raw[g+"_c"], raw[g+"_patched"])
            rows.append({"triple": " ".join(names), **line})
            flags[g].append(indicator)
    return rows, flags


def confirm(rows, flags, report):
    draws = np.random.default_rng(20261223).choice(36, size=(10000, 36), replace=True)
    after = {}
    for panel, codes in PANELS.items():
        published = report["panels"][panel]
        use = [r for r in rows if r["code"] in codes]

        def per_triple(field):
            return np.array([r[field] for r in use]).reshape(len(codes), 36).mean(0)

        aligned = np.array([flags[g] for g in codes]).reshape(-1, 3, 36, 24).all(1)
        near(aligned.mean(), published["all_three"]["rule"])
        for m in ROLE:
            near(per_triple("role_"+m).mean(), published["choice"][m])
        near(per_triple("mixed_match").mean(), published["mixed_sign"]["rule"])
        near(per_triple("hard_match").mean(), published["hard_sign"]["rule"])
        for j in (1, 2, 3):
            block = [r for r in use if int(r["code"][1]) == j]
            part = published["slots"][str(j)]
            den = sum(r["full"] for r in block)
            near(sum(r["source_shift"] for r in block)/den, part["fraction"])
            for i in range(3):
                near(np.mean([r[f"shift_{i+1}"] for r in block]), part["directed_by_source"][i])
        after[panel] = {}
        for variant, prefix, names in [("plain", "plain", PLAIN), ("edit", "joint", CAUSAL)]:
            v = published[variant]
            grouped = {m: per_triple(prefix+"_"+m) for m in names}
            for m, data in grouped.items():
                near(data.mean(), v["all"]["mae"][m])
                if variant == "edit":
                    near(per_triple("controller_"+m).mean(), v["controller"]["mae"][m])
            for scope in ("simple", "all_methods"):
                eligible = [m for m in names if m != "rule" and (scope == "all_methods" or m not in LARGE)]
                best = min(eligible, key=lambda m: (grouped[m].mean(), m))
                saved = grouped[best]-grouped["rule"]
                ci = np.percentile(np.stack([(grouped[m]-grouped["rule"])[draws].mean(1)
                                              for m in eligible]).min(0), [2.5, 97.5])
                frozen = v["all"][scope]
                near(saved.mean(), frozen["savings"])
                for got, want in zip(ci, frozen["ci"], strict=True):
                    near(got, want)
                # Additional descriptive leave-one-triple-out check, reselecting the control.
                loo = np.stack([(d.sum()-d)/35-grouped["rule"].sum()/35+grouped["rule"]/35
                                for m, d in grouped.items() if m in eligible]).min(0)
                after[panel][variant+"_"+scope] = {"best": best, "rule_better": int((saved > 0).sum()),
                                                  "min_leave_one_out_savings": float(loo.min()),
                                                  "max_leave_one_out_savings": float(loo.max())}
    return after


def role_detail(flags, rows):
    """Descriptive differences. Reselect the best simple noun selector inside each resample."""
    draws = np.random.default_rng(20261223).integers(36, size=(10000, 36))
    summary = {}
    for panel, codes in PANELS.items():
        data = np.array([[r["role_"+m] for m in ROLE] for r in rows if r["code"] in codes])
        data = data.reshape(len(codes), 36, len(ROLE)).mean(0)
        dif = data[:, -1:] - data[:, :-1]
        boot = dif[draws].mean(1).min(1)
        tot = np.asarray([flags[g] for g in codes])
        summary[panel] = {"correct": int(tot.sum()), "n": tot.size, "difference": float(dif.mean(0).min()),
                          "ci_best_reselected": np.quantile(boot, [.025, .975]).tolist(),
                          "matched_sets_correct": int(tot.reshape(-1, 3, 36, 24).all(1).sum()),
                          "matched_sets": tot.size//3}
    return summary


def export():
    r = read("results.json")
    validate(r["run"])
    if digest(HERE/"outcomes.npz") != r["outcomes_sha256"]:
        raise ValueError("outcome hash")
    raw, pred = arrays("outcomes.npz"), arrays("predictions.npz")
    rows, flags = family_rows(raw, pred)
    details = {"sensitivity": confirm(rows, flags, r), "roles": role_detail(flags, rows)}
    stream = io.StringIO(newline="")
    out = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    out.writeheader()
    out.writerows(rows)
    return stream.getvalue(), details


if __name__ == "__main__":
    table, details = export()
    if len(sys.argv) == 3:
        with Path(sys.argv[1]).open("x", encoding="utf-8", newline="") as f:
            f.write(table)
        save(sys.argv[2], details)
    else:
        if table.encode() != (HERE/"families.csv").read_bytes() or details != read("audit.json"):
            raise ValueError("export mismatch")
        print("Verified 324 family-pattern rows, control reselection, four panels and sensitivity.")
