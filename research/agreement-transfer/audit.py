"""Independent, rowwise reconstruction of the decision and export of family-level errors."""
import csv
from collections import defaultdict
import io
import math
from pathlib import Path
import statistics
import sys

import numpy as np

from stimuli import HERE, digest, load, save

SELECTORS = ("md2", "greedy", "top", "attention", "dla", "top_2", "old_three")
FORECASTS = ("product", "zero", "add_signals", "add_medians", "pair_median", "fraction", "dla",
             "constant_extra", "ridge")


def verify_files():
    for source in ("development", "discovery", "lock", "predictions", "edits", "numpy-check", "results"):
        doc = load(source+".json")
        meta = doc.get("run", doc)
        for f, sha in meta["files"].items():
            if digest(HERE/f) != sha:
                raise ValueError(f"{source} input changed: {f}")
        if "stimuli_sha256" in meta and digest(HERE/"stimuli.json") != meta["stimuli_sha256"]:
            raise ValueError("manifest")
    check = load("numpy-check.json")
    if not check["passes"] or check["total_D_edits_with_validation"] > 25000:
        raise ValueError("validation or budget")
    stimuli = load("stimuli.json")["groups"]
    for g in "LPR":
        if [(i["id"], i["s"], i["n"]) for i in stimuli[g]] != [
                (i["id"], i["s"], i["n"]) for i in stimuli["P"]]:
            raise ValueError("resampling order")
    lexicon = [v for g in "DP" for f in stimuli[g] for v in (f["s"], f["n"])]
    if len(set(lexicon)) != 192:
        raise ValueError("vocabulary leakage")
    for group in stimuli.values():
        for family in group:
            tok = family["tokens"]
            for i, t in enumerate(tok):
                if [j for j in range(len(t)) if t[j] != tok[i ^ 1][j]] != [1]:
                    raise ValueError("donor changes more than subject")


def close(a, b):
    if not math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-10):
        raise ValueError((a, b))


def calculate():
    verify_files()
    spec, raw, pred, results = [load(s+".json") for s in ("lock", "edits", "predictions", "results")]
    rows = []
    for g in "LPR":
        c = pred[g]["inputs"]["c"]
        arms = {name: raw[g]["+".join(spec["sets"][name])] for name in SELECTORS}
        all_pairs = [pair for pair in pred[g]["predictions"] if "+" in pair]
        if len(all_pairs) != 15:
            raise ValueError("panel")
        recovered = defaultdict(list)
        for j, family in enumerate(load("stimuli.json")["groups"][g]):
            data = defaultdict(list)
            for cell in range(4):
                i = 4*j+cell
                donor = i+1 if cell in (0, 2) else i-1
                for m, logits in arms.items():
                    data["donor_"+m].append(abs(logits[i]-c[donor]))
                    if cell in (0, 2):
                        f = c[i]-c[donor]
                        r = .5*(1+(logits[donor]-logits[i])/f) if f >= 1. else -math.inf
                        recovered[m].append(r)
                data["abs_added_md2"].append(abs(arms["md2"][i]-arms["top_2"][i]))
                for pair in all_pairs:
                    # Convert every prediction back to an absolute logit contrast.
                    expected = pred[g]["predictions"][pair]
                    a, b = pair.split("+")
                    sign = -1 if i % 2 == 0 else 1
                    extra = raw[g][pair][i]-raw[g][a][i]-raw[g][b][i]+c[i]
                    data["abs_interaction"].append(abs(extra))
                    pars = spec["params"]["cells"]
                    h = pred[g]["inputs"]["head"]
                    xa, xb = h[a]["x"][i], h[b]["x"][i]
                    product = pars[pair][cell]["g"]*xa*xb
                    independent = pars[a][cell]["b"]*xa+pars[b][cell]["b"]*xb+product
                    close(independent, expected["product"][i])
                    data["error_extra"].append(abs(extra-sign*product))
                    for m in FORECASTS:
                        err = abs((c[i]+sign*expected[m][i])-raw[g][pair][i])
                        data["forecast_"+m].append(err)
                        if cell in (1, 2) and m in ("product", "ridge"):
                            data["conflict_"+m].append(err)
            rows.append({"template": g, "id": family["id"], "subject": family["s"], "other": family["n"],
                         **{k: statistics.fmean(v) for k, v in data.items()}})
        for m, rec in recovered.items():
            published = results["selection"]["by_template"][g][m]
            close(statistics.median(rec), published["recovery"])
            close(sum(v >= .5 for v in rec), published["count"])
    for g, take in (("L", "L"), ("P", "P"), ("R", "R"), ("P+R", "PR")):
        selected = [r for r in rows if r["template"] in take]

        def mean(k):
            return statistics.fmean(r[k] for r in selected)

        sel = results["selection"]
        forecasts = results["prediction"][g]
        for m, v in sel["comparison"][g]["all"]["mae"].items():
            close(mean("donor_"+m), v)
        for m in FORECASTS:
            close(mean("forecast_"+m), forecasts["all"]["mae"][m])
        close(mean("abs_added_md2"), sel["third_head_impact"][g]["mean"])
        close(mean("abs_interaction"), forecasts["interaction"]["mae"]["zero"])
        close(mean("error_extra"), forecasts["interaction"]["mae"]["product"])
        for m in ("product", "ridge"):
            close(mean("conflict_"+m), forecasts["conflict"]["mae"][m])
    return rows


def sensitivity(rows):
    # Descriptive, after collection. Whole-family leave-one-out and pairwise savings.
    result = load("results.json")
    idx = np.random.default_rng(20261222).choice(60, size=(10000, 60), replace=True)

    def column(label):
        family_values = defaultdict(list)
        for row in rows:
            if row["template"] in "PR":
                family_values[row["id"]].append(row[label])
        if len(family_values) != 60 or any(len(v) != 2 for v in family_values.values()):
            raise ValueError("unbalanced")
        return np.array([statistics.mean(v) for v in family_values.values()])

    for key, focus, methods, published in [
            ("donor_", "md2", SELECTORS[1:5], result["selection"]["comparison"]["P+R"]["all"]),
            ("forecast_", "product", FORECASTS[1:], result["prediction"]["P+R"]["all"])]:
        losses = column(key+focus)
        boot = np.stack([column(key+m)[idx].mean(axis=1) for m in methods], axis=1)
        ci = np.quantile(boot.min(axis=1)-losses[idx].mean(axis=1), [.025, .975])
        for a, b in zip(ci, published["ci_saved"], strict=True):
            close(a, b)
    out = {}
    for focus, control in [("donor_md2", "donor_greedy"), ("donor_md2", "donor_top"),
                           ("forecast_product", "forecast_ridge"), ("forecast_product", "forecast_fraction"),
                           ("forecast_product", "forecast_add_signals")]:
        difference = column(focus)-column(control)
        leave_one_out = (difference.sum()-difference)/59
        out[focus+" minus "+control] = {
            "mean": float(difference.mean()), "ci": np.quantile(difference[idx].mean(axis=1), [.025, .975]).tolist(),
            "control_wins": int((difference > 0).sum()), "ties": int((difference == 0).sum()),
            "leave_one_family_out": [float(leave_one_out.min()), float(leave_one_out.max())]}
    return out


def export():
    rows = calculate()
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue(), sensitivity(rows)


if __name__ == "__main__":
    table, stats = export()
    if len(sys.argv) == 3:
        with Path(sys.argv[1]).open("x", encoding="utf-8", newline="") as f:
            f.write(table)
        save(sys.argv[2], stats)
    else:
        if table.encode() != (HERE/"families.csv").read_bytes() or stats != load("sensitivity.json"):
            raise ValueError("sensitivity or table changed")
        print("Input hashes, cohorts, 180 rows, headline metrics, intervals and sensitivity verified.")
