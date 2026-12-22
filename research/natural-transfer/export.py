"""Build text-free, spreadsheet-readable ledgers from the archived arrays."""
import csv
from io import StringIO

import numpy as np

from common import HERE, MODELS, arrays, read, settings
from inference import Bootstrap, interval, groups
from calibration import BASE, CONTROLS as HEAD_CONTROLS
from proposals import EDIT, LOCATORS, details
from route_defs import path, index, PAIR
from route_score import derive, CONTROLS as ALL_CONTROLS, POSITION


def datasets(tag):
    rows = index(tag) if tag != "challenge" else read("challenge-index.json")["rows"]
    stem = "" if tag == "main" else tag+"-"
    prior, raw = (arrays(stem+k+".npz") for k in ("forecast", "measured"))
    sweep = arrays("routes.npz") if tag != "challenge" else {**prior, **raw}
    return rows, prior, raw, sweep


def ledger():
    """Each source appears once. Index, role indices and token positions are zero-based."""
    for tag in ("main", "twins", "challenge"):
        rows, prior, raw, sweep = datasets(tag)
        ix, signs = details(rows)
        order = np.full(len(rows), -1)
        order[ix] = np.arange(len(ix))
        d = {m: derive(rows, tag, m, prior, sweep) for m in MODELS}
        for i, row in enumerate(rows):
            j = order[i]
            out = dict(dataset=tag, row=i, source=row["group"], prefix_id=row["prefix"], cluster=row["cluster"],
                       lemma=row["lemma"], number="sg" if signs[i] == 1 else "pl", nouns=len(row["labels"]),
                       subject=row["subject"], conflict=int(row["conflict"]), paired=int(row["paired"]))
            if j >= 0:
                out["two_or_more_partners"] = int(min(sweep[tag+"_"+m+"_choices"][j, 0] for m in MODELS) >= 2)
            for m in MODELS:
                c = prior[m+"_c"][i]
                out.update({m+"_length": row[m]["n"], m+"_subject_token": row[m]["ends"][row["subject"]],
                            m+"_c": c, m+"_correct": int(signs[i]*c > 0)})
                if tag != "challenge":
                    for name in settings(m):
                        p, pl = prior[name+"_strict"][i]
                        out.update({name+"_parser_token": int(p), name+"_parser_plural": int(pl)})
                        for role, value in zip(LOCATORS, prior[name+"_choices"][i], strict=True):
                            out[name+"_pick_"+role] = int(value)
                        if j >= 0:
                            for key, edited in zip(EDIT, raw[name+"_edit"][j], strict=True):
                                out[name+"_d_"+key] = signs[i]*(c-edited)
                if j >= 0:
                    full, _, effects, error, _ = d[m]
                    count, best, noun = sweep[tag+"_"+m+"_choices"][j]
                    out.update({m+"_F": full[j], m+"_partners": int(count), m+"_attention_offset": int(best)})
                    for k in ("subject", "successor", "pair", "rest", "without_j", "keys", "values",
                              "second", "last", "attention", "last_noun"):
                        if (k == "last_noun" and noun < 0) or (k == "second" and count < 2):
                            continue
                        out[m+"_all_"+k] = effects[k][j]
                    out[m+"_uniform_absolute_error"] = error["uniform"][j]
                    if tag == "challenge":
                        off = row["offset"][m]
                        value = raw["challenge_"+m+"_sections"][j, PAIR+off-1]
                        out[m+"_preposition_offset"] = off
                        out[m+"_all_preposition"] = signs[i]*(c-value)
            yield {k: (format(float(v), ".9g") if isinstance(v, (float, np.floating)) else v) for k, v in out.items()}


def contrast(group, model, method, controls, names, error, cluster, report):
    """Also express the predeclared paired contrasts in percent for a compact display."""
    sample = Bootstrap(cluster)
    y = np.column_stack([error[k] for k in (method, *names)])
    ref = y.mean(0)
    weights = sample.means(y)
    other = weights[:, 1:].min(1)
    best = int(ref[1:].argmin())
    ratio = 1-ref[0]/ref[best+1]
    lo, hi = interval(1-weights[:, 0]/other)
    ci = interval(other-weights[:, 0])
    assert names[best] == report["best"]
    np.testing.assert_allclose(ratio, report["improvement"], atol=1e-10)
    np.testing.assert_allclose(ci, report["advantage_ci"], atol=1e-10)
    return dict(sample=group, model=model, rule=method, controls=controls, n=len(y), clusters=sample.k,
                error=ref[0], strongest=names[best], strongest_error=ref[best+1],
                improvement_pct=100*ratio, low_pct=100*lo, high_pct=100*hi,
                difference_nats=ref[best+1]-ref[0], low_nats=ci[0], high_nats=ci[1],
                advantage_pass=int(report["passes"]))


def comparisons():
    main = read("results.json")["scores"]
    main["twins"] = read("sensitivity.json")["attested"]["causal"]
    routes = read("route-results.json")["scores"]
    challenge = read("challenge-results.json")["scores"]
    for tag in ("main", "twins", "challenge"):
        rows, prior, raw, sweep = datasets(tag)
        ix, sign = details(rows)
        cluster = np.array([rows[i]["cluster"] for i in ix])
        use = np.minimum.reduce([sweep[tag+"_"+m+"_choices"][:, 0] for m in MODELS]) >= 2
        if tag == "main":
            samples = {k: groups(rows)[k][ix] for k in ("ud", "wiki")}
        elif tag == "twins":
            samples = {"twins": np.ones(len(ix), bool)}
        else:
            samples = {g: np.array([r["group"] == g for r in rows]) for g in challenge}
        for g, mask in samples.items():
            for m, head in zip(MODELS, ("pythia", "gpt2_local"), strict=True):
                if tag != "challenge":
                    c = raw[head+"_edit"][mask]
                    e = np.abs(c-c[:, EDIT.index("whole"), None])
                    error = dict(zip(EDIT, e.T, strict=True))
                    result = main[g][head]["tests"]
                    for label, keys, report in (("basic", BASE, result["simple_only"]),
                                                ("all", HEAD_CONTROLS, result["sum"]["contest"])):
                        yield contrast(g, m, "sum", label, keys, error, cluster[mask], report)
                idx = mask & use
                _, _, _, err, _ = derive(rows, tag, m, prior, sweep)
                controls = ALL_CONTROLS
                if tag == "challenge":
                    result = challenge[g][m]
                    test = result["all_controls"]
                    if g == "participle":
                        controls = (*controls, "preposition")
                        key = "challenge_"+m
                        scores = raw[key+"_sections"][np.arange(len(rows)), PAIR+prior[key+"_prep"]-1]
                        err["preposition"] = np.abs(scores-prior[m+"_donor"])
                else:
                    result = routes[g]["two"][m]
                    test = result["controls"]
                error = {k: v[idx] for k, v in err.items()}
                for label, keys, report in (("basic", POSITION, result["position"]), ("all", controls, test)):
                    yield contrast(g, m, "pair", label, keys, error, cluster[idx], report)


def emit(filename, cases):
    data = list(cases)
    columns = list(dict.fromkeys(k for row in data for k in row))
    f = StringIO()
    writer = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(data)
    path = HERE/filename
    binary = f.getvalue().encode("utf-8")
    if path.exists():
        if path.read_bytes() != binary:
            raise ValueError(filename+" differs from reconstruction")
    else:
        with path.open("xb") as target:
            target.write(binary)
    print(filename, len(data), "rows", len(columns), "columns")


if __name__ == "__main__":
    emit("observations.csv", ledger())
    emit("comparisons.csv", comparisons())
