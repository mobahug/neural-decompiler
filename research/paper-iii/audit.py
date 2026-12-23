"""Verify the paper's main numbers directly from the public, rounded CSV.

No model, raw sentences, study scoring modules or online resources are needed.
Use a full Git checkout for --history. Python 3.12 and NumPy 2.3.5 were used.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess

import numpy as np


HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "single-prefix"
CLAIM = HERE.parent / "claims" / "C005-subject-to-successor-number-transfer.md"
MODELS = ("pythia", "gpt2")
LABEL = {"pythia": "Pythia", "gpt2": "GPT-2"}
EVIDENCE = "44bfe59c961729afb6bda275c98f709cc16df5df"
BUDGETS = (1, 4, 8, 16, 32, 64)


def read(name):
    return json.loads((DATA / (name + ".json")).read_text(encoding="utf-8"))


def table(name):
    with (DATA / (name + ".csv")).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def close(a, b):
    # Public ledger contains 12 significant digits. Some intervals are
    # calculated from the native float32 measurements before export.
    np.testing.assert_allclose(a, b, atol=2e-6, rtol=2e-6)


def samples():
    development = [x for part in ("fit", "tune") for x in read(part + "-index")["rows"]]
    groups = {k: read(k + "-index")["rows"] for k in ("test", "reserve", "verbs", "difficult", "blind")}
    before = groups["test"] + groups["reserve"] + groups["verbs"] + groups["difficult"]
    trial = groups["blind"]
    assert [len(g) for g in groups.values()] == [1894, 353, 512, 407, 320]
    assert len({x["prefix"] for x in before + trial}) == len(before + trial) == 3486
    assert len(development) == 1466 and len({x["lemma"] for x in development}) == 370
    assert not {x["lemma"] for x in development} & {x["lemma"] for x in trial + before}
    old = {x["lemma"] for x in before}
    assert all(x["new_stem"] == (x["lemma"] not in old) for x in trial)
    assert len({x["lemma"] for x in trial}) == len({x["cluster"] for x in trial}) == 320
    assert sum(x["new_stem"] for x in trial) == 60
    assert sum(x["labels"][x["subject"]] for x in trial) == 160
    assert all(not x["after_the"] for x in trial)
    assert sum(len(x["labels"]) > 1 for x in trial) == 248
    assert sum(bool(x["subject"] or not x["immediate_preposition"]) for x in trial) == 147
    return trial


def interval(x):
    return np.percentile(x, [2.5, 97.5], axis=0)


def resampling(trial):
    # Independently draw complete stems as row indices in sorted cluster order.
    # This particular test has one context per stem. Do not reuse this shortcut
    # for samples that have repeated stems or document-level clustering.
    order = np.argsort([x["cluster"] for x in trial])
    rng = np.random.default_rng(20261224)
    return order[rng.integers(len(trial), size=(10000, len(trial)))]


def compare(draw, sign, score, candidate, controls):
    """Reselect the lowest-error comparator per draw and per number."""
    alternatives = np.column_stack(list(controls.values()))
    best = alternatives.mean(0).min()
    assert list(controls)[int(alternatives.mean(0).argmin())] == score["best"]
    close([candidate.mean(), best, 1-candidate.mean()/best],
          [score["candidate"], score["loss"], score["reduction"]])
    sampled = np.vstack([v[draw].mean(1) for v in controls.values()]).min(0)
    forecast = candidate[draw].mean(1)
    close(interval(sampled-forecast), score["ci"])
    close(interval(1-forecast/sampled), score["reduction_ci"])
    per_number = []
    for label, direction in (("singular", 1), ("plural", -1)):
        mask = sign == direction
        gain = alternatives[mask].mean(0).min() - candidate[mask].mean()
        close(gain, score["by_number"][label]["gain"])
        per_number.append(gain)
    qualifies = 1-candidate.mean()/best >= .10 and min(per_number) > 0 and interval(sampled-forecast)[0] > 0
    assert bool(qualifies) == score["passed"]
    return bool(qualifies)


def check_model(model, trial, rows, draw):
    record = read("blind-score")["results"][model]
    assert len(rows) == 320 and [r["prefix"] for r in rows] == [x["prefix"] for x in trial]
    assert [int(r["row"]) for r in rows] == list(range(320))

    def col(k):
        return np.array([float(r[k]) for r in rows])

    # The CSV already orients each effect using the true subject. Only c is
    # a raw contrast. The CSV's subject column is the subject-only effect.
    sign = np.array([1 if r["number"] == "singular" else -1 for r in rows])
    assert np.array_equal(sign, [1-2*x["labels"][x["subject"]] for x in trial])
    pos = np.array([x[model]["pos"] for x in trial])
    for key, values in record["locations"].items():
        ok = col("pick_" + key) == pos
        assert ok.sum() == values["count"]
        close(interval(ok[draw].mean(1)), values["ci"])
    hit = col("pick_all") == pos
    assert hit.mean() >= .90
    y = col("successor")
    size = abs(y).mean()
    mean_draw = y[draw].mean(1)
    abs_draw = abs(y)[draw].mean(1)
    assert y.mean() > .5
    for mode in ("blind", "actual", "assisted"):
        path = record["successor"][mode]
        close([y.mean(), size], [path["target"], path["absolute"]])
        close(interval(mean_draw), path["target_ci"])
        prefix = mode + "_J_"
        keep, remove = col(prefix+"keep_16"), col(prefix+"remove_16")
        loss = abs(keep-y)
        a, b = path["methods"]["keep_16"], path["methods"]["remove_16"]
        retention = keep.mean()/y.mean()
        remaining = abs(remove).mean()/size
        close([retention, loss.mean()/size, remaining], [a["recovery"], a["relative"], b["remaining"]])
        close(interval(keep[draw].mean(1)/mean_draw), a["recovery_ci"])
        close(interval(loss[draw].mean(1)/abs_draw), a["relative_ci"])
        close(interval(abs(remove)[draw].mean(1)/abs_draw), b["remaining_ci"])
        assert .80 <= retention <= 1.20 and loss.mean()/size <= .35 and remaining <= .35
        for label, direction in (("singular", 1), ("plural", -1)):
            mask = sign == direction
            fraction = loss[mask].mean()/abs(y[mask]).mean()
            close(fraction, a["by_number"][label]["relative"])
            assert fraction <= .50
        assert path["circuit"] and path["sufficiency"] and path["necessity"]
        for name, result in path["methods"].items():
            err = abs(col(prefix+name)-y).mean()
            close([err, err/size], [result["mae"], result["relative"]])
        controls = {k: abs(col(prefix+k)-y) for k in ("attention", "value_norm", "first_layer", "last_layer")}
        controls["random"] = np.mean([abs(col(prefix+"random_"+str(i))-y) for i in range(8)], axis=0)
        close(controls["random"].mean(), path["random_mae"])
        if mode in ("blind", "actual"):
            win = compare(draw, sign, path["advantage"], loss, controls)
            assert win == (model == "gpt2")
        if mode == "blind":
            assert compare(draw, sign, record["static"]["advantage"], loss, {"static": abs(col("static_j")-y)})

    budgets = [r for r in table("blind-budgets") if r["model"] == model]
    assert len(budgets) == 24
    for row in budgets:
        key = row["mode"]+"_J_"+row["intervention"]+"_"+row["connections"]
        scale = abs(col(key))
        close([scale.mean()/size, *interval(scale[draw].mean(1)/abs_draw)],
              [float(row[k]) for k in ("share", "lower", "upper")])

    pair = {k: abs(col("pair")-col(k)) for k in ("frozen", "frozen_kv", "whole_p")}
    live = abs(col("pair")-col("pair_all"))
    assert compare(draw, sign, record["pair"]["advantage"], live, pair) == (model == "gpt2")
    whole = abs(col("full")-col("full_all"))
    resp = abs(col("full")-col("pair_all"))
    assert compare(draw, sign, record["full"]["vs_live"], whole, {"live": resp})
    for target, methods in (("pair", dict(pair, live=live)),
                            ("full", dict(whole=whole, live=resp, own=abs(col("full")-col("full_unrestricted"))))):
        for k, errors in methods.items():
            close(errors.mean(), record[target]["methods"][k]["mae"])
    assert record["passed"]

    # Descriptive checks added at write-up. These cannot change the planned decisions.
    new = col("new_stem") == 1
    assert new.sum() == 60 and (sign[new] == 1).sum() == 51
    extra = {}
    for key in ("successor", "pair", "full"):
        effect = col(key)
        flip = col("c")*(col("c")-sign*effect) < 0
        extra[key] = (float(effect.mean()), int(flip.sum()))
    for label, mask in (("new", new), ("prior", ~new)):
        loss = abs(col("blind_J_keep_16")-y)
        extra[label] = (int(hit[mask].sum()), float(loss[mask].mean()/abs(y[mask]).mean()))
    extra["same_position"] = int((col("pick_all") == col("pick_unrestricted")).sum())
    return extra


def check_history():
    """Trace protocols and the order in which the public evidence was committed."""
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=HERE).strip().decode()

    git("merge-base", "--is-ancestor", EVIDENCE, "HEAD")
    for chain in (
        "47880e7 fa9c212 abd0fb0 4e1a85e 0d7b1b1 7e31beb",
        "895b7a3 552b6f6 c9156a0 2d7b15c 1472f26 4ef4479",
        "51fdf1b 32bd787 cff2217 3be3f30 aeab03e 25834ad 2bfa508 ff5567f 9b988bd 44bfe59",
    ):
        commits = chain.split()
        for a, b in zip(commits, commits[1:]):
            git("merge-base", "--is-ancestor", a, b)

    for stem, revision in (("route-plan.md", "47880e7"), ("verbs-plan.md", "895b7a3"),
                           ("blind-plan.md", "51fdf1b"), ("blind-index.json", "32bd787"),
                           ("blind-predictions.npz", "3be3f30"), ("blind-judge.npz", "aeab03e"),
                           ("blind-score.json", "25834ad"), ("blind-native.json", "2bfa508")):
        path = "research/single-prefix/" + stem
        blob = git("rev-parse", revision + ":" + path)
        assert blob == git("hash-object", "--no-filters", str(DATA / stem)), stem
        assert git("log", "--diff-filter=A", "--format=%H", EVIDENCE, "--", ":/" + path).startswith(revision)
    # The preceding data snapshot also fixes the earlier studies cited in the paper.
    assert not git("diff", "--name-only", EVIDENCE, "--", *[
        "../" + part for part in ("single-prefix", "natural-transfer", "number-transport",
                                  "controller-transfer", "position-followup", "agreement-transfer")])


def verify():
    index = samples()
    ledger = table("blind")
    assert len(ledger) == 640
    results = read("blind-score")
    assert results["replicates"] == 10000 and results["seed"] == 20261224 and results["results"]["joint"]
    for name in ("blind-predictions", "blind-judge", "blind-native"):
        assert hashlib.sha256((DATA / (name+".npz")).read_bytes()).hexdigest() == read(name)["run"]["artifact"]
    draw = resampling(index)
    derived = {}
    for model in MODELS:
        derived[model] = check_model(model, index, [x for x in ledger if x["model"] == model], draw)
        for arm in ("predicted", "actual"):
            assert read("sparse")["results"][model][arm]["successor"]["circuit"]
            for verb in ("have", "include"):
                assert read("verbs-score")["results"][verb][model][arm]["circuit"]
        for file in ("blind-native", "blind-judge"):
            assert max(read(file)["checks"][model].values()) < .005
    assert sum(read(k+"receipt")["entries"] for k in ("replay-", "extra-", "blind-")) == 15270256
    return derived


def report_tables(text):
    blocks = [b for b in text.split("\n\n") if b.startswith("|")]
    parsed = {}
    for i, block in enumerate(blocks, 1):
        header, alignment, *body = block.strip().splitlines()
        assert header.count("|") == alignment.count("|")
        assert all(r.count("|") == header.count("|") for r in body)
        parsed[i] = [[s.strip() for s in r.strip("|").split("|")] for r in body]
    return parsed


def as_interval(record, key):
    value = record[key]
    lo, hi = record[key+"_ci"]
    return f"{100*value:.1f} [{100*lo:.1f}, {100*hi:.1f}]"


def manuscript(derived):
    paper = (HERE / "paper.md").read_text(encoding="utf-8")
    claim = CLAIM.read_text(encoding="utf-8")
    guide = (HERE / "README.md").read_text(encoding="utf-8")
    t = report_tables(paper)
    assert len(t) == 10
    assert [int(r[1]) for r in t[1]] == [960, 771, 163, 353, 512, 407, 320]
    assert [r[0] for r in t[2]] == ["Successor", "Pair", "Whole"]
    assert t[3] == [
        ["Signed retention", "mean(f) / mean(y)", "80% to 120%"],
        ["Relative MAE", "mean(abs(f - y)) / mean(abs(y))", "At most 35% overall and 50% per number"],
        ["Remaining effect", "mean(abs(d)) / mean(abs(y))", "At most 35%"],
    ]
    assert [r[1:] for r in t[9]] == [
        ["47880e7", "4e1a85e", "0d7b1b1", "7e31beb"],
        ["895b7a3", "2d7b15c", "1472f26", "4ef4479"],
        ["51fdf1b", "3be3f30", "aeab03e", "25834ad"],
    ]
    example = json.loads((HERE / "example.json").read_text(encoding="utf-8"))
    assert example["evidence_commit"] == EVIDENCE and example["prefix"] in paper
    results = read("blind-score")["results"]
    for i, m in enumerate(MODELS):
        d = results[m]
        name = LABEL[m]
        counts = [str(d["locations"][k]["count"]) for k in ("reader", "strongest", "all", "unrestricted")]
        assert t[4][i] == [name] + counts
        assert str(derived[m]["same_position"]) in paper
        assert str(round(320*d["ordinary_accuracy"])) in paper
        for arm, label in enumerate(("blind", "actual")):
            s = d["successor"][label]
            keep = s["methods"]["keep_16"]
            remove = s["methods"]["remove_16"]
            values = [as_interval(keep, "recovery"), as_interval(keep, "relative"),
                      as_interval(remove, "remaining")]
            assert t[5][i+2*arm] == [["Forecast", "Real change"][arm], name, *values]
            by = [f'{100*keep["by_number"][key]["relative"]:.1f}' for key in ("singular", "plural")]
            assert f'| {name} | {values[0]} | {values[1]} | {by[0]} / {by[1]} | {values[2]} |' in claim
            assert f'{abs(s["advantage"]["reduction"]):.1%}' in paper
            for v in by:
                assert v+"%" in paper
            if label == "actual":
                assert s["methods"]["last_layer"]["remaining"] < .0001
                for field in ("keep_1", "values", "keys"):
                    assert f'{s["methods"][field]["relative"]:.1%}' in paper
            else:
                assert f'{s["methods"]["open"]["relative"]:.1%}' in paper
        extra = derived[m]
        target = [f"{extra[key][0]:.3f} / {extra[key][1]}" for key in ("successor", "pair", "full")]
        assert t[6][i] == [name, *target]
        for k in ("new", "prior"):
            found, err = extra[k]
            assert str(found) in paper and f"{err:.1%}" in paper
        estimates = [d[task]["methods"][k]["mae"] for task, keys in
                     (("pair", ("frozen", "frozen_kv", "live")), ("full", ("live", "whole"))) for k in keys]
        assert t[7][i] == [name] + [f"{v:.3f}" for v in estimates]
        for test in (d["static"]["advantage"], d["full"]["vs_live"], d["pair"]["advantage"]):
            assert f'{test["reduction"]:.1%}' in paper
        for j, (verb, display) in enumerate((("be", "is / are"), ("have", "has / have"),
                                            ("include", "includes / include"))):
            if verb == "be":
                cell = read("sparse")["results"][m]
                pred, actual = [cell[k]["successor"]["methods"] for k in ("predicted", "actual")]
            else:
                cell = read("verbs-score")["results"][verb][m]
                pred, actual = [cell[k]["methods"] for k in ("predicted", "actual")]
            values = (pred["keep_16"]["relative"], actual["keep_16"]["recovery"],
                      actual["keep_16"]["relative"], actual["remove_16"]["remaining"])
            assert t[8][i+2*j] == [display, name] + [f"{100*v:.1f}" for v in values]
        pairs = read("ranked")["checks"][m]["top16"]
        assert pairs == example[m]["selected_layer_head"]
        assert example[m]["prediction"]["source"] == "pilot"
        assert example[m]["prediction"]["next_token"] == "near"
        for value in (example[m]["prediction"]["log_odds"]["ordinary"],
                      example[m]["successor_only_signed_nats"]["open"]):
            assert f"{value:.2f}" in paper
        labels = [str(layer)+"/"+str(head) for layer, head in pairs]
        assert t[10][i] == [name, ", ".join(labels[:8]), ", ".join(labels[8:])]
    assert "C005" in guide and CLAIM.name in (CLAIM.parent / "README.md").read_text(encoding="utf-8")
    evidence = re.findall(r"^\| (E\d{3}) \|", claim, re.M)
    assert evidence == [f"E{i:03d}" for i in range(1, 14)]
    checked = [line for line in claim.splitlines() if line.startswith("- [x]")]
    for line in checked:
        ids = re.findall(r"E\d{3}", line)
        assert ids and set(ids) <= set(evidence), line
    assert len(checked) >= 29 and "CAUSAL_EVIDENCE" in claim and "ACTIVE" in claim
    print(f"Checked {len(t)} manuscript tables and {len(checked)} checked gates citing {len(evidence)} evidence entries.")


def check_links():
    count = 0
    root = HERE.parents[1]
    for path in (CLAIM, CLAIM.parent / "README.md", HERE / "paper.md", HERE / "README.md", root / "README.md"):
        for target in re.findall(r"\[[^\]\n]*\]\(([^)]+)\)", path.read_text(encoding="utf-8")):
            if target.startswith(("https://", "http://", "#")):
                continue
            if path.parent == root and not ("paper-iii" in target or "C005" in target or "single-prefix" in target):
                continue  # historic README entries are outside this phase
            destination = (path.parent / target.split("#")[0]).resolve()
            assert destination.is_relative_to(root) and destination.exists(), (path, target)
            count += 1
    print("Checked", count, "local links.")


def pdf_check():
    from pypdf import PdfReader
    pdf = PdfReader(HERE / "output" / "pdf" / "number-transfer.pdf", strict=True)
    text = (HERE / "paper.md").read_text(encoding="utf-8")
    headings = [s for s in re.findall(r"^#{1,2} (.*)$", text, re.M)]
    assert len(pdf.pages) == len(headings) == len(pdf.outline) == 12
    assert pdf.metadata.title == headings[0]
    links = set()
    for page, title, bookmark in zip(pdf.pages, headings, pdf.outline, strict=True):
        contents = page.extract_text()
        assert len(contents) > 1600 and title in " ".join(contents.split())
        assert title == bookmark.title
        assert "\ufffd" not in contents and "\x00" not in contents
        for item in page.get("/Annots", []):
            annot = item.get_object()
            link = annot["/A"]["/URI"]
            assert link.startswith("https://")
            x, y, x1, y1 = map(float, annot["/Rect"])
            assert 0 <= x < x1 <= float(page.mediabox.width)
            assert 0 <= y < y1 <= float(page.mediabox.height)
            links.add(link)
    expected = set()
    for target in re.findall(r"(?<!!)\[[^\]\n]*\]\(([^)]+)\)", text):
        if target.startswith("https://"):
            expected.add(target)
        else:
            rel = (HERE / target).resolve().relative_to(HERE.parents[1]).as_posix()
            ref = "research/single-prefix" if rel.startswith("research/paper-iii/") else EVIDENCE
            expected.add(f"https://github.com/mobahug/neural-decompiler/blob/{ref}/{rel}")
    assert expected == links, expected.symmetric_difference(links)
    print(f"Checked {len(headings)} PDF pages and bookmarks, and {len(links)} distinct destinations.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", action="store_true", help="Verify original data, protocol and prediction order")
    parser.add_argument("--pdf", action="store_true", help="Inspect released PDF with pypdf")
    args = parser.parse_args()
    summary = verify()
    for model, result in summary.items():
        print(model, result)
    manuscript(summary)
    check_links()
    if args.history:
        check_history()
        print("Verified protocol, sample, prediction, judgment and score chronology against the evidence snapshot.")
    if args.pdf:
        pdf_check()
    print("All requested paper checks passed.")
