"""Run offline from this directory. Validate pinned sources, raw data, scores and CSV."""
import csv
import json

import clamp_summary
import interaction_summary
import summarize
from frame_table import table
from inputs import HERE, ROOT, WEIGHTS, digest


def read(name):
    return json.loads((HERE / name).read_bytes())


def require(test, name):
    if not test:
        raise ValueError(name)


def main():
    count = 0
    for raw, report, check, replay, summarize_fn in [
        ("contrasts", "summary", "torch-check", "replay", summarize.summarize),
        ("interactions", "interaction-summary", "torch-interaction", "extra-replay", interaction_summary.summary),
        ("clamp-contrasts", "clamp-summary", "torch-clamp", "c3-replay", clamp_summary.summary),
    ]:
        d = read(raw + ".json")
        meta = d["run"]
        for file, sha in meta["code"].items():
            require(digest(HERE / file) == sha, file)
        for file, sha in meta["sources"].items():
            require(digest(ROOT / file) == sha, file)
        require(meta["weight_sha256"] == WEIGHTS, raw)
        key = "panel_replay_sha256" if raw == "interactions" else "replay_sha256"
        require(meta[key] == digest(HERE / (replay + ".json")), replay)
        h = digest(HERE / (raw + ".json"))
        expected = read(report + ".json")
        require(expected.pop("raw_sha256") == h, raw)
        other = read(check + ".json")
        require(other["source"] == h and other["passed"] and other["weights"] == WEIGHTS, check)
        if "script" in other:
            require(other["script"] == digest(HERE / "torch_check.py"), check)
        for file, sha in other.get("code", {}).items():
            require(digest(HERE / file) == sha, file)
        require(set(other["sets"]) == set(d["sets"]), check)
        for group, r in other["sets"].items():
            original = d["sets"][group]
            n = len(original["ids"]) * 2 * len(original["c"])
            require(r["passed"] and r["n_directions"] == n and r["worst_share"] <= 0.002
                    and r["worst_nat"] <= 0.005, group)
            count += n
        require(summarize_fn(d) == expected, report)
        print(report, "OK", flush=True)
    with (HERE / "frames.csv").open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == 199, "row count")
    for record, row in zip(table(), rows, strict=True):
        require(row == {k: "" if v is None else str(v) for k, v in record.items()}, record["id"])
    print("OK", count, "directional comparisons,", len(rows), "frame rows")


if __name__ == "__main__":
    main()
