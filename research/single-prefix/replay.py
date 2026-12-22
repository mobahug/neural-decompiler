"""Fresh end-to-end rerun using local pinned files and an isolated temporary Git repo.

No downloads or changes to the original collection. Save an optional receipt
at a new path only after the summaries, arrays and CSVs have been compared.
"""
import argparse
import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

from study import HERE, LOCAL, ROOT, PREV, WORK, load, sha
from verify import same

OLD = ("../agreement-transfer/network.py", "../agreement-transfer/stimuli.py",
       "../number-transport/compact.py", "../number-transport/solo-lock.json")
PREDECESSOR = ("common.py", "index.json", "twins-index.json", "challenge-index.json", "sources.json",
               "hf-pin.json", "corpus.py", "twins.py", "challenge.py", "engine.py", "sources.py",
               "reference.py", "proposals.py", "cross_inputs.py", "calibration.py", "measured.npz", "forecast.npz")
STEPS = (("fitted", "fit.py"), ("tuned", "tune.py"), ("lock", "lock.py"), ("raw", "forecast.py raw"),
         ("given", "forecast.py given"), ("ranked", "rank_edges.py"), ("masked", "edge_predict.py"),
         ("judge", "judge.py"), ("native", "native.py"), ("score", "score.py"),
         ("ablation", "edge_judge.py"), ("directed", "edge_native.py"), ("sparse", "edge_score.py"))
TABLES = ("observations.csv", "comparisons.csv", "connections.csv", "reserve.csv")


def git(path, *args):
    subprocess.run(["git", "-c", "core.autocrlf=false", "-c", "user.name=Local replay",
                    "-c", "user.email=replay@localhost", *args], cwd=path, check=True)


def commit(path, message):
    git(path, "add", "--", ".")
    git(path, "commit", "--quiet", "-m", message)


def stage(dest):
    repo = dest/"outputs"/"neural-decompiler"
    repo.mkdir(parents=True)
    for p in [*HERE.glob("*.py"), HERE/"design.md", HERE/"route-plan.md", HERE/"extensions.md",
              *(HERE/k for k in OLD), *(PREV/k for k in PREDECESSOR), ROOT/"LICENSE"]:
        target = repo/p.resolve().relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, target)
    folder = dest/"work"/"natural"
    folder.mkdir(parents=True)
    for k, v in {**load(PREV/"sources.json"), **load(PREV/"hf-pin.json")}.items():
        src = (LOCAL/k).resolve()
        target = (folder/k).resolve()
        if not src.is_relative_to(LOCAL.parent) or not target.is_relative_to(dest/"work"):
            raise ValueError(k)
        if sha(src) != v["sha256"]:
            raise ValueError("pinned model or source mismatch")
        shutil.copyfile(src, target)
    git(repo, "init", "--quiet", "--initial-branch=replay")
    commit(repo, "Isolate the protocol, primary code and earlier evidence")
    return repo, repo/HERE.relative_to(ROOT)


def compare(sub, name):
    have, expect = load(sub/(name+".json")), load(name+".json")
    have.pop("run")
    expect.pop("run")
    same(have, expect, name)
    x, y = sub/(name+".npz"), HERE/(name+".npz")
    if not y.exists():
        return dict(summary=True)
    entries = 0
    with np.load(x, allow_pickle=False) as fresh, np.load(y, allow_pickle=False) as frozen:
        assert set(fresh.files) == set(frozen.files)
        for k in fresh.files:
            v = fresh[k]
            np.testing.assert_array_equal(v, frozen[k], strict=True, err_msg=name+"/"+k)
            entries += v.size
    return dict(summary=True, entries=entries, equal=True, byte_identical=sha(x) == sha(y))


def keep_signals(source, destination, expected):
    """Preserve verified value changes for extra_replay without replacing a cache."""
    for model, checks in expected.items():
        name = model+"-signals.npy"
        origin, target = source/name, destination/name
        if sha(origin) != checks["signals"]:
            raise ValueError("unverified regenerated signals for "+model)
        destination.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            with origin.open("rb") as src, target.open("xb") as dst:
                shutil.copyfileobj(src, dst, length=1024**2)
        if sha(target) != checks["signals"]:
            raise ValueError("signal cache differs for "+model)


def rerun(dest, args):
    t = time.monotonic()
    log = dict(started=datetime.datetime.now(datetime.timezone.utc).isoformat(), jobs={})
    repo, sub = stage(dest)
    base = dict(os.environ, HF_HUB_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="4")
    native = base.copy()
    if args.reference_packages:
        native["PYTHONPATH"] = os.pathsep.join((str(Path(args.reference_packages).resolve(strict=True)),
                                               base.get("PYTHONPATH", "")))

    def run(cmd, ref=False, before=False):
        py = args.reference_python if ref else sys.executable
        subprocess.run([py, "-u", "-B", *cmd.split()], check=True, env=native if ref else base,
                       cwd=sub.parent/"natural-transfer" if before else sub, stdout=subprocess.DEVNULL)

    for k in ("sources.py", "corpus.py", "twins.py", "challenge.py"):
        run(k, before=True)
    for k in ("inputs.py", "reserve.py"):
        run(k)
    for k in ("inputs", "fit-index", "tune-index", "test-index", "reserve", "reserve-index"):
        if sha(HERE/(k+".json")) != sha(sub/(k+".json")):
            raise ValueError(k)
    print("All input indices and private-file hashes reproduced", round(time.monotonic()-t, 1))
    commit(repo, "Regenerate the original data split and independent lexical reserve")
    for name, cmd in STEPS:
        run(cmd, name in ("native", "directed"))
        commit(repo, "Save fresh "+name)
        log["jobs"][name] = result = compare(sub, name)
        print(name, "matched", result.get("entries", "summary"), round(time.monotonic()-t, 1))
    run("verify.py --local --history")
    run("export.py")
    run("audit_tables.py")
    log["tables"] = {}
    for k in TABLES:
        digest = sha(sub/k)
        if digest != sha(HERE/k):
            raise ValueError(k)
        log["tables"][k] = digest
    log["seconds"] = time.monotonic()-t
    log["entries"] = sum(x.get("entries", 0) for x in log["jobs"].values())
    if args.keep_signals:
        keep_signals(dest/"work"/"single-prefix", WORK, load("given.json")["checks"])
    return log


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference-python", default=sys.executable)
    p.add_argument("--reference-packages", help="optional Transformers installation directory")
    p.add_argument("--receipt", type=Path, help="new JSON output, only written after all checks")
    p.add_argument("--keep-signals", action="store_true", help="retain the two verified value caches for extra_replay")
    args = p.parse_args()
    if args.receipt and args.receipt.exists():
        raise FileExistsError(args.receipt)
    if not __debug__:
        raise ValueError("run without -O")
    with tempfile.TemporaryDirectory(dir=WORK.parent, prefix="recheck-") as new:
        temp = Path(new).resolve()
        assert temp.parent == WORK.parent.resolve() and temp.name.startswith("recheck-")
        receipt = rerun(temp, args)
    if args.receipt:
        with args.receipt.open("x", encoding="utf-8", newline="\n") as f:
            json.dump(receipt, f, indent=1)
            f.write("\n")
    print("Verified", receipt["entries"], "entries and", len(receipt["tables"]), "tables")
