"""Run a complete fresh collection in a new sibling repository, preserving the original.

The sibling shares the existing private work/natural and work/ checkpoints.
No download, deletion, registry modification or remote operation is performed.
"""
import argparse
import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np

from common import HERE, ROOT, PINS, sha

EXTRA = ("../agreement-transfer/network.py", "../agreement-transfer/stimuli.py")
INPUTS = ("sources.json", "hf-pin.json", "index.json", "twins-index.json", "challenge-index.json")
# (output stem, command, full-sequence Transformers environment)
STEPS = (
    ("development", "develop.py", False),
    ("forecast", "forecast.py", False),
    ("ordinary", "score.py ordinary", False),
    ("measured", "measure.py", False),
    ("reference", "reference.py", True),
    ("results", "score.py results", False),
    ("twins-forecast", "twins_run.py forecast", False),
    ("twins-measured", "twins_run.py measured", False),
    ("twins-reference", "twins_reference.py", True),
    ("sensitivity", "sensitivity.py", False),
    ("routes", "routes.py", False),
    ("route-reference", "route_reference.py", True),
    ("route-results", "route_score.py", False),
    ("challenge-forecast", "challenge_run.py forecast", False),
    ("challenge-measured", "challenge_run.py measured", False),
    ("challenge-reference", "challenge_reference.py", True),
    ("challenge-results", "challenge_score.py", False),
)


def git(where, *cmd):
    subprocess.run(["git", "-c", "user.name=Local replay", "-c", "user.email=replay@localhost",
                    "-c", "core.autocrlf=false", *cmd], cwd=where, check=True)


def commit(dest, msg):
    git(dest, "add", "--", ".")
    git(dest, "commit", "--quiet", "-m", msg)


def create(name):
    if not name or Path(name).name != name or name in (".", "..") or ":" in name:
        raise ValueError("use a new sibling folder name")
    dest = ROOT.parent/name
    dest.mkdir(exist_ok=False)
    sub = dest/HERE.relative_to(ROOT)
    sub.mkdir(parents=True)
    for p in [*HERE.glob("*.py"), *HERE.glob("*.md"), *(HERE/k for k in (*INPUTS, *PINS, *EXTRA))]:
        target = dest/p.resolve().relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, target)
    shutil.copyfile(ROOT/"LICENSE", dest/"LICENSE")
    git(dest, "init", "--quiet", "--initial-branch=reproduction")
    commit(dest, "Freeze source code, input keys, development materials and controls")
    return sub


def match(job, sub):
    from verify import same
    receipt = job+".json"
    expected, got = [json.loads((folder/receipt).read_bytes()) for folder in (HERE, sub)]
    # Runtime logs include timestamps and commit hashes that necessarily change.
    expected.pop("run")
    got.pop("run")
    same(expected, got)
    if not (HERE/(job+".npz")).exists():
        return dict(summary=True)
    a, b = [folder/(job+".npz") for folder in (HERE, sub)]
    with np.load(a, allow_pickle=False) as one, np.load(b, allow_pickle=False) as two:
        if set(one.files) != set(two.files):
            raise ValueError(job)
        values = 0
        for key in one.files:
            x, y = one[key], two[key]
            np.testing.assert_array_equal(x, y, strict=True, err_msg=job+"/"+key)
            values += x.size
    return dict(summary=True, entries=values, arrays_equal=True, same_file=sha(a) == sha(b))


def main(args):
    t = time.monotonic()
    sub = create(args.folder)
    print("New repository", sub.parents[1], flush=True)
    env = dict(os.environ, HF_HUB_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1")
    reference = dict(env)
    if args.reference_packages:
        reference["PYTHONPATH"] = os.pathsep.join([str(Path(args.reference_packages).resolve(strict=True)),
                                                  env.get("PYTHONPATH", "")])

    def run(command, native=False):
        py = args.reference_python if native else sys.executable
        subprocess.run([py, "-u", "-B", *command.split()], check=True, cwd=sub,
                       env=reference if native else env, stdout=subprocess.DEVNULL)

    log = dict(started=datetime.datetime.now(datetime.timezone.utc).isoformat(), jobs={})
    for cmd in ("sources.py", "corpus.py", "twins.py", "challenge.py"):
        run(cmd)
        print(cmd, "input check passed", round(time.monotonic()-t, 1), flush=True)
    for job, cmd, native in STEPS:
        run(cmd, native)
        commit(sub.parents[1], "Record fresh "+job)
        log["jobs"][job] = result = match(job, sub)
        print(job, "matched", result.get("entries", "summary"), round(time.monotonic()-t, 1), flush=True)
    run("verify.py --local --history")
    run("export.py")
    log["ledgers"] = {}
    for filename in ("comparisons.csv", "observations.csv"):
        digest = sha(sub/filename)
        if digest != sha(HERE/filename):
            raise ValueError(filename)
        log["ledgers"][filename] = digest
    log["seconds"] = time.monotonic()-t
    log["entries"] = sum(x.get("entries", 0) for x in log["jobs"].values())
    with (sub/"replay-receipt.json").open("x", encoding="utf-8", newline="\n") as f:
        json.dump(log, f, indent=2)
        f.write("\n")
    commit(sub.parents[1], "Confirm all arrays, statistics and both ledgers")
    print("Replay verified", log["entries"], "array entries", round(log["seconds"], 1), "seconds")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", help="new directory name beside the original repository")
    p.add_argument("--reference-python", default=sys.executable)
    p.add_argument("--reference-packages", help="optional extra package directory for Transformers")
    main(p.parse_args())
