"""Recollect the new verb, localization and projection tests in an isolated repo.

This uses the fixed primary study artifacts as inputs, including the two
large value caches. Run replay.py separately to validate the primary stages.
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

from study import HERE, MODELS, WORK, sha, verify
from replay import commit, compare, stage

STEPS = (("verbs-raw", "verb_forecast.py raw"), ("verbs-given", "verb_forecast.py given"),
         ("verbs-judge", "verb_judge.py"), ("verbs-score", "verb_score.py"),
         ("verbs-native", "verb_native.py"), ("located", "locate.py"),
         ("located-judge", "locate_judge.py"), ("located-score", "locate_score.py"),
         ("located-native", "locate_native.py"), ("projected", "projection.py"),
         ("projection-results", "projection_score.py"), ("projection-audit", "projection_native.py"))
INPUTS = ("fitted", "tuned", "lock", "ranked", "given", "raw", "judge", "native")
TABLES = ("verbs.csv", "difficult.csv", "projections.csv", "verbs-challenge.json", "challenge.json", "strata.json")


def run_extra(dest, args):
    t = time.monotonic()
    log = dict(started=datetime.datetime.now(datetime.timezone.utc).isoformat(), jobs={})
    repo, sub = stage(dest)
    for k in INPUTS:
        verify(k)
        for ext in (".json", ".npz"):
            shutil.copyfile(HERE/(k+ext), sub/(k+ext))
    for k in ("verbs-plan.md", "locate-plan.md", "projection-plan.md"):
        shutil.copyfile(HERE/k, sub/k)
    scratch = dest/"work"/"single-prefix"
    scratch.mkdir()
    for m in MODELS:
        name = m+"-signals.npy"
        if sha(WORK/name) != verify("given")["checks"][m]["signals"]:
            raise ValueError(name)
        shutil.copyfile(WORK/name, scratch/name)
    commit(repo, "Pin upstream parameters and measured effects")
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
    for k in ("inputs.py", "reserve.py", "verbs.py", "difficult.py"):
        run(k)
    for k in ("inputs", "fit-index", "tune-index", "test-index", "reserve", "reserve-index",
              "verbs", "verbs-index", "difficult", "difficult-index"):
        if sha(HERE/(k+".json")) != sha(sub/(k+".json")):
            raise ValueError(k)
    commit(repo, "Rebuild all datasets")
    print("All input indices and private-file hashes reproduced", round(time.monotonic()-t, 1))
    for name, cmd in STEPS:
        run(cmd, name in ("verbs-native", "located-native", "projection-audit"))
        commit(repo, "Recollect "+name)
        log["jobs"][name] = result = compare(sub, name)
        print(name, "matched", result.get("entries", "summary"), round(time.monotonic()-t, 1))
    for cmd in ("strata.py", "challenge_controls.py", "challenge_controls.py --verbs",
                "extra_verify.py --local --history", "extra_export.py"):
        run(cmd)
    log["tables"] = {}
    for k in TABLES:
        digest = sha(sub/k)
        if digest != sha(HERE/k):
            raise ValueError(k)
        log["tables"][k] = digest
    log["seconds"] = time.monotonic()-t
    log["entries"] = sum(x.get("entries", 0) for x in log["jobs"].values())
    return log


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference-python", default=sys.executable)
    p.add_argument("--reference-packages")
    p.add_argument("--receipt", type=Path)
    args = p.parse_args()
    if not __debug__ or (args.receipt and args.receipt.exists()):
        raise ValueError("use normal Python and a new receipt filename")
    with tempfile.TemporaryDirectory(dir=WORK.parent, prefix="extra-recheck-") as new:
        temp = Path(new).resolve()
        assert temp.parent == WORK.parent.resolve() and temp.name.startswith("extra-recheck-")
        receipt = run_extra(temp, args)
    if args.receipt:
        with args.receipt.open("x", encoding="utf-8", newline="\n") as f:
            json.dump(receipt, f, indent=1)
            f.write("\n")
    print("Verified", receipt["entries"], "entries and", len(receipt["tables"]), "tables")
