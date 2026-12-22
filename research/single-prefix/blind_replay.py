"""Recollect the unassisted trial from the fixed weights in a fresh temporary Git repo."""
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

from study import HERE, WORK, sha
from replay import commit, compare, stage
from blind_verify import STEPS

INPUTS = ("verbs-plan.md", "locate-plan.md", "blind-plan.md", "small.json", "small.npz", "connections.csv",
          *(k+e for k in ("fitted", "tuned", "lock", "ranked") for e in (".json", ".npz")))
COMMANDS = ("blind_forecast.py", "blind_judge.py", "blind_score.py", "blind_native.py")


def rerun(dest, args):
    t = time.monotonic()
    log = dict(started=datetime.datetime.now(datetime.timezone.utc).isoformat(), jobs={})
    repo, sub = stage(dest)
    for k in INPUTS:
        shutil.copyfile(HERE/k, sub/k)
    commit(repo, "Pin blind protocol and the fixed direction, selector and rankings")
    env = dict(os.environ, HF_HUB_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="4")
    ref = env.copy()
    if args.reference_packages:
        ref["PYTHONPATH"] = os.pathsep.join((str(Path(args.reference_packages).resolve(strict=True)),
                                            env.get("PYTHONPATH", "")))

    def run(cmd, previous=False, native=False):
        py = args.reference_python if native else sys.executable
        subprocess.run([py, "-u", "-B", *cmd.split()], check=True, env=ref if native else env,
                       cwd=sub.parent/"natural-transfer" if previous else sub, stdout=subprocess.DEVNULL)

    for k in ("sources.py", "corpus.py", "twins.py", "challenge.py"):
        run(k, previous=True)
    for k in ("inputs.py", "reserve.py", "verbs.py", "difficult.py", "blind_data.py"):
        run(k)
    for k in ("inputs", "fit-index", "tune-index", "test-index", "reserve", "reserve-index",
              "verbs", "verbs-index", "difficult", "difficult-index", "blind-data", "blind-index"):
        if sha(sub/(k+".json")) != sha(HERE/(k+".json")):
            raise ValueError(k)
    commit(repo, "Rebuild all contexts, including the final unassisted set")
    print("All input indices and private-file hashes reproduced", round(time.monotonic()-t, 1))
    for k, cmd in zip(STEPS, COMMANDS, strict=True):
        run(cmd, native=k == "blind-native")
        commit(repo, "Recollect "+k)
        log["jobs"][k] = result = compare(sub, k)
        print(k, "matched", result.get("entries", "summary"), round(time.monotonic()-t, 1))
    run("blind_verify.py --local --history")
    if sha(HERE/"blind.csv") != sha(sub/"blind.csv"):
        raise ValueError("blind.csv")
    log["tables"] = {"blind.csv": sha(sub/"blind.csv")}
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
    with tempfile.TemporaryDirectory(dir=WORK.parent, prefix="blind-recheck-") as new:
        temp = Path(new).resolve()
        assert temp.parent == WORK.parent.resolve() and temp.name.startswith("blind-recheck-")
        receipt = rerun(temp, args)
    if args.receipt:
        with args.receipt.open("x", encoding="utf-8", newline="\n") as f:
            json.dump(receipt, f, indent=1)
            f.write("\n")
    print("Verified", receipt["entries"], "entries and the blind trial ledger")
