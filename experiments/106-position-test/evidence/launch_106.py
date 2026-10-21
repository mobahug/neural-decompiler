"""Guarded launcher for Experiment 106's phases (design §7; adapted from 105's ``launch_105.py``).

The runner holds the phase rules, the ledgers, exact-once accounting, the guards, the digests, the run lock and the
recovery. This launcher adds:

- **The environment:** `HF_HUB_OFFLINE=1`, `PYTHONDONTWRITEBYTECODE=1` and the repository's `.venv` interpreter are
  required; torch runs on 4 threads.
- **A write allow-list** (an audit hook installed before the runner is imported): only `outputs/experiment-106/`, the
  runner's own records in the experiment folder (`frames-106.json`, `reproduction.json`, `exploration-106.json`,
  `preregistration-lock.json`, `preregistration.md`, `confirm-result.json`, `report.md`, and their temporary `.part` files),
  and this run's evidence folder.
- **A model allow-list per phase:** `validate`, the freeze, the lock and `report` load none; `reproduce`, `explore` and
  `confirm` load 70M, 160M and 410M, at their pinned revisions.
- **A memory and disk preflight** before `reproduce`, `explore` and `confirm` (105's revision 6 §10): macOS's free, inactive and
  speculative pages must add up to at least 2.25 GiB (revision 6; purgeable pages overlap the other counts and are
  recorded only; free swap is not counted: macOS grows swap on demand), and at least 10 GB of disk must be free; the
  numbers and `kern.memorystatus_level` go into the run record.
- **A sentinel per (model phase or freeze, UTC date, HEAD)** (its folder is dated), created with `O_EXCL` before the runner is
  imported; the runner's own refusals are the once-only guard.
- **A run record** (`run-<phase>-<utc>.json` in the evidence folder): the phase, its arguments, HEAD, the sha256 of this
  launcher and `run.py`, the versions, the start and end, the exit code, the model loads and every allowed write.

Usage, from the repository root (the model phases under `caffeinate -i`):

    HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 caffeinate -i .venv/bin/python \\
        experiments/106-position-test/evidence/launch_106.py <phase> [runner arguments]
    ... launch_106.py --self-test     # the hook's own check; no phase runs
"""
from __future__ import annotations

import datetime
import fnmatch
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
EXPERIMENT_DIR = ROOT / "experiments/106-position-test"
OUTPUTS = ROOT / "outputs/experiment-106"
RECORD_PATTERNS = ("frames-106.json", "reproduction.json", "exploration-106.json", "preregistration-lock.json", "preregistration.md", "confirm-result.json",
                   "report.md")
MODEL_PHASES = ("reproduce", "explore", "confirm")
MEMORY_MIN_BYTES = int(2.25 * 1024 ** 3)  # 105's revision 6 §10
DISK_MIN_BYTES = 10 * 1000 ** 3
# The models each phase may load, by tag; the ids and revisions come from the runner's pinned configurations once the
# hook is installed (102's first launch with hand-written ids refused the pinned 160M, fail-closed).
MODELS = {"validate": (), "freeze": (), "reproduce": ("p70", "p160", "p410"), "explore": ("p70", "p160", "p410"), "lock": (), "confirm": ("p70", "p160", "p410"),
          "report": ()}
THREADS = 4
# Each filesystem audit event's path arguments and, for each, the argument holding its directory descriptor (a relative
# path given with a dir_fd is relative to that directory, as in shutil.rmtree and tempfile's cleanup; 101's hook).
PATH_ARGS = {"os.remove": {0: 1}, "os.unlink": {0: 1}, "os.rmdir": {0: 1}, "shutil.rmtree": {0: 1}, "os.mkdir": {0: 2}, "os.chmod": {0: 2},
             "os.symlink": {1: 2}, "os.rename": {0: 2, 1: 3}, "os.replace": {0: 2, 1: 3}, "os.link": {0: 2, 1: 3}, "os.truncate": {0: None},
             "shutil.move": {0: None, 1: None}, "shutil.copyfile": {1: None}}


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _utc() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _head() -> str:
    return subprocess.run(["git", "--no-optional-locks", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def _in_repo(text: str) -> bool:
    return text.startswith(str(ROOT) + "/") and "/.venv/" not in text and "/.git/" not in text


def _record_name(name: str) -> bool:
    """A runner record, or one of its temporary files (``.<record>.<random>.part``)."""
    if name.startswith(".") and name.endswith(".part"):
        name = name[1:].rsplit(".", 2)[0]
    return any(fnmatch.fnmatchcase(name, pattern) for pattern in RECORD_PATTERNS)


class Guard:
    """The write allow-list (an audit hook) and the model allow-list."""

    def __init__(self, phase: str, run_dir: Path) -> None:
        self.phase, self.run_dir = phase, run_dir.resolve()
        self.events: dict[str, list] = {"allowed_writes": [], "refused": [], "model_loads": []}

    def allowed(self, text: str) -> bool:
        path = Path(text)
        if path == OUTPUTS or OUTPUTS in path.parents or path == self.run_dir or self.run_dir in path.parents:
            return True
        return path.parent == EXPERIMENT_DIR and _record_name(path.name)

    def hook(self, event: str, args: tuple) -> None:
        if event == "open":
            if not args or not isinstance(args[0], (str, bytes, os.PathLike)):
                return
            mode = args[1] if len(args) > 1 else None
            flags = args[2] if len(args) > 2 else 0
            writing = (isinstance(mode, str) and any(ch in mode for ch in "wax+")) or (
                isinstance(flags, int) and bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC)))
            if not writing:
                return
            texts = [self._resolve(args[0])]
        elif event in PATH_ARGS:
            texts = []
            for index, fd_index in PATH_ARGS[event].items():
                if index >= len(args) or not isinstance(args[index], (str, bytes, os.PathLike)):
                    continue  # a descriptor (os.truncate on an open file) was checked when it was opened
                descriptor = args[fd_index] if fd_index is not None and fd_index < len(args) else None
                texts.append(self._resolve(args[index], descriptor if isinstance(descriptor, int) and not isinstance(descriptor, bool) else None))
        else:
            return
        inside = [text for text in texts if _in_repo(text)]
        if not inside:
            return
        if event == "os.mkdir" and all(Path(text) in (EXPERIMENT_DIR, ROOT / "outputs") or self.allowed(text) for text in inside):
            return
        if all(self.allowed(text) for text in inside):
            if len(self.events["allowed_writes"]) < 5000 and [event, inside] not in self.events["allowed_writes"]:
                self.events["allowed_writes"].append([event, inside])
            return
        self.events["refused"].append([event, inside])
        raise PermissionError(f"the 106 launcher ({self.phase}) refuses {event} {inside}")

    @staticmethod
    def _resolve(arg: object, dir_fd: int | None = None) -> str:
        raw = os.fsdecode(arg)  # type: ignore[arg-type]
        if not os.path.isabs(raw):
            base = os.getcwd()
            if dir_fd is not None and dir_fd >= 0:
                try:
                    import fcntl

                    base = fcntl.fcntl(dir_fd, fcntl.F_GETPATH, bytes(1024)).rstrip(b"\0").decode()
                except (OSError, AttributeError, ValueError):
                    return f"<unresolved dir_fd {dir_fd}>/{raw}"
            raw = os.path.join(base, raw)
        try:
            return str(Path(raw).resolve())
        except OSError:
            return raw

    def guard_models(self, allowed: dict[str, str]) -> None:
        """Only the phase's models load, each at its pinned revision (``allowed``: model id to revision)."""
        from transformer_lens.model_bridge import TransformerBridge

        original = TransformerBridge.boot_transformers
        events = self.events

        def boot(model_id: str, *args: object, **kwargs: object) -> object:
            events["model_loads"].append([model_id, kwargs.get("revision")])
            if model_id not in allowed or kwargs.get("revision") != allowed[model_id]:
                raise PermissionError(f"the 106 launcher refuses a load of {model_id}@{kwargs.get('revision')} in {self.phase} (allowed: {allowed})")
            return original(model_id, *args, **kwargs)

        TransformerBridge.boot_transformers = staticmethod(boot)  # type: ignore[method-assign]


def memory_and_disk() -> dict[str, Any]:
    """macOS's free, inactive and speculative pages (no swap term; the purgeable count, which overlaps them, recorded
    only), its memory-status level and swap use, and the repository's free disk."""
    vm = subprocess.run(["vm_stat"], capture_output=True, text=True, check=True).stdout
    page = int(re.search(r"page size of (\d+) bytes", vm).group(1))
    pages = {name: int(re.search(rf"Pages {name}:\s+(\d+)", vm).group(1)) for name in ("free", "inactive", "speculative")}
    purgeable = int(re.search(r"Pages purgeable:\s+(\d+)", vm).group(1))
    level = subprocess.run(["sysctl", "-n", "kern.memorystatus_level"], capture_output=True, text=True).stdout.strip()
    swap = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout.strip()
    return {"available_bytes": page * sum(pages.values()), "pages": pages, "purgeable_pages_not_counted": purgeable, "memorystatus_level": level, "swap": swap,
            "disk_free_bytes": int(shutil.disk_usage(ROOT).free)}


def _preflight(phase: str) -> dict[str, Any] | None:
    if phase not in MODEL_PHASES:
        return None
    numbers = memory_and_disk()
    problems = []
    if numbers["available_bytes"] < MEMORY_MIN_BYTES:
        problems.append(f"free, inactive and speculative memory {numbers['available_bytes'] / 1024 ** 3:.2f} GiB < 2.25 GiB: close heavy "
                        "applications first")
    if numbers["disk_free_bytes"] < DISK_MIN_BYTES:
        problems.append(f"free disk {numbers['disk_free_bytes'] / 1000 ** 3:.1f} GB < 10 GB")
    if problems:
        raise SystemExit("refused (preflight): " + "; ".join(problems))
    return numbers


def _environment() -> None:
    problems = []
    if os.environ.get("HF_HUB_OFFLINE") != "1":
        problems.append("HF_HUB_OFFLINE=1 is required")
    if os.environ.get("PYTHONDONTWRITEBYTECODE") != "1":
        problems.append("PYTHONDONTWRITEBYTECODE=1 is required")
    if Path(sys.prefix).resolve() != (ROOT / ".venv").resolve():
        problems.append(f"the repository's .venv interpreter is required (sys.prefix is {sys.prefix})")
    if os.environ.get("NEURAL_DECOMPILER_RUN_160M_CONTRACT"):
        problems.append("NEURAL_DECOMPILER_RUN_160M_CONTRACT is a test-session switch; unset it")
    if problems:
        raise SystemExit("refused: " + "; ".join(problems))


def self_test(run_dir: Path) -> int:
    """The hook's own check: an allowed record write and its temporary file, the run lock and the evidence folder pass;
    a write to `src/`, to another experiment folder name and a stray file in the experiment folder are refused."""
    run_dir.mkdir(parents=True, exist_ok=True)
    guard = Guard("self-test", run_dir)
    sys.addaudithook(guard.hook)
    results = {}
    probes = {"outputs/experiment-106/.self-test-probe": True, "experiments/106-position-test/.exploration-106.json.abc.part": True,
              "experiments/106-position-test/confirm-result.json": True, "experiments/105-cross-template-read/confirm-result.json": False,
              str(run_dir.relative_to(ROOT) / "probe.txt"): True, "src/neural_decompiler/self_test_probe.py": False,
              "experiments/106-position-test/stray.json": False, "experiments/106-position-test/linguistic-check.json": False,
              "experiments/103-multi-stage-read-discovery/probe.json": False}
    for relative, expected in probes.items():
        path = ROOT / relative
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "w", encoding="utf-8") as handle:
                handle.write("probe\n")
            os.unlink(path)
            outcome = True
        except PermissionError:
            outcome = False
        results[relative] = {"allowed": outcome, "expected": expected, "ok": outcome == expected}
    import tempfile

    try:
        with tempfile.TemporaryDirectory() as directory:  # rmtree removes by names relative to a directory descriptor
            Path(directory, "probe-source").touch()
        outcome = True
    except PermissionError:
        outcome = False
    results["a temporary directory's dir_fd-relative cleanup"] = {"allowed": outcome, "expected": True, "ok": outcome}
    passed = all(result["ok"] for result in results.values())
    (run_dir / "self-test.json").write_text(json.dumps({"passed": passed, "results": results, "at": _utc()}, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"passed": passed, "results": results}, indent=1))
    return 0 if passed else 1


def main(argv: list[str]) -> int:
    _environment()
    if not argv:
        raise SystemExit("usage: launch_106.py <phase> [runner arguments] | --self-test")
    started = _utc()
    if argv[0] == "--self-test":
        return self_test(HERE / f"self-test-{started[:10]}")
    phase = argv[0]
    if phase not in MODELS:
        raise SystemExit(f"refused: unknown phase {phase!r}")
    allowed_tags = MODELS[phase]
    preflight = _preflight(phase)  # before the sentinel: a refusal spends nothing
    head = _head()
    run_dir = HERE / f"{phase}-{started[:10]}"
    run_dir.mkdir(parents=True, exist_ok=True)
    if phase in MODEL_PHASES or phase == "freeze":
        sentinel = run_dir / f"{phase}-{head[:12]}.sentinel"
        try:
            descriptor = os.open(sentinel, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            raise SystemExit(f"refused: {phase} was already launched at {head[:12]} ({sentinel.name})") from None
        os.write(descriptor, f"{phase} launched at {started} on {head}\n".encode())
        os.close(descriptor)
    guard = Guard(phase, run_dir)
    sys.addaudithook(guard.hook)

    import torch

    torch.set_num_threads(THREADS)
    import importlib.util

    spec = importlib.util.spec_from_file_location("experiment_106_run", EXPERIMENT_DIR / "run.py")
    runner_module = importlib.util.module_from_spec(spec)
    sys.modules["experiment_106_run"] = runner_module
    spec.loader.exec_module(runner_module)  # after the hook and the threads; before any model load
    pinned = {tag: config.spec for tag, config in runner_module.MODELS.items()}
    allowed_models = {pinned[tag].model_id: pinned[tag].revision for tag in allowed_tags}
    guard.guard_models(allowed_models)

    record = {"experiment": "106", "kind": "a guarded phase launch", "phase": phase, "argv": argv, "head": head, "started": started,
              "launcher_sha256": _sha256(Path(__file__)), "run_py_sha256": _sha256(EXPERIMENT_DIR / "run.py"),
              "position_test_sha256": _sha256(ROOT / "src/neural_decompiler/position_test.py"),
              "run_105_sha256": _sha256(ROOT / "experiments/105-cross-template-read/run.py"),
              "run_104_sha256": _sha256(ROOT / "experiments/104-read-specificity-controls/run.py"),
              "run_103_sha256": _sha256(ROOT / "experiments/103-multi-stage-read-discovery/run.py"), "preflight": preflight,
              "python": platform.python_version(), "torch": torch.__version__, "torch_num_threads": torch.get_num_threads(),
              "allowed_models": allowed_models}
    code = None
    try:
        code = runner_module.main(argv)
    finally:
        record.update({"finished": _utc(), "exit_code": code, "model_loads": guard.events["model_loads"],
                       "allowed_writes": guard.events["allowed_writes"], "refused": guard.events["refused"]})
        (run_dir / f"run-{phase}-{started.replace(':', '')}.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    return int(code)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
