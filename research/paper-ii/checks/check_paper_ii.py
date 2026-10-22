#!/usr/bin/env python3
"""The project's mechanical trace checks, applied to the paper II drafts. Read-only: it writes nothing.

It runs `research/synthesis/checks/check_source_map.py` unchanged (quotes, citations, commit hashes, labels; see that
file's docstring), with two settings for paper II:
- the pin is a commit given on the command line (default: HEAD), so that every committed record is in reach;
- the overview rule ("every backticked label in an experiment's row must occur in that experiment's own README") reads
  each experiment's final report instead of its README, because Table 1's labels are taken from the experiments' final reports
  (the draft's Appendix A), and 103-106 have no README. The rule is otherwise unchanged.

Usage, from the repository root:

    .venv/bin/python research/paper-ii/checks/check_paper_ii.py [--pin <commit>] research/paper-ii/<draft>.md
"""
from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
FINAL_REPORTS = {
    "101": "experiments/101-read-component-intervention/evidence/final-report-2026-10-14.md",
    "102": "experiments/102-blind-read-discovery-transfer/evidence/final-report-2026-10-17.md",
    "103": "experiments/103-multi-stage-read-discovery/evidence/final-report-2026-10-18.md",
    "104": "experiments/104-read-specificity-controls/evidence/final-report-2026-10-19.md",
    "105": "experiments/105-cross-template-read/evidence/final-report-2026-10-21.md",
    "106": "experiments/106-position-test/evidence/final-report-2026-10-22.md",
}


def main(argv: list[str]) -> int:
    pin = "HEAD"
    if argv[:1] == ["--pin"]:
        pin, argv = argv[1], argv[2:]
    pin = subprocess.run(["git", "--no-optional-locks", "rev-parse", pin], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    spec = importlib.util.spec_from_file_location("check_source_map", ROOT / "research/synthesis/checks/check_source_map.py")
    checker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(checker)
    checker.PIN = pin
    project_readme_of = checker.readme_of

    def record_of(number: str, rev: str) -> str | None:
        return FINAL_REPORTS.get(number) or project_readme_of(number, rev)

    checker.readme_of = record_of
    return checker.main(argv)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
