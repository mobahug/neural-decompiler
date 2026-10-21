"""Build the anonymized supplementary ZIP for paper II's TMLR submission.

Adapted from the first paper's research/paper/tmlr-build/supplement.py. The ZIP holds every tracked file at HEAD apart
from the binary arrays, which do not fit TMLR's 100 MB limit, and apart from research/paper/ (the first paper's
manuscript, reviews, build and literature review), which paper II's anonymous text calls withheld. Strings that
identify the author, the account or the machine are replaced with placeholders, and the build stops if any is left. It
also writes SUPPLEMENT-README.md, EXCLUDED.tsv and MODIFIED.tsv into the ZIP. The output goes to build/supplement/,
which git ignores. Usage, from the repository root:

    .venv/bin/python research/paper-ii/tmlr-build/supplement.py
"""
import hashlib
import io
import re
import subprocess
import tarfile
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent / "build" / "supplement"
NAME = "supplement.zip"
LIMIT = 100 * 2**20

BINARY = re.compile(r"\.(pt|f64|gz|npy|npz|bin|safetensors)$")
# These carry the identifying patterns themselves.
SELF = {"research/paper/tmlr-build/supplement.py", "research/paper-ii/tmlr-build/supplement.py"}
WITHHELD = "research/paper/"  # the first paper, which paper II's anonymous text calls withheld

# Longest first, so that a session path is replaced before the user name inside it. Paper II adds the e-mail address
# (in the human-check records), truncated session paths in launcher logs, and the name's parts.
REPLACEMENTS = [
    (re.compile(r"gaborulenius@gmail\.com", re.I), "<email>"),
    (re.compile(r"/private/tmp/claude-\d+/-Users-gaborhorvath-ulenius-myprojects-neural-decompiler/[0-9a-f-]{36}"),
     "<SCRATCH>"),
    (re.compile(r"/private/tmp/claude-\d+/[^\s\"'\\]*"), "<SCRATCH>"),  # truncated or split scratch paths
    (re.compile(r"-Users-gaborhorvath-ulenius-myprojects-neural-decompiler"), "-<HOME>-<REPO>"),
    (re.compile(r"/Users/gaborhorvath-ulenius/myprojects/neural-decompiler"), "<REPO>"),
    (re.compile(r"/Users/gaborhorvath-ulenius"), "<HOME>"),
    (re.compile(r"https?://github\.com/mobahug/neural-decompiler[^\s)\]>\"']*"), "<repository link withheld>"),
    (re.compile(r"github\.com/mobahug/neural-decompiler"), "<repository withheld>"),
    (re.compile(r"github\.com/mobahug/?"), "<account withheld>"),
    (re.compile(r"mobahug"), "<account>"),
    (re.compile(r"gaborhorvath-ulenius", re.I), "<user>"),
    (re.compile(r"Gabor\s+(Horvath[- ])?Ulenius", re.I), "<author>"),
    (re.compile(r"[a-z]*vath-ulenius", re.I), "<user>"),
    (re.compile(r"ulenius", re.I), "<author>"),
    (re.compile(r"gaborhorvath[-\w]*", re.I), "<user>"),
    (re.compile(r"horvath", re.I), "<name>"),
    (re.compile(r"[a-z]*orvath", re.I), "<name>"),
    (re.compile(r"gabor", re.I), "<name>"),
]
IDENTIFYING = re.compile(rb"gabor|horv|orvath|rvath|uleni|leniu|mobah|obahu|bahug", re.I)

README = """# Supplementary material: code and records

This archive holds the project's code and records, the basis of the paper's Experiments 101-105, as a snapshot of
{date}. Everything the paper cites is here, apart from the binary arrays listed in `EXCLUDED.tsv`, which together do
not fit the 100 MB limit, and apart from the authors' earlier paper and its literature review (`research/paper/`),
which are withheld during review ({n_withheld} files, also listed in `EXCLUDED.tsv`). The PDF's "earlier study by the
authors (withheld for anonymous review)" and "the project's earlier review" mean that paper's manuscript and
literature review. The earlier study's records (Experiments 001-025), its claims, the synthesis, the source map and
the memos are included, because 101 builds on them; paths into `research/paper/` point at withheld files.

## Contents

- `experiments/`: each experiment's runner, its preregistration lock and predictions where it had them, its records
  (frames, discovery, confirmation, report) and its evidence (run records, integrity reviews and its final report).
  Experiments 001-102 have a README; 103-105 have none, and their final reports (in `evidence/`) take its place. Paper
  II reports `101-*` to `105-*`; 001-004 are early pilots.
- `src/neural_decompiler/` and `tests/`: the shared package and its tiered test suite.
- `docs/`: the research methodology, the instrumentation contracts, and every design (`docs/superpowers/specs/`) and
  implementation plan (`docs/superpowers/plans/`).
- `research/paper-ii/`: this paper's drafts and their AI reviews, the figure scripts and data, the targeted literature
  search with its protocol and verification, the audit of the statement on AI tools, the trace checker and the TMLR
  build.
- `research/`, elsewhere: the claim registry, the synthesis and source map, the research-state memos, and
  `research/anomalies/`.
- `screening/`: the behavior screening that proposed the studied behavior.
- `pyproject.toml` and `uv.lock`: the Python environment.

## Running it

Python 3.10-3.12 and the locked dependencies (`uv sync`, or `pip install -e .` with the versions in `uv.lock`). The
experiments use `EleutherAI/pythia-70m-deduped`, `-160m-deduped` and `-410m-deduped` at pinned revisions, on CPU in
float32; set `HF_HUB_OFFLINE=1` once the weights are cached. A bare `pytest` runs the fast test tier; `tests/conftest.py` describes the others.

This snapshot has no git history. A bare `pytest` passes 661 tests; nine need what is not here: the git history
(`tests/test_readout_calibration.py`, `tests/test_read_intervention.py::test_the_pinned_blobs_are_the_design_commits`
and `tests/test_read_transfer.py::test_the_pins_cover_101s_modules_and_the_helpers_101_left_to_the_path_rule`), the
excluded `experiments/023-block0-completion/exposed-cells.f64`
(`tests/test_readout_routing.py::test_experiment_023_inputs_verify_and_tampering_refuses`), and the git-ignored
`outputs/experiment-020/results.json` (`tests/test_block0_completion.py::test_the_exposed_order_is_022s_canonical_calibration_order`).
The tools that read git cannot run here either: the runners, `research/paper-ii/checks/check_paper_ii.py` (which uses
`research/synthesis/checks/check_source_map.py`) and `research/paper-ii/figures/figure_data.py`; `make_figures.py`
redraws the figures from `figure-data.json`.

## Anonymization

- **Replaced strings.** Strings that identify the authors, their account or their machine were replaced in
  {n_modified} text files with placeholders: `<REPO>`, `<HOME>` and `-<HOME>-<REPO>` for local paths, `<SCRATCH>`
  for an assistant session's scratch directory, `<user>`, `<account>`, `<author>` and `<name>` for names, `<email>` for
  an e-mail address, and `<repository withheld>`, `<account withheld>` and `<repository link withheld>` for the
  repository's address. In two scripts the replacement changes a path or a pattern the code uses (the `ROOT` of
  `research/synthesis/checks/check_source_map.py` and its siblings, and a leak check in
  `research/paper-ii/tmlr-build/md2tex.py`); they read the original repository. `MODIFIED.tsv` lists each file with its SHA-256 before and after the replacement.
- **Digests.** The records pin many files by digest. The pinned digests of the files in `MODIFIED.tsv` no longer
  match their anonymized copies here; the originals will verify against the repository after review.
- **Commit hashes.** The records cite commits of the project's git repository, which is withheld during review. The
  history is not included.
- **Excluded files.** `EXCLUDED.tsv` lists the {n_excluded} binary arrays and the {n_withheld} withheld files left out,
  with their sizes and SHA-256 digests.
"""


def main() -> None:
    date = subprocess.run(["git", "--no-optional-locks", "log", "-1", "--format=%cd", "--date=short"], cwd=REPO,
                          capture_output=True, text=True, check=True).stdout.strip()
    tar = subprocess.run(["git", "--no-optional-locks", "archive", "--format=tar", "HEAD"], cwd=REPO,
                         capture_output=True, check=True).stdout
    kept, excluded, modified, withheld, selfs = {}, [], [], [], []
    with tarfile.open(fileobj=io.BytesIO(tar)) as tf:
        for member in sorted(tf.getmembers(), key=lambda m: m.name):
            if not member.isfile():
                continue
            data = tf.extractfile(member).read()
            if member.name.startswith(WITHHELD):
                withheld.append((member.name, len(data), hashlib.sha256(data).hexdigest()))
                continue
            if member.name in SELF:
                selfs.append((member.name, len(data), hashlib.sha256(data).hexdigest()))
                continue
            if BINARY.search(member.name):
                excluded.append((member.name, len(data), hashlib.sha256(data).hexdigest()))
                continue
            if IDENTIFYING.search(data):
                text = data.decode("utf-8")  # every identifying file is text; a decode error stops the build
                for pattern, replacement in REPLACEMENTS:
                    text = pattern.sub(replacement, text)
                new = text.encode("utf-8")
                modified.append((member.name, hashlib.sha256(data).hexdigest(), hashlib.sha256(new).hexdigest()))
                data = new
            kept[member.name] = data
    kept["SUPPLEMENT-README.md"] = README.format(date=date, n_modified=len(modified), n_excluded=len(excluded),
                                                 n_withheld=len(withheld)).encode()
    kept["EXCLUDED.tsv"] = ("path\tbytes\tsha256\treason\n"
                            + "".join(f"{p}\t{n}\t{h}\tbinary array\n" for p, n, h in excluded)
                            + "".join(f"{p}\t{n}\t{h}\twithheld during review\n" for p, n, h in withheld)
                            + "".join(f"{p}\t{n}\t{h}\tsupplement builder (holds the identifying patterns)\n" for p, n, h in selfs)).encode()
    kept["MODIFIED.tsv"] = ("path\tsha256_original\tsha256_anonymized\n"
                            + "".join(f"{p}\t{a}\t{b}\n" for p, a, b in modified)).encode()
    left = [name for name, data in kept.items() if IDENTIFYING.search(name.encode()) or IDENTIFYING.search(data)]
    if left:
        raise SystemExit(f"identifying strings remain in {len(left)} files, e.g. {left[:5]}")
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / NAME
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for name in sorted(kept):
            info = zipfile.ZipInfo("supplement/" + name, date_time=(2026, 10, 21, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            zf.writestr(info, kept[name])
    size = path.stat().st_size
    if size > LIMIT:
        raise SystemExit(f"{path} is {size / 2**20:.1f} MB, over the 100 MB limit")
    print(f"wrote {path}: {len(kept)} files, {len(excluded)} binary arrays and {len(withheld)} withheld files excluded, {len(modified)} anonymized, "
          f"{size / 2**20:.1f} MB, sha256 {hashlib.sha256(path.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
