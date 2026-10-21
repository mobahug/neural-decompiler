#!/usr/bin/env bash
# Builds a paper II draft in the mandatory TMLR template, as an anonymous PDF (see README.md). By default it compiles
# with Tectonic; ENGINE=pdflatex runs pdfLaTeX and BibTeX instead, the engine the template targets, from the PATH.
# Usage: build.sh [draft.md]   (default: the newest draft in research/paper-ii/)
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
build="$here/build"
draft="${1:-$(ls "$repo"/research/paper-ii/draft-v*-*.md | sort -V | tail -1)}"
# JmlrOrg/tmlr-style-file, the repository TMLR's author guidelines link, at its main branch of 2023-06-30. The first
# paper's build fetched these files; they are copied from there when present, and fetched only if absent.
template_commit=7bf90efe3a0debbba703c05c43f3ff7e4d4a2992
first_build="$repo/research/paper/tmlr-build/build"

mkdir -p "$build/figures"
# Outputs of an earlier build are removed, so that no stale .aux or .bbl enters this one.
rm -f "$build"/main.{aux,bbl,blg,log,out,pdf,tex} "$build"/build.log
for f in tmlr.sty tmlr.bst fancyhdr.sty math_commands.tex; do
    if [ ! -f "$build/$f" ]; then
        if [ -f "$first_build/$f" ]; then
            cp "$first_build/$f" "$build/$f"
        else
            curl -fsSL "https://raw.githubusercontent.com/JmlrOrg/tmlr-style-file/$template_commit/$f" -o "$build/$f"
        fi
    fi
done
# The style files' sha256 at the pinned commit (the same as the first paper's copies).
(cd "$build" && shasum -a 256 -c - <<'SUMS'
816214ff5919aa457b6b443bee52b15d9561421417b7f8a50cc84651519f0002  tmlr.sty
306fd454cf40771bee01293eeb98d2c1cd5f4e11ed0cd7296b335f354fc45206  tmlr.bst
3d2922548e0e5f1a6c5676eda6ebb6dc20d7d305b4d8c2be5f1c833fb1084e6d  fancyhdr.sty
90473c4d0542070db244cea73ef962d6cddc5b2a746757e6a40ddf5fdfb90ba9  math_commands.tex
SUMS
)
cp "$repo"/research/paper-ii/figures/F*.pdf "$build/figures/"
cp "$here/references.bib" "$build/"

PYTHONDONTWRITEBYTECODE=1 "$repo/.venv/bin/python" "$here/check_bib.py" "$draft"
PYTHONDONTWRITEBYTECODE=1 "$repo/.venv/bin/python" "$here/md2tex.py" "$draft" "$build/main.tex"
if [ "${ENGINE:-tectonic}" = pdflatex ]; then
    latex=(pdflatex -interaction=nonstopmode -halt-on-error main.tex)
    (cd "$build" && { "${latex[@]}" && bibtex main && "${latex[@]}" && "${latex[@]}" && "${latex[@]}"; } > build.log 2>&1)
else
    (cd "$build" && tectonic --keep-intermediates --keep-logs main.tex > build.log 2>&1)
fi

# The page of each float, of the References heading, and of the last page, from the labels in main.aux; and a check
# that BibTeX's year letters (2026a, ...) are the draft's, from main.bbl and citekeys.json.
PYTHONDONTWRITEBYTECODE=1 "$repo/.venv/bin/python" - "$build/main.aux" "$build/main.bbl" "$here/citekeys.json" <<'PY'
import json, re, sys
bbl = open(sys.argv[2]).read()
letters = {key: letter for letter, key in re.findall(r"\\natexlab\{([a-z])\}\}\)\]\{([^}]+)\}", bbl)}
for form, key in json.load(open(sys.argv[3])).items():
    want = re.search(r"\d{4}([a-z])$", form)
    if (want.group(1) if want else None) != letters.get(key):
        raise SystemExit(f"BibTeX labels {key} {letters.get(key)!r}, the draft cites it as {form!r}")
labels = dict(re.findall(r"\\newlabel\{([^}]*)\}\{\{[^}]*\}\{([^}]*)\}", open(sys.argv[1]).read()))
for name in sorted((k for k in labels if k.startswith(("fig:", "tab:"))), key=lambda k: (k[:4], int(re.sub(r"\D", "", k) or 0))):
    print(f"{name:8s} page {labels[name]}")
print(f"References begin on page {labels['refsstart']}; the last page is {labels['docend']}.")
PY
