# TMLR build of paper II

This folder builds a paper II draft (by default the newest `research/paper-ii/draft-v*.md`) in the mandatory TMLR
template, as an anonymous PDF. It is adapted from the first paper's build (`research/paper/tmlr-build/`). The Markdown
draft stays the canonical text, and this folder converts it; the one piece of new prose is the anonymous paragraph that
replaces Appendix A (in `anonymous.json`), which was reviewed as content. The PDF is a draft: the statement on AI tools
still carries the parts marked as pending the author's answers to the AI-use audit (`../ai-use-audit-2026-10-21.md`,
§9), and no human expert has reviewed the work. The build had an AI review (Claude), recorded in `reviews.md` beside
this file; it is not human validation.

## What it does

`build.sh [draft.md]` runs these steps.

1. **The TMLR style files** (`tmlr.sty`, `tmlr.bst`, `fancyhdr.sty`, `math_commands.tex`, from JmlrOrg/tmlr-style-file
   at commit 7bf90efe3a0d, Apache 2.0) are copied from the first paper's build folder, where they were fetched on
   2026-09-30, and fetched from that commit only if that folder lacks them (on a fresh clone, where the first paper's
   `build/` is absent). Either way their sha256 is checked against the values in `build.sh`. Outputs of an earlier
   build are removed first.
2. **`check_bib.py`** is the first paper's, with one change: a year may carry a letter, as in 2026a, which the check
   ignores (BibTeX's year field has none). It checks that every entry of the draft's reference list has one entry in
   `references.bib` with the same year, title and author surnames in order, and that every in-text form in
   `citekeys.json` names a key.
3. **`md2tex.py`** converts the draft into the anonymous version:
   - the internal header and every hidden trace are dropped;
   - the statement on AI tools becomes an unmarked footnote headed **Use of AI tools.**, and the draft's working note in
     its bold lead (that it is a draft, and what the pending marks mean) is dropped;
   - the fenced pseudo-code of §2 is set in an `alltt` block kept on one page;
   - Appendix A (the repository's paths and commits) is replaced by a paragraph without them, and the other mentions of
     the repository, of the authors' earlier paper and its experiment numbers, and of a commit are replaced as
     `anonymous.json` lists (each must occur, so that a change of the draft is noticed);
   - the output is refused if it still contains a name, a personal path, a repository path, a `.md` file name or a
     commit-like string;
   - each in-text citation becomes a natbib `\citealp` inside the draft's own parentheses (or `\citet` for the form
     "Author (Year)"), and the references come from `references.bib`, set by the template's `tmlr.bst`, which writes
     two-author citations with "&" where the draft writes "and";
   - figures use the vector PDFs drawn beside each PNG; tables are set in `\footnotesize`, the sentence naming a
     table's source record moves into its caption, and an uncaptioned table stays in the text; the PDF carries no
     creation date.
4. **It compiles,** with Tectonic by default (which may fetch its own TeX bundle), or with `ENGINE=pdflatex`
   (pdfLaTeX and BibTeX from the `PATH`, the engine the template targets). It then checks that BibTeX's year letters
   (Xu 2026a, 2026b, 2026c) are the ones the draft uses, and prints the page of each float, where the references begin
   and the last page.

The output goes to `build/`, which git ignores; its logs contain local paths and are not part of any supplement. With
the first paper's TinyTeX:

```bash
PATH="$HOME/Library/TinyTeX/bin/universal-darwin:$PATH" ENGINE=pdflatex research/paper-ii/tmlr-build/build.sh
```

## The supplement

`supplement.py` (adapted from the first paper's) builds `build/supplement/supplement.zip`: every tracked file at
`HEAD`, apart from the binary arrays (TMLR's 100 MB limit) and `research/paper/` (the authors' earlier paper and its
literature review, which the anonymous PDF calls withheld), with the strings that identify the author, the account or
the machine replaced by placeholders; it stops if any is left. It writes `SUPPLEMENT-README.md`, `EXCLUDED.tsv` and
`MODIFIED.tsv` into the archive. For `7dfc213` it gave 1,426 files, 86.9 MB. Run it from the repository root:

```bash
.venv/bin/python research/paper-ii/tmlr-build/supplement.py
```

## The result for draft v3

23 pages: the main text runs to about a quarter of page 18 (about 17 pages), the references fill pages 18–22, and
the appendices page 23. The first paper's records note that TMLR reviews a main text of up to 12 pages in 2 weeks and a
longer one in 4 weeks (`research/paper/paper-review-2026-09-30/format.md`, line 28).

## The result for draft v4

29 pages: the main text runs to page 22, the references begin on page 23, and the appendices follow them. In v4's
Markdown, Table 2's block sits after the pseudo-code, so that the unbreakable pseudo-code is set before LaTeX places the
table; the build log has no overfull box. The converter is unchanged.

## What the build does not settle

- The statement on AI tools, which waits for the author's answers (the audit's §9). In v3 it started as a footnote on
  page 1 and continued on page 2; in v4 it sits on page 2.
- The length: about 17 pages of main text for v3, about 22 for v4.
- How the anonymous version refers to the first paper. It says "an earlier study by the authors (withheld for
  anonymous review)" and describes that study's findings. While the first paper is itself unpublished or anonymous,
  "Anonymous (2026)" with its anonymized PDF in the supplement is one option; once it is public, it should be cited in
  the third person.
- Whether the supplement should withhold more of the earlier study (its synthesis and experiment records are
  included, because 101 builds on them).
- Whether the repository's public period identifies the authors: the supplement keeps full commit hashes, some from
  before the repository was made private, and the project's name. The author should look up a few of them before
  submitting (the supplement's AI review, S4).
- The authors' names and the de-anonymized version.
