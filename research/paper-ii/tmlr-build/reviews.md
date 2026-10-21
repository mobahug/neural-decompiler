# AI review of the TMLR build of paper II

Every review here is an AI review (Claude), not human validation, recorded verbatim.

## Review of the build of draft v3 (uncommitted, at `bf5091d`, 2026-10-21): READY WITH CHANGES

Applied before the build's first commit:
- **SHOULD:** S1 (the dropped working note is declared in the README and the converter's docstring), S2, S4, S6 and S7
  (`anonymous.json`), S5 and S9 (the README), and S8 (the converter refuses an output with a name, a path, a `.md` file
  name or a commit-like string; tested with two injected strings).
- **S3:** option (b). The statement stays a footnote, as the first paper's TMLR notes give it, and the README says that
  it continues on page 2; this is to be revisited once the statement is final.
- **NOTE:** N1 (capitalized appendix titles), N2, N3, N6 (no dates in the PDF), N7, N8, N9 (`build.sh` checks BibTeX's
  year letters against `citekeys.json`), N10 (pinned style-file hashes, a clean build directory, and the README on
  Tectonic's bundle), N11, N12, N13 and N14 (the README).
- **Not applied:** N4 (the narrow column of Table 2), N5 (the source sentences under Tables 3–6), N15 and N16, which
  concern layout only.

After the fixes, the rebuild gives 23 pages, with no overfull box and no undefined reference, no creation date in the
PDF, and none of the replaced strings left in `main.tex`.

*This is an AI review (Claude), read-only. It is not human validation.*

**Scope.** I reviewed the uncommitted `research/paper-ii/tmlr-build/` folder (`build.sh`, `md2tex.py`, `check_bib.py`, `anonymous.json`, `citekeys.json`, `references.bib`, `README.md`) and its output in `build/` (`main.tex`, `main.pdf`, `main.log`, `build.log`, `main.bbl`, `main.aux`) against `research/paper-ii/draft-v3-2026-10-21.md` at `bf5091d`. I diffed the scripts against the first paper's `research/paper/tmlr-build/`. I extracted the PDF's text (23 pages, figure text included) with PDFKit, decompressed and scanned all 142 PDF streams, and rendered pages 1–7, 9, 10, 12–14, 17, 18, 22 and 23 to look at the layout. I wrote my own independent Markdown and LaTeX normalizer and ran a word-sequence diff. I ran `check_bib.py`, re-ran `md2tex.py`, and did a full pdfLaTeX rebuild, all in scratch. I checked every one of the 32 new bib entries against the arXiv API, with venues and pages against the ACL Anthology, PMLR, OpenReview and the venue pages. I also compared the style files with the upstream repository at the pinned commit. All scratch files and fetched records are in `/private/tmp/claude-501/-Users-gaborhorvath-ulenius-myprojects-neural-decompiler/1e9b7b17-f314-4497-8f93-aab17cd53f53/scratchpad/review-build/`. Nothing in the repository was changed (`git status`: only `?? research/paper-ii/tmlr-build/`). I did not review the draft's science, the figures' data, or TMLR policy beyond what the project's own records state.

## Verdict: READY WITH CHANGES

## BLOCKER

None. The PDF and `main.tex` contain no author name, user name, e-mail address, personal path, repository URL or branch name. No number differs from the draft. Every in-text citation resolves to the right work. The build is clean and reproducible.

## SHOULD

**S1. Part of the statement on AI tools is dropped and the README does not say so** (`md2tex.py` line 374; README step 3).
- **What:** The regex `^\*\*Use of AI tools.*?\.\*\*` removes the whole bold lead. That drops the draft's parenthetical: "(a draft: the parts of the audit's proposed statement that the records support whatever the author answers; the parts marked *pending* wait for the author's answers to the audit's questions, and the statement must not be frozen before then)".
- This is the only difference between draft and output that is not markup, a declared replacement, or the dropped header (39 tokens).
- **Fix:** Keep the drop, since it is internal working text, but declare it. In README step 3 and the `md2tex.py` docstring, write: "the statement on AI tools becomes an unmarked footnote headed **Use of AI tools.**; the draft's parenthetical working note in its bold lead is dropped."

**S2. A dangling reference to Table A1** (§1, after Table 1: "The labels are from the five final reports (Appendix A, Table A1).").
- **What:** The anonymous Appendix A has no Table A1.
- **Fix:** Add `"(Appendix A, Table A1)": "(Appendix A)"` to `anonymous.json` `in_text`. Tested in scratch: it occurs once and converts cleanly.

**S3. The AI-tools footnote does not fit on the first page** (PDF pp. 1–2; README step 3 says "an unmarked footnote on the first page").
- **What:** The footnote starts on page 1 and continues for 11 unmarked lines at the foot of page 2 (checked visually). The first paper's footnote fit on page 1.
- **Fix, either:**
  - (a) In `md2tex.py`, drop the `{\renewcommand{\thefootnote}{}\footnotetext{%s}}` line from `doc` and emit `\section*{Use of AI tools}` plus `ai_note` immediately before the `\FloatBarrier`/`\bibliography` block, where the TMLR template puts its unnumbered statements. Update the README to match.
  - (b) Keep the footnote and correct the README to "starts on page 1 and continues on page 2". Revisit once the statement is final.

**S4. The new Appendix A text says something §3 does not** (`anonymous.json` `sections.records`, PDF Appendix A).
- **What:** It says the repository holds "the AI reviews verbatim". §3 says the reviews are "verbatim for 102–105, condensed for 101's design, and for 101's plan and implementation only as their verdicts".
- **Fix:** Replace "and the AI reviews verbatim," with "and the AI reviews as §3 describes them," (tested in scratch).
- Also consider "withheld during anonymous review; an anonymized copy is provided as supplementary material" in place of "withheld … and provided as supplementary material".

**S5. The README is wrong about `check_bib.py`** (README step 2).
- **What:** The README says `check_bib.py` is "the first paper's, unchanged". It is not: the year regex takes a letter (`(\d{4})[a-z]?`), and the docstring gained two lines. The script's own docstring says so. The check also ignores the a/b/c letter, so the letter assignment is never checked.
- **Fix:** Write "(the first paper's, with one change: a year may carry a letter, as in 2026a, which the check ignores; BibTeX assigns the letters, and they are not checked here)".

**S6. Mentions of the earlier study that `anonymous.json` does not cover**
- **What:**
  - Table 2, row D: "Experiment 020's pool".
  - §4: "the 011 vector that 101 edits".
  - Both are the earlier study's experiment numbers. Reviewers cannot resolve them, and they tie this submission to the first paper.
  - Separately, "An earlier study by the authors (withheld for anonymous review) localized 70M's … L03.H04 …" says the two papers share authors and describes the earlier work specifically enough to find it.
- **Fix:**
  - Add `"Experiment 020's pool (101's calibration set)": "the earlier study's frame pool (101's calibration set)"` to `anonymous.json`.
  - Add `"the same read coordinate, the 011 vector that 101 edits,": "the same read coordinate that 101 edits,"`.
  - Both were tested in scratch; the second matches after unwrapping. Alternatively, explain both in the draft.
  - Before submission, settle the self-citation (already listed in the README). While the first paper is unpublished or anonymous, cite it as "Anonymous (2026)" and put its anonymized PDF in the supplement. Once it is public, cite it in the third person. The current form is safe only while that paper is itself anonymous.

**S7. One commit hash is left in Appendix B** (103 item: "the code fixes of `4177a69` (…)").
- **Identifying?** Not today, in my judgment:
  - `4177a69` (2026-10-18) is on no remote branch (`git branch -r --contains` returns nothing), and the repository is private.
  - The first paper's supplement design states "The history is not included", so nobody can resolve the hash during review.
  - It becomes a lookup key only if this history is pushed to a public repository while the paper is under review.
- It gives reviewers nothing, and the anonymous Appendix A already removed the other commits.
- **Fix:** Add `"the code fixes of \`4177a69\` (": "the code fixes of one commit ("` to `anonymous.json` (tested).

**S8. Nothing stops a later draft from leaking identifying text** (`md2tex.py`, before `OUT.write_text`).
- **What:** `anonymous.json` only guarantees that the listed strings occur. A later draft (the default input is "the newest draft") that adds a path, a commit or a name would pass silently.
- **Fix:** Before writing the output, raise `SystemExit` if `doc` matches any of:
  - the first paper's `supplement.py` `IDENTIFYING` regex (`gaborhorvath|ulenius|mobahug|gaborulenius|\bgabor\b`);
  - `/Users/|research/|experiments/|docs/superpowers|\.md\b|c004|github\.com/(?!TransformerLensOrg)`;
  - commit-like hex: `(?=[0-9a-f]*[a-f])(?=[0-9a-f]*\d)\b[0-9a-f]{7,40}\b`.
- On v3 the only hit is `4177a69`.

**S9. The README omits the paper's length** (README "What the build does not settle").
- **What:** The main text runs to about a quarter of the way down page 18, so about 17.2 pages. References are on pp. 18–22, the appendices on p. 23, and the PDF has 23 pages. The first paper's README recorded its length and noted that "A main text over 12 pages gets a longer review window at TMLR".
- **Fix:** Add a results line with these numbers, and list the length (and the footnote spill, S3) under "does not settle".

## NOTE

- **N1. Appendix titles are lowercase** ("A records", "B deviations, …"), following the draft. Capitalize them in the draft or in `md2tex.py`.
- **N2. Table captions sit directly on the top rule.** Table 2 is the most visible. Add `\vspace{3pt}` after `\caption{…}\label{…}` in `table()`.
- **N3. The pseudo-code is split across pp. 5–6** (after `att(h)`). Wrap the `alltt` block in `\noindent\begin{minipage}{\linewidth}…\end{minipage}`.
- **N4. Table 2's "used in" column is too narrow** (0.056 of the line width). It breaks "(MD-1)" into "(MD-" and "1)". Treat a parenthesized label as unbreakable in `min_fraction`, or set a floor for this table.
- **N5. Source sentences come loose from their tables.** "The table's values are from X's final report." follows Tables 3–6 in the text, but the tables float. Move these sentences into the captions.
- **N6. PDF metadata.** `/CreationDate` and `/ModDate` carry the build time zone (`+03'00'`). Author and Title are empty. Build with `SOURCE_DATE_EPOCH` and `FORCE_SOURCE_DATE=1`, or set `\pdfinfoomitdate=1` and `\pdftrailerid{}`.
- **N7. The logs contain personal paths.** `main.log` and `build.log` include `/Users/gaborhorvath-ulenius/...`. `build/` is git-ignored; keep the logs out of any supplement.
- **N8. Two errors in the `references.bib` header comment.** It says "the other 31"; there are 32 new entries. It also says the entries are "in the list's order", but `xu2026pattern` comes before `xu2026closure`.
- **N9. Nothing checks the a/b/c letters automatically.** I checked them by hand (see Checks that passed). An automatic check would compare each `\natexlab` letter in `main.bbl` with the letter in `citekeys.json`.
- **N10. `build.sh` hygiene:**
  - The curl fallback is unverified, and on a fresh clone it runs, because the first paper's `build/` is git-ignored. Pin the hashes:
    - `tmlr.sty` 816214ff5919aa457b6b443bee52b15d9561421417b7f8a50cc84651519f0002
    - `tmlr.bst` 306fd454cf40771bee01293eeb98d2c1cd5f4e11ed0cd7296b335f354fc45206
    - `fancyhdr.sty` 3d2922548e0e5f1a6c5676eda6ebb6dc20d7d305b4d8c2be5f1c833fb1084e6d
    - `math_commands.tex` 90473c4d0542070db244cea73ef962d6cddc5b2a746757e6a40ddf5fdfb90ba9
  - The default Tectonic engine may download its own bundle.
  - `build/` is never cleaned, so stale style files persist. A stale `.bbl` also caused a first-pass "Citation `lieberum2023does` undefined" in `build.log`; it resolved in the final pass.
- **N11. Leftovers in `md2tex.py`.**
  - `ANONYMOUS` and `PART_ROWS` are dead code, and the docstring still names `ANONYMOUS`.
  - When Appendix A is replaced, the A1-style figure and table renumbering is never emitted. This is harmless in v3 but would misnumber floats in a later appendix.
- **N12. Two-author citations render with "&"** (`tmlr.bst`), for example "Rivière & Trott (2026)", where the draft writes "and". The first paper's README noted this; this one should too.
- **N13. "This folder only converts it" is not quite true.** `anonymous.json` adds new prose (the Appendix A paragraph), which needs review as content.
- **N14. The earlier review is "withheld", but the planned supplement would include it.** The PDF says the earlier literature review is "withheld for anonymous review". A supplement that is "an anonymized copy of the repository" would include `research/paper/`. Reconcile this when the supplement is built. The PDF already cites "supplementary material" 8 times.
- **N15. Minor layout warnings.**
  - 3 underfull vboxes (pp. 4, 10, 16), plus stretched list spacing on p. 7.
  - 1 harmless hyperref warning: "Ignoring empty anchor", from the unmarked footnote.
- **N16. Some lines lose their spaces in text extraction.** PDFKit merges the words on a few tight lines: the first footnote line on p. 2, and the second line of Appendix A. The rendered pages look fine.

## Checks that passed

- **Anonymity:**
  - Patterns searched: mobahug, gabor, horvath, ulenius, gmail, `/Users`, neural-decompiler, c004, `research/`, `experiments/`, `superpowers`. Zero hits in `main.tex`, `main.bbl`, the 23-page PDF text (figure text included) and the 142 decompressed PDF streams.
  - PDF `/Author()` and `/Title()` are empty.
  - The 5 figure XObjects carry relative `PTEX.FileName` values and Matplotlib-only info dictionaries.
  - The PDF has 55 distinct links: arXiv 39, ACL Anthology 12, transformer-circuits 2, Alignment Forum 1, github.com/TransformerLensOrg 1.
  - The header ("Draft v3 … Internal", branch name) is dropped. No hidden comment survives.
  - The 5 declared `in_text` replacements fired 9 times (1, 1, 1, 5, 1). Appendix A is replaced.
- **Fidelity:**
  - Word diff: draft 10,702 tokens, TeX 10,663. There is 1 difference beyond markup and declared replacements (S1).
  - The 1,206 numeric tokens are identical and in the same order.
  - Structure matches: 14 sections, 52 list items, 39 table rows across 6 tables, 5 figures, 11 captions, 25 pseudo-code lines, 7 of 7 quotation pairs, all apostrophes, 4 of 4 italic spans, 74 of 74 bold spans (plus 38 bold header cells).
  - Figure and table numbers in `main.aux` match the draft: Figures 1–5, Tables 1–6.
  - The 5 figure PDFs are byte-identical to the committed `figures/F*.pdf`.
- **Citations:**
  - `main.tex` has 67 citation commands; all 55 keys are used, and none is unknown.
  - All 55 in-text forms match their bib entry (first author, number of authors, year) and their `main.bbl` label.
  - Xu letters in `main.bbl`: a = Closure-Validated, b = Pattern Selectivity, c = Spectral Probe-Circuits. They render as "Xu, 2026a;b", "2026b" and "2026c", as the draft labels them.
- **Bibliography:**
  - `check_bib.py`: "checked 55 references and 55 in-text forms: PASS".
  - The 23 reused entries are verbatim from the first paper; 32 are new.
  - All 32 new entries match the arXiv API: title, the full author list in order, and year.
  - Pages and venues match the publisher records for 9 entries: ACL Anthology for Boguraev, Clark, Haklay, Kumon, Lakretz, Vig, Voita and Rivière (TACL 14, pp. 936–959, DOI), and PMLR 235:14035–14059 for Friedman.
  - Venues confirmed for 4 more: Shao (COLM 2026) and Wu (ICML 2026 MI workshop) on OpenReview; Wang & Veitch on the ICLR 2025 blog list; Leavitt & Morcos on the ML-RSA 2020 accepted papers.
  - Venues supported by arXiv comments for 4 more: Bhaskar, Merullo, Prakash, Tigges.
  - Of the reused entries, 17 have an arXiv record. 15 match exactly. Biderman differs only in a first-name form; Vaccaro's title differs from arXiv but matches PMLR v306 (pp. 172351–172364).
- **Build:**
  - Final log: 0 overfull boxes, 0 undefined references or citations, 0 missing characters. BibTeX: 0 warnings. The template's T1 Latin Modern fonts are used.
  - The 4 style files have the same sha256 as the first paper's copies and as upstream JmlrOrg/tmlr-style-file at `7bf90efe3a0d` (fetched to scratch to compare). No record in the first paper's build states these hashes.
  - With the first paper's files present and `ENGINE=pdflatex`, `build.sh` makes no network access.
  - The current scripts reproduce `main.tex` byte-identically. A scratch pdfLaTeX rebuild gives 23 pages, References from p. 18, an identical `main.bbl` and identical extracted text.
- **README:** The remaining claims hold: the folder builds the newest draft, the style files are copied with a fetch fallback, the conversion steps are as described, the figures are vector PDFs, the compile engines are as stated, `build/` is git-ignored, and the "does not settle" items are listed. The exceptions are S1, S3, S5, S9 and N13.
