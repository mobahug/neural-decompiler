# AI reviews of the TMLR build and the supplement of paper II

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

## Review of the supplement (uncommitted builder, archive at `7dfc213`, 2026-10-21): NOT READY

Applied before the builder's first commit:
- **B1, B2:** the reviewer's tested patch to the patterns. The first name is replaced without `\b`, and the surname's and
  the user name's fragments are replaced too. The guard now checks for name fragments, so it sees what the full-name
  patterns missed.
- **S1:** the withheld files are tested before the builders, so all 81 are listed, and the builders are listed as
  excluded with their reason.
- **S2, S3:** the archive's README says what fails without the git history and the excluded files, and what
  "withheld" means.
- **S4:** left to the author: the answer sheet and the build README ask the author to check whether the repository's
  early commit hashes and name resolve publicly before submitting.
- **S5:** the archive was rebuilt at the final HEAD and scanned again.
- **NOTE:** N1 (truncated or split scratch paths are replaced), N4, N5 and N6 (the README) were applied. N2, N3 and N7–N9
  need no change.

The rebuilt archive (at `65386a1`; 1,428 files; 86.9 MB) has no hit for any name fragment, account fragment, e-mail
address or home path.

*This is an AI review (Claude), read-only. It is not human validation.*

**Scope.** What I reviewed:
- The uncommitted `research/paper-ii/tmlr-build/supplement.py` (sha256 9c23419d…). I diffed it against `research/paper/tmlr-build/supplement.py` (last changed in 8e571ba).
- Its output `build/supplement/supplement.zip`: 91,159,773 bytes, sha256 386742fc…1c9d, as declared.
- Both against HEAD `7dfc213`.

How I did it:
- I unzipped a copy in `<scratch>/review-supplement/` and extracted HEAD and `research/paper/` with `git archive`.
- I read the PDF's wording from `build/main.pdf`'s own text streams, and from `build/main.tex`.
- I scanned the names and contents of all 1,426 entries:
  - raw bytes, inflated PDF streams, PNG text chunks, SVG metadata, and base64 and hex encodings;
  - patterns for e-mail addresses, paths, URLs, hosts, tokens and session ids;
  - 46 five-letter fragments of the user name, the author's name, the account name and the computer name.
- I re-ran the builder in a fresh clone pinned at 7dfc213.
- I ran the default test tier on an isolated copy of the archive, with an empty, offline model cache. No model was loaded.
- I wrote no repository file, and every git call used `--no-optional-locks`.
- While I worked, other work moved HEAD to `65386a1` and left uncommitted edits in `tmlr-build/README.md` and `md2tex.py`. This review covers the 7dfc213 archive.

## Verdict: NOT READY

Two parts of the author's name are in plain text in the archive, and the builder's own guard cannot see either one. Both fixes are mechanical, and I tested them.

## BLOCKER

**B1. The author's first name appears in two files.**
- `research/paper-ii/tmlr-build/md2tex.py:297` (the `LEAKS` regex) and `research/paper-ii/tmlr-build/reviews.md:81` (a quoted copy of the first builder's `IDENTIFYING`) both now read `<user>|<author>|<account>|<name><author>|\b<first name>\b|…`.
- The first name is in plain text, right after the redacted parts.
- Why the build passed: in the text, the first name follows the "b" of `\b`. A word character therefore comes just before it, so the builder's `\b<first name>\b` rule cannot match. `IDENTIFYING` uses the same pattern, so the guard missed it too.

**B2. Six of the surname's seven letters appear in one file.**
- `experiments/101-read-component-intervention/evidence/confirm-launcher-review-2026-10-14/out/c_real_ops_production.json:70` reads `"trace": "<surname without its first letter>-<author>/.local/share/uv/python/…"`.
- A traceback was truncated in the middle of the home path. The rules for the full surname and the full user name cannot match the truncated text. Only the user name's second part was replaced.
- The sibling `c_real_ops_rehearsal.json:76` keeps `r<name>-<author>/…`, which is harmless.

**Fix for both (tested in a scratch clone at 7dfc213).** The patched builder is at `<scratch>/review-supplement/patched/repo/research/paper-ii/tmlr-build/supplement.py`; diff it against the repository's copy. It does three things:
1. It replaces the `\b<first name>\b` → `<name>` rule with two rules:
   - `[a-z]*<surname minus its first letter>` → `<name>`;
   - the bare first name, without `\b`, → `<name>`.
2. Before the rule for the user name's second part, it adds `[a-z]*<the surname's last four letters>-<the user name's second part>` → `<user>`.
3. It makes `IDENTIFYING` a case-insensitive list of fragments:
   - the first name;
   - the surname's first four letters, the surname without its first letter, and without its first two;
   - the user name's second part, its first five letters and the five letters from its second letter;
   - the account name's three five-letter pieces.

   On the current archive this list matches exactly the three leaking files and nothing else.

On 7dfc213 the patched builder gives sha256 ae74037e…. Only `md2tex.py`, `tmlr-build/reviews.md`, the two `c_real_ops_*.json` files and the three generated files change. The stricter guard passes, and a scan with all 46 fragments finds only common words. The uncommitted `md2tex.py` edit now in the working tree does not touch line 297.

## SHOULD

**S1. One withheld file is listed nowhere.**
- `research/paper/` has 81 tracked files, but the README says "80 files, also listed in `EXCLUDED.tsv`".
- `research/paper/tmlr-build/supplement.py` hits the `SELF` test before the `WITHHELD` test, so it is skipped without being listed.
- Fix: test `WITHHELD` first. The patch does this and lists 81.
- Once paper II's `supplement.py` is committed, `SELF` will skip it without listing it too. List the `SELF` files in `EXCLUDED.tsv` with the reason "supplement builder (holds the identifying patterns)".

**S2. "Running it" does not say what fails on this snapshot.** A bare `pytest` here gives 661 passed, 4 failed and 5 errors in 37 s. Add:

> This snapshot has no git history. A bare `pytest` passes 661 tests. Nine tests need what is not here:
> - **The git history:** `tests/test_readout_calibration.py` (5 errors, "must exist and be tracked and committed"), `tests/test_read_intervention.py::test_the_pinned_blobs_are_the_design_commits` and `tests/test_read_transfer.py::test_the_pins_cover_101s_modules_and_the_helpers_101_left_to_the_path_rule`.
> - **The excluded `experiments/023-block0-completion/exposed-cells.f64`:** `tests/test_readout_routing.py::test_experiment_023_inputs_verify_and_tampering_refuses`.
> - **The git-ignored `outputs/experiment-020/results.json`:** `tests/test_block0_completion.py::test_the_exposed_order_is_022s_canonical_calibration_order`.
>
> Some tools read git and cannot run here: the runners; `research/paper-ii/checks/check_paper_ii.py`, which uses `research/synthesis/checks/check_source_map.py`, whose `ROOT` is now `<REPO>`; and `research/paper-ii/figures/figure_data.py`. `make_figures.py` redraws the figures from `figure-data.json`.

**S3. The PDF and the archive differ on what is withheld.**
- The PDF says "An earlier study by the authors (withheld for anonymous review)". Yet the archive holds that study's records (Experiments 001–025), its claims C001–C003, the synthesis, the source map, the readiness memo and the research-state memo.
- What is actually withheld is `research/paper/`. None of its 81 files is archived, and the only identical content anywhere else is a 7-byte `.gitignore`.
- 64 lines in 24 archived files point into `research/paper/`. Examples:
  - `research/paper-ii/literature-review/review-2026-10-21.md` cites line ranges of the first review 25 times, as where works were "read in full text";
  - the research-state memo defines PAPER and LIT as those files;
  - `research/synthesis/README.md:24` links `../paper/README.md`;
  - drafts v0–v3 also point there.
- No archived file copies the manuscript or the literature review in substance (see N7).
- Fix: add to the README:

  > The PDF's "earlier study by the authors (withheld for anonymous review)" and "the project's earlier review" mean that paper's manuscript and literature review (`research/paper/`). The study's records, claims, synthesis, source map and memos are included. Paths into `research/paper/` point at withheld files.

  Optionally, set the `anonymous.json` replacement to "An earlier paper by the authors (withheld …)".

**S4. Commit hashes can lead back to the repository's public period. This needs the author's decision.**
- Withheld first-paper records say the GitHub repository was public and was found by search: `research/paper/paper-review-2026-09-30/format.md:113`, `research/paper/literature-review/review-2026-09-28.md:82` and `research/paper/tmlr-build/submission-checklist.md:33`.
- The archive has 111 distinct full commit SHAs. 65 are ancestors of `origin/main`, and 63 of those were committed by 2026-10-01.
- Some are recorded as remote heads: `c765148…` in `experiments/025-…/evidence/freeze-review-2026-09-26/REVIEW.md`, `6f72d7d…` in the 025 confirmation review and `d3ecbd6…` in the 025 lock review.
- The project name is also there: the README title "Neural Decompiler" and the package `neural_decompiler`.
- Public push archives (GH Archive, possibly Software Heritage) and stale search results name the repository and its account.
- Fix: before submitting, look up 2–3 of these SHAs and the project name.
  - If they resolve, either accept this as a preprint-like disclosure (TMLR allows preprints), or replace the full SHAs from before the repository went private with placeholders, with a mapping released after review.
  - The README's "withheld during review" holds only from the day the repository was made private.

**S5. Rebuild at the final HEAD.**
- HEAD 65386a1 adds `research/paper-ii/author-answers-2026-10-21.md` and `expert-review-packet-2026-10-21.md`, and changes the draft, the audit and the reviews.
- The answer sheet is blank now. Once filled in, it may name people.
- My quick scan of the 7 changed files found only the account name (2 lines) and one full scratch path. The builder already replaces both.
- Fix: commit everything, rebuild with the fixed builder, and repeat the 46-fragment scan on the final ZIP.

## NOTE

- **N1. A session id and truncated scratch paths survive.** Neither identifies anyone.
  - The session UUID `8109f22f-…` remains in `experiments/024-…/evidence/confirmation-review-2026-09-25/rguard.py` and `…/postinstall-review-2026-09-25/guard.py`. The path is split across two string literals, so the `<SCRATCH>` rule missed it.
  - Truncated `/private/tmp/claude-501/-Users-<user>-myprojects-neural-decomp…` and `…/-<HOME>-<REPO>/1e9b…` remain in 7 of 101's `c_real_ops_*`/`b_decide_battery` logs and JSON files (9 files with the two guards).
  - Optional rule: `/private/tmp/claude-\d+/[^\s"'\\]*` → `<SCRATCH>`.
- **N2.** The macOS temp directory `/private/var/folders/q_/…/T/` appears 222 times in 80 files. It identifies the machine, not a person.
- **N3.** UTC+3 commit-time offsets appear in 5 files, for example `research/paper-ii/figures/figure-data.json`. They are a coarse location hint.
- **N4. The README's placeholder list is slightly off.**
  - It lists `<repository link withheld>`, which is used 0 times.
  - It omits `<account withheld>` (2 uses in `md2tex.py`, where it changes the URL check) and `-<HOME>-<REPO>` (16 uses).
  - The anonymization also changed `ROOT` in `check_source_map.py` and `digest_investigation.py`. No file in `src/` or `tests/` was changed.
- **N5. Smaller README inaccuracies.** "101 and 102 also have a README" is misleading: 001–025 all have one, and 103–105 have none. Experiments 001–004 and `research/anomalies/` are not mentioned.
- **N6. Some binary arrays would fit.** All the arrays together would add about 73 MiB deflated, so as a set they do not fit. But 101's `stage1/states.f64` (2.8 MB deflated) and `exposed-cells.f64` (0.9 MB, which would fix one test) would fit. Include them, or write "which together do not fit".
- **N7. Quotes from the first paper are short.**
  - About 10 verbatim quotes from the first paper's statement, audit, TMLR README and literature review appear in: paper II's AI-use audit (3), its review (4), `research/paper-ii/reviews.md` (1), `tmlr-build/reviews.md` (1), `C004-draft-2026-10-14-review.md` (1) and the research-state memo (1, plus PAPER line citations).
  - 23 bibliography entries are verbatim from the first paper.
  - A 124-word run of protocol wording is reused in `research/paper-ii/literature-review/protocol-2026-10-21.md`.
  - The other overlaps are record quotations that the first paper itself took from the records.
  - Several things tie the archive to the first paper: "the canonical text of the TMLR build", "submission build", and the withheld paths and digests in `EXCLUDED.tsv`. They would identify the authors if that paper becomes public under their names during review.
- **N8.** `IDENTIFYING` checks raw bytes only. I checked the PDFs, PNGs and SVGs by hand, and they are clean.
- **N9. False positives.** The GitHub noreply address's numeric id appears by chance inside a float in `experiments/015-…/preregistration-lock.json`. "M1 MacBook Air" in `experiments/001-capital-recall/README.md:31` is generic hardware. The only e-mail-like strings are test addresses (example.com, example.invalid, `t@t`).

## Checks that passed

- **Digest and size:** sha256 matches the declared value. 86.9 MiB, 8.8 MB under 100 MB.
- **Reproducibility:** a fresh clone at 7dfc213 with the same builder, Python 3.12.13 and zlib 1.2.12 gives a byte-identical ZIP in 27 s.
- **ZIP metadata:** 1,426 entries, all under `supplement/`, with one timestamp and mode 0644. No comments, extra fields, directories, symlinks, duplicates, `.git` or `.DS_Store`.
- **Completeness:** 1,519 tracked files = 1,423 archived + 95 listed + 1 unlisted (S1), plus 3 generated files. Nothing untracked is included.
- **Integrity:**
  - 1,013 of 1,013 unmodified files are byte-identical to HEAD, including a 20-file random sample (seed 20261021).
  - All 410 rows of `MODIFIED.tsv` match, and each archived copy equals the replacements applied to HEAD. 10 sampled diffs show only placeholder changes.
  - All 95 rows of `EXCLUDED.tsv` match HEAD.
- **Replacement counts:** `<REPO>` 4,865, `<SCRATCH>` 980, `<user>` 155, `<HOME>` 135, `<account>` 10, `<author>` 7, `<email>` 5, `<name>` 5.
- **Anonymity, apart from B1 and B2:**
  - No full or accented name, account, user path, e-mail address, repository URL, host or computer name, token, or session/message id.
  - 0 hits in 31,073 base64 tokens, in hex encodings, in file names, and in the PDF's own text.
- **Traces:** all 40 paths traced by draft v3 are archived, except the withheld `research/paper/draft-v3-2026-09-30.md`.
- **README claims confirmed:** the date, the counts 410 and 15, the Python range, the pinned revisions (70M/160M in `src/neural_decompiler/models.py`, 410M in `experiments/103-…/run.py`) and the test tiers.
- **Test run:** the model cache stayed empty.
