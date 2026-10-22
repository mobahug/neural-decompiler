# Paper II: the read-discovery series (Experiments 101–106)

The second paper of the project. The first paper reports Experiments 005–025 (`research/paper/`); its records and
submission build are unchanged.

- `draft-v0-2026-10-21.md`: the first draft, written by the assistant (Claude) from the committed records of
  Experiments 101–105, with each record-based statement traced in a hidden comment. Internal; not for circulation.
- `draft-v1-2026-10-21.md`: v0 plus Table 1 (every preregistered label of 101–105) and Figures 1–4.
- `draft-v2-2026-10-21.md`: v1 plus Table 2 (the frame sets), MD-1's and MD-2's rules as pseudo-code, and who set the
  rules on which data (§2).
- `draft-v3-2026-10-21.md`: v2 plus the protocol and data timeline (Figure 2), 101 and 102's 70M battery as background
  (§4), 101's and 102's statistics, the related work from the targeted literature search (§11), the review exceptions
  the records show (§3, Appendix B), and the statement on AI tools from the audit's proposal, with the parts that wait
  for the author's answers marked pending.
- `draft-v4-2026-10-22.md`: v3 plus Experiment 106, the position test (a new §9 with Table 7 and Figure 6, 106's rows in
  Tables 1 and 2, and the statements that change with it); the sections after §8 are renumbered. The author's answers of
  `12726d6` are not yet folded into the statement on AI tools.
- `literature-review/`: the targeted literature search for this paper: its protocol (committed before any search
  result was read), the review, and the read-only AI verification pass with its corrections.
- `ai-use-audit-2026-10-21.md`: the read-only audit of the statement on AI tools against the records, with the
  questions only the author can answer (§9); `ai-use-audit-review-2026-10-21.md`: its AI review and re-check by
  separate agents of the same session, verbatim.
- `author-answers-2026-10-21.md`: a blank answer sheet for the audit's 15 questions and the decisions before any
  submission (venue, length, the first paper's citation, the expert review, pushing).
- `expert-review-packet-2026-10-21.md`: what to send a human expert reviewer, with the questions where an expert's
  judgment matters most.
- `figures/`: the figures, drawn only from committed records (`figure_data.py` extracts each value with its source;
  `make_figures.py` draws them; `README.md` lists the provenance).
- `checks/check_paper_ii.py`: the project's trace checker applied to the drafts (quotes, traces, commits, labels).
- `tmlr-build/`: the anonymous build in the TMLR template (`build.sh`; see its README) and its AI review.
- `reviews.md`: the AI reviews of the drafts, by separate agents, verbatim.

Status: a draft. No human expert has reviewed the work, and no claim is registered by it (C004 remains a draft awaiting
the author's decisions; C002 and C003 are unchanged). The statement on AI tools cannot be finished until the author
answers the audit's questions, and must not be frozen before then. Every review here is an AI review, not human
validation.
