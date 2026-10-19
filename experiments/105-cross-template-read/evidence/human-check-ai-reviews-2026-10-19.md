# Experiment 105: the AI reviews around the human linguistic check (2026-10-19)

Every text below is an AI review or advisory (Claude), not human validation. The human decisions are the user's,
recorded in `human-linguistic-check.json`. The round-1 advisory flags shown to the user were condensed by the assistant
from the AI implementation review of `151a7a2` and its re-check of `43643eb` (both verbatim in
`docs/superpowers/specs/2026-10-19-experiment-105-implementation-reviews.md`).

## 1. The linguistic advisory on the assistant's 16 alternates (first drafts), verbatim

*This is an AI advisory (Claude). It is advice only, not human validation.*

I read only the design file (§4 and the appendix). These verdicts are about language only.

- **401** (for 301): likely flag, rule 1. With "posed with", the "with" means "together with", so "posed with two lovely ___" strongly suggests people (ladies, models, or the dated noun "lovelies"). This is the same pull toward people that you flagged in 336, 342 and 349. Cures 301: yes, because intransitive "posed" needs no object. But it adds this new problem.
- **414** (for 314): borderline, rule 1 (adjective-level). Intransitive "baked with" is natural, and recipe numbers help ("two grated carrots/apples"). But "grated" still leans to mass nouns. Cures 314: partly. The objectless verb is fixed. The mass-noun lean is in the adjective and cannot be cured.
- **421** (for 321): clean. "Burned through two faulty fuses/batteries" is idiomatic, and the literal burning sense also works. "Faulty" fits things that get used up, and a repairman fits. Cures 321: yes.
- **429** (for 329): borderline (mild), rule 1. "Cycled through" wants a series (settings, modes, prototypes), and "usable" fits those only loosely. "Cycled" can also mean riding a bike. Cures 329: largely, since the object is no longer a container.
- **430** (for 330): borderline, rule 3. The cue blocks a plural "organics". But shopping talk ("splurge on organic") pulls "organic" toward a noun at least as strongly as 330 did. Cures 330: no. The problem is in the adjective and cannot be cured, and this frame does not weaken it.
- **436** (for 336): likely flag, rule 1. With a number, "paddled against two speedy ___" reads as racing rivals. The current/wind sense does not take a count, and "speedy currents" is odd. Cures 336: no. The pull toward rivals (animate) remains.
- **442** (for 342): clean. "Bumped against" is plain physical contact, and "imported" points to goods (cars, crates, vases). A dealer fits. Cures 342: yes. Nothing suggests a person as the object.
- **445** (for 345): likely flag, rule 3. "Guitarist" makes "electric" mean an electric guitar. "Fiddled with one electric" is then a complete phrase, so the noun reading gets stronger. Cures 345: no. The problem is in the adjective, and this frame makes it worse.
- **446** (for 346): likely flag, rule 1. The slang sense of "ripped" (muscular) remains. "Stepped toward two ripped ___" invites people (customers), even though a tailor suggests garments. Cures 346: no. The problem is in the adjective and cannot be cured.
- **449** (for 349): clean. "Brushed against two tangled nets/lines/ropes" is natural for a diver, with no sense of an opponent. Cures 349: yes.
- **450** (for 350): borderline, rule 1 (adjective-level). Bare attributive "filled" remains. The moving context ("filled boxes/crates") helps, and "slumped against" is natural. Cures 350: no. The problem is in the adjective and cannot be cured; the frame softens it slightly.
- **455** (for 355): borderline, rule 1 (adjective-level). Bare "coated" remains. "Physician" brings in the pharmacy term "coated tablets/pills", which softens it. Cures 355: no. The problem is in the adjective and cannot be cured, only softened.
- **458** (for 358): borderline, rule 3 (leftover issue). With "insist on", the "on" cannot move after the noun phrase, and "durable boots/tents" suits an outfitter. The weak noun reading "durables" remains. Cures 358: partly. The particle problem is fixed. The noun reading is in the adjective and cannot be cured.
- **462** (for 362): clean. "Strained against two loaded carts/pallets/crates" is natural, physical and inanimate, and a stevedore fits. Cures 362: yes.
- **467** (for 367): borderline, rule 1 (adjective-level). "Refined" still leans to mass nouns, but perfume-making gives natural count plurals ("two refined fragrances/accords/oils"). Cures 367: no. The problem is in the adjective and cannot be cured, only softened.
- **471** (for 371): borderline, rule 1, plus a smaller rule-3 issue. Surgery ("synthetic grafts/sutures/meshes") suggests the noun "synthetics" less than sewing did. But "operated with" prefers instruments or assistants, so the object feels slightly forced. Cures 371: partly. The occupation now fits, and the noun reading is weaker. A smaller noun-reading issue stays with the adjective.

**Notes**
- **Adjective-level problems:** in 430, 445, 446, 450, 455 and 467, the reason for the flag sits in the fixed adjective. The same is partly true for 414, 458 and 471. No alternate can cure these. Your choices there are to accept the remaining issue, or to decline the alternate. Declining brings in the next kept spare, which is unpaired and leaves the paired analysis.
- **Not judged:** tokenizer and prefix-token checks are left to `validate`. For example, it should check whether "guitarist", "perfumer", "outfitter" or "toyed" splits off a noun token.
- **Checked:**
  - All 16 alternates are six words long.
  - Each keeps its original preposition, so the preposition balance in §2 holds.
  - No occupation or verb phrase repeats. Only the head verb "stepped" recurs, with "across" in 334, which §4 allows.
  - No alternate reuses its paired frame's verb.

Summary: 4 clean (421, 442, 449, 462) / 8 borderline (414, 429, 430, 450, 455, 458, 467, 471) / 4 likely flag (401, 436, 445, 446).

## 2. The same advisor on the three rewrites (401, 436, 445), verbatim

The assistant rewrote three of the four likely flags; 446 was kept as drafted, since its issue sits in the fixed
adjective. The rewrites were shown to the user only after this second advisory.

*This is an AI advisory (Claude). It is advice only, not human validation.*

- **401** (for 301): clean. "Accessorize with" is standard fashion usage without an object. Accessories such as brooches and scarves are things you count, and "lovely" fits them; nothing points to people. Cures 301: yes. "Accessorized with pearls" is ordinary English, though a very strict reader might still fill in "[the outfit]".
- **436** (for 336): clean. "Benchmark against", common in tech without an object, takes software or hardware ("two speedy libraries/algorithms"). A reading with people (peers) is weak, and a programmer fits. Cures 336: yes. The textbook form is "benchmark X against Y", but phrasing like "benchmarked against numpy" is common.
- **445** (for 345): borderline, rule 3, a problem in the fixed adjective. The guitar sense is gone, and the cue blocks a noun "electric". But the British phrase "fiddled with the electrics" still pulls weakly toward a noun. Cures 345: no. The problem is in the adjective and cannot be cured. This frame is 345 again in near-synonyms ("handyman fiddled" ≈ "technician tinkered"), so if you flagged that reading in 345, it applies here unchanged.

Notes:
- **Tokenizer:** "accessorized", "benchmarked" and "handyman" may split into several tokens, for example " benchmark", " handy" or " hand". `validate` should confirm that p_c stays at 7 or below and check the prefix-token rule.
- **Mechanical checks pass:** all three are six words and keep their preposition. Their occupations and verb phrases stay unique, and none reuses its paired frame's verb ("planted", "docked", "rewired").
- **All 16 alternates:** combined with the earlier advisory, and with 446 kept as drafted, the count is now 6 clean, 9 borderline and 1 likely flag (446).

Summary: 2 clean (401, 436) / 1 borderline (445) / 0 likely flag.

(The runner's `validate` then found all 16 alternates eligible and fresh: `p_c` 7 for 401 and 445, 5 for 436.)

## 3. The integrity review of `human-linguistic-check.json` before its commit, verbatim

The review covered the file with sha256 `74463a1f…`. The assistant then applied its optional wording notes N1 and N2
(N3 needed no change: the three notes it names were shown to the user with the round-2 table) and re-ran the validator.
The committed file's sha256 is `a92a4f885338299381e33df67a13106a5fb115452f4e112de5920709f595cb61`. Only the `method`
and `instructions` strings changed; no decision, text or alternate did.

*This is an AI review (Claude), read-only. It is not human validation.*

## Verdict: COMMIT AS IS

Every recorded datum is exact: all 84 texts, the 19/65 decisions, the reasons and notes, the 16 alternates, and the verbatim quotes. The runner's validator accepts the file. The freeze choice, simulated with the runner's own eligibility and freshness checks, gives exactly the expected D₂ and C₂.

The findings below are optional wording notes. None of them changes a decision or the freeze's choice. If you apply any of them, re-run the validator before committing, because the freeze binds the file's sha256. The reviewed file's sha256 is `74463a1f6cb62699de3ff5396120ccda1a06e7f6ff756d7f317398da083c1c91`.

## Findings (all optional)

**N1. `method`: the round-1 parenthetical and "read".**
- The parenthetical lists 338 and 380 inside "19 with advisory AI flags". Those two had "(rewritten: clean)" notes, not flags.
- The facts say the user was *shown* the rows. "Read" claims slightly more, although 104's committed check used the same word.
- The shown flag texts are the assistant's condensations of those reviews, not verbatim quotes.
- Fix: replace `the user read the 84 rows (19 with advisory AI flags, from the AI implementation review of 151a7a2 and, for 338, 349, 371 and 380, its re-check of 43643eb)` with `the user was shown the 84 rows (19 with advisory AI flags and 2, 338 and 380, with \"(rewritten: clean)\" notes, condensed by the assistant from the AI implementation review of 151a7a2 and, for 338, 349, 371 and 380, from its re-check of 43643eb)`.

**N2. `instructions`: a design rule reads as part of the question.**
- "Each row is keep or flag, and a flag needs a reason." comes from the design, not from the question asked.
- Fix: append ` (design §4)` before the period, as 104's check cites its design.

**N3. `alternates_instructions` and `method`: content not in the facts given to me.**
- Two passages are not among the stated facts:
  - `alternates_instructions` says three notes accompanied the round-2 table: all 16 eligible and fresh; "(adjective)" marks an adjective-level problem; declining more than the nine kept spares would leave the freeze short.
  - `method` says "the advisory then re-rated the three rewrites".
- Their content is true:
  - the runner finds all 16 eligible and fresh;
  - there are exactly 9 kept spares;
  - every alternate keeps its row's adjective and preposition;
  - the table's advisories are on the final texts of 401, 436 and 445.
- Fix: none if the transcript shows these notes were displayed with the table; otherwise delete that clause.

**Informational (not about the file).** The freeze will change the planned D1/D2 split, as design §4 allows and as the freeze record will report:
- **Moved rows:**
  - into D1: 401, 430 and 436;
  - into D2: 315, 322 and 334.
- **Prepositions per half:** the planned 3/3 balance becomes:
  - D1: with 4, against 4, on 4, through 3, toward 2, across 1;
  - D2: across 5, toward 4, through 3, with 2, against 2, on 2.
- **C₂:** with 7 and toward 5, because spare 374 "played with" takes the place of 346 "hurried toward".

## Verification
1. **The 84 rows:**
   - Every `text` equals `text_of(ROWS[n])`.
   - Exactly 301, 314, 321, 329, 330, 336, 342, 345, 346, 349, 350, 355, 358, 362, 367, 371, 373, 378 and 382 are flagged; the other 65 are kept.
   - Each flag's `reason` is "AI flag upheld by the user: " plus its `ai_flag`, which equals the shown text character for character.
   - 338 and 380 are kept with `ai_flag` "(rewritten: clean)".
   - No other keys and no duplicate keys.
2. **The alternates:**
   - The keys are exactly the 16 flagged paired rows, and each `number` is the row plus 100.
   - Every text and advisory equals the round-2 table.
   - 446 is flagged with the reason "AI flag upheld by the user: " plus its advisory; the other 15 are kept.
3. **Verbatim quotes:** both questions, the round-1 note, both chosen options with their descriptions, all five other options, and the five pre-round drafts are all present exactly. The runner confirms the two replaced drafts' failures:
   - "lifeguard": `p_c` 8;
   - "nurse": a scored noun and an excluded prefix token.
   It also finds the three rewritten drafts eligible, so they were rewritten for linguistic reasons only.
4. **`experiment`, `kind`, `checker`, `date`:** "105", "human linguistic check", "mobahug (gaborulenius@gmail.com), the user", "2026-10-19". This matches 104's format.
   - The 1-space indentation matches 102's and 103's checks; 104 used 2 spaces.
   - The file ends with a newline.
5. **The validator** (the exact command) returns the decisions and the 16 alternates without an error.
6. **The freeze, simulated read-only.** I mirrored `freeze`'s loop with the real tokenizer, `candidate_frames` and G7 (48,389 executed sequences; ledgers 102: 12, 103: 11, 104: 6 authenticated):
   - All 100 candidates are eligible and fresh.
   - **D₂:** the 30 kept rows plus alternates 401, 414, 421, 429, 430 and 436.
   - **C₂:** the 26 kept rows plus alternates 442, 445, 449, 450, 455, 458, 462, 467 and 471, and spare 374 in row 346's slot (35 pairs).
   - Spares left: 375, 376, 377, 379, 380, 381, 383 and 384.
   - `check_frames` passes.
7. **The repository is unchanged:**
   - `git status --short` shows only `?? experiments/105-cross-template-read/human-linguistic-check.json`.
   - `git status --ignored` is identical before and after, and HEAD is still `187995d`.
   - The check file's and the runner's digests are unchanged, and no working-tree file is newer than the baseline.

Scratch files are in `/private/tmp/claude-501/-Users-gaborhorvath-ulenius-myprojects-neural-decompiler/1e9b7b17-f314-4497-8f93-aab17cd53f53/scratchpad/review105-check/`:
- `check_facts.py`
- `simulate_freeze.py`
- `check_drafts.py`
- `freeze_simulated.json`
- `freeze_logical.json`
