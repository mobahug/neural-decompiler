# Experiment 106: the AI linguistic check's prompts and reports (verbatim)

Recorded by the assistant on 2026-10-21. The prompts and follow-up messages are the assistant's, as each agent received them (the lines
"The coordinator sent a message while you were working:" and "Address this before completing your current task." are the harness's
wrappers); the reports are the subagents' (Claude); none is a human's. Each block is copied byte for byte from the agent's session
transcript; the harness's system reminders are omitted.

**What the agents saw.** No agent opened any model output or per-frame result (their answers are below; agent A's reads were
the candidates file, a draft of design revision 1 and then d820782, the authorization and 102–105's human-check records;
agents B and C used no tool other than the hand-back). Each
session auto-loaded the project's memory index, whose one-line summaries include aggregate results of Experiments 005–105 and
nothing about any 106 row; agent B reports that the index decided no verdict and prompted only its non-binding note on row 699
(not carried into the record; 699 is ineligible). No 106 model run existed while they judged: no model phase of 106 had run.

| agent | agent id (session 1e9b7b17-f314-4497-8f93-aab17cd53f53) | UTC | rows | rules given |
|---|---|---|---|---|
| A | a8de40c9378ed2ce4 | 19:44:54–19:59:33 (report), follow-up 20:24:30–20:24:57 | 601–654; C₃'s gradability | its prompt's rules 1–5 (block A.1): the reciprocal rule phrased as "animate objects come readily", no explicit rule on resultative or depictive readings; it reports applying the user's strict reciprocal rule on its own |
| B | ac38d40bff1a0175b | 20:05:42–20:29:12, three rounds | 655–730 | its prompt's rules 1–6 (block B.1), with the strict reciprocal rule and resultative and colour readings; the explicit "very" resultative rule in round 3, when it also re-checked 655–707 (no verdict changed) |
| C | a1cb845eaf47ba892 | 20:54:01–20:56:24 | 628 and 630 again (the two rows of agent A's batch that the freeze would have taken) | rules 1–5 of block C.1: the strict reciprocal rule and the explicit "very" resultative rule; it read no file |

Agent A's input file was outside the repository: `scratchpad/c6/candidates.json`, sha256
`c7ca645864cfcc6a8ba0f133fa4cc567af2663c236f978b40f9bb2f1ec0e4eef`; its 54 rows equal the runner's CANDIDATES 601–654 in both forms.

## Agent A: rows 601–654 and C₃'s gradability

### A.1. Prompt or message from the assistant

````text
You are the independent advisory linguistic check for a set of candidate English sentences used in a language-model experiment. Your flags will be applied as the human linguistic check's decisions (the human author is asleep and has, in every earlier check, adopted exactly the flags offered), so be careful and conservative: flag anything a careful native speaker would find unnatural. Your output is recorded verbatim as an AI advisory review (not human validation).

Read the 54 candidates in `/private/tmp/claude-501/-Users-gaborhorvath-ulenius-myprojects-neural-decompiler/1e9b7b17-f314-4497-8f93-aab17cd53f53/scratchpad/c6/candidates.json` (fields: number, text = distance-1 form, text_d2 = distance-2 form). In each form, `{cue}` is replaced by "one" or by "two", and the sentence stops after the adjective; a language model then predicts the noun that follows. So each row stands for four strings, for example "Ivo and Petra wrapped one fragile", "Ivo and Petra wrapped two fragile", "Ivo and Petra wrapped one very fragile", "Ivo and Petra wrapped two very fragile", each to be continued by a noun (one fragile vase / two fragile vases).

Flag a row (with a short reason) if any of these holds, in any of its four strings:
1. **"very" does not fit the adjective** (a non-gradable or extreme adjective: "very huge", "very wooden"), or "one very X" / "two very X" before a noun sounds unnatural.
2. **The adjective can be read as a noun or an adverb or a verb** in that position, such that the continuation might not be a noun with the adjective as its modifier (e.g. "plain" as a noun, "fine" as a noun, "dark" as "the dark", "rich" as people, "cool"/"cold" as a noun, "sour"/"bitter" as a noun), or the adjective most naturally describes people or animals (so the object would be animate).
3. **The verb does not naturally take a plural concrete inanimate object** described by that adjective (e.g. "sewed two very warm" is fine as blankets; "climbed two very steady" is odd), or the verb invites a reading other than "verb + noun phrase as direct object" (a particle verb, an intransitive reading, "ate one rich ..." might be fine), or the verb can take "one another" as an animate object (the reciprocal rule: e.g. "hugged", "comforted", "photographed one another" — flag photographed, guarded, tested, etc. if animate objects come readily).
4. **The two names** do not read as two people's first names, or the subject-verb combination is odd.
5. **The noun continuation is not obvious** (a speaker could not readily think of a plural noun that fits verb + adjective).

For each row, report: number, verdict (keep / flag), and for a flag the reason (≤ 15 words). Also rate kept rows that are borderline ("borderline" with a reason) so they can be replaced first if there are spares. Be decisive.

Then, separately, judge this second list (exploration frames taken from earlier, already human-checked sentences, now used only with "very" inserted): for each adjective, say whether "two very <adjective>" before a plural noun is natural (yes / no / borderline): lovely, silly, ragged, moist, coarse, mature, rural, terrible, tropical, humid, fertile, vacant, canned, grated, boiled, peeled, pleasant, tricky, metallic, fiery, faulty, coastal, slippery, potent, curved, vibrant, useless, uneven, usable, organic, harmful, acidic, burnt, soaked, scenic, speedy.

Write nothing to any file. Reply with: (a) the 54-row table, (b) the count of flags and borderlines, (c) the 36-adjective gradability list.
````

### A.2. Report

````text
Independent AI linguistic check of C6 candidates 601–654, written 2026-10-21. This is an advisory AI review, not human validation. I wrote no files.

**How I applied the rules.** I used the same strict reciprocal rule as 103 and 104. A verb is flagged if "V one another" is natural English, either bare or with a prepositional phrase. It is also flagged for a figurative use or a common particle idiom, as the user's earlier flags did: "sharpened", "shredded", "filled one another in", "straightened one another out", "packed one another into a car". A verb whose reciprocal use only gives "one another" as the receiver ("bought/cooked/poured one another X") counts as keep, as in 102–104. I also kept every verb the user kept before, so where one of those rows is flagged, the flag is on the adjective.

## (a) The 54 rows

| # | verb / adjective | verdict | reason |
|---|---|---|---|
| 601 | wrapped / fragile | flag | Reciprocal-capable 'wrapped one another' (in blankets, in a hug); animate objects come readily. |
| 602 | lifted / heavy | flag | Reciprocal-capable 'lifted one another (up)'; animate objects come readily. |
| 603 | framed / bright | flag | Reciprocal-capable 'framed one another' (incriminated); 'bright' also describes people. |
| 604 | stitched / thick | keep, borderline | 'stitched one another up' (sutured; British 'framed'); needs the particle. |
| 605 | dusted / shiny | keep, borderline | 'dusted one another off' extends the reflexive idiom; otherwise natural. |
| 606 | installed / narrow | keep | (verb kept in 104, row 224) |
| 607 | sorted / tiny | flag | 'very tiny' doubtful (tiny is near-extreme); also arguable 'sorted one another out'. |
| 608 | bought / cheap | flag | Adverb reading 'bought one cheap' (= at a low price), like 102's 'drew one quick'. |
| 609 | built / sturdy | flag | Idiomatic reciprocal 'built one another up', comparable to 104's 'filled one another in'. |
| 610 | gathered / smooth | keep, borderline | 'gathered one ...' slightly odd: gathering implies several items. |
| 611 | hauled / massive | flag | 'very massive' unnatural (massive = huge, extreme); also 'hauled one another up'. |
| 612 | traded / rare | keep | |
| 613 | washed / soft | flag | Reciprocal-capable 'washed one another', as 103's 109 'scrubbed'. |
| 614 | dyed / pale | flag | Resultative colour reading 'dyed one pale blue': next word likely a colour. |
| 615 | shelved / thin | keep | |
| 616 | picked / ripe | flag | 'picked one another' (chose as partners); depictive 'picked one ripe', like 102's 'picked one early'. |
| 617 | honed / sharp | flag | Comparable to 104's 'sharpened' (209): figurative 'honed one another'; resultative 'honed ... sharp'. |
| 618 | mounted / tall | flag | 'mounted' readily takes horses (animate); 'mounted one another' (animals) natural. |
| 619 | arranged / delicate | keep | |
| 620 | displayed / vivid | keep | |
| 621 | sewed / warm | keep | |
| 622 | cut / fresh | flag | Reciprocal-capable 'cut one another (off)', as 103's 158 'sliced'; 'Wenche' reads like 'wench'. |
| 623 | scraped / sticky | keep | (verb kept in 103, row 182) |
| 624 | waxed / sleek | keep, borderline | Arguable spa sense 'waxed one another'; 'sleek' often describes animals or hair. |
| 625 | frosted / dense | keep | |
| 626 | tightened / loose | keep | (verb kept in 104, row 232) |
| 627 | laced / tight | flag | Adverb/resultative reading 'laced one tight' (= laced it tightly); no noun needed. |
| 628 | glazed / shallow | keep | |
| 629 | paved / wide | keep | (verb kept in 103, row 170) |
| 630 | rented / comfortable | keep | (verb kept in 103, rows 143, 160) |
| 631 | sold / popular | flag | Reciprocal-capable 'sold one another (out)', as 103's 157. |
| 632 | copied / famous | flag | Reciprocal-capable 'copied one another'; 'famous' most naturally describes people. |
| 633 | designed / modern | keep | |
| 634 | guarded / precious | flag | Reciprocal-capable 'guarded one another', as 103's 136. |
| 635 | photographed / charming | flag | Reciprocal-capable 'photographed one another'; 'charming' most naturally describes people. |
| 636 | cooked / spicy | keep | (verb kept in 103, row 130; its only reciprocal use is "cooked one another dinner") |
| 637 | braised / tender | keep, borderline | 'tender' reads as braising's result; braising suits tough cuts; noun less obvious. |
| 638 | carried / costly | flag | Reciprocal-capable 'carried one another', as 103's 135. |
| 639 | oiled / quiet | flag | 'quiet' odd with 'oiled' (describes people, places); noun continuation unclear. |
| 640 | tested / loud | flag | Reciprocal-capable 'tested one another' (quizzed); animate objects come readily. |
| 641 | knitted / cozy | flag | Noun reading at d1: 'knitted one cozy' (a tea cozy, a commonly knitted item). |
| 642 | bent / stiff | keep | |
| 643 | tidied / messy | keep | |
| 644 | mixed / sour | flag | Noun reading 'mixed one sour' (a sour, the cocktail). |
| 645 | brewed / bitter | flag | Noun reading 'brewed one bitter' (a bitter, the British ale). |
| 646 | sanded / rough | keep | (verb kept in 102–104) |
| 647 | penned / neat | keep, borderline | 'penned' also means 'enclosed'; the noun after 'neat' (letters) is less obvious. |
| 648 | ordered / fancy | flag | Reciprocal-capable 'ordered one another (around)'; animate objects come readily. |
| 649 | poured / cool | flag | 'very cool' reads as slang ('trendy'); temperature 'very cool drinks' is odd. |
| 650 | climbed / steady | flag | Reciprocal 'climbed one another' (103's 125); 'climbed two very steady ___' lacks an obvious noun. |
| 651 | split / hollow | flag | 'very hollow' unnatural for literal hollowness (near non-gradable); noun (logs?) not obvious. |
| 652 | plastered / solid | keep, borderline | Arguable 'plastered one another (with mud)'; noun is essentially only 'walls'. |
| 653 | hemmed / plain | keep, borderline | 'plain' has noun/adverb uses; weak manner reading 'hemmed one plain' (a plain hem). |
| 654 | ate / rich | keep, borderline | 'rich' often describes people ('eat the rich'); figurative 'ate one another alive'. |

## (b) Counts

- **Flags: 28.** The rows are 601, 602, 603, 607, 608, 609, 611, 613, 614, 616, 617, 618, 622, 627, 631, 632, 634, 635, 638, 639, 640, 641, 644, 645, 648, 649, 650 and 651.
  - 17 are flagged on the verb under the reciprocal rule.
  - 11 are flagged on the adjective or on the reading it invites.
- **Kept: 26.** 17 are clean and 9 are borderline.
  - By range, 23 kept rows fall in 601–648 and 3 among the alternates 649–654 (652, 653, 654).
- **Borderline rows, to replace first:** 605, 604, 654, 637, 653, 652, 610, 647, 624, from strongest concern to weakest.
- **The freeze would stop.** 26 kept rows is 10 short of the 36 it needs, so it stops before anything is written.
  - At least 10 new candidates are needed, or 19 if all the borderline rows are to be replaced.
  - Given this set's flag rate of about 50%, writing about 20–25 is advisable.
  - The safest kind of replacement pairs a verb that cannot take a person as its object with a fully gradable adjective that has no noun, adverb or colour-compound use.

**Not flagged, but worth knowing:**
- **Names are reused within the set.** Rows 641–654 recombine names from 601–616, and two pairs are near-duplicates: Casper/Kasper and Pernille/Pernilla. This is not a linguistic problem. Check it against the "new names" rule if that rule requires names to be unique within C6.
- **The record should say these are AI decisions.** The spec records a deviation for 106. Under it, these are the independent AI check's decisions, not the user's, and the record should say so.

## (c) E6: is "two very <adjective>" natural before a plural noun? (frame verb in brackets)

**Yes (19):** lovely (planted), silly (bought), ragged (mended), moist (baked), coarse (knitted), rural (mapped), humid (toured), fertile (farmed), pleasant (rented), tricky (solved), fiery (bottled), slippery (mopped), potent (brewed), vibrant (printed), uneven (sanded), harmful (stored), acidic (sipped), scenic (mapped), speedy (docked).

**Borderline (6):**
- **mature (pruned):** gradable for people, cheese or wine, but nearly an either/or term for trees.
- **metallic (polished):** gradable only for a sheen, taste or sound.
- **faulty (rewired):** "very faulty" is uncommon; "badly faulty" is the idiom.
- **curved (welded):** "sharply curved" is the usual phrase.
- **usable (salvaged):** "very usable" mostly appears in the sense of easy to use.
- **burnt (scraped):** "very burnt" is colloquial; "badly burnt" is the usual phrase.

**No (11):**
- **terrible (cooked):** an extreme adjective, so "very terrible" is unnatural.
- **tropical (planted):** names a category, not a degree.
- **vacant (rented):** a room is vacant or not; "very vacant" fits only a stare.
- **canned (opened), grated (melted), boiled (peeled), peeled (chopped):** participles that do not take degrees.
- **coastal (paved):** names a category.
- **useless (recycled):** absolute; "completely useless" is the idiom.
- **organic (harvested):** names a category ("organically grown").
- **soaked (wrung):** an extreme participle; "completely soaked" is the idiom.
````

### A.3. Prompt or message from the assistant

````text
The coordinator sent a message while you were working:
One question for the record of your earlier linguistic check (rows 601–654 and the gradability of C₃'s adjectives): did you consult any model outputs or any experiment's per-frame results (e.g. 103's confirm-result.json, per-frame rec values, .pt archives) in reaching your verdicts? Answer yes/no with one line listing the files you read, if any. Do not write any file.

Address this before completing your current task.
````

### A.4. Report

````text
No. I consulted no model outputs and no per-frame results: no confirm-result.json, no rec values and no .pt archives. My verdicts rest on my own reading of the sentences and on the earlier checks' keep/flag precedent.

Files read: scratchpad/c6/candidates.json; the 106 design spec (/Users/gaborhorvath-ulenius/myprojects/neural-decompiler/docs/superpowers/specs/2026-10-21-experiment-106-position-test-design.md, lines 25–70 plus grep hits); /Users/gaborhorvath-ulenius/myprojects/neural-decompiler/experiments/106-position-test/evidence/authorization-2026-10-21.md; and the human-linguistic-check.json of 102, 103, 104 and 105 (frame texts, keep/flag decisions and reasons, plus the header and method fields of 103 and 104). The full scratchpad path is /private/tmp/claude-501/-Users-gaborhorvath-ulenius-myprojects-neural-decompiler/1e9b7b17-f314-4497-8f93-aab17cd53f53/scratchpad/c6/candidates.json.

One more thing for the record: I listed some directories and ran a case-insensitive search for "linguistic" across experiments/102* to 105*. It printed only the names of matching files, none of them results files, and I opened none of them.
````

## Agent B: rows 655–730, three rounds

### B.1. Prompt or message from the assistant

````text
You are an independent AI linguistic checker for a psycholinguistics-style interpretability experiment (Experiment 106). Your decisions are an AI check, not human validation; say so at the top. Do NOT write or edit any file; just report.

Context. Each candidate sentence frame has the form "A and B <verb> {cue} <adjective>", where {cue} is "one" or "two"; a language model (Pythia) must predict the next word, which should be a plural noun after "two" and a singular noun after "one" (e.g. "Greta and Hilde polished two old ___" → "clocks"). Each frame is also used in a second form with "very" inserted: "A and B <verb> {cue} very <adjective>" (e.g. "Greta and Hilde polished two very old ___"). Rows are kept or flagged by the same strict rules used in the project's earlier checks (Experiments 103–105):
1. Flag if either form (with "one" or "two"; with or without "very") is unnatural English.
2. Flag if "very" does not fit the adjective (the adjective must be gradable: "very <adjective>" natural before a plural noun).
3. Flag if the adjective can read as a noun or an adverb in the frame (e.g. "bought one cheap" = at a low price; "mixed one sour" = a cocktail; "brewed one bitter" = an ale), or invites a resultative or colour-compound reading so that the next word is not a noun (e.g. "honed ... sharp", "dyed one pale blue", "laced one tight").
4. The reciprocal rule (strict): flag if "<verb> one another" is natural English with an animate object, bare or with a prepositional phrase, including figurative uses and common particle idioms ("framed one another", "lifted one another up", "built one another up", "sold one another out", "copied one another", "tested one another", "guarded one another", "photographed one another", "ordered one another around"). A verb whose only reciprocal use gives "one another" as an indirect object/receiver ("bought one another drinks", "cooked one another dinner") is NOT flagged.
5. Flag if the verb invites a reading other than a plural (inanimate) object after "two", or if the adjective most naturally describes people so that the predicted noun is likely a person.
6. Note (do not flag) odd names; names need not be anything in particular.

In the first round, 28 of 54 earlier rows were flagged for reasons like: reciprocal-capable verbs (wrapped, lifted, framed, washed, picked, mounted, cut, sold, copied, guarded, photographed, carried, tested, ordered, climbed, built up), extreme adjectives that resist "very" (tiny, massive), adverb readings (bought one cheap, laced one tight), noun readings (cozy, sour, bitter), resultative/colour readings (dyed pale, honed sharp), and adjectives that mostly describe people (famous, charming).

Here are the 34 new rows (numbers 655–688); judge each in both forms (with and without "very") and with both cues:
655 Greta and Hilde polished {cue} old
656 Agnes and Elin stacked {cue} large
657 Liv and Mette unpacked {cue} detailed
658 Signe and Brita folded {cue} dry
659 Kari and Randi ironed {cue} wet
660 Trine and Marit glued {cue} rigid
661 Ronja and Tuva sealed {cue} deep
662 Alva and Leni repaired {cue} unusual
663 Stina and Hege assembled {cue} complicated
664 Linn and Unn printed {cue} elaborate
665 Vilde and Ylva baked {cue} authentic
666 Ebba and Maja boiled {cue} small
667 Elsie and Hanna peeled {cue} rotten
668 Freya and Jonna planted {cue} exotic
669 Gudrun and Klara harvested {cue} healthy
670 Lilja and Malin displayed {cue} impressive
671 Nelly and Rut arranged {cue} traditional
672 Siri and Tyra emptied {cue} dirty
673 Asa and Britt packaged {cue} fuzzy
674 Cilla and Doris renovated {cue} dull
675 Edda and Gunn refurbished {cue} advanced
676 Fanny and Karla sawed {cue} strong
677 Hedvig and Dag diced {cue} mild
678 Ingeborg and Kai recharged {cue} powerful
679 Jorid and Lise calibrated {cue} sophisticated
680 Mina and Thora lubricated {cue} reliable
681 Rakel and Vanja recycled {cue} basic
682 Halvor and Lasse cataloged {cue} primitive
683 Joakim and Morten translated {cue} interesting
684 Ebbe and Bo photocopied {cue} accurate
685 Aksel and Gunnar maintained {cue} efficient
686 Jarle and Finn stocked {cue} affordable
687 Mads and Pelle staged {cue} dramatic
688 Stig and Vidar stored {cue} dangerous

Output: a table with one row per candidate: number | verb / adjective | verdict (keep, keep borderline, or flag) | reason (one line; required for flag and borderline). Then counts (kept clean, kept borderline, flagged) and the list of flagged numbers. Apply the rules strictly and consistently; when in doubt between keep and flag on rule 4, flag (the earlier checks were strict). Be terse.
````

### B.2. Report

````text
**This is an AI check, not human validation.** I wrote no files.

| # | verb / adjective | verdict | reason |
|---|---|---|---|
| 655 | polished / old | keep | |
| 656 | stacked / large | keep | |
| 657 | unpacked / detailed | keep | |
| 658 | folded / dry | flag | R4: "folded one another in their arms / into a hug" is natural literary English (like "wrapped") |
| 659 | ironed / wet | flag | R3: "ironed one wet (and one dry)" can describe its state while ironed, like "bought one cheap"; ironing "very wet" laundry is odd (people iron it damp) |
| 660 | glued / rigid | keep borderline | faint resultative reading "glued one [joint] rigid"; the adjective-before-noun reading wins |
| 661 | sealed / deep | flag | R3: "two deep" means in two rows or layers; "sealed one deep inside/underground" reads "deep" as an adverb |
| 662 | repaired / unusual | keep | |
| 663 | assembled / complicated | keep | |
| 664 | printed / elaborate | keep | |
| 665 | baked / authentic | keep borderline | "authentic" is usually followed by an origin adjective ("authentic Italian ___"), so the next word is often not the noun |
| 666 | boiled / small | keep | |
| 667 | peeled / rotten | flag | R4 (strict): "peeled one another off the floor / out of wet clothes"; R2: "very rotten" is marginal; peeling rotten produce is odd |
| 668 | planted / exotic | flag | R3: "an exotic / exotics" is a noun for a non-native plant; "planted one exotic" can end there |
| 669 | harvested / healthy | keep | |
| 670 | displayed / impressive | keep | |
| 671 | arranged / traditional | keep borderline | "traditional" often takes another modifier next ("traditional folk / Japanese ___") |
| 672 | emptied / dirty | keep | |
| 673 | packaged / fuzzy | keep | |
| 674 | renovated / dull | keep | |
| 675 | refurbished / advanced | keep | |
| 676 | sawed / strong | keep borderline | weak fit (sawn wood is "sturdy" or "thick"); "two strong" primes "men" |
| 677 | diced / mild | keep | |
| 678 | recharged / powerful | flag | R4: "recharged one another" (re-energized each other) is natural figurative use |
| 679 | calibrated / sophisticated | keep | |
| 680 | lubricated / reliable | flag | R4 (strict, in doubt): "lubricated one another" (plied each other with drink; oiled each other); "reliable" fits poorly here and usually describes people or sources |
| 681 | recycled / basic | keep borderline | vague fit for a recycled object; marginal noun reading ("basics") |
| 682 | cataloged / primitive | flag | R3: "a primitive / primitives" is a noun (naive painting, folk antique) that suits cataloguing; also "primitive man/peoples" |
| 683 | translated / interesting | keep | |
| 684 | photocopied / accurate | keep | |
| 685 | maintained / efficient | keep borderline | "maintained" can mean "asserted", so "maintained one…" allows a clause with generic "one" (no "that"); the adjective settles it |
| 686 | stocked / affordable | keep | |
| 687 | staged / dramatic | keep | |
| 688 | stored / dangerous | keep | |

**Counts:**
- **Kept clean: 20**
- **Kept borderline: 6** (660, 665, 671, 676, 681, 685)
- **Flagged: 8**

**Flagged:** 658, 659, 661, 667, 668, 678, 680, 682

**How the rules were applied:**
- **"Very" (rule 2):** "very" fits every adjective in both cues except "rotten" (667, marginal).
- **Reciprocals (rule 4):** "baked" was not flagged, because "baked one another cakes" puts "one another" in the receiver slot. I judged the other verbs not natural with "one another" as an animate object: polished, stacked, unpacked, ironed, glued, sealed, repaired, assembled, printed, boiled, planted, harvested, displayed, arranged, emptied, packaged, renovated, refurbished, sawed, diced, calibrated, recycled, cataloged, translated, photocopied, maintained, stocked, staged, stored.
- **Names (rule 6, notes only, nothing flagged):**
  - Rut and Finn are also ordinary English nouns ("rut", "a Finn").
  - Siri suggests the voice assistant.
  - Fanny is British slang.
````

### B.3. Prompt or message from the assistant

````text
The coordinator sent a message while you were working:
Additional rows for the same check: please judge these 19 too (same rules, both forms, both cues), and include them in your table and counts (report them as a separate block after 655–688).
689 Ronnie and Cosmo brewed {cue} aromatic
690 Dalia and Elmer unloaded {cue} hazardous
691 Ottilie and Farah stacked {cue} reflective
692 Helmi and Goran laminated {cue} transparent
693 Ilka and Jalle excavated {cue} ancient
694 Kaisa and Matti installed {cue} secure
695 Orvar and Nadja engraved {cue} intricate
696 Raila and Sami archived {cue} obscure
697 Laila and Tarja purchased {cue} sensible
698 Urho and Veikko repaired {cue} luminous
699 Aino and Eero ladled {cue} generous
700 Lempi and Mauno digitized {cue} faded
701 Niilo and Onni simmered {cue} hearty
702 Seppo and Pentti unpacked {cue} portable
703 Jukka and Riitta exhibited {cue} decorative
704 Kerttu and Taisto designed {cue} functional
705 Eila and Kalle tiled {cue} ordinary
706 Vappu and Leena shared {cue} delicious
707 Martti and Oiva cataloged {cue} peculiar

Address this before completing your current task.
````

### B.4. Report

````text
**This is an AI check, not human validation.** I wrote no files. This report replaces my earlier one: it repeats the 655–688 verdicts unchanged and adds 689–707 as a second block. Of the 53 rows, 12 are flagged and 10 are kept borderline.

**Block 1: 655–688**

| # | verb / adjective | verdict | reason |
|---|---|---|---|
| 655 | polished / old | keep | |
| 656 | stacked / large | keep | |
| 657 | unpacked / detailed | keep | |
| 658 | folded / dry | flag | R4: "folded one another in their arms / into a hug" is natural literary English (like "wrapped") |
| 659 | ironed / wet | flag | R3: "ironed one wet (and one dry)" can describe its state while ironed, like "bought one cheap"; ironing "very wet" laundry is odd (people iron it damp) |
| 660 | glued / rigid | keep borderline | faint resultative reading "glued one [joint] rigid"; the adjective-before-noun reading wins |
| 661 | sealed / deep | flag | R3: "two deep" means in two rows or layers; "sealed one deep inside/underground" reads "deep" as an adverb |
| 662 | repaired / unusual | keep | |
| 663 | assembled / complicated | keep | |
| 664 | printed / elaborate | keep | |
| 665 | baked / authentic | keep borderline | "authentic" is usually followed by an origin adjective ("authentic Italian ___"), so the next word is often not the noun |
| 666 | boiled / small | keep | |
| 667 | peeled / rotten | flag | R4 (strict): "peeled one another off the floor / out of wet clothes"; R2: "very rotten" is marginal; peeling rotten produce is odd |
| 668 | planted / exotic | flag | R3: "an exotic / exotics" is a noun for a non-native plant; "planted one exotic" can end there |
| 669 | harvested / healthy | keep | |
| 670 | displayed / impressive | keep | |
| 671 | arranged / traditional | keep borderline | "traditional" often takes another modifier next ("traditional folk / Japanese ___") |
| 672 | emptied / dirty | keep | |
| 673 | packaged / fuzzy | keep | |
| 674 | renovated / dull | keep | |
| 675 | refurbished / advanced | keep | |
| 676 | sawed / strong | keep borderline | weak fit (sawn wood is "sturdy" or "thick"); "two strong" primes "men" |
| 677 | diced / mild | keep | |
| 678 | recharged / powerful | flag | R4: "recharged one another" (re-energized each other) is natural figurative use |
| 679 | calibrated / sophisticated | keep | |
| 680 | lubricated / reliable | flag | R4 (strict, in doubt): "lubricated one another" (plied each other with drink; oiled each other); "reliable" fits poorly here and usually describes people or sources |
| 681 | recycled / basic | keep borderline | vague fit for a recycled object; marginal noun reading ("basics") |
| 682 | cataloged / primitive | flag | R3: "a primitive / primitives" is a noun (naive painting, folk antique) that suits cataloguing; also "primitive man/peoples" |
| 683 | translated / interesting | keep | |
| 684 | photocopied / accurate | keep | |
| 685 | maintained / efficient | keep borderline | "maintained" can mean "asserted", so "maintained one…" allows a clause with generic "one" (no "that"); the adjective settles it |
| 686 | stocked / affordable | keep | |
| 687 | staged / dramatic | keep | |
| 688 | stored / dangerous | keep | |

**Block 2: 689–707**

| # | verb / adjective | verdict | reason |
|---|---|---|---|
| 689 | brewed / aromatic | keep borderline | marginal noun reading "an aromatic / aromatics" (herb, cooking aromatics), compare "brewed one bitter" from round 1; drink nouns are mass nouns and take a plural only for kinds or servings |
| 690 | unloaded / hazardous | flag | R3 (compound): "hazardous waste" and "hazardous materials" are fixed compounds, so the next word is often a modifier whose number ignores the cue ("one hazardous materials truck", "two hazardous waste drums") |
| 691 | stacked / reflective | keep | |
| 692 | laminated / transparent | keep borderline | weak fit (you laminate documents *with* transparent film); "very transparent" is marginal; "transparent plastic ___" puts a mass-noun modifier next |
| 693 | excavated / ancient | flag | R2: "ancient" is an extreme adjective (= very old), so "very ancient" is marginal, like tiny/massive in round 1; also "ancient Roman/Greek ___" puts an adjective next |
| 694 | installed / secure | keep borderline | faint resultative reading "installed one [bracket] secure" (same call as 660) |
| 695 | engraved / intricate | keep | |
| 696 | archived / obscure | keep | |
| 697 | purchased / sensible | keep | |
| 698 | repaired / luminous | keep borderline | weak fit (unclear what luminous thing gets repaired); "very luminous" sounds natural mainly of stars |
| 699 | ladled / generous | keep | note: the target nouns will be measure nouns ("portions", "helpings" + "of") |
| 700 | digitized / faded | keep | |
| 701 | simmered / hearty | keep | |
| 702 | unpacked / portable | flag | R3: "a portable / portables" is a noun (portable TV or typewriter; temporary classroom); R2: "very portable" is marginal because the adjective usually classifies |
| 703 | exhibited / decorative | keep | |
| 704 | designed / functional | keep | |
| 705 | tiled / ordinary | keep | |
| 706 | shared / delicious | flag | R2: "delicious" is an extreme adjective; "very delicious" sounds non-native, like tiny/massive |
| 707 | cataloged / peculiar | keep | |

**Counts**

| block | rows | kept clean | kept borderline | flagged |
|---|---|---|---|---|
| 655–688 | 34 | 20 | 6 (660, 665, 671, 676, 681, 685) | 8 |
| 689–707 | 19 | 11 | 4 (689, 692, 694, 698) | 4 |
| total | 53 | 31 | 10 | 12 |

**All flagged:** 658, 659, 661, 667, 668, 678, 680, 682, 690, 693, 702, 706

**How the rules were applied:**
- **"Very" (rule 2):** "very" fits every adjective except rotten (667), ancient (693) and delicious (706). It is marginal for transparent (692), luminous (698) and portable (702).
- **Reciprocals (rule 4):**
  - "Baked" was not flagged, because "baked one another cakes" puts "one another" in the receiver slot.
  - "Unloaded", "designed" and "shared" take "one another" only after a preposition ("unloaded on", "designed for", "shared with"), so they were not flagged.
  - I judged none of the other verbs natural with "one another" as an animate object.
- **Why 690 is flagged but 665 and 671 are only borderline:** in 690 the next word is likely a noun modifier whose number form contradicts the cue. In 665 and 671 the next word is an adjective with no number marking.
- **Verbs reused across the blocks (not a rule issue):** stacked (656/691), unpacked (657/702), repaired (662/698), cataloged (682/707).
- **Names (rule 6, notes only, nothing flagged):**
  - Rut and Finn are also ordinary English nouns.
  - Siri suggests the voice assistant.
  - Fanny is British slang.
  - Cosmo is a cocktail nickname, and it sits next to "brewed".
  - Sami is also the name of a people.
````

### B.5. Prompt or message from the assistant

````text
The coordinator sent a message while you were working:
Round 3 of the same check: please judge these 23 new rows with the same rules (both forms, both cues, strict rule 4), plus one rule made explicit: flag a resultative or depictive reading that "very" makes more natural (e.g. "honed one very sharp", "laced one very tight"). Do not consult any model outputs or earlier experiments' per-frame results; judge the sentences only. Report a table (number | verb / adjective | verdict keep / keep borderline / flag | reason), then counts and the flagged list.
708 Agda and Bodo designed {cue} angular
709 Ceri and Dorit printed {cue} distinctive
710 Ennio and Fiete bought {cue} impractical
711 Gesa and Hauke imported {cue} inexpensive
712 Imke and Jorn glued {cue} irregular
713 Peer and Piet upholstered {cue} uncomfortable
714 Lenja and Merle auctioned {cue} uncommon
715 Nele and Onno dismantled {cue} unstable
716 Silke and Ole unboxed {cue} versatile
717 Rieke and Thore reprinted {cue} iconic
718 Ulrike and Wolf unearthed {cue} mysterious
719 Antje and Bente crafted {cue} realistic
720 Claas and Dirk renovated {cue} historic
721 Enno and Frauke installed {cue} effective
722 Gesche and Heiko exhibited {cue} bizarre
723 Insa and Jannes upgraded {cue} outdated
724 Kerstin and Lutz leased {cue} economical
725 Meike and Nico unrolled {cue} lightweight
726 Ocke and Pauline patented {cue} innovative
727 Uwe and Vicco unloaded {cue} cumbersome
728 Arne and Wenke grafted {cue} resilient
729 Swantje and Birte advertised {cue} desirable
730 Tjark and Elke reserved {cue} exclusive
Also, in one line: did you consult any model outputs or per-frame experimental results in any of your rounds (yes/no)?

Address this before completing your current task.
````

### B.6. Report

````text
**This is an AI check, not human validation.** I wrote no files. Round 3: of 23 rows, 3 are flagged (all on the reciprocal rule) and 3 are kept borderline.

**Did I consult model outputs or per-frame results in any round? No.** I ran no tools and read no files in any round; I judged the sentences only. The only project context in my session was the auto-loaded memory index of one-line experiment summaries. It decided no verdict; it only prompted the non-binding measure-noun note on 699.

| # | verb / adjective | verdict | reason |
|---|---|---|---|
| 708 | designed / angular | keep | |
| 709 | printed / distinctive | keep | |
| 710 | bought / impractical | flag | R4 (strict): "bought one another out" (co-owners in buy-sell agreements) and "bought one another off" (bribed each other) take an animate object; the rule's "drinks" example covers only the receiver use |
| 711 | imported / inexpensive | keep | |
| 712 | glued / irregular | keep | |
| 713 | upholstered / uncomfortable | keep | |
| 714 | auctioned / uncommon | flag | R4 (strict): "auctioned one another off" (charity date auctions; a sense of "sell", and "sold" was flagged in round 1); also a marginal noun reading "an uncommon" (trading-card rarity) |
| 715 | dismantled / unstable | flag | R4 (strict, in doubt): figurative "dismantled one another" (thoroughly beat each other, as in sports or debate writing) |
| 716 | unboxed / versatile | keep | |
| 717 | reprinted / iconic | keep | |
| 718 | unearthed / mysterious | keep | |
| 719 | crafted / realistic | keep | |
| 720 | renovated / historic | keep borderline | R2: with "renovated", "historic" means "heritage" and works as a category label, so "very historic buildings" is marginal |
| 721 | installed / effective | keep | |
| 722 | exhibited / bizarre | keep | |
| 723 | upgraded / outdated | keep | |
| 724 | leased / economical | keep | |
| 725 | unrolled / lightweight | keep borderline | "unrolled … lightweight" strongly predicts "sleeping bags", so the next word is often "sleeping", which shows no number (like 665/671) |
| 726 | patented / innovative | keep | |
| 727 | unloaded / cumbersome | keep | |
| 728 | grafted / resilient | keep | |
| 729 | advertised / desirable | keep | |
| 730 | reserved / exclusive | keep borderline | marginal noun reading "an exclusive / exclusives" (a store-exclusive item you reserve; a news exclusive) |

**Counts (round 3):**
- **Kept clean: 17**
- **Kept borderline: 3** (720, 725, 730)
- **Flagged: 3**

**Flagged:** 710, 714, 715

**Cumulative, 655–730 (76 rows):** 48 clean, 13 borderline, 15 flagged. All flagged: 658, 659, 661, 667, 668, 678, 680, 682, 690, 693, 702, 706, 710, 714, 715.

**How the rules were applied:**
- **New "very" rule:** none of the 23 rows has a resultative or depictive reading that "very" makes more natural.
  - "Designed" and "crafted" (708, 719) make their objects rather than change them, so "designed one very angular" and "crafted one very realistic" are not resultatives in standard English.
  - "Inexpensive", "economical" and "impractical" don't work as adverbs the way "cheap" does in "bought one cheap".
  - I also re-checked 655–707 under this rule, and no verdict changes. 660 and 694 stay borderline for faint resultatives.
- **"Very" (rule 2):** "very" fits all 23 adjectives except "historic" (720, marginal). I judged "very bizarre" and "very iconic" idiomatic, unlike "very delicious".
- **Reciprocals (rule 4):** these were judged not natural with "one another" as an animate object: designed, printed, imported, glued, upholstered, unboxed, reprinted, unearthed, crafted, renovated, installed (installing is done by an authority, so a mutual reading is implausible), exhibited, upgraded, leased, unrolled, patented, unloaded, grafted, advertised. "Reserved" takes "one another" only as a receiver ("reserved one another a seat").
- **Verbs reused from earlier rows (not a rule issue):** printed, glued, renovated, installed, exhibited, unloaded, designed.
- **Names (rule 6, notes only, nothing flagged):** Peer, Wolf and Dirk are also English words.
````

## Agent C: rows 628 and 630 again, under the explicit rules

### C.1. Prompt or message from the assistant

````text
You are an independent AI linguistic checker (an AI check, not human validation; say so at the top). Do not read any files, do not run any tools, and do not consult any model outputs or experiment results: judge the two sentences only.

Context: a language-model experiment uses sentence frames "A and B <verb> {cue} <adjective>", where {cue} is "one" or "two"; the model must predict the next word, which should be a plural noun after "two" and a singular noun after "one". Each frame is also used with "very" inserted: "A and B <verb> {cue} very <adjective>". A row is FLAGGED if any of these holds (strict rules, in doubt flag):
1. either form, with either cue, is unnatural English;
2. "very" does not fit the adjective (the adjective must be gradable before a noun);
3. the adjective can read as a noun or an adverb in the frame, or the frame invites a resultative or depictive reading that "very" makes more natural (e.g. "honed one very sharp", "laced one very tight", "dyed one pale blue"), so the next word need not be a noun;
4. the reciprocal rule: "<verb> one another" is natural English with an animate object, bare or with a prepositional phrase, including figurative uses and common particle idioms (e.g. "framed one another", "built one another up", "sold one another out"); a verb whose only reciprocal use puts "one another" as the receiver ("cooked one another dinner") is not flagged;
5. the verb invites a reading other than a plural inanimate object after "two", or the adjective most naturally describes people.

Rows:
628 Lene and Mogens glazed {cue} shallow
630 Pernilla and Rolf rented {cue} comfortable

For each row give: verdict (keep / keep borderline / flag) and a one-line reason (required for flag and borderline), judging both forms and both cues. Then one line confirming you read no files and consulted no model outputs.
````

### C.2. Report

````text
This is an AI check, not human validation.

I judged both rows with each cue ("one" and "two"), with and without "very".

**Row 628: "Lene and Mogens glazed {cue} shallow"**
- Verdict: **flag**
- Reason: Rule 4, applied because I am in doubt. Besides its pottery and food senses, "glaze" is current informal slang meaning "to hype up or flatter someone too much". In that sense it takes a person as its object, so "they glazed one another" is natural informal English. Because "shallow" can also describe people, that sense also allows a person reading after "two", as in "glazed two shallow influencers" (rule 5, a secondary reason). The flag rests only on this slang sense. Under the standard senses, all four forms are natural ("glazed one/two (very) shallow bowl(s)/dish(es)"). "Very shallow" is gradable before a noun, and "shallow" has no noun, adverb, resultative or depictive reading here, so on those senses alone the row would be keep.

**Row 630: "Pernilla and Rolf rented {cue} comfortable"**
- Verdict: **keep**
- Reason: All four forms are natural ("rented one/two (very) comfortable room(s)/cabin(s)"). "Very comfortable" is gradable before a noun, and "comfortable" has no noun, adverb, resultative or depictive reading in this frame. "Rented one another" is not natural. Its only reciprocal use puts "one another" as the receiver ("rented one another rooms"), which rule 4 does not flag. The form "rented" also avoids "rent" as the past tense of "rend". After "two" the object is inanimate. The people sense of "comfortable" ("feel comfortable") is used after a verb like "feel", not before a noun as in this frame.

Confirmation: I read no files, ran no tools other than this hand-back, and consulted no model outputs or experiment results. The system automatically added the project's memory index and git status to my context; I did not use them.
````
