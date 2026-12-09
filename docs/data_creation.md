# How the PokéSage data was created

A high-level record of the data work up to 2026-11-11: what was built, the decisions behind it, and what it looks like. The detailed runbooks are [phase1_data_collection.md](phase1_data_collection.md), [processing.md](processing.md), [merging.md](merging.md) and [dataset_a.md](dataset_a.md).

## The result

| Output | Rows | Location |
|---|---|---|
| Fine-tuning train (Dataset A) | 24,315 | `data/synth/final/train.jsonl` |
| Fine-tuning val | 515 | `data/synth/final/val.jsonl` |
| Eval, test (frozen) | 1,050 (800 knowledge + 250 skills) | `data/eval/test.jsonl` |
| Eval, dev (frozen) | 384 (299 knowledge + 85 skills) | `data/eval/dev.jsonl` |

Train and val hold 16,950 LLM-written samples and 7,880 code-written ones. Generation cost **$12.77** for training and **$2.08** for the eval set ($0.99 for v1, $1.09 for the questions v2 added).

## Pipeline

1. **Collect.** Versioned, pinned snapshots of 7 sources: PokeAPI, Showdown, Smogon, Fandom, Bulbapedia, StrategyWiki and Serebii.
2. **Process and merge.** Each source is cleaned, then merged into one corpus in `data/merged` of 22,736 documents (about 34M tokens; rebuilt 2026-11-11), with one dossier per entity.
3. **Tag.** Every document gets a `use`: 13,622 `both` (training and RAG), 1,565 RAG only, 377 eval only, 7,179 excluded.
4. **Generate.** Python plans every question slot. DeepSeek V4.1 Flash writes the samples from one source page plus a block of reference facts.
5. **Check.** Code checks every sample and regenerates failures, up to 3 attempts.
6. **Spot-check.** About 160 samples per bucket are reviewed blind (below).
7. **Build.** Dedupe, drop anything close to an eval question, split, and render for the Qwen3 chat template.

## Major decisions

| Decision | Why |
|---|---|
| Table facts are written by code, not an LLM | An LLM rewording a stat line can only add typos. Each fact gets 2–3 phrasings so it can be recalled from any wording. |
| Type matchups are multiplied out in code | The training data should never depend on a model doing arithmetic. |
| Python assigns each slot's persona and difficulty tier | Left alone, a model writes the same polite trivia question every time. |
| Samples per document scale with the square root of size | A long page holds more facts, but not proportionally more good questions. |
| Half of the trap questions have a true premise | With only false premises, a model learns to "correct" everything. |
| Legends: Z-A, Mega Dimension and Champions are held out | They are removed from training sources in code, so the eval can test games the fine-tuned model never saw. |
| No Claude in any script | Generation uses only models cleared in `configs/synth.yaml`. Claude's role is interactive: writing code and reviewing small blind samples. |
| One generator, DeepSeek V4.1 Flash on CommandCode | It had the lowest cost per kept sample in the model-selection test, and tied for best quality. The test had suggested a second model for hard tiers, but one provider proved simpler and was good enough. |
| Run in waves with hard stops | Each wave has spend caps and runs off-peak. A standalone watchdog stops everything on a crash, a policy signal or repeated API errors. |
| Any policy signal stops all work until a person decides | One fired during wave 7. It was a false alarm: our regex matched the word "safeguard" in the model's reasoning about a game feature. The check was narrowed so reasoning text can no longer trigger it. Real refusals still stop the run. |

## Quality gates

**Code checks** reject a sample for names or numbers absent from the source, a fake evidence quote, a question that doesn't name its game, held-out content, or wording that reads a document instead of knowing the game ("the table lists…"). Every new leak phrase found in review became a rule, and each wave re-checks all earlier output with the latest rules.

**Blind spot checks** ran per bucket, with reviewers unable to see the model or sample id:
- Two Sonnet reviewers at a time read every sample against its source.
- Opus re-read every fail and audited 20 passes.
- A bucket passes if confirmed fails ÷ samples ÷ 0.85 (the assumed reviewer recall) is at most 10%.

| Wave | Bucket | Reviewed | Confirmed fails | Rate |
|---|---|---|---|---|
| 0 | pokemon (canary) | 160 | 10 | 6.3% |
| 1 | pokemon | 161 | 13 | 8.1% |
| 2 | character | 161 | 11 | 6.8% |
| 2 | npc | 161 | 4 | 2.5% |
| 2 | trainer | 160 | 4 | 2.5% |
| 3 | ability | 160 | 6 | 3.8% |
| 3 | move | 160 | 10 | 6.3% |
| 4 | item | 160 | 5 | 3.1% |
| 4 | location | 160 | 4 | 2.5% |
| 5 | smogon | 160 | 9 | 5.6% |
| 6 | game | 160 | 3 | 1.9% |
| 6 | walkthrough | 161 | 23 | 14.3% |
| 7 | mechanic | 160 | 14 | 8.8% |
| 7 | supplement | 160 | 3 | 1.9% |
| 7 | trick | 162 | 2 | 1.2% |
| | **Total** | **2,406** | **121** | **5.0%** |

All 121 confirmed fails are excluded from the final files. Two buckets need context:
- **walkthrough** failed as generated. 17 of its 23 fails were source talk, which new rules now catch and regenerate, leaving about 3.7% real content errors.
- **mechanic** is borderline. Its adjusted rate is 10.3%, or 8.8% once the two source-talk fails caught by new rules are removed. Nearly all its errors are in the long L4 strategy answers.

Walkthrough also keeps the fewest of its planned slots: 565 of 989 passed code checks. Most of the rest were twin questions the source could not support.

## Eval set

The eval set is built to judge every system the project compares (the base model, RAG, agents and the fine-tunes), so each one has strata where it should do well and strata where it should not. It has two parts in the same files, told apart by `grader`. The kinds of knowledge it covers are mapped in [learning_types.md](learning_types.md).

**Part 1, knowledge (`grader: judge`): 800 test / 299 dev.** LLM-written questions; every gold answer was read by a reviewer.

| Stratum | Measures | Test | Dev |
|---|---|---|---|
| `held_out` | Games the fine-tuned model never saw (Legends: Z-A, Champions) | 200 | 75 |
| `fresh_seen_doc` | New facts on pages it trained on | 480 | 169 |
| `fresh_unseen_doc` | Pages it never got a sample from | 120 | 55 |

| Source bucket (fresh strata, test) | Questions | | Source bucket | Questions |
|---|---|---|---|---|
| Pokémon | 110 | | Smogon | 90 |
| moves | 50 | | walkthroughs | 60 |
| abilities | 25 | | mechanics | 60 |
| items | 40 | | games | 35 |
| locations | 40 | | supplements | 15 |
| trainers | 30 | | tricks and glitches | 10 |
| characters | 20 | | NPCs | 15 |

Held-out (test): Z-A walkthrough 60, games 70, Champions Smogon 50, mechanics 20. Tiers in test: L1 228, L2 240, L3 212, L4 120.

**Part 2, skills (`grader: code`): 250 test / 85 dev.** Written by code from the structured tables, each with a machine-checkable `gold`: table facts 30, legality ("can it learn this move here?", half yes and half no) 40, two-step lookups 30, "which game?" (the answer changed between generations) 30, walkthrough "where next" 30, damage ranges 30, stat values 20, turn order 20, catch chance 20. The four calculation strata carry their full inputs, with `answer: null` and a `gold_pending` tag naming the tool that computes them.

- **Why fresh questions from training pages:** training has about one sample per 946 source tokens, so most facts were never asked. An eval from held-out games alone would score the fine-tuned model near zero by construction.
- **Keeping it honest:** the generator is told which questions training already asks for a page. Anything within Jaccard 0.6 of a training question is dropped, and each stratum is reported separately. A page goes wholly into dev or test.
- **Review was 100%, not a sample.** Every gold answer of the knowledge part was read (two Sonnet reviewers at a time; Opus confirmed every fail and audited passes). Wrong answers were corrected in place and marked `edited: true`: 57 in test and 32 in dev across both versions. In v2's 441 new questions, 38 were corrected (8.6%), mostly a mechanic placed in the wrong generation or wording that reads a document.
- **Two versions.** v1 (2026-11-09) was first built for the fine-tune comparison, so it held held-out questions only. Questions from training pages were added afterwards, but too few, and it ended with no entity-dossier questions and 45% Smogon. v2 (2026-11-11) kept the 658 v1 questions that fit new per-bucket quotas, generated the rest (mostly Pokémon, moves, abilities, items, locations, trainers and characters) and added the skills part.

## Sample data

**L1, from code**
> **Q:** Zacian (Crowned Forme) typing in Generation VIII?
> **A:** Zacian (Crowned Forme) is dual-type Fairy/Steel in Gen 8–9.

**L1, LLM**
> **Q:** how good is the dive ball underwater in ruby, sapphire, and emerald?
> **A:** In Generation III, the Dive Ball has a 3.5× catch rate modifier when used underwater. Anywhere else in Ruby, Sapphire, and Emerald it has a 1× modifier.

**L3, false premise**
> **Q:** Turboblaze shuts down Dark Aura and Fairy Aura too, doesn't it?
> **A:** Not anymore. From Generation VIII onward, Turboblaze no longer ignores Dark Aura and Fairy Aura, though it will still ignore Aura Break. Moves from a Turboblaze user still bypass those ignorable Abilities that would interfere with the move.

**L3, cross-generation twin**
> **Q:** From Gold and Silver onward, what type is Karate Chop?
> **A:** From Generation II onward, Gold and Silver included, Karate Chop is a Fighting-type move — it spent only Generation I as a Normal-type. That makes it super effective against Dark-, Ice-, Normal-, Rock- and Steel-type Pokémon.

**L4, strategy with reasoning**
> **Q:** how do I get a level 3 Electrode in FireRed? I want the underleveled one for a fresh run
> **Reasoning:** In-game trades before Generation V hand back a Pokémon at the same level as the one you trade away. Pikachu in Viridian Forest is level 3. A Thunderstone turns that Pikachu into Raichu. The Electrode you trade for on Cinnabar Island is therefore level 3, while Voltorb normally evolves into Electrode at level 30 or above.
> **A:** Catch a Pikachu in Viridian Forest at level 3, use a Thunderstone on it, then trade the result on Cinnabar Island. Before Generation V, in-game trades give you back a Pokémon at the same level as the one you hand over, so the Electrode you receive is level 3 — well under the level 30 or above at which Voltorb normally evolves into Electrode.

**Eval, `fresh_seen_doc` (an entity dossier)**
> **Q:** how big is the mega launcher boost on clawitzer's pulse moves, and how much does its heal pulse actually heal for?
> **A:** Mega Launcher gives Clawitzer's pulse moves 1.5× their usual power. Its Heal Pulse is boosted too: it heals 75% of the target's max HP.

**Eval, `fresh_unseen_doc`**
> **Q:** Do I seriously need to already own the B&W Grass Tablecloth before a picnicker gives me the B&W Grass Chairs?
> **A:** Yes. In Scarlet and Violet the B&W Grass Chairs come from a picnicker on Reveler's Road, and that picnicker only hands them over if you already own the B&W Grass Tablecloth. The chairs' design was inspired by that tablecloth.

**Eval skills, from code**
> **Q:** Can Kirlia learn Spectral Thief in Pokémon Sun and Moon? → **A:** No. Kirlia cannot learn Spectral Thief in Pokémon Sun and Moon, by level-up, TM, tutor or breeding. *(legality)*
>
> **Q:** What is the base Speed of the Pokémon that Swablu evolves into? → **A:** Swablu evolves into Altaria, whose base Speed is 80. *(two-step lookup)*
>
> **Q:** What type is Kirlia? → **A:** It depends on the generation. Gen 3–5: Psychic; Gen 6–9: Psychic/Fairy. *(which game?)*
>
> **Q:** I'm playing Pokémon Black 2 and White 2 and just finished Plasma Frigate. Where do I go next? → **A:** Next is Relic Passage. *(walkthrough)*
>
> **Q:** In Pokémon HeartGold and SoulSilver, what is the chance of catching a wild Lanturn at 1 HP while paralyzed with one Great Ball? → **A:** `null`, `gold_pending: "tool:catch_probability"` *(calculation)*

**Eval, `held_out`**
> **Q:** where do i find marnole to start the normal types side mission in legends z-a?
> **A:** Marnole the Sightseer is in Bléu Sector 7, east of Nouveau Café at Truck No. 2. You need to have done the strategy meeting in The Secrets of Mega Evolution before the mission is available.

**Eval, `fresh_seen_doc`**
> **Q:** what's the female counterpart of the gentleman trainer class, and which generation introduced her?
> **A:** The Socialite, introduced in Generation IV.

## Known limits

- **Training errors remain.** Spot checks remove only the samples they read. Expect roughly 5% of unreviewed LLM samples to carry an error, and more in `mechanic` L4 answers.
- **Source errors carry through.** Wikis contradict themselves or are wrong, and review caught only some cases. For example, one page has Shed Skin's and Healer's rates swapped.
- **Same generator for train and eval.** The matching question style slightly favours the fine-tuned model.
- **Eval gold answers can still be wrong.** Audits of passed answers caught a few errors the first reviewers missed (one in v1, one in v2's 20-pass audit), so a few more may remain.
- **L4 is thinner than planned in the eval.** v2 aimed at 20% L4 but reached 15% in test (120): the kept v1 rows had few, and the entity dossiers allow L4 only for some page types.
- **`fresh_unseen_doc` is mostly Smogon** (75 of 120 in test): only Smogon, item and supplement pages have no training sample.
- **Corpus rebuilt after generation (2026-11-11).** Training and eval were generated from the corpus before the bold-in-tables fix and a full rebuild. Checked: no sample needed regenerating, and one unrelated wrong one was dropped. Three eval rows cite Fandom pages that dedupe has since removed; their facts are in Bulbapedia's Lumi Cab and Ultra Beast pages.
- **Small coverage gaps.** Three of the 2,597 batches never produced usable output (malformed replies) and were dropped. The persona mix is fitted rather than exact, and learnset questions are not templated.
