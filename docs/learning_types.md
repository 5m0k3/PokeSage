# Learning types: what PokéSage teaches, tests, and still needs

A Pokémon assistant needs more than recall. This doc lists the kinds of knowledge a question can call on, which of them Dataset A (the knowledge fine-tune) and the eval set cover today, and how to cover the rest. Fine-tuning is only one of the routes: tools, retrieval, agent procedure and the eval design are the others.

_As of 2026-11-11, with a section added on 2026-11-25 ("Where our assumptions failed") after M7 Phase 2. The table below is the original 2026-11-11 plan, kept as written; the routes that replace it are in [ft_strategy_v2.md](ft_strategy_v2.md) (plan 31). Counts come from `data/synth/final/train_shuffled.jsonl` (24,315 rows) and the eval set v2, `data/eval/{test,dev}.jsonl` (1,434 rows: 1,099 knowledge, 335 skills). Dataset A keyword counts are regex estimates, not hand labels._

## Coverage at a glance

| Learning type | Example question | Base model | Dataset A now | Eval now | Best route for what's missing |
|---|---|---|---|---|---|
| **Declarative facts** | What is Dugtrio's base Speed? | partial, often stale or mixed across generations | most of the set: L1 12,211, L2 6,409, incl. 7,703 template table facts | knowledge L1 311, L2 345 (431 of all knowledge questions come from entity dossiers); 40 code-written table facts | covered; RAG as backstop |
| **Temporal / version facts** | What type was Karate Chop in Gen 1? | weak (merges generations) | L3 twins and cross-generation questions (~780) | in L3 (282); 40 code-written "which game?" rows | covered |
| **Constraint / legality** | Can Dugtrio learn Earthquake in Scarlet? | weak | L3 premise traps (1,299 false, 1,269 true premises) + ~520 "can X…" questions | 144 premise questions (82 false, 62 true); 54 code-graded legality rows (half legal) | learnset/availability **tool**; legality traps in a **skills eval** |
| **Conceptual** (why a mechanic works) | Why does rain weaken Fire moves? How does Scrappy hit Ghosts? | fair | `mechanic` bucket (1,333), some L2 | `mechanic` bucket 109 (82 fresh, 27 held-out); ability and move dossier questions | formulas reference in RAG (done); enough for the fine-tune |
| **Procedural / quantitative** | How much damage does Dugtrio's Earthquake do to Chansey in sand? Stat at Lv 50? Catch odds? Who moves first? | poor (multi-step arithmetic with floors) | none computed; ~170 restate Smogon benchmarks ("2HKOs") | 121 calculation rows (damage 40, stat 27, turn order 27, catch 27) with full inputs; gold from the tools (`gold_pending`) | **calculator tools** (@smogon/calc, stat, speed, catch) + formulas reference + tool-use trajectories (**Dataset B**) + **skills eval** |
| **Heuristic / strategic** | What checks Mega Charizard Y? Which set for Gholdengo? | fair, dated | L4 2,342 (Smogon 1,455, mechanics 887) | L4 161; Smogon pages give 124 fresh and 69 held-out questions across all tiers | covered; RAG over Smogon analyses for currency |
| **Experiential / situational** | I'm stuck after the third Gym in Emerald, where next? What do I bring for Whitney? | weak on specifics | walkthrough facts (664), ~40 "what next" questions | walkthrough questions 166 (83 fresh, 83 Z-A); 40 code-written "where next" rows | walkthrough-step retrieval by game and position; scenario questions in the skills eval |
| **Compositional / multi-hop** | Which of my team outspeeds and OHKOs Garchomp? | poor | a little, inside L4 | 40 code-written two-step lookups; a little inside L4 | the **agent**: chained lookups + calculator calls |
| **Epistemic / metacognitive** | Correcting a false premise; saying "that's Legends: Z-A, I can't confirm it"; asking "which game?" | inconsistent | false-premise traps (1,299); no abstain or clarify examples | 82 false premises; `held_out` 275 tests the unknown; 40 "which game?" rows (asking counts as correct) | abstain and clarify turns in **Dataset B**; eval rows that require "which game?" |

## Where our assumptions failed (M7 Phase 2, 2026-11-25)

M7 Phase 2 fine-tuned Qwen3.5-9B on Dataset A (24k rows, rank-32 LoRA, 2 epochs). It learned some facts: closed-book S0 knowledge went 5.4% → 14.0% on dev. It also broke the agents: S2a went 64.5% → 15.4%, and NaiveRAG lost 11.7 points even with its search forced by code. No adapter strength, layer subset, rank or checkpoint gave both a knowledge gain and intact agents (13 variants; [benchmark_qwen9b.md](benchmark_qwen9b.md), 2026-11-24/25).

The table above was right about *which* knowledge the use case needs. It was wrong about what "covered" means and about which route can carry each type.

**The six assumptions that failed:**

| Assumption (2026-11-11) | What Phase 2 measured | What replaces it |
|---|---|---|
| **"Covered" = present in the training data.** The table marks declarative, temporal, conceptual and strategic as "covered" because Dataset A has rows of that type | Most dev pages had 1–3 training rows (121 of 169 seen-page dev questions). Closed-book recall reached only 14%. The gain was broad (unseen pages 2 → 7/55, held-out games 1 → 8/75), not tied to trained facts | "Covered" means *answered correctly by the system that serves that type*, measured per type in eval v3. Closed-book recall is one route, not the definition |
| **Knowledge fine-tuning is orthogonal to agent behaviour**: S1 learns facts, the agents keep their habits | Every row was "question → prose answer from memory", so the model learned that *habit*. Tool calls on the 20 gate questions fell 87 → 3; the fine-tuned writer drifted from retrieved evidence (hybrid −6.4, NaiveRAG −11.7) | One dataset (C) with every row in a real system's request shape. Memory answers only under the closed-book prompt; search and citing wherever tools or sources are present |
| **Procedural is the tools' job, so the knowledge adapter can ignore tools** | The knowledge adapter switched the tools off. Procedural, legality and multi-hop (the types this table routes to tools) collapsed with it: S2a skill group 92.7% → 54.5% at full strength | Tool-use rows (code-built and DeepSeek-run) in the same dataset as the knowledge rows, so the route the table chose stays open |
| **Dataset B (tool trajectories, agent adapter S3) can come later** | The harm came first: an S1 adapter trained without any tool rows was unusable inside the agents, which are 4–5× more accurate than closed book | No separate B. Agent behaviour is in the first and only training set |
| **False-premise traps in prose teach premise checking** | Traps existed only in the closed-book shape; S2a's premise correction was already the weakest (32% vs NaiveRAG 53%), and nothing taught checking a premise *with* a tool or *against* sources | Traps in every shape (closed-book, with sources, in agent runs); epistemic is its own (smallest) eval v3 type |
| **Free text is enough for S1** | Every system is scored through the JSON answer contract. `value` junk (4/24 strict vs 11/24 on the text), 58% first-try JSON in S2a with thinking on, invalid citations | Every row ends in the exact `Answer` JSON, re-serialised by our code; `value` only when exact, else null |

**Per learning type, the route now (plan 31):**

| Learning type | 2026-11-11 route | Phase 2 finding | Route now (Dataset C part → eval v3 type) |
|---|---|---|---|
| Declarative | Dataset A, RAG backstop | Table templates (7,703 rows) gave 0 measured gain on code rows; tools answer them exactly | Prose facts in C1; numeric table facts left to `get_pokemon` / `get_move` (C4) → declarative (code + judge) |
| Temporal / version | L3 twins | Twins trained closed-book only | C1 twins + C2 sources answers that name the generation → temporal |
| Constraint / legality | Tool + skills eval | No learnset rows; tools disabled by the adapter | Legality templates in C1; `can_learn` / `ability_legal` runs in C4 → legality (mostly code) |
| Conceptual | `mechanic` bucket, formulas in RAG | Mechanic rows +3/−2 closed-book | C1 + C2 (explain from the sources) → conceptual (judge) |
| Procedural / quantitative | Calculator tools + Dataset B | Damage 2/10 even for base (guesses instead of calling `damage_calc`); FT made it worse | C4 calculator runs with correct nested arguments → procedural (code) |
| Heuristic / strategic | L4 Smogon rows | L4 closed-book rows are where tool use died (curriculum stage 3) | L4 only in the closed-book shape (C1); strategy answers from Smogon sources (C2/C5) → strategic (judge) |
| Experiential / situational | Walkthrough retrieval | Walkthrough rows gave nothing closed-book (+2/−3) | Not in C1; `walkthrough_next` runs (C4) and sources answers (C2) → experiential |
| Compositional / multi-hop | The agent | Never trained; the agent's tool habit was erased | C4/C5 multi-step runs; S2 node rows → compositional (multi-page judge + table/team code) |
| Epistemic / metacognitive | Dataset B abstain/clarify | 0.5% abstain-like rows, no clarify rows | Abstention and clarify rows in C1; sources answers that say what the sources don't cover (C2) → epistemic (smallest type) |

## How the missing types get covered

**Procedural / quantitative.** Fine-tuning shouldn't teach this. A 9B model trained on damage numbers learns to state them confidently and still gets the floor-and-round arithmetic wrong.
- **Tools (Phase 2):** @smogon/calc for damage, plus our own functions for the rest. See "Calculation tools" below.
- Each tool is checked against the worked examples in the formula dossiers, such as Glaceon's Ice Fang on Garchomp: 168–196 (`dossiers/formula/damage.md`).
- **Reference (done):** 11 formula dossiers in `dossiers/formula/` ([dossiers.md](dossiers.md#formula-dossiers-added-2026-11-11)), tagged `use: rag`.
  - Each has one heading per formula and version, a Variables table, and a `tool:` line saying what computes it.
  - The agent uses them to explain a result and to see which inputs a formula needs.
- **Agent procedure** (goes in the agent prompt). Before computing:
  1. Fix the generation or game.
  2. Check legality: can it learn the move in that game, and have that ability and item?
  3. Gather the attacker's level, stat, stage, ability, item, Tera type and burn.
  4. Gather the move's type, category, power and number of targets.
  5. Gather the defender's HP, stat, stage, types, ability and item.
  6. Gather the field: weather, terrain, screens, singles or doubles, crit.
  7. State any assumption (level 50, a standard spread) or ask.
- **Training (Phase 6, Dataset B):** tool-call trajectories for the agent adapter (S3). Each one runs: question → legality check → calculator call with stated assumptions → answer that explains the modifiers.
- **Eval (Phase 3):** a separate code-graded **skills eval**, with gold from the tools themselves. The frozen test set stays untouched.

**Constraint / legality.**
- **Tool:** look up learnsets per game, ability and item availability, version exclusives and event-only Pokémon. The data is `structured/pokemon/learnsets_by_game.csv` and `species.csv`.
- **Eval:** code-generated traps, such as a move the Pokémon can't learn in that game, or an ability it can't have. Gold is from the tables.
- **Agent rule:** check legality before computing anything.

**Experiential / situational.** Retrieval should follow walkthrough order: the agent finds the walkthrough part for the player's game and progress (badges, last town) and answers from the next steps. The skills eval adds "where next / what to bring" scenarios with gold from walkthrough pages.

**Compositional / multi-hop.** This is the agent's job, combining lookups and tools. Dataset B shows multi-step plans, and the skills eval holds a few team-level questions.

**Epistemic / metacognitive.**
- **Dataset B:** examples that ask "which game?" when the answer depends on it, and that say clearly when something is held out or unknown.
- **Eval:** keep the `held_out` stratum, and score abstention separately from wrong answers.

## Calculation tools: what @smogon/calc covers and what we write (Phase 2)

**@smogon/calc is not installed yet.** We have `@pkmn/dex` and `@pkmn/data` in `pokesage/ingest/node/`, and the calc's `@smogon/calc/adaptable` entry can run on that same `@pkmn/data`.

**Confirmed from its README** (github.com/smogon/damage-calc, read 2026-11-11):
- "Damage calculator for all generations of Pokémon battling".
- `calculate(gen, attacker, defender, move, field)` returns a `Result` with damage rolls, ranges, descriptions and recoil/drain.
- Exports `Generations`, `Pokemon` (with item, nature, EVs, boosts), `Move` and `Field` (screens and side conditions).

**To verify on install** (expected from how Showdown players use it, not stated in the README):
- KO chance including hazards and end-of-turn damage.
- Weather, terrain, crits, Tera, Dynamax, Max Moves and Z-Moves, spread moves, multi-hit moves.
- Variable-power and fixed-damage moves.
- Stats computed from base stats, IVs, EVs and nature.

| Need | Formula dossier | Who computes it |
|---|---|---|
| Damage range, KO chance, recoil and drain | `damage`, `move-power`, `fixed-and-residual-damage` | **@smogon/calc** |
| Stat value at a level; IV and EV ranges from a stat (the inverse) | `stats` | `stat_value`, `stat_ranges` (ours; the calc's own stats if verified) |
| Who moves first (priority, Speed stages, Tailwind, Scarf, paralysis, Trick Room) | `turn-order` | `turn_order` (ours) |
| Hit chance (accuracy, stages, OHKO) | `stat-stages-and-accuracy` | `hit_chance` (ours) |
| Critical hit chance | `critical-hit` | `crit_chance` (ours) |
| Catch probability per ball, HP and status | `catching` | `catch_probability` (ours) |
| Experience gained, level from experience | `experience-and-training` | `exp_gain`, `level_from_exp` (ours) |
| Shiny odds (Masuda, Shiny Charm, chains) | `wild-encounters-and-rng` | `shiny_odds` (ours) |
| Escape and flee chance | `wild-encounters-and-rng` | `escape_chance` (ours) |
| Type matchups per generation | (CSV) | `type_effectiveness` (ours, over `type_chart_by_gen.csv`) |
| Can it learn the move, have the ability or item, in that game | (CSV) | `can_learn` (ours, over `learnsets_by_game.csv`, `species.csv`) |
| End-of-turn damage the calc doesn't model | `fixed-and-residual-damage` | `residual_damage` (ours) |
| Legends: Arceus and Legends: Z-A battles, Let's Go | `damage`, `turn-order` | ours if needed. These games are outside the calc, and Z-A is held out of training. |
| Minigames, glitches, size and weight | `minigames-and-glitches`, `wild-encounters-and-rng` | none planned: the agent answers from the dossier |

## Skills eval (Phase 3, eval set v2)

- **Size and grading:** 250 test and 85 dev rows inside `data/eval/{test,dev}.jsonl`, marked `grader: code`, written by `pokesage/synth/skills.py` ([dataset_a.md](dataset_a.md#eval-set-phase-3) has the table).
- **Strata:** table facts, legality traps, multi-hop lookups, clarify ("which game?"), walkthrough "where next", damage ranges, stat values, turn order, catch odds.
- **Gold:** the lookups (table facts, legality, multi-hop, clarify, walkthrough) take gold from the tables now. The calculations (damage, stat, turn order, catch) carry every input in `inputs`, with `answer: null` and `gold_pending: "tool:<name>"`, until the Phase 2 tools compute them. A numeric answer counts as correct inside the tool's range (damage rolls) or within a stated tolerance.
- **Reporting:** per stratum, next to the knowledge set's per-tier results. That shows where the fine-tune helps (recall) and where the agent should win (procedure, legality, multi-hop).

## Eval v3 coverage (2026-11-26, selected, not yet frozen)

Eval v3 replaces v2 for M7 v2 decisions. Rows per learning type, dev / test (code-graded + judge-graded):
- Declarative 34 / 79
- Temporal 34 / 79
- Legality 36 / 84
- Conceptual 29 / 68
- Procedural 38 / 89
- Strategic 38 / 89
- Experiential 34 / 79
- Compositional 38 / 89 (judge rows are multi-page)
- Epistemic 19 / 44

Difficulty D1/D2/D3 is 25/40/35 by construction. Build, rules and results: `docs/eval_v3.md` (private).

## Dataset B (planned, Phase 6: agent adapter S3)

> **Superseded 2026-11-25 (plan 31):** there will be no separate Dataset B or agent adapter. Its content (tool-use runs, clarify and abstain turns) is part of the single Dataset C; see [ft_strategy_v2.md](ft_strategy_v2.md). The original plan is kept below as written.

Tool-use trajectories, not facts:
- the question
- a short plan
- tool calls with their real outputs (legality, calculator, retrieval)
- the final answer, with stated assumptions

These cover procedural, legality, multi-hop and clarify/abstain turns. They're generated by the cleared OpenRouter models, with every tool output computed by our tools. No Claude runs in scripts.
