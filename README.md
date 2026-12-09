# PokéSage

**Can a small 9B open model become a fast, reliable domain expert, and what does fine-tuning actually buy you once you already have search and tool-using agents?**

PokéSage uses Pokémon as a stress-test for modern small-model engineering. Even if you have never played a Pokémon game, it is a tough benchmark for LLMs: thirty years of game releases ("generations") create constant **version drift**, where rules, item effects, and character stats shift across eras just like software docs, tax codes, or internal policies. Real questions force a system to combine **unstructured prose** (wikis and walkthroughs) with **strict relational databases and exact formulas**, where a slight arithmetic slip makes the answer flat wrong. Users also bring messy real-world inputs (community slang, overlapping character forms, and false premises), while newly released games act as a natural **post-cutoff holdout** to test whether a model checks fresh sources or hallucinates from stale memory. Because every rule and calculation has an objective ground truth, it lets us grade small models rigorously without proprietary data or guesswork.

Using **Qwen3.5-9B**, we built four progressively smarter architectures, from a bare model answering from memory up to a full multi-agent team, backed by a local knowledge base (70,312 wiki chunks, a 1.13M-row database, and 16 specialized tools). We then trained one lightweight LoRA fine-tune to teach the model *how* to reason concisely and use its tools, and stacked modern inference optimizations (weight merging, online FP8 quantization, built-in speculative decoding, and selective node thinking) to turn multi-minute agent runs into interactive responses.

This README walks through the project in four parts:
1. **[Part 1: Scaling the Architecture (Base Model Only)](#part-1-scaling-the-architecture-base-model-only):** how search, tools, and a multi-agent team lift accuracy from **18% to 85%**, and the hidden compute bill that comes with it.
2. **[Part 2: What Fine-Tuning Bought](#part-2-what-fine-tuning-bought):** how one ~$28 fine-tune made every system **2× to 9× faster**, cut serving costs by **50% to 84%**, fixed tool-calling failures, and let a single-loop agent nearly match the full multi-agent team at **~8× lower cost**, followed by the full **[System Architecture, Knowledge Base & Tools](#system-architecture-knowledge-base--tools)** breakdown.
3. **[Part 3: Serving Optimization & Orchestration Wins (FP8 + MTP + Selective Thinking)](#part-3-serving-optimization--orchestration-wins-fp8--mtp--selective-thinking):** how merging the adapter, quantizing to FP8, enabling built-in Multi-Token Prediction (MTP), and switching off thinking on orchestration nodes pushed answers **up to 18× faster than Base** on a single L40S GPU.
4. **[Part 4: What's Next?](#part-4-whats-next):** the post-training RL pipeline, draft-head fine-tuning, multi-tier caching, and locked test-set confirmation.

---

## The Four Systems at a Glance

Every system runs the exact same Qwen3.5-9B model. Only the architecture around it changes.

| System | How It Works | What It Unlocks |
|---|---|---|
| **S0: Closed-Book** | Question goes straight to the model; answers from memory alone. | The baseline floor. |
| **S1: Single-Pass RAG** | Searches a local wiki once and hands the top 7 relevant sections to the model. | Grounded facts and version history across game eras. |
| **S2: ReAct Agent** | One model in a loop with **16 tools** (database lookups, exact battle calculators, wiki search, walkthroughs), up to 8 tool calls / 6 turns. | Multi-step lookups and exact formula math. |
| **S3: Multi-Agent Graph** | A coordinated team of specialized steps: **Router → Planner → parallel Specialists → Writer (Composer) → Editor (Critic)**. | Splitting multi-part questions and double-checking answers before replying. |

---

## Part 1: Scaling the Architecture (Base Model Only)

Before doing any fine-tuning, we tested the untouched **Base Qwen3.5-9B** (with step-by-step reasoning turned on) on the same benchmark questions: 60% open-ended knowledge questions and 40% exact-answer math and rule checks.

![Better architecture, better answers: but the best one costs the most](docs/figures/readme/1_part1_base_ladder.png)

Each step up the ladder fixes a specific way the previous system breaks. Here is how that plays out on three real benchmark questions, with no Pokémon background required.

### Step 1: Memory breaks, and S1 Single-Pass RAG fixes it
> **Question:** *"What type is Magnemite?"*  
> **The catch (no Pokémon knowledge needed):** Characters have elemental classes ("types"), and game rules changed over time. In the 1996 originals (Gen 1), Magnemite was purely **Electric**; in every game since (Gen 2 to 9), it became **Electric/Steel**.

* **S0 Closed-Book (Wrong · 5,863 output tokens):** The model actually recalled the right answer at the start of its scratchpad, then second-guessed itself across **77 hesitation loops** (*"Wait, let me verify… Actually, starting from Generation IV?"*), finally outputting:
  > *"Magnemite is an Electric-type Pokémon."*
* **S1 Single-Pass RAG (Correct · 3,134 output tokens):** One wiki search pulled Magnemite's profile directly into the prompt, giving the model verified facts to cite:
  > *"Magnemite is currently classified as an Electric/Steel type Pokémon. Prior to Generation II (including Generation I), Magnemite was exclusively an Electric type."*

**Result:** Grounding answers with one search jumped accuracy from **18% → 70%**.

---

### Step 2: One-shot search hits a wall, and S2 ReAct Agent fixes it
> **Question:** *"Spheal evolves twice. What is the base Speed of its second evolution?"*  
> **The catch:** A classic two-hop lookup. "Evolves twice" means the character upgrades through a two-stage chain (Spheal → Sealeo → **Walrein**). You don't know Walrein's name from the question alone, so you have to find out *who* it is before looking up its Speed stat (**65**).

* **S1 Single-Pass RAG (Wrong · 1,150 output tokens):** One static search using the question's words found Spheal and Sealeo, **never retrieved Walrein's page**, and guessed:
  > *"The base Speed of Walrein (Spheal's second evolution) is 85."*
* **S2 ReAct Agent (Correct · 869 output tokens):** Instead of guessing, the agent walked the database chain step by step (`get_pokemon("Spheal")` → `get_pokemon("Sealeo")` → `get_pokemon("Walrein")`) and returned the exact stat:
  > *"Walrein, the second evolution of Spheal, has a base Speed of 65."*

The same advantage shows up on exact game math: on a battle-damage check (*how much % health does Volbeat's Double-Edge take off Skuntank?*), S1 guessed *"~17% to 20%"* from prose guides, while S2 looked up the stats and ran the official damage calculator (`damage_calc`) to hit the exact **34.2% to 40.4%** range.

**Result:** Adding tools lifted accuracy to **76%** while using *fewer* output tokens than S1.

---

### Step 3: A single loop drops details, and S3 Multi-Agent Graph fixes it
> **Question:** *"What exactly does Sacred Ash restore when used in Pokémon Crystal versus Pokémon HeartGold, and what are the restrictions on using it?"*  
> **The catch:** Three sub-questions across two different game releases. Sacred Ash is a rare healing item. In the older game (*Crystal*), it refills both health (**HP**) and move uses (**PP**); in the later remake (*HeartGold*), it refills HP **but no PP**. In both, it only works outside battle from your inventory and disappears after one use.

* **S2 ReAct Agent (Partial · 2,180 output tokens):** Ran three searches, tripped over broken JSON formatting on its first try, tried to call a nonexistent `answer` tool, and reported what the item heals while **forgetting the usage restrictions**.
* **S3 Multi-Agent Graph (Correct · 19,623 output tokens):** The **Router** classified the question, the **Planner** broke it into two separate sub-tasks (Crystal vs. HeartGold), the **Knowledge specialist** ran targeted searches for each game's rules and limits, the **Composer** wrote the cited response, and the **Critic** verified every sub-question was answered:
  > *"In Pokémon Crystal (Generation II), Sacred Ash fully restores the HP and PP of all Pokémon in the party, but it only works if there is at least one fainted Pokémon present… In Pokémon HeartGold (Generation IV…), Sacred Ash revives all fainted Pokémon and fully restores their HP, but it does not restore PP. Like Crystal, it can only be used outside of battle and is consumed after use."*

**Result:** S3 hit **85% accuracy**, the highest of all four systems.

### The Catch
Look at the bill on that Sacred Ash answer: **19,623 output tokens**, with over **10,300** spent by the Router and Planner just deciding *how* to split the work. Across the whole benchmark, Base S3 burned a median of **11.9k output tokens per question** (~**$2.71 per 1,000 queries** on a rented L40S GPU), leaving a single user waiting over four minutes for an answer. Great accuracy, painful speed and cost.

---

## Part 2: What Fine-Tuning Bought

### First, a lesson from what failed
Our first fine-tune (Phase 2) trained Qwen3.5-9B on 24,000 plain question-and-answer pairs. Closed-book memory improved, and **the tool-using agent collapsed from 64.5% down to 15.4%**. Training on plain Q&A taught the model to blurt out guesses from memory instead of calling its tools.

The fix wasn't tweaking training knobs; it was changing the data. **Dataset C** (12,449 examples, 43.1M tokens) formats every training row in the **exact prompt shape** each system uses in production: closed-book prompts, search-grounded prompts, and full multi-turn tool-calling traces. One rank-32 LoRA fine-tune (served at half strength) took roughly **$28 in total GPU rentals** across the entire project.

![Fine-tuning made every system cheaper, and none of them worse](docs/figures/readme/2_part2_pareto_hero.png)

Every system moved sharply **left** (far cheaper) while staying at or above base accuracy. The headline sits at the top left: **Finetuned S2 (84%, ~$0.35 / 1k queries) nearly matches Base S3 (85%, ~$2.71 / 1k queries) at roughly 8× lower estimated cost.**

---

### Win 1: Dramatically faster answers on every system (and why simply capping thinking doesn't work)

Before touching any serving optimizations, fine-tuning alone cut single-user wait times by roughly **2× to 9×** across all four systems, shrinking both the full wait and the time until the first answer word appears.

![Fine-tuning made every system answer sooner](docs/figures/readme/5_time_to_answer.png)

* **S0 Closed-Book (~9× faster):** Full answer drops from over two minutes (`128 s`) down to `15 s`, with the first answer word arriving in `12 s` instead of two minutes.
* **S1 Single-Pass RAG (~4× faster):** Full answer drops from `80 s` down to `19 s`, and the first word arrives in `13 s` instead of `75 s`.
* **S2 ReAct Agent (~2× faster):** Cuts single-user wait nearly in half (`28 s → 15 s`, first word `24 s → 10 s`), and under heavy multi-user load (48 concurrent requests in flight) S2 median wait drops by more than half (**110 s → 54 s**).
* **S3 Multi-Agent Graph (~4× faster):** Drops a 4.5-minute multi-agent pipeline (`273 s`) down to `70 s`.

**Why fine-tuning beats a simple token cap:** The speed gain comes from the model doing far less wasted work per question (shorter reasoning chains, fewer redundant tool calls, and almost zero turn-budget timeouts). To verify this was genuine **learned compression** rather than just cutting thoughts short, we ran a control experiment capping the untuned Base model to the finetuned model's own 90th-percentile thinking length on S1 RAG.

![Capping base's thinking is not the same as fine-tuning](docs/figures/readme/14_learned_compression_control.png)

Forcing Base to stop early broke it: accuracy **fell 8.7 points (`70% → 62%`)** and hallucinations jumped **+6 points (`15% → 21%`)**, while still spending twice as many tokens as the finetuned model (`1.4k` vs. `0.7k`). Fine-tuning taught the model to reach the right conclusion cleanly in half the space instead of getting cut off mid-thought.

---

### Win 2: Slashing overthinking across every system

Base Qwen3.5-9B didn't just reason at length. It reasoned *longest on the questions it got wrong*, looping through repetitive *"wait… hmm… let me double-check"* spirals. Fine-tuning cut output tokens by **2× to 10×** across every system.

![Fine-tuning cut the overthinking on every system](docs/figures/readme/3_part2_efficiency_and_s3.png)

* **S0 Closed-Book (10× fewer output tokens · 5,599 → 565):** Self-doubt loops fell from **54 per question down to 6**, dropping estimated GPU cost from `$1.05 → $0.17` per 1k queries.
* **S1 Single-Pass RAG (5× fewer output tokens · 3,457 → 711):** Estimated cost fell `$0.71 → $0.22` per 1k queries.
  * **Real example (in-game shop price, Villa TV):** Both models received the exact same search snippets showing *"TV ₽220,000"* and both answered correctly. Base spent **3,394 tokens** (22 re-check loops) agonizing over whether to include the currency symbol. The finetuned model checked the source and finished in **207 tokens** with zero hesitation loops.
* **S3 Multi-Agent Graph (4× fewer output tokens · 11,878 → 2,781 median; 13.2k → 3.8k mean):** Router overhead shrank from **2.3k → 0.2k**, Composer from **4.2k → 1.2k**, and Critic from **4.2k → 1.0k**, cutting estimated S3 cost from `$2.71 → $0.96` per 1k queries.
  * **Real example (boss reward check):** *"I beat the first gym leader in Pokémon Red and got the Boulder Badge. What does it do for me?"*

| S3 Multi-Agent Step | Base (`Qwen3.5-9B`) | Finetuned |
|---|---|---|
| Verdict | Correct (12.5% Attack boost, unlocks field move *Flash*, awards *TM34*) | Correct (same complete answer) |
| Router | 6,131 tokens | 254 tokens |
| Planner | 3,983 tokens | *(skipped, not needed)* |
| Knowledge specialist | 2,568 tokens (3 calls) | 764 tokens (2 calls) |
| Composer | 4,347 tokens | 904 tokens |
| Critic | 5,223 tokens | 850 tokens |
| **Total output tokens** | **22,252 tokens** (152 re-check loops) | **2,772 tokens** (8× fewer · 8 loops) |

---

### Win 3: A cleaner, more reliable ReAct Agent (S2)

S2 ReAct Agent saw the biggest accuracy and reliability lift, rising from **76% → 84%** while cutting median output tokens in half (`1,122 → 538`) and reducing tool calls from `3.14 → 1.91` per question.

![A more reliable agent, and RAG that no longer needs to think](docs/figures/readme/4_part2_s2_and_fast_rag.png)

* **Valid JSON on the first try:** `62% → 93%`
* **Failed tool calls fixed on the very next try:** `44% → 85%`
* **Ran out of turns (forced stop):** `11.3% → 0.7%`

**Real example (exact battle-math check: can one attack knock out an opponent in one hit?):**  
> A competitive rules question giving exact character levels, stat builds, and abilities (*Jumpluff using Energy Ball against Kyogre at Level 50*), asking whether the highest non-critical damage roll can knock the opponent out in one hit.

| | Base S2 | Finetuned S2 |
|---|---|---|
| **Verdict** | **Gave up** (declined to answer) | **Correct** (*"No: 90 max damage vs. 207 HP, ~43%"*) |
| **Tool calls** | 8 calls (**3 failed** calculator schema errors) | **1 call** (`damage_calc`, valid on first try) |
| **Model turns** | 7 (**ran out of turns**) | **2 turns** |
| **Output / Input tokens** | 5,578 out / 79,893 in | **1,051 out / 13,174 in** |

Base gathered every stat and knew the elemental matchup, yet couldn't format a valid JSON call to the damage calculator across three tries, hit its turn cap, and quit. The finetuned model nailed the tool schema on turn 1 and answered cleanly on turn 2.

---

### Win 4: "Instant Mode" RAG (matching reasoning-on accuracy with thinking switched off)

Switching thinking off on Base S1 RAG makes it fast, but accuracy drops from **70% to 56%** because the model starts refusing answerable questions. After fine-tuning, **Finetuned S1 with thinking off jumped to 70% in just 144 output tokens**, matching Base S1 *with thinking on* (70% at 3,457 tokens) using **~24× fewer output tokens**.

**Real example (held-item effect, Onix's berry in HeartGold):**  
> A player asks which consumable berry an Onix holds in *Pokémon HeartGold* and what it does if the character becomes confused in battle.

* **Base S1 (thinking off · 179 tokens):** Refused to answer, even though the retrieved wiki text explicitly named the **Persim Berry**.
* **Base S1 (thinking on · 5,359 tokens):** Correct (*Persim Berry, cures confusion*) after five thousand tokens of thinking.
* **Finetuned S1 (thinking off · 145 tokens):** Correct immediately, citing the exact source passages (`[E2]`, `[E5]`, `[E6]`).

*(Echoing Part 1: on "What type is Magneton?", Finetuned S1 with thinking off explained both the Gen 1 pure Electric and Gen 2+ Electric/Steel eras in **74 output tokens**, versus **3,316 tokens** for Base S1 with thinking on.)*

---

### System Architecture, Knowledge Base & Tools

PokéSage is engineered as a **zero-daemon, single-node analytical and retrieval stack**: every lookup, vector query, and damage calculation runs locally in-process with no external database servers.

Reading the diagrams:  
🟦 blue = the question coming in · 🟧 orange = a call to the model · ⬜ grey = plain code, no model · 🟨 yellow = a decision · 🟩 green = the final answer that leaves the system · 🟥 red = a failure.  
Solid arrows always happen; dashed arrows only sometimes; thick arrows lead to the final answer.

#### 1. System Execution Flows

**S1: Single-Pass RAG (`pokesage/agents/naive_rag.py`)**

```mermaid
flowchart LR
    Q["<b>Question</b>"]:::input --> S["<b>Search the wiki once</b><br/>keywords + meaning,<br/>same-game boost"]:::code
    S --> C["<b>Top 7 sections</b><br/>numbered E1 … E7"]:::code
    C --> L["<b>Qwen3.5-9B</b><br/>reads rules → sources → question,<br/>answers and cites E numbers"]:::model
    L --> V{"<b>Valid JSON?</b><br/>one repair call allowed"}:::decision
    V -->|yes| A["<b>Final answer</b><br/>with citations"]:::output
    V -.->|no| F["Scored as a failure"]:::fail
    classDef input fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#1e3a8a
    classDef model fill:#ffedd5,stroke:#ea580c,stroke-width:1.5px,color:#7c2d12
    classDef code fill:#f3f4f6,stroke:#6b7280,stroke-width:1px,color:#111827
    classDef decision fill:#fef9c3,stroke:#ca8a04,stroke-width:1.5px,color:#713f12
    classDef output fill:#dcfce7,stroke:#16a34a,stroke-width:3px,color:#14532d
    classDef fail fill:#fee2e2,stroke:#dc2626,stroke-width:1px,color:#7f1d1d
```

**S2: ReAct Agent (`pokesage/agents/react.py`)**

```mermaid
flowchart TD
    Q["<b>Question</b>"]:::input --> M["<b>Qwen3.5-9B</b><br/>sees the question, 16 tool descriptions<br/>and the answer format"]:::model
    M -->|"asks for a tool"| B{"<b>Budget left?</b><br/>8 tool calls · 6 turns"}:::decision
    B -->|yes| T["<b>Run the tool</b> (code)<br/>check arguments, block repeats;<br/>the result becomes evidence E1, E2 …"]:::code
    T -->|"result goes back to the model"| M
    B -.->|no| F["<b>Forced last turn</b><br/>no more tools: answer<br/>from the evidence so far"]:::model
    M ==>|"ready to answer"| A["<b>Final answer</b><br/>one repair call if the JSON is invalid"]:::output
    F ==> A
    classDef input fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#1e3a8a
    classDef model fill:#ffedd5,stroke:#ea580c,stroke-width:1.5px,color:#7c2d12
    classDef code fill:#f3f4f6,stroke:#6b7280,stroke-width:1px,color:#111827
    classDef decision fill:#fef9c3,stroke:#ca8a04,stroke-width:1.5px,color:#713f12
    classDef output fill:#dcfce7,stroke:#16a34a,stroke-width:3px,color:#14532d
    classDef fail fill:#fee2e2,stroke:#dc2626,stroke-width:1px,color:#7f1d1d
```

**S3: Multi-Agent Graph (`pokesage/agents/graph/`, LangGraph)**

```mermaid
flowchart TD
    Q["<b>Question</b>"]:::input --> G

    subgraph U["① Understand and plan"]
        G["<b>Guard + read</b> (code)<br/>reject empty or garbled input;<br/>find games, names, formats"]:::code
        R["<b>Router</b><br/>rules first, model only if unsure:<br/>question type, game, in scope?"]:::model
        P["<b>Planner</b><br/>splits multi-part questions into steps<br/>(simple ones get a fixed plan)"]:::model
        G --> R --> P
    end

    R -.->|"out of scope"| OOS["<b>Decline</b><br/>reply directly, skip evidence and critic"]:::output

    subgraph SP["② Gather evidence · Specialists (run in parallel, ≤ 3 turns each)"]
        SP_DATA["<b>Data specialist</b><br/>DuckDB lookups: stats, types,<br/>evolutions, legality, locations"]:::model
        SP_CALC["<b>Calculator specialist</b><br/>Exact battle math: damage rolls,<br/>stat ranges, speed, catch odds"]:::model
        SP_KNOW["<b>Knowledge specialist</b><br/>Wiki search and walkthroughs:<br/>lore, mechanics, story steps"]:::model
        SP_STRAT["<b>Strategist specialist</b><br/>Competitive meta: Smogon usage,<br/>movesets, matchups, checks"]:::model
        SP_DATA ~~~ SP_KNOW
        SP_CALC ~~~ SP_STRAT
    end

    J["<b>Join</b> (code)<br/>collect results and number evidence E1, E2 …"]:::code

    subgraph W["③ Write and check"]
        C["<b>Composer</b><br/>writes the answer from the cited evidence"]:::model
        CR{"<b>Critic</b><br/>code checks, then<br/>the model double-checks"}:::decision
        C --> CR
    end

    OUT["<b>Final answer</b>"]:::output

    P --> SP --> J --> C
    CR ==>|"passes, or 2 send-backs used"| OUT

    J -.->|"follow-up wave"| SP
    CR -.->|"rewrite"| C
    CR -.->|"find more evidence (+2 tool calls)"| SP

    style U fill:#fafafa,stroke:#d1d5db
    style SP fill:#fff7ed,stroke:#fb923c,stroke-dasharray: 5 3,color:#7c2d12
    style W fill:#fafafa,stroke:#d1d5db
    classDef input fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#1e3a8a
    classDef model fill:#ffedd5,stroke:#ea580c,stroke-width:1.5px,color:#7c2d12
    classDef code fill:#f3f4f6,stroke:#6b7280,stroke-width:1px,color:#111827
    classDef decision fill:#fef9c3,stroke:#ca8a04,stroke-width:1.5px,color:#713f12
    classDef output fill:#dcfce7,stroke:#16a34a,stroke-width:3px,color:#14532d
```


#### 2. Data Engineering & Hybrid Retrieval Pipeline
Raw data from **7 snapshotted sources** (PokeAPI, Pokémon Showdown, Smogon, Bulbapedia, Fandom, StrategyWiki, and Serebii) is normalized and split strictly by query geometry:
* **Entity-Centric Master Dossiers (`pokesage.kb.dossiers`):** Instead of forcing RAG to do fragile multi-hop joins across scattered files, per-generation stats, type histories, evolutions, and mechanics are pre-compiled into canonical Markdown dossiers (`22,736` merged unstructured documents).
* **In-Process Analytical Database (DuckDB):** `206` structured tables compile into one **13 MB read-only DuckDB file** (`data/kb/pokesage.duckdb`: **16 tables, 1,134,635 rows**). Thread-safe cursors (one cursor per worker thread) execute cross-generation filters and legality checks in milliseconds with zero server daemons.
* **Hybrid Retrieval & Parent Expansion (LanceDB):** Unstructured prose and dossiers split into **70,312 child chunks** mapped to **38,344 parent sections** in serverless LanceDB. Every search executes four stages:
  1. **Dual Recall:** Dense vectors (`pplx-embed`, top 50) + sparse BM25 lexical search (top 50).
  2. **Fusion:** Reciprocal Rank Fusion (RRF), retaining top 30 candidates.
  3. **Game-Aware Reranking:** Rule-based reranker boosting passages matching the game or generation named in the query (top 10).
  4. **Small-to-Big Expansion:** Expands top hits to up to **7 full parent sections (≤ 7,500 tokens)** numbered `[E1]…[E7]` for strict citation validation. If either dense or BM25 fails, retrieval degrades gracefully and flags `degraded`.

#### 3. The 16 Agent Tools (`pokesage.tools.registry`)
Every numerical lookup and combat formula is offloaded from model weights to Pydantic-validated DuckDB queries or Smogon's battle engine. Failures return typed errors (`not_found` with did-you-mean hints, `bad_argument`, `unsupported_game`, `service_down`) rather than crashing the loop, and exact duplicate calls return the original evidence ID marked `duplicate_of`.

| Category | Tool | Technical Function |
|---|---|---|
| **Database Lookups (7)** | `get_pokemon` | Queries DuckDB for per-generation typing, base stats, abilities, and evolution chains (supports `gen="all"` grouped runs). |
| | `get_move` | Fetches exact move power, accuracy, PP, category, targeting, and generation-specific mechanics. |
| | `get_learnset` | Returns a Pokémon's full learnset filtered by game/generation and acquisition method. |
| | `can_learn` | Deterministic legality verifier checking whether Pokémon *X* can legally learn move *Y* (including pre-evolution and transfer-legal notes). |
| | `ability_legal` | Checks whether a specific ability is legal on a Pokémon in a target generation or form. |
| | `find_pokemon` | Multi-predicate SQL filter across stats, types, abilities, and generations for open-ended discovery queries. |
| | `where_to_find` | Looks up wild encounter locations, methods, levels, and catch availability by game. |
| **Deterministic Calculators (6)** | `damage_calc` | Wraps Smogon's `@smogon/calc` engine behind a thread-safe worker lock to compute exact HP damage rolls, percentages, and KO odds. |
| | `stat_value` | Computes exact in-game stat integers from base stats, level, nature, IVs, and EVs. |
| | `stat_ranges` | Calculates minimum and maximum possible stat bounds for a Pokémon at a given level. |
| | `turn_order` | Resolves speed-tier comparisons factoring in stats, natures, modifiers, and priority brackets. |
| | `catch_probability` | Runs generation-accurate capture-rate math given HP (`"full"`, `"one_hp"`, or ratio), status, and Poké Ball type. |
| | `type_effectiveness` | Computes exact offensive and defensive multipliers (`0×` to `4×`, or full `"all"` defensive charts) using generation-specific type charts. |
| **Wiki & Meta Search (2)** | `search_knowledge` | Exposes the LanceDB hybrid search pipeline (dense + BM25 + RRF + game reranker + parent expansion) as an agent tool. |
| | `get_usage` | Retrieves Smogon competitive tier usage percentages, common teammates, and recommended sets. |
| **Walkthroughs (1)** | `walkthrough_next` | Game-progression resolver answering *"I just finished milestone X in game Y, where do I go next?"* |

#### 4. Fine-Tuning Recipe & Evaluation Harness
* **Multi-System Request-Shape Training (Dataset C):** `12,449` rows (`43.1M` tokens) spanning all five production prompt shapes (`C1` closed-book `7,540`, `C2` RAG synthesis `1,486`, `C3` S3 composer `835`, `C4` S2 tool traces `2,150`, `C5` live multi-turn S2/S3 runs `438`), distilled from DeepSeek and Qwen teachers and screened by a GLM judge (`$4.70` generation spend for C3 to C5).
* **Adapter Training & Serving:** LoRA `r=32` targeting **every linear layer** (attention, MLP, and Qwen3.5's Gated DeltaNet linear-attention projections), trained for 1 epoch (`lr=1e-4`, batch 32, 390 steps; best checkpoint at step 325, scaled to `α=16`). Served on a single L40S via **vLLM** (`--enable-per-request-metrics`), first as a dynamic LoRA adapter and then upgraded to a merged **FP8 + MTP** serving stack (detailed in Part 3 below).
* **Paired Evaluation Pipeline (`eval v3`):** Every system outputs a strict JSON `Answer` contract (`answer_type`, `answer`, `value`, `game_assumed`, `assumptions`, `citations`, `confidence`, `flags`) with one automatic JSON repair pass and full per-call trace logging (`runs/<run_id>/trace.jsonl`). Paired runs are tested with exact McNemar tests, Holm-Bonferroni corrections, validated single-user latency models, throughput-fitted GPU cost models, and multi-rubric faithfulness audits.

```mermaid
flowchart LR
    Q["<b>Question</b><br/>from the evaluation set"]:::input --> SYS["<b>One of the four systems</b><br/>S0 · S1 · S2 · S3"]:::model
    SYS --> A["<b>Final answer</b><br/>JSON: answer, value,<br/>citations, confidence"]:::output
    A --> GR{"<b>How is it graded?</b>"}:::decision
    GR -->|"skill questions (120)"| CODE["<b>Code check</b><br/>against exact gold"]:::code
    GR -->|"knowledge questions (180)"| JUDGE["<b>LLM judge</b> (GLM 5.3 Flash)<br/>against a reference answer"]:::model
    CODE --> R["<b>Saved per question</b><br/>answer, verdict, tokens, trace"]:::code
    JUDGE --> R
    classDef input fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#1e3a8a
    classDef model fill:#ffedd5,stroke:#ea580c,stroke-width:1.5px,color:#7c2d12
    classDef code fill:#f3f4f6,stroke:#6b7280,stroke-width:1px,color:#111827
    classDef decision fill:#fef9c3,stroke:#ca8a04,stroke-width:1.5px,color:#713f12
    classDef output fill:#dcfce7,stroke:#16a34a,stroke-width:3px,color:#14532d
    classDef fail fill:#fee2e2,stroke:#dc2626,stroke-width:1px,color:#7f1d1d
```

---

## Part 3: Serving Optimization & Orchestration Wins (FP8 + MTP + Selective Thinking)

Fine-tuning cut the number of tokens each system needs to generate. Next, we attacked the **serving layer and S3 graph orchestration** so every remaining token streams out dramatically faster on the exact same single 48 GB L40S GPU.

We stacked three serving upgrades on top of the finetuned model:
1. **Merge the LoRA adapter into the base weights:** Serving a live LoRA adapter adds extra matrix math to every single token, slowing single-user decode by ~11% to 12% (`39` vs. `44 tok/s`). Merging the adapter into the model weights removes that tax completely with verified exact parity.
2. **Turn on built-in MTP speculative decoding:** Qwen3.5 ships with a lightweight Multi-Token Prediction (MTP) head built directly into the model. On each forward pass, it guesses the next token so the main model verifies **two tokens in a single pass** (hitting **81% to 84% draft acceptance**, or ~1.75 tokens per step).
3. **Quantize weights to online FP8 (W8A8) at load:** Shrinking weights from 16-bit to 8-bit floats runs natively on the L40S's FP8 Tensor Cores with zero calibration data required, and **stacks cleanly with MTP** without breaking draft acceptance (`81.4%` accepted).

### Win 1: Every serving lever stacks cleanly (2.5× adapter decode speed, 1.5× busy throughput)

Testing each optimization step by step shows how cleanly the gains compound: merging recovers Base speed (`39 → 44 tok/s`), FP8 alone pushes decode to `63 tok/s`, MTP alone hits `69 tok/s`, and combining **Merged + FP8 + MTP** jumps to **96 tok/s** (**2.5× the LoRA adapter** and **2.2× Base** at 1k context).

![Each serving trick adds speed, and FP8 and MTP stack: 2.5x the adapter](docs/figures/readme/13_serving_decode_ladder.png)

Those speedups hold across longer contexts and high multi-user concurrency as well: **88 tok/s** at 8k context (`11.3 ms` between tokens), **72 tok/s** at 32k context, **13,968 tok/s** prompt prefill (+41% over LoRA), and **1,165 generated tok/s** with 48 requests in flight (**1.54× the adapter**).

![A faster way to serve the finetuned model: about twice the speed](docs/figures/readme/7_speed_fp8mtp.png)

---

### Win 2: 39% smaller weights and 30% more KV cache capacity on the same GPU

Enabling MTP in full 16-bit precision (BF16) normally costs 16% of your KV cache capacity because the draft head keeps its own cache (`698k → 586k` tokens). Quantizing the merged weights to **FP8** shrinks the model footprint by **39%** (`17.2 → 10.5 GiB`) and hands all **6.4 GiB** of freed VRAM straight back to vLLM's KV cache.

![FP8 shrinks the weights 39%, so the GPU holds 30% more conversation](docs/figures/readme/12_vram_and_kv_capacity.png)

| Serving Metric (Single 48 GB L40S) | Base (BF16) | Finetuned (LoRA) | Finetuned (BF16 + MTP) | Finetuned (FP8 + MTP) |
|---|---|---|---|---|
| **Weights in GPU memory** | 16.71 GiB | 16.92 GiB | 17.16 GiB | **10.49 GiB (-39%)** |
| **KV cache capacity** | 698k tokens | 688k tokens | 586k tokens | **763k tokens (+30% vs. BF16+MTP)** |
| **Full 73k-token requests at once** | 9.5 | 9.3 | 7.9 | **10.3 (+9% vs. Base)** |
| **One-user decode (1k / 8k / 32k ctx)** | 44 / 44 / 42 tok/s | 39 / 39 / 38 tok/s | 69 / 65 / 56 tok/s | **96 / 88 / 72 tok/s (up to 2.5× LoRA)** |
| **Time between tokens (8k ctx)** | 22.9 ms | 25.8 ms | 15.4 ms | **11.3 ms** |
| **10k-token prompt prefill** | 11,570 tok/s | 9,917 tok/s | 11,177 tok/s | **13,968 tok/s (+41% vs. LoRA)** |
| **Busy server (48 requests in flight)** | 803 tok/s | 755 tok/s | 948 tok/s | **1,165 tok/s (1.54× LoRA)** |

---

### Win 3: Compounding end-to-end latency wins, up to 18× faster than Base

Because fine-tuning's token compression and FP8 + MTP's serving speed **multiply together**, wait times drop by another **~2×** on top of fine-tuning alone across every single system.

![Fine-tuning plus a faster server: answers up to 18x sooner](docs/figures/readme/6_time_to_answer_fp8mtp.png)

* **S0 Closed-Book:** `128 s → 7.3 s` (**18× faster** than Base; `1.0 s` with thinking off).
* **S1 Single-Pass RAG:** `80 s → 8.4 s` (**9.5× faster**; `2.1 s` with thinking off, first word in **0.4 s**).
* **S2 ReAct Agent:** `28 s → 8.4 s` (**3.3× faster**; `3.5 s` with thinking off at **80% accuracy**, first word in **1.8 s**).
* **S3 Multi-Agent Graph:** `273 s → 34.0 s` (**8.0× faster**, with p95 tail wait dropping from `636 s` down to `112 s`).

---

### Win 4: Keeping accuracy and low cost across the stack

Moving from dynamic LoRA serving to merged **FP8 + MTP** preserves the finetuned model's token compression and low cost across every system, holding S0, S1 RAG, and S3 Multi-Agent Graph accuracy right in line with full-precision serving while trimming busy-server cost per 1,000 queries even further (S1 `$0.20`, S2 `$0.34`, S3 `$0.90`).

![Fine-tuning keeps the accuracy and cuts what each answer costs](docs/figures/readme/9_accuracy_and_cost_fp8mtp.png)

---

### Win 5: Selective thinking on S3 nodes (from 273 s down to 19 s, 14.2× faster)

In the S3 graph diagram above, the **Router**, **Planner**, and **Critic** handle constrained orchestration and validation, while the **Specialists** and **Composer** carry the real domain reasoning. Switching thinking **off** on Router, Planner, and Critic while keeping thinking **on** for Specialists and Composer delivered our strongest full-stack result:

![S3 Multi-Agent Graph: from 273 s to 19 s per answer, same accuracy](docs/figures/readme/11_s3_end_to_end_journey.png)

* **Peak accuracy on merged BF16 (87.3%):** Turning thinking off on those three orchestration nodes cut another **36%** of output tokens while pushing accuracy up to **87.3%** (the highest score in the entire project, with lower hallucinations than full-thinking S3).
* **Interactive multi-agent speed on FP8 + MTP (19 s · 14.2× faster):** Stacking selective thinking onto **FP8 + MTP** brought S3's median single-user wait all the way down from **273 s (Base) → 70 s (Fine-tuning) → 34 s (+ Merge, FP8 & MTP) → 19 s (+ Selective Thinking)**, holding **84% accuracy**, **100% first-try JSON**, and cutting estimated GPU cost to **$0.73 per 1,000 queries** (down from **$2.71** on Base).

---

## Part 4: What's Next?

Supervised fine-tuning (SFT) compressed reasoning up to 10×, and our Merge + FP8 + MTP + Selective Thinking stack pushed end-to-end latency down by up to 18×. Because the model is now fast and concise, the next wave focuses on **breaking past the SFT accuracy ceiling** and locking down final production benchmarks:

* **Post-Training RL Pipeline (Now 10× Cheaper to Run):** With concise thinking traces and ~96 tok/s FP8 + MTP generation, online RL rollouts are dramatically faster than starting from the base model:
  * **Targeted Mini-DPO on Model Errors:** Mine `(chosen, rejected)` preference pairs directly from the finetuned model's wrong answers, ignored-evidence rows, and thinking-off hallucinations to sharpen evidence faithfulness and abstention boundaries.
  * **Verifiable-Reward RL (GRPO / GSPO):** Optimize directly against deterministic Python and DuckDB reward signals, rewarding exact match, valid source citations, and compact reasoning while penalizing confident misses more heavily than honest abstentions.
  * **Multi-Turn Agentic RLVR:** Wire live DuckDB and LanceDB tool loops into multi-turn RL rollouts to push single-agent S2 accuracy past the multi-agent graph.
* **Next-Level Systems & Serving Plays:**
  * **Fine-Tuning the MTP Draft Head (or Eagle-3):** Train the lightweight speculative draft head directly on the finetuned model's own JSON and Pokémon vocabulary to push draft acceptance even higher than the frozen base head's 81%.
  * **Multi-Tier Caching & High-Concurrency Saturation:** Layer a semantic query cache, a deterministic tool-result cache for repeated stat/damage lookups, and vLLM KV-prefix caching (`--enable-prefix-caching`), then sweep concurrency above 48 requests (64 to 96 in flight) to fully utilize the +30% extra KV cache unlocked by FP8.
  * **Heterogeneous Multi-Agent Serving:** Keep our fast FP8 + MTP 9B model on Router, Specialists, and Critic while routing only the final Composer synthesis on the hardest multi-hop queries to a heavier 27B or MoE model.

---

## Quickstart & Reproducing the Results

Build the local knowledge base and run the offline test suite:

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/python -m pokesage.ingest          # raw snapshots (~1¼ hours)
.venv/bin/python -m pokesage.process         # clean each source (~6 minutes)
.venv/bin/python -m pokesage.kb.dossiers     # entity and formula dossiers (~2 minutes)
.venv/bin/python -m pokesage.merge           # unified corpus in data/merged/ (~1 minute)
.venv/bin/python -m pokesage.kb.chunks       # RAG chunks in data/index/
.venv/bin/python -m pokesage.retrieval.build # LanceDB index (vectors + BM25)
.venv/bin/python -m pytest                   # offline tests (a few seconds)
```

Reproduce every metric and chart from saved traces (no GPU required):

```bash
pip install -e ".[dev,report]"
scripts/r10/fetch_traces.sh                  # download saved model traces
python -m pokesage.eval r10                  # base vs finetuned metrics -> data/eval/v3/r10/
python scripts/r10/readme_plots.py           # core README charts -> docs/figures/readme/
python scripts/r13/plots.py                  # FP8 + MTP serving comparison charts
python scripts/r10/plots.py                  # full technical charts -> docs/figures/r10/
```

---

## Repository Map & Further Reading

```text
PokeSage/
├── configs/        ingest, synthesis, retrieval, agents, LLM aliases (no secrets)
├── data/           raw/ snapshots, processed/, merged/ corpus, synth/, eval/ frozen sets
├── docs/           write-ups and figures/ (readme/ charts here, r10/ and compare/ detailed charts)
├── pokesage/       ingest/, process/, kb/, merge/, synth/, retrieval/, tools/, agents/ (S0-S3), eval/, finetune/
├── scripts/        m7/ (rented-GPU runner), r10/, r12/, r13/ (trace fetch + chart scripts)
└── tests/          offline test suite (pytest)
```

* **Full fine-tuning report & statistical tests:** [`docs/r10_writeup.md`](docs/r10_writeup.md)
* **Complete metric tables:** [`data/eval/v3/r10/tables.md`](data/eval/v3/r10/tables.md)
* **System & agent architecture:** [`docs/agent_architecture.md`](docs/agent_architecture.md)
* **Dataset C construction:** [`docs/dataset_C.md`](docs/dataset_C.md)