# Indexing and hybrid retrieval: vectors + chunks → a searchable index

Retrieval is how the model gets its evidence: a question goes in, a few sections of the corpus come out. This page records how the index is built, every parameter and why it has that value, the reranker, what was measured, and what a large system would do differently.

**Status (2026-11-13):** the base chunk set is indexed and checked, and both sides are measured on real questions. Hybrid search puts the right chunk in the top 10 for 92.5% of 928 questions and the answer's quote in the model's context for 94.3% (92.6% on 2,181 questions kept out of tuning). Settings, all chosen by experiment: hybrid 1 : 1, query expansion off, 7 parent sections (round 1), and a reranker with only the game rule (round 2), which cut the context's text about other games from 15% to 2% for questions that name a game. The benchmark's questions were written by one model from their own page, which flatters some settings; how that is guarded against is in "Overfitting".

**Two embedders since 2026-11-13** (roadmap ME). These numbers are for **Qwen3-Embedding-0.6B** (`configs/retrieval_qwen.yaml`, index `data/index/lancedb/`), the setup the cloud run uses. On the Mac, `configs/retrieval.yaml` now uses **pplx-embed-v1-0.6b through OpenRouter** (index `data/index/lancedb_pplx/`), because no embedding model runs locally and every new question needs a vector. pplx is 1.7 points lower on "right chunk in top 10" (90.8%) and 1.4 points lower on "quote in context" (91.2%) on the confirm split, and 4.3 points lower on low-copy questions. See "Local embedder: pplx-embed through OpenRouter".

```bash
.venv/bin/python temp_files/scripts/check_vectors.py              # sanity checks on the vectors that came back, 4 seconds
.venv/bin/python -m pokesage.retrieval.build           # build the index for the set in configs/retrieval.yaml, 50 seconds
.venv/bin/python -m pokesage.retrieval.bench index     # self-check, HNSW recall against exact search, latency
.venv/bin/python -m pokesage.retrieval.bench eval      # retrieval quality: keyword, dense, hybrid; reranker on and off
.venv/bin/python -m pokesage.retrieval.bench eval --split confirm --save temp_files/review/bench   # on questions kept out of tuning
.venv/bin/python scripts/query_vectors.py bundle --config configs/retrieval_qwen_precomputed.yaml FILES  # questions + Colab notebook (Qwen)
.venv/bin/python scripts/query_vectors.py check --config configs/retrieval_qwen_precomputed.yaml --zip dist/queries_output.zip FILES  # parity, append, coverage
.venv/bin/python -m pokesage.retrieval.embed chunks --out data/index/pplx          # embed the chunks through OpenRouter (pplx), 6 min, $0.09
.venv/bin/python -m pokesage.retrieval.embed questions --out data/index/pplx/queries  # the benchmark questions, 20 s
.venv/bin/python -m pokesage.retrieval.bench eval --config configs/retrieval_qwen.yaml    # any command on the Qwen index
```

Code: `pokesage/retrieval/`. Settings: `configs/retrieval.yaml` (pplx, local) and `configs/retrieval_qwen.yaml` (Qwen). Tests: `tests/test_retrieval.py`. No model runs on the Mac; the pplx embedder is an API call.

## The pipeline

```
question ─ read once ─┬─ embed ──── dense search (meaning) ──┐
 (games, names, terms) └─ tokenize ─ BM25 search (words) ─────┴─ fusion ─ drop repeats ─ reranker (game rule) ─ parent sections
```

- **Dense search** compares the question's vector with every chunk's vector. It finds a passage that says the same thing in different words.
- **BM25** is keyword search: a chunk scores higher the more rare words it shares with the question. It finds the exact name, code or number ("TM32", "Lv. 34") that a vector blurs.
- **Hybrid** means both run and their results are merged, because each misses what the other catches.
- The question is **read once** (`query.py`): which games, generations, names and formats it mentions, and its search terms. Every later stage uses that one result.
- The model is not shown the matching chunk but its **parent section**, a larger piece of the page ([chunking.md](chunking.md)).

## A worked example, end to end

A real run on the live index (2026-11-13, shipped settings), copied from the program's output. Long texts are cut with `[…]`. Both sides run: the question's vector was made on Colab and is looked up, so no model runs on the Mac.

```python
from pokesage.retrieval.retriever import Retriever, render
r = Retriever.from_config()
res = r.search("In Pokémon Omega Ruby and Alpha Sapphire, does the Move Deleter in Lilycove City "
               "charge a fee to make a Pokémon forget a move?")
```

The right chunk is known: this is a Dataset A train question written from `walkthroughs/omega-ruby-alpha-sapphire/pokemon-omega-ruby-and-alpha-sapphire-part-13.md#5`, which says "the Move Deleter's services are free of charge".

### 1. The question is read once

```
terms:    pokemon omega ruby alpha sapphire move deleter lilycove city charge fee make pokemon forget move
games:    omega-ruby-alpha-sapphire      generations: 6      entities: lilycove city      formats: none
```

- Stop words are dropped ("in", "does", "the", "a", "to") and "Pokémon" loses its accent.
- The same question, with the instruction in front, is the text whose vector the dense side uses.
- Query expansion is off. Switched on, it would add `game_omega-ruby-alpha-sapphire`, `gen6`, `hoenn` and `oras`, and nothing for Ruby/Sapphire or Emerald ("Query expansion" below).

### 2. BM25 returns 50 candidates

| # | BM25 | Chunk | Header | About ORAS? |
|---|---|---|---|---|
| 1 | 57.88 | `dossiers/location/lilycove-city.md#7` | Lilycove City › Places of interest › Move Deleter's house | yes (page covers Ruby/Sapphire, Emerald, ORAS) |
| 2 | 46.15 | **`walkthroughs/omega-ruby-alpha-sapphire/…part-13.md#5`** | Walkthrough: ORAS / Part 13 › Lilycove City | yes: the right chunk |
| 3 | 40.86 | `walkthroughs/emerald/pokemon-emerald-part-13.md#11` | Walkthrough: Emerald / Part 13 › Lilycove City | no (Emerald) |
| 4 | 38.55 | `games/omega-ruby-alpha-sapphire/useful.md#2` | ORAS: Useful Characters (Serebii) | yes |
| 5 | 38.19 | `walkthroughs/ruby-sapphire/lilycove-city.md#5` | Ruby and Sapphire / Lilycove City › Places of Interest (StrategyWiki) | no (Ruby/Sapphire) |
| 6 | 36.48 | `walkthroughs/ruby-sapphire/pokemon-ruby-and-sapphire-part-13.md#12` | Walkthrough: Ruby and Sapphire / Part 13 › Lilycove City | no |
| 7 | 36.27 | `dossiers/location/lilycove-museum.md#0` | Lilycove Museum | yes, but not about the Move Deleter |
| 8 | 35.77 | `dossiers/location/canalave-city.md#2` | Canalave City › Geography | no (Gen 4) |

BM25 has the right chunk second. "Ruby" and "Sapphire" are words of the question, so the Ruby/Sapphire and Emerald walkthroughs of the same city score nearly as high: BM25 cannot tell "Omega Ruby" from "Ruby".

### 3. Dense search returns 50 candidates

| # | Cosine | Chunk | About ORAS? |
|---|---|---|---|
| 1 | 0.758 | `dossiers/location/lilycove-city.md#7` (Move Deleter's house) | yes |
| 2 | 0.745 | `walkthroughs/ruby-sapphire/lilycove-city.md#5` | no (Ruby/Sapphire) |
| 3 | 0.738 | `games/omega-ruby-alpha-sapphire/useful.md#2` | yes |
| 4 | 0.705 | `dossiers/location/lilycove-city.md#24` (the page's trainer lists) | yes, but not about the Move Deleter |
| 5 | 0.703 | **`walkthroughs/omega-ruby-alpha-sapphire/…part-13.md#5`** | yes: the right chunk |
| 6 | 0.658 | `dossiers/location/blackthorn-city.md#4` (Move Deleter and Move Tutor) | no (Johto) |
| 7 | 0.651 | `dossiers/trainer/may.md#17` (ORAS, fourth battle, which is in Lilycove) | yes, but not about the Move Deleter |
| 8 | 0.645 | `walkthroughs/firered-leafgreen/fuchsia-city.md#4` | no (Kanto's Move Deleter) |

The dense side finds what the question means: "a Move Deleter, and what it costs". That brings the Move Deleters of other regions (rows 6 and 8), which share no rare word with the question except "deleter".

### 4. Fusion

Each list gives a chunk `1 / (60 + rank)`, and the two are added.

| New # | Keyword rank | Dense rank | Fused | Chunk |
|---|---|---|---|---|
| 1 | 1 | 1 | 0.0328 | `lilycove-city.md#7` |
| 2 | 5 | 2 | 0.0315 | `ruby-sapphire/lilycove-city.md#5` |
| 3 | 2 | 5 | 0.0315 | **the right chunk** |
| 4 | 4 | 3 | 0.0315 | `omega-ruby-alpha-sapphire/useful.md#2` |
| 5 | 11 | 6 | 0.0292 | `blackthorn-city.md#4` |
| 6 | 21 | 4 | 0.0280 | `lilycove-city.md#24` |
| 7 | 12 | 12 | 0.0278 | `characters/move-deleter.md#0` |
| 8 | 3 | 24 | 0.0278 | `emerald/pokemon-emerald-part-13.md#11` |
| 9 | 9 | 16 | 0.0277 | `fuchsia-city.md#4` |
| 10 | 25 | 8 | 0.0265 | `firered-leafgreen/fuchsia-city.md#4` |

- First place is `1/61 + 1/61 = 0.0328`: both sides agreed.
- Places 2 to 4 are a tie. Ranks 5 and 2 give `1/65 + 1/62`, ranks 2 and 5 give the same sum, and ranks 4 and 3 differ from it only in the fifth decimal. Fusion sees ranks, not scores, so it cannot say that the Ruby/Sapphire page is the weaker match.
- The Emerald walkthrough, third for BM25, falls to 8 because the dense side had it at 24. Agreement between the two sides is what fusion rewards.

### 5. The reranker: the game rule

The question names Omega Ruby and Alpha Sapphire, so each chunk tagged with that game (or whose header names it) gets `× 1.30`, and each chunk tagged with other games only gets `× 0.70`. A chunk tagged "all games" or untagged is left as it is. No other rule is on, and no chunk is dropped for its section or page.

| New # | Fused # | Fused | Game | Score | Chunk |
|---|---|---|---|---|---|
| 1 | 1 | 0.0328 | +0.30 | 0.0426 | `lilycove-city.md#7` (Move Deleter's house) |
| 2 | 3 | 0.0315 | +0.30 | 0.0410 | **the right chunk** |
| 3 | 4 | 0.0315 | +0.30 | 0.0409 | `omega-ruby-alpha-sapphire/useful.md#2` |
| 4 | 6 | 0.0280 | +0.30 | 0.0364 | `lilycove-city.md#24` (trainer teams) |
| 5 | 11 | 0.0261 | +0.30 | 0.0340 | `lilycove-department-store.md#0` |
| 6 | 12 | 0.0261 | +0.30 | 0.0340 | `lilycove-city.md#22` (ORAS trainers) |
| 7 | 14 | 0.0251 | +0.30 | 0.0326 | `lilycove-city.md#23` |
| 8 | 16 | 0.0250 | +0.30 | 0.0325 | `lilycove-city.md#0` (the page's opening) |
| 12 | 2 | 0.0315 | −0.30 | 0.0221 | `ruby-sapphire/lilycove-city.md#5` |
| 13 | 5 | 0.0292 | −0.30 | 0.0205 | `blackthorn-city.md#4` (Johto's Move Deleter) |
| 14 | 7 | 0.0278 | −0.30 | 0.0194 | `characters/move-deleter.md#0` |
| 15 | 8 | 0.0278 | −0.30 | 0.0195 | `emerald/pokemon-emerald-part-13.md#11` |

- **A ±0.30 boost acts almost like a filter here.** Fused scores in the top 30 differ by less than 1.6 times, and 1.30 / 0.70 is 1.86. So every chunk of the asked game ends above every chunk of other games only. The rule was meant to reorder near-ties; after fusion, nearly everything is a near-tie.
- **Right:** the Ruby/Sapphire walkthrough, the Emerald walkthrough and Johto's Move Deleter are gone.
- **The cost, on this very question:** the general Move Deleter page is tagged with 16 games but not ORAS, although Move Deleters exist there. It is marked down like a page of another game. That is a gap in the page's tags, and the rule trusts it.
- **The freed places go to the right game, not the right topic:** Lilycove's trainer lists and department store come up because they are ORAS pages.

### 6. From chunks to what the model reads

The top chunks are swapped for their parent sections, up to 7 parents and 7,500 tokens. Here: 7 sources, 6,565 tokens.

| Source | Built from | Tokens | Says the service is free? |
|---|---|---|---|
| [1] | parent section of `lilycove-city.md#7`, plus the dossier's summary block | 542 | yes |
| [2] | the right chunk; it has no parent, so the chunk before and after it are added | 1,535 | yes |
| [3] | `useful.md#2`, the same way | 1,317 | no (Name Rater, massage, happiness checker) |
| [4] | `lilycove-city.md#24`, the same page as [1] | 907 | no (trainer teams) |
| [5] | `lilycove-department-store.md#0` | 565 | no |
| [6] | parent section of `lilycove-city.md#22` (ORAS trainers) | 880 | no |
| [7] | `lilycove-city.md#0`, the page's opening | 819 | no |

### 7. The context block in the prompt

`render(res.contexts)` gives the text below. This, with the question and the system prompt, is what the model sees.

```
[1] Lilycove City › Places of interest › Move Deleter's house | location | Ruby/Sapphire, Emerald, Omega Ruby/Alpha Sapphire | Bulbapedia
(page: dossiers/location/lilycove-city.md)

Summary of the page:
**Lilycove City** is located in eastern Hoenn and is one of the many cities that is connected to the sea.
[…] Finally, it is home to the Move Deleter.
[…]
For no charge, the Move Deleter will make a Pokémon forget a move it knows. […]

---

[2] Walkthrough:Pokémon Omega Ruby and Alpha Sapphire/Part 13 › Lilycove City | walkthrough | Omega Ruby/Alpha Sapphire | Bulbapedia
(page: walkthroughs/omega-ruby-alpha-sapphire/pokemon-omega-ruby-and-alpha-sapphire-part-13.md)

**Other Items**

| Item | Location | Games |
|---|---|---|
| Big Pearl | Randomly found by smashing breakable rocks | OR AS |
[…]
Unlike the Move Reminder in Fallarbor Town, the Move Deleter's services are free of charge. […]

---

[3] Pokémon Omega Ruby & Alpha Sapphire  - Useful Characters | game feature | Omega Ruby/Alpha Sapphire | Serebii
[…]

---

[4] Lilycove City | location | Ruby/Sapphire, Emerald, Omega Ruby/Alpha Sapphire | Bulbapedia
[…]

---

[5] Lilycove Department Store | location | Ruby/Sapphire, Emerald, Omega Ruby/Alpha Sapphire | Bulbapedia
[…]

---

[6] Lilycove City › Trainers › Pokémon Omega Ruby and Alpha Sapphire | location | Omega Ruby/Alpha Sapphire | Bulbapedia
[…]

---

[7] Lilycove City | location | Ruby/Sapphire, Emerald, Omega Ruby/Alpha Sapphire | Bulbapedia
[…]
```

The answer is in [1] and in [2]: no fee.

### 8. Timing

| Stage | Milliseconds |
|---|---|
| Looking up the question's vector | 0.3 |
| Dense search | 7.8 |
| BM25 search | 6.5 |
| Fusion | 0.04 |
| Reranker | 5.9 |
| Parents | 4.9 |

The Mac was short of memory during this run (it was swapping), so all stages are slower than usual. The reranker's time is mostly reading game names out of 30 headers. The first call after a start takes about 500 ms on the dense side, while the index is read from disk.

### What this one example shows

- **The answer was found twice and sits in sources [1] and [2].** The other five sources add about 4,500 of the 6,565 tokens and nothing the question needs.
- **Scope is fixed for this question; topic is not.** Before the game rule (2026-11-12), [2] was the Ruby/Sapphire walkthrough and [5] Johto's Move Deleter. Now every source is about the right game, but four of them are Lilycove pages about other things.
- **Tags decide.** A page whose tags miss a game is treated as a page about other games (the general Move Deleter page here).
- **[4] and [7] repeat [1]'s page.** Keeping only one section per page was measured and loses more answers than it saves tokens ("Round 2" below).
- **Would expansion have helped?** No. With it on, the right chunk stays second for BM25 and third after fusion: every page here is already a Hoenn page, and the Ruby/Sapphire page's score comes from the words "ruby" and "sapphire", which the question itself contains.

"What the trace review found" and "Round 2" below show the same patterns across many questions.

## Query expansion

Code: `pokesage/retrieval/query.py`. Switch: `sparse.expansion.enabled` in the config, or `Retriever.search(..., expand=True)` for one call. **Off by default** since the settings experiment: it made no measurable difference.

One function reads the question once and returns what it names: games, generations, Pokémon and other entities, Smogon formats. The keyword search and the reranker both use that result, so they cannot disagree. With expansion on, it also returns **added terms**, which the keyword search uses at a lower weight (`sparse.expansion.weight`, 0.3: an added term counts 0.3 of one of the question's own words). The dense side is never expanded: its vector is of the original question.

### The scope rule

A term may be added only if it is true of everything the original word names. Wider or equal is allowed; a sibling never is.

| Found in the question | Added | Never added |
|---|---|---|
| A game (Emerald) | its tag (`game_emerald`), its generation (`gen3`), its region (`hoenn`) | other games of that generation; the other version of a paired release |
| A generation (Gen 3, Generation III) | every game of that generation | other generations |
| A game abbreviation (FRLG, ORAS, HGSS) | the games it stands for, treated as above | |
| Full game names (Omega Ruby and Alpha Sapphire) | the abbreviation (`oras`), only when the question names every game it covers | "Emerald" alone never adds `rse`: RSE also means Ruby and Sapphire |
| A DLC (Teal Mask, Crown Tundra) | its parent game | the other DLC |
| A nickname ("lando-t") | the official name | evolutions, other forms, counterparts |
| A format or jargon word from `synonyms:` in the config (LC, EV, STAB) | the other forms on the same line ("little cup") | other tiers |

The "never added" column is tested: Emerald never adds Ruby, Sapphire, Platinum or `rse` (`tests/test_retrieval.py`).

### One token per generation

"Gen 3" as two words would hurt: `gen` is in thousands of headers and `3` matches any 3 on a page. BM25 here scores single words and stores no word positions, so the phrase cannot be searched either. So a generation is one word on both sides:

- **In the tokenizer:** every spelling ("Generation III", "Gen 3", "Gen. III", a range such as "Generation III–V") becomes `gen3` (or `gen3 gen4 gen5`).
- **At index build:** each chunk also gets the `genN` and `game_<id>` tokens of its metadata, so a chunk whose header names games instead of a generation is still found by `gen3`.
- **In the question:** "Emerald" adds `gen3`; "Gen 3" becomes `gen3` plus its games.

This changed the tokenizer, so `TOKENIZER_VERSION` is 2 and the index was rebuilt.

### What was measured

On 928 questions, at weights 0.15, 0.3 and 0.5, the right chunk was in the top 10 for 92.2 to 92.3% of questions against 92.5% without expansion, for about 10 ms more per search. At weight 1.0 the keyword side alone was 1.7 points worse. In the 40-question trace, the keyword rank of the right chunk moved in 3 rows. The likely reason: the benchmark's questions already contain the words of their page, and a page about Emerald already says "Emerald". Expansion should be measured again on questions written by people.

## The vectors that came back

The three chunk sets were embedded on a Colab Tesla T4 ([embedding.md](embedding.md)). `dist/output.zip` (base) is extracted into `data/index/`. `dist/output2.zip` (t250, t600) is still zipped: not checked, not indexed (see Watchouts in `progress.md`). _(2026-11-23: `dist/output.zip` is gone from `dist/`, moved to the Trash; the extracted copy in `data/index/` is the one that counts.)_

`temp_files/scripts/check_vectors.py` on the base set, 2026-11-12, all passed:

| Check | Result |
|---|---|
| The vectors were made from the `chunks.jsonl` now on disk (SHA-256 and row count) | Yes, 70,312 rows |
| Shape and type | 70,312 × 1,024, float16 |
| NaN or infinite values | 0 |
| Length of every vector | 0.9996 to 1.0004 |
| Chunk ids in the same order as `chunks.jsonl` | Yes |
| Hash of each embedded text equals ours | Yes, 0 differ |
| Chunks with identical text have the same vector | 130 pairs, lowest cosine 0.9995 |
| Nearest neighbour is from the same page (pages with 3+ chunks) | 120 of 300; shifted rows would give about 0 |
| Neighbours are closer than random chunks | cosine 0.864 against 0.359 |

The neighbour check first used a bar of "half from the same page" and failed at 38%. That bar was wrong, not the vectors: the other neighbours were closely related pages (Meadow Plate → Earth Plate, Move Reminder → relearning Egg Moves).

## Which database: LanceDB

LanceDB runs as a library inside our Python process. There is no server to start; the index is a folder of files (`data/index/lancedb/`, 0.7 GB per version).

| Need | LanceDB | Qdrant | DuckDB + extensions | FAISS + bm25s |
|---|---|---|---|---|
| Runs on the 8 GB Mac without a server or Docker | Yes; data stays on disk and is memory-mapped | Local mode keeps everything in Python memory and warns above 20k points; the real server needs Docker or a binary | Yes | Yes |
| Dense + BM25 + metadata filters in one store | Yes, all native | Yes (BM25 through sparse vectors we compute) | Yes, but the vector extension is experimental | No filters, two libraries, no storage layer |
| Same code on the cloud | Yes: the library runs inside the API service, data on a volume | Yes, as a separate server to run | Yes | Yes |
| Plug-in rerankers | Built-in base class | Not provided | Not provided | Not provided |

- **Why not Qdrant**, which the old project plan named: its strength is a standalone server, and that is the wrong shape for an 8 GB laptop. It is the natural choice if the cloud build wants a managed vector service.
- **Switching later costs one class.** Only `store.py` and `build.py` know about LanceDB.
- Pinned to `lancedb==0.41.0` in `pyproject.toml`.

## Parameters

All in `configs/retrieval.yaml`. The file is validated on load; a misspelt key is an error.

### Dense side

| Parameter | Value | Why |
|---|---|---|
| Vector column | 1,024 numbers, float32 | The file holds float16; it is widened on load |
| Distance | cosine | The vectors are unit length |
| Index | plain HNSW (LanceDB `IVF_HNSW_FLAT`, 1 partition) | A graph where each vector links to its nearest neighbours; a search walks the links instead of comparing with all 70k vectors. "FLAT" keeps the full vectors, with no compression |
| `m` | 20 | Links per vector. More gives better recall, a larger index and a slower build |
| `ef_construction` | 300 | Candidates considered while building. More gives a better graph and a slower build |
| `ef` (search) | 100 | Candidates kept while searching. Measured on real questions: 400 gains 0.2 points in hybrid, so 100 stays (settings experiment, 7) |
| `recall_target` | 0.98 | `bench index` fails below this |
| `top_k` | 50 | Candidates passed to fusion |
| Instruction | the model card's generic one | Qwen3-Embedding wants an instruction before a question, never before a chunk. A Pokémon-specific wording was embedded too and was 2.3 points worse (settings experiment, 2) |
| `index: none` | available | Exact search: compares with every vector. Used as the ground truth |

**Honest note:** at 70k chunks LanceDB's own advice is to build no index; an exact scan takes 55 ms. The index is built because a system that grows cannot scan, and because measuring an approximate index against exact search is a skill the project is meant to teach.

### Sparse side (BM25)

| Parameter | Value | Why |
|---|---|---|
| Indexed text | header + text, run through our tokenizer, stored in `search_text` | The same text the dense side embeds |
| Query expansion | off | Added search terms at weight 0.3 when on; no measurable gain ("Query expansion" above) |
| Tokenizer | `pokesage/retrieval/sparse.py` | See below. Ours, so the index and the question are always cut the same way, on any database |
| LanceDB index settings | `base_tokenizer="whitespace"`, no stemming, no stop words, no folding, no lower-casing, no positions | Our tokenizer already did all of it; LanceDB only splits on spaces. Positions are only for exact-phrase search, which is not used |
| `k1`, `b` | 1.2, 0.75 | Fixed inside LanceDB. `k1` is how fast repeats of a word stop adding score; `b` is how much long chunks are marked down |
| `top_k` | 50 | Candidates passed to fusion |

What the tokenizer does, with the reason:

| Step | Example | Why |
|---|---|---|
| Lower-case, strip accents | Pokémon → `pokemon` | People type it both ways |
| Drop link targets and URLs | `[Surf](https://…)` → `surf` | A URL is dozens of junk "words" |
| Keep a joined name in both forms | Ho-Oh → `hooh`, `ho`, `oh`; Farfetch'd → `farfetchd`, `farfetch` | A question may write "Ho-Oh", "Ho Oh" or "Hooh" |
| Keep codes and numbers whole | `tm32`, `lv50`, `1.5x`, `12.5` | These are what keyword search is for |
| One token per generation | Generation III, Gen 3 → `gen3` | `gen` and `3` as separate words match almost everything ("Query expansion" above) |
| Strip a plural "s" | moves → `move` | The most common mismatch. A full stemmer would also merge unrelated names |
| Drop about 60 stop words | the, of, what | They are in every chunk |

`TOKENIZER_VERSION` (now 2) is written into the index manifest. Change it with the tokenizer and rebuild. At build time each chunk's `search_text` also gets its metadata as tokens (`gen3`, `game_emerald`).

### Filters

- Scalar indexes: label-list on `games` and `gens`; bitmap on `doc_type`, `source`, `use`; B-tree on `chunk_id`.
- `Retriever.search(question, filters={"games": ["emerald"]})` is a hard limit. A chunk tagged with all games always passes a game filter.
- A game named in the question is **not** turned into a filter, so a relevant page with a wider tag is not hidden. The reranker's game rule marks down pages of other games instead; in practice that pushes them below every page of the asked game ("The reranker").

### Fusion and context

| Step | Value | Why |
|---|---|---|
| Fusion | reciprocal rank fusion, `k = 60`, weight 1.0 per side (2 : 1 either way measured 1.4 to 2 points worse) | A cosine of 0.71 and a BM25 score of 14.2 cannot be added, but ranks can: each list gives a chunk `1 / (60 + rank)` |
| Where | in our code (`retriever.rrf`), not in the database | The same on any backend, and both scores stay visible on each hit |
| Kept after fusion | 30 | 100 candidates per side or 50 kept changed nothing |
| Passed on | 10 chunks | |
| Context | at most 7 parents and 7,500 tokens | 7 parents put the quote in the context for 93.3% of questions, 5 for 91.1%. The cap is the 9B model's budget ([chunking.md](chunking.md)) |

A chunk with no parent section is read with the chunk before and after it. A dossier's summary block is added once per page.

## The reranker

**Only the game rule is on, with the limits off** (round 2, 2026-11-13). For questions that name a game, it cut the context's text from chunks about other games only from 15.0% to 2.1% (2,181 questions kept out of tuning), with "quote in context" unchanged. Round 1 had switched the whole reranker off: with all rules and the limits on, the right chunk left the top 10 more often (86.4% against 92.3%).

| How to turn it off or on | Scope |
|---|---|
| `rerank.name: none` or `rules` in `configs/retrieval.yaml`; `rerank.diversity` for the two limits | everywhere |
| `Retriever.search(..., rerank=False)` | one call |
| `bench eval --no-rerank` | the benchmark |

`RuleReranker` multiplies the fused score by `1 +` the sum of these boosts. Each weight is in the config; 0 switches a rule off.

| Rule | Signal | Weight |
|---|---|---|
| `game` / `game_mismatch` | The question names a game or generation. A chunk about it gains; a chunk about other games only loses; a chunk tagged "all games", or with no tags, is untouched. A chunk whose header names the asked game counts as about it, whatever its page is tagged (the Ange page is tagged Legends: Z-A; its section "History › Pokémon X and Y" is about X and Y) | +0.30 / −0.30 |
| `entity` | The question names a Pokémon, move, item, ability, place or person, and the chunk is from that page. A one-word name that is also an English word ("Cut", "Rest") must be capitalised to count. Only the page's entity and the chunk's header are compared, not its text | 0 (was +0.30: it lowered "right chunk first" by 3 points) |
| `coverage` | The share of the question's words that the chunk contains | 0 (was up to +0.20: it helps only questions copied from their page, see "Overfitting") |
| `format` | The question names a Smogon format (OU, VGC, StabMons…) and the chunk has it. A Champions VGC page counts as VGC | 0 (was +0.20: 8 of 928 questions name a format, too few to measure) |
| `source_rank` | The chunk is from the preferred source for its kind of page | 0 (was +0.05: it lowered "right chunk first" by 4 points) |

After scoring, optionally (`rerank.diversity`, now `false`): one chunk per parent section, and at most 3 chunks per page. These two limits, not the boosts, are what cost the reranker its top-10 score (settings experiment, 5; round 2: with the limits on, the game rule loses 74 top-10 answers and wins 8). Chunks with identical text are dropped before the reranker, whichever reranker is used.

Every hit keeps its dense, sparse, fused and per-rule scores, so a result can be explained.

**To add a model-based reranker:** write a class with `rerank(question, hits)` in `rerank.py` and add its name to `make()`.

## The parts and how to swap them

| File | Interface | Now | Later |
|---|---|---|---|
| `sparse.py` | `tokenize(text)` | our tokenizer | another tokenizer |
| `embedder.py` | `Embedder.embed(texts)` | `PrecomputedEmbedder` (vectors made on Colab); `HttpEmbedder` (any `/v1/embeddings` server or API, with key, batching, retries); `CachedEmbedder` (precomputed first, then the API: `embedder.name: openrouter`) | Qwen3-Embedding-0.6B served next to vLLM (M7) |
| `store.py` | `Store.dense / sparse / chunks / sections` | `LanceStore` | a Qdrant or pgvector store |
| `query.py` | `Analyser(question)` → games, generations, names, formats, terms, added terms | dictionaries and patterns from the project's own tables | a query rewriter |
| `rerank.py` | `Reranker.rerank(query, hits)` | `RuleReranker` (in use, game rule only), `NoReranker` | a cross-encoder |
| `retriever.py` | `Retriever.search(question, filters, rerank, expand)`, `render(contexts)` | read the question → both searches → fusion → rerank → parents → the prompt's context block | called by the agent's `search_knowledge` tool |
| `build.py` | | builds and verifies the index (`--vectors` and `--config` build a second index from another model's vectors) | |
| `embed.py` | | embeds chunks or benchmark questions through an API, resumably, under a budget | |
| `bench.py` | | index checks and retrieval numbers | |

## How a build stays safe

1. It refuses to start if `embeddings.npy` was made from a different `chunks.jsonl` (SHA-256), and stops if any row's id differs.
2. It writes a **new** table with a timestamp in its name. The live index is not touched.
3. It builds the indexes, then checks the new table: row count, and the self-check below.
4. Only then it rewrites `data/index/lancedb/<set>.manifest.json` to point at the new table, by writing a temporary file and renaming it. A rename is atomic: a reader sees the old manifest or the new one.
5. It keeps the previous version for a rollback and drops older ones.

This was exercised by accident on 2026-11-12: a build with a wrong LanceDB call failed at step 3, and searches went on using the previous index.

The manifest records the chunk file's checksum, the embedding model, the tokenizer version, the index settings, the LanceDB version and the build time.

## Measured (2026-11-12, base set, on the Mac)

### The index

| Measure | Result |
|---|---|
| Build time | 50 seconds (14 s to write 70,312 chunks and 38,344 sections, 33 s for the indexes) |
| Size on disk | 0.7 GB per version; two versions are kept |
| Self-check: a chunk found first by its own vector (200 chunks) | 100% |
| Self-check: a chunk in the top 5 by its own header and opening words | 99.5% |
| HNSW recall against exact search, top 10 (500 queries) | 0.9994 |
| HNSW recall against exact search, top 50 | 0.9976 (target 0.98) |
| Dense search time, HNSW | 4.7 ms median, 5.5 ms at the 95th percentile |
| Dense search time, exact | 54 ms median, 60 ms at the 95th percentile |

Chunk vectors stood in for question vectors in the recall test. With real question vectors the index loses a little more: the right chunk is in the dense side's 50 for 94.8% of questions against 96.1% with an exact scan (settings experiment, 7).

### Retrieval quality (shipped settings)

Questions that carry a quote from their source page; the chunk holding the quote is the right answer. The test split was not read.

**Now (round 2, 2026-11-13):** hybrid 1 : 1, no expansion, game rule only with the limits off, 7 parents. "Tune" is the sample the settings were chosen on; "confirm" is every other train question with a quote, used once to check them. "Low copy" is the quarter of questions that share the fewest words with their right chunk ("Overfitting").

| Questions | Right chunk first | In top 5 | In top 10 | Right page in top 10 | Quote in context | Low copy: quote in context | Context about other games | Context tokens | Time |
|---|---|---|---|---|---|---|---|---|---|
| Train, tune, 928 | 55.1% | 86.2% | 92.5% | 95.8% | **94.3%** | 90.9% | **2.6%** (was 16.8%) | 5,168 | 20 ms |
| Train, confirm, 2,181 | 55.7% | 85.2% | 92.5% | 95.2% | **92.6%** | 87.6% | **2.1%** (was 15.0%) | 5,098 | 20 ms |
| Eval dev, 66 | 57.6% | 84.8% | 90.9% | 90.9% | 90.9% | 100% (10 questions) | 2.3% (was 9.8%) | 5,173 | 19 ms |

"Context about other games" is the share of context tokens from chunks about other games only, for questions that name a game (393 tune, 932 confirm, 41 dev). The times were measured while the Mac was short of memory.

**Round 1 (2026-11-12),** `bench eval --no-rerank`: hybrid 1 : 1, no expansion, no reranker, 7 parents.

| Questions | Search | Right chunk first | In top 5 | In top 10 | Right page in top 10 | Quote in the context given to the model | Context tokens | Time |
|---|---|---|---|---|---|---|---|---|
| Dataset A train, 928 | keyword only | 49.7% | 77.5% | 85.5% | 91.8% | 88.6% | 5,408 | 10 ms |
| Dataset A train, 928 | dense only | 49.8% | 82.1% | 87.4% | 91.7% | 88.9% | 5,039 | 9 ms |
| Dataset A train, 928 | **hybrid** | **55.2%** | **85.8%** | **92.5%** | **95.9%** | **93.3%** | 5,158 | 14 ms |
| Eval dev, 66 | keyword only | 57.6% | 80.3% | 86.4% | 89.4% | 84.8% | 5,361 | 12 ms |
| Eval dev, 66 | dense only | 51.5% | 83.3% | 86.4% | 89.4% | 90.9% | 5,077 | 16 ms |
| Eval dev, 66 | **hybrid** | **57.6%** | **84.8%** | **90.9%** | **90.9%** | **90.9%** | 5,175 | 15 ms |

- **Hybrid beats either side by about 5 points** in the top 10 on the larger set. The two sides are about equally good alone and miss different questions.
- **The model gets the quote for 93% of questions**, in about 5,200 of the 7,500 tokens allowed.
- **How far to trust it:** on 928 questions, 1 point is 9 questions; differences under 1 point are treated as no difference. On 66 dev questions one question is 1.5 points, so dev only confirms.
- These questions were written from the pages they are scored on, so they share words with the source more than a real user's question would. BM25 looks better here than it will in use.
- How each setting was chosen: "The settings experiment" at the end of this page.

## Question vectors (done 2026-11-12, on Colab)

Dense and hybrid search need each question as a vector, from the same model as the chunks. No model runs on the Mac, so the benchmark's questions were embedded once on Colab and are looked up afterwards (`embedder.name: precomputed`).

1. `temp_files/scripts/make_query_bundle.py` wrote `dist/pokesage_queries.zip` (3,754 questions × 2 instruction wordings = 7,508 texts) and `dist/pokesage_colab_queries.ipynb`.
2. The notebook ran on a Colab Tesla T4 and returned `dist/queries_output.zip`.
3. On the Mac: `unzip -o dist/queries_output.zip -d data/index/queries/`. The vectors were checked for shape, text hashes and length.

_(2026-11-23: `dist/pokesage_queries.zip` and `dist/queries_output.zip` were moved to the Trash; `data/index/queries/` holds the identical 7,508 rows and hashes, and is in the Drive bundle. To redo this, rerun step 1 and the notebook.)_

A question that is not among those 3,754 has no vector: the dense side fails for it, the search answers from BM25 alone, and the result says so in `degraded`.

## Local embedder: pplx-embed through OpenRouter (roadmap ME, 2026-11-13)

**Why.** The agents write their own search queries, and the test questions have no vectors. A question with no vector loses the dense side. OpenRouter does not serve Qwen3-Embedding-0.6B, and vectors from different models can't be compared, so the corpus was re-embedded with **`perplexity/pplx-embed-v1-0.6b`** (1024 dimensions, no instruction, unnormalised output that our code scales to unit length). This is a local stand-in: the cloud run (M7) serves Qwen3-Embedding-0.6B and uses `configs/retrieval_qwen.yaml`.

**How.**
1. `embed chunks`: 70,312 chunks (`header + "\n" + text`, the same input as Qwen), 1,095 requests of 64 texts, 4 in parallel. It took 6.2 min and $0.092 for 23.0M tokens, with no rate limit hit.
2. `embed questions`: the 3,175 questions `bench eval` asks, for $0.0003.
3. `build` (with `dense.vectors: data/index/pplx`) wrote a separate database, `data/index/lancedb_pplx/`. Self-check: 100% / 99.5%. HNSW recall: 0.998 at top 10, 0.997 at top 50.
4. `bench eval` on both configs, same questions and settings, with `--save`. The paired comparison is in `temp_files/scripts/compare_embedders.py`.

**Results** (hybrid, game rule, 7 parents; paired wins and losses = questions only pplx / only Qwen got right):

| Questions | Measure | Qwen | pplx | Wins / losses |
|---|---|---|---|---|
| Confirm, 2,181 | Right chunk in top 10 | 92.5% | 90.8% | 41 / 78 (p < 0.01) |
| Confirm | Quote in context | 92.6% | 91.2% | 49 / 78 (p = 0.01) |
| Confirm, low copy (526) | Quote in context | 87.6% | 83.3% | |
| Confirm | Dense only, quote in context | 87.7% | 84.7% | 97 / 161 |
| Confirm | Dense only, low copy, quote in context | 85.7% | 76.2% | |
| Confirm | Context about other games | 2.1% | 2.0% | |
| Tune, 928 | Quote in context | 94.3% | 90.9% | 11 / 42 |
| Dev, 66 | Quote in context | 90.9% | 90.9% | 1 / 1 |

- **pplx is weaker,** and the gap sits in the dense side. It is largest on low-copy (paraphrased) questions, the ones most like a real user's. BM25 is identical for both and keeps hybrid close.
- **It is used anyway** on the Mac (user decision): every new question gets a vector, at about 1 s per question over the network. A precomputed lookup takes about 1 ms.
- Local RAG and agent results on knowledge questions are therefore slightly pessimistic against the cloud setup, and should be reported with this table.
- The settings were tuned on Qwen and were **not** re-tuned for pplx, on purpose: tuning a stand-in would not carry over to M7.

## Here and at scale

| Practice | Here | At scale |
|---|---|---|
| Approximate index, measured against exact search | Plain HNSW over 70k full vectors; recall 0.998 checked by `bench index` | The check runs on every build. Vectors are compressed (IVF_PQ or IVF_RQ with about √rows partitions, `nprobes` 20–50, a `refine_factor` of 10–25 to re-score the best hits with full vectors) and the index is split across machines |
| Safe rebuilds | New table, verify, atomic manifest switch, previous version kept | Blue/green deployment behind an alias, with automatic rollback when checks fail |
| The index says what it was built from | `<set>.manifest.json`; `Retriever.from_config` refuses an embedder whose model differs from the manifest's (since 2026-11-13) | A model and index registry, with the same refusal |
| Updates | Full rebuild, 50 seconds | Add, replace and delete single chunks by `hash`; compaction in the background |
| Config | One validated YAML file | The same, plus per-environment overrides and feature flags to test a change on 1% of traffic |
| Timing | Milliseconds per stage on every result | Metrics and traces with p50/p95/p99 per stage, dashboards and alerts |
| Failure handling | If the embedder or the dense search fails, the answer comes from BM25 and the result says so | Timeouts, retries and circuit breakers per dependency; load shedding |
| Embedding questions | Vectors made ahead of time for known questions | An embedding service on GPUs with batching, and a cache for repeated questions |
| Reranking | Hand-written rules, measured and switched off | A cross-encoder model on the top 50–100, as its own service, with the rules kept as a fallback |
| Query understanding | Dictionaries and patterns from the project's own game and alias tables | An entity-linking model plus the same curated dictionaries, which stay because they are exact and auditable |
| Query expansion | Wider-or-equal terms at a lower weight, keyword side only, behind a switch | A query rewriter (a small model) that produces the keyword query, the dense query and the filters; expansions learned from search logs |
| Scope control | A written rule, and tests that Emerald never adds Ruby or Platinum | The same tests, plus hard metadata filters chosen by the rewriter |
| Choosing settings | A benchmark grid on 928 questions, with a threshold for adopting a change written down first | Offline benchmark first, then an A/B test on a share of live traffic, with rollback |
| Looking at results | A 40-row trace read by a person and by subagents | Sampled production traces in a review tool; labels feed a regression set |
| Review by models | 4 subagents, every claim checked by a person against code and benchmark | LLM judges whose agreement with human labels is measured before their scores count |
| Quality checks | `bench eval` by hand, on questions with quotes | A fixed retrieval regression set in CI that blocks a release, plus live metrics (clicks, answer ratings) |
| Dependencies | Exact versions in `pyproject.toml` | A lock file and container images |
| Access | One user, files on disk | Authentication, per-tenant filters, replicas, backups |

## Known limits

- **The context is padded.** The answer is usually in the first one to three sources, and seven are sent. With the game rule, the extra sources are of the right game but often not about the question (the worked example).
- **The benchmark only checks that the quote is present.** It cannot see noise or pages of the wrong game in the context, so it favours more context. That needs scored answers (Phase 3).
- **Only questions embedded ahead of time get dense search** on the Mac. Any other question is answered by BM25 alone.
- **Only the base chunk set is indexed.** t250 and t600 are still zipped.
- **The game rule trusts page tags.** A page whose tags miss a game is treated as a page about other games (the general Move Deleter page lists 16 games but not ORAS). A section's header can override its page's tags, a page's missing tag cannot.
- **Formats are not used.** Too few benchmark questions name one (8 of 928) to measure a format rule; a question about Champions VGC can still get a Champions OU page.
- **BM25's `k1` and `b` cannot be changed** in LanceDB.
- **Name finding in questions has known gaps** (possessives such as "Kingambit's", TM numbers, some nicknames) and relies on capital letters for one-word names that are English words. Nothing in the shipped pipeline uses the names yet.
- **Two index versions are kept** (1.4 GB); delete the older `.lance` folders by hand if disk is short.
- **The benchmark questions were written by one model (DeepSeek V4.1 Flash) from the page they are scored on.** They copy their page's words and its persona phrasing. See "Overfitting" for what that does to the numbers and how it is guarded against.

## Future improvements

- **Query rewriter.** Rewrite the question before it is embedded: apply the same expansions, replace nicknames, and resolve vague wording ("the game locks up" → "game freeze"). Today only the keyword side can be expanded, because the dense vector is of the original question. A rewriter needs the embedding model at question time, so it waits for the embedding service.
- **Reworded questions from a second model** (GLM 5.3 Flash through CommandCode): about 300 benchmark questions rewritten to avoid their page's wording, embedded on Colab, as a third check next to the low-copy slice. Query expansion and the instruction choice are measured again on them first.
- **A model reranker (cross-encoder)** that reads the question and each chunk together. It is the only general fix for the right chunks found but ranked below 10 (about 7% of questions, with no single cause), and for in-game but off-topic sources. It needs a model at question time.
- **The name-finding fix** (possessives such as "Kingambit's"), in the round that brings back something that uses names.
- **Choosing how many sources to send by scoring answers** (Phase 3), not by "quote in context".
- The ordered list of next steps for retrieval is in `progress.md` (section 4).

## What the trace review found

40 dev questions were traced through every stage (`temp_files/scripts/trace_retrieval.py` → `temp_files/review/trace.csv`, one detail file per question), with expansion and all reranker rules switched on so each step could be seen. Four Sonnet subagents commented on 10 rows each; the comments are the last column of the CSV. The full write-up, with the reviewer claims that turned out wrong, is `temp_files/review/findings.md`. 40 rows show which kinds of failure exist; how often comes from the 928-question benchmark.

| Cause | Rows of 40 | Benchmark, 928 questions |
|---|---|---|
| Never retrieved by either side | 0 | 1.6% |
| Found by one side, ranked outside the final 10 | 2 (and 6 more at rank 4 to 10) | about 5% are in the fused 30 but not the final 10 |
| Thrown out by the rule reranker (now off) | 2 | top 10 fell from 92.3% to 86.4% with it on |
| Answer present, context mostly filler | 11 have the quote below source [1]; 22 repeat a page | not measurable: the benchmark checks presence only |
| Pages of another format, game or generation in the context | about 10 | not measurable, same reason |

With the shipped settings the quote is in the context for 38 of the 40.

- **Retrieval mostly works; the context is the weak part.** The quote is in source [1] for 27 of 40 and in the first three for 35.
- **The dense side misses tables and lists**; the keyword side misses when the question uses other words than the page. Fusion then ranks a chunk found by one side only at 7 or lower.
- **The entity rule compared names with page titles and headers only**, so it lifted pages *about* a named thing over the page with the answer.
- **Expansion changed the keyword rank of the right chunk in 3 of 40 rows.**

## The settings experiment

2026-11-12. Every setting below was chosen by measuring, on 928 Dataset A train questions and 66 eval dev questions that have a known right chunk. Script: `temp_files/scripts/retrieval_experiment.py`; raw results: `temp_files/review/experiment_stage1.json` to `experiment_stage3.json`.

**The rule, written before the runs:**

- A change is adopted when it improves the 928 train questions by at least 1 point (about 9 questions) on "quote in context" or "right chunk in top 10", and does not lower the dev numbers.
- 66 dev questions are too few to decide alone: one question is 1.5 points. Dev confirms; it does not judge.
- Reranker rules and context size are measured and reported; a rule weight is changed only to zero a rule that clearly hurts.
- The test split is not read.

| # | Measurement | What it tells us | Setting it decides |
|---|---|---|---|
| 1 | Keyword vs dense vs hybrid | Whether the dense side adds anything, and whether fusing beats the better single side | `dense.enabled`, `sparse.enabled`, `fusion.dense_weight`, `fusion.sparse_weight` |
| 2 | Dense with instruction A (generic) vs B (Pokémon-specific) | Which wording the embedder responds to | `dense.instruction` |
| 3 | Expansion off vs on, at four weights | Whether added terms help, and how loud they should be | `sparse.expansion.enabled`, `.weight` |
| 4 | Reranker off vs on, on hybrid results | Whether the rules earn their place once the dense side is there | `rerank.name` |
| 5 | Each reranker rule alone, and each switched off | Which rules help and which hurt | `rerank.weights` |
| 6 | Right chunk anywhere in each side's candidates | Whether misses are "never retrieved" or "retrieved but ranked low" | `dense.top_k`, `sparse.top_k`, `fusion.keep` |
| 7 | HNSW vs exact search with real question vectors | Whether the index loses results on real questions | `dense.ef` |
| 8 | Quote in context vs context tokens, by number of parents | How much context buys how much coverage | `context.max_parents` |
| 9 | The numbers split by kind of question | Which kinds retrieval fails on | not a setting: input to the next steps |

Numbers are for the 928 train questions unless marked. "Top 10" means the right chunk is in the final 10.

**1. Which sides, and their weights. Decision: hybrid, 1 : 1 (config unchanged).**

| Search | Right chunk first | Top 10 | Quote in context (5 parents) |
|---|---|---|---|
| Keyword only | 49.7% | 85.5% | 84.1% |
| Dense only | 49.8% | 87.4% | 87.1% |
| Hybrid, dense 1 : keyword 1 | 55.2% | **92.5%** | 91.1% |
| Hybrid, 2 : 1 | 55.2% | 91.1% | 90.1% |
| Hybrid, 1 : 2 | 55.1% | 90.8% | 90.3% |
| Hybrid, 3 : 1 | 54.2% | 90.5% | 90.1% |

Hybrid is 5 points above the better single side. Favouring either side costs 1.4 to 2 points. Dev agrees (90.9% for 1:1, 87.9 to 89.4% for the others).

**2. The instruction. Decision: generic (config unchanged).** Generic 87.4% in the top 10, Pokémon-specific 85.1%. On dev the specific one is one question better in the top 10 (87.9% against 86.4%) and six questions worse on quote in context (81.8% against 90.9%).

**3. Query expansion. Decision: off (config changed from on).**

| Expansion weight | Keyword only, top 10 | Hybrid, top 10 | Hybrid, time |
|---|---|---|---|
| off | 85.5% | 92.5% | 14 ms |
| 0.15 | 85.3% | 92.2% | 25 ms |
| 0.3 | 85.2% | 92.3% | 24 ms |
| 0.5 | 85.2% | 92.3% | 25 ms |
| 1.0 | 83.8% | not run | |

No weight reaches the 1-point bar, and full weight hurts. On only the questions where expansion adds a term, hybrid is 91.0% without and 90.8% with. Inside the noise, so the cheaper setting wins.

**4. The reranker. Decision: off (config changed from `rules` to `none`).** Hybrid without it: 55.2% first, 92.3% top 10, 91.2% quote in context. With all rules: 55.0%, 86.4%, 91.4%. The quote reaches the model as often, and the right chunk leaves the top 10 for 6 more questions in 100. Cause: after scoring it keeps one chunk per section and three per page.

**5. The rules one at a time. Decision: `entity` and `source_rank` set to 0; the others keep their values for the next round.**

| Rules on | Right chunk first | Top 10 | Quote in context |
|---|---|---|---|
| None, only the per-section and per-page limits | 55.2% | 84.8% | 91.5% |
| Only game | 55.2% | 84.9% | 91.4% |
| Only format | 55.2% | 84.8% | 91.5% |
| Only entity | 52.4% | 84.7% | 90.4% |
| Only source rank | 51.4% | 84.6% | 91.9% |
| Only coverage | **59.1%** | 86.0% | 92.1% |
| All | 55.0% | 86.4% | 91.4% |

- The limits alone cost 7.5 points in the top 10 (92.3% → 84.8%). They are the reason the reranker loses.
- Entity and source rank each lower "right chunk first" by 3 to 4 points. Game and format do nothing measurable.
- Coverage is the one rule that helps: +3.9 points on "right chunk first". A coverage-only reranker without the limits is the candidate for the next round.

**6. Where the right chunk is lost. Decision: keep 50 candidates per side and 30 after fusion (config unchanged).**

| Right chunk is… | Share of questions |
|---|---|
| in the dense side's 50 | 94.8% |
| in the keyword side's 50 | 94.7% |
| in either | 98.4% |
| in the 30 after fusion | 97.3% |
| in the final 10 | 92.5% |

Misses are "ranked low", not "never retrieved". With 20 candidates per side the top 10 is 92.2%; with 100 it is 92.3%. More candidates do not help, because the chunks they add are ranked too low to matter.

**7. HNSW against exact search. Decision: `ef` stays 100 (config unchanged).**

| Dense search | Right chunk in its 50 | Dense only, top 10 | Hybrid, top 10 | Time (dense only) |
|---|---|---|---|---|
| HNSW, `ef` 100 | 94.8% | 87.4% | 92.5% | 9 ms |
| HNSW, `ef` 200 | 95.4% | 87.8% | | 9 ms |
| HNSW, `ef` 400 | 95.7% | 88.0% | 92.7% | 11 ms |
| HNSW, `ef` 800 | 95.9% | 88.3% | | 13 ms |
| Exact scan | 96.1% | 88.3% | | 63 ms |

- The index does lose a little on real questions: 0.9 points for the dense side alone. The earlier recall check (0.998) used chunk vectors as stand-ins and did not show it.
- In hybrid the loss shrinks to 0.2 points, because the keyword side covers it. Under the 1-point bar, so `ef` stays at 100. `ef` 400 is the setting to take if the dense side is ever used alone.

**8. How much context. Decision: 7 parents (config changed from 5); the 7,500-token cap stays.**

| Parents | Quote in context | Context tokens |
|---|---|---|
| 3 (reranker on) | 85.2% | 2,240 |
| 5 | 91.5% | 3,751 |
| 7 | 93.6% | 5,158 |
| 7, cap raised to 10,500 | 93.6% | 5,194 |
| 9 | 94.7% | 6,054 |

Seven parents buy 2.1 points for 1,400 tokens. Nine buy 1.1 more for 900 tokens, which also clears the bar; it was not taken, because the trace review shows the extra sources are mostly filler and this benchmark cannot count that cost. Revisit when answers are scored. Dev: 87.9% → 90.9% from 5 to 7.

**9. By kind of question** (measured with the reranker on, so the top-10 numbers are lower than the shipped ones):

| Kind | Questions | Right chunk in the dense 50 | In the keyword 50 | Top 10 | Quote in context |
|---|---|---|---|---|---|
| Train, dossier pages | 659 | 96.5% | 95.1% | 86.9% | 93.6% |
| Train, walkthroughs | 197 | 89.3% | 95.4% | 82.7% | 85.3% |
| Train, supplement pages | 49 | 98.0% | 98.0% | 95.9% | 91.8% |
| Train, game features | 16 | 93.8% | 93.8% | 93.8% | 87.5% |
| Dev, fresh, page seen in training | 39 | 92.3% | 89.7% | 84.6% | 84.6% |
| Dev, fresh, page not seen | 14 | 100% | 100% | 100% | 100% |
| Dev, held-out games | 13 | 84.6% | 100% | 76.9% | 84.6% |

Walkthroughs are the weak kind, and the dense side is why (89.3% against 96.5%): they are full of tables and lists. The dev groups are too small to rank (13 questions: one is 7.7 points).

**What the numbers cannot be trusted for:**

- Measurements 4 to 6 and the first three rows of 8 ran with expansion on at weight 0.3 (an override that did not reach every part of the script). Measurement 3 shows that changes results by at most 0.3 points, so the decisions stand.
- The rows of measurement 8 without "reranker on" ran with `ef` 400. A run of the shipped settings (`ef` 100, 7 parents) gives 93.3% quote in context, which is the number in "Measured" above.
- The questions were written from the pages they are scored on.
- "Quote in context" rewards more context and is blind to noise.

## Round 2 (2026-11-13)

The trace review ended with five recommendations. Each was measured before anything was built, on the same 928 questions, and three were dropped. Script: `temp_files/scripts/retrieval_experiment.py round2`; results: `temp_files/review/round2/`.

**The rule, written before the runs:**

- **Tune, then confirm once.** Decide on the 928 tune questions. Confirm once on the 2,181 confirm questions, and never tune on them.
- **The low-copy quarter must not lose** (see "Overfitting").
- **Count fixes and breaks.** Report the questions each change fixed and broke, with a sign test, not only the change in percentages.
- **Fix mechanisms, not weights.** Only changes with a stated cause are tried, and no weight is tuned.

| # | Recommendation | Measured | Decision |
|---|---|---|---|
| R1 | One source per page | Saves 144 tokens (5,158 → 5,014); quote in context 93.3% → 90.4%, 6 fixed and 33 broken. The second section of a page is often the one with the answer | Dropped |
| R2 | Coverage-only reranker without the limits | All 928: right chunk first +3.1 points (55 fixed, 26 broken). High-copy quarter: 29 fixed, 5 broken. Low-copy quarter: 4 fixed, 11 broken | Dropped: it rewards copying the page |
| R3 | Fix name finding ("Kingambit's") | Nothing in the pipeline uses names, so no result can change. Stripping "'s" blindly would break the 141 names that contain it (King's Rock) | Deferred |
| R4 | Scope: keep pages of other games out | 17.5% of context tokens were from other-game-only chunks, for the 393 questions naming a game | **Adopted** (below) |
| R5 | Re-embed table chunks | Of the 70 right chunks not in the top 10, 8 are tables; the rest split evenly (15 found by neither side, 21 keyword only, 18 dense only, 16 both but low) | Dropped: no single cause |
| R6 | Neighbours of a parentless chunk only under the same heading | Tokens 5,168 → 4,768 (7.7%); 0 quotes gained, 1 lost. The bar was 10% | Not adopted |
| | Format penalty | 8 tune and 13 confirm questions name a format | Not built: too few to measure |

**R4, what was built:**

1. "Champions" with a capital and a format word after it, or "in" before it, names Pokémon Champions ("in Champions VGC 2026"). "Tera" and "Terastallize" mean Generation 9. "StabMons" is a format. All three are in `query.py` only: `games.mentions()` also tags chunks when the corpus is merged, so changing it would invalidate the vectors.
2. A chunk whose header names the asked game counts as about it, whatever its page's tags say.
3. A chunk with no game tags is no longer marked down. Before, it was treated as "other games".
4. The format check now reads `championsvgc2026` as VGC; before, a VGC question never matched a Champions page.
5. Config: the game rule on, every other rule at 0, `diversity: false`.

| | Tune, all | Tune, low copy | Confirm, all | Confirm, low copy |
|---|---|---|---|---|
| Context about other games | 16.8% → 2.6% | | 15.0% → 2.1% | |
| Quote in context | 93.3% → 94.3% (12 fixed, 3 broken, p = 0.04) | 90.0% → 90.9% (3, 1) | 92.4% → 92.6% (21, 18, p = 0.75) | 88.4% → 87.6% (3, 7, p = 0.34) |
| Right chunk in top 10 | 92.5% → 92.5% (5, 5) | (2, 1) | 92.2% → 92.5% (18, 12) | (3, 4) |
| Right chunk first | 55.2% → 55.1% (9, 10) | (0, 3) | 55.8% → 55.7% (22, 25) | (3, 3) |

- **The scope gain holds on both sets.** Five sixths of the other-game text is gone.
- **The tune set's +1.0 point of "quote in context" did not hold.** On the confirm set it is +0.2, which is no difference. It was noise in the tune sample, and the confirm set exists to catch exactly this.
- **The low-copy confirm slice leans the wrong way** (3 fixed, 7 broken), inside the noise. Watch it.
- **The same rule with the limits on** loses 74 top-10 answers and wins 8 on the tune set. The limits were the problem in round 1, not the game rule.
- **The re-trace of the 40 reviewed rows:**
  - Rows 21 and 30 now get only Champions VGC pages.
  - Row 24 gets Champions pages, one of them OU (formats are not used).
  - Row 33's Ange section is now second (it was thrown out in round 1).
  - Row 5 gets only Generation 9 pages.
  - The quote is in the context for 38 of the 40, as before.
- **The cost is in the worked example:** the freed places go to the right game, not the right topic, and a page with a missing tag is pushed out.

## Overfitting

Every benchmark question was written by DeepSeek V4.1 Flash, from the page it is scored on, with a quote from that page. That biases them in ways a user's question is not.

| Evidence (928 tune questions) | Number |
|---|---|
| The question's search words also found in its right chunk | median 60%. The quarter that copies least: ≤ 46%; the quarter that copies most: ≥ 71% |
| Right chunk in the top 10, shipped settings | 84.8% for the low-copy quarter, 97.1% for the high-copy quarter |
| Keyword search alone, top 10, low-copy quarter | 62.8%, against 84.8% for dense alone. On these questions hybrid is no better than dense alone (84.8%) and worse at rank 1 (37.2% against 43.3%) |
| The persona phrasing of the generator | "right?" in 37% of questions, "really" in 23%, "wait," in 5% |
| One right chunk per question | another chunk that holds the answer gets no credit (in the worked example the answer is in sources [1] and [2]; only [2] counts) |

**What this means for the settings:**

- **Robust:** hybrid over one side (5 points over all questions), the reranker's limits off (7.5 points), 7 parents (more of the page reaches the model), and the game rule (it removes text by tag; copying does not come into it).
- **Overstated:** the coverage rule (R2 above) and, in general, anything that rewards a chunk for sharing the question's words. On the low-copy quarter the keyword side adds nothing to the dense side, so the 1 : 1 fusion weight may favour BM25 more than real questions would. It is not changed on this evidence alone.
- **Probably understated:** query expansion. A question copied from its page already contains the page's words, so added terms have nothing to add.
- **Plausible but untested beyond these questions:** the instruction wording (2.3 points).

**The guards** (`bench.py`):

- `--split confirm` for a one-time check on questions never used for tuning.
- `low_copy_*` numbers for the questions most like a user's. The threshold of 0.46 is fixed in the code.
- `--save` writes one line per question, so two runs can be compared question by question.
- Wrong-game and wrong-format shares, for what "quote in context" cannot see.
- Next is a set of questions reworded by a second model ("Future improvements").
