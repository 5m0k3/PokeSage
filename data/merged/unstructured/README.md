# Unstructured data

Every text document, merged so each fact appears once, with the same metadata on every file. Built by
`python -m pokesage.merge unstructured` (code: `pokesage/merge/unstructured.py`, `novelty.py`). The
`dossiers/` and `strategy/` folders are written by their own builders (`python -m pokesage.kb.dossiers`,
`python -m pokesage.process smogon`); the merge only rewrites their front matter (`pokesage/merge/metadata.py`),
never their text. Everything else is regenerated on each run.

## Folders

| Folder | What | Tokens (approx.) |
|---|---|---|
| `dossiers/` | One page per Pokémon, move, ability, item, location, trainer and story character (Bulbapedia + Showdown + PokeAPI + Smogon) | 8,783,778 |
| `strategy/` | Smogon analyses per format and generation, and sample teams | 17,476,071 |
| `mechanics/` | How the games work: battle rules, breeding, EVs, status, … | 1,502,673 |
| `games/` | Per game: the game and DLC pages (The Teal Mask, The Crown Tundra, ...), story and system pages (Bulbapedia), Serebii's feature pages, StrategyWiki's controls/gameplay pages | 2,250,756 |
| `walkthroughs/` | Per game: Bulbapedia's walkthrough parts; StrategyWiki/Fandom pages where they add something | 2,971,622 |
| `tricks/` | Glitches (Bulbapedia) and secrets (StrategyWiki) | 257,748 |
| `characters/` | Useful NPCs (Move Reminder, Name Rater, …) and `trainer-classes/` (Ace Trainer, Hiker, …) | 220,970 |
| `reference/` | Kept list pages (List of routes, …) | 74,260 |
| `supplements/` | New sections from lower-ranked sources for a page that already exists (Fandom biology/trivia, …) | 617,990 |
| **total** |  | 34,155,868 |

`index.jsonl` has one row per document (22,736 rows) with the same metadata fields as the
front matter (below), plus rank, supplements, tables and tokens. `merge_decisions.csv` has every kept/dropped decision for
lower-ranked sources, with its score.

## How the sources were merged

1. **Rank 1, kept whole:** Bulbapedia (its pages and the dossiers built from it) and Smogon (competitive
   strategy, which no other source covers in depth).
2. **Rank 2, Serebii** (1,054 pages whole, 55 partly, 258 dropped; 2,442 of 2,938 sections kept), then **rank 3, StrategyWiki** (647 pages whole, 124 partly, 47 dropped; 3,511 of 4,008 sections kept) and
   **Fandom** (237 pages whole, 1,013 partly, 15 dropped; 2,535 of 2,864 sections kept): only what the ranks above lack.
3. **"Lacks" is measured per section.** Each page is split at its H2 headings (a long H2 at H3). A section
   is new when less than half of its 5-word phrases already appear in accepted text and it adds at least
   15 new words (one trivia line). A copied paragraph shares most phrases with its source, so it is dropped;
   a section with extra facts (a trick, a trivia point, a strategy tip) isn't.
   - **Paraphrases of a known page:** when a section adds to a page that already exists (Fandom's Drifloon
     next to the Drifloon dossier), each sentence is also checked against that page's words: a sentence
     whose content words are 75% or more already on the page is dropped. This removes Fandom's rewording of
     Bulbapedia while keeping its new facts (shiny colours, behaviour in a later game).
4. **Where new text goes.** A page whose topic already has a rank-1 page (Fandom's Drifloon next to
   `dossiers/pokemon/drifloon.md`) adds its new sections as `supplements/<kind>/<name>-<source>.md`, with
   `supplements:` pointing at that page. A page with no counterpart (a StrategyWiki "Secrets" page, a
   Serebii feature page) is written whole when more than 60% of it is new, minus any section that is a
   near-verbatim copy (90%+ of its phrases known); otherwise just its new sections. Serebii pages go to
   `games/<game>/` (they are per-game feature pages); StrategyWiki route/quest pages to
   `walkthroughs/<game>/`, its Secrets/glitch pages to `tricks/secrets/`, its other pages to `games/<game>/`.

## Use tags: where each document may go

Every document has `use` (which path may take it) and `rag_as` (how RAG takes it), in its front matter and in
`index.jsonl`. They are set by `pokesage/merge/metadata.py` on every run, in this order: an `exclude` rule, then
`eval`, then `rag`, then `both`.

| `use` | Goes to | Rule |
|---|---|---|
| `both` | Fine-tuning and RAG | Everything not caught by a rule below |
| `rag` | RAG only | More than 60% of the lines are table rows: better looked up than memorised |
| `finetune` | Fine-tuning only | Available for later rules; no document gets it today |
| `eval` | Held out for testing; RAG may still serve it | About Legends: Z-A, Mega Dimension or Champions, likely newer than the base model (decision D5) |
| `exclude` | Neither | A rule in `configs/merge_review.yaml` (action `exclude`); the file stays on disk |

| `rag_as` | Meaning |
|---|---|
| `chunks` | Split the prose at headings (see below) |
| `table` | Keep each table whole, split by rows with the header repeated |
| `tool` | A table served as a lookup (`../structured/`), never chunked |
| `none` | Not indexed (`use: exclude`) |

**Excluded** (rules in `configs/merge_review.yaml`): `strategy/smogon/teams/` (sample teams) and the Smogon
analyses of Gen 1–7 (`strategy/smogon/analyses/gen1/` … `gen7/`). Gen 8, Gen 9 and Champions analyses stay.
Pages dropped in review aren't here at all; `exclude` is for files kept on disk but used by neither path.

**Count per folder:**

| Folder | both | rag | finetune | eval | exclude |
|---|---|---|---|---|---|
| `characters/` | 336 | 3 | 0 | 0 | 0 |
| `dossiers/ability/` | 292 | 22 | 0 | 0 | 0 |
| `dossiers/character/` | 403 | 3 | 0 | 0 | 0 |
| `dossiers/formula/` | 0 | 11 | 0 | 0 | 0 |
| `dossiers/item/` | 1,722 | 6 | 0 | 0 | 0 |
| `dossiers/location/` | 871 | 519 | 0 | 0 | 0 |
| `dossiers/move/` | 904 | 31 | 0 | 0 | 0 |
| `dossiers/pokemon/` | 1,025 | 0 | 0 | 0 | 0 |
| `dossiers/trainer/` | 199 | 0 | 0 | 0 | 0 |
| `games/` | 755 | 372 | 0 | 85 | 0 |
| `mechanics/` | 351 | 117 | 0 | 15 | 0 |
| `reference/` | 2 | 2 | 0 | 18 | 0 |
| `strategy/smogon/` | 4,750 | 0 | 0 | 160 | 7,179 |
| `supplements/` | 1,151 | 11 | 0 | 0 | 0 |
| `tricks/` | 106 | 8 | 0 | 1 | 0 |
| `walkthroughs/` | 748 | 460 | 0 | 98 | 0 |
| **total** | 13,615 | 1,565 | 0 | 377 | 7,179 |

## Metadata fields (the same names in every file, for filtering)

| Field | Values | How it is set |
|---|---|---|
| `title` | text | The page title (dossiers: the thing's name) |
| `doc_type` | pokemon, move, ability, item, location, trainer, character, mechanic, game_feature, walkthrough, strategy, team, trick, glitch, npc, trainer_class, reference, supplement | The folder |
| `entity` | a name in `../structured/entities.csv` | Dossiers and Smogon analyses: the thing the page is about |
| `source` | bulbapedia, serebii, strategywiki, fandom, smogon | Where the text came from |
| `games` | game ids (`red-blue` … `scarlet-violet`, `legends-arceus`, `legends-za`, `champions`), or `all` / `unknown` | Most exact first: the folder (`games/`, `walkthroughs/`); the structured tables (Pokémon, move, ability, item dossiers); the Smogon format (`gen4ou` → Diamond/Pearl, Platinum, HeartGold/SoulSilver); the source's own field (locations); the parent page (supplements); the games and generations the text names |
| `dlc` | the-isle-of-armor, the-crown-tundra, the-teal-mask, the-indigo-disk, mochi-mayhem, mega-dimension | The folder or title; the DLC pages' own lists (`../structured/games/game_contents.csv`); and the text: its names, own places and features, new signature Pokémon (Kitakami, Master Dojo, Hyperspace Lumiose, Ogerpon), for documents of that DLC's game. Generous: one sentence about the DLC tags the page |
| `gens` | "1" … "9" (strings, so the list has one type), or `all` / `unknown` | From the games, or "Generation IV", "Gen 6 onward" in the text |
| `regions` | kanto, johto, hoenn, sinnoh, unova, kalos, alola, galar, hisui, paldea, or `all` / `unknown` | From the games; locations keep their own. Champions has no region: `unknown` |
| `format` | a Smogon format (`gen9ou`) | Smogon files only |
| `topics` | `character` 944, `game` 1,212, `location` 1,390, `lore` 4,432, `mechanics` 3,460, `pokemon` 1,025, `reference` 78, `stats` 2,014, `strategy` 12,089, `tips` 3,831, `tricks` 595, `trivia` 4,387, `walkthrough` 1,306 | The folder and the headings |
| `use` | both, rag, finetune, eval, exclude | See the table above |
| `rag_as` | chunks, table, tool, none | See the table above |

- **`all` and `unknown`:** `gens: ["all"]` when a document covers Gen 1–9, `games: ["all"]` when it covers every
  core game; `unknown` when nothing says (documents with unknown games: `characters/` 28, `dossiers/item/` 9, `dossiers/location/` 2, `mechanics/` 14, `supplements/` 53, `tricks/` 2; mostly anime-only Fandom
  supplements and spin-off pages).
- **Filtering:** match the question's game or generation, or `all`: for example
  `gens contains "9" or gens contains "all"`, and `use in (both, rag, eval)` for RAG. `games` from the text is
  generous: a generation the text names without naming a game counts every game of that generation.
- **Documents per DLC:** `mega-dimension` 974, `mochi-mayhem` 248, `the-crown-tundra` 1,648, `the-indigo-disk` 1,675, `the-isle-of-armor` 1,523, `the-teal-mask` 1,680.
- Old builder fields were renamed: `kind` → `doc_type`, `name` → `title`; Bulbapedia's `type` is now `doc_type`.


## What goes to RAG, what goes to fine-tuning

The sources overlap less after this merge, but the two methods still want different things: RAG needs
*everything*, findable; fine-tuning needs *teachable* text, balanced, with no test material.

### RAG: chunk every document

Done by `python -m pokesage.kb.chunks` (sizes in `configs/chunking.yaml`, write-up in `docs/chunking.md`).

- **Split at headings**, not at fixed lengths: a section that fits in 700 tokens stays whole; a larger one
  is cut at its next heading level, then at paragraphs, aiming at 400 tokens. Only sentence cuts overlap.
- **Tables:** never cut mid-row. Split long tables by rows and repeat the header row in every piece.
- **Contextual header on every chunk:** `Page › Section` plus game/gen and source, for example
  `Route 10 (Pokémon Red and Blue walkthrough) › Trainers · Gen 1 · Bulbapedia`. Small models retrieve
  far better when the chunk says what it is about.
- **Keep the front matter as filter metadata** (games, gens, topics, rank, use) so a question about
  Scarlet/Violet only searches Scarlet/Violet, and "trivia" questions can boost `trivia` chunks.
- **Hybrid search:** BM25 (exact names, move names, numbers) plus embeddings (paraphrases), then a
  reranker. Expand queries with `../structured/aliases.csv` ("lando-t" → Landorus-Therian).
- **Dossiers: parent-document retrieval.** Index small chunks, but return the whole section (or the
  "At a glance" block plus the section) to the model.
- **Prefer higher rank** when two retrieved chunks say the same thing.
- Numbers and stats: answer from the structured tables (tools), not from chunks.

### Fine-tuning: draw samples from `use: both`

| Material | Sample type |
|---|---|
| `dossiers/` | Entity Q&A ("What does Drifloon evolve into?", "Where is the Lake of Rage?") |
| `mechanics/`, `dossiers/` moves, abilities, items | Explanations ("How does Protect's success rate drop?") |
| `strategy/` (Smogon) | Strategy reasoning ("Why run Choice Scarf on X?", "How do I beat Y?"), per format |
| `walkthroughs/`, `games/` (prose parts) | "How do I…" and "Where is…" steps, per game |
| `supplements/`, `trivia`/`lore` topics | Trivia and lore Q&A |
| `tricks/` | Glitch and secret Q&A, tagged and down-weighted (they are version-specific and easy to over-learn) |

- **Leave out** `use: eval` (test material), `use: rag` (tables: the model would memorise rows badly;
  give it the tools instead) and `use: exclude`.
- **Balance by topic.** Smogon (17,476,071 tokens) and the
  walkthroughs would otherwise dominate; sample per topic, not per token.
- **Keep the source's facts.** Generate Q&A from one document at a time and keep its answer grounded in
  that text; state the game or generation in the question.
- **Licences:** Bulbapedia, StrategyWiki and Fandom are CC BY-NC-SA, Smogon analyses are © Smogon
  (research use), Serebii is © Serebii: generated samples are for this research project only (see each
  source's manifest in `data/raw/`).

## Known gaps and limits

- The novelty test compares wording, not meaning: a fact restated in completely different words can be
  kept twice, and a short new fact inside a mostly copied section can be lost. `merge_decisions.csv`
  lists every decision with its score for review.
- Glitch pages: one page per glitch "species" is left out (garbage names, broken markup); the glitches
  themselves, their lists and the famous ones (MissingNo., 'M, Bad Egg) are kept. A few kept glitch pages
  still carry wiki markup the renderer couldn't parse (their content is deliberately corrupt text).
- `use: eval` follows each document's `games` tag; dossiers have no game tag (they span every game), so
  Legends: Z-A facts inside them are not flagged. Filter dossier sections by heading if needed.
- Every Pokémon dossier ends with a "Competitive strategy (Smogon)" section copied from `strategy/smogon/`.
  For fine-tuning, use one of the two (skip that section in dossiers, or the Smogon files), or that text
  counts twice.

## Sanity check (rerun with `python -m pokesage.merge.sanity`)

- Left out: the banned-word lists, the character-encoding tables (private-use code points) and one glitch
  list whose markup didn't convert; Bulbapedia pages that are verbatim copies of a dossier; Colosseum/XD-only
  key items (Gear, Sun Shard). Every drop is in `merge_decisions.csv`.
- Cleaned in every document: headings with nothing under them, `__TOC__`, unconverted template lines,
  and tables flattened into one huge line. The type chart page keeps its prose but not its table (the
  header lost the type names; use `structured/battle/type_chart_by_gen.csv`).
- Your review of the largest pages is applied from `configs/merge_review.yaml`: pages whose facts are in a
  structured table are left out (dex lists, moveset/egg-move change logs, move lists, TM lists, whose
  locations moved into `structured/battle/machines.csv`), StrategyWiki strategy pages are left out (strategy
  comes from Smogon and the dossiers), and big tables moved to `../structured/reference/`, each replaced by
  a pointer line; those documents list the files in `tables:`. `python -m pokesage.merge.sanity` lists the
  pages over 10,000 words that have no rule yet.
- Off-topic pages are left out by the same rules: organised-play rulesets (ranked-battle series, regulation
  sets, online competitions), ROM data structures and index lists, hardware and online services, credits,
  and past event distributions. So is a Bulbapedia page a dossier was built from (Festival Plaza, filed as a
  mechanic): the dossier has the same text and more.
- Some pages keep their prose but lose a section or a big table: the move lists on the physical/special/status
  pages, the Pokémon and move lists on the type pages (in `pokemon_by_gen` and `moves_by_game`), Pokémon HOME's
  pricing and version history, and TV Mauville's show transcripts (in its dossier).
