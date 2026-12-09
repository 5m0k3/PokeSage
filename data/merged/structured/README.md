# Structured data

Tables of facts, one row per thing per generation (or per game), joined by ids. Built by
`python -m pokesage.merge structured` from `data/processed/{showdown,pokeapi,smogon,serebii}`
(code: `pokesage/merge/structured.py`). Everything here is regenerated on each run; don't edit by hand.

## Why it is shaped this way

- **Showdown first.** Showdown (the battle simulator's own data) is updated with every game and is exact
  about battle numbers per generation. PokeAPI is wider (species facts, encounters, per-game tables) but
  lags on new games. So each table starts from Showdown where Showdown has the data, and PokeAPI only adds
  columns or tables Showdown doesn't have. When both have a value and they differ, Showdown's is used and
  the pair is listed in `conflicts.csv` (19,263 rows: 19,166 are moves PokeAPI
  says a Pokémon learns in a generation and Showdown doesn't list, usually event, transfer or game-specific
  learns; PokeAPI's row stays in `learnsets_by_game.csv`. The rest are old-generation move PP/accuracy/power
  values, a few evolution links and stat values).
- **Ids on every row.** `ndex` is the National Dex number (one per species, stable across generations);
  `pokemon_id` is PokeAPI's id for a form (Alolan Raichu 10100), so forms never get mixed up by name.
  Showdown forms were matched to PokeAPI forms by id (exact 1,226, default 37, species 54, prefix 24). "default" is a base form PokeAPI names by
  its default form (Deoxys → deoxys-normal). "species" means a cosmetic or type form
  PokeAPI has no row for (Arceus-Bug, Pikachu-Alola cap): it points at the species' default form, and
  height/EV columns are left empty for it.
- **Generation and game are columns, not files.** A question is always about one game or generation
  ("Thunderbolt in Gen 1"), so every table can be filtered by `gen` or `games` directly.
- **`entities.csv` joins the two forms.** Each Pokémon, move, ability, item, location and trainer has one
  row with its Showdown id, PokeAPI id and the path of its dossier in `../unstructured/`. A retrieved
  document can be turned into table lookups, and a table row into its document.

## Files

| File | Rows | Key | Built from | What it answers |
|---|---|---|---|---|
| pokemon/pokemon_by_gen.csv | 5,528 | gen + name (ndex, pokemon_id) | Showdown species; PokeAPI height, base exp, EV yield | Types, base stats, abilities, tiers, weight per generation and form |
| pokemon/species.csv | 1,025 | ndex | PokeAPI | Genus, catch rate, egg cycles, growth rate, legendary/mythical |
| pokemon/evolutions.csv | 657 | from/to ndex + pokemon_id | PokeAPI | How and where each evolution happens |
| pokemon/learnsets.csv | 318,931 | pokemon + move + gen | Showdown | Which moves a Pokémon learns per generation, and how |
| pokemon/learnsets_by_game.csv | 609,651 | ndex + pokemon_id + games | PokeAPI | The same per game, with level-up levels |
| pokemon/encounters.csv | 109,920 | game + location + pokemon | PokeAPI | Where to catch it (Gen 1–7 and Let's Go) |
| pokemon/wild_held_items.csv | 5,413 | pokemon + game | PokeAPI | Items wild Pokémon hold |
| pokemon/dex_numbers.csv | 8,010 | ndex + pokedex | PokeAPI | Regional Pokédex numbers |
| battle/moves_by_gen.csv | 4,570 | gen + id | Showdown | Power, accuracy, PP, type, category, effect per generation |
| battle/moves_by_game.csv | 17,975 | move_id + games | PokeAPI | The same per game (Let's Go, Legends) |
| battle/abilities_by_gen.csv | 1,370 | gen + id | Showdown | What an ability does in each generation |
| battle/items_by_gen.csv | 1,897 | gen + id | Showdown; PokeAPI category, pocket, price | Held/battle item effects, Mega Stones, Fling power |
| battle/items_pokeapi_only.csv | 1,587 | item_id | PokeAPI | Key items, balls, berries and others Showdown doesn't model |
| battle/type_chart_by_gen.csv | 2,756 | gen + attacking + defending | Showdown | Type matchups per generation |
| battle/natures.csv | 25 | nature | Showdown; PokeAPI flavours | Stat changes, liked/disliked flavours |
| battle/machines.csv | 2,347 | games + machine | PokeAPI; Serebii locations, S/V crafting, BDSP TMs | Which TM/HM/TR teaches which move, per game, and where to find it |
| game_text.csv | 16,154 | kind + id + games | PokeAPI | Pokédex entries and move/item/ability descriptions |
| competitive/*.csv | 1,583,455 | format + pokemon | Smogon | Recommended sets, usage %, common teammates/counters, metagame styles |
| legends_za/*.csv | 65 tables | per table | Serebii | Legends: Z-A content no other table has |
| reference/**/*.csv | see manifest | section + the page's columns | tables moved out of ../unstructured/ pages | Item lists, clothing, research tasks, raid dens, S/V Tera Raids (one row per raid Pokémon) |
| games/game_contents.csv | 1,474 | games + dlc + kind + name | Bulbapedia game and DLC pages (kb/overview.py) | What each game or DLC page adds: Pokémon (new/returning, regional #), moves, abilities, items, characters; 1,376 rows matched to a dossier |
| entities.csv | 5,111 | kind + showdown_id | all of the above + dossiers | The join table: every id of a thing, and its dossier |
| aliases.csv | 1,405 | alias | Showdown aliases (romaji removed) + spelling variants | What players type → the canonical name |
| conflicts.csv | 19,263 | kind + name + gen + field | Showdown vs PokeAPI | Every value where the two disagreed; Showdown's was used |

## Use tags and filter metadata

Every table has a `use` (the same values as the documents: `both`, `rag`, `finetune`, `eval`, `exclude`) and is
served to RAG as a **tool** (`rag_as: tool`): looked up, never chunked. `both` means RAG plus templated
fine-tuning Q&A generated from the rows; `rag` means lookups only (long-tail rows the model would memorise
badly); `eval` is Legends: Z-A material held out for testing (decision D5); `exclude` is not facts.
`catalog.csv` lists every table with these fields, written by `pokesage/merge/metadata.py`:

| File | use | games | gens | Filter columns | Rows |
|---|---|---|---|---|---|
| `aliases.csv` | rag | all | all | — | 1,405 |
| `battle/abilities_by_gen.csv` | both | ruby-sapphire … legends-za (18) | 3 … 9 (7) | gen; introduced_gen | 1,370 |
| `battle/items_by_gen.csv` | both | all | all | gen; introduced_gen | 1,897 |
| `battle/items_pokeapi_only.csv` | rag | all | all | introduced_gen | 1,587 |
| `battle/machines.csv` | both | red-blue … legends-za (21) | all | games; dlc; gen | 2,347 |
| `battle/moves_by_game.csv` | rag | all | all | games; dlc; gen | 17,975 |
| `battle/moves_by_gen.csv` | both | all | all | gen | 4,570 |
| `battle/natures.csv` | both | all | all | — | 25 |
| `battle/type_chart_by_gen.csv` | both | all | all | gen | 2,756 |
| `competitive/metagame_styles.csv` | rag | all | all | gen; format | 4,017 |
| `competitive/sets.csv` | rag | all | all | gen; format | 19,987 |
| `competitive/usage.csv` | rag | all | all | gen; format | 35,723 |
| `competitive/usage_details.csv` | rag | all | all | gen; format | 1,523,728 |
| `conflicts.csv` | exclude | all | all | gen | 19,263 |
| `entities.csv` | rag | all | all | — | 5,111 |
| `game_text.csv` | both | red-blue … champions (21) | all | games; dlc | 16,154 |
| `games/game_contents.csv` | rag | red-blue … legends-za (19) | all | games; dlc | 1,474 |
| `pokemon/dex_numbers.csv` | both | all | all | — | 8,010 |
| `pokemon/encounters.csv` | rag | red-blue … sword-shield (18) | 1 … 8 (8) | games; dlc; gen | 109,920 |
| `pokemon/evolutions.csv` | both | all | all | — | 657 |
| `pokemon/learnsets.csv` | both | all | all | gen | 318,931 |
| `pokemon/learnsets_by_game.csv` | rag | red-blue … champions (22) | all | games; gen | 609,651 |
| `pokemon/pokemon_by_gen.csv` | both | all | all | gen | 5,528 |
| `pokemon/species.csv` | both | all | all | introduced_gen | 1,025 |
| `pokemon/wild_held_items.csv` | rag | ruby-sapphire … ultra-sun-ultra-moon (12) | 3 … 7 (5) | games | 5,413 |
| `reference/**` (115 tables) | eval, rag | per table | per table | — | 14,896 |
| `legends_za/**` (65 tables) | eval | per table | per table | — | 5,543 |

**Row-level filter columns, the same name in every table:**
- `games`: game ids (`sword-shield`, `scarlet-violet`, …, joined with "; "), the same vocabulary as the documents'
  `games` (`pokesage/kb/games.py`). The source's own wording is kept next to it in `game_names`
  ("Sword: The Isle of Armor"), and a DLC is in `dlc` (`the-isle-of-armor`). `encounters` and
  `wild_held_items` used to call this column `game`.
- `gen`: the generation a row is about. The `competitive/` tables get it from the format (`gen9ou` → 9).
- `introduced_gen`: the generation a thing first appeared in (`species.generation` and
  `items_pokeapi_only.first_gen` were renamed to it).
- A table with no game or generation column holds for every game (`games: all`, `gens: all` in the catalog).

**Size per folder** (tokens ≈ bytes / 4; a CSV is never fed whole to a model, but this is what it would cost):

| Folder | CSV files | Tokens (approx.) |
|---|---|---|
| `competitive/` | 4 | 22,360,984 |
| `pokemon/` | 8 | 18,934,324 |
| `battle/` | 8 | 1,316,589 |
| top level (`entities`, `aliases`, …) | 5 | 1,293,408 |
| `reference/` | 115 | 512,562 |
| `legends_za/` | 65 | 165,170 |
| `games/` | 1 | 53,560 |
| **total** | 206 | 44,636,598 |

## How to use it

### For RAG: don't chunk these tables

Tables chunked as text lose their columns and get retrieved by accident ("90" matches anything). Serve
them as **tools** instead:

- lookups by id: `get_pokemon(name, gen)`, `get_move(name, gen)`, `type_matchup(attacking, defending, gen)`,
  `learnset(pokemon, gen, method)`, `where_to_catch(pokemon, game)`, `usage(format, pokemon)`;
- resolve the user's words first with `aliases.csv` ("ttar", "lando-t", "Flabebe") and `entities.csv`;
- load them into any query engine you like when serving (SQLite, DuckDB, pandas); they are plain CSV.

If a retriever does need text for an entity (for example to mix with documents), render a short
**fact card** from the rows at query time ("Garchomp (Gen 4): Dragon/Ground, 108/130/95/80/85/102, Sand
Veil / Rough Skin") instead of indexing raw rows.

### For fine-tuning: templated Q&A and tool traces

- **Templated question/answer pairs**, correct by construction: base stats per generation, types and type
  matchups, abilities, evolution methods, learn levels, TM availability, move power/accuracy changes
  across generations ("What was Thunderbolt's power in Gen 5?"). Vary the wording; always state the
  generation or game in the question, because the answer depends on it.
- **Tool-call traces** for the agentic model: a question, the tool call(s) against these tables, the rows
  returned, the final answer.
- **Weight by what players ask.** Stats, types, matchups, evolutions and where-to-catch are common;
  `usage_details.csv` (1,523,728 rows) and
  `encounters.csv` are long-tail: keep those for tools, don't turn every row into a sample.
- **Hold out Legends: Z-A / Champions facts** (`legends_za/`, Champions formats) for evaluation if the base
  model predates them (decision D5).

## Known gaps

- No encounter tables for Sword/Shield and later in PokeAPI; for those games, locations come from the
  location dossiers and walkthroughs in `../unstructured/`.
- Legends: Z-A has no structured learnsets or locations beyond Serebii's tables.
- Smogon usage is one month (see `competitive/usage.csv`'s `month` column).

## Sanity check (rerun with `python -m pokesage.merge.sanity`)

- `competitive/usage_details.csv` keeps rows at 1% usage or more (counters keep every row): the long tail
  was half a million rows of noise.
- Exact duplicate rows are removed from every table, and so are columns empty in every row.
  `encounters.csv` has a `count` column instead of repeated rows (one row per identical encounter slot).
- Two Serebii Z-A tables are left out (`transferonly`, `looks`): their distinguishing column was an image,
  so the rows were indistinguishable copies.

## `reference/`: tables moved out of documents

Your review of the largest pages (`configs/merge_review.yaml`) moved big tables out of the documents: each
page keeps its prose plus a line pointing to the CSV here, at the page's own path
(`reference/games/scarlet-violet/customisation.csv` for `../unstructured/games/scarlet-violet/customisation.md`).
Every CSV starts with `section`, the heading the table sat under. `games/scarlet-violet/tera_raids.csv` is built
from Serebii's HTML: one row per raid Pokémon with stars, region, moves, actions and item drops. This folder is
written by the unstructured merge, which runs first. **Use:** tool lookups, like the other tables.
