"""README.md for data/merged/structured and data/merged/unstructured, written by every merge run so the
numbers in it are always the current ones."""

from __future__ import annotations

from typing import Any

from . import structured, unstructured


def _table(rows: list[tuple[str, ...]]) -> str:
    head, *body = rows
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(r) + " |" for r in body])


def _n(stats: dict[str, Any], key: str) -> str:
    return f"{stats.get(key, 0):,}"


def _csv_tokens(root) -> list[tuple[str, str, str]]:
    """Approximate tokens per folder (bytes / 4, the same rule of thumb as the dossiers' tokens_est)."""
    sizes: dict[str, list[int]] = {}
    for f in root.rglob("*.csv"):
        rel = f.relative_to(root).parts
        key = f"`{rel[0]}/`" if len(rel) > 1 else "top level (`entities`, `aliases`, …)"
        sizes.setdefault(key, []).append(f.stat().st_size)
    rows = [(k, f"{len(v):,}", f"{sum(v) // 4:,}") for k, v in sorted(sizes.items(), key=lambda kv: -sum(kv[1]))]
    total = sum(sum(v) for v in sizes.values())
    return rows + [("**total**", f"{sum(len(v) for v in sizes.values()):,}", f"{total // 4:,}")]


def _short(v: str) -> str:
    """"diamond-pearl; platinum; ..." -> "diamond-pearl … scarlet-violet (19)" so a catalog cell stays readable."""
    parts = [p for p in v.split("; ") if p]
    return v if len(parts) <= 3 else f"{parts[0]} … {parts[-1]} ({len(parts)})"


def _grouped(cat: list[list[str]]) -> list[tuple[str, ...]]:
    """The many small reference/ and legends_za/ tables as one row per folder."""
    out = []
    for prefix in ("reference/", "legends_za/"):
        rows = [r for r in cat if r[0].startswith(prefix)]
        if rows:
            uses = ", ".join(sorted({r[1] for r in rows}))
            out.append((f"`{prefix}**` ({len(rows)} tables)", uses, "per table", "per table", "—", f"{sum(int(r[6]) for r in rows):,}"))
    return out


def structured_readme(s: dict[str, Any]) -> str:
    tables = _table([
        ("File", "Rows", "Key", "Built from", "What it answers"),
        ("pokemon/pokemon_by_gen.csv", _n(s, "pokemon_by_gen"), "gen + name (ndex, pokemon_id)",
         "Showdown species; PokeAPI height, base exp, EV yield", "Types, base stats, abilities, tiers, weight per generation and form"),
        ("pokemon/species.csv", _n(s, "species"), "ndex", "PokeAPI", "Genus, catch rate, egg cycles, growth rate, legendary/mythical"),
        ("pokemon/evolutions.csv", _n(s, "evolutions"), "from/to ndex + pokemon_id", "PokeAPI", "How and where each evolution happens"),
        ("pokemon/learnsets.csv", _n(s, "learnsets"), "pokemon + move + gen", "Showdown", "Which moves a Pokémon learns per generation, and how"),
        ("pokemon/learnsets_by_game.csv", _n(s, "learnsets_by_game"), "ndex + pokemon_id + games", "PokeAPI", "The same per game, with level-up levels"),
        ("pokemon/encounters.csv", _n(s, "encounters"), "game + location + pokemon", "PokeAPI", "Where to catch it (Gen 1–7 and Let's Go)"),
        ("pokemon/wild_held_items.csv", _n(s, "wild_held_items"), "pokemon + game", "PokeAPI", "Items wild Pokémon hold"),
        ("pokemon/dex_numbers.csv", _n(s, "dex_numbers"), "ndex + pokedex", "PokeAPI", "Regional Pokédex numbers"),
        ("battle/moves_by_gen.csv", _n(s, "moves_by_gen"), "gen + id", "Showdown", "Power, accuracy, PP, type, category, effect per generation"),
        ("battle/moves_by_game.csv", _n(s, "moves_by_game"), "move_id + games", "PokeAPI", "The same per game (Let's Go, Legends)"),
        ("battle/abilities_by_gen.csv", _n(s, "abilities_by_gen"), "gen + id", "Showdown", "What an ability does in each generation"),
        ("battle/items_by_gen.csv", _n(s, "items_by_gen"), "gen + id", "Showdown; PokeAPI category, pocket, price", "Held/battle item effects, Mega Stones, Fling power"),
        ("battle/items_pokeapi_only.csv", _n(s, "items_pokeapi_only"), "item_id", "PokeAPI", "Key items, balls, berries and others Showdown doesn't model"),
        ("battle/type_chart_by_gen.csv", _n(s, "type_chart_by_gen"), "gen + attacking + defending", "Showdown", "Type matchups per generation"),
        ("battle/natures.csv", _n(s, "natures"), "nature", "Showdown; PokeAPI flavours", "Stat changes, liked/disliked flavours"),
        ("battle/machines.csv", _n(s, "machines"), "games + machine", "PokeAPI; Serebii locations, S/V crafting, BDSP TMs",
         "Which TM/HM/TR teaches which move, per game, and where to find it"),
        ("game_text.csv", _n(s, "game_text"), "kind + id + games", "PokeAPI", "Pokédex entries and move/item/ability descriptions"),
        ("competitive/*.csv", f"{_n(s, 'competitive_rows') if 'competitive_rows' in s else 'see manifest'}", "format + pokemon",
         "Smogon", "Recommended sets, usage %, common teammates/counters, metagame styles"),
        ("legends_za/*.csv", f"{s.get('legends_za_tables', 0)} tables", "per table", "Serebii", "Legends: Z-A content no other table has"),
        ("reference/**/*.csv", "see manifest", "section + the page's columns", "tables moved out of ../unstructured/ pages",
         "Item lists, clothing, research tasks, raid dens, S/V Tera Raids (one row per raid Pokémon)"),
        ("games/game_contents.csv", _n(s, "game_contents"), "games + dlc + kind + name", "Bulbapedia game and DLC pages (kb/overview.py)",
         f"What each game or DLC page adds: Pokémon (new/returning, regional #), moves, abilities, items, characters; "
         f"{_n(s, 'game_contents_matched')} rows matched to a dossier"),
        ("entities.csv", _n(s, "entities"), "kind + showdown_id", "all of the above + dossiers", "The join table: every id of a thing, and its dossier"),
        ("aliases.csv", _n(s, "aliases"), "alias", "Showdown aliases (romaji removed) + spelling variants", "What players type → the canonical name"),
        ("conflicts.csv", _n(s, "conflicts"), "kind + name + gen + field", "Showdown vs PokeAPI", "Every value where the two disagreed; Showdown's was used"),
    ])
    match = ", ".join(f"{k.removeprefix('form_match_')} {v:,}" for k, v in s.items() if k.startswith("form_match_"))
    return f"""# Structured data

Tables of facts, one row per thing per generation (or per game), joined by ids. Built by
`python -m pokesage.merge structured` from `data/processed/{{showdown,pokeapi,smogon,serebii}}`
(code: `pokesage/merge/structured.py`). Everything here is regenerated on each run; don't edit by hand.

## Why it is shaped this way

- **Showdown first.** Showdown (the battle simulator's own data) is updated with every game and is exact
  about battle numbers per generation. PokeAPI is wider (species facts, encounters, per-game tables) but
  lags on new games. So each table starts from Showdown where Showdown has the data, and PokeAPI only adds
  columns or tables Showdown doesn't have. When both have a value and they differ, Showdown's is used and
  the pair is listed in `conflicts.csv` ({_n(s, 'conflicts')} rows: {_n(s, 'conflicts_learnset')} are moves PokeAPI
  says a Pokémon learns in a generation and Showdown doesn't list, usually event, transfer or game-specific
  learns; PokeAPI's row stays in `learnsets_by_game.csv`. The rest are old-generation move PP/accuracy/power
  values, a few evolution links and stat values).
- **Ids on every row.** `ndex` is the National Dex number (one per species, stable across generations);
  `pokemon_id` is PokeAPI's id for a form (Alolan Raichu 10100), so forms never get mixed up by name.
  Showdown forms were matched to PokeAPI forms by id ({match}). "default" is a base form PokeAPI names by
  its default form (Deoxys → deoxys-normal). "species" means a cosmetic or type form
  PokeAPI has no row for (Arceus-Bug, Pikachu-Alola cap): it points at the species' default form, and
  height/EV columns are left empty for it.
- **Generation and game are columns, not files.** A question is always about one game or generation
  ("Thunderbolt in Gen 1"), so every table can be filtered by `gen` or `games` directly.
- **`entities.csv` joins the two forms.** Each Pokémon, move, ability, item, location and trainer has one
  row with its Showdown id, PokeAPI id and the path of its dossier in `../unstructured/`. A retrieved
  document can be turned into table lookups, and a table row into its document.

## Files

{tables}

## Use tags and filter metadata

Every table has a `use` (the same values as the documents: `both`, `rag`, `finetune`, `eval`, `exclude`) and is
served to RAG as a **tool** (`rag_as: tool`): looked up, never chunked. `both` means RAG plus templated
fine-tuning Q&A generated from the rows; `rag` means lookups only (long-tail rows the model would memorise
badly); `eval` is Legends: Z-A material held out for testing (decision D5); `exclude` is not facts.
`catalog.csv` lists every table with these fields, written by `pokesage/merge/metadata.py`:

{_table([("File", "use", "games", "gens", "Filter columns", "Rows")] + [(f"`{r[0]}`", r[1], _short(r[3]), _short(r[4]), r[5] or "—", f"{int(r[6]):,}") for r in s.get("catalog", []) if not r[0].startswith(("reference/", "legends_za/"))] + _grouped(s.get("catalog", [])))}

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

{_table([("Folder", "CSV files", "Tokens (approx.)")] + _csv_tokens(structured.OUT))}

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
  `usage_details.csv` ({_n(s, 'usage_details_rows') if 'usage_details_rows' in s else '2M+'} rows) and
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
"""


USE_TAGS = [
    ("both", "Fine-tuning and RAG", "Everything not caught by a rule below"),
    ("rag", "RAG only", "More than 60% of the lines are table rows: better looked up than memorised"),
    ("finetune", "Fine-tuning only", "Available for later rules; no document gets it today"),
    ("eval", "Held out for testing; RAG may still serve it", "About Legends: Z-A, Mega Dimension or Champions, likely "
     "newer than the base model (decision D5)"),
    ("exclude", "Neither", "A rule in `configs/merge_review.yaml` (action `exclude`); the file stays on disk"),
]
RAG_AS = [("chunks", "Split the prose at headings (see below)"), ("table", "Keep each table whole, split by rows with the header repeated"),
          ("tool", "A table served as a lookup (`../structured/`), never chunked"), ("none", "Not indexed (`use: exclude`)")]
FIELDS = [
    ("title", "text", "The page title (dossiers: the thing's name)"),
    ("doc_type", "pokemon, move, ability, item, location, trainer, character, mechanic, game_feature, walkthrough, "
     "strategy, team, trick, glitch, npc, trainer_class, reference, supplement", "The folder"),
    ("entity", "a name in `../structured/entities.csv`", "Dossiers and Smogon analyses: the thing the page is about"),
    ("source", "bulbapedia, serebii, strategywiki, fandom, smogon", "Where the text came from"),
    ("games", "game ids (`red-blue` … `scarlet-violet`, `legends-arceus`, `legends-za`, `champions`), or `all` / `unknown`",
     "Most exact first: the folder (`games/`, `walkthroughs/`); the structured tables (Pokémon, move, ability, item "
     "dossiers); the Smogon format (`gen4ou` → Diamond/Pearl, Platinum, HeartGold/SoulSilver); the source's own field "
     "(locations); the parent page (supplements); the games and generations the text names"),
    ("dlc", "the-isle-of-armor, the-crown-tundra, the-teal-mask, the-indigo-disk, mochi-mayhem, mega-dimension",
     "The folder or title; the DLC pages' own lists (`../structured/games/game_contents.csv`); and the text: its "
     "names, own places and features, new signature Pokémon (Kitakami, Master Dojo, Hyperspace Lumiose, Ogerpon), for "
     "documents of that DLC's game. Generous: one sentence about the DLC tags the page"),
    ("gens", "\"1\" … \"9\" (strings, so the list has one type), or `all` / `unknown`", "From the games, or "
     "\"Generation IV\", \"Gen 6 onward\" in the text"),
    ("regions", "kanto, johto, hoenn, sinnoh, unova, kalos, alola, galar, hisui, paldea, or `all` / `unknown`",
     "From the games; locations keep their own. Champions has no region: `unknown`"),
    ("format", "a Smogon format (`gen9ou`)", "Smogon files only"),
    ("topics", "{topics}", "The folder and the headings"),
    ("use", "both, rag, finetune, eval, exclude", "See the table above"),
    ("rag_as", "chunks, table, tool, none", "See the table above"),
]


def use_and_metadata(s: dict[str, Any], topics: str) -> str:
    folders = sorted({k.split(":")[1] for k in s if k.startswith("use_by_folder:")})
    uses = [u for u, *_ in USE_TAGS]
    per_folder = _table([("Folder", *uses)] + [(f"`{f}/`", *(_n(s, f"use_by_folder:{f}:{u}") for u in uses)) for f in folders]
                        + [("**total**", *(_n(s, f"use:{u}") for u in uses))])
    unknown = ", ".join(f"`{k.split(':')[1]}/` {v:,}" for k, v in sorted(s.items()) if k.startswith("unknown_games:")) or "none"
    dlc_counts = ", ".join(f"`{k.split(':')[1]}` {v:,}" for k, v in sorted(s.items()) if k.startswith("dlc:")) or "none"
    fields = _table([("Field", "Values", "How it is set")] + [(f"`{f}`", v.replace("{topics}", topics), h) for f, v, h in FIELDS])
    return f"""## Use tags: where each document may go

Every document has `use` (which path may take it) and `rag_as` (how RAG takes it), in its front matter and in
`index.jsonl`. They are set by `pokesage/merge/metadata.py` on every run, in this order: an `exclude` rule, then
`eval`, then `rag`, then `both`.

{_table([("`use`", "Goes to", "Rule")] + [(f"`{u}`", g, r) for u, g, r in USE_TAGS])}

{_table([("`rag_as`", "Meaning")] + [(f"`{r}`", m) for r, m in RAG_AS])}

**Excluded** (rules in `configs/merge_review.yaml`): `strategy/smogon/teams/` (sample teams) and the Smogon
analyses of Gen 1–7 (`strategy/smogon/analyses/gen1/` … `gen7/`). Gen 8, Gen 9 and Champions analyses stay.
Pages dropped in review aren't here at all; `exclude` is for files kept on disk but used by neither path.

**Count per folder:**

{per_folder}

## Metadata fields (the same names in every file, for filtering)

{fields}

- **`all` and `unknown`:** `gens: ["all"]` when a document covers Gen 1–9, `games: ["all"]` when it covers every
  core game; `unknown` when nothing says (documents with unknown games: {unknown}; mostly anime-only Fandom
  supplements and spin-off pages).
- **Filtering:** match the question's game or generation, or `all`: for example
  `gens contains "9" or gens contains "all"`, and `use in (both, rag, eval)` for RAG. `games` from the text is
  generous: a generation the text names without naming a game counts every game of that generation.
- **Documents per DLC:** {dlc_counts}.
- Old builder fields were renamed: `kind` → `doc_type`, `name` → `title`; Bulbapedia's `type` is now `doc_type`.
"""


def unstructured_readme(s: dict[str, Any]) -> str:
    def src(name: str) -> str:
        whole, part, dropped = (s.get(f"{name}:pages_{k}", 0) for k in ("whole", "partial", "dropped"))
        kept, sdrop = s.get(f"{name}:sections_kept", 0), s.get(f"{name}:sections_dropped", 0)
        return (f"{whole:,} pages whole, {part:,} partly, {dropped:,} dropped; "
                f"{kept:,} of {kept + sdrop:,} sections kept")
    folders = _table([("Folder", "What", "Tokens (approx.)")] + [
        (f"`{k}/`", d, f"{s.get('tokens_by_folder', {}).get(k, 0):,}") for k, d in (
            ("dossiers", "One page per Pokémon, move, ability, item, location, trainer and story character (Bulbapedia + Showdown + PokeAPI + Smogon)"),
            ("strategy", "Smogon analyses per format and generation, and sample teams"),
            ("mechanics", "How the games work: battle rules, breeding, EVs, status, …"),
            ("games", "Per game: the game and DLC pages (The Teal Mask, The Crown Tundra, ...), story and system pages (Bulbapedia), Serebii's feature pages, StrategyWiki's controls/gameplay pages"),
            ("walkthroughs", "Per game: Bulbapedia's walkthrough parts; StrategyWiki/Fandom pages where they add something"),
            ("tricks", "Glitches (Bulbapedia) and secrets (StrategyWiki)"),
            ("characters", "Useful NPCs (Move Reminder, Name Rater, …) and `trainer-classes/` (Ace Trainer, Hiker, …)"),
            ("reference", "Kept list pages (List of routes, …)"),
            ("supplements", "New sections from lower-ranked sources for a page that already exists (Fandom biology/trivia, …)"),
        )] + [("**total**", "", f"{sum(s.get('tokens_by_folder', {}).values()):,}")])
    topics = ", ".join(f"`{k.removeprefix('topic:')}` {v:,}" for k, v in sorted(s.items()) if k.startswith("topic:"))
    metadata_sections = use_and_metadata(s, topics)
    return f"""# Unstructured data

Every text document, merged so each fact appears once, with the same metadata on every file. Built by
`python -m pokesage.merge unstructured` (code: `pokesage/merge/unstructured.py`, `novelty.py`). The
`dossiers/` and `strategy/` folders are written by their own builders (`python -m pokesage.kb.dossiers`,
`python -m pokesage.process smogon`); the merge only rewrites their front matter (`pokesage/merge/metadata.py`),
never their text. Everything else is regenerated on each run.

## Folders

{folders}

`index.jsonl` has one row per document ({_n(s, 'index_rows')} rows) with the same metadata fields as the
front matter (below), plus rank, supplements, tables and tokens. `merge_decisions.csv` has every kept/dropped decision for
lower-ranked sources, with its score.

## How the sources were merged

1. **Rank 1, kept whole:** Bulbapedia (its pages and the dossiers built from it) and Smogon (competitive
   strategy, which no other source covers in depth).
2. **Rank 2, Serebii** ({src('serebii')}), then **rank 3, StrategyWiki** ({src('strategywiki')}) and
   **Fandom** ({src('fandom')}): only what the ranks above lack.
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

{metadata_sections}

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
- **Balance by topic.** Smogon ({s.get('tokens_by_folder', {}).get('strategy', 0):,} tokens) and the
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
"""


def write(part: str, stats: dict[str, Any]) -> None:
    out = structured.OUT if part == "structured" else unstructured.OUT
    text = structured_readme(stats) if part == "structured" else unstructured_readme(stats)
    (out / "README.md").write_text(text, encoding="utf-8")
