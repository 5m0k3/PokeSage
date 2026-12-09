# The PokéSage data, source by source

This folder holds every piece of raw data PokéSage is built on. This guide explains **what each source is, why we collected it, what it looks like on disk, and which part of the project it feeds**. Every example below is copied from the real snapshot `2026-10-20`. Long text is cut short (marked `…`) and some JSON is trimmed to the fields that matter.

Newer snapshots exist with the same format: **2026-10-21** for PokeAPI, Smogon, Showdown and Fandom (adding Showdown's Legends: Z-A file, §3, and Fandom walkthroughs for 12 games), **2026-10-22** for Bulbapedia and StrategyWiki (walkthroughs for every main-series game, plus Bulbapedia's useful-NPC pages such as *Move Reminder*, grouped as `npc`), and **2026-10-23** for Bulbapedia again, now also with every Pokémon, move and trainer page and 171 templates (`Template:MoveInfobox` and the move-variation navboxes, grouped as `template`) that the move dossiers read. What each game is covered by is in the [coverage table](#coverage-by-game) below.

How the data was collected (scripts, design choices, bugs found) is covered in [docs/phase1_data_collection.md](../docs/phase1_data_collection.md). This file is about the data itself.

---

## 1. The big picture

PokéSage asks: *does a small model answer Pokémon questions better when facts are trained into its weights, or when it can look them up with tools and retrieval?* (Retrieval means searching a text collection for relevant passages and giving them to the model.) To test that, we need three kinds of data.

| Kind | Sources | Becomes, in Phase 2 | Answers questions like |
|---|---|---|---|
| **Structured facts**: numbers and tables, exact, per game | PokeAPI, Showdown | A DuckDB database plus *tools* the model calls (`get_pokemon`, `type_effectiveness`, …) | "Base Speed of Garchomp?", "Does Steel resist Ghost in Gen 5?" |
| **Competitive strategy**: what real players do | Smogon | A usage table plus searchable strategy text | "What's the best set for Great Tusk?", "Who counters Kingambit?" |
| **Prose**: explanations, walkthroughs, lore | Bulbapedia, Fandom, StrategyWiki | Text *chunks* in a vector index the model searches (`search_knowledge`) | "How do you reach the Regi chambers in Emerald?" |

Why both facts *and* prose? Numbers stated in prose go stale and contradict each other across wikis, so the project plan's rule is that **every number comes from structured data, never from text or the model's memory**. Prose covers what tables can't: where to go, why a mechanic works the way it does, what a town is like.

### Sizes at a glance

| Source | Files | On disk | Licence (short) |
|---|---|---|---|
| `pokeapi/` | 187 CSV tables | 40 MB | BSD-3 (code); data from the games |
| `showdown/` | 65 JSON files | 33 MB | MIT |
| `smogon/` | 623 JSON files | 288 MB | Analyses/sets © Smogon (research only); usage stats public domain |
| `bulbapedia/` | 1 JSONL file, 5,615 pages | 71 MB | CC BY-NC-SA (research only, don't redistribute) |
| `fandom/` | 1 JSONL file, 3,005 pages | 34 MB | CC BY-SA |
| `strategywiki/` | 1 JSONL file, 172 pages | 1.4 MB | CC BY-SA |
| `serebii/` (from 2026-10-22) | 1 JSONL file, 1,421 pages | 152 MB | — |

None of the raw data is committed to git (see `.gitignore`); only each snapshot's `manifest.json` is.

### Folder layout

```
data/
├── README.md                  ← this file
├── raw/<source>/<snapshot>/   ← exactly what was downloaded, never edited by hand
│   └── manifest.json          ← written last; its presence = "this snapshot is complete"
├── processed/                 ← derived data, rebuilt from raw/
│   ├── dossiers/              ← one Markdown one-pager per Pokémon, trainer, move, ability, item, location (docs/dossiers.md)
│   └── <source>/              ← each source cleaned on its own: tables (CSV) and/or documents (Markdown) (docs/processing.md)
├── index/                     ← RAG chunks and their parent sections, cut from merged/ (docs/chunking.md)
│   ├── t250/, t600/           ← the same corpus cut at other chunk sizes, for the size comparison
│   ├── embeddings.npy, …      ← vectors per chunk set from the embedding run (docs/embedding.md); base only so far
│   ├── lancedb/               ← the search index: vectors + BM25 + filters, and <set>.manifest.json naming the live table
│   └── queries/               ← vectors of the benchmark questions, made on Colab (7,508: 3,754 questions × 2 instruction wordings)
├── eval/                      ← Phase 3: frozen benchmark questions
└── cache/                     ← scratch space, safe to delete
```

### The manifest: every snapshot's ID card

Every snapshot folder has a `manifest.json` that says exactly what is in it and where it came from, so any number later in the project can be traced back to its source. Trimmed example from `raw/pokeapi/2026-10-20/manifest.json`:

```json
{
  "source": "pokeapi",
  "snapshot": "2026-10-20",
  "licence": "BSD-3-Clause (code); data compiled from the games, see repo README",
  "upstream": {
    "repo": "https://github.com/PokeAPI/pokeapi.git",
    "commit": "e2710d30d14b3f4dc6a02a4a71e8619cd835b7ff",
    "commit_date": "2026-10-20T02:48:03+02:00"
  },
  "totals": { "files": 187, "bytes": 41658536 },
  "files": [
    { "path": "csv/abilities.csv", "bytes": 7074,
      "sha256": "74c3588ad48e08e54ff01f432899a4028c3e91508bbd53201df85e1f6b9e9ef3", "records": 374 }
  ]
}
```

- `upstream` pins the version: a git commit for git sources, npm package versions for Showdown, and the highest revision id for wikis.
- `sha256` is a fingerprint of each file. If even one byte changes, the hash changes, so you can prove two snapshots are identical.
- `records` is a quick row or page count, so you can sanity-check a snapshot without opening it.

---

### Coverage by game

What the latest snapshots hold for each game: Bulbapedia from 2026-10-26, StrategyWiki and Serebii from 2026-10-22, PokeAPI, Smogon, Showdown and Fandom from 2026-10-21. Numbers are counted from the files; walkthrough numbers are pages per wiki.

| Game | Gen | Stats & moves | Learnsets (Pokémon) | Wild encounters (rows) | Pokédex text (entries) | Walkthrough | Game, DLC and story pages (Bulbapedia) |
|---|---|---|---|---|---|---|---|
| Red / Blue | 1 | ✅ | ✅ 151 | ✅ 1,782 | ✅ 302 | ✅ Bulbapedia 18 + StrategyWiki 53 + Fandom 5 | ✅ 1 |
| Yellow | 1 | ✅ | ✅ 151 | ✅ 877 | ✅ 151 | ✅ Bulbapedia 18 + StrategyWiki 4 + Fandom 3 | ✅ 3 |
| Gold / Silver | 2 | ✅ | ✅ 251 | ✅ 5,640 | ✅ 502 | ✅ Bulbapedia 30 + StrategyWiki 100 | ✅ 1 |
| Crystal | 2 | ✅ | ✅ 251 | ✅ 3,183 | ✅ 251 | ✅ Bulbapedia 30 + StrategyWiki 5 | ✅ 7 |
| Ruby / Sapphire | 3 | ✅ | ✅ 389 | ✅ 3,057 | ✅ 772 | ✅ Bulbapedia 24 + StrategyWiki 105 + Fandom 3 | ✅ 2 |
| Emerald | 3 | ✅ | ✅ 389 | ✅ 1,647 | ✅ 386 | ✅ Bulbapedia 22 + StrategyWiki 16 | ✅ 9 |
| FireRed / LeafGreen | 3 | ✅ | ✅ 390 | ✅ 4,234 | ✅ 772 | ✅ Bulbapedia 21 + StrategyWiki 81 + Fandom 4 | ✅ 1 |
| Diamond / Pearl | 4 | ✅ | ✅ 501 | ✅ 8,784 | ✅ 986 | ✅ Bulbapedia 33 + StrategyWiki 110 + Fandom 10 | ✅ 3 |
| Platinum | 4 | ✅ | ✅ 508 | ✅ 4,231 | ✅ 493 | ✅ Bulbapedia 30 + StrategyWiki 8 + Fandom 3 | ✅ 1 |
| HeartGold / SoulSilver | 4 | ✅ | ✅ 508 | ✅ 12,430 | ✅ 986 | ✅ Bulbapedia 33 + StrategyWiki 109 + Fandom 7 | ✅ 5 |
| Black / White | 5 | ✅ | ✅ 667 | ✅ 5,382 | ✅ 1,298 | ✅ Bulbapedia 19 + StrategyWiki 51 + Fandom 2 | ✅ 1 |
| Black 2 / White 2 | 5 | ✅ | ✅ 673 | ✅ 7,700 | ✅ 1,298 | ✅ Bulbapedia 23 + StrategyWiki 31 | ✅ 6 |
| X / Y | 6 | ✅ | ✅ 784 | ✅ 2,940 | ✅ 1,442 | ✅ Bulbapedia 18 + StrategyWiki 40 + Fandom 2 | ✅ 4 |
| Omega Ruby / Alpha Sapphire | 6 | ✅ | ✅ 811 | ✅ 604 | ✅ 1,442 | ✅ Bulbapedia 28 + StrategyWiki 28 + Fandom 2 | ✅ 14 |
| Sun / Moon | 7 | ✅ | ✅ 944 | ✅ 1,781 | ✅ 604 | ✅ Bulbapedia 33 + StrategyWiki 14 + Fandom 1 | ✅ 12 |
| Ultra Sun / Ultra Moon | 7 | ✅ | ✅ 959 | ✅ 2,432 | ✅ 806 | ✅ Bulbapedia 36 + StrategyWiki 10 | ✅ 3 |
| Let's Go, Pikachu / Eevee | 7 | ✅ Gen 7 data | ✅ 188 | ✅ 1,386 | ✅ 306 | ✅ Bulbapedia 19 + StrategyWiki 3 | ✅ 5 |
| Sword / Shield | 8 | ✅ | ✅ 750 | ✅ 21,593 | ✅ 1,218 | ✅ Bulbapedia 27 + StrategyWiki 12 | ✅ 9 |
| ↳ Isle of Armor / Crown Tundra (DLC) | 8 | ✅ | ❌ | ✅ 25,487 | ❌ | ✅ Bulbapedia 9 + 8 | ✅ 3 (The Isle of Armor, The Crown Tundra, Expansion Pass); 268 listed things |
| Brilliant Diamond / Shining Pearl | 8 | ✅ Gen 8 data | ✅ 491 | ❌ | ❌ | ✅ Bulbapedia 31 + StrategyWiki 1 | ✅ 6 |
| Legends: Arceus | 8 | ✅ Gen 8 data | 🟡 247 | ❌ | ✅ 241 | ✅ Bulbapedia 18 + StrategyWiki 2 | ✅ 8 |
| Scarlet / Violet | 9 | ✅ | ✅ 867 | ❌ | 🟡 240 | ✅ Bulbapedia 18 + StrategyWiki 2 | ✅ 18 |
| ↳ Teal Mask / Indigo Disk (DLC) | 9 | ✅ | ❌ | ❌ | ❌ | 🟡 no walkthrough; the DLC pages tell the story and list what they add | ✅ 4 (The Teal Mask, The Indigo Disk, The Hidden Treasure of Area Zero, Mochi Mayhem); 415 listed things |
| **Legends: Z-A** | 9 | 🟡 new Megas, Mega Stones, abilities and move only (`gen9/future.json`) | ❌ | ❌ | ❌ | ✅ Bulbapedia 37 (story parts 1–29 + side missions) + StrategyWiki 60 + Fandom 8 | ✅ 12 |
| ↳ Mega Dimension (DLC) | 9 | 🟡 in `future.json` | ❌ | ❌ | ❌ | 🟡 no walkthrough; its DLC page and the Z-A pages tagged `dlc: mega-dimension` | ✅ 1 (Mega Dimension); 59 listed things |

How to read it:
- **Stats & moves** come from Showdown, which is organised by *generation*, not by game. Spin-offs like Let's Go and Legends: Arceus use their generation's numbers.
- **Learnsets, encounters and Pokédex text** come from PokeAPI. It has nothing yet for the newest games (0 rows for Legends: Z-A) and no wild encounters from Brilliant Diamond/Shining Pearl on.
- **Walkthroughs:** every main-series game now has a multi-part Bulbapedia walkthrough (8–37 pages each), and StrategyWiki and Fandom add a second or third one for most games. Only the Scarlet/Violet DLCs and Mega Dimension have no walkthrough of their own; their DLC pages tell the story.
- **Game, DLC and story pages** (added 2026-10-26): each game's own Bulbapedia category, so the game page with its plot (Scarlet/Violet's Victory Road, Path of Legends, Starfall Street and The Way Home; the Sword/Shield and Legends: Arceus epilogues), the DLC and story pages (The Teal Mask, The Indigo Disk, Mochi Mayhem, Expansion Pass, Daybreak, Delta Episode, Looker Episode, Episode RR) and its system pages. "Listed things" are the Pokémon, moves, abilities, items and characters a DLC page says it adds (`data/merged/structured/games/game_contents.csv`); the dossiers they name carry the DLC in their `dlc` tag. Bulbapedia has no page for X/Y's "Looker Events".
- **Characters:** 406 story-character dossiers (Professor Turo, Rose, the Legends casts) and 338 trainer-class pages, beside the 199 trainer dossiers.
- Each game is also covered on many wiki mechanics, item, NPC and location pages, which aren't counted here.
- **Out of scope:** Colosseum and XD: Gale of Darkness (dropped 2026-10-23). No merged document covers them.
- **Serebii.net** adds 15–120 reference pages per game for all 23 games in the table (gym and Elite Four teams, TM and item locations, trades, raids, Legends: Z-A's Mega Stones and wild Pokémon), not counted in the walkthrough column. See [data/README.md](#7-serebiinet-per-game-reference-pages).

## 2. PokeAPI: the game database

**What it is.** [PokeAPI](https://github.com/PokeAPI/pokeapi) is a community-maintained database of the main-series games, published as **187 CSV tables** (CSV = comma-separated values, i.e. spreadsheet rows). It's *normalised* like a relational database: each table holds one kind of thing, and tables point to each other by numeric ids. For example, `pokemon_stats.csv` doesn't say "Charizard", it says `pokemon_id 6`, and `pokemon.csv` says id 6 is `charizard`.

**Why we collected it.** It is the most complete record of **what is true in which game**: learnsets for each *version group* (a pair of games released together, such as Ruby/Sapphire), wild encounters per route, and Pokédex text for every game. It's the backbone of the planned DuckDB store and the ground truth for most benchmark questions in tiers T1 (fact lookup), T2 (multi-step filters) and T3 (version-specific questions).

### Example: one Pokémon across four tables

`pokemon.csv`: one row per Pokémon *form*. Mega Charizard X is a separate row (id 10034) with the same `species_id`:
```
id,identifier,species_id,height,weight,base_experience,order,is_default
6,charizard,6,17,905,240,7,1
10034,charizard-mega-x,6,17,1105,285,8,0
```
(Height is in decimetres and weight in hectograms, so 17 = 1.7 m and 905 = 90.5 kg.)

`pokemon_stats.csv`: base stats, one row per stat. `stat_id` 1–6 = HP, Attack, Defense, Sp. Atk, Sp. Def, Speed (from `stats.csv`). `effort` is the EV yield (the stat points you earn for defeating it):
```
pokemon_id,stat_id,base_stat,effort
6,1,78,0
6,2,84,0
6,3,78,0
6,4,109,3
6,5,85,0
6,6,100,0
```

`pokemon_moves.csv`: who learns what, **in which game**, and how. Raw row: Charizard (6) in Emerald (version group 6) learns Scratch (move 10) by level-up (method 1) at level 1:
```
pokemon_id,version_group_id,move_id,pokemon_move_method_id,level,order,mastery
6,6,10,1,1,1,
```
Joined with the lookup tables, Charizard's Emerald level-up moves read: Scratch 1, Growl 1, Ember 1, Smokescreen 1, Ember 7, Smokescreen 13, Rage 20, Scary Face 27, **Flamethrower 34**, Wing Attack 36, Slash 44, Dragon Rage 54, … This table has **638,321 rows**, so it can answer "does X learn Y in game Z?" exactly.

`encounters.csv`: what appears where. Emerald, Hoenn Route 101, walking in the grass:
```
pokemon      method  rarity  levels
wurmple      walk    20%     2–2
poochyena    walk    20%     2–2
wurmple      walk    10%     3–3
…
```

`pokemon_species_flavor_text.csv`: the Pokédex entry from every game (here English). The `\x0c` is a page break in the original Game Boy text box, and Phase 2 will clean it:
```
red    "Spits fire that\nis hot enough to\nmelt boulders.\x0cKnown to cause\nforest fires\nunintentionally."
shield "Its wings can carry this Pokémon close to an\naltitude of 4,600 feet. It blows out fire at very\nhigh temperatures."
```

### Example: history built into the tables

The domain's hardest problem is that **facts change between generations**. PokeAPI records the changes explicitly:

| Table | Row | Meaning |
|---|---|---|
| `pokemon_types_past.csv` | `pokemon_id 35, generation_id 5, type_id 1` | Clefairy was **Normal** type up to Gen 5 (it's Fairy now) |
| `type_efficacy_past.csv` | `ghost → steel, factor 50, generation 5` | Steel **resisted** Ghost (½ damage) up to Gen 5; today it's 100 (neutral) |
| `move_changelog.csv` | `move 58 (Ice Beam), changed in version group 15 (X/Y), power 95` | Ice Beam had **95** power before X/Y; it's 90 now |

Note: a `*_past` or `changelog` row gives the **old** value, up to the listed generation. Phase 2's tables will use this to store one row per generation.

**Things to know**
- 1,025 species and 1,351 forms; 32 version groups from Red/Blue to Legends: Z-A.
- 32 `conquest_*` tables belong to the spin-off *Pokémon Conquest*. We'll ignore them.
- Every name is an `identifier` like `charizard-mega-x`. Display names are in the `*_names.csv` tables, one per language (`language_id` 9 = English).

---

## 3. Showdown: battle-accurate data per generation

**What it is.** [Pokémon Showdown](https://pokemonshowdown.com) is the online battle simulator most competitive players use. Its data library ([`@pkmn/dex`](https://www.npmjs.com/package/@pkmn/dex) and `@pkmn/data`, v0.10.11) stores every species, move, item and ability **as it behaved in each generation**. A small Node script exported it to one folder per generation: `gen1/` … `gen9/`, each with `species.json`, `moves.json`, `items.json`, `abilities.json`, `natures.json`, `typechart.json` and `learnsets.json`, plus a shared `aliases.json`.

**Why we collected it.** PokeAPI tells you what's *in a game*; Showdown tells you **how it works in battle in a generation**, and it is already filtered to what exists there. Gen 1 has 151 species; Gen 9 has 876, because Scarlet/Violet left some out. It also carries **competitive tiers** and an **alias table**. It feeds Phase 2's per-generation tables, the damage calculator (`@smogon/calc` uses the same data), and the team-legality checks in tier T6.

### Example: the same Pokémon in two generations

`gen9/species.json` (trimmed):
```json
{"name": "Charizard", "num": 6, "types": ["Fire", "Flying"],
 "baseStats": {"hp": 78, "atk": 84, "def": 78, "spa": 109, "spd": 85, "spe": 100},
 "abilities": {"0": "Blaze", "H": "Solar Power"}, "weightkg": 90.5,
 "prevo": "Charmeleon", "evoLevel": 36,
 "tier": "ZU", "doublesTier": "(DUU)", "natDexTier": "RU"}
```
`gen1/species.json`: Charizard's Special Attack is **85**, because Gen 1 had a single "Special" stat. It's also in a different tier (NU):
```json
{"baseStats": {"hp": 78, "atk": 84, "def": 78, "spa": 85, "spd": 85, "spe": 100},
 "types": ["Fire", "Flying"], "tier": "NU"}
```
`"H"` is the *hidden ability* (a rarer, alternative ability). `tier` is Smogon's competitive tier: OU ("OverUsed") is the main tier, and UU, RU, NU, PU and ZU are progressively lower ones, for less-used Pokémon.

### Example: a move, an item, an ability

```json
{"name": "Ice Beam", "type": "Ice", "category": "Special", "basePower": 90, "accuracy": 100,
 "pp": 10, "priority": 0, "secondary": {"chance": 10, "status": "frz"},
 "shortDesc": "10% chance to freeze the target."}
```
In `gen5/moves.json` the same move has `"basePower": 95`, which matches PokeAPI's changelog. Two independent sources agreeing is exactly the cross-check we want.

```json
{"name": "Choice Specs", "gen": 4, "isChoice": true,
 "shortDesc": "Holder's Sp. Atk is 1.5x, but it can only select the first move it executes."}
{"name": "Levitate",
 "shortDesc": "This Pokemon is immune to Ground; Gravity/Ingrain/Smack Down/Iron Ball nullify it."}
```

### Example: the type chart

`gen9/typechart.json` lists, for each **defending** type, the damage it takes from each attacking type. Codes: `0` = neutral, `1` = super effective (2×), `2` = resisted (½×), `3` = immune (0×).
```json
"Steel": {"Bug": 2, "Dark": 0, "Dragon": 2, "Fairy": 2, "Fighting": 1, "Fire": 1, "Ghost": 0,
          "Ground": 1, "Poison": 3, "Psychic": 2, "Rock": 2, "Water": 0, …}
```
In `gen5/typechart.json`, `Steel.Ghost` and `Steel.Dark` are `2` (resisted). That's the Gen 6 change again, the same fact PokeAPI's `type_efficacy_past` records.

### Example: learnsets and aliases

`gen9/learnsets.json`: each move maps to a list of codes, written as *generation + method (+ level)*. `9M` = TM in Gen 9, `9L0` = learned on evolution in Gen 9, `8V` = transfer from *Let's Go*, `6S1` = event distribution number 1 in Gen 6:
```json
"charizard": {
  "airslash":  ["9M", "9L0", "8M", "8L0", "8V", "7L1", "6L1", "6S1", "6S2", "5L1", "4L1"],
  "aircutter": ["9M", "4T"],
  …129 moves }
```

`aliases.json` (2,544 entries) maps the nicknames players actually type to official names. It seeds the alias table the plan calls "a small job with a large payoff":
```json
{"landot": "Landorus-Therian", "lando": "Landorus", "pult": "Dragapult", "tusk": "Great Tusk",
 "specs": "Choice Specs", "cb": "Choice Band", "eq": "Earthquake"}
```

**Things to know**
- Some form entries (e.g. regional forms) have no learnset of their own (818 learnsets for 876 Gen 9 species); they inherit from the base species.
- Learnset files for older generations also include later-generation codes (Gen 1's file lists Gen 2 tutor codes, because Gen 1 and 2 games can trade). Phase 2 must filter by code, not by file.
- `gen9/future.json` (2026-10-21 snapshot on) holds what Showdown marks *Future*: the **Legends: Z-A / Mega Dimension** content (49 new Megas such as Mega Clefable, 45 Mega Stones, 6 abilities such as *Dragonize*, and the move *Nihil Light*). It's kept out of `species.json` so that file stays Scarlet/Violet-legal. Example: `{"name": "Raichu-Mega-X", "baseStats": {"hp": 60, "atk": 135, "def": 95, "spa": 90, "spd": 95, "spe": 110}, "abilities": {"0": "Electric Surge"}}`.
- `natures.json` holds the 25 natures; each raises one stat 10% and lowers another (`"Adamant": plus atk, minus spa`).

---

## 4. Smogon: how the game is actually played

**What it is.** [Smogon](https://www.smogon.com) is the largest competitive Pokémon community. Its data comes from the [`pkmn/smogon`](https://github.com/pkmn/smogon) repo (the same files served at data.pkmn.cc), as four kinds of JSON, each with one file per generation (`gen9.json`) and per format (`gen9ou.json`):

| Folder | What | Licence |
|---|---|---|
| `analyses/` | Written strategy guides per Pokémon: overview, sets, how to use it | © Smogon, research only |
| `sets/` | Recommended builds: moves, item, nature, EVs, Tera type | © Smogon, research only |
| `stats/` | Ladder usage for the latest month: who's used, with what, alongside whom | Public domain |
| `teams/` | Complete sample teams | © Smogon, research only |

**Why we collected it.** Tiers T4 (damage calculation) and T6 (open-ended strategy) need to know **what's good, not just what's possible**. A Pokémon can learn 129 moves; Smogon says which 4 people actually run. Usage stats are the closest thing to ground truth for "is this viable?", and the analyses give the model expert reasoning to retrieve.

### Example: a recommended set (`sets/gen9ou.json`)

A nested list means "pick one of these". *EVs* are the 510 training points spread across stats (252 max per stat):
```json
"Great Tusk": {
  "Offensive Utility": {
    "moves": ["Headlong Rush", "Ice Spinner", "Rapid Spin", ["Close Combat", "Stealth Rock", "Knock Off"]],
    "item": ["Heavy-Duty Boots", "Rocky Helmet", "Booster Energy"],
    "nature": "Jolly",
    "evs": {"atk": 252, "def": 4, "spe": 252},
    "teratypes": ["Steel", "Fighting", "Ice"] },
  "Defensive": { … }, "Bulk Up": { … }, "Choice Scarf": { … } }
```

### Example: an analysis (`analyses/gen9ou.json`, excerpt)

Each Pokémon has `sets` (description text per set) and `credits`. The text is HTML:
```json
"Great Tusk": { "sets": { "Offensive Utility": { "description":
  "<p>Behold, OU's premier entry hazard remover; leveraging its excellent stats, typing,
   and movepool, Great Tusk offers strong role compression. Ice Spinner complements
   Headlong Rush, allowing Great Tusk to greatly threaten the likes of Landorus-T, …</p>" } } }
```
Notice "Landorus-T" in the text: the alias table is what lets a tool resolve it to `Landorus-Therian`.

### Example: usage statistics (`stats/gen9ou.json`)

Built from **574,541 ladder battles**. For Great Tusk (trimmed to the top entries of each list):
```json
"Great Tusk": {
  "usage":     {"raw": 0.2795, "real": 0.277, "weighted": 0.3315},
  "count": 339306,
  "items":     {"Rocky Helmet": 0.2598, "Heavy-Duty Boots": 0.2509, "Booster Energy": 0.227},
  "moves":     {"Rapid Spin": 0.9124, "Headlong Rush": 0.8786, "Ice Spinner": 0.7691},
  "teraTypes": {"Steel": 0.2905, "Fighting": 0.1116},
  "spreads":   {"Jolly:0/252/4/0/0/252": 0.2034},
  "teammates": {"Gholdengo": 0.3186, "Kingambit": 0.2995, "Dragonite": 0.215},
  "counters":  {"Iron Valiant": [907.42, 0.314, 0.45], "Cresselia": [676.798, 0.155, 0.614]} }
```
How to read it: about 33% of teams (weighted toward higher-rated players) bring Great Tusk, and 91% of those run Rapid Spin. `counters` lists Pokémon that beat it, with a score and the share of meetings where Great Tusk was knocked out or forced to switch. The top 5 in Gen 9 OU are Great Tusk 33%, Kingambit 31%, Gholdengo 26%, Ogerpon-Wellspring 20% and Zamazenta 20%. The file also has `metagame.tags`, the share of team styles (`weatherless` 0.88, `stall` 0.62, …).

### Example: a sample team (`teams/gen9ou.json`, first member)

```json
{"name": "Dark ‘n darker", "data": [
  {"species": "Darkrai", "item": "Expert Belt", "ability": "Bad Dreams", "teraType": "Poison",
   "nature": "Timid", "evs": {"spa": 252, "spd": 4, "spe": 252}, "ivs": {"atk": 0},
   "moves": ["Dark Pulse", "Focus Blast", "Ice Beam", "Sludge Bomb"]}, … 5 more ] }
```
This is the same shape Showdown imports, so tier T6 answers can be checked by Showdown's team validator, and later used in actual simulated battles.

**Things to know**
- Usage stats are **the latest month only**. The plan's `get_usage(format, month)` tool will need history, which would be a separate download from smogon.com/stats.
- `formats/` maps every format id (`gen9ou`, `1v1`, `2v2doubles`, …) to its metadata. There are also files for *Pokémon Champions* (`championsou.json`, …), a newer game.

---

## 5. The wikis: Bulbapedia, Fandom, StrategyWiki

All three are MediaWiki sites (the software behind Wikipedia), downloaded the same way, into the same format: **one `pages.jsonl` file, one JSON object per line, one line per page**.

**Why three wikis?** Each covers something the others don't, and overlap is useful: if two wikis agree, we trust the text more.

| Wiki | Pages | Strength | Main gap |
|---|---|---|---|
| **Bulbapedia** | 5,615 | The most thorough: full walkthroughs for all three first-pass games, deep mechanics and item pages | Licence NC-SA: research use only |
| **Fandom** | 3,005 | Species prose (biology, behaviour), many location pages, freer licence | Shorter, sometimes stubs; walkthrough only for Red/Blue |
| **StrategyWiki** | 172 | Route-by-route walkthroughs for Red/Blue and Ruby/Sapphire/Emerald | Almost nothing for Scarlet/Violet |

### The record format (same for all three)

```json
{"source": "bulbapedia",
 "pageid": 22302,
 "title": "Choice Specs",
 "url": "https://bulbapedia.bulbagarden.net/wiki/Choice_Specs",
 "revid": 4647077,                       ← the exact version of the page we got
 "timestamp": "2026-10-13T17:05:46Z",    ← when that version was saved
 "groups": ["item"],                     ← what kind of page (from our config)
 "games": [], "gens": [],                ← which game(s)/gen(s) it's about, when known
 "seeds": ["category:Items"],            ← which config rule found it
 "categories": ["Choice items", "Held items", "In-battle effect items", …],
 "licence": "CC BY-NC-SA 2.5 - research use only, don't redistribute raw text",
 "wikitext": "…the page source, see below…"}
```

The page body is **wikitext**, the wiki's own markup: `==Heading==` for sections, `[[Link]]` for links, `{{Template|…}}` for boxes and tables. We keep the markup on purpose: section headings are where Phase 2 splits pages into chunks, and the templates carry structure (an infobox says "introduced in Gen IV") that plain text would lose.

### Bulbapedia example: Scarlet/Violet walkthrough, Part 1

`games: ["scarlet-violet"]`, `gens: [9]`, 19,628 characters:
```
==Prologue==
[[File:SV player selection.png|thumb|Choosing a character]]

The player is immediately given a choice of several languages—English, Spanish, French,
German, Italian, Japanese, Korean, and Simplified and Traditional Chinese—in which to play.
After that, they are prompted to choose a look for their character …

Next, a closeup shot of paperwork on a desk shows an Enrollment Application for
[[Naranja Academy]]{{sup/9|S}}/[[Uva Academy]]{{sup/9|V}}, …
```
`{{sup/9|S}}` marks "Scarlet only", so even inside one walkthrough the text distinguishes versions. This is the **only Scarlet/Violet walkthrough** in the dataset.

Bulbapedia by group: 2,220 location pages, 2,173 item pages, 889 mechanics pages, 326 ability pages and 51 walkthrough pages (Red/Blue 18, Emerald 22, Scarlet/Violet 11 after deduplication).

### Fandom example: a species page (Charizard, 22,396 characters)

```
==Biology==
===Physiology===
[[File:Charizard TW concept art.png|thumb|right|200px|Concept art of Charizard …]]
Charizard is a large, draconic Pokémon that differs greatly from its pre-evolved forms.
The red skin coloration of [[Charmeleon]] is no longer apparent, as Charizard appears to
have reverted to the orange/yellow coloration of [[Charmander]]. …
```
This is the kind of descriptive text no table has. But look at its categories: `"Dragon-type Pokémon"` (because of Mega Charizard X). That's why **types and stats must come from PokeAPI/Showdown, not from wiki categories**.

Short pages exist too. `Mesagoza` (a Scarlet/Violet city) is a 357-character stub:
```
'''Mesagoza''' is a location in ''[[Pokémon Scarlet and Pokémon Violet]]''. It is where the
[[Naranja and Uva Academies|player's school]] is located.
{{stub}}
```
Phase 2 should skip pages that are mostly a `{{stub}}` template.

Fandom by group: 1,272 locations, 1,041 species, 351 items, 251 mechanics, 59 abilities, 50 moves, 5 walkthrough pages.

### StrategyWiki example: Ruby and Sapphire / Route 118

`games: ["ruby-sapphire"]`, 4,780 characters, organised the way a player moves through the game:
```
Route 118 is quite a large route, featuring two areas of land separated by a small river.
… After beating the 5th Gym (Norman in [[../Petalburg City/]]) and acquiring HM03
{{s|Moves|Surf}}, the storyline is continued by Surfing across the water …

==West Shore==
{{PokeItem|Heart Scale}} in a rock on the beach (Hidden)
===Trainers===
{{Pokemon/Trainer row|RS|Aroma Lady|Rose|560|rematch=1}}
{{Pokemon/Trainer mon|RS|285|16}}
```
The trainer templates are small data tables: Aroma Lady Rose has Pokémon #285 (Shroomish) at level 16, worth 560 prize money. The images it references are Emerald screenshots (`Pokemon EME Route 118`). That's why 4 Ruby/Sapphire pages also carry an `emerald` tag: they were reached from both games' walkthrough seeds.

StrategyWiki by game: Ruby/Sapphire 105, Red/Blue 53, Emerald 16, Scarlet/Violet 2.

**Things to know about all three wikis**
- **Tags come from how a page was found, not from reading it.** A page with `games: []` (most item and mechanics pages) applies to many games, and its text says which.
- **Some off-topic pages got in:** Bulbapedia's mechanics category includes glitch-Pokémon pages, and its locations include some Super Smash Bros. stages (*Spear Pillar (stage)*). The filter is deliberately loose, logs everything it drops to `excluded.json`, and the remaining cleanup happens in Phase 2.
- **Never redistribute raw Bulbapedia text** (NC-SA licence). Code, manifests and questions we write ourselves can be published.

---

## 6. One question, six sources

How the sources work together on a single subject, Charizard:

| Question | Source | Answer in the data |
|---|---|---|
| Base Special Attack in Gen 9? In Gen 1? | Showdown `gen9/` vs `gen1/species.json` | 109; 85 (the single Special stat) |
| Does it learn Flamethrower by level-up in Emerald, and when? | PokeAPI `pokemon_moves.csv` | Yes, level 34 |
| What does the Pokédex say in Red? | PokeAPI flavour text | "Spits fire that is hot enough to melt boulders…" |
| What does it look like, and how does it behave? | Fandom species page | Biology → Physiology section |
| Where do I get Charmander in Red/Blue? | StrategyWiki / Bulbapedia walkthroughs | `Pokémon Red and Blue/Pallet Town` (the starter choice) |
| Is it any good competitively? | Showdown tiers + Smogon | ZU in Gen 9 singles, RU in National Dex |

That table is the project in miniature: **tools answer the first two rows exactly, retrieval answers the middle rows, and competitive data answers the last**. The benchmark (Phase 3) will have questions of every kind, so we can measure which approach the model needs for each.

---

## 7. Serebii.net: per-game reference pages

**What it is.** [Serebii](https://www.serebii.net) is a long-running fan site with a hub folder per game (`serebii.net/platinum/`, `serebii.net/legendsz-a/`, …). Each hub links to 15–120 self-contained reference pages for that game: gym leaders and Elite Four teams, TM and item locations, in-game trades, legendary requirements, useful NPCs, raids, and the game's own mechanics.

**Why we collected it.** Two things no other source does as well:
- **One page answers one player question** ("Where is the Move Reminder in Platinum?", "Which Mega Stones are in Legends: Z-A and where?"). Bulbapedia has most of these facts, but spread across many pages.
- **The newest games.** Serebii covers new releases within days. Legends: Z-A has 57 pages here (wild Pokémon, TMs, Mega Stones, updated stats, Mega Dimension), while PokeAPI still has 0 rows for it.

**How it was collected** (`pokesage/ingest/serebii.py`, snapshot 2026-10-22). There's no API, so a small polite crawler fetches each of 25 game hubs plus every page it links to *inside its own folder*, one level deep, at 1 request every 2 seconds (about an hour). Its site-wide Pokédex is not crawled, because PokeAPI and Showdown already cover it.

| | |
|---|---|
| Pages | 1,421 from 25 games (Red/Blue to Legends: Z-A, plus Colosseum, XD and Champions) |
| Largest hubs | Scarlet/Violet 121, Sword/Shield 118, Black/White 88, X/Y 88, Sun/Moon 86 |
| Skipped | 30 media pages (`pics`, `videos`), listed with the reason in `excluded.json` |
| Missing | 1 (`/sunmoon/trials.shtml` returns 404) |
| Size | 152 MB |

**What a record looks like** (`raw/serebii/<snapshot>/pages.jsonl`; `html` holds the whole page):
```json
{"source": "serebii", "url": "https://www.serebii.net/legendsz-a/megastones.shtml",
 "path": "/legendsz-a/megastones.shtml", "title": "Pokémon Legends: Z-A - Mega Stones",
 "groups": ["reference"], "games": ["legends-za"], "gens": [9], "seeds": ["hub:/legendsz-a/"],
 "sha256": "399d1389bd38…", "html": "<!DOCTYPE html>…"}
```
Each hub's own index page has `groups: ["game_overview"]`. Serebii has no revision ids and sends no `Last-Modified` header, so `sha256` (a fingerprint of the HTML) plus the snapshot date stand in for a version.

Text from that page, once the HTML is stripped (verbatim; the table columns are item, description, where to get it):
```
… Clefablite One of a variety of mysterious Mega Stones. A Clefable holding this stone will be able to
Mega Evolve during battle. Shop Quasartico Inc. Crabominite One of a variety of mysterious Mega Stones. …
```

**Things to know**
- **Raw HTML includes about 10,000 characters of site navigation per page.** Phase 2 has to extract the main content tables before chunking.
- **Mixed text encoding on 42 pages (3%).** The server says ISO-8859-1 (Latin-1), and most of each page is, but some pages contain pasted UTF-8, which shows up as `PokÃ©mon`. The raw data keeps exactly what the server sent; Phase 2 should re-decode only the byte runs that are valid UTF-8.
- **When sources disagree,** PokeAPI/Showdown win on numbers, then Bulbapedia, then Serebii. Record the conflict, because conflicts make good version-specific eval questions.

---

## 8. Re-creating this data

```bash
.venv/bin/python -m pokesage.ingest --snapshot 2026-10-20
```
That re-checks this snapshot (complete snapshots are skipped). To get byte-identical git sources on a fresh machine, set each `ref` in `configs/ingest.yaml` to the `upstream.commit` in its manifest. To look at random records yourself:
```bash
.venv/bin/python -m pokesage.ingest.spotcheck bulbapedia -n 5 --seed 0
```
