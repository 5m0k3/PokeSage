# Entity dossiers ("one-pagers")

One dense Markdown document per **Pokémon, trainer, move, ability, item and location**, built from the raw snapshots. They live in `data/merged/unstructured/dossiers/<kind>/<name>.md` (inside the merged corpus, see [merging.md](merging.md)), with `index.jsonl` (one row per dossier) and `manifest.json` (input snapshot versions and file hashes).

```bash
.venv/bin/python -m pokesage.kb.dossiers                # build all kinds (~20 s, no network)
.venv/bin/python -m pokesage.kb.dossiers pokemon trainer
```

## Why

The facts about one Pokémon are spread across 15+ PokeAPI tables, nine Showdown generation folders, Smogon JSON and a 100 KB wiki page. A retriever (Phase 5) or a fine-tuning data builder (Phase 6) works far better on **one self-contained document per entity**. Copying the facts into one place per entity on purpose is called *entity-centric denormalisation*.

The raw snapshots are never modified: dossiers are derived data, rebuilt from scratch on every run.

## What goes into each kind

| Kind | Count | Avg. size | Bulbapedia sections kept | Added from structured data |
|---|---|---|---|---|
| Pokémon | 1,025 (all) | ~2,280 tokens (median 1,950) | lead, Biology (incl. forms), Game data → game locations, held items, base stats (every form), **type effectiveness** (Gen IX, with a note on earlier gens), form data, evolution data; Trivia | Infobox: **gender ratio, catch rate, height, weight per form**; PokeAPI: **the evolution family, every method per game**; Showdown: types, abilities, tiers, **base stats and types per generation**; Smogon: full analysis for the main format + one-line builds for every format (937 Pokémon); PokeAPI: **Pokédex entries** from every game, identical texts grouped (all 1,025) |
| Trainer | 199 | ~2,550 tokens | lead, **Profile** (from the side table: age, gender, height, eye/hair colour, hometown, region, relatives, trainer class, generation, games, member of, rank, leader of, badge, specialty), *In the core series games* (role per game, **every team**), Trivia | — |
| Character (added 2026-10-26) | 406 | ~1,090 tokens | Story characters who don't battle, or whose page isn't in a trainer category (Professor Turo, Rose, Briar, the Legends: Arceus and Z-A casts, "Ogerpon (game)"): lead, **Profile** (the same side table as trainers), *In the core series games* or *In the games* / *History*, Trivia. Kept only for characters of a core game ("Scarlet and Violet characters" etc.); skipped: anime, manga and spin-off characters, titles with a qualifier ("Acerola (Masters)"), and pages that are already a trainer, item, location or Pokémon dossier | — |
| Move | 954 | ~920 tokens | lead, Effect (per-generation rules), Description, Trivia; from the side table: **Battle properties**, **Range** (2×3 position grid), **Availability** (TMs, HMs, tutors per game); **Variations of the move** at the bottom (482 moves) | Showdown: type, category, power, accuracy, PP, priority, **changes by generation** (881 moves) |
| Ability | 314 | ~470 tokens | lead, Description, Effect, Trivia | Showdown battle description (304) |
| Location | 1,434 (in-scope places only: [processing.md](processing.md#which-location-pages-are-kept-pokesagekblocationspy)) | ~2,080 tokens | every H2 except other media, names, galleries, music, navigation, Origin and spin-off sections; **Profile** from the side table (region, generation, terrain, Town Map text, slogan, Gym, neighbouring places); wild Pokémon, trainers, items and shops as tables, expanded from Bulbapedia's own templates ([processing.md](processing.md#the-template-expander-why-and-what-it-does)) | — (PokeAPI encounters join in the merge step) |
| Item | 1,734 | ~500 tokens | lead, *In the core series games* (price, effect, description, acquisition; not event *Distribution* / *As a held item* lists), Trivia; **Fling power** (669) and **Fling effect** (33 berries) from the side table | Showdown battle description (529 battle items) |

**Dropped everywhere:** In animation, In the manga, In the TCG, spin-off games, merchandise, galleries and sprites, quotes, other languages, references. **Dropped from Pokémon pages:** Learnset (about 8,000 tokens of tables per Pokémon; it belongs to the SQL tools in Phase 2), Pokédex entries (PokeAPI has them cleanly), side-game data, NPC appearances, event distributions (*In events*), origin, name origin, concept and development, merchandise.

**Dropped from trainer pages:** *Fame Checker* (FireRed/LeafGreen rumour lists) and *Trainer's Eyes / Match Call* (PokéNav call transcripts), which are game-UI flavour, not facts, plus everything outside the core games (spin-offs, animation, manga, TCG, quotes, gallery).

**Trainer profile.** The side table is spread over several templates: `Character Infobox` (personal details), `/Game` (games, class), one `/Team` per role, or the older `CharInfobox`. They're merged into a *Profile* list right under the intro. A trainer with several roles keeps each rank with its team (*Rank: Boss (Team Rocket); Gym Leader (Indigo League)*). Entries the page tags as manga or anime (*Celestic Town (Pokémon Adventures)*, *(PTS)*, episode codes) are left out, while game qualifiers stay (*Champion (GSC) (HGSS)*). A page whose hatnote opens an unclosed `''` hides its infobox inside an italic tag, so the infobox is searched recursively.

**Removed everywhere: site navigation.** Sentences such as *(For specifics on this Pokémon's Evolution in the games, refer to Game data→Evolution data.)* point to another part of the same web page, which means nothing once a dossier is split into chunks. Any parenthetical with a link to the page's own sections (`[[#Section|…]]` or `[[<this page>#Section|…]]`) is removed, plus *(see …)*, *(refer to …)*, *See also* and *For more information* lines. Prose that merely uses the words ("people refer to it as …") is kept.

## Formula dossiers (added 2026-11-11)

`dossiers/formula/` holds 11 dossiers, one per area, built by `pokesage/kb/formulas.py` as the last kind of `python -m pokesage.kb.dossiers` (they read the move, item, location and character dossiers). Unlike the other kinds, a formula dossier isn't one wiki page: each **distils** formulas from several pages into one fixed layout, so retrieval can cut it at headings and get one formula per chunk.

| Dossier | Covers | ~tokens |
|---|---|---|
| `damage` | damage per generation (I–IV, V+, Legends: Arceus, Z-A, Let's Go) with every modifier, STAB, weather and terrain | 11,000 |
| `critical-hit` | crit chance per stage and generation, crit damage | 1,100 |
| `stats` | stat formula Gen I–II and III+, nature, Let's Go AVs, Legends: Arceus effort levels, Champions stat points | 3,500 |
| `stat-stages-and-accuracy` | stage multipliers, accuracy check, OHKO accuracy, Protect success | 4,000 |
| `turn-order` | priority, paralysis Speed, Trick Room, Z-A cooldown | 1,800 |
| `move-power` | weight-based power, ~30 variable-power moves, Hidden Power, Z-Move and Max Move power | 7,100 |
| `fixed-and-residual-damage` | fixed-damage moves, poison, burn, sandstorm, hail, Stealth Rock, Leech Seed, confusion | 4,300 |
| `catching` | catch rate and shake checks per generation, critical capture, ball modifiers | 7,800 |
| `experience-and-training` | experience gain and growth groups, EVs and stat experience, CP, friendship | 2,800 |
| `wild-encounters-and-rng` | Shiny odds and chains, personality value, escape and flee, obedience, encounter trees, fishing, size and weight, prize money | 10,700 |
| `minigames-and-glitches` | sheen, smoothness, Pokéwalker, Underground spheres, Cram-o-matic, markets and auctions, glitch formulas | 3,800 |

**Layout:**
- front matter (`kind: formula`, `computes`, `tools`, `sources`)
- `## At a glance`, one line per formula: what it computes, versions, tool
- `## <Formula>`, then `### <Version>` for each generation, game or source, with the source's own sub-headings kept underneath
- `## Related pages`

Inside a version block:
- the formula in a `latex` block;
- a **Variables** table built from the source's `- *X* is …` bullets;
- the source's tables (over 40 rows, a pointer to the source page instead);
- `Source:` with a link.

**Reorganised, never reworded.** Only formula lines, their variable lists, tables, and (for residual damage) sentences that state a number are copied, word for word. Everything else stays on the source page.

**Source pages stay in the corpus.** The merge skips formula dossiers when it drops pages "already in a dossier". An entity dossier contains its whole page; a formula dossier only quotes parts of many pages.

**Tagged for RAG only.** Formula dossiers get `use: rag` (`unstructured.use_of`) and are always split at headings (`rag_as: chunks`), even where Variables tables dominate.

**Coverage:** 103 of the 104 formula lines in the corpus appear in a formula dossier. The one left out is a Pokémon GO formula, out of scope.

## How it works

1. **Pick sections by heading** (`pokesage/kb/wikitext.py: select_sections`). Bulbapedia's pages follow community templates, so heading names are predictable. A heading of level N runs until the next heading of level ≤ N; kept H2 sections are taken whole, minus dropped subsections at any depth.
2. **Render wikitext to Markdown** (`render`, using `mwparserfromhell` to parse it into a tree). Wikitext is mostly *templates* (`{{p|Charmeleon}}`, `{{Availability/Entry1|v=Red|area=…}}`); deleting them deletes the facts. So inline templates become their display text, the templates that carry core facts get their own renderer, and infoboxes and styling are dropped:

   | Template | Holds | Rendered as |
   |---|---|---|
   | `Availability/Entry…` | where to catch, per game | `- Red, Blue: Evolve Charmeleon` |
   | `Party` + `Pokémon` | trainer teams | `**Champion Cynthia** at Pokémon League (DP)` + one line per Pokémon |
   | `lop/facility`, `lop/facility8` | Battle Tower / Frontier sets | `- Lucario · Ability · Item · Moves` |
   | `Evobox-N` | evolution chain | `Charmander → (Level 16) → Charmeleon → …` |
   | `Stats`, `BaseStats`, `Base Stats`, `Base stats`, `BaseStats with RBY`, `Stats/PE` | base stats (one template, six spellings) | `Base stats: HP 75 · Atk 110 · …` |
   | `TypeEffectiveness` | damage taken per type (Gen IX) | `- Takes 4× from: Ice` … `- Takes 0× (immune) from: Ground` |
   | `Compare`, `Availability/NA` | form comparisons; "not available in Gen N" | one line each |
   | `HeldItems/…`, `HeldItems`, `ItemPrice`, `movedescentry` | held items, prices, in-game text | one line each |
   | `LegendsMove`, `LegendsZAMove`, `BerryGrowth`, `BerryIngredient/…` | Legends: Arceus / Z-A move data, berry growth and cooking | labelled `key: value` list |
   | bare table rows (`\|-`, `\| cell`) | acquisition tables | `- DPPt · Celestic Town` |

3. **Join structured data by id, not by name.** Pokémon are matched to Showdown by **National Dex number** (read from the infobox), because names differ across sources (`Nidoran♀` vs `Nidoran-F`). Moves, abilities and items use Showdown ids (`Ice Beam` → `icebeam`).
4. **Aliases** (`pokesage/kb/aliases.py`), Pokémon only: what players type for it, for matching names in questions and when sources are merged.
   - **Sources:** Showdown's alias table (`ttar`, `lando-t`, `p2`), Showdown's form names (`Charizard-Mega-X`) and spelling variants of the official name (`Flabebe`, `Farfetchd`, `Mr Mime`, `Nidoran F`). They are joined by National Dex number, so form aliases land on the species' dossier.
   - **Japanese romaji dropped:** about half of Showdown's 1,853 Pokémon aliases are Japanese names (`bangirasu`, `rizaado`). An alias is dropped when it spells a PokeAPI Japanese name, transliterated the way Showdown writes it: long vowels doubled, ッ doubling the next consonant, small vowels read both ways. The result is 842 kept and 1,011 dropped. A handful of compound or irregular spellings remain (`gekkougasatoshi`, `chiraamy`, `shiruvuadi`).
   - **Output:** an `aliases:` list in the front matter and `index.jsonl`, and an **Also known as** line under Forms, grouped by form.
5. **Scope cleanup at write time** (`pokesage/process/scope.py`, shared with every processor): English only, and nothing about Colosseum/XD. See `docs/processing.md`.
6. **Write** each dossier with front matter listing every source and its version.

## Evolution charts, form diagrams and tables

Bulbapedia draws evolutions and forms as **pictures**: `Evobox` templates (950 pages), branch and family-specific charts (73), `Evobox/Formes` form diagrams (151), and hand-built tables (59 pages: Eevee, Alcremie, Necrozma, Rotom, Unown, Vivillon, …). Eevee's chart is a grid where each column is one branch (method above, Pokémon below) decorated with item icons and `↓` arrows; another is a CSS grid of arrows around the sprite. Read as text, these become blobs, and the column that links "Water Stone" to "Vaporeon" is lost. The fix keeps every fact and drops only the drawing:

1. **Evolution charts are replaced by data.** Every `Evobox…` template (and any table containing one) becomes a marker, and the dossier builder puts in the family from **PokeAPI's `pokemon_evolution.csv`** (`pokesage/kb/evolution.py`). PokeAPI has one row per method per game, so alternatives the charts show are kept, for example Eevee → Leafeon *near the special rock in Eterna Forest [Diamond/Pearl] … use a Leaf Stone [Sword/Shield]*, Gallade's *(male only)*, Milotic's beauty and Prism Scale methods, Toxtricity's nature lists (decoded from a bitmask, checked against the known Amped natures), Alcremie's 63 sweet × spin × time combinations, Urshifu's towers and scrolls, and regional forms (*Pikachu → Alolan Raichu: use a Thunder Stone in Alola*). The family always goes under Game data's evolution heading. **No-data-lost check:** every Pokémon named in a removed chart must appear in the generated family; mismatches are logged and stored in the manifest (`evolution_names_missing`, currently none).
2. **Bulbapedia's evolution prose is kept** (it explains per-game nuances such as "220 friendship before Generation VIII").
3. **Tables become Markdown tables**, so a matrix keeps its rows *and* columns (Eevee's per-game eligibility table, Urshifu's form-specific moves). `rowspan`/`colspan` are expanded (a spanned cell repeats its value), and cells written before a table's first `|-` (an implicit first row the parser leaves outside any row) are kept. Missing those had been dropping the first row of every such table.
4. **Layout tables** (a form line per cell, nested diagrams) are written row by row instead: short labels join into one line (*Necrozma ↔ With Solgaleo, Dusk Mane Necrozma ↔ Ultra Necrozma*), and full form lines stay one per line.
5. **Image grids** (Alcremie, Minior), where every body cell was a sprite, collapse into their labels (*Vanilla Cream; Ruby Cream; …* and *Strawberry Sweet; Berry Sweet; …*).
6. **Drawing leftovers are removed:** arrow-only lines, item icons, menu sprites, colour codes picked as text (`{{mcolor|Wicked Blow|{{dark color dark}}}}` had been printing nothing, `{{a|Shields Down|000}}` printed "000"), and raw unclosed templates.

## Move side tables and variations

A move's side table is one template call with flags (`touches=yes`, `target=anyadjacent`, `tm1=yes|tm#1=13`, …); Bulbapedia's **template** turns them into what readers see. Rather than retype its rules (a typo would silently flip a box), the build reads them from `Template:MoveInfobox` itself, which is now part of the Bulbapedia snapshot (`pokesage/kb/movedata.py`):

- **Battle properties:** one line per flag, worded as the template words it (*Makes contact* / *Does not make contact*, *Affected by Protect*, *Affected by Magic Coat and Magic Bounce*, Snatch, Mirror Move, King's Rock, sound-based, usable outside of battle).
- **Range:** the target code's description (*Normal: May affect anyone adjacent to the user*) plus the 2×3 position grid, opponents on top and the user's side below. Each box is read from the template's own `#switch` (with MediaWiki's fall-through rules): *affected*, *may be targeted* (the user picks one), or *not affected*. The right-hand column only exists in Triple Battles. Shadow moves (Colosseum/XD) get their 2×2 grid. All 16 target codes were checked against the template.
- **Availability:** *Introduced in Generation N*, then every TM, HM, TR and Move Tutor line in order (*TM13 in Generation I … TM013 in Pokémon Legends: Z-A*), filled from the page's own values.
- **Variations of the move X** (bottom): the family navbox such as `{{Flamethrower|Ice}}` expands to `{{Variations|…|physical=…|special=…}}`, so the dossier lists the family split by *Physical / Special / Status*. The 170 navbox templates (`Category:Move navigation templates`) are in the snapshot; all 482 moves that use one got the section. Max Moves, Z-Moves and the "move effects" box aren't variation families and are left out.

## One number style

The sources mix `{{frac|1|4}}`, "1/4", "¼" and "25%" for the same idea (Showdown's descriptions use "1/2" too). Every dossier now uses one style (`pokesage/kb/numbers.py`, applied to the whole body after rendering):

| In the source | In the dossier | Rule |
|---|---|---|
| `{{frac|1|4}}`, "1/4", "¼" of a quantity | `25%` | a share of something becomes a percentage |
| "1/3", "1/4096" | `≈33.33%`, `≈0.0244%` | rounded values are marked `≈`; exact ones (`3.125%`) are not |
| "½×", "a factor of 5461/4096", "approximated as 4505/4096" | `0.5×`, `≈1.33×`, `≈1.1×` | multipliers (after "multiplier/factor/multiplied by", or the games' x/4096 fixed-point factors) become decimals with × |
| `1{{frac|1|2}}`, "1½" | `1.5` | mixed numbers become decimals |
| "50 percent", "1.3x" | `50%`, `1.3×` | |
| "₽13200" | `₽13,200` | prize money gets thousands separators |
| `{{Colorful Screw|3}}`, `{{SleepPoint|1,400}}` | `3 Colorful Screws`, `1,400 Sleep Points` | quantity templates keep their unit |

**Deliberately unchanged:** base-stat lines (`78/84/78/85/85/100`), PP counts (`10/10 PP`), and Smogon damage-calc EV spreads (`vs. 4/252+ Bronzor`), which use "/" but aren't fractions. Words like "a third" or "half" in prose are left as written.

Two rendering bugs were behind the wrong numbers: `{{frac|1|4}}` printed only its second parameter ("its HP is restored by 4 of its maximum HP", Dry Skin), and mixed numbers, written with the whole part outside the template (`1{{frac|1|2}}`), printed "11/2".

## Example (excerpts from the real output)

`pokemon/charizard.md`:
```markdown
---
kind: pokemon
name: "Charizard"
ndex: 6
sources:
  - "Bulbapedia [Charizard (Pokémon)](…) revision 4646861 (snapshot 2026-10-22)"
  - "Showdown 2026-10-21 (@pkmn/dex 0.10.11)"
  - "PokeAPI 2026-10-21 (commit 2bf639e557) (evolution family)"
  - "Smogon 2026-10-21 (commit 7ed8aea42f)"
---

# Charizard

## At a glance

- **National Dex:** #0006 · **Types:** Fire/Flying · **Abilities:** Blaze, Solar Power (hidden)
- **Forms:** Charizard, Mega Charizard X, Mega Charizard Y, Gigantamax
- **Also known as:** zard · Charizard-Mega-X: megacharizardx, xard, zardx · Charizard-Mega-Y: megacharizard, megacharizardy, yard, zardy
- **Gender ratio:** 87.5% male, 12.5% female
- **Catch rate:** 45
- **Height:** Charizard: 1.7 m; Mega Charizard X: 1.7 m; Mega Charizard Y: 1.7 m; Gigantamax: 28.0+ m
- **Weight:** Charizard: 90.5 kg; Mega Charizard X: 110.5 kg; Mega Charizard Y: 100.5 kg; Gigantamax: ???.? kg
- **Evolves from:** Charmeleon
- **Smogon tiers (Gen 9):** Singles ZU · Doubles (DUU) · National Dex RU
- **Base stats and types by generation** (HP/Atk/Def/SpA/SpD/Spe; Gen 1 SpA = SpD = Special):
  - Gen 1: Fire/Flying, 78/84/78/85/85/100 (total 510)
  - Gen 2–9: Fire/Flying, 78/84/78/109/85/100 (total 534)

## Biology
Charizard is a draconic, bipedal Pokémon. …

### Game locations
**Generation I**
- Red, Blue: Evolve Charmeleon
- Yellow: Evolve Charmeleon
…
### Type effectiveness

*These matchups are for Generation IX. Earlier games differ: Generation II added the Dark and Steel types, and
Generation VI added Fairy and removed Steel's resistance to Ghost and Dark. …*

##### Charizard and Mega Charizard Y
- Takes 4× from: Rock
- Takes 2× from: Water, Electric
- Takes 0.5× from: Fighting, Steel, Fire, Fairy
- Takes 0.25× from: Bug, Grass
- Takes 0× (immune) from: Ground
…
### Evolution data

Evolution family (from PokeAPI's evolution data; a method listed per game where it differs):

- Charmander → Charmeleon: level 16
- Charmeleon → Charizard: level 36
```

The stat history captures the cases the plan names: Electabuzz's Special split (`Gen 1: …/85/85/…`, `Gen 2–9: …/95/85/…`) and Clefairy's retyping (`Gen 2–5: Normal`, `Gen 6–9: Fairy`). For moves, Ice Beam's dossier lists `Gen 1–5: … 95 …` and `Gen 6–9: … 90 …`.

`trainer/cynthia.md`:
```markdown
#### Diamond and Pearl

**Champion Cynthia** at Pokémon League (DP) · prize ₽13200

- Spiritomb Lv. 61 (Ghost/Dark) · Ability: Pressure · Moves: Dark Pulse, Psychic, Silver Wind, Embargo
- Garchomp Lv. 66 (Dragon/Ground) · Ability: Sand Veil · Item: Sitrus Berry · Moves: Dragon Rush, Earthquake, Brick Break, Giga Impact
…
###### Master Class Single Battles (Rank 9)

**Champion Cynthia** at Battle Tower (BDSP) · prize 20 BP

- Lucario · Ability: Inner Focus · Item: Lum Berry · Moves: Close Combat, Meteor Mash, Ice Punch, Bullet Punch
```

## What the real pages taught us (vs. the original blueprint)

- **"Evolution data" is an H3 inside "Game data"**, not its own H2; Biology has a separate `=== Evolution ===`. Keeping all of *Game data* minus named subsections handles both.
- **The anime section is called "In animation"**, not "In the anime". Matching by kept sections (an allow-list) instead of dropped ones makes this irrelevant.
- **Headings go down to level 5–6** (`=====Mega Charizard X=====`); the parser accepts any depth.
- **Big pages arrive in parts.** 50 Pokémon pages per request exceed the API's response size, so 173 batches took 327 requests. The ingest merges the parts; that is the bug the code audit fixed, and it held here.
- **Trainer categories mix in spin-off and anime versions** (`Allister (Masters)`, `Blaine (Adventures)`). They're kept raw and skipped by a title rule; only plain names and `(game)` pages become dossiers. Pages without an *In the core series games* section are skipped too.
- **Sizes are larger than the ~1,500-token target**: median 1,900 tokens for Pokémon, up to ~10,000 (Zygarde, with many forms). Biology, locations and trivia are long on popular Pokémon. Phase 2 chunking by section keeps retrieval chunks small anyway.
- **One template, many spellings.** Base stats alone appear as six template names. Never assume one name per template on a community wiki: canonicalise names and audit what gets dropped.

## Quality checks

- **Template names are compared in a canonical form** (lower case, no spaces or underscores), so a spelling variant can't fall through to "drop". This was the cause of the missing Mega Altaria, Flaaffy, Elgyem, Hydreigon and Kyurem stats: their pages use `Base Stats` / `BaseStats`, and 612 stat blocks were being dropped.
- **Every build reports what it dropped.** Each template with named data that renders to nothing is counted; the top 60 go into `manifest.json` (`dropped_templates_top`) and the log. That's how the Legends move data and berry templates were found. The current top entries are infoboxes and navigation boxes.
- **Stats guard:** for each Pokémon, the number of stats templates in the kept source must equal the number of `Base stats:` lines in the output. Mismatches are logged and stored in the manifest (`stat_block_mismatches`; currently none).
- **Gender ratio cross-check:** all 1,025 ratios were compared with Showdown's. 1,021 agree; the 4 that differ (Oinkologne, Indeedee, Meowstic, Basculegion) are species whose male and female are separate forms in Showdown, so its base form is male-only. Bulbapedia's species-level ratio is the right one. This check found a wrong code in our table (Bulbapedia uses 223 for 87.5% female: Litleo, Pyroar).
- **Noise audit after the chart fixes**, over all 4,226 dossiers: 0 arrow-only lines, 0 chart markers, 0 empty `· ·` slots, 0 double bullets, 0 leftover `{{`/`[[`, 0 colour codes (the four remaining "000"s are real: Victini's Pokédex number, a glitch index, Nanu's codename).
- Tests: `tests/test_wikitext.py` (section filter, every renderer, all six base-stat spellings, type effectiveness, navigation removal, per-form infobox facts, implicit first rows, rowspan/colspan, image grids, chart removal, PokeAPI evolution families, list nesting, stat-history collapsing).
- Noise audit over all 4,226 files: 0 leftover table pipes and 0 stray HTML tags. 17 files contain `{{ }}` from LaTeX formulas in `<math>` (e.g. Roar's failure-chance formula), which is real content.

## Known limits and next steps

- **Trainers**: 199 dossiers. Rivals, admins and villain leaders that appear only in story text have no team tables to render.
- **Items**: 439 pages skipped (stubs, disambiguation, items with no core-series section).
- **Not merged in yet:** PokeAPI Pokédex text and encounter tables, Serebii's per-game gym/Elite Four pages (good game-specific boss checklists), and learnsets (Phase 2 SQL tools, by design).
- **Location dossiers** would follow the same pattern (Bulbapedia location pages + Serebii + PokeAPI encounters).
