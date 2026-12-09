// Export Pokémon Showdown's generation-correct data to plain JSON, one folder per gen.
//
// Why Node? @pkmn/dex is the JavaScript library Showdown itself is built on;
// it knows every per-generation rule change (stats, types, move power...).
// Re-implementing that in Python would be slow and buggy, so we let JS do
// what it's good at and hand Python plain JSON files.
//
// Two libraries, two jobs:
//   @pkmn/dex   the raw data, with per-gen "mods" applied (Dex.forGen(n))
//   @pkmn/data  wraps the Dex and filters to things that EXIST in that gen,
//               e.g. Gen 1 has 151 species, Gen 9 (Scarlet/Violet) has ~880.
//
// Usage: node export_showdown.mjs <out_dir> <gen> [<gen> ...]

import {mkdirSync, writeFileSync} from 'node:fs';
import {join} from 'node:path';
import {Dex} from '@pkmn/dex';
import {Generations} from '@pkmn/data';

const [outDir, ...genArgs] = process.argv.slice(2);
if (!outDir || genArgs.length === 0) {
  console.error('usage: node export_showdown.mjs <out_dir> <gen>...');
  process.exit(2);
}

const gens = new Generations(Dex);

// JSON.stringify drops functions and keeps plain fields, which is what we want:
// the classes carry battle-engine callbacks (onModifyAtk...) that are useless as data.
const dump = (path, obj) => writeFileSync(path, JSON.stringify(obj, null, 1));

const summary = {};
for (const n of genArgs.map(Number)) {
  const gen = gens.get(n);
  const dex = Dex.forGen(n);
  const dir = join(outDir, `gen${n}`);
  mkdirSync(dir, {recursive: true});

  const species = [...gen.species];
  const moves = [...gen.moves];
  const abilities = [...gen.abilities]; // empty for gens 1-2 (abilities arrived in gen 3)
  const items = [...gen.items];
  const types = [...gen.types];
  const natures = [...gen.natures];

  // Type chart: {Steel: {Ghost: 2, ...}} means "Steel TAKES x from Ghost".
  // Showdown codes: 0 = neutral, 1 = weak (2x), 2 = resist (0.5x), 3 = immune.
  const typeChart = Object.fromEntries(types.map(t => [t.name, t.damageTaken]));

  // Learnsets come from a separate lazily-loaded file, hence `await`.
  // Codes look like "9L15" (gen 9, level 15), "9M" (TM), "9E" (egg), "9T" (tutor).
  const learnsets = {};
  for (const s of species) {
    const ls = await dex.learnsets.get(s.id);
    if (ls?.learnset) learnsets[s.id] = ls.learnset;
  }

  dump(join(dir, 'species.json'), species);
  dump(join(dir, 'moves.json'), moves);
  dump(join(dir, 'abilities.json'), abilities);
  dump(join(dir, 'items.json'), items);
  dump(join(dir, 'natures.json'), natures);
  dump(join(dir, 'typechart.json'), typeChart);
  dump(join(dir, 'learnsets.json'), learnsets);

  // "Future" = data Showdown knows but the gen's main games don't have yet. In
  // gen 9 that is Legends: Z-A (+ Mega Dimension): its new Megas, Mega Stones,
  // abilities and move. Kept in a separate file so species.json stays
  // Scarlet/Violet-legal.
  const future = Object.fromEntries(['species', 'moves', 'abilities', 'items'].map(
    k => [k, dex[k].all().filter(x => x.isNonstandard === 'Future')]));
  const nFuture = Object.values(future).reduce((a, l) => a + l.length, 0);
  if (nFuture) dump(join(dir, 'future.json'), future);

  summary[`gen${n}`] = {
    species: species.length, moves: moves.length, abilities: abilities.length,
    items: items.length, types: types.length, learnsets: Object.keys(learnsets).length,
    future: nFuture,
  };
  console.error(`gen${n}:`, JSON.stringify(summary[`gen${n}`]));
}

// Aliases ("lando-t" -> "Landorus-Therian") seed Phase 2's alias table, which
// the plan calls "a small job with a large payoff". Not gen-specific.
dump(join(outDir, 'aliases.json'), Dex.data.Aliases);
dump(join(outDir, 'summary.json'), summary);
