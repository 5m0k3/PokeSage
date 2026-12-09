// @smogon/calc behind stdio (roadmap 5.4): one JSON request per line on stdin, one JSON reply per line on stdout.
// Started and restarted by pokesage/tools/calc.py; no port, no server to start by hand.
//
// Request:  {"gen": 9, "attacker": {...}, "defender": {...}, "move": {"name": "Ice Fang", "isCrit": false},
//            "field": {"weather": "Rain", "terrain": null, "gameType": "Singles"}}
//   a side: {"species": "Glaceon", "level": 50, "ability": "...", "item": "...", "nature": "Adamant",
//            "evs": {"atk": 252}, "ivs": {"hp": 31, ...}, "boosts": {...}, "status": "", "teraType": null}
// Reply:    {"ok": true, "damage": [..16 rolls..], "range": [min, max], "percent": [min, max], "defender_hp": n,
//            "ko": "guaranteed 2HKO", "desc": "...", "crit": bool, "move_type": "...", "category": "..."}
//           or {"ok": false, "error": "..."}
const readline = require("readline");
const calc = require("@smogon/calc");

function side(gen, s) {
  const opts = { level: s.level || 50 };
  for (const k of ["ability", "item", "nature", "evs", "ivs", "boosts", "status", "teraType", "gender"]) {
    if (s[k] !== undefined && s[k] !== null) opts[k] = s[k];
  }
  if (typeof opts.ivs === "number") {   // "all IVs 31"
    const v = opts.ivs;
    opts.ivs = { hp: v, atk: v, def: v, spa: v, spd: v, spe: v };
  }
  const p = new calc.Pokemon(gen, s.species, opts);
  if (!p.species || !p.species.baseStats) throw new Error(`unknown species ${s.species}`);
  return p;
}

function handle(req) {
  const gen = calc.Generations.get(req.gen || 9);
  const atk = side(gen, req.attacker);
  const def = side(gen, req.defender);
  const move = new calc.Move(gen, req.move.name, { isCrit: !!req.move.isCrit });
  if (!move.bp && move.category !== "Status" && !move.name) throw new Error(`unknown move ${req.move.name}`);
  const field = new calc.Field(req.field || {});
  const r = calc.calculate(gen, atk, def, move, field);
  const rolls = Array.isArray(r.damage) ? r.damage.flat() : [r.damage];
  const [min, max] = r.range();
  const hp = def.maxHP();
  let ko = "";
  try { ko = r.kochance().text; } catch (e) { ko = ""; }
  let desc = "";
  try { desc = r.desc(); } catch (e) { desc = ""; }
  return {
    ok: true, damage: rolls, range: [min, max], defender_hp: hp,
    // Showdown's own rounding for the % shown in its calc text: floor to 0.1
    percent: [Math.floor((min * 1000) / hp) / 10, Math.floor((max * 1000) / hp) / 10],
    ko, desc, crit: !!r.move.isCrit, move_type: r.move.type, category: r.move.category,
    attacker_species: atk.name, defender_species: def.name,
  };
}

const rl = readline.createInterface({ input: process.stdin, terminal: false });
rl.on("line", (line) => {
  let out;
  try {
    out = handle(JSON.parse(line));
  } catch (e) {
    out = { ok: false, error: String(e && e.message ? e.message : e) };
  }
  process.stdout.write(JSON.stringify(out) + "\n");
});
