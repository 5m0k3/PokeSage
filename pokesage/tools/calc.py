"""`damage_calc` (roadmap 5.3, 5.4): @smogon/calc run in a Node stdio worker, plus legality and form rules in Python.

The worker (`node/calc_worker.js`) is one long-lived Node process per Python process, started on first use. Each
request gets 2 s; a dead or hung worker is restarted once, and if that fails the tool returns `service_down`.
Why stdio and not an HTTP service: nothing to start by hand before tests or benchmarks, no ports, no zombie servers.

Before the call, forms that only exist when attacking or holding an item are set, and each change is written to
`assumptions_applied` (Aegislash attacks as Blade, Palafin is Hero unless Zero is named, Ogerpon's masks...).
Illegal input (a move the attacker can't learn) is still computed, because hypotheticals are fair questions, but
`legality_verified` says so.
"""

from __future__ import annotations

import json
import selectors
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Literal

from pydantic import Field

from pokesage.tools import data as d
from pokesage.tools import normalize as nz
from pokesage.tools.registry import Args, FnTool, ToolFail

NODE_DIR = Path(__file__).parent / "node"
WORKER = NODE_DIR / "calc_worker.js"
from pokesage import settings

TIMEOUT_S = settings.load("tools").calc_timeout_s
STARTUP_S = 10.0   # the first request also loads Node and @smogon/calc's data

# Forms a Pokémon must be in to use an item or attack (assumption text, species, item)
REQUIRED_ITEM = {"Zacian-Crowned": "Rusted Sword", "Zamazenta-Crowned": "Rusted Shield",
                 "Giratina-Origin": "Griseous Core", "Ogerpon-Wellspring": "Wellspring Mask",
                 "Ogerpon-Hearthflame": "Hearthflame Mask", "Ogerpon-Cornerstone": "Cornerstone Mask",
                 "Dialga-Origin": "Adamant Crystal", "Palkia-Origin": "Lustrous Globe"}


class Worker:
    """One Node process; `ask(request)` sends a line and waits for one line back."""

    def __init__(self):
        self.proc: subprocess.Popen | None = None
        self.lock = threading.Lock()

    def start(self) -> None:
        if not shutil.which("node"):
            raise ToolFail("service_down", "Node.js not found (brew install node)")
        if not (NODE_DIR / "node_modules" / "@smogon" / "calc").exists():
            # `npm ci` installs exactly package-lock.json's versions (reproducible)
            subprocess.run(["npm", "ci", "--silent"], cwd=NODE_DIR, check=True)
        self.proc = subprocess.Popen(["node", str(WORKER)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, text=True, bufsize=1)
        self.fresh = True

    def stop(self) -> None:
        if self.proc:
            self.proc.kill()
            self.proc.wait()
        self.proc = None

    def _once(self, line: str) -> dict:
        if not self.proc or self.proc.poll() is not None:
            self.start()
        timeout = STARTUP_S if self.fresh else TIMEOUT_S
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()
        sel = selectors.DefaultSelector()
        sel.register(self.proc.stdout, selectors.EVENT_READ)
        ready = sel.select(timeout)
        sel.close()
        if not ready:
            raise TimeoutError(f"calc worker gave no answer in {timeout} s")
        out = self.proc.stdout.readline()
        if not out:
            raise BrokenPipeError("calc worker exited")
        self.fresh = False
        return json.loads(out)

    def ask(self, request: dict) -> dict:
        line = json.dumps(request)
        with self.lock:
            try:
                return self._once(line)
            except (OSError, TimeoutError, ValueError):
                self.stop()            # restart once
                try:
                    return self._once(line)
                except (OSError, TimeoutError, ValueError) as e:
                    self.stop()
                    raise ToolFail("service_down", f"damage calculator unavailable: {e}") from e


WORKER_PROC = Worker()


class Mon(Args):
    species: str
    level: int = Field(50, ge=1, le=100)
    ability: str | None = None
    item: str | None = None
    nature: str | None = Field(None, description="omit or 'neutral' for a neutral nature")
    evs: dict[Literal["hp", "atk", "def", "spa", "spd", "spe"], int] = {}
    ivs: int | dict[Literal["hp", "atk", "def", "spa", "spd", "spe"], int] = 31
    boosts: dict[Literal["atk", "def", "spa", "spd", "spe"], int] = {}
    status: Literal["", "brn", "par", "psn", "tox", "slp", "frz"] = ""
    tera_type: str | None = None


class DamageArgs(Args):
    attacker: Mon
    defender: Mon
    move: str
    gen: int = Field(9, ge=1, le=9)
    crit: bool = False
    weather: Literal["rain", "sun", "sand", "snow", "hail"] | None = None
    terrain: Literal["electric", "grassy", "psychic", "misty"] | None = None
    doubles: bool = False


def one_form(name: str, gen: int, attacking: bool, move: str | None, ability: str | None, notes: list[str]) -> str:
    f = d.pick_form(name, gen, ability, notes)
    if f == "Aegislash" and attacking and move and d.con().execute(
            "SELECT category FROM moves WHERE name = ? AND gen = ?", [move, gen]).fetchone()[0] != "Status":
        notes.append("Aegislash attacks in Blade Forme (Stance Change)")
        return "Aegislash-Blade"
    if f == "Palafin" and "zero" not in name.lower():
        notes.append("Palafin taken as Hero Form (it becomes Hero after switching out once); say Palafin-Zero to override")
        return "Palafin-Hero"
    return f


def mon(m: Mon, gen: int, attacking: bool, move: str | None, notes: list[str]) -> tuple[dict, str]:
    ability = nz.resolve(m.ability, "ability") if m.ability else None
    if m.ability and not ability:
        raise ToolFail("not_found", f"no ability called {m.ability!r}", nz.hint(m.ability, "ability"))
    sp = one_form(m.species, gen, attacking, move, ability, notes)
    item = m.item
    if sp in REQUIRED_ITEM and not item:
        item = REQUIRED_ITEM[sp]
        notes.append(f"{sp} holds {item} (the form requires it)")
    nature = None if not m.nature or "neutral" in m.nature.lower() else m.nature.strip().title()
    out = {"species": sp, "level": m.level, "ability": ability, "item": item, "nature": nature or "Hardy",
           "evs": dict(m.evs), "ivs": m.ivs, "boosts": dict(m.boosts), "status": m.status,
           "teraType": m.tera_type.title() if m.tera_type else None}
    return out, sp


def legality(attacker: str, defender: str, move: str, att_ab: str | None, def_ab: str | None, gen: int) -> dict:
    def learns(p):
        r = d.row(p, gen)
        names = [p] + ([r["base_species"]] if r.get("base_species") and r["base_species"] != p else [])
        return d.con().execute("SELECT 1 FROM learnsets WHERE pokemon IN (SELECT unnest(?)) AND move = ? AND gen = ? "
                               "LIMIT 1", [names, move, gen]).fetchone() is not None

    def ab_ok(p, ab):
        return None if not ab else ab in d.abilities(d.row(p, gen))
    out = {"move_learnable": learns(attacker), "attacker_ability_legal": ab_ok(attacker, att_ab),
           "defender_ability_legal": ab_ok(defender, def_ab)}
    out["all_legal"] = all(v is not False for v in out.values())
    return out


def damage_calc(a: DamageArgs):
    notes: list[str] = []
    move = d.move_name(a.move)
    if not d.con().execute("SELECT 1 FROM moves WHERE name = ? AND gen = ?", [move, a.gen]).fetchone():
        raise ToolFail("not_found", f"{move} is not in Gen {a.gen}")
    att, att_sp = mon(a.attacker, a.gen, True, move, notes)
    dfn, def_sp = mon(a.defender, a.gen, False, None, notes)
    if att["ability"] == "Rivalry":   # 1.25x or 0.75x depends on genders, which the question doesn't give
        att["gender"] = "N"
        notes.append("Rivalry: genders unknown, taken as no effect")
    for side, m in (("attacker", a.attacker), ("defender", a.defender)):
        if m.nature is None or "neutral" in (m.nature or "").lower():
            notes.append(f"{side}: neutral nature")
    field = {"gameType": "Doubles" if a.doubles else "Singles",
             "weather": {"rain": "Rain", "sun": "Sun", "sand": "Sand", "snow": "Snow", "hail": "Hail"}.get(a.weather or ""),
             "terrain": a.terrain.title() if a.terrain else None}
    field = {k: v for k, v in field.items() if v}
    r = WORKER_PROC.ask({"gen": a.gen, "attacker": att, "defender": dfn, "move": {"name": move, "isCrit": a.crit},
                         "field": field})
    if not r.get("ok"):
        raise ToolFail("bad_argument", f"calculator rejected the input: {r.get('error')}")
    if r["crit"] and not a.crit:
        notes.append(f"{move} always lands a critical hit")
    r.pop("ok")
    r.update(move=move, legality_verified=legality(att_sp, def_sp, move, att["ability"], dfn["ability"], a.gen),
             assumptions_applied=notes)
    return r, "@smogon/calc 0.12.0"


TOOLS = [FnTool("damage_calc", "Damage range (HP and % of the defender's HP) and KO chance of one move, from "
                "@smogon/calc; checks the move and abilities are legal and applies form rules.", DamageArgs,
                damage_calc)]
