"""Evolution families as clean text, built from PokeAPI's structured evolution table.

Why not render Bulbapedia's charts? They are *drawings*: Eevee's is a grid where
each column is a branch (method above, target below), with item icons and "↓"
arrows; Alcremie's is 63 cells of icons. Read row by row they turn into blobs, and
the column structure (which method leads to which Pokémon) is lost.

PokeAPI's `pokemon_evolution.csv` holds the same facts as data: one row per
evolution method per game, with the item, level, gender, location, time of day,
held item, known move, friendship, beauty, region, form, and so on. So the
dossier gets one line per evolution, and every alternative method is kept:

    - Eevee → Leafeon:
      - level up near a Moss Rock (Eterna Forest) [Diamond/Pearl]
      - use a Leaf Stone [Sword/Shield]

Bulbapedia's evolution *prose* (per-game nuances) stays in the dossier.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

TIME = {"day": "during the day", "night": "at night", "dusk": "at dusk", "full-moon": "during a full moon"}
STATS = {"1": "with Attack higher than Defense", "-1": "with Attack lower than Defense", "0": "with Attack equal to Defense"}


class Evolutions:
    def __init__(self, csv_dir: Path):
        def rows(name: str) -> list[dict[str, str]]:
            with open(csv_dir / f"{name}.csv", encoding="utf-8", newline="") as fh:
                return list(csv.DictReader(fh))

        def english(name: str, key: str, col: str = "name") -> dict[str, str]:
            return {r[key]: r[col] for r in rows(name) if r.get("local_language_id") == "9"}

        self.species = {r["id"]: r for r in rows("pokemon_species")}
        self.species_name = english("pokemon_species_names", "pokemon_species_id")
        self.item = english("item_names", "item_id")
        self.location = english("location_names", "location_id")
        self.move = english("move_names", "move_id")
        self.type = english("type_names", "type_id")
        self.region = english("region_names", "region_id")
        self.trigger = english("evolution_trigger_prose", "evolution_trigger_id")
        self.nature = english("nature_names", "nature_id")
        self.form_name = {r["pokemon_form_id"]: r["pokemon_name"] or r["form_name"]
                          for r in rows("pokemon_form_names") if r["local_language_id"] == "9"}
        version_names = english("version_names", "version_id")
        by_group: dict[str, list[str]] = defaultdict(list)
        for v in rows("versions"):
            by_group[v["version_group_id"]].append(version_names.get(v["id"], v["identifier"]))
        self.game = {g: "/".join(vs) for g, vs in by_group.items()}
        self.game_order = {r["id"]: int(r["order"]) for r in rows("version_groups")}
        self.children: dict[str, list[str]] = defaultdict(list)
        for s in self.species.values():
            if s["evolves_from_species_id"]:
                self.children[s["evolves_from_species_id"]].append(s["id"])
        self.methods: dict[str, list[dict[str, str]]] = defaultdict(list)
        for r in rows("pokemon_evolution"):
            self.methods[r["evolved_species_id"]].append(r)

    def name(self, species_id: str, form_id: str = "") -> str:
        return self.form_name.get(form_id) or self.species_name.get(species_id, f"#{species_id}")

    def describe(self, r: dict[str, str]) -> str:
        """One PokeAPI evolution row -> 'level up holding a Razor Fang at night'."""
        t = r["evolution_trigger_id"]
        def it(k: str) -> str:  # "an Ice Stone", "a Leaf Stone"
            name = self.item.get(r[k], f"item {r[k]}")
            return ("an " if name[:1] in "AEIOU" else "a ") + name
        if t == "1":
            base = f"level {r['minimum_level']}" if r["minimum_level"] else "level up"
        elif t == "2":
            base = "trade" + (f" for {self.name(r['trade_species_id'])}" if r["trade_species_id"] else "")
        elif t == "3":
            base = f"use {it('trigger_item_id')}"
        elif t == "5":
            base = "spin the player character"  # the Sweet it must hold is added below
        else:
            prose = self.trigger.get(t, "special condition")
            base = prose[0].lower() + prose[1:]  # "Defeat three Bisharp ..." -> "defeat three Bisharp ..." (keep names)
        bits = [base]
        add = bits.append
        if r["gender_id"] in ("1", "2"):
            add("(female only)" if r["gender_id"] == "1" else "(male only)")
        if r["held_item_id"]:
            add(f"holding {it('held_item_id')}")
        if r["minimum_happiness"]:
            add(f"with friendship ≥ {r['minimum_happiness']}")
        if r["minimum_beauty"]:
            add(f"with beauty ≥ {r['minimum_beauty']}")
        if r["minimum_affection"]:
            add(f"with affection ≥ {r['minimum_affection']} hearts")
        if r["known_move_id"]:
            add(f"knowing {self.move.get(r['known_move_id'])}")
        if r["known_move_type_id"]:
            add(f"knowing a {self.type.get(r['known_move_type_id'])}-type move")
        if r["used_move_id"]:
            add(f"after using {self.move.get(r['used_move_id'])} {r['minimum_move_count'] or ''} times".replace("  ", " "))
        if r["minimum_steps"]:
            add(f"after walking {r['minimum_steps']} steps (Let's Go mode)")
        if r["minimum_damage_taken"]:
            add(f"after taking at least {r['minimum_damage_taken']} damage")
        if r["relative_physical_stats"]:
            add(STATS.get(r["relative_physical_stats"], ""))
        if r["party_species_id"]:
            add(f"with {self.name(r['party_species_id'])} in the party")
        if r["party_type_id"]:
            add(f"with a {self.type.get(r['party_type_id'])}-type Pokémon in the party")
        if r["near_special_rock"] == "1" or r["location_id"]:
            loc = self.location.get(r["location_id"], "")
            add(f"near the special rock in {loc}" if r["near_special_rock"] == "1" else f"at {loc}")
        if r["needs_overworld_rain"] == "1":
            add("while it's raining in the overworld")
        if r["turn_upside_down"] == "1":
            add("with the console held upside down")
        if r["needs_multiplayer"] == "1":
            add("in multiplayer (Union Circle)")
        if r["time_of_day"]:
            add(TIME.get(r["time_of_day"], r["time_of_day"]))
        if r["region_id"]:
            add(f"in {self.region.get(r['region_id'])}")
        if r["nature_bitmask"]:  # bit (nature id - 1) set = allowed nature (checked against Toxtricity)
            mask = int(r["nature_bitmask"])
            add("with a nature of " + ", ".join(sorted(n for i, n in self.nature.items() if mask >> (int(i) - 1) & 1)))
        if "SPIN_DIR" in r["condition_expression"] or "SPIN_SEC" in r["condition_expression"]:
            e = r["condition_expression"]
            way = "clockwise" if "SPIN_DIR 0" in e else "counterclockwise" if "SPIN_DIR 1" in e else "either way"
            secs = "for 10 seconds or more" if "SPIN_SEC 10" in e else "for under 5 seconds" if "5 <" in e else "for 5 seconds or more"
            add(f"spinning {way} {secs}")
        if r["percentage_chance"]:
            add(f"({r['percentage_chance']}% chance, fixed by the Pokémon's hidden personality value)")
        return " ".join(b for b in bits if b)

    def family(self, species_id: str) -> list[str]:
        """Markdown lines for the whole evolution family of a species (root to every leaf)."""
        root = species_id
        while self.species.get(root, {}).get("evolves_from_species_id"):
            root = self.species[root]["evolves_from_species_id"]
        if not self.children.get(root):
            return [f"- {self.name(root)} does not evolve."]
        lines: list[str] = []

        def walk(parent: str) -> None:
            for child in sorted(self.children.get(parent, []), key=int):
                # Group this evolution's rows by target form and method text; keep every game.
                by_target: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
                for r in sorted(self.methods.get(child, []), key=lambda r: self.game_order.get(r["version_group_id"], 0)):
                    src = self.name(parent, r["required_pokemon_form_id"]) if r["required_pokemon_form_id"] else self.name(parent)
                    target = f"{src} → {self.name(child, r['evolved_pokemon_form_id'])}"
                    by_target[target][self.describe(r)].append(self.game.get(r["version_group_id"], ""))
                if not by_target:
                    lines.append(f"- {self.name(parent)} → {self.name(child)}: (method not recorded)")
                for target, methods in by_target.items():
                    if len(methods) == 1:
                        lines.append(f"- {target}: {next(iter(methods))}")
                    else:
                        lines.append(f"- {target}:")
                        lines.extend([f"  - {m} [{', '.join(g for g in games if g)}]" for m, games in methods.items()])
                walk(child)

        walk(root)
        return lines
