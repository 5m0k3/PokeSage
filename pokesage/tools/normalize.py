"""Argument normaliser (roadmap 5.2): every tool runs the model's names through here before touching data.

Models spell names many ways ("dugtrio", "lando-t", "Choice Specs" / "choicespecs", "Gen IX" / "platinum"). One fold
(Showdown's id rule: lower-case, keep only a-z0-9) turns each into a lookup key; `aliases.csv` and `entities.csv` turn
the key into the canonical name, which keeps characters the key drops ("Zygarde-10%").

A miss returns did-you-mean names (DuckDB's jaro_winkler_similarity), so the agent's one retry can succeed.
"""

from __future__ import annotations

import re
from functools import cache

from pokesage.kb import duck, games
from pokesage.kb.aliases import to_id

# Regional adjectives players write before a name: "Alolan Raichu" -> "Raichu-Alola".
REGIONAL = {"alolan": "Alola", "galarian": "Galar", "hisuian": "Hisui", "paldean": "Paldea"}
REGIONAL_FORMES = ("Alola", "Galar", "Hisui", "Paldea")
# Forms that exist only mid-battle, so a base name never means them. From Showdown's `battleOnly` (gen9 species.json,
# 2026-10-21 snapshot) plus the formes older gens mark the same way (Mega, Primal, Gmax, Blade, Zen, School, Complete...).
BATTLE_ONLY_FORMES = ("Mega", "Primal", "Gmax", "Eternamax", "Blade", "Zen", "School", "Complete", "Ultra", "Busted",
                      "Pirouette", "Meteor", "Gulping", "Gorging", "Noice", "Hangry", "Hero", "Tera", "Terastal",
                      "Stellar", "Crowned", "Sunshine", "Totem", "Starter")


def fold(name: str) -> str:
    return to_id(str(name))


@cache
def _index() -> tuple[dict[str, dict[str, str]], dict[str, dict[str, str]]]:
    """(names, aliases): kind -> folded key -> canonical name. `names` holds each thing's own name and Showdown id
    (entities plus every name in the gen tables); `aliases` holds what players type ("lando-t")."""
    con = duck.connect()
    names: dict[str, dict[str, str]] = {}
    aliases: dict[str, dict[str, str]] = {}
    for kind, name, sid in con.execute("SELECT kind, name, showdown_id FROM entities").fetchall():
        for k in (sid, fold(name)):
            if k:
                names.setdefault(kind, {}).setdefault(k, name)
    for kind, table in (("pokemon", "pokemon"), ("move", "moves"), ("ability", "abilities")):
        for (name,) in con.execute(f"SELECT DISTINCT name FROM {table}").fetchall():
            names.setdefault(kind, {}).setdefault(fold(name), name)
    for alias, name, kind in con.execute("SELECT alias, name, kind FROM aliases").fetchall():
        aliases.setdefault(kind, {}).setdefault(fold(alias), name)
    return names, aliases


def resolve(name: str, kind: str) -> str | None:
    """The canonical name of a Pokémon / move / ability / item, or None. Own names win over aliases."""
    names, aliases = _index()
    key = fold(str(name or "").strip())
    return names.get(kind, {}).get(key) or aliases.get(kind, {}).get(key)


def pokemon(name: str, gen: int) -> list[str]:
    """Every form a Pokémon name stands for in a generation ([] = not found). Order: an exact name; then a prefix at a
    hyphen ("Tauros-Paldea" / "Paldean Tauros" -> the three breeds, which the alias table would collapse to Combat);
    then an alias ("lando-t" -> Landorus-Therian)."""
    raw = str(name or "").strip()
    # display style "Thundurus (Therian Forme)", "Squawkabilly (White Forme)" -> "Thundurus-Therian"
    m = re.fullmatch(r"(.+?)\s*\((.+?)(?:\s+(?:Forme|Form|Style|Mode|Cloak|Breed|Size|Plumage|Rider))?\)", raw)
    if m:
        raw = f"{m.group(1)}-{REGIONAL.get(m.group(2).lower(), m.group(2))}"   # "(Alolan Form)" -> "-Alola"
    words = raw.split()
    if len(words) > 1 and words[0].lower() in REGIONAL:  # "Paldean Tauros" -> "Tauros Paldea"
        raw = " ".join(words[1:]) + " " + REGIONAL[words[0].lower()]
    if len(words) > 1 and words[0].lower() == "mega":   # "Mega Charizard Y" -> "Charizard Mega Y", the data's order
        raw = f"{words[1]} Mega {' '.join(words[2:])}"
    key = fold(raw)
    names, aliases = _index()
    exact = names.get("pokemon", {}).get(key)
    if exact:
        return forms(exact, gen)
    con = duck.connect()
    under = sorted(n for (n,) in con.execute("SELECT DISTINCT name FROM pokemon WHERE gen = ?", [gen]).fetchall()
                   if any(fold("-".join(n.split("-")[:i])) == key for i in range(1, n.count("-") + 1)))
    if under:
        prefix = next(p for p in ("-".join(under[0].split("-")[:i]) for i in range(1, under[0].count("-") + 1))
                      if fold(p) == key)
        return forms(prefix, gen)
    alias = aliases.get("pokemon", {}).get(key)
    return forms(alias, gen) if alias else []


def did_you_mean(name: str, kind: str, n: int = 3) -> list[str]:
    """The n closest canonical names (Jaro-Winkler on the folded key)."""
    idx = _index()[0].get(kind, {})
    key = fold(name)
    if not key or not idx:
        return []
    con = duck.connect()
    rows = con.execute("SELECT v FROM (SELECT unnest(?) AS k, unnest(?) AS v) "
                       "ORDER BY jaro_winkler_similarity(k, ?) DESC LIMIT ?",
                       [list(idx), list(idx.values()), key, n * 4]).fetchall()
    return list(dict.fromkeys(v for (v,) in rows))[:n]


def hint(name: str, kind: str) -> str:
    names = did_you_mean(name, kind)
    return f"did you mean: {', '.join(names)}?" if names else ""


def battle_only(forme: str | None) -> bool:
    return bool(forme) and any(part in BATTLE_ONLY_FORMES for part in re.split(r"-", forme))


def forms(name: str, gen: int) -> list[str]:
    """The forms a name stands for in a generation. A base name whose out-of-battle forms differ (types, abilities
    or stats) returns all of them: "Urshifu" -> [Urshifu, Urshifu-Rapid-Strike]; "Tauros-Paldea" -> the three breeds.
    Regional forms are their own Pokémon ("Raichu" is not Alolan Raichu) and battle-only forms are left out."""
    con = duck.connect()
    rows = con.execute("SELECT name, forme, types, ability1, ability2, hidden_ability, hp, atk, def, spa, spd, spe "
                       "FROM pokemon WHERE gen = ? AND (name = ? OR name LIKE ? || '-%') ORDER BY name",
                       [gen, name, name]).fetchall()
    base_regional = any(f in name for f in REGIONAL_FORMES)
    keep = []
    for r in rows:
        forme = r[1] or ""
        if r[0] != name and (battle_only(forme) or (not base_regional and forme.split("-")[0] in REGIONAL_FORMES)):
            continue
        keep.append(r)
    if not keep:
        return []
    if len({r[2:] for r in keep}) == 1:   # cosmetic forms only (same battle data): the base name is enough
        return [keep[0][0]] if keep[0][0] == name else [r[0] for r in keep][:1]
    return [r[0] for r in keep]


def gens(value) -> list[int] | None:
    """`gen` argument -> list of gens: 9, "9", "IX", "gen 4", "Gen IV", [4, 5], "all" -> 1..9; a game name -> its gen.
    None if it can't be read."""
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return [value] if 1 <= value <= 9 else None
    if isinstance(value, (list, tuple)):
        out = [g for v in value for g in (gens(v) or [])]
        return sorted(set(out)) or None
    s = str(value).strip()
    if s.lower() == "all":
        return list(range(1, 10))
    m = re.fullmatch(r"(?:gen(?:eration)?\.?\s*)?([1-9]|IX|VIII|VII|VI|IV|V|III|II|I)", s, flags=re.I)
    if m:
        v = m.group(1).upper()
        return [int(v) if v.isdigit() else games.ROMAN[v]]
    g = game(s)
    return [games.GEN_OF[g]] if g else None


def game(value) -> str | None:
    """A game name in any spelling -> its id ("Platinum" -> "platinum", "SV" / "Scarlet" -> "scarlet-violet")."""
    if not value:
        return None
    s = str(value).strip()
    ids, _ = games.game_ids(s)
    if not ids:
        ids, _ = games.mentions(s)
    if not ids:
        ids, _ = games.mentions(f"Pokémon {s}")
    if not ids:  # "scarlet violet", "lets go pikachu"
        key = fold(s)
        ids = [g for g in games.ALL_GAMES if fold(g) == key]
    return ids[0] if ids else None
