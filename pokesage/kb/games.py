"""One vocabulary for games, generations and regions, so every file in data/merged/ uses the same values.

The sources spell a game a dozen ways: "scarlet-violet" (our folders), "Scarlet and Violet" (Bulbapedia),
"Scarlet/Violet" (PokeAPI version groups), "Violet: The Teal Mask" (PokeAPI DLC), "Sword" (one version).
Everything is mapped to the folder id ("scarlet-violet"); a DLC maps to its game plus a `dlc` id.

Two matchers, because the risks differ:
  game_ids(value)  a field or cell that names games: every version name counts ("Sword", "X", "Red").
  mentions(text)   free text: "Red", "Moon" or "Crystal" alone are words (Moon Stone, Red Gyarados), so only
                   distinctive names ("HeartGold"), titles of two versions ("Sun and Moon", "Pokémon X") and
                   "Generation IV" / "Gen 4" count.
"""

from __future__ import annotations

import re

# id, generation, region, version names (as a field or table cell names them)
GAMES: list[tuple[str, int, str, list[str]]] = [
    ("red-blue", 1, "kanto", ["Red", "Blue", "Green"]),
    ("yellow", 1, "kanto", ["Yellow"]),
    ("gold-silver", 2, "johto", ["Gold", "Silver"]),
    ("crystal", 2, "johto", ["Crystal"]),
    ("ruby-sapphire", 3, "hoenn", ["Ruby", "Sapphire"]),
    ("emerald", 3, "hoenn", ["Emerald"]),
    ("firered-leafgreen", 3, "kanto", ["FireRed", "LeafGreen"]),
    ("diamond-pearl", 4, "sinnoh", ["Diamond", "Pearl"]),
    ("platinum", 4, "sinnoh", ["Platinum"]),
    ("heartgold-soulsilver", 4, "johto", ["HeartGold", "SoulSilver"]),
    ("black-white", 5, "unova", ["Black", "White"]),
    ("black-2-white-2", 5, "unova", ["Black 2", "White 2"]),
    ("x-y", 6, "kalos", ["X", "Y"]),
    ("omega-ruby-alpha-sapphire", 6, "hoenn", ["Omega Ruby", "Alpha Sapphire"]),
    ("sun-moon", 7, "alola", ["Sun", "Moon"]),
    ("ultra-sun-ultra-moon", 7, "alola", ["Ultra Sun", "Ultra Moon"]),
    ("lets-go-pikachu-lets-go-eevee", 7, "kanto", ["Let's Go", "Let's Go, Pikachu!", "Let's Go, Eevee!", "Pikachu!", "Eevee!"]),
    ("sword-shield", 8, "galar", ["Sword", "Shield"]),
    ("brilliant-diamond-shining-pearl", 8, "sinnoh", ["Brilliant Diamond", "Shining Pearl"]),
    ("legends-arceus", 8, "hisui", ["Legends: Arceus", "Legends Arceus"]),
    ("scarlet-violet", 9, "paldea", ["Scarlet", "Violet"]),
    ("legends-za", 9, "kalos", ["Legends: Z-A", "Legends Z-A"]),
    ("champions", 9, "unknown", ["Champions"]),
]
DLC: dict[str, str] = {  # dlc id -> its game
    "the-isle-of-armor": "sword-shield", "the-crown-tundra": "sword-shield",
    "the-teal-mask": "scarlet-violet", "the-indigo-disk": "scarlet-violet",
    "mochi-mayhem": "scarlet-violet",  # the free epilogue to The Indigo Disk, listed with the DLC stories
    "mega-dimension": "legends-za",
}
# What marks text as being about a DLC: its name, its own places and features, and its new signature Pokémon.
# People are left out (Kieran, Carmine and Mustard's family appear across both parts). Umbrella titles count for both.
DLC_SIGNALS: dict[str, list[str]] = {
    "the-isle-of-armor": ["Isle of Armor", "Isle of Armour", "Master Dojo", "Kubfu", "Urshifu", "Max Soup", "Armor Points"],
    "the-crown-tundra": ["Crown Tundra", "Freezington", "Max Lair", "Dynamax Adventure", "Calyrex", "Glastrier",
                         "Spectrier", "Regieleki", "Regidrago", "Galarian Star Tournament", "Crown Shrine"],
    "the-teal-mask": ["Teal Mask", "Kitakami", "Mossui Town", "Festival of Masks", "Ogre Oustin", "Ogerpon", "Okidogi",
                      "Munkidori", "Fezandipiti", "Loyal Three", "Dipplin", "Poltchageist", "Sinistcha",
                      "Bloodmoon Ursaluna", "Timeless Woods", "Oni Mountain", "Kitakami Pokédex"],
    "the-indigo-disk": ["Indigo Disk", "Blueberry Academy", "Terarium", "BB League", "Blueberry Quest", "Blueberry Point",
                        "Synchro Machine", "Terapagos", "Archaludon", "Hydrapple", "Gouging Fire", "Raging Bolt",
                        "Iron Boulder", "Iron Crown", "Area Zero Underdepths", "Blueberry Pokédex", "Stellar Tera"],
    "mochi-mayhem": ["Mochi Mayhem", "Pecharunt", "Peachy"],
    "mega-dimension": ["Mega Dimension", "Hyperspace Lumiose", "Hyperspace"],
}
UMBRELLA = {"Hidden Treasure of Area Zero": ["the-teal-mask", "the-indigo-disk"],
            "Expansion Pass": ["the-isle-of-armor", "the-crown-tundra"]}
FRESH_GAMES = {"legends-za", "champions"}  # likely newer than the base model (decision D5); see process/common.FRESH
GEN_OF = {g: gen for g, gen, _, _ in GAMES}
REGION_OF = {g: r for g, _, r, _ in GAMES}
ALL_GENS = [str(n) for n in range(1, 10)]
ALL_GAMES = [g for g, *_ in GAMES]
REGIONS = ["kanto", "johto", "hoenn", "sinnoh", "unova", "kalos", "alola", "galar", "hisui", "paldea", "kitakami"]
# Location infoboxes name sub-areas as regions; out-of-scope ones (Orre) go.
SUB_REGION = {"lumiose city": "kalos", "blueberry academy": "unova", "sevii islands": "kanto", "orre": None}


def region_ids(values) -> list[str]:
    out = []
    for v in values or []:
        v = str(v).strip().lower()
        r = SUB_REGION.get(v, v)
        if r in REGIONS:
            out.append(r)
    return list(dict.fromkeys(out))
ALL, UNKNOWN = "all", "unknown"


def _rx(names: list[str]) -> re.Pattern[str]:
    alts = sorted({n for n in names}, key=len, reverse=True)  # "Black 2" before "Black", "Ultra Sun" before "Sun"
    return re.compile(r"(?<![\w-])(" + "|".join(re.escape(a) for a in alts) + r")(?![\w-])", re.I)


_VERSION = {n.lower(): g for g, _, _, names in GAMES for n in names}
_VERSION_RX = _rx(list(_VERSION))
_DLC_RX = re.compile(r"(?i)\b(isle of armou?r|crown tundra|teal mask|indigo disk|mega dimension|mochi mayhem)\b")
_DLC_ID = {"isle of armor": "the-isle-of-armor", "isle of armour": "the-isle-of-armor", "crown tundra": "the-crown-tundra",
           "teal mask": "the-teal-mask", "indigo disk": "the-indigo-disk", "mega dimension": "mega-dimension",
           "mochi mayhem": "mochi-mayhem"}


def _norm(text: str) -> str:
    return text.replace("’", "'").replace("é", "e").replace("É", "E")


def game_ids(value) -> tuple[list[str], list[str]]:
    """(game ids, dlc ids) for a field or cell that names games: "Scarlet: The Teal Mask/Violet: The Teal Mask"
    -> (["scarlet-violet"], ["the-teal-mask"]); a folder id passes through; junk ("Underwater") -> ([], [])."""
    parts = value if isinstance(value, (list, tuple)) else [value]
    games: list[str] = []
    dlc: list[str] = []
    for v in parts:
        v = _norm(str(v or "")).strip()
        if not v:
            continue
        if v in GEN_OF:
            games.append(v)
            continue
        if v in DLC:
            games.append(DLC[v])
            dlc.append(v)
            continue
        for m in _DLC_RX.finditer(v):
            d = _DLC_ID[m.group(1).lower()]
            dlc.append(d)
            games.append(DLC[d])
        v = _DLC_RX.sub("", v)
        games += [_VERSION[m.group(1).lower()] for m in _VERSION_RX.finditer(v)]
    return list(dict.fromkeys(games)), list(dict.fromkeys(dlc))


# --- free text: distinctive names and two-version titles only
_TITLES: dict[str, list[str]] = {
    "red-blue": ["Red and Blue", "Red, Blue", "Red/Blue", "Pokémon Red", "Pokémon Blue"],
    "yellow": ["Pokémon Yellow"],
    "gold-silver": ["Gold and Silver", "Gold, Silver", "Gold/Silver", "Pokémon Gold", "Pokémon Silver"],
    "crystal": ["Pokémon Crystal", "Silver, and Crystal", "Silver and Crystal"],
    "ruby-sapphire": ["Ruby and Sapphire", "Ruby, Sapphire", "Ruby/Sapphire", "Pokémon Ruby", "Pokémon Sapphire"],
    "emerald": ["Pokémon Emerald", "Sapphire, and Emerald", "Sapphire and Emerald"],
    "firered-leafgreen": ["FireRed", "LeafGreen"],
    "diamond-pearl": ["Diamond and Pearl", "Diamond, Pearl", "Diamond/Pearl", "Pokémon Diamond", "Pokémon Pearl"],
    "platinum": ["Pokémon Platinum", "Pearl, and Platinum", "Pearl and Platinum"],
    "heartgold-soulsilver": ["HeartGold", "SoulSilver"],
    "black-white": ["Black and White", "Black/White", "Pokémon Black", "Pokémon White"],
    "black-2-white-2": ["Black 2", "White 2"],
    "x-y": ["X and Y", "X/Y", "Pokémon X", "Pokémon Y"],
    "omega-ruby-alpha-sapphire": ["Omega Ruby", "Alpha Sapphire"],
    "sun-moon": ["Sun and Moon", "Sun, Moon", "Sun/Moon", "Pokémon Sun", "Pokémon Moon"],
    "ultra-sun-ultra-moon": ["Ultra Sun", "Ultra Moon"],
    "lets-go-pikachu-lets-go-eevee": ["Let's Go, Pikachu", "Let's Go, Eevee", "Let's Go Pikachu", "Let's Go Eevee"],
    "sword-shield": ["Sword and Shield", "Sword/Shield", "Pokémon Sword", "Pokémon Shield", "Isle of Armor", "Crown Tundra"],
    "brilliant-diamond-shining-pearl": ["Brilliant Diamond", "Shining Pearl"],
    "legends-arceus": ["Legends: Arceus"],
    "scarlet-violet": ["Scarlet and Violet", "Scarlet/Violet", "Pokémon Scarlet", "Pokémon Violet", "Teal Mask", "Indigo Disk"],
    "legends-za": ["Legends: Z-A", "Mega Dimension"],
    "champions": ["Pokémon Champions"],
}
_TITLES["heartgold-soulsilver"].append("Pokéwalker")
# Abbreviations the wikis use ("introduced in B2W2"); matched case-sensitively, so "sv" or "sm" in words don't count.
_ABBR = {"RBY": ["red-blue", "yellow"], "GSC": ["gold-silver", "crystal"], "RSE": ["ruby-sapphire", "emerald"],
         "FRLG": ["firered-leafgreen"], "DPPt": ["diamond-pearl", "platinum"], "DP": ["diamond-pearl"],
         "HGSS": ["heartgold-soulsilver"], "BW": ["black-white"], "B2W2": ["black-2-white-2"], "BW2": ["black-2-white-2"],
         "XY": ["x-y"], "ORAS": ["omega-ruby-alpha-sapphire"], "SM": ["sun-moon"], "USUM": ["ultra-sun-ultra-moon"],
         "LGPE": ["lets-go-pikachu-lets-go-eevee"], "SwSh": ["sword-shield"], "BDSP": ["brilliant-diamond-shining-pearl"],
         "PLA": ["legends-arceus"], "SV": ["scarlet-violet"], "PLZA": ["legends-za"]}
_ABBR_RX = re.compile(r"(?<![\w-])(" + "|".join(sorted(_ABBR, key=len, reverse=True)) + r")(?![\w-])")
# Places that name a game's setting, used only when nothing else in the text does ("the Gym of Artazon ... Paldea").
_PLACES = {"Paldea": ["scarlet-violet"], "Kitakami": ["scarlet-violet"], "Blueberry Academy": ["scarlet-violet"],
           "Terarium": ["scarlet-violet"], "Galar": ["sword-shield"], "Alola": ["sun-moon", "ultra-sun-ultra-moon"],
           "Hisui": ["legends-arceus"], "Lumiose City": ["x-y", "legends-za"], "Unova": ["black-white", "black-2-white-2"],
           "Kalos": ["x-y"], "Sinnoh": ["diamond-pearl", "platinum", "brilliant-diamond-shining-pearl"],
           "Hoenn": ["ruby-sapphire", "emerald", "omega-ruby-alpha-sapphire"], "Johto": ["gold-silver", "crystal", "heartgold-soulsilver"],
           "Kanto": ["red-blue", "yellow", "firered-leafgreen", "lets-go-pikachu-lets-go-eevee"],
           "Orre": [], "Fiore": [], "Almia": [], "Oblivia": [], "Ransei": []}  # spin-off regions: no core game
_PLACE_RX = re.compile(r"\b(" + "|".join(sorted(_PLACES, key=len, reverse=True)) + r")\b")
_TITLE = {_norm(t).lower(): g for g, ts in _TITLES.items() for t in ts}
_TITLE_RX = _rx([_norm(t) for t in _TITLE])
ROMAN = {"I": 1, "II": 2, "III": 3, "IV": 4, "V": 5, "VI": 6, "VII": 7, "VIII": 8, "IX": 9}
_NUM = r"(IX|VIII|VII|VI|IV|V|III|II|I|[1-9])"
# "Generation III-V", "Gen 4 to 6", "Generation I to Generation III", "Generation VI onward", "Gen VII+"
_GEN_RX = re.compile(r"\b(?:Generation|Gen\.?)\s+" + _NUM + r"\b(?:\s*(?:-|–|to|through)\s*(?:(?:Generation|Gen\.?)\s+)?" + _NUM + r"\b|"
                     r"(\+|\s+(?:onwards?|and (?:later|beyond|on)|or later)))?")


def _gen_no(s: str) -> int:
    return int(s) if s.isdigit() else ROMAN[s]


def mentions(text: str) -> tuple[list[str], list[str]]:
    """(game ids, gens) named in free text; "Generation III-V" counts 3, 4 and 5."""
    t = _norm(text)
    games = [_TITLE[m.group(1).lower()] for m in _TITLE_RX.finditer(t)]
    games += [g for m in _ABBR_RX.finditer(t) for g in _ABBR[m.group(1)]]
    gens: set[int] = {GEN_OF[g] for g in games}
    for m in _GEN_RX.finditer(t):
        a = _gen_no(m.group(1))
        b = _gen_no(m.group(2)) if m.group(2) else 9 if m.group(3) else a
        gens.update(range(min(a, b), max(a, b) + 1))
    if not games and not gens:  # last resort: the region or place the text is set in
        games = [g for m in _PLACE_RX.finditer(t) for g in _PLACES[m.group(1)]]
        gens = {GEN_OF[g] for g in games}
    return list(dict.fromkeys(games)), [str(g) for g in sorted(gens)]


_SIGNAL_RX = {d: re.compile(r"(?<![\w-])(?:" + "|".join(re.escape(x) for x in xs) + r")(?![\w-])") for d, xs in DLC_SIGNALS.items()}
_UMBRELLA_RX = re.compile(r"(?<![\w-])(" + "|".join(map(re.escape, UMBRELLA)) + r")(?![\w-])")


def dlc_mentions(text: str, games: list[str]) -> list[str]:
    """DLCs a text is (partly) about, for documents of the DLC's game (or of every game): Mission (Legends: Z-A)
    naming the Mega Dimension, Kubfu's dossier naming the Isle of Armor. Generous on purpose, like `games`."""
    t = _norm(text)
    out = [d for m in _UMBRELLA_RX.finditer(t) for d in UMBRELLA[m.group(1)]]
    out += [d for d, rx in _SIGNAL_RX.items() if rx.search(t)]
    ok = set(games)
    return [d for d in dict.fromkeys(out) if ALL in ok or DLC[d] in ok]


def finish(games: list[str], gens: list[str] | set[str], regions: list[str] | None = None) -> dict[str, list[str]]:
    """The standard fields, with the sentinels: every gen -> ["all"], every core game -> ["all"], nothing -> ["unknown"]."""
    games = [g for g in ALL_GAMES if g in set(games)]  # game order, not discovery order
    gens = sorted({str(g) for g in gens} | {str(GEN_OF[g]) for g in games}, key=int)
    regions = list(dict.fromkeys(regions or [REGION_OF[g] for g in games if REGION_OF[g] != UNKNOWN]))
    core = [g for g in ALL_GAMES if g != "champions"]
    return {"games": [ALL] if set(core) <= set(games) else games or [UNKNOWN],
            "gens": [ALL] if gens == ALL_GENS else gens or [UNKNOWN],
            "regions": [ALL] if set(REGIONS[:10]) <= set(regions) else regions or [UNKNOWN]}  # kitakami is a sub-region


def fill(games: list[str], gens) -> list[str]:
    """Games for a set of gens: per gen, the games already named; a gen with none named gets all its games
    ("Generation VI onward" -> X/Y ... Scarlet/Violet; Dynamax, named with Sword and Shield, stays Sword/Shield)."""
    named = set(games)
    out = list(games)
    for gen in {int(g) for g in gens if str(g).isdigit()}:
        own = [g for g, n, _, _ in GAMES if n == gen and g != "champions"]
        if not named & set(own):
            out += own
    return out


# The games a Smogon generation's formats are played on (its flagship pair and their third version or remake).
SMOGON_GAMES = {1: ["red-blue", "yellow"], 2: ["gold-silver", "crystal"], 3: ["ruby-sapphire", "emerald", "firered-leafgreen"],
                4: ["diamond-pearl", "platinum", "heartgold-soulsilver"], 5: ["black-white", "black-2-white-2"],
                6: ["x-y", "omega-ruby-alpha-sapphire"], 7: ["sun-moon", "ultra-sun-ultra-moon"], 8: ["sword-shield"],
                9: ["scarlet-violet"]}


def smogon_games(fmt: str) -> tuple[list[str], list[str]]:
    """(games, gens) for a Smogon format: "gen4ou" -> DPPt/HGSS; "gen8bdspou" -> BDSP; "gen7letsgoou" -> Let's Go."""
    m = re.match(r"gen([1-9])", fmt)
    if fmt.startswith("champions"):
        return ["champions"], ["9"]
    if not m:
        return [], []
    gen = int(m.group(1))
    if "bdsp" in fmt:
        return ["brilliant-diamond-shining-pearl"], [str(gen)]
    if "letsgo" in fmt:
        return ["lets-go-pikachu-lets-go-eevee"], [str(gen)]
    return SMOGON_GAMES[gen], [str(gen)]


def games_of_gens(gens) -> list[str]:
    want = {int(g) for g in gens if str(g).isdigit()}
    return [g for g, gen, _, _ in GAMES if gen in want and g != "champions"]
