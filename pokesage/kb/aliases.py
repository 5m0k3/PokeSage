"""What players call each Pokémon, for the dossiers' "Also known as" line and the index.

Sources: Showdown's alias table ("ttar" -> Tyranitar, "landot" -> Landorus-Therian) plus spelling variants
of the official names ("Flabebe", "Farfetchd", "Nidoran F") and Showdown's form names ("Charizard-Mega-X").

Showdown's table also holds the Japanese names in romaji ("bangirasu", "rizaado"), about half of it. The
use case is English, so those are dropped: an alias is Japanese when it spells a PokeAPI Japanese name,
transliterated here the way Showdown writes it (long vowels doubled, ッ doubling the next consonant).
"""

from __future__ import annotations

import csv
import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

_KANA = "アイウエオカキクケコサシスセソタチツテトナニヌネノハヒフヘホマミムメモヤユヨラリルレロワヲンガギグゲゴザジズゼゾダヂヅデドバビブベボパピプペポヴ"
_ROMA = ("a i u e o ka ki ku ke ko sa shi su se so ta chi tsu te to na ni nu ne no ha hi fu he ho ma mi mu me mo ya yu yo "
         "ra ri ru re ro wa wo n ga gi gu ge go za ji zu ze zo da ji zu de do ba bi bu be bo pa pi pu pe po vu").split()
KANA = dict(zip(_KANA, _ROMA))
SMALL = {"ャ": "ya", "ュ": "yu", "ョ": "yo", "ァ": "a", "ィ": "i", "ゥ": "u", "ェ": "e", "ォ": "o"}


def romaji(name: str, full_vowels: bool = False) -> str:
    """Katakana (or hiragana) -> Showdown-style romaji id: リザードン -> rizaadon, ピカチュウ -> pikachuu.
    full_vowels: read small vowels as full ones, Showdown's other spelling (チオンジェン -> chionjien, not chionjen)."""
    name = unicodedata.normalize("NFKC", name)
    name = "".join(chr(ord(c) + 96) if "ぁ" <= c <= "ゖ" else c for c in name)  # hiragana -> katakana
    out, double = "", False
    for c in name:
        if c == "ッ":  # small tsu: the next consonant is doubled (っち -> "tchi")
            double = True
        elif c == "ー":  # long-vowel mark: the vowel again
            out += out[-1] if out and out[-1] in "aeiou" else ""
        elif c in SMALL:  # small kana join the syllable before: シャ -> sha, キュ -> kyu, フィ -> fi
            v = SMALL[c]
            if v[0] == "y" and out.endswith(("shi", "chi", "ji")):
                out = out[:-1] + v[1:]
            elif v[0] == "y" and out.endswith("i"):
                out = out[:-1] + v
            elif v[0] != "y" and out and out[-1] in "aeiou" and not full_vowels and out[-1] != v:
                out = out[:-1] + v
            else:
                out += v
        elif c in KANA:
            r = KANA[c]
            if double:
                out += "t" if r.startswith("ch") else r[0]
                double = False
            out += r
        elif c.isascii():
            out += c.lower()
    return re.sub(r"[^a-z0-9]", "", out)


def to_id(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", unicodedata.normalize("NFKD", name.lower()).encode("ascii", "ignore").decode())


def japanese_ids(species_names_csv: Path) -> set[str]:
    """Every Japanese Pokémon name as Showdown would spell it: transliterated katakana (language 1), PokeAPI's own
    romaji (language 2), and the n -> m spelling before b/p (ナンバ: "namba" or "nanba")."""
    ids: set[str] = set()
    with open(species_names_csv, encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            if r["local_language_id"] == "1":
                for t in (romaji(r["name"]), romaji(r["name"], full_vowels=True)):
                    ids |= {t, re.sub(r"n(?=[bp])", "m", t)}
            elif r["local_language_id"] == "2":
                ids.add(to_id(r["name"]))
    return ids - {""}


def is_japanese(alias: str, jp: set[str]) -> bool:
    """The alias spells a Japanese name, possibly with a one-letter form suffix (Mega X/Y, female/male)."""
    return alias in jp or (alias[-1:] in "xyfm" and alias[:-1] in jp and len(alias) > 4)


def variants(name: str) -> list[str]:
    """Other spellings of an official name: "Flabébé" -> Flabebe, "Farfetch'd" -> Farfetchd, "Nidoran♀" -> Nidoran F."""
    out = [name.replace("♀", " F").replace("♂", " M") if name[-1:] in "♀♂" else name]
    out.append(unicodedata.normalize("NFKD", out[0]).encode("ascii", "ignore").decode())
    out.append(re.sub(r"[.'’:]", "", out[-1]).replace("  ", " "))
    return [v for v in dict.fromkeys(out) if v and v != name]


class Aliases:
    """National dex number -> {form name: [aliases]}, built from Showdown's tables (all generations)."""

    def __init__(self, showdown_dir: Path, pokeapi_csv: Path):
        num: dict[str, int] = {}
        self.forms: dict[int, list[str]] = defaultdict(list)
        for g in range(1, 10):
            for s in json.loads((showdown_dir / f"gen{g}" / "species.json").read_text()):
                if s["name"] not in num and s["num"] > 0:
                    num[s["name"]] = s["num"]
                    self.forms[s["num"]].append(s["name"])
        table = json.loads((showdown_dir / "aliases.json").read_text())
        for a, t in table.pop("default", {}).items():  # the JS export left the same map under "default"
            table.setdefault(a, t)
        jp = japanese_ids(pokeapi_csv / "pokemon_species_names.csv")
        self.by_num: dict[int, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
        self.kept = self.dropped = 0
        for a, target in sorted(table.items()):
            if target not in num:
                continue  # a move, item, ability or format
            if is_japanese(a, jp):
                self.dropped += 1
                continue
            self.kept += 1
            self.by_num[num[target]][target].append(a)

    def for_species(self, ndex: int, name: str) -> tuple[list[str], str]:
        """(flat alias list for the front matter, the "Also known as" line). Showdown aliases are ids ("landot")."""
        forms = self.forms.get(ndex, [])
        base = forms[0] if forms else name
        groups: dict[str, list[str]] = {base: variants(name), **{f: [] for f in forms[1:]}}
        for target, al in self.by_num.get(ndex, {}).items():
            groups.setdefault(target, []).extend(al)
        head = groups.pop(base)
        flat = list(dict.fromkeys(head + [x for f, al in groups.items() for x in (f, *al)]))
        parts = [", ".join(head)] * bool(head) + [f"{f}: {', '.join(al)}" if al else f for f, al in groups.items()]
        return flat, " · ".join(parts)
