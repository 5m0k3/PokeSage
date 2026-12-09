"""Bulbapedia's data-table templates (wild encounters, trainers, item lists, shops) -> Markdown tables.

Each table is a run of template calls: {{Catch/header}} {{Catch/entry1|...}} ... {{Catch/footer}}.
The templates' sources are part of the raw snapshot (group "template"), so the calls are expanded
with pokesage/kb/expand.py, exactly as the wiki expands them, then rendered as one table.

Two adjustments, both about pictures (rule R3, pictures become words):
  - in header templates, an icon that names a column ("[[File:Clear icon SwSh.png|30px|Clear|...]]",
    the weather and time-of-day columns) becomes its caption, so the column keeps its name;
  - sprite templates ({{MSP/3|016|Pidgey}}) go: the Pokémon's name is already in the next cell.
"""

from __future__ import annotations

import re

from pokesage.ingest.common import log

from .expand import SPRITES, Expander, flatten_nested_tables, tidy_tables, unwrap_boxes

# Templates expanded from source. Everything else stays a call for the Markdown renderer.
TABLE_TEMPLATE = re.compile(r"(?i)^(catch|trainerentry|trainerheader|trainerfooter|trainerdiv|itemlist|itlisth|itlistfoot|"
                            r"shopitem|shoprow|shop|shopfooter|fashion|clothing|shopdec|shopmon|pokéwalkerarea|"
                            r"pokéwalkeritem|tutormv|movelist|routelist|johtosafarizone|johtosafarizoneb\d|print|elt|"
                            r"eltb\d?|elt2|game2|game3|2v2|3v2|tmtable|hmtable|gdis)(/|$)")
# Shop, Shoprow and Shopfooter only lay items out in two columns (left/right means nothing), so they are
# replaced by a captioned list; each item ({{Shopitem}}: name, price in its currency, note) still expands
# from its own source. The marker check warns if Bulbapedia changes these templates.
SHOP_LAYOUT = {"Shop": ("{{{1|Left clerk}}}", "\n{{#if:{{{1|Left clerk}}}|'''{{{1|Left clerk}}}'''}}\n"),
               "Shoprow": ("{{{2|}}}", "\n* {{{1|}}}\n* {{{2|}}}"),
               "Shopfooter": ("|}", "")}
# Row and cell templates missing from the snapshot, written from their calls: each one emits table
# cells, so left unexpanded their values ran into the cell before ("Transform Normal Status", petting
# preferences as one line of names). The sprite and bag-icon columns stay empty (pictures go, rule R3).
# shortcut: hand-written from call parameters; add these titles to configs/ingest.yaml on the next ingest.
LOCAL_TEMPLATES = {
    "Typetable": '| colspan="{{{colspan|1}}}" | {{{1|???}}}{{{note|}}}',
    "Statustable": "| {{#if:{{{2|}}}|{{{2}}}|{{{1|???}}}}}",
    "Gentable": "| {{{1|}}}",
    "Lop/Petting": "|-\n| {{{1|}}}\n| \n| {{{2|}}}{{#if:{{{form|}}}| ({{{form}}})}}\n| {{{3|}}}\n| {{{4|}}}\n| {{{5|}}}",
    "Hexlist": "|-\n| {{{3|}}}\n| {{{2|}}}\n| \n| [[{{{1|}}}]]\n| \n| {{{7|}}}",
    # (#if trims its branches, so spaces sit outside it.)
    # Regional Pokédex lists on game and DLC pages: {{rdexh|kitakami|kitakami|K}} opens the table, one
    # {{rdex|18|0023|Ekans|1|Poison}} per Pokémon (regional no., National no., name, type count, types), then "|}".
    "Rdexh": "{|\n! Regional # !! National # !! Pokémon !! Type",  # the text above names the dex
    "Rdex": "|-\n| {{{1|}}}\n| {{{2|}}}\n| {{{3|}}} {{#if:{{{form|}}}|({{{form}}})}}\n| {{{5|}}}{{#if:{{{6|}}}|/}}{{{6|}}}",
    # A game page's TM-compatibility list: {{Moveentrytm|0246|Larvitar|2|Rock|Ground}} (no., name, type count, types)
    "Moveentrytm": "|-\n| {{{1|}}}\n| {{{2|}}} {{#if:{{{form|}}}|({{{form}}})}}\n| {{{4|}}}{{#if:{{{5|}}}|/}}{{{5|}}}",
    "TM2": "TM{{{1|}}}",
}
CELL_CALL = re.compile(r"(?im)(?<=[^\s|])[ \t]*\|?[ \t]*(\{\{\s*(?:typetable|statustable|gentable)\s*\|)")
FILE = re.compile(r"\[\[(?:File|Image):([^\[\]]*)\]\]", re.I)
OPTION = re.compile(r"(?i)^\s*(\d*x?\d+px|link=.*|alt=.*|upright.*|left|right|center|centre|none|thumb.*|frame.*|border|baseline|middle|top|bottom|class=.*)\s*$")


def file_caption(m: re.Match[str]) -> str:
    if "{{{" in m.group(1):  # a picture named from parameters (TMtable/header's sprite): leave it, the renderer drops it
        return m.group(0)
    parts = m.group(1).split("|")[1:]
    caption = [p for p in parts if p.strip() and not OPTION.match(p)]
    return caption[-1].strip() if caption else ""


def close_tables(text: str) -> str:
    """Close tables left open before the next heading or the end, as MediaWiki does silently (a page that
    forgets an item list's footer); the parser we use can't read an unclosed table at all."""
    out, depth = [], 0
    for line in text.split("\n"):
        st = line.lstrip()
        if re.match(r"=+[^=]", st) and st.rstrip().endswith("=") and depth:
            out += ["|}"] * depth
            depth = 0
        depth += st.startswith("{|")
        depth -= st.startswith("|}") and depth > 0
        out.append(line)
    return "\n".join(out + ["|}"] * depth)


class WikiTables:
    def __init__(self, templates: dict[str, str]):
        """templates: 'Template:Catch/entry1' -> source, for every template page in the snapshot."""
        src = {}
        for title, text in templates.items():
            name = title.removeprefix("Template:")
            if TABLE_TEMPLATE.match(name):
                if re.search(r"(?i)header|itlisth|/h$", name):
                    text = FILE.sub(file_caption, text)
                if name in SHOP_LAYOUT:
                    marker, layout = SHOP_LAYOUT[name]
                    if marker not in text:
                        log.warning("tables: Template:%s changed; check the shop-list patch", name)
                    text = layout
                src[name] = text
        src = {**LOCAL_TEMPLATES, **src}  # a real source, once ingested, wins
        self.ex = Expander(src)
        self.names = re.compile(r"\{\{\s*(?:" + "|".join(re.escape(n).replace(r"\ ", r"[ _]") for n in sorted(src, key=len, reverse=True))
                                + r")\s*[|}]", re.I) if src else None

    def prepare(self, wikitext: str) -> str:
        """Expand the table templates in a page (quick no-op for pages without any)."""
        wikitext = SPRITES.sub("", wikitext)  # "{{MSP/9|0261|Poochyena}} Poochyena Fang": the name follows the sprite
        if not self.names or not self.names.search(wikitext):
            return close_tables(unwrap_boxes(wikitext))
        # A cell template called mid-row ("| 709 || {{m|Accelerock}} |{{typetable|Rock}} {{statustable|Physical}} || ✔")
        # starts its own line, so the cell it emits is a cell (before, "Rock | Physical" ran into the move's cell).
        wikitext = CELL_CALL.sub(r"\n\1", wikitext)
        # Boxes go before expansion, while their cell lines still read "|{{Catch/header|...}}".
        text = SPRITES.sub("", self.ex.expand(unwrap_boxes(wikitext)))
        text = re.sub(r"\{\{\s*male\s*\}\}", " ♂", re.sub(r"\{\{\s*female\s*\}\}", " ♀", text, flags=re.I), flags=re.I)
        # A table opened or closed mid-line ("| width=50% | {| class=..." in shops) starts its own line,
        # so the parser and the nested-table flattener see it (before, it leaked out as text).
        text = re.sub(r"(?m)^([|!*#][^\n]*?)[ \t]*(\{\|)", r"\1\n\2", text)
        text = re.sub(r"(?m)(\S)[ \t]*(\|\})[ \t]*$", r"\1\n\2", text)
        # MediaWiki closes an unclosed bold (''') at the end of its line; the parser we use doesn't, and an
        # open bold in one item-list cell swallowed every row after it.
        lines = []
        for line in text.split("\n"):
            bare = line.replace("'''''", "")  # bold + italic together
            bold = len(re.findall(r"(?<!')'''(?!')", bare))
            italic = len(re.findall(r"(?<!')''(?!')", bare))  # also: "(hidden)''" in Mount Coronet's item list
            lines.append(line + ("'''" if bold % 2 else "") + ("''" if italic % 2 else ""))
        text = flatten_nested_tables(close_tables("\n".join(lines)))
        text = re.sub(r"\(-(?=[A-Z])", "(", text)  # rdex forms are written "-Alola": "Sandshrew (Alola)"
        return re.sub(r"(?m)^\*[ \t]*\n", "", text)  # empty shop slots

    @staticmethod
    def finish(md: str) -> str:
        return tidy_tables(md)
