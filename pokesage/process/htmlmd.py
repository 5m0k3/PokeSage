"""HTML -> Markdown for Serebii pages and Smogon analyses (Python's own html.parser, no new dependency).

The rules mirror the wikitext renderer's (pokesage/kb/wikitext.py):
  - headings, paragraphs, lists, bold/italic become Markdown;
  - tables stay tables (colspan/rowspan expanded); a row with one full-width cell is a
    caption and starts a new table; a table holding other tables is layout, so its
    cells are written out as blocks instead of a grid;
  - pictures that carry meaning become words: a type icon (/type/fire.gif) -> "Fire",
    a category icon -> "Physical", a Pokémon sprite (/icon/025.png) -> "Pikachu". An
    icon is only used when its cell has no text, so "[sprite] Pikachu" isn't doubled;
  - scripts, styles, forms and ad slots are dropped.
"""

from __future__ import annotations

import re
from html.parser import HTMLParser
from typing import Callable

VOID = {"br", "img", "hr", "meta", "link", "input", "col", "area", "base", "source", "wbr"}
SKIP = {"script", "style", "noscript", "iframe", "form", "select", "option", "button", "svg", "head", "textarea"}
BLOCK = {"p", "div", "ul", "ol", "li", "table", "h1", "h2", "h3", "h4", "h5", "h6", "tr", "main", "section", "center",
         "blockquote", "pre", "hr", "dl", "dt", "dd"}
CATEGORY = {"physical": "Physical", "special": "Special", "other": "Status", "status": "Status"}
# Alt texts that only say "a picture is here" (Serebii's alt="Photo"): never written as text.
GENERIC_ALT = re.compile(r"(?i)image|picture|icon|sprite|photo|screenshot|pic|\W*")


class Node:
    __slots__ = ("tag", "attrs", "children", "parent")

    def __init__(self, tag: str, attrs: dict[str, str], parent: "Node | None"):
        self.tag, self.attrs, self.children, self.parent = tag, attrs, [], parent

    def find_all(self, tag: str) -> list["Node"]:
        out = []
        for c in self.children:
            if isinstance(c, Node):
                if c.tag == tag:
                    out.append(c)
                out += c.find_all(tag)
        return out


class _Builder(HTMLParser):
    """A forgiving tree builder: unclosed <p>/<td>/<li> are closed by the next sibling or the parent's end."""

    AUTO_CLOSE = {"p": {"p", "div", "table", "ul", "ol", "h1", "h2", "h3", "h4", "h5", "h6"},
                  "li": {"li"}, "td": {"td", "th", "tr"}, "th": {"td", "th", "tr"}, "tr": {"tr"},
                  "dt": {"dt", "dd"}, "dd": {"dt", "dd"}, "option": {"option"}}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.root = Node("root", {}, None)
        self.cur = self.root

    def handle_starttag(self, tag, attrs):
        while self.cur.tag in self.AUTO_CLOSE and tag in self.AUTO_CLOSE[self.cur.tag]:
            self.cur = self.cur.parent
        node = Node(tag, {k: v or "" for k, v in attrs}, self.cur)
        self.cur.children.append(node)
        if tag not in VOID:
            self.cur = node

    def handle_startendtag(self, tag, attrs):
        self.cur.children.append(Node(tag, {k: v or "" for k, v in attrs}, self.cur))

    def handle_endtag(self, tag):
        n = self.cur
        while n is not None and n.tag != tag:
            n = n.parent
        if n is not None and n.parent is not None:  # ignore stray end tags
            self.cur = n.parent

    def handle_data(self, data):
        self.cur.children.append(data)


def parse(html: str) -> Node:
    b = _Builder()
    b.feed(html)
    b.close()
    return b.root


class Renderer:
    def __init__(self, icon_name: Callable[[str], str] | None = None, base_heading: int = 1,
                 head: Callable[["Node"], bool] | None = None):
        self.icon_name = icon_name or (lambda src: "")
        self.base = base_heading
        self.head = head or (lambda td: td.tag == "th")  # is this cell a header cell? (Serebii also uses classes)

    # ---------------------------------------------------------- inline text
    def inline(self, node, in_cell: bool = False) -> str:
        if isinstance(node, str):
            return node
        t = node.tag
        if t in SKIP or node.attrs.get("id", "").startswith("nn_"):
            return ""
        if t == "br":
            return "\n"
        if t == "img":
            return self.image(node)
        inner = "".join(self.inline(c, in_cell) for c in node.children)
        if t in ("b", "strong") and inner.strip():
            return f"**{inner.strip()}**"
        if t in ("i", "em") and inner.strip():
            return f"*{inner.strip()}*"
        if t == "sup" and re.search(r"[A-Za-z]", inner):
            return f" ({inner.strip()})"
        if t == "table" and in_cell:  # a small table in a cell (form pictures with captions): its texts, one per line
            return "\n" + "\n".join(dict.fromkeys(v for r in _grid(self.rows(node)) for v in r if v)) + "\n"
        if t == "table":
            return "\n" + self.table(node) + "\n"
        if t in BLOCK and not in_cell:
            return "\n" + inner + "\n"
        if t in ("li", "p", "div", "tr") and in_cell:
            return "\n" + inner + "\n"
        return inner

    def image(self, img: Node) -> str:
        src = img.attrs.get("src", "")
        m = re.search(r"/type/(\w+)\.(?:gif|png)$", src)
        if m:
            name = m.group(1).lower()
            return CATEGORY.get(name) or name.capitalize()
        alt = img.attrs.get("alt", "").strip()
        alt = re.sub(r"(?i)\s+(image|picture|sprite|icon)$", "", alt)  # "Chikorita Image" -> "Chikorita"
        if alt and not GENERIC_ALT.fullmatch(alt):
            return alt
        return self.icon_name(src)

    # ---------------------------------------------------------- tables
    def cell(self, td: Node) -> str:
        """One cell as one line. Icons only count when the cell has no text of its own."""
        # Images are set aside at any depth: an icon inside a link (<a><img alt="Plusle"></a>) isn't the cell's own text.
        text_only = self._without_images(td) if not any(_text(t) for t in td.find_all("table")) else None
        if text_only is not None and _has_text(text_only, ignore_images=True):
            raw = self._without_images(td)
        else:
            raw = "".join(self.inline(c, True) for c in td.children)
        lines = [" ".join(l.split()) for l in raw.split("\n")]
        lines = [l for l in lines if l]
        # A bold label line ("**Shop**", "**Attacks**:") owns the lines after it, up to the next label:
        # "**Attacks**:", "Curse", "Flame Wheel" -> "Attacks: Curse, Flame Wheel". A label with nothing after it goes.
        out: list[str] = []
        label, items = "", []

        empty_labels: list[str] = []

        def close():
            if label and items:
                out.append(f"{label}: {', '.join(items)}")
            elif label:
                empty_labels.append(label)
            else:
                out.extend(items)

        for l in lines:
            m = re.fullmatch(r"\*\*([^*]+)\*\*\s*:?", l)
            if m:
                close()
                label, items = m.group(1).strip().rstrip(":"), []
            else:
                items.append(l)
        close()
        if not out and len(empty_labels) == 1:  # the cell is only bold text ("**30%**", a column header): keep it
            out = empty_labels  # (several bare labels, "Battle Type" + "Items" with no values, print nothing)
        return "; ".join(out).replace("|", "\\|")

    def _without_images(self, node) -> str:
        if isinstance(node, str):
            return node
        if node.tag == "img":
            # Next to text, keep icons that are data rather than a picture of the named thing: type and
            # category icons ("[Fire] 90"), and labelled markers such as "Plus Move" or "Mastery".
            src = node.attrs.get("src", "")
            if "/type/" in src:
                return self.image(node) + " "
            sprite = re.search(r"(pokemon|icon|sprites|evo|itemdex)/|/\d+(-\w+)?\.(png|gif|jpg)$", src)
            alt = node.attrs.get("alt", "").strip()
            return f"({alt}) " if alt and not sprite and len(alt) < 30 and not GENERIC_ALT.fullmatch(alt) else ""
        if node.tag == "br":
            return "\n"
        if node.tag in SKIP:
            return ""
        inner = "".join(self._without_images(c) for c in node.children)
        if node.tag in ("b", "strong") and inner.strip():
            return f"**{inner.strip()}**"
        if node.tag in ("li", "p", "div", "tr"):
            return "\n" + inner + "\n"
        return inner

    def rows(self, table: Node) -> list[list[tuple[str, int, int]]]:
        rows = []
        for tr in _own(table, "tr"):
            cells = []
            for td in tr.children:
                if isinstance(td, Node) and td.tag in ("td", "th"):
                    cs = int(td.attrs.get("colspan", "1")) if td.attrs.get("colspan", "1").isdigit() else 1
                    rs = int(td.attrs.get("rowspan", "1")) if td.attrs.get("rowspan", "1").isdigit() else 1
                    cells.append((self.cell(td), max(cs, 1), max(rs, 1)))
            rows.append(cells)
        return rows

    def _cells(self, tr: Node) -> list[Node]:
        return [td for td in tr.children if isinstance(td, Node) and td.tag in ("td", "th")]

    def _head_rows(self, table: Node) -> int:
        """Leading rows made only of header cells (0 if the table has no header)."""
        n = 0
        trs = _own(table, "tr")
        for k, tr in enumerate(trs):
            cells = self._cells(tr)
            if not (cells and all(self.head(td) for td in cells)) or (k and len(cells) == 1):
                break  # a single header cell under the header is a caption ("Paldea"), not another header row
            n += 1
        return n

    def _is_data(self, table: Node) -> bool:
        """A table of things: a header row, then a row without whole tables in it. Small captioned tables in its
        cells (a Pokémon's form pictures) don't make it a layout table."""
        trs = _own(table, "tr")
        return self._head_rows(table) > 0 and len(trs) > 1 and \
            not any(_text(x) and not _one_row(x) for td in self._cells(trs[1]) for x in td.find_all("table"))

    def table(self, table: Node) -> str:
        if _is_layout(table, self._is_data(table)):
            # Layout: cells hold whole tables. Write each cell's content as blocks, in order.
            parts = []
            for tr in _own(table, "tr"):
                for td in tr.children:
                    if isinstance(td, Node) and td.tag in ("td", "th"):
                        parts.append(self.blocks(td))
            return "\n\n".join(p for p in parts if p.strip())
        grid = _grid(self.rows(table))
        if not grid:
            return ""
        head_n = self._head_rows(table)
        if head_n > 1:  # stacked header rows ("X" | "Y" over "*4" | "*1"): one header
            stack = [[h[i] if i < len(h) else "" for h in grid[:head_n]] for i in range(max(len(h) for h in grid[:head_n]))]
            labels = [[x for x in col if x] for col in stack]
            low = [ls[-1] if ls else "" for ls in labels]
            # The lowest label names the column; one repeated under different groups keeps its group ("X *4", "Y *4").
            grid = [[f"{ls[0]} {lo}" if low.count(lo) > 1 and ls and ls[0] != lo else lo for ls, lo in zip(labels, low)]] \
                + grid[head_n:]
        header_row = grid[0] if head_n else None
        width = max(len(r) for r in grid)
        segments: list[tuple[str, list[list[str]]]] = [("", [])]
        for r in grid:
            vals = [v for v in r if v]
            if width > 1 and len(r) == width and r[0] and all(v == r[0] for v in r):  # one cell spanning the table: a caption
                segments.append((vals[0], []))
            elif vals:
                segments[-1][1].append(r + [""] * (width - len(r)))
        if header_row:
            header_row = header_row + [""] * (width - len(header_row))
            if len(segments) > 1 and segments[0][1] == [header_row]:
                segments[0] = ("", [])  # the header only: it goes over each captioned part below (Paldea, ...)
            segments = [segments[0]] + [(c, rs if not rs or rs[0] == header_row else [header_row] + rs) for c, rs in segments[1:]]
        out = []
        for caption, rows in segments:
            if caption:
                out.append(f"**{caption.strip('*')}**")
            if not rows:
                continue
            if len(rows) > 2 and all(a == b for a, b in zip(rows[0], rows[1]) if a):
                rows = rows[1:]  # a row of sprite names over the same names in text (a trainer's team)
            body = rows[1:] or rows
            keep = [i for i in range(width) if any(r[i] for r in body)]  # drop columns that were only pictures ("Picture")
            keep = dedupe_columns([[r[i] for i in keep] for r in body], keep)
            rows = [[r[i] for i in keep] for r in rows]
            if len(keep) == 1:
                out.append("\n".join(f"- {r[0]}" for r in rows))
            elif len(rows) == 1:
                out.append(" · ".join(x for x in rows[0] if x))
            else:
                out.append("\n".join(["| " + " | ".join(rows[0]) + " |", "|" + "---|" * len(keep)]
                                     + ["| " + " | ".join(r) + " |" for r in rows[1:]]))
        return "\n\n".join(out)

    # ---------------------------------------------------------- blocks
    def blocks(self, node: Node) -> str:
        out: list[str] = []
        buf: list[str] = []

        def flush():
            text = " ".join("".join(buf).split()) if "\n" not in "".join(buf) else \
                "\n".join(" ".join(l.split()) for l in "".join(buf).split("\n"))
            if text.strip():
                out.append(text.strip())
            buf.clear()

        for c in node.children:
            if isinstance(c, str):
                buf.append(c)
                continue
            t = c.tag
            if t in SKIP or c.attrs.get("id", "").startswith("nn_"):
                continue
            if re.fullmatch(r"h[1-6]", t):
                flush()
                level = min(int(t[1]) + self.base - 1, 6)
                title = " ".join(self.inline(c).split()).strip("* ")
                if title:
                    out.append("#" * level + " " + title)
            elif t == "table":
                flush()
                out.append(self.table(c))
            elif t in ("ul", "ol"):
                flush()
                items = [" ".join(self.inline(li).split()) for li in c.children if isinstance(li, Node) and li.tag == "li"]
                out.append("\n".join(f"- {x}" for x in items if x))
            elif t in ("p", "div", "main", "section", "center", "blockquote", "dl", "li", "dd", "dt", "span", "font") and \
                    any(isinstance(x, Node) and x.tag in BLOCK for x in c.children):
                flush()
                out.append(self.blocks(c))
            elif t in ("p", "div", "blockquote", "dd", "dt", "li"):
                flush()
                buf.append(self.inline(c))
                flush()
            elif t == "hr":
                flush()
            elif t == "br":
                buf.append("\n")
            else:
                buf.append(self.inline(c))
        flush()
        return "\n\n".join(x for x in out if x.strip())


PROSE = {"p", "ul", "ol", "h1", "h2", "h3", "h4", "h5", "h6", "blockquote"}


def _is_layout(table: Node, data: bool = False) -> bool:
    """A table used for page layout: its cells hold whole tables, or paragraphs and lists (prose beside a picture).
    data: the table has a header row over rows of things, so tables in its cells are small (form pictures), not layout."""
    for tr in _own(table, "tr"):
        for td in tr.children:
            if isinstance(td, Node) and td.tag in ("td", "th"):
                if not data and any(_text(t) and not _one_row(t) for t in td.find_all("table")):
                    return True
                if any(_text(x) for tag in PROSE for x in td.find_all(tag)):
                    return True
    return False


def _one_row(table: Node) -> bool:
    """A one-row table inside a cell is a label ("icon | Articuno" in Serebii's Pokémon cells), not layout."""
    return len(_own(table, "tr")) == 1 and not table.find_all("table")


def dedupe_columns(rows: list[list[str]], keep: list[int]) -> list[int]:
    """Drop a column that repeats a later one in every row: a sprite's alt text before the Name column goes, so the
    column keeps its real header ("Pokémon", not "Picture")."""
    out: list[int] = []
    for j, col in enumerate(keep):
        vals = [r[j] for r in rows]
        if any(vals) and any(all(r[j] == r[k] for r in rows) for k in range(j + 1, len(keep))):
            continue
        out.append(col)
    return out


def _text(node) -> bool:
    """Does this subtree hold any visible text? (Serebii leaves empty placeholder tables around.)"""
    if isinstance(node, str):
        return bool(node.strip())
    return node.tag not in SKIP and any(_text(c) for c in node.children)


def _has_text(s: str, ignore_images: bool = False) -> bool:
    return bool(re.search(r"\w", s))


def _own(table: Node, tag: str) -> list[Node]:
    """<tr>s that belong to this table, not to a table nested inside it (tbody/thead are see-through)."""
    out = []
    for c in table.children:
        if isinstance(c, Node):
            if c.tag == tag:
                out.append(c)
            elif c.tag in ("tbody", "thead", "tfoot"):
                out += _own(c, tag)
    return out


def _grid(rows: list[list[tuple[str, int, int]]]) -> list[list[str]]:
    """Expand colspan (repeat) and rowspan (carry down) into a plain grid."""
    grid: list[list[str]] = []
    carry: dict[int, tuple[str, int]] = {}
    for r in rows:
        out: list[str] = []
        cells = iter(r)
        col = 0
        while True:
            if col in carry:
                text, left = carry[col]
                out.append(text)
                if left - 1:
                    carry[col] = (text, left - 1)
                else:
                    del carry[col]
                col += 1
                continue
            c = next(cells, None)
            if c is None:
                break
            text, cs, rs = c
            for k in range(cs):
                # Short labels are repeated in every spanned column; a long description isn't (it would print N times).
                v = text if k == 0 or len(text) <= 30 else ""
                out.append(v)
                if rs > 1:
                    carry[col + k] = (v, rs - 1)
            col += cs
        grid.append(out)
    return grid


def tidy(md: str) -> str:
    md = re.sub(r"[ \t]+\n", "\n", md)
    md = re.sub(r"\n{3,}", "\n\n", md)
    return md.strip()


def to_markdown(html: str, icon_name: Callable[[str], str] | None = None, base_heading: int = 1,
                head: Callable[[Node], bool] | None = None) -> str:
    return tidy(Renderer(icon_name, base_heading, head).blocks(parse(html)))
