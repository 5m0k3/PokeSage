"""A small MediaWiki template expander: fill a template's own source with a call's values.

Why: a wild-encounter row such as {{Catch/entry1|016|Pidgey|yes|yes|no|Grass|3-4|40%}} only means
something through its template: parameter 3 is Red, 4 is Blue, 5 is Yellow; Gen 2's template has
morning/day/night rate columns instead; Gen 8's has weather columns. Bulbapedia has ~20 such
templates. Rather than retype each layout (one slip silently swaps two games), we expand the
template's real source, exactly as the wiki does, and render the resulting table.

Supported: {{{1|default}}} parameters, {{#if:}}, {{#ifeq:}}, {{#switch:}} (MediaWiki's
fall-through and #default rules), {{!}}, <noinclude>/<includeonly>/<onlyinclude>, and nested
calls to other templates we have the source of. Everything else is left as a normal template
call for the Markdown renderer (pokesage/kb/wikitext.py).

One rule is specific to version flags, and comes from the templates' own footnote: "A colored
background means that the Pokémon can be found in this location in the specified game. A white
background with a colored letter means that the Pokémon cannot be found here." The colour is
lost in text, so a game letter is printed only where the Pokémon CAN be found.
"""

from __future__ import annotations

import re

NUMERIC = re.compile(r"^[+-]?\d+(?:\.\d+)?$")
SHORT_SPAN = re.compile(r"^\s*<span[^>]*>\s*[\w&;ᴶ]{1,4}\s*</span>\s*$")  # a greyed-out game letter


def strip_noinclude(body: str) -> str:
    if "<onlyinclude>" in body:
        body = "".join(re.findall(r"(?s)<onlyinclude>(.*?)</onlyinclude>", body))
    body = re.sub(r"(?s)<noinclude>.*?(?:</noinclude>|$)", "", body)
    return re.sub(r"</?includeonly>", "", body)


# ------------------------------------------------------------------ preprocessor
# A tree like MediaWiki's preprocessor builds: a node list holds strings, ("arg", parts) for {{{...}}}
# and ("tpl", parts) for {{...}}; each part (split on top-level "|") is itself a node list.
class _Frame:
    __slots__ = ("count", "parts", "cur", "link")

    def __init__(self, count: int):
        self.count, self.parts, self.cur, self.link = count, [], [], 0


def _add(nodes: list, x) -> None:
    if isinstance(x, str) and nodes and isinstance(nodes[-1], str):
        nodes[-1] += x
    elif x != "":
        nodes.append(x)


SPECIAL = re.compile(r"[{}\[\]|]")


def parse(s: str) -> list:
    root = _Frame(0)
    stack = [root]
    i, n = 0, len(s)
    while i < n:
        ch = s[i]
        if ch == "{":
            run = len(s) - i - len(s[i:].lstrip("{"))
            if run >= 2:
                stack.append(_Frame(run))
                i += run
                continue
        elif ch == "}" and len(stack) > 1 and not stack[-1].link:  # inside [[...]], "}}" is plain text (as in MediaWiki)
            run = len(s) - i - len(s[i:].lstrip("}"))
            if run >= 2:
                i += run
                while run >= 2 and len(stack) > 1:
                    top = stack.pop()
                    use = 3 if top.count >= 3 and run >= 3 else 2
                    node = ("arg" if use == 3 else "tpl", top.parts + [top.cur])
                    run -= use
                    left = top.count - use
                    if left >= 2:  # "{{{{{x}}}}}": the parameter sits inside a template still open
                        outer = _Frame(left)
                        outer.cur = [node]
                        stack.append(outer)
                    else:
                        _add(stack[-1].cur, "{" * left)
                        _add(stack[-1].cur, node)
                _add(stack[-1].cur, "}" * run)
                continue
        elif ch == "[" and s.startswith("[[", i):
            stack[-1].link += 1
            _add(stack[-1].cur, "[[")
            i += 2
            continue
        elif ch == "]" and s.startswith("]]", i) and stack[-1].link:
            stack[-1].link -= 1
            _add(stack[-1].cur, "]]")
            i += 2
            continue
        elif ch == "|" and len(stack) > 1 and not stack[-1].link:
            top = stack[-1]
            top.parts.append(top.cur)
            top.cur = []
            i += 1
            continue
        # Plain text: copy the whole run up to the next special character (one char at a time was quadratic).
        m = SPECIAL.search(s, i + 1)
        j = m.start() if m else n
        _add(stack[-1].cur, s[i:j])
        i = j
    while len(stack) > 1:  # unclosed braces are plain text
        top = stack.pop()
        _add(stack[-1].cur, "{" * top.count)
        for k, part in enumerate(top.parts + [top.cur]):
            if k:
                _add(stack[-1].cur, "|")
            for x in part:
                _add(stack[-1].cur, x)
    return root.cur


def _split_eq(part: list):
    """A part 'key=value' (the '=' in a top-level string) -> (key nodes, value nodes), else None."""
    for k, x in enumerate(part):
        if isinstance(x, str) and "=" in x:
            a, b = x.split("=", 1)
            return part[:k] + [a], [b] + part[k + 1:]
    return None


class Expander:
    def __init__(self, templates: dict[str, str], canon=lambda n: re.sub(r"[\s_]+", "", n.lower())):
        """templates: name -> template source (wikitext). Names are compared in canonical form."""
        self.canon = canon
        self.src = {canon(k): strip_noinclude(v) for k, v in templates.items()}
        self._trees: dict[str, list] = {}

    def has(self, name: str) -> bool:
        return self.canon(name) in self.src

    def tree(self, name: str) -> list:
        key = self.canon(name)
        if key not in self._trees:
            self._trees[key] = parse(self.src[key])
        return self._trees[key]

    def expand(self, text: str, args: dict[str, str] | None = None) -> str:
        return self.ev(parse(text), args or {}, 0)

    def ev(self, nodes: list, args: dict[str, str], depth: int) -> str:
        out = []
        for x in nodes:
            if isinstance(x, str):
                out.append(x)
            elif x[0] == "arg":
                out.append(self._arg(x[1], args, depth))
            else:
                out.append(self._tpl(x[1], args, depth))
        return "".join(out)

    def _arg(self, parts: list, args: dict[str, str], depth: int) -> str:
        name = self.ev(parts[0], args, depth).strip()
        if name in args:
            return args[name]
        if len(parts) > 1:
            return "|".join(self.ev(p, args, depth) for p in parts[1:])
        return ""

    def _tpl(self, parts: list, args: dict[str, str], depth: int) -> str:
        head = self.ev(parts[0], args, depth)
        stripped = head.lstrip()
        if stripped.startswith("#") and ":" in stripped:
            fn, first = stripped.split(":", 1)
            return self._parser_function(fn.strip().lower(), first, parts[1:], args, depth)
        name = head.strip()
        if name == "!":
            return "|"
        pad = re.match(r"(?i)pad(left|right):(.*)", name, re.S)
        if pad:  # {{padleft:40|3}} -> "040" (sort keys in movelist rows)
            width = self.ev(parts[1], args, depth).strip() if len(parts) > 1 else "0"
            fill = (self.ev(parts[2], args, depth) if len(parts) > 2 else "0") or "0"
            text, n = pad.group(2).strip(), int(width) if width.isdigit() else 0
            filler = (fill * n)[:max(0, n - len(text))]
            return filler + text if pad.group(1).lower() == "left" else text + filler
        if depth < 8 and self.canon(name) in self.src:
            call: dict[str, str] = {}
            pos = 0
            for p in parts[1:]:
                kv = _split_eq(p)
                if kv:
                    call[self.ev(kv[0], args, depth).strip()] = self.ev(kv[1], args, depth).strip()
                else:
                    pos += 1
                    call[str(pos)] = self.ev(p, args, depth)  # positional values keep their whitespace
            out = self.ev(self.tree(name), call, depth + 1)
            # MediaWiki: a template whose output starts a block ({| table, * # : ; list) begins on a new line,
            # even when called mid-sentence ("...spawn Lapras.{{Catch/header|...}}").
            return "\n" + out if out.lstrip(" ").startswith(("{|", "*", "#", ":", ";")) else out
        return "{{" + "|".join([head] + [self.ev(p, args, depth) for p in parts[1:]]) + "}}"

    def _parser_function(self, fn: str, first: str, rest: list, args: dict[str, str], depth: int) -> str:
        ev = lambda p: self.ev(p, args, depth).strip()  # noqa: E731  MediaWiki trims branch whitespace
        first = first.strip()
        if fn == "#if":
            return ev(rest[0]) if first and rest else (ev(rest[1]) if len(rest) > 1 else "")
        if fn == "#ifeq":
            b = ev(rest[0]) if rest else ""
            same = first == b or bool(NUMERIC.match(first) and NUMERIC.match(b) and float(first) == float(b))
            if same:
                return ev(rest[1]) if len(rest) > 1 else ""
            other = ev(rest[2]) if len(rest) > 2 else ""
            # A version flag "not found in this game" is a greyed letter that only its colour marks.
            return "" if b.lower() == "yes" and SHORT_SPAN.match(other) else other
        if fn == "#switch":
            pending: list[str] = []
            default = None
            for k, p in enumerate(rest):
                kv = _split_eq(p)
                if kv is None:
                    if k == len(rest) - 1:
                        default = p  # a last case without "=" is the default
                    else:
                        pending.append(ev(p))
                    continue
                keys = pending + [ev(kv[0])]
                pending = []
                if first in keys or (NUMERIC.match(first) and any(NUMERIC.match(x) and float(x) == float(first) for x in keys)):
                    return ev(kv[1])
                if "#default" in keys:
                    default = kv[1]
            return ev(default) if default is not None else ""
        if fn == "#expr":
            return _expr(first)
        return ""  # #tag (footnotes), #invoke, #time ...: nothing we need in text


EXPR_TOKEN = re.compile(r"\s*(\d+(?:\.\d+)?|floor|ceil|round|[-+*/()])")


def _expr(text: str) -> str:
    """{{#expr:}} for plain arithmetic ("floor(20 * 1.6)" -> "32"), the only use in the table templates.
    A small recursive-descent parser, never eval(); anything else gives "" (as before)."""
    toks, pos = [], 0
    while pos < len(text.rstrip()):
        m = EXPR_TOKEN.match(text, pos)
        if not m:
            return ""
        toks.append(m.group(1))
        pos = m.end()
    i = 0

    def atom() -> float:
        nonlocal i
        t = toks[i]
        i += 1
        if t == "-":
            return -atom()
        if t in ("floor", "ceil"):
            v = atom()
            return float(int(v) - (v < int(v)) if t == "floor" else int(v) + (v > int(v)))
        if t == "(":
            v = add()
            i += 1  # ")"
            return v
        return float(t)

    def mul() -> float:
        nonlocal i
        v = atom()
        while i < len(toks) and toks[i] in ("*", "/"):
            op, i = toks[i], i + 1
            r = atom()
            v = v * r if op == "*" else v / r
        return v

    def add() -> float:
        nonlocal i
        v = mul()
        while i < len(toks) and toks[i] in ("+", "-"):
            op, i = toks[i], i + 1
            r = mul()
            v = v + r if op == "+" else v - r
        return v

    def rnd() -> float:
        nonlocal i
        v = add()
        if i < len(toks) and toks[i] == "round":
            i += 1
            places = int(add())
            v = round(v, places)
        return v

    try:
        v = rnd()
    except (IndexError, ValueError, ZeroDivisionError):
        return ""
    if i != len(toks):
        return ""
    return str(int(v)) if v == int(v) else f"{v:g}"


# ------------------------------------------------------------------ helpers for expanded tables
ATTRS = re.compile(r'^\s*(?:[\w-]+\s*=\s*(?:"[^"]*"|[^\s|]+)\s*)+\|(?!\|)')  # 'style="..." colspan="2" |' before a cell's text


def _cell_text(line: str) -> str:
    line = line.strip()
    if not line or line.startswith(("|-", "|+", "{|", "|}")):
        return ""
    line = line[1:] if line[:1] in "|!" else line
    return ATTRS.sub("", line).strip()


BOX = re.compile(r'^\{\|.*\bclass\s*=\s*"?expandable"?(?:\s|$)')


def unwrap_boxes(wikitext: str) -> str:
    """Bulbapedia's collapsible boxes ({| class="expandable" ... ! Available Pokémon ... | <table> |}) are
    layout, not data: the title becomes a bold caption and the box's own rows go, so the table inside is
    a top-level table again (before, the box became a list item and a short inner table was squashed
    into one line). Boxes nest (Trainers > 1F); any other table inside is copied unchanged."""
    lines = wikitext.split("\n")
    out: list[str] = []
    stack: list[bool] = []  # one entry per open table: is it a box?
    depth = 0  # open "{{": a line inside a template call ("|E=yes|display=...") is a parameter, not a box row
    for i, line in enumerate(lines):
        st = line.strip()
        inside, depth = depth > 0, max(0, depth + line.count("{{") - line.count("}}"))
        if inside:
            out.append(line)
            continue
        if st.startswith("{|"):
            # A box is "! Title", "|-", then one empty "|" cell; a data table that merely collapses has more headers.
            nxt = [l.strip() for l in lines[i + 1:i + 7] if l.strip() and l.strip() != "----"]  # a stray rule (Route 226)
            nxt = nxt[1:] if nxt and nxt[0].startswith("|-") else nxt
            cell = re.compile(r"\|\s*(?:\{[{|].*)?|\{[{|].*")  # an empty cell, one opening a table or template, or none
            is_box = bool(BOX.match(st)) and len(nxt) >= 3 and re.match(r"!|\|\s*'''", nxt[0]) and "!!" not in nxt[0] \
                and nxt[1].startswith("|-") and cell.fullmatch(nxt[2]) is not None
            # An untitled one-cell layout wrapper ({| style="margin: auto;" / | / {{Itlisth}}, or "|{{Catch/header}}")
            # is a box too.
            is_box = is_box or (len(nxt) >= 2 and not BOX.match(st) and "class" not in st
                                and (nxt[0] == "|" and nxt[1].startswith(("{{", "{|")) or re.match(r"\|\s*\{\{", nxt[0])))
            stack.append(is_box)
            if not is_box:
                out.append(line)
            continue
        if st.startswith("|}") and stack:
            if not stack.pop():
                out.append(line)
            continue
        if stack and stack[-1]:  # a box's own row
            if st.startswith("!"):
                out += ["", "'''" + _cell_text(st) + "'''", ""]
            elif st.startswith("|") and not st.startswith("|-"):
                if st[1:].strip():
                    out.append(st[1:].strip())
            elif not st.startswith("|-"):
                out.append(line)
            continue
        out.append(line)
    return "\n".join(out)


def flatten_nested_tables(wikitext: str) -> str:
    """A small table opened inside a cell (Bulbapedia puts "sprite above name" in a tiny inner table) becomes
    that cell's text on one line, so the outer table keeps its grid. Only table syntax is removed. Tables
    with more than 3 rows are real tables in a layout cell and are kept."""
    out: list[str] = []
    nested: list[list[str]] = []  # stack of inner-table buffers
    for line in wikitext.split("\n"):
        st = line.strip()
        prev = next((l.strip() for l in reversed(nested[-1] if nested else out) if l.strip()), "")
        # A cell or a list item. `prev[:1]` must be non-empty: "" is "in" every string, so a table at the very start
        # of the text counted as nested and was flattened into one line.
        in_cell = bool(prev[:1]) and prev[:1] in "|!*#" and not prev.startswith(("|-", "|}", "|+")) or bool(nested)
        if st.startswith("{|") and in_cell and (nested or out):
            nested.append([])
            continue
        if st.startswith("|}") and nested:
            inner = nested.pop()
            target = nested[-1] if nested else out
            if sum(l.strip().startswith("|-") for l in inner) > 3:
                # A real table that sits in a layout cell (walkthroughs wrap whole trainer lists this way): keep it.
                target.extend(["{|"] + inner + ["|}"])
                continue
            texts = " ".join(t for t in (_cell_text(l) for l in inner) if t)
            if target:
                target[-1] = target[-1].rstrip() + " " + texts
            else:
                target.append(texts)
            continue
        (nested[-1] if nested else out).append(line)
    for buf in nested:  # unclosed inner tables: keep their lines
        out.extend(buf)
    return "\n".join(out)


def _clean_cell(c: str) -> str:
    c = " ".join(c.replace("\xa0", " ").split())
    c = re.sub(r"\*\* *([^*]+?) *\*\*", r"**\1**", c)  # "**Team Rocket Grunt **": a space inside breaks the bold
    return c


WHOLE_BOLD = re.compile(r"\*\*\s*((?:(?!\*\*).)*?)\s*\*\*")
VERSION_CODES = re.compile(r"[A-Z0-9]{1,4}(?: [A-Z0-9]{1,4})*")  # "R B", "OR AS": walkthrough columns, always styled


def _unbold(c: str) -> str:
    """ "** R B **" -> "R B": a cell that is bold from end to end."""
    return m.group(1) if (m := WHOLE_BOLD.fullmatch(c)) else c


def _styled(c: str, row: list[str]) -> bool:
    """Bold that only styles: game codes, and a row bold throughout (a sub-header inside the table)."""
    return bool(VERSION_CODES.fullmatch(_unbold(c))) or all(WHOLE_BOLD.fullmatch(x) for x in row if x)


def _bold_is_data(body: list[list[str]]) -> bool:
    """Is bold a mark here (a quiz's right answers, a changed stat) rather than styling? Yes if a column has both bold
    and plain cells. The whole table then keeps it: Ballonlea's quiz has one column bold in every row, and only the
    columns together say which answer is right."""
    for col in zip(*body):
        vals = [c for c, r in zip(col, body) if c and not _styled(c, r)]
        if 0 < sum(bool(WHOLE_BOLD.fullmatch(c)) for c in vals) < len(vals):
            return True
    return False


def _cells(row: str) -> list[str]:
    return [_clean_cell(c) for c in re.split(r"(?<!\\)\|", row.strip())[1:-1]]


LEGEND = re.compile(r"(?i)a colou?red background means|white background with a colou?red letter")


def tidy_tables(md: str) -> str:
    """Clean Markdown tables made from expanded templates:
      - a row whose cells all hold the same text (a full-width "Fishing and Surfing" row) becomes a
        caption line, and the table restarts below it with the same header;
      - the colour legend row goes (its meaning is already applied: see the module docstring);
      - columns empty in every body row, or identical to the column before (colspan copies), go."""
    out: list[str] = []
    block: list[str] = []

    def flush():
        if not block:
            return
        rows = [_cells(r) for r in block]
        is_sep = [all(c and set(c) <= set("-:") for c in r) for r in rows]
        width = max(len(r) for r in rows)
        rows = [r + [""] * (width - len(r)) for r in rows]
        keep_bold = _bold_is_data([r for r, sep in zip(rows[1:], is_sep[1:]) if not sep])
        rows = [[c if i and keep_bold and not _styled(c, r) else _unbold(c) for c in r] for i, r in enumerate(rows)]
        header = rows[0]
        body = [r for r, sep in zip(rows[1:], is_sep[1:]) if not sep and not any(LEGEND.search(c) for c in r)]
        # A two-row header ("Rate" over "Morning | Day | Night"): rowspan copies make the second row
        # repeat the first wherever the first row's cell spans both rows. Merge it into one header.
        # Labels are counted once: a colspan copies "Weather" into each of its columns.
        if body and sum(a == b and a != "" for a, b in zip(header, body[0])) >= max(1, len({c for c in header if c}) // 3) \
                and any(a != b and b for a, b in zip(header, body[0])) and all(not re.search(r"\d", c) for c in body[0]):
            merged = [b or a for a, b in zip(header, body[0])]
            # A label repeated under different groups ("Before Eternamax" / "After Eternamax" over "Height")
            # keeps its group as a prefix; unique ones ("Morning" under "Rate") stay short.
            header = [f"{a} {m}" if merged.count(m) > 1 and a and a != m else m for a, m in zip(header, merged)]
            body = body[1:]
        caption = ""
        head_vals = [c for c in header if c]  # padding from a "colspan=100" row is empty
        if width > 1 and len(head_vals) > 1 and len(set(head_vals)) == 1 and body:
            caption, header, body = header[0], body[0], body[1:]  # "| RS | RS |" over "| Trainer | Pokemon |"
        segments: list[tuple[str, list[list[str]]]] = [(caption.strip("*"), [])]
        for r in body:
            vals = [c for c in r if c]
            if len(vals) > 1 and len(set(vals)) == 1:
                segments.append((vals[0].strip("*"), []))
            elif vals:
                segments[-1][1].append(r)
        allrows = [r for _, rs in segments for r in rs]
        keep = []
        for c in range(width):
            if not any(r[c] for r in allrows):
                continue  # empty everywhere (e.g. weather columns a Gen 1 row never fills)
            if keep and all(r[c] == r[keep[-1]] for r in allrows) and header[c] in (header[keep[-1]], ""):
                continue  # a colspan copy of the column before
            keep.append(c)
        if len(keep) == 2:
            # Two columns with the first repeated (a trainer's rowspan over each Pokémon): one row per trainer.
            for _, rs in segments:
                merged: list[list[str]] = []
                for r in rs:
                    if merged and merged[-1][keep[0]] == r[keep[0]] and r[keep[0]]:
                        merged[-1][keep[1]] += "; " + r[keep[1]]
                    else:
                        merged.append(list(r))
                rs[:] = merged
        for caption, rs in segments:
            if caption:
                out.extend(["", f"**{caption.replace('**', '')}**", ""])
            if rs:
                out.append("| " + " | ".join(header[c] for c in keep) + " |")
                out.append("|" + "---|" * len(keep))
                out.extend("| " + " | ".join(r[c] for c in keep) + " |" for r in rs)
        block.clear()

    for line in md.split("\n"):
        if line.startswith("|"):
            block.append(line)
        else:
            flush()
            out.append(line)
    flush()
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out))


# Sprite and icon templates: they print the Pokémon's name a second time next to the real name.
SPRITES = re.compile(r"\{\{\s*(?:MSP|MS|Menu ?sprite|PokéIcon|pkmn ?icon)(?:/[^|{}]*)?\|[^{}]*\}\}", re.I)
