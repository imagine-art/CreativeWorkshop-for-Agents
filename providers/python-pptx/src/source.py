"""Read Markdown as slides."""
import csv
import io
import re
from urllib.parse import unquote

from markdown_it import MarkdownIt

from stop import Stop

CHARTS = ("bar", "column", "line", "area", "pie", "donut")


class Run:
    def __init__(self, text, bold=False, italic=False, strike=False, code=False, link=""):
        self.text, self.bold, self.italic, self.strike, self.code, self.link = text, bold, italic, strike, code, link


class Para:
    """kind: text, bullet, number, head or quote. first: the number a list starts with, None inside a list."""

    def __init__(self, runs, kind="text", level=0, first=None):
        self.runs, self.kind, self.level, self.first = runs, kind, level, first


class Text:
    def __init__(self, paras):
        self.paras = paras


class Table:
    """The first row is the heading. widths: those of the whole table, when this is a part of it."""

    def __init__(self, rows, sides, widths=None):
        self.rows, self.sides, self.widths = rows, sides, widths


class Code:
    """letters: their size in the whole code, when this is a part of it."""

    def __init__(self, lines, letters=None):
        self.lines, self.letters = lines, letters


class Picture:
    def __init__(self, name, alt):
        self.name, self.alt = name, alt


class Chart:
    def __init__(self, kind, title, names, series, percent):
        self.kind, self.title, self.names, self.series, self.percent = kind, title, names, series, percent


class Slide:
    def __init__(self, title=None, level=0):
        self.title, self.level, self.columns, self.notes = title, level, [[]], []

    @property
    def empty(self):
        return not self.title and not any(self.columns) and not self.notes


def plain(runs):
    return "".join(run.text for run in runs).replace("\v", " ").strip()


def _number(cell, line):
    """A number of a chart as people write it, None for an empty cell."""
    text = cell.strip()
    if text in ("", "-"):
        return None
    found = re.fullmatch(r"([-+\u2212]?)(\d+|\d{1,3}(?:,\d{3})+)(\.\d+)?\s*%?", text)
    if not found:
        raise Stop("chart.not-a-number", f"the chart has {text!r} in the row {line!r}, which is not a number", "write numbers such as 1200, 12.5 or 12%")
    value = float(found[2].replace(",", "") + (found[3] or ""))
    if text.endswith("%"):
        value = round(value / 100, 12)
    return -value if found[1] in ("-", "\u2212") else value


def _chart(info, content):
    kind, _, title = info.partition(" ")
    kind = kind.lower() or "column"
    if kind not in CHARTS:
        raise Stop("chart.kind", f"there is no chart {kind!r}", "write chart and one of " + ", ".join(CHARTS))
    rows = [[cell.strip() for cell in row] for row in csv.reader(io.StringIO(content), skipinitialspace=True)]
    rows = [row for row in rows if any(row)]
    if len(rows) < 2 or len(rows[0]) < 2:
        raise Stop("chart.empty", "a chart needs a line of headings and at least one row", "write lines such as Year,Sales and 2025,120")
    wide = next((row for row in rows if len(row) != len(rows[0])), None)
    if wide:
        raise Stop("chart.uneven", f"the row {','.join(wide)!r} of a chart has {len(wide)} cells, and the headings have {len(rows[0])}",
                   'put numbers such as "1,200" into quotes, and leave a cell empty where there is no number')
    numbers = [[_number(cell, ",".join(row)) for cell in row[1:]] for row in rows[1:]]
    cells = [cell for row in rows[1:] for cell in row[1:] if cell not in ("", "-")]
    series = [(name, [row[i] for row in numbers]) for i, name in enumerate(rows[0][1:])]
    if len(series) > 6:
        raise Stop("chart.too-many", f"a chart has {len(series)} columns of numbers, and only six can be told apart", "make two charts")
    if kind in ("pie", "donut"):
        if len(series) > 1 or len(numbers) > 6 or any((value or 0) < 0 for value in series[0][1]):
            raise Stop("chart.pie", f"a {kind} shows one column with up to six parts, none below zero", "use a bar chart")
    return Chart(kind, title.strip(), [row[0] for row in rows[1:]], series, bool(cells) and all(cell.endswith("%") for cell in cells))


def _inline(token):
    """Runs of text, with pictures between them."""
    out, state = [[]], {"bold": 0, "italic": 0, "strike": 0}
    links = []
    names = {"strong": "bold", "em": "italic", "s": "strike"}
    for child in token.children or []:
        name, _, side = child.type.rpartition("_")
        if name in names:
            state[names[name]] += 1 if side == "open" else -1
        elif child.type == "link_open":
            links.append(child.attrs.get("href", ""))
        elif child.type == "link_close":
            links.pop()
        elif child.type == "image":
            out += [Picture(unquote(str(child.attrs["src"])), child.content), []]
        else:
            text = {"softbreak": " ", "hardbreak": "\v"}.get(child.type, child.content)
            if child.type == "html_inline":
                text = "\v" if re.match(r"<br\b", text, re.I) else ""
            if text:
                out[-1].append(Run(text, state["bold"] > 0, state["italic"] > 0, state["strike"] > 0, child.type == "code_inline", links[-1] if links else ""))
    return out


class Reader:
    def __init__(self, text):
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        self.about = {}
        front = re.match(r"\s*---\n((?:[\w-]+[ \t]*:.*\n)+)---[ \t]*(?:\n|$)", text)
        if front:
            self.about = {key.strip().lower(): value.strip().strip("\"'") for key, _, value in (line.partition(":") for line in front[1].splitlines())}
            text = text[front.end():]
        reader = MarkdownIt("commonmark", {"html": True}).enable(["table", "strikethrough"]).disable("lheading")     # --- always starts a slide
        self.tokens = reader.parse(self._columns(text))
        self.slides, self.slide = [], Slide()
        self._read()

    @staticmethod
    def _columns(text):
        """Give ||| and Note: a paragraph of their own, but not inside of code."""
        out, fence = [], ""
        for line in text.split("\n"):
            mark = re.match(r" {0,3}(`{3,}|~{3,})", line)
            if fence:
                if mark and mark[1].startswith(fence) and not line.strip().strip(fence[0]):
                    fence = ""
            elif mark:
                fence = mark[1]
            elif line.strip() == "|||" or re.match(r"(?i)notes?:", line):
                out.append("")
                out.append(line)
                if line.strip() == "|||":
                    out.append("")
                continue
            out.append(line)
        return "\n".join(out)

    def _new(self, title=None, level=0):
        if not self.slide.empty:
            self.slides.append(self.slide)
        self.slide, self.noting = Slide(title, level), False

    def _add(self, block):
        if self.noting:
            if isinstance(block, Text):
                self.slide.notes += [plain(para.runs) for para in block.paras]
            return
        column = self.slide.columns[-1]
        if isinstance(block, Text) and column and isinstance(column[-1], Text):
            column[-1].paras += block.paras
        else:
            column.append(block)

    def _read(self):
        self.noting, lists, quoted, i = False, [], 0, 0
        while i < len(self.tokens):
            token = self.tokens[i]
            kind = token.type
            if kind == "hr" and not lists:
                self._new()
            elif kind == "heading_open":
                runs = [run for part in _inline(self.tokens[i + 1]) if isinstance(part, list) for run in part]
                level = int(token.tag[1])
                if level < 3 and not lists and not quoted:
                    self._new(runs, level)
                else:
                    self._add(Text([Para(runs, "head")]))
                i += 2
            elif kind in ("bullet_list_open", "ordered_list_open"):
                lists.append({"kind": "bullet" if kind[0] == "b" else "number", "first": int(token.attrs.get("start", 1))})
            elif kind in ("bullet_list_close", "ordered_list_close"):
                lists.pop()
            elif kind == "list_item_open":
                lists[-1]["fresh"] = True
            elif kind in ("blockquote_open", "blockquote_close"):
                quoted += 1 if kind.endswith("open") else -1
            elif kind == "inline":
                self._paragraph(token, lists, quoted)
            elif kind in ("fence", "code_block"):
                word, _, rest = token.info.strip().partition(" ")
                self._add(_chart(rest.strip(), token.content) if word.lower() == "chart" else Code(token.content.rstrip("\n").expandtabs(4).split("\n")))
            elif kind == "table_open":
                end = next(n for n in range(i, len(self.tokens)) if self.tokens[n].type == "table_close")
                self._table(self.tokens[i:end])
                i = end
            elif kind == "html_block":
                for note in re.findall(r"<!--(.*?)-->", token.content, re.S):
                    self.slide.notes += [line.strip() for line in note.strip().splitlines()]
            i += 1
        self._new()

    def _paragraph(self, token, lists, quoted):
        if token.content.strip() == "|||":
            if len(self.slide.columns) == 3:
                raise Stop("slides.columns", "a slide has more than three columns", "use up to two lines with ||| on a slide")
            self.slide.columns.append([])
            return
        note = None if lists else re.match(r"(?i)notes?:\s*", token.content)
        if note:
            self.noting = True
            words = " ".join(token.content[note.end():].split())
            self.slide.notes += [words] if words else []
            return
        for part in _inline(token):
            if isinstance(part, Picture):
                self._add(part)
            elif plain(part):
                para = Para(part, "quote" if quoted else "text")
                if lists:
                    para.level = min(len(lists) - 1, 3)
                    para.kind = "text" if not lists[-1].get("fresh") else lists[-1]["kind"]
                    if para.kind == "text":
                        para.level += 1                 # a second paragraph of the same point
                    elif para.kind == "number":
                        para.first = lists[-1]["first"]
                        lists[-1]["first"] += 1
                    lists[-1]["fresh"] = False
                self._add(Text([para]))

    def _table(self, tokens):
        rows, sides = [], []
        for n, token in enumerate(tokens):
            if token.type == "tr_open":
                rows.append([])
            elif token.type in ("th_open", "td_open"):
                rows[-1].append([run for part in _inline(tokens[n + 1]) if isinstance(part, list) for run in part])
                if token.type == "th_open":
                    side = re.search(r"text-align:\s*(\w+)", str(token.attrs.get("style", "")))
                    sides.append(side[1] if side else "")
        if len(sides) > 12:
            raise Stop("table.too-wide", f"a table has {len(sides)} columns, and a slide has room for 12", "leave some out, or make two tables")
        self._add(Table(rows, sides))


def read(path):
    """(what the first lines say about the deck, the slides)"""
    with open(path, "rb") as f:
        data = f.read()
    if data[:4] in (b"%PDF", b"PK\x03\x04") or b"\0" in data:
        raise Stop("source.not-markdown", "this is not a Markdown file", "write the slides as Markdown, or turn the document into it with document.extract.markdown")
    try:
        reader = Reader(data.decode("utf-8-sig"))
    except UnicodeDecodeError as exc:
        raise Stop("source.encoding", "the file is not in UTF-8", "save it as UTF-8 and try again") from exc
    about, slides = reader.about, reader.slides
    if about.get("title"):
        first = Slide([Run(about["title"])], 1)
        lines = [about[key] for key in ("subtitle", "author", "date") if about.get(key)]
        if lines:
            first.columns = [[Text([Para([Run(line)]) for line in lines])]]
        slides.insert(0, first)
    if not slides:
        raise Stop("source.empty", "there are no slides in this file", "start each slide with a line such as ## Title")
    return about, slides
