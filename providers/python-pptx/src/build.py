"""Put the blocks of every slide in their places, and write the presentation."""
import copy
import difflib
import io
import os
import re
import zipfile

from lxml import etree
from PIL import Image, ImageOps
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION, XL_TICK_LABEL_POSITION
from pptx.enum.dml import MSO_THEME_COLOR as THEME
from pptx.enum.shapes import MSO_SHAPE, PP_PLACEHOLDER as KIND
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

import measure
from look import BODIES, TITLES, Look, on
from source import Chart, Code, Para, Picture, Run, Table, Text, plain, read
from stop import Stop

SIZES = (24, 22, 20, 18)
SPLIT = 20                      # the size of letters when a slide is divided
GAP = 0.22                      # inches between blocks
PAD = 0.1                       # left and right inside of text boxes
MONO = "Courier New"
MOST_BYTES = 400_000_000
MOST_PIXELS = 2600
KINDS = {"bar": XL_CHART_TYPE.BAR_CLUSTERED, "column": XL_CHART_TYPE.COLUMN_CLUSTERED, "line": XL_CHART_TYPE.LINE_MARKERS, "area": XL_CHART_TYPE.AREA_STACKED,
         "pie": XL_CHART_TYPE.PIE, "donut": XL_CHART_TYPE.DOUGHNUT}
ACCENTS = [getattr(THEME, f"ACCENT_{i}") for i in range(1, 7)]


class Pictures:
    def __init__(self, path):
        self.names, self.used, self.done = {}, set(), {}
        if not path:
            return
        try:
            self.archive = zipfile.ZipFile(path)
        except zipfile.BadZipFile as exc:
            raise Stop("pictures.not-zip", "the pictures are not a ZIP file", "put the pictures into a ZIP") from exc
        for entry in self.archive.infolist():
            if not entry.is_dir() and "__MACOSX" not in entry.filename:
                self.names[entry.filename.casefold()] = entry
        if sum(entry.file_size for entry in self.names.values()) > MOST_BYTES:
            raise Stop("pictures.too-large", "the pictures are larger than 400 MB in total", "make them smaller first")

    def get(self, name):
        """(bytes that every program can show, width, height)"""
        if re.match(r"[a-z][a-z0-9+.-]+:", name, re.I):
            raise Stop("pictures.online", f"the picture {name[:80]} is on the internet or somewhere else", "save it, put it into the ZIP of pictures and write its file name")
        wanted = re.sub(r"^(\./)+", "", name.replace("\\", "/")).casefold()
        entry = self.names.get(wanted)
        if entry is None:
            same = [e for key, e in self.names.items() if key.rsplit("/", 1)[-1] == wanted.rsplit("/", 1)[-1]]
            entry = same[0] if len(same) == 1 else None
        if entry is None:
            near = difflib.get_close_matches(wanted, self.names, 1)
            raise Stop("pictures.missing", f"the picture {name!r} is not in the ZIP of pictures" if self.names else f"the slides show {name!r}, and no pictures are given",
                       f"is it {self.names[near[0]].filename}?" if near else "give a ZIP with this picture as the pictures input")
        self.used.add(entry.filename)
        if entry.filename not in self.done:
            self.done[entry.filename] = self._read(entry)
        return self.done[entry.filename]

    def _read(self, entry):
        data = self.archive.read(entry)
        try:
            with Image.open(io.BytesIO(data)) as image:
                turned = image.getexif().get(274, 1) != 1
                if image.format in ("PNG", "JPEG", "GIF") and not turned and max(image.size) <= MOST_PIXELS and image.mode != "CMYK":
                    return data, *image.size
                lossy = image.format in ("JPEG", "MPO")
                image = ImageOps.exif_transpose(image)
                image.thumbnail((MOST_PIXELS, MOST_PIXELS))
                out = io.BytesIO()
                if lossy:
                    image.convert("RGB").save(out, "JPEG", quality=92)
                else:
                    image.convert("RGBA" if "A" in image.getbands() or "transparency" in image.info else "RGB").save(out, "PNG")
                return out.getvalue(), *image.size
        except Exception as exc:
            raise Stop("pictures.unreadable", f"{entry.filename} cannot be read as a picture", "save it as PNG or JPEG; for an SVG use vector.render.raster") from exc


# ---------------------------------------------------------------- how high things are

def _size(para, size):
    """The size of the letters of a paragraph: deeper points are a little smaller."""
    return size - 2 * min(para.level, 2) if para.kind in ("bullet", "number", "text") else size


def _indent(para, size):
    """(left edge of the text, how far the bullet stands before it) in inches"""
    step = size / 72 * 1.05
    if para.kind in ("bullet", "number"):
        return step * (para.level + 1) + (0.1 if para.kind == "number" else 0), step + (0.1 if para.kind == "number" else 0)
    return (0.25, 0.0) if para.kind == "quote" else (step * para.level, 0.0)


def _space(para, size, first):
    return 0.0 if first else size * (0.7 if para.kind == "head" else 0.25 if para.level else 0.45)


def _para_height(para, room, size, first):
    letters = _size(para, size)
    rows = measure.lines(para.runs, room - 2 * PAD - _indent(para, size)[0], letters, para.kind == "head")
    return (rows * letters * measure.line_height(plain(para.runs)) + _space(para, size, first)) / 72


def _table_plan(table, room, size):
    """(size of the letters, widths of the columns, heights of the rows)"""
    letters = max(12.0, size * 0.72)
    count = len(table.rows[0])
    widths = table.widths or _widths(table, room, letters, count)
    heights = []
    for n, row in enumerate(table.rows):
        tall = max(measure.lines(cell, wide - 0.22, letters, n == 0) * letters * measure.line_height(plain(cell)) for cell, wide in zip(row, widths))
        heights.append(tall / 72 + 0.14)
    return letters, widths, heights


def _widths(table, room, letters, count):
    needs, words = [], []
    for column in range(count):
        cells = [row[column] for row in table.rows]
        needs.append(max(measure.width(plain(cell), letters, n == 0) for n, cell in enumerate(cells)) + 0.24)
        words.append(max((measure.width(word, letters, True) for cell in cells for word in plain(cell).split()), default=0) + 0.24)
    if sum(needs) <= room:
        return [need * room / sum(needs) for need in needs]
    words = [min(word, room / count) for word in words]             # every column keeps its longest word where that is possible
    extra = [need - word for need, word in zip(needs, words)]
    share = (room - sum(words)) / max(sum(extra), 1e-6)
    return [word + more * share for word, more in zip(words, extra)]


def _code_plan(code, room, size):
    """(size of the letters, height)"""
    longest = max(measure.width(line, 1, code=True) for line in code.lines) or 0.001
    letters = code.letters or int(max(10.0, min(size * 0.75, (room - 0.44) / longest)) * 2) / 2
    rows = sum(measure.lines([Run(line, code=True)], room - 0.4, letters) for line in code.lines)
    return letters, rows * letters * 1.2 / 72 + 0.3


def _least(block, room, size):
    """(height that a block needs, whether it takes more when there is room)"""
    if isinstance(block, Text):
        return sum(_para_height(para, room, size, n == 0) for n, para in enumerate(block.paras)) + 0.1, False
    if isinstance(block, Table):
        return sum(_table_plan(block, room, size)[2]), False
    if isinstance(block, Code):
        return _code_plan(block, room, size)[1], False
    return (2.4 if isinstance(block, Chart) else 1.6), True


def _needs(column, room, size):
    return sum(_least(block, room, size)[0] for block in column) + GAP * (len(column) - 1)


def _divide(block, room, tall, size):
    """(the part that fits, the rest). The first is None when nothing fits."""
    if isinstance(block, Text):
        used, at = 0.1, 0
        for n, para in enumerate(block.paras):
            used += _para_height(para, room, size, n == 0)
            if used > tall:
                break
            at = n + 1
        while 0 < at < len(block.paras) and block.paras[at - 1].kind == "head":
            at -= 1                                     # a small heading stays with its text
        return (Text(block.paras[:at]) if at else None), Text(block.paras[at:])
    if isinstance(block, Table):
        _, widths, heights = _table_plan(block, room, size)
        used, at = heights[0], 1
        while at < len(heights) and used + heights[at] <= tall:
            used, at = used + heights[at], at + 1
        return (Table(block.rows[:at], block.sides, widths) if at > 1 else None), Table(block.rows[:1] + block.rows[at:], block.sides, widths)
    if isinstance(block, Code):
        letters = _code_plan(block, room, size)[0]
        used, at = 0.3, 0
        for line in block.lines:
            used += measure.lines([Run(line, code=True)], room - 0.4, letters) * letters * 1.2 / 72
            if used > tall:
                break
            at += 1
        return (Code(block.lines[:at], letters) if at else None), Code(block.lines[at:], letters)
    return None, block


def _pages(column, room, tall, size, where):
    """The blocks of a column on as many slides as they need."""
    pages, now, left = [], [], list(column)
    while left:
        block = left.pop(0)
        free = tall - (_needs(now, room, size) + GAP if now else 0)
        if _least(block, room, size)[0] <= free:
            now.append(block)
            continue
        part, rest = _divide(block, room, free, size)
        if part is None and not now:
            raise Stop("slides.too-much", f"slide {where} has a part that is too large for a whole slide", "shorten it, or divide it into paragraphs, points or rows")
        pages.append(now + ([part] if part else []))
        now, left = [], [rest] + left
    return pages + [now]


# ---------------------------------------------------------------- writing

def _write_runs(place, runs, size, bold=False, colour=None):
    for run in runs:
        for n, words in enumerate(run.text.split("\v")):
            if n:
                place.add_line_break()
            if not words:
                continue
            letters = place.add_run()
            letters.text = words
            if size:
                letters.font.size = Pt(size)
            if bold or run.bold:
                letters.font.bold = True
            if run.italic:
                letters.font.italic = True
            if run.strike:
                letters._r.get_or_add_rPr().set("strike", "sngStrike")
            if run.code:
                letters.font.name = MONO
            if colour is not None:
                _paint(letters.font.color, colour)
            if re.match(r"(https?://|mailto:)", run.link, re.I):
                letters.hyperlink.address = run.link


def _paint(target, colour):
    if isinstance(colour, str):
        target.rgb = RGBColor.from_string(colour)
    else:
        target.theme_color = colour


def _direction(place, text):
    if measure.right_to_left(text):
        properties = place._p.get_or_add_pPr()
        properties.set("rtl", "1")
        properties.set("algn", "r")


def _write_text(frame, paras, size):
    frame.word_wrap = True
    for n, para in enumerate(paras):
        place = frame.paragraphs[0] if n == 0 else frame.add_paragraph()
        letters = _size(para, size)
        properties = place._p.get_or_add_pPr()
        left, before = _indent(para, size)
        properties.set("marL", str(round(left * 914400)))
        properties.set("indent", str(round(-before * 914400)))
        if para.level:
            properties.set("lvl", str(min(para.level, 4)))
        _direction(place, plain(para.runs))
        place.space_before = Pt(round(_space(para, size, n == 0), 1))
        if para.kind == "bullet":
            etree.SubElement(properties, qn("a:buFont"), typeface="Arial")
            etree.SubElement(properties, qn("a:buChar"), char="\u2013" if para.level % 2 else "\u2022")
        elif para.kind == "number":
            etree.SubElement(properties, qn("a:buFont"), typeface="+mj-lt")
            etree.SubElement(properties, qn("a:buAutoNum"), type="arabicPeriod", **({"startAt": str(para.first)} if para.first > 1 else {}))
        else:
            etree.SubElement(properties, qn("a:buNone"))
        runs = para.runs
        if para.kind == "quote":
            runs = [copy.copy(run) for run in runs]
            for run in runs:
                run.italic = True
        _write_runs(place, runs, letters, para.kind == "head", THEME.ACCENT_1 if para.kind == "head" else None)


def _line(properties, side, colour):
    line = etree.SubElement(properties, qn(f"a:{side}"), w="9525" if colour else "0")
    if colour:
        etree.SubElement(etree.SubElement(line, qn("a:solidFill")), qn("a:schemeClr"), val=colour)
    else:
        etree.SubElement(line, qn("a:noFill"))


class Builder:
    def __init__(self, look, pictures, settings):
        self.look, self.pictures = look, pictures
        self.numbers, self.footer = bool(settings.get("numbers", True)), str(settings.get("footer", "")).strip()
        self.divided, self.count = [], 0

    def slide(self, slide, number):
        columns = [column for column in slide.columns if column]
        simple = len(columns) < 2 and all(isinstance(block, Text) for column in columns for block in column)
        paras = columns[0][0].paras if columns and simple else []
        short = simple and all(para.kind in ("text", "quote") for para in paras)
        cover = "first" if number == 1 else "section"
        if slide.level == 1 and slide.title and short and len(paras) <= (4 if number == 1 else 1) and (not paras or self.look.has_body(cover)):
            self._cover(slide, paras, cover)
            return
        columns = self._beside(columns)
        text = plain(slide.title or []) or " ".join(plain(para.runs) for column in columns for block in column if isinstance(block, Text) for para in block.paras)
        mirrored = measure.right_to_left(text)
        x, y, wide, tall = self.look.body_box
        if not slide.title:
            above, high = self.look.title_box[1], self.look.title_box[3]
            bottom = max(y + tall, above + high)
            y = min(y, above)
            tall = bottom - y
        shares = self._shares(columns)
        room = wide - 0.35 * (len(columns) - 1)
        boxes = []
        for share in shares:
            boxes.append((x, y, room * share, tall))
            x += room * share + 0.35
        if mirrored:
            left, right = self.look.body_box[0], self.look.body_box[0] + wide
            boxes = [(left + right - bx - bw, by, bw, bh) for bx, by, bw, bh in boxes]
        size = next((size for size in SIZES if all(_needs(column, box[2], size) <= tall for column, box in zip(columns, boxes))), None)
        if size:
            pages = [columns]
        else:
            size = SPLIT
            divided = [_pages(column, box[2], tall, size, number) for column, box in zip(columns, boxes)]
            count = max(map(len, divided))
            pages = [[pages[n] if n < len(pages) else [] for pages in divided] for n in range(count)]
            self.divided.append(number)
        for n, page in enumerate(pages):
            title = slide.title if not n or not slide.title else [*slide.title, Run(f" ({n + 1})")]
            self._page(title, page, boxes, size, slide.notes if not n else [])

    @staticmethod
    def _beside(columns):
        """Text and one picture or chart stand next to each other, and a few pictures alone stand in a row."""
        if len(columns) != 1:
            return columns
        seen = [block for block in columns[0] if isinstance(block, (Picture, Chart))]
        rest = [block for block in columns[0] if block not in seen]
        if len(seen) == 1 and rest and all(isinstance(block, Text) for block in rest):
            words = [Text([para for block in rest for para in block.paras])]
            return [seen, words] if columns[0][0] is seen[0] else [words, seen]
        if not rest and 2 <= len(seen) <= 3:
            return [[block] for block in seen]
        return columns

    @staticmethod
    def _shares(columns):
        if len(columns) == 2 and sum(all(isinstance(block, (Picture, Chart)) for block in column) for column in columns) == 1:
            return [0.55 if isinstance(column[0], (Picture, Chart)) else 0.45 for column in columns]
        return [1 / len(columns)] * len(columns) if columns else []

    def _new(self, name):
        self.count += 1
        page = self.look.add(name)
        if name != "first":
            if self.numbers:
                self.look.copy_small(page, KIND.SLIDE_NUMBER)
            if self.footer:
                self.look.copy_small(page, KIND.FOOTER, self.footer)
        return page

    def _title(self, page, runs, box=None):
        """Write the heading, smaller if it would take more than its place."""
        shape = next((s for s in page.placeholders if s.placeholder_format.type in TITLES), None)
        if shape is None or not runs:
            if shape is not None:
                shape._element.getparent().remove(shape._element)
            if not runs:
                return
            shape = page.shapes.add_textbox(*(Inches(v) for v in self.look.title_box))
        _, _, wide, tall = Look.box(shape)
        usual = self.look.size_of(page.slide_layout, 0, True)
        height = measure.line_height(plain(runs))
        size = usual
        while size > 18 and measure.lines(runs, wide - 2 * PAD, size, True) * size * height / 72 > tall - 0.08:
            size -= 2
        place = shape.text_frame.paragraphs[0]
        _write_runs(place, runs, None if size == usual else size)
        _direction(place, plain(runs))

    def _cover(self, slide, paras, name):
        page = self._new(name)
        self._title(page, slide.title)
        shape = next((s for s in page.placeholders if s.placeholder_format.type in BODIES), None)
        if shape is not None and paras:
            for n, para in enumerate(paras):
                place = shape.text_frame.paragraphs[0] if not n else shape.text_frame.add_paragraph()
                _write_runs(place, para.runs, None)
                _direction(place, plain(para.runs))
        elif shape is not None:
            shape._element.getparent().remove(shape._element)
        self._notes(page, slide.notes)

    def _page(self, title, columns, boxes, size, notes):
        texts = [next((block for block in column if isinstance(block, Text)), None) for column in columns]
        count = min(2, sum(text is not None for text in texts))
        page = self._new(("only", "content", "two")[count])
        self._title(page, title)
        free = [s for s in page.placeholders if s.placeholder_format.type in BODIES]
        for column, box in zip(columns, boxes):
            x, y, wide, tall = box
            least = [_least(block, wide, size) for block in column]
            spare = tall - sum(height for height, _ in least) - GAP * (len(column) - 1)
            grow = sum(more for _, more in least)
            for block, (height, more) in zip(column, least):
                if more:
                    height += spare / grow
                if isinstance(block, Text):
                    if free:
                        shape = free.pop(0)
                        shape.left, shape.top, shape.width, shape.height = (Inches(v) for v in (x, y, wide, height))
                    else:
                        shape = page.shapes.add_textbox(*(Inches(v) for v in (x, y, wide, height)))
                    _write_text(shape.text_frame, block.paras, size)
                else:
                    getattr(self, "_" + type(block).__name__.lower())(page, block, (x + PAD, y, wide - 2 * PAD, height), size)
                y += height + GAP
        for shape in free:
            shape._element.getparent().remove(shape._element)
        self._notes(page, notes)

    @staticmethod
    def _notes(page, notes):
        if any(notes):
            page.notes_slide.notes_text_frame.text = "\n".join(notes)

    def _picture(self, page, block, box, _size):
        data, across, down = self.pictures.get(block.name)
        x, y, wide, tall = box
        k = min(wide / across, tall / down)
        w, h = across * k, down * k
        shape = page.shapes.add_picture(io.BytesIO(data), Inches(x + (wide - w) / 2), Inches(y + (tall - h) / 2), Inches(w), Inches(h))
        shape._element.nvPicPr.cNvPr.set("descr", block.alt)

    def _code(self, page, block, box, size):
        shape = page.shapes.add_shape(MSO_SHAPE.RECTANGLE, *(Inches(v) for v in box))
        shape.name = "Code"
        style = shape._element.find(qn("p:style"))              # it would bring a shadow
        shape._element.remove(style)
        shape.fill.solid()
        shape.fill.fore_color.theme_color = THEME.BACKGROUND_2
        shape.line.fill.background()
        frame = shape.text_frame
        frame.word_wrap = True
        frame.margin_left = frame.margin_right = Inches(0.2)
        frame.margin_top = frame.margin_bottom = Inches(0.12)
        shape._element.txBody.find(qn("a:bodyPr")).set("anchor", "t")
        letters = _code_plan(block, box[2], size)[0]
        for n, line in enumerate(block.lines):
            place = frame.paragraphs[0] if not n else frame.add_paragraph()
            place._p.get_or_add_pPr().set("algn", "l")
            _write_runs(place, [Run(line, code=True)], letters, colour=THEME.TEXT_1)

    def _table(self, page, block, box, size):
        letters, widths, heights = _table_plan(block, box[2], size)
        frame = page.shapes.add_table(len(block.rows), len(widths), *(Inches(v) for v in (box[0], box[1], box[2], sum(heights))))
        table = frame.table
        mirrored = measure.right_to_left(" ".join(plain(cell) for cell in block.rows[0]))
        properties = table._tbl.tblPr
        properties.find(qn("a:tableStyleId")).text = "{2D5ABB26-0587-4C30-8999-92F81FD0307C}"          # no style: the lines below are ours
        if mirrored:
            properties.set("rtl", "1")
        for column, wide in zip(table.columns, widths):
            column.width = Inches(wide)
        for n, (row, tall) in enumerate(zip(block.rows, heights)):
            table.rows[n].height = Inches(tall)
            for i, runs in enumerate(row):
                cell = table.cell(n, i)
                cell.margin_left = cell.margin_right = Inches(0.1)
                cell.margin_top = cell.margin_bottom = Inches(0.05)
                place = cell.text_frame.paragraphs[0]
                _write_runs(place, runs, letters, n == 0, self.header if n == 0 else THEME.TEXT_1)
                _direction(place, plain(runs))
                if block.sides[i]:
                    place._p.get_or_add_pPr().set("algn", {"left": "l", "right": "r", "center": "ctr"}[block.sides[i]])
                edge = cell._tc.get_or_add_tcPr()
                edge.set("anchor", "ctr")
                for side in ("lnL", "lnR", "lnT", "lnB"):
                    _line(edge, side, "bg2" if side == "lnB" and n else None)
                if n == 0:
                    etree.SubElement(etree.SubElement(edge, qn("a:solidFill")), qn("a:schemeClr"), val="accent1")
                else:
                    etree.SubElement(edge, qn("a:noFill"))

    @property
    def header(self):
        """Letters that can be read on the first accent colour."""
        for rel in self.look.deck.slide_master.part.rels.values():
            if rel.reltype.endswith("/theme"):
                found = etree.fromstring(rel.target_part.blob).find(".//{*}clrScheme/{*}accent1/{*}srgbClr")
                if found is not None:
                    return on(found.get("val").upper())
        return THEME.BACKGROUND_1

    def _chart(self, page, block, box, _size):
        data = CategoryChartData(number_format="0.##%" if block.percent else "General")
        data.categories = block.names
        for name, values in block.series:
            data.add_series(name, values)
        frame = page.shapes.add_chart(KINDS[block.kind], *(Inches(v) for v in box), data)
        frame._element.nvGraphicFramePr.cNvPr.set("descr", (block.title + ": " if block.title else "") + f"{block.kind} chart of " + ", ".join(name for name, _ in block.series))
        chart = frame.chart
        chart.font.size = Pt(14)
        chart.font.color.theme_color = THEME.TEXT_1
        chart.has_title = bool(block.title)
        if block.title:
            chart.chart_title.text_frame.text = block.title
            letters = chart.chart_title.text_frame.paragraphs[0].runs[0].font
            letters.size, letters.bold = Pt(16), True
            letters.color.theme_color = THEME.TEXT_1
        else:
            chart._chartSpace.chart.get_or_add_autoTitleDeleted().set("val", "1")
        round_one = block.kind in ("pie", "donut")
        chart.has_legend = len(block.series) > 1 or round_one
        if chart.has_legend:
            chart.legend.position, chart.legend.include_in_layout = XL_LEGEND_POSITION.BOTTOM, False
        plot = chart.plots[0]
        shown = [value for _, values in block.series for value in values if value is not None]
        whole = all(value == round(value) for value in shown)
        form = "0.##%" if block.percent and not whole else "0%" if block.percent else "#,##0" if whole else "#,##0.######"
        for n, series in enumerate(plot.series):
            if round_one:
                for i in range(len(block.names)):
                    point = series.points[i].format
                    point.fill.solid()
                    point.fill.fore_color.theme_color = ACCENTS[i]
                    point.line.color.theme_color = THEME.BACKGROUND_1
            elif block.kind == "line":
                series.smooth = False
                series.format.line.width = Pt(2.5)
                series.format.line.color.theme_color = ACCENTS[n]
                series.marker.size = 7
                series.marker.format.fill.solid()
                series.marker.format.fill.fore_color.theme_color = ACCENTS[n]
                series.marker.format.line.color.theme_color = ACCENTS[n]
            else:
                series.format.fill.solid()
                series.format.fill.fore_color.theme_color = ACCENTS[n]
                if block.kind != "area":
                    series.invert_if_negative = False
        if round_one:
            plot.has_data_labels = True
            labels = plot.data_labels
            labels.show_percentage, labels.show_value = True, False
            labels.number_format, labels.number_format_is_linked = "0%", False
            if block.kind == "pie":
                labels.position = XL_LABEL_POSITION.OUTSIDE_END
            return
        if block.kind in ("bar", "column"):
            plot.gap_width, plot.overlap = 60, 0
            if len(shown) <= 12:
                plot.has_data_labels = True
                labels = plot.data_labels
                labels.show_value, labels.position = True, XL_LABEL_POSITION.OUTSIDE_END
                labels.number_format, labels.number_format_is_linked = form, False
        values, names = chart.value_axis, chart.category_axis
        values.tick_labels.number_format, values.tick_labels.number_format_is_linked = form if block.percent else "General" if not whole else "#,##0", False
        values.format.line.fill.background()
        values.major_gridlines.format.line.color.theme_color = THEME.BACKGROUND_2
        names.format.line.color.theme_color = THEME.BACKGROUND_2
        names.has_major_gridlines = False
        names.tick_label_position = XL_TICK_LABEL_POSITION.LOW       # not on top of bars below zero
        if block.kind != "line" and min(shown, default=0) >= 0:
            values.minimum_scale = 0
        if block.kind == "bar":
            names.reverse_order = True                  # the first row on top, as in the table
            values.tick_label_position = XL_TICK_LABEL_POSITION.HIGH

def _same_every_time(path):
    """Take the hour out of the file, so that the same slides give the same bytes."""
    def clean(data, depth=0):
        out = io.BytesIO()
        with zipfile.ZipFile(io.BytesIO(data)) as old, zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as new:
            for entry in old.infolist():
                content = old.read(entry)
                if entry.filename.endswith(".xlsx") and not depth:
                    content = clean(content, 1)
                elif entry.filename == "docProps/core.xml":
                    content = re.sub(rb"(<dcterms:(?:created|modified)[^>]*>)[^<]*", rb"\g<1>2020-01-01T00:00:00Z", content)
                fresh = zipfile.ZipInfo(entry.filename, (2020, 1, 1, 0, 0, 0))
                fresh.compress_type = zipfile.ZIP_DEFLATED
                new.writestr(fresh, content)
        return out.getvalue()

    with open(path, "rb") as f:
        data = f.read()
    with open(path, "wb") as f:
        f.write(clean(data))


def write(source, pictures, template, settings, out_dir):
    about, slides = read(source)
    builder = Builder(Look(settings, template), Pictures(pictures), settings)
    for number, slide in enumerate(slides, 1):
        builder.slide(slide, number)
    deck = builder.look.deck
    card = deck.core_properties
    if template:
        card.subject = card.keywords = card.comments = card.category = ""
    card.title = about.get("title") or plain(slides[0].title or []) or "Slides"
    card.author, card.last_modified_by = about.get("author", ""), ""
    out = os.path.join(out_dir, "slides.pptx")
    deck.save(out)
    _same_every_time(out)
    props = {"format": "pptx", "slides": builder.count}
    if builder.divided:
        props["divided"] = builder.divided
    unused = [entry.filename for entry in builder.pictures.names.values() if entry.filename not in builder.pictures.used]
    if unused:
        props["unused_pictures"] = unused[:20]
    return {"document": {"path": out, "format": "pptx", "props": props}}
