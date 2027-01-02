"""Find the places of a PDF that are meant to be filled in, and put a form field on each."""
import itertools
import re

import fitz

NEAR = 1.5                  # points that two lines may be apart and still meet
LOW, TALL = 9, 18           # points: the least height to write in, and the height of a field on a line
BOX = (5, 20)               # points: the sides of a box to tick
REACH = 14                  # points between a line and its label
TICKS = set("\u2610\u25a1\u25a2\u274f\u2750\u2751\u2752\u25fb\u25fd\uf06f\uf0a8\uf071\uf072")
MOST_LINES = 6000
MOST_CORNERS = 2000         # the fullest tax form has about 500


def _overlap(a, b, c, d):
    return min(b, d) - max(a, c)


def _shared(a, b):
    """The area that two boxes share. Much faster than asking PyMuPDF, and it is asked for every word and box."""
    return max(0.0, min(a.x1, b.x1) - max(a.x0, b.x0)) * max(0.0, min(a.y1, b.y1) - max(a.y0, b.y0))


def _light(color):
    return color is None or 0.299 * color[0] + 0.587 * color[1] + 0.114 * color[2] > 0.82


def _joined(lines):
    """Pieces of one line become one line. Each is (place across, start, end)."""
    made = []
    for place, start, end in sorted(lines):
        close = itertools.takewhile(lambda line: place - line[0] <= NEAR, reversed(made))
        other = next((line for line in close if start <= line[2] + NEAR and end >= line[1] - NEAR), None)
        if other:
            other[1], other[2] = min(other[1], start), max(other[2], end)
        else:
            made.append([place, start, end])
    return [tuple(line) for line in made]


def _artwork(page):
    """The level lines, the upright lines, the boxes to tick and the dark areas of a page."""
    level, upright, ticks, dark, tinted = [], [], [], [], []
    for path in page.get_drawings():
        rect, kinds = path["rect"], {item[0] for item in path["items"]}
        stroke, fill = path.get("color"), path.get("fill")
        drawn = stroke is not None and path["type"] != "f" and (path.get("stroke_opacity") or 0) > 0
        small = BOX[0] <= rect.width <= BOX[1] and BOX[0] <= rect.height <= BOX[1] and abs(rect.width - rect.height) < 2.5
        if fill is not None and not _light(fill) and min(rect.width, rect.height) > 3 and not small:
            dark.append(rect)
        white = fill is not None and min(fill) >= 0.995
        if fill is not None and not white and rect.width > 40 and rect.height > 20:
            tinted.append(rect)
        if "c" in kinds:
            if drawn and small and _light(fill):
                ticks.append(rect)          # round, or with round corners
            elif drawn and rect.width > 30 and rect.height >= LOW and sum(item[0] == "c" for item in path["items"]) in (4, 8) and "l" in kinds:
                level += [(rect.y0, rect.x0, rect.x1), (rect.y1, rect.x0, rect.x1)]
                upright += [(rect.x0, rect.y0, rect.y1), (rect.x1, rect.y0, rect.y1)]
            continue
        for item in path["items"]:
            if item[0] == "re":
                box = item[1]
                if min(box.width, box.height) <= 2.5:           # a line that was drawn as a thin box
                    if box.width >= box.height:
                        level.append(((box.y0 + box.y1) / 2, box.x0, box.x1))
                    else:
                        upright.append(((box.x0 + box.x1) / 2, box.y0, box.y1))
                elif drawn or fill is not None and (not white or any(box in area for area in tinted)):
                    level += [(box.y0, box.x0, box.x1), (box.y1, box.x0, box.x1)]
                    upright += [(box.x0, box.y0, box.y1), (box.x1, box.y0, box.y1)]
            elif item[0] == "l" and drawn:
                a, b = item[1:3]
                if abs(a.y - b.y) < 0.5:
                    level.append(((a.y + b.y) / 2, *sorted((a.x, b.x))))
                elif abs(a.x - b.x) < 0.5:
                    upright.append(((a.x + b.x) / 2, *sorted((a.y, b.y))))
            if len(level) + len(upright) > MOST_LINES * 4:
                return [], [], [], dark             # a map or a technical drawing
    level, upright = _joined(level), _joined(upright)
    if len(level) + len(upright) > MOST_LINES:
        return [], [], [], dark
    return level, upright, ticks, dark


def _open_ends(level, upright):
    """Rows often have no line at the edge of the page. Close them where the lines above and below end together."""
    made = []
    for side in (1, 2):
        ends = sorted(level, key=lambda line: (round(line[side]), line[0]))
        for one, two in zip(ends, ends[1:]):
            x = one[side]
            if abs(x - two[side]) <= 2 and LOW <= two[0] - one[0] <= 80 and min(one[2] - one[1], two[2] - two[1]) >= 40 and not any(
                    abs(other[0] - x) <= 2 and _overlap(other[1], other[2], one[0], two[0]) > 2 for other in upright):
                made.append((x, one[0], two[0]))
    return made


def _cells(level, upright):
    """The smallest boxes that the lines enclose."""
    points = {}
    for n, (x, top, bottom) in enumerate(upright):
        for m, (y, left, right) in enumerate(level):
            if left - NEAR <= x <= right + NEAR and top - NEAR <= y <= bottom + NEAR:
                points[n, m] = x, y
    if len(points) > MOST_CORNERS:
        return None                 # squared paper
    along, down = {}, {}
    for n, m in points:
        along.setdefault(m, []).append(n)
        down.setdefault(n, []).append(m)
    cells = []
    for (n, m), (x, y) in points.items():
        rights = sorted((k for k in along[m] if upright[k][0] > x + NEAR), key=lambda k: upright[k][0])
        lows = sorted((k for k in down[n] if level[k][0] > y + NEAR), key=lambda k: level[k][0])
        found = next((fitz.Rect(x, y, upright[i][0], level[j][0]) for j in lows for i in rights if (i, j) in points), None)
        if found:
            cells.append(found)
    return cells


def _letters(page):
    """Every letter with its box, in reading order of the lines: [[(character, box, size)]]."""
    lines = []
    for block in page.get_text("rawdict", flags=fitz.TEXT_PRESERVE_WHITESPACE | fitz.TEXT_MEDIABOX_CLIP)["blocks"]:
        for line in block.get("lines", []):
            if abs(line["dir"][1]) < 0.01 and line["dir"][0] > 0:
                lines.append([(char["c"], fitz.Rect(char["bbox"]), span["size"]) for span in line["spans"] for char in span["chars"]])
    return lines


def _words(lines):
    """[(text, box)] for every run of letters without a wide gap, leaving out dots and underscores to write on."""
    words = []
    for line in lines:
        text, box = "", None
        for char, rect, size in line:
            if char.isspace() or char in "_\u2026" or char in TICKS:
                if text:
                    words.append((text, box))
                text, box = "", None
            else:
                if text and rect.x0 - box.x1 > size:
                    words.append((text, box))
                    text, box = "", None
                text, box = text + char, rect if box is None else box | rect
        if text:
            words.append((text, box))
    return [(text, box) for text, box in words if not re.fullmatch(r"[._\-\u2013\u2014]{4,}", text)]


def _blanks(lines):
    """Runs of underscores or dots to write on, and characters that are an empty box."""
    runs, ticks = [], []
    for line in lines:
        ticks += [fitz.Rect(rect.x0, rect.y1 - min(rect.height, rect.width * 1.25), rect.x1, rect.y1) for char, rect, _ in line if char in TICKS]
        text = "".join(char for char, _, _ in line)
        for found in re.finditer(r"_(?:\s?_){2,}|(?:\.\s?){10,}|\u2026(?:\s?\u2026){3,}", text):
            if found[0][0] != "_" and text[found.end():].strip():
                continue            # it leads to a page number or a price
            first, last = line[found.start()], line[found.end() - 1]
            if last[1].x1 - first[1].x0 > 12:
                # The line is drawn just below the foot of the letters.
                base = first[1].y1 - 0.15 * first[1].height
                runs.append((base, first[1].x0, last[1].x1))
    return runs, ticks


class Page:
    def __init__(self, page):
        lines = _letters(page)
        self.words = _words(lines)
        self.width, self.height = page.rect.width, page.rect.height
        level, upright, ticks, self.dark = _artwork(page)
        self.pictures = [fitz.Rect(info["bbox"]) for info in page.get_image_info()]
        runs, signs = _blanks(lines)
        self.taken, self.fields = [], []
        cells = _cells(level, upright + _open_ends(level, upright))
        if cells is None:
            level, cells = [], []
        cells = [cell for cell in cells if min(cell.width, cell.height) >= BOX[0]]
        self._tick_boxes(ticks + signs, cells)
        self._combs(cells)
        self._boxes(cells, upright)
        edges = [(y, cell.x0, cell.x1) for cell in cells for y in (cell.y0, cell.y1)]
        free = [line for line in level if line[2] - line[1] >= 20 and sum(
            max(0, _overlap(line[1], line[2], x0, x1)) for y, x0, x1 in edges if abs(line[0] - y) <= NEAR) <= 0.6 * (line[2] - line[1])]
        self._lines(free, runs, upright)

    def _inside(self, rect, share=0.5):
        """The words that lie in a place."""
        return [(text, box) for text, box in self.words if _shared(box, rect) > share * abs(box)]

    def _free(self, rect):
        """Whether nobody has this place yet, and it is not on a dark area or a picture."""
        return (not any(_shared(rect, other) > 0.2 * min(abs(rect), abs(other)) for other in self.taken)
                and not any(_shared(rect, dark) > 0.5 * abs(rect) for dark in self.dark)
                and not any(_shared(rect, picture) > 0.5 * abs(rect) and abs(picture) < 0.8 * self.width * self.height for picture in self.pictures))

    def _add(self, kind, rect, place=None, **more):
        rect = fitz.Rect(rect)
        if rect.is_empty or not self._free(rect):
            return False
        self.taken.append(rect)
        self.fields.append({"kind": kind, "rect": rect, "label": self._label(kind, place or rect), **more})
        return True

    # Labels -----------------------------------------------------------------------------------------------------------------

    def _phrase(self, words):
        text = " ".join(text for text, _ in words)
        text = re.sub(r"\s+", " ", re.sub(r"[_.\u2026]{3,}", " ", text)).strip(" :;,.*-\u2013\u2014")
        return text if len(text) <= 60 else text[:60].rsplit(" ", 1)[0]

    def _beside(self, rect, left):
        """The words of one phrase right next to a place."""
        row = [(text, box) for text, box in self.words if _overlap(box.y0, box.y1, rect.y0, rect.y1) > 0.4 * min(box.height, rect.height)]
        row.sort(key=lambda word: word[1].x0, reverse=left)
        found, edge, gap = [], rect.x0 if left else rect.x1, 40
        for text, box in row:
            away = edge - box.x1 if left else box.x0 - edge
            if away < -3:
                continue
            if found and abs(box.y1 - found[0][1].y1) > 0.5 * box.height:
                continue            # another line beside a tall place
            if away > gap or any(_overlap(min(edge, box.x0), max(edge, box.x1), other.x0, other.x1) > 2
                                 and _overlap(rect.y0, rect.y1, other.y0, other.y1) > 2 for other in self.taken if other != rect):
                break
            found.append((text, box))
            edge, gap = (box.x0 if left else box.x1), 0.8 * box.height
            if left and len(found) > 1 and text.endswith((":", ".")) and len(text) > 2:
                found.pop()         # the end of what was said before
                break
        return found[::-1] if left else found

    def _above(self, rect, down=False):
        edge = rect.y1 if down else rect.y0
        near = [(text, box) for text, box in self.words if _overlap(box.x0, box.x1, rect.x0 - 2, rect.x1) > 0.5 * box.width
                and -3 <= (box.y0 - edge if down else edge - box.y1) <= REACH]
        if not near:
            return []
        first = min(box.y0 if down else -box.y1 for _, box in near)
        return sorted((word for word in near if abs((word[1].y0 if down else -word[1].y1) - first) < 3), key=lambda word: word[1].x0)

    def _label(self, kind, rect):
        if kind == "tick":
            return self._phrase(self._beside(rect, left=False) or self._beside(rect, left=True))
        return self._phrase(self._inside(rect) or self._beside(rect, left=True) or self._above(rect) or self._above(rect, down=True))

    # Places -----------------------------------------------------------------------------------------------------------------

    def _tick_boxes(self, drawn, cells):
        small = [cell for cell in cells if cell.width <= BOX[1] and cell.height <= BOX[1] and abs(cell.width - cell.height) < 2.5]
        for rect in drawn + small:
            if self._inside(rect, 0.3):
                continue
            if rect in small and any(other is not rect and _overlap(rect.y0, rect.y1, other.y0, other.y1) > 0.7 * rect.height
                                     and min(abs(rect.x0 - other.x1), abs(rect.x1 - other.x0)) <= 3 for other in cells):
                continue            # one of a row of boxes, one for each letter
            self._add("tick", rect)

    def _combs(self, cells):
        """A row of small boxes of the same size is one field with a box for each letter."""
        small = sorted((cell for cell in cells if 7 <= cell.width <= 30 and LOW <= cell.height <= 36 and cell.width < 2 * cell.height),
                       key=lambda cell: (round(cell.y0), cell.x0))
        rows = []
        for cell in small:
            row = rows[-1] if rows else None
            if row and abs(row[-1].y0 - cell.y0) < NEAR and abs(row[-1].y1 - cell.y1) < NEAR and -NEAR <= cell.x0 - row[-1].x1 <= 3 \
                    and abs(row[-1].width - cell.width) < 2:
                row.append(cell)
            else:
                rows.append([cell])
        for row in rows:
            whole = row[0] | row[-1]
            stacked = any(other is not row and len(other) == len(row) and abs(other[0].x0 - row[0].x0) < NEAR and abs(other[-1].x1 - row[-1].x1) < NEAR
                          and min(abs(other[0].y0 - row[0].y1), abs(other[0].y1 - row[0].y0)) < NEAR for other in rows)
            if len(row) > 1 and not stacked and not self._inside(whole, 0.3):       # stacked ones are a table or a calendar
                self._add("text", whole, comb=len(row))

    def _boxes(self, cells, upright):
        for cell in sorted(cells, key=abs):
            if cell.width < 18 or cell.height < LOW or abs(cell) > 0.5 * self.width * self.height:
                continue
            words = self._inside(cell)
            if not words:
                room = cell
            else:
                low, right = max(box.y1 for _, box in words), max(box.x1 for _, box in words)
                text = " ".join(text for text, _ in words)
                lines = (low - min(box.y0 for _, box in words)) / max(box.height for _, box in words)
                if cell.y1 - low >= LOW + 1 and lines < 2.7 and len(text) < 160:
                    room = fitz.Rect(cell.x0, low, cell.x1, cell.y1)        # a caption at the top
                elif lines < 1.7 and text.rstrip().endswith((":", "$", "\u20ac", "\u00a3")) and cell.x1 - right >= 30:
                    room = fitz.Rect(right + 1, cell.y0, cell.x1, cell.y1)
                else:
                    continue
            if any(_shared(room, other) > 0.02 * abs(room) for other in self.taken):
                continue            # it holds fields of its own
            parts = [cell] if words else self._parts(room, room.y1, upright)
            for part in parts:
                place = part if len(parts) > 1 else None
                self._add("text", fitz.Rect(max(part.x0, room.x0), room.y0, part.x1, room.y1) + (1, 1, -1, -1), cell if words else place, tall=room.height >= 34)

    def _parts(self, rect, y, upright):
        """A short upright line divides a place, as between a signature and its date, if each side has its own label below."""
        cuts = sorted(x for x, top, bottom in upright if rect.x0 + 15 < x < rect.x1 - 15 and top < y - 4 and bottom > y - 3)
        parts = [fitz.Rect(start, rect.y0, end, rect.y1) for start, end in zip([rect.x0, *cuts], [*cuts, rect.x1])]
        return parts if all(self._above(fitz.Rect(part.x0, y, part.x1, y), down=True) for part in parts) else [rect]

    def _lines(self, level, runs, upright):
        """Lines to write on. A line that only divides the page has no label, and one under words is there to stress them."""
        level = sorted(level)
        for line in sorted([*level, *runs], key=lambda line: (round(line[0]), line[1])):
            y, left, right = line
            above = [(text, box) for text, box in self.words if _overlap(box.x0, box.x1, left, right) > 0.3 * box.width and -2 < y - box.y1 + 0.2 * box.height < 60]
            resting = [box for _, box in above if y - box.y1 < 0.35 * box.height]
            if sum(_overlap(box.x0, box.x1, left, right) for box in resting) > 0.45 * (right - left):
                continue
            if resting:             # a label that stands on its own line, but not a heading or a paragraph above a rule
                if not max(above, key=lambda word: (word[1] in resting, word[1].x1))[0].endswith((":", "$", "\u20ac", "\u00a3")):
                    continue
                left = max(box.x1 for box in resting) + 2
                if right - left < 20:
                    continue
            ceiling = max([box.y1 - 0.15 * box.height for _, box in above if box not in resting] + [other[0] for other in level
                          if other[0] < y - NEAR and _overlap(other[1], other[2], left, right) > 5] + [0])
            height = min(TALL, y - ceiling - 0.5)
            if height < LOW - 1:
                continue
            rect = fitz.Rect(left, y - height, right, y)
            row = fitz.Rect(left, y - min(height, 12), right, y)
            same = [other for other in level if abs(other[1] - line[1]) < 3 and abs(other[2] - line[2]) < 3 and 12 <= abs(other[0] - y) <= 42]
            if line not in runs and not resting and not self._beside(row, left=True) and not self._above(fitz.Rect(left, y, right, y), down=True) \
                    and not same and not self._beside(row, left=False):
                continue
            parts = self._parts(rect, y, upright)
            if line not in runs and right - left > 0.6 * self.width and len(parts) == 1 and not same and not resting and not self._beside(row, left=True):
                continue            # from edge to edge, above or below a paragraph
            for part in parts:
                self._add("text", part, fitz.Rect(part.x0, row.y0, part.x1, y))


def _upright(doc, number):
    """A page the way it is read, without a turn, and the matrix from there to the place in the file."""
    page = doc[number]
    if not page.rotation:
        return page, None
    copy = fitz.open()
    made = copy.new_page(width=page.rect.width, height=page.rect.height)
    turn = page.rotation
    page.set_rotation(0)
    try:
        made.show_pdf_page(made.rect, doc, number, rotate=-turn)
    finally:
        page.set_rotation(turn)
    return made, copy


def _pages(text, count):
    if not text.strip():
        return list(range(count))
    chosen = set()
    for part in text.split(","):
        found = re.fullmatch(r"\s*(\d+)\s*(?:-\s*(\d+)\s*)?", part)
        if not found or not 1 <= int(found[1]) <= int(found[2] or found[1]) <= count:
            raise ValueError(f"pages {text!r} is not a list such as 1,3-5 of the {count} pages in this PDF")
        chosen.update(range(int(found[1]) - 1, int(found[2] or found[1])))
    return sorted(chosen)


def _name(label, kind, used):
    """A name that says what the field is for. A dot would split it into levels."""
    name = re.sub(r"\s+", " ", re.sub(r"[.\x00-\x1f]", " ", label)).strip() or {"tick": "Tick"}.get(kind, "Field")
    unique, n = name, 1
    while unique in used:
        n += 1
        unique = f"{name} {n}"
    used.add(unique)
    return unique


def _order(fields):
    """Reading order, for the Tab key: fields beside each other belong to one row."""
    rows = []
    for field in sorted(fields, key=lambda field: field["rect"].y1):
        if rows and field["rect"].y1 - rows[-1][0]["rect"].y1 < 6:
            rows[-1].append(field)
        else:
            rows.append([field])
    return [field for row in rows for field in sorted(row, key=lambda field: field["rect"].x0)]


def add_fields(doc, settings):
    """Put the fields in, and return how many of each kind, and the pages without any."""
    used = {widget.field_name for page in doc for widget in page.widgets() or ()}
    counts, without, empty = {"text": 0, "tick": 0}, [], []
    for number in _pages(str(settings.get("pages", "")), len(doc)):
        shown, copy = _upright(doc, number)
        found = Page(shown)
        page = doc[number]
        there = [widget.rect * page.rotation_matrix for widget in page.widgets() or ()]
        fields = _order(found.fields)
        if not found.words and not fields:
            empty.append(number + 1)
        elif not fields and not there:
            without.append(number + 1)
        for field in fields:
            rect = field["rect"]
            if any(_shared(rect, other) > 0.2 * min(abs(rect), abs(other)) for other in there):
                continue
            widget = fitz.Widget()
            widget.field_name = _name(field["label"], field["kind"], used)
            widget.field_label = field["label"] or widget.field_name
            widget.rect = rect * page.derotation_matrix      # PyMuPDF places fields as if the page was not turned
            widget.border_width = 0
            if field["kind"] == "tick":
                widget.field_type, widget.field_value = fitz.PDF_WIDGET_TYPE_CHECKBOX, False
            else:
                widget.field_type = fitz.PDF_WIDGET_TYPE_TEXT
                widget.text_font, widget.text_fontsize = "Helv", float(settings.get("font_size", 0))
                if field.get("comb"):
                    widget.text_maxlen, widget.field_flags = field["comb"], 1 << 24
                elif field.get("tall"):
                    widget.field_flags = fitz.PDF_TX_FIELD_IS_MULTILINE
                    widget.text_fontsize = widget.text_fontsize or 10
            xref = page.add_widget(widget).xref
            if page.rotation:       # the letters have to turn with the page
                doc.xref_set_key(xref, "MK/R", str(page.rotation))
                page.load_widget(xref).update()
            counts[field["kind"]] += 1
        if copy:
            copy.close()
    return counts, without, empty
