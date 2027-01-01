"""Set questions and answers on sheets of cards, with every answer behind its question."""
import csv
import io
import os
import re
import tempfile

import typst

from photo_calendar import PAPERS, _quoted

EDGE = 8            # millimetres that most printers leave white
INSET = 4           # millimetres between the words and the cut
SMALLEST = 6        # points; smaller words are hard to read on paper
MOST_CARDS = 2000
FRONTS = {"front", "question", "term", "word", "prompt", "q"}
BACKS = {"back", "answer", "definition", "translation", "meaning", "a"}
# These scripts are written without spaces, so a line can end inside a word.
UNSPACED = re.compile(r"[\u0e00-\u0eff\u1000-\u109f\u1780-\u17ff\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff]|[\U00020000-\U0003ffff]")

# Fonts that hold every Arabic, Persian, Urdu and Hebrew letter, for macOS, Windows and Linux. Without one of them the
# letters of a word can come from two fonts, and then they do not join.
LATIN = "Libertinus Serif"         # comes with the typesetter
JOINED = ("Noto Naskh Arabic", "Geeza Pro", "Segoe UI", "Arial", "Tahoma", "DejaVu Sans")

# Words made smaller until all lines and the widest single word fit the card.
FITTED = """#let side(card, lines, words, lang, wide, high, start) = context {
  set text(lang: lang, font: FONTS) if lang != none
  let body = lines.map(line => text(line)).join(linebreak())
  let fits(size) = (measure(block(width: wide, text(size: size, body))).height <= high
    and words.all(word => measure(text(size: size, word)).width <= wide))
  let size = start
  while size > SMALLESTpt and not fits(size) { size = calc.max(SMALLESTpt, size * 0.94) }
  if not fits(size) { panic("too long " + card) }
  text(size: size, body)
}""".replace("SMALLEST", str(SMALLEST)).replace("FONTS", "(" + ", ".join(map(_quoted, JOINED)) + ")")


def _table(text):
    """The rows of the list, split at the mark that gives most of them a front and a back."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    best, unclosed = [], False
    for mark in "\t;,":
        try:
            rows = [(number, [cell.strip() for cell in row]) for number, row in enumerate(csv.reader(io.StringIO(text, newline=""), delimiter=mark, strict=True), 1)]
        except csv.Error:
            unclosed = True
            continue
        rows = [(number, row) for number, row in rows if any(row)]
        # Two cells are a card. More of them mean that the mark also stands inside the words.
        score = [sum(len(row) == 2 for _, row in rows), sum(len(row) > 2 for _, row in rows)]
        # In a tie, prefer the delimiter that recognized the quoted fields.
        if any(score):
            score.append(-sum(cell.count('"') for _, row in rows for cell in row))
        if not best or score > best[0]:
            best = [score, rows]
    if not best or unclosed and not any(best[0]):
        raise ValueError("the list has a quotation mark that is never closed. Save it again as CSV")
    return best[1]


def _cards(text, first_row):
    rows = _table(text)
    if rows and (first_row == "headings" or first_row == "auto" and len(rows[0][1]) > 1
                 and rows[0][1][0].lower() in FRONTS and rows[0][1][1].lower() in BACKS):
        rows = rows[1:]
    if not rows:
        raise ValueError("the list has no cards. Write the front and the back of one card in each row")
    if len(rows) > MOST_CARDS:
        raise ValueError(f"the list has {len(rows)} cards. Split it into lists of at most {MOST_CARDS}")
    cards = []
    for number, row in rows:
        if any(row[2:]):
            raise ValueError(f"row {number} has more than a front and a back. Put words that hold a comma in quotation marks")
        front, back = (row + [""])[:2]
        if not front or not back:
            raise ValueError(f"row {number} has no {'back' if front else 'front'}. Write the front and the back in two cells")
        cards.append((front, back))
    return cards


def _behind(place, columns, rows, sideways):
    """Where the back of a card goes, so that it lies behind the front once the paper is turned over."""
    row, column = divmod(place, columns)
    return row * columns + columns - 1 - column if sideways else (rows - 1 - row) * columns + column


def write(text, s, out_dir, undated, language):
    width, height = float(s.get("card_width", 90)), float(s.get("card_height", 55))
    cards = _cards(text, str(s.get("first_row", "auto")))
    paper = PAPERS[str(s.get("paper", "a4"))]
    # Turn the paper the way that holds more cards.
    ways = [(int((w - 2 * EDGE + 1e-6) // width), int((h - 2 * EDGE + 1e-6) // height), w, h) for w, h in (paper, paper[::-1])]
    columns, rows, page_w, page_h = max(ways, key=lambda way: way[0] * way[1])
    places = columns * rows
    if not places:
        raise ValueError(f"a card of {width:g} by {height:g} mm does not fit on this paper. Make the card smaller or the paper larger")
    # The long edge of upright paper is at its side, that of lying paper is at its top.
    sideways = (str(s.get("turn", "long-edge")) == "long-edge") == (page_h > page_w)
    left, top = (page_w - columns * width) / 2, (page_h - rows * height) / 2
    wide, high = width - 2 * INSET, height - 2 * INSET
    size, numbers = float(s.get("text_size", 20)), bool(s.get("numbers", True))
    parts = [undated, f"#set page(width: {page_w}mm, height: {page_h}mm, margin: 0mm)",
             f"#set text(font: ({', '.join(map(_quoted, (LATIN, *JOINED)))}))", FITTED]

    def put(x, y, what):
        return f"#place(dx: {x:.3f}mm, dy: {y:.3f}mm, {what})"

    def listed(values):
        return "(" + "".join(_quoted(value) + ", " for value in values) + ")"

    def side(number, words, place, turned):
        lines = [" ".join(line.split()) for line in words.split("\n")]
        whole = dict.fromkeys(word for line in lines for word in line.split() if not UNSPACED.search(word))
        lang = language(words)
        inside = (f"align(center + horizon, side({_quoted(number)}, {listed(lines)}, {listed(whole)}, {_quoted(lang) if lang else 'none'}, "
                  f"{wide:.3f}mm, {high:.3f}mm, {size:g}pt))")
        if numbers:
            inside += f" + place(bottom + right, dx: {INSET - 1.5}mm, dy: {INSET - 1.5}mm, text(size: 6pt, fill: luma(130), {_quoted(number)}))"
        box = f"box(width: {width:.3f}mm, height: {height:.3f}mm, inset: {INSET}mm, {inside})"
        return put(left + place % columns * width, top + place // columns * height, f"rotate(180deg, {box})" if turned else box)

    sheets = [cards[n:n + places] for n in range(0, len(cards), places)]
    for number, sheet in enumerate(sheets):
        if number:
            parts.append("#pagebreak()")
        first = number * places + 1
        parts += [side(first + place, front, place, False) for place, (front, _) in enumerate(sheet)]
        # Lines from edge to edge, so that a paper cutter can follow them. Only here: the two sides never meet exactly.
        parts += [put(left + n * width, 0, f"line(length: {page_h}mm, angle: 90deg, stroke: 0.3pt + luma(170))") for n in range(columns + 1)]
        parts += [put(0, top + n * height, f"line(length: {page_w}mm, stroke: 0.3pt + luma(170))") for n in range(rows + 1)]
        parts.append("#pagebreak()")
        # Paper turned over its top shows the backs the other way up. Turn them, so that every card turns like a page.
        parts += [side(first + place, back, _behind(place, columns, rows, sideways), not sideways) for place, (_, back) in enumerate(sheet)]
    with tempfile.TemporaryDirectory(dir=out_dir) as folder:
        source = os.path.join(folder, "cards.typ")
        with open(source, "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(parts) + "\n")
        try:
            made = typst.compile(source)
        except typst.TypstError as exc:
            long = re.search(r"too long (\d+)", str(exc))
            if not long:
                raise
            raise ValueError(f"card {long[1]} holds more words than fit at {SMALLEST} points. Shorten it or make the cards larger") from None
    out = os.path.join(out_dir, "flash-cards.pdf")
    with open(out, "wb") as f:
        f.write(made)
    return {"document": {"path": out, "format": "pdf", "props": {
        "cards": len(cards), "sheets": len(sheets), "pages": 2 * len(sheets), "cards_on_a_sheet": places, "bytes": len(made)}}}
