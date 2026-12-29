"""The sheet a person fills in by hand: where every box is, and the PDF to print.

All places are in millimetres from the top left corner of the frame, which is the area between the outer edges of the
square markers. The same frame is printed on A4 and on US Letter, so reading a photo does not depend on the paper.
"""
import os
import unicodedata
import zlib

import cv2

FRAME = (196.0, 240.0)
MARKER = 8.0                                # printed size of a marker, eight of them down the two sides
COLUMNS, ROWS = 10, 12
CELL = (17.7, 20.0)
GRID_LEFT = 9.5
BASELINE, X_HEIGHT, CAPITALS = 14.0, 9.0, 5.5       # lines in a box, from its top
LABEL = (4.6, 3.9)                          # the corner of a box that holds the printed letter
MARK_LABEL = (12.5, 3.9)
CODE = (180.0, -17.5, 15.0)                 # left, top and size of the square code with the name
PAPER = {"a4": (210.0, 297.0), "us-letter": (215.9, 279.4)}
PAGES = 3
LONGEST_NAME = 40

SMALL = "abcdefghijklmnopqrstuvwxyz"
SIGNS = ".,:;!?'\"()[]{}/\\|-_+=*#%&@~<>$\u20ac\u00a3"
LETTERS = "\u00df\u00e6\u0153\u00f8\u0142\u0111\u00c6\u0152\u00d8\u0141\u0110"
MARKS = {                                   # combining mark: a letter that shows it
    "\u0301": "\u00e9", "\u0300": "\u00e8", "\u0302": "\u00ea", "\u0308": "\u00eb", "\u0303": "\u00f1",
    "\u030a": "\u00e5", "\u030c": "\u010d", "\u0306": "\u0103", "\u0327": "\u00e7", "\u0328": "\u0105",
    "\u030b": "\u0151"}
DRAWN = {                                   # letters that many PDF viewers cannot print: a plain letter and strokes over it
    "\u0111": ("d", [[(0.75, -1.95), (1.85, -1.95)]]), "\u0110": ("D", [[(-0.3, -1.15), (0.95, -1.15)]]),
    "\u0142": ("l", [[(-0.05, -0.95), (0.75, -1.55)]]), "\u0141": ("L", [[(-0.2, -0.9), (1.0, -1.6)]]),
    "\u010d": ("c", [[(0.35, -2.75), (0.8, -2.15), (1.25, -2.75)]]),
    "\u0103": ("a", [[(0.4, -2.75), (0.55, -2.35), (0.9, -2.2), (1.25, -2.35), (1.4, -2.75)]]),
    "\u0105": ("a", [[(1.6, 0.0), (1.35, 0.35), (1.45, 0.7), (1.8, 0.7)]]),
    "\u0151": ("o", [[(0.55, -2.15), (0.85, -2.75)], [(1.1, -2.15), (1.4, -2.75)]])}
CHARACTERS = [*SMALL, *SMALL.upper(), *"0123456789", *SIGNS, *LETTERS, *MARKS]
assert len(CHARACTERS) <= COLUMNS * ROWS


def markers(page):
    """{marker number: its four corners}, clockwise from the top left. Every page has its own eight numbers."""
    places = {}
    for n in range(8):
        left = 0.0 if n < 4 else FRAME[0] - MARKER
        top = (n % 4) * (FRAME[1] - MARKER) / 3
        places[page * 8 + n] = [(left, top), (left + MARKER, top), (left + MARKER, top + MARKER), (left, top + MARKER)]
    return places


def cells():
    """[(character, left, top)] of every box."""
    return [(char, GRID_LEFT + n % COLUMNS * CELL[0], n // COLUMNS * CELL[1]) for n, char in enumerate(CHARACTERS)]


def label_size(char):
    return MARK_LABEL if char in MARKS else LABEL


def dictionary():
    return cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)


def clean_name(text):
    """The first line with something on it, short enough to print."""
    for line in str(text).lstrip("\ufeff").splitlines():
        line = " ".join("".join(c for c in line if unicodedata.category(c)[0] != "C" or c == "\t").split())
        if line:
            return line[:LONGEST_NAME].strip()
    return ""


class _Page:
    """Drawing commands for one page. PDF counts points upwards from the bottom left corner."""

    def __init__(self, paper):
        self.width, self.height = PAPER[paper]
        self.left = (self.width - FRAME[0]) / 2
        self.top = 26.0 if paper == "a4" else 25.0
        self.parts = []

    def _at(self, x, y):
        return f"{(self.left + x) * 72 / 25.4:.2f} {(self.height - self.top - y) * 72 / 25.4:.2f}"

    def box(self, x, y, width, height, grey=0.0):
        size = f"{width * 72 / 25.4:.2f} {height * 72 / 25.4:.2f}"
        self.parts.append(f"{grey:g} g {self._at(x, y + height)} {size} re f")

    def line(self, x1, y1, x2, y2, grey, width=0.2, dash=""):
        self.parts.append(f"{grey:g} G {width * 72 / 25.4:.2f} w [{dash}] 0 d {self._at(x1, y1)} m {self._at(x2, y2)} l S")

    def text(self, x, y, text, size, grey=0.0):
        """In Helvetica, which every PDF viewer has. Characters outside Western European text are left out."""
        body = text.encode("cp1252", "ignore").hex()
        self.parts.append(f"{grey:g} g BT /F1 {size:g} Tf {self._at(x, y)} Td <{body}> Tj ET")

    def squares(self, picture, x, y, size):
        """A picture of black and white squares, one box per run so that no hairlines show between them."""
        module = size / len(picture)
        for row, line in enumerate(picture):
            start = None
            for column, value in enumerate([*line, 255]):
                if value < 128 and start is None:
                    start = column
                elif value >= 128 and start is not None:
                    self.box(x + start * module, y + row * module, (column - start) * module, module)
                    start = None


def _name_code(name):
    """The name as a QR code without its white rim, or None when it does not fit."""
    settings = cv2.QRCodeEncoder_Params()
    settings.correction_level = cv2.QRCodeEncoder_CORRECT_LEVEL_M
    settings.mode = cv2.QRCodeEncoder_MODE_BYTE
    picture = cv2.QRCodeEncoder_create(settings).encode(name)
    if picture is None or not picture.size:
        return None
    x, y, width, height = cv2.boundingRect(255 - picture)
    return picture[y:y + height, x:x + width]


def _draw(page, name, number, count):
    printable = name.encode("cp1252", "ignore").decode("cp1252") == name
    page.text(GRID_LEFT, -13.5, name if name and printable else "Handwriting", 15)
    page.text(GRID_LEFT, -8.6, "Write one character in each box with a dark pen. Letters stand on the lower line. "
              "Leave out what you do not need.", 8.5, 0.25)
    page.text(GRID_LEFT, -4.6, "Boxes that say 'only mark' take the accent without its letter. "
              "Then scan the sheet, or photograph it from above.", 8.5, 0.25)
    if count > 1:
        note = f"Page {number + 1} of {count}" + ("" if not number else ": the same again, so that repeated letters differ")
        page.text(GRID_LEFT + 85, -13.5, note, 8.5, 0.25)
    if name:
        page.squares(_name_code(name), *CODE)
    bits = dictionary()
    for marker, corners in markers(number).items():
        page.squares(cv2.aruco.generateImageMarker(bits, marker, 6), *corners[0], MARKER)
    right, bottom = GRID_LEFT + COLUMNS * CELL[0], ROWS * CELL[1]
    for column in range(COLUMNS + 1):
        page.line(GRID_LEFT + column * CELL[0], 0, GRID_LEFT + column * CELL[0], bottom, 0.8)
    for row in range(ROWS + 1):
        page.line(GRID_LEFT, row * CELL[1], right, row * CELL[1], 0.8)
    for char, left, top in cells():
        page.line(left + 1, top + BASELINE, left + CELL[0] - 1, top + BASELINE, 0.8)
        page.line(left + 1, top + X_HEIGHT, left + CELL[0] - 1, top + X_HEIGHT, 0.86, 0.15, "1 2")
        shown = MARKS.get(char, char)
        letter, strokes = DRAWN.get(shown, (shown, []))
        page.text(left + 0.7, top + 3.0, letter, 9, 0.35)
        for stroke in strokes:
            for (x1, y1), (x2, y2) in zip(stroke, stroke[1:]):
                page.line(left + 0.7 + x1, top + 3.0 + y1, left + 0.7 + x2, top + 3.0 + y2, 0.35, 0.22)
        if char in MARKS:
            page.text(left + 3.4, top + 2.8, "only mark", 5, 0.35)


def write(name, settings, out_dir):
    paper, count = str(settings.get("paper", "a4")), int(settings.get("pages", 1))
    kids = " ".join(f"{4 + 2 * n} 0 R" for n in range(count))
    objects = ["<< /Type /Catalog /Pages 2 0 R >>", f"<< /Type /Pages /Kids [{kids}] /Count {count} >>",
               "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"]
    for number in range(count):
        page = _Page(paper)
        _draw(page, name, number, count)
        body = zlib.compress("\n".join(page.parts).encode("ascii"), 9)
        size = f"{page.width * 72 / 25.4:.2f} {page.height * 72 / 25.4:.2f}"
        objects += [f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {size}] /Resources << /Font << /F1 3 0 R >> >> "
                    f"/Contents {5 + 2 * number} 0 R >>",
                    b"<< /Length %d /Filter /FlateDecode >>\nstream\n%s\nendstream" % (len(body), body)]
    data, places = b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n", []
    for number, item in enumerate(objects, 1):
        places.append(len(data))
        data += b"%d 0 obj\n%s\nendobj\n" % (number, item if isinstance(item, bytes) else item.encode("ascii"))
    table = "".join(f"{place:010d} 00000 n \n" for place in places)
    data += (f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n{table}trailer\n<< /Size {len(objects) + 1} "
             f"/Root 1 0 R >>\nstartxref\n{len(data)}\n%%EOF\n").encode("ascii")
    out = os.path.join(out_dir, "handwriting-sheet.pdf")
    with open(out, "wb") as f:
        f.write(data)
    return {"path": out, "format": "pdf", "props": {"pages": count, "paper": paper, "name": name,
                                                    "boxes": len(CHARACTERS)}}
