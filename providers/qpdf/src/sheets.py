"""Enlarge one PDF page over several sheets of ordinary paper, to glue together into a poster."""
import math

import pikepdf

MM = 72 / 25.4
PAPERS = {"a4": (210, 297), "a3": (297, 420), "letter": (215.9, 279.4), "legal": (215.9, 355.6), "tabloid": (279.4, 431.8)}
MOST = 200


def _count(length, first, more):
    """Sheets for a length, when each one after the first adds a little less because it overlaps."""
    return 1 if length <= first + 0.01 else 1 + math.ceil((length - first - 0.01) / more)


def _name(column, row):
    """A1 is the upper left sheet, B1 the next one to the right."""
    letters = ""
    column += 1
    while column:
        column, left = divmod(column - 1, 26)
        letters = chr(65 + left) + letters
    return f"{letters}{row + 1}"


def _layout(paper, size, s, margin, overlap):
    """(paper, share, columns, rows): how large the poster is and how many sheets it takes."""
    space = [side - 2 * margin for side in paper]
    width, columns = float(s.get("width", 0)), int(s.get("columns", 2))
    if width:
        share = width / size[0]
    else:                               # as large as this many sheets next to each other allow
        share = (space[0] + (columns - 1) * (space[0] - overlap)) / size[0]
    counts = [_count(length * share, room, room - overlap) for length, room in zip(size, space)]
    return paper, share, counts[0], counts[1]


def write(page, s, out, described):
    margin, overlap, marks = float(s.get("margin", 8)), float(s.get("overlap", 10)), bool(s.get("marks", True))
    paper = PAPERS[str(s.get("paper", "a4"))]
    with pikepdf.new() as poster:
        design = poster.copy_foreign(page.as_form_xobject())
        box, matrix = [float(x) for x in design.BBox], [float(x) for x in design.get("/Matrix", (1, 0, 0, 1, 0, 0))]
        corners = [(x * matrix[0] + y * matrix[2] + matrix[4], x * matrix[1] + y * matrix[3] + matrix[5])
                   for x in box[::2] for y in box[1::2]]
        left, low = min(x for x, _ in corners), min(y for _, y in corners)
        size = [(max(p[i] for p in corners) - (left, low)[i]) / MM for i in (0, 1)]        # as the page is seen, turned
        ways = [_layout(way, size, s, margin, overlap) for way in (paper, paper[::-1])]
        turn = str(s.get("orientation", "auto"))
        if turn != "auto":
            way = ways[turn == "landscape"]
        elif float(s.get("width", 0)):                  # the size is given, so the fewest sheets win
            way = min(ways, key=lambda w: w[2] * w[3])
        else:                                           # the largest poster for each sheet
            way = max(ways, key=lambda w: w[1] ** 2 / (w[2] * w[3]))
        paper, share, columns, rows = way
        if columns * rows > MOST:
            raise ValueError(f"the poster would take {columns * rows} sheets, and {MOST} is the most. Make it smaller")
        space = [side - 2 * margin for side in paper]
        full = [length * share for length in size]
        # What is left over on the last sheets goes evenly to all sides, so no strip is only a finger wide.
        spare = [space[i] + (n - 1) * (space[i] - overlap) - full[i] for i, n in enumerate((columns, rows))]
        font = poster.make_indirect(pikepdf.Dictionary(Type=pikepdf.Name.Font, Subtype=pikepdf.Name.Type1,
                                                       BaseFont=pikepdf.Name.Helvetica))
        for row in range(rows):
            for column in range(columns):
                sheet = poster.add_blank_page(page_size=(paper[0] * MM, paper[1] * MM))
                sheet.Resources = pikepdf.Dictionary(XObject=pikepdf.Dictionary(Page=design), Font=pikepdf.Dictionary(F=font))
                # The lower left corner of the poster, seen from this sheet, in millimetres.
                x = margin + spare[0] / 2 - column * (space[0] - overlap)
                y = margin + spare[1] / 2 - (rows - 1 - row) * (space[1] - overlap)
                draw = [f"q {margin * MM:.3f} {margin * MM:.3f} {space[0] * MM:.3f} {space[1] * MM:.3f} re W n",
                        f"{share:.6f} 0 0 {share:.6f} {x * MM - left * share:.3f} {y * MM - low * share:.3f} cm /Page Do Q"]
                if marks:
                    draw += _marks(paper, margin, overlap, column, row, columns, rows)
                sheet.Contents = poster.make_stream("\n".join(draw).encode())
        for key in ("/Title", "/Author", "/Subject", "/Keywords"):     # the poster is still the same work
            if key in described:
                poster.docinfo[key] = str(described[key])
        poster.save(out, deterministic_id=True)
    return {"pages": columns * rows, "columns": columns, "rows": rows, "poster_mm": [round(side, 1) for side in full],
            "enlarged_percent": round(share * 100), "sheet": "landscape" if paper[0] > paper[1] else "portrait"}


def _marks(paper, margin, overlap, column, row, columns, rows):
    """Lines in the margin where the next sheet begins, and the name of the sheet. Nothing is drawn on the poster."""
    lines, long = ["q 0.4 w 0.45 G"], max(min(margin - 2, 6), 0)

    def line(*ends):
        lines.append("{:.3f} {:.3f} m {:.3f} {:.3f} l S".format(*(end * MM for end in ends)))

    right, top = paper[0] - margin, paper[1] - margin
    if long:
        if column + 1 < columns:            # cut or cover up to here
            for y in ((margin - 1 - long, margin - 1), (top + 1, top + 1 + long)):
                line(right - overlap, y[0], right - overlap, y[1])
        if row + 1 < rows:
            for x in ((margin - 1 - long, margin - 1), (right + 1, right + 1 + long)):
                line(x[0], margin + overlap, x[1], margin + overlap)
        if columns * rows > 1:
            name = _name(column, row)
            lines.append(f"0.45 g BT /F {min(long, 4) * MM:.2f} Tf {(margin + 2) * MM:.3f} {(margin - 1 - long * 0.8) * MM:.3f} Td ({name}) Tj ET")
    return [*lines, "Q"]
