"""A bar chart race: the table, the movement of the bars, and the drawing as an ASS script.

Plain Python, so it can be tested without FFmpeg.
"""
import csv
import math
import re

LONGEST = 600          # seconds
MOST_COLUMNS = 200
MOST_ROWS = 5000
GLIDE = 0.12           # seconds in which a bar covers most of the way to its new place
COLORS = ("#4c8dff", "#ff5d8f", "#ffb020", "#2ec4a6", "#a879ff", "#ff7847",
          "#39b8e8", "#8ac926", "#f25f5c", "#c9a227", "#6c7ae0", "#d65db1")


def _number(cell, row, name, decimal_comma):
    text = cell.strip().replace(" ", "")
    if not text:
        return None
    # Spreadsheets that separate cells with semicolons write 1,5 for one and a half, and 1.234,5.
    if decimal_comma and text.count(",") == 1 and text.rfind(",") > text.rfind("."):
        if "." in text and not re.fullmatch(r"[+-]?\d{1,3}(?:\.\d{3})+,\d+", text):
            raise ValueError(f"row {row}, column {name!r}: {cell.strip()!r} has invalid thousands groups")
        text = text.replace(".", "").replace(",", ".")
    elif "," in text:
        if not re.fullmatch(r"[+-]?\d{1,3}(,\d{3})+(\.\d*)?", text):
            raise ValueError(f"row {row}, column {name!r}: {cell.strip()!r} is not a number; "
                             "write decimals with a decimal point")
        text = text.replace(",", "")
    try:
        value = float(text)
    except ValueError:
        raise ValueError(f"row {row}, column {name!r}: {cell.strip()!r} is not a number") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"row {row}, column {name!r}: values must be zero or more")
    return value


def read_table(path):
    """(names, moments, rows of values). An empty cell keeps the value above it, or zero before the first."""
    with open(path, "rb") as f:
        data = f.read()
    try:        # Excel saves "Unicode Text" as UTF-16
        text = data.decode("utf-16" if data[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig")
    except UnicodeDecodeError:
        raise ValueError("the table is not UTF-8 or UTF-16 text; save it as CSV UTF-8") from None
    # Only a quote at the start of a cell opens a quoted name. Keep inch marks
    # in names like 40" and ignore line breaks inside a quoted heading.
    outside = re.sub(r'(^|[,;\t\r])"(?:[^"]|"")*"', r'\1x', text, flags=re.MULTILINE)
    records = (line for line in outside.splitlines() if line.strip())
    first = next(records, "")
    examples = [next(records, ""), next(records, "")]

    def score(sep):
        # A heading can say North, East, West in a semicolon table. Prefer a
        # plausible column count repeated in the first two rows of values.
        count = first.count(sep)
        matches = sum(row.count(sep) == count for row in examples) if count >= 2 else 0
        # A decimal comma may occur as often as the semicolon separating
        # columns. A semicolon is legal in the first label, never in a number.
        numeric = (cell for row in examples for cell in row.split(sep)[1:])
        return matches, count, all(";" not in cell for cell in numeric)

    delimiter = max(",;\t", key=score)
    lines = [line for line in csv.reader(text.splitlines(keepends=True), delimiter=delimiter) if any(c.strip() for c in line)]
    if len(lines) < 3:
        raise ValueError("the table needs a heading row and at least two rows of values")
    names = [name.strip() for name in lines[0][1:]]
    if len(names) < 2 or not all(names):
        raise ValueError("the table needs at least two named columns after the first one")
    if len(set(names)) != len(names):
        raise ValueError("two columns have the same name")
    if len(names) > MOST_COLUMNS or len(lines) - 1 > MOST_ROWS:
        raise ValueError(f"the table may hold {MOST_COLUMNS} columns and {MOST_ROWS} rows")
    moments, rows, last = [], [], [0.0] * len(names)
    for number, line in enumerate(lines[1:], 2):
        if len(line) > len(names) + 1 and any(c.strip() for c in line[len(names) + 1:]):
            raise ValueError(f"row {number} has more cells than the heading")
        cells = (line[1:] + [""] * len(names))[:len(names)]
        values = [_number(cell, number, name, delimiter == ";") for cell, name in zip(cells, names)]
        last = [old if new is None else new for old, new in zip(last, values)]
        moments.append(line[0].strip())
        rows.append(last)
    if not any(any(row) for row in rows):
        raise ValueError("every value in the table is zero")
    return names, moments, rows


def ranking(values):
    """The place of every column, 0 for the largest; ties keep the order of the table."""
    places = [0] * len(values)
    for place, column in enumerate(sorted(range(len(values)), key=lambda c: (-values[c], c))):
        places[column] = place
    return places


def frames(rows, *, fps, seconds_per_row, hold):
    """Yield (moment index, values, places) for every frame. Places are fractions while bars pass each other."""
    moving = (len(rows) - 1) * seconds_per_row
    if moving + hold > LONGEST:
        raise OverflowError(f"the video would last {moving + hold:.0f} s and the limit is {LONGEST} s")
    total = max(2, round((moving + hold) * fps))
    # Leave a frame for the final standings even when there is no hold.
    last = min(moving * fps, total - 1)
    follow = 1 - math.exp(-1 / (GLIDE * fps))
    places = None
    for frame in range(total):
        at = min(1.0, frame / last) * (len(rows) - 1)
        low = int(at)
        high = min(low + 1, len(rows) - 1)
        share = at - low
        values = [a + (b - a) * share for a, b in zip(rows[low], rows[high])]
        target = ranking(values)
        places = [float(t) for t in target] if places is None else [
            p + (t - p) * follow for p, t in zip(places, target)]
        yield int(at + 1e-9), values, places


def nice_step(top, lines=4):
    """A round distance between grid lines: 1, 2 or 5 times a power of ten."""
    rough = top / lines
    power = 10 ** math.floor(math.log10(rough))
    return next(m * power for m in (1, 2, 5, 10) if m * power >= rough)


def ass_color(value):
    """#rrggbb or #rgb as the &HBBGGRR& that ASS writes."""
    match = re.fullmatch(r"#([0-9a-fA-F]{3}|[0-9a-fA-F]{6})", str(value).strip())
    if not match:
        raise ValueError(f"{value!r} is not a hex colour such as #4c8dff")
    digits = match[1] if len(match[1]) == 6 else "".join(c * 2 for c in match[1])
    return f"&H{digits[4:6]}{digits[2:4]}{digits[0:2]}&".upper()


def _clean(text):
    """Words from the table must not be read as ASS commands."""
    words = str(text).replace("\\", "/").replace("{", "(").replace("}", ")")
    return words.replace("\r\n", " ").replace("\r", " ").replace("\n", " ")


def _clock(seconds):
    centi = round(seconds * 100)
    return f"{centi // 360000}:{centi // 6000 % 60:02d}:{centi // 100 % 60:02d}.{centi % 100:02d}"


def _box(x, y, width, height, color, alpha="00"):
    w, h = max(1, round(width)), max(1, round(height))
    return (f"{{\\an7\\pos({x:.1f},{y:.1f})\\bord0\\shad0\\1c{color}\\1a&H{alpha}&\\p1}}"
            f"m 0 0 l {w} 0 {w} {h} 0 {h}{{\\p0}}")


def _text(x, y, anchor, size, color, words, alpha="00"):
    return (f"{{\\an{anchor}\\pos({x:.1f},{y:.1f})\\bord0\\shad0\\fs{size}\\1c{color}\\1a&H{alpha}&}}"
            f"{_clean(words)}")


def script(names, moments, rows, *, width, height, fps=30, bars=10, seconds_per_row=1.0, hold=1.5,
           title="", prefix="", suffix="", decimals=0, colors="", background="#10121a",
           text_color="#ffffff", font="Poppins ExtraBold"):
    """(ASS script, number of frames) that draws the whole race."""
    palette = [c.strip() for c in str(colors).split(",") if c.strip()] or list(COLORS)
    palette = [ass_color(c) for c in palette]
    ink, ground = ass_color(text_color), ass_color(background)
    shown = min(bars, len(names))
    margin = round(min(width, height) * 0.05)
    top = margin + (round(height * 0.11) if title else 0) + round(height * 0.04)
    row = (height - top - margin) / shown
    thick = row * 0.76
    size = max(8, round(min(thick * 0.62, width * 0.028)))
    left = margin + round(width * 0.17)          # names end here and bars begin
    longest = max(len(f"{prefix}{v:,.{decimals}f}{suffix}") for line in rows for v in line)
    room = max(width * 0.08, longest * size * 0.62 + size)
    span = max(1.0, width - margin - left - room)

    events, total = [], 0
    for frame, (moment, values, places) in enumerate(frames(rows, fps=fps, seconds_per_row=seconds_per_row,
                                                           hold=hold)):
        start, end, total = _clock(frame / fps), _clock((frame + 1) / fps), frame + 1

        def add(layer, text):
            events.append(f"Dialogue: {layer},{start},{end},Race,,0,0,0,,{text}")

        leader = max(values) or 1.0
        step = nice_step(leader)
        for k in range(1, int(leader / step) + 1):
            x = left + span * k * step / leader
            add(0, _box(x, top, 1, row * shown, ink, "D8"))
            tick = k * step
            add(0, _text(x, top - 2, 2, max(8, size // 2), ink,
                         f"{tick:,.0f}" if step >= 1 else f"{tick:g}", "70"))
        for column, (name, value, place) in enumerate(zip(names, values, places)):
            if place > shown - 0.5:              # below the last place, out of sight
                continue
            y = top + place * row + (row - thick) / 2
            length = span * value / leader
            if value > 0:
                add(1, _box(left, y, length, thick, palette[column % len(palette)]))
            add(2, _text(left - size * 0.4, y + thick / 2, 6, size, ink, name))
            add(2, _text(left + length + size * 0.4, y + thick / 2, 4, size, ink,
                         f"{prefix}{value:,.{decimals}f}{suffix}"))
        add(3, _text(width - margin, height - margin, 3, round(height * 0.11), ink, moments[moment], "50"))
        if title:
            add(3, _text(margin, margin, 7, round(height * 0.065), ink, title))

    head = ["[Script Info]", "ScriptType: v4.00+", f"PlayResX: {width}", f"PlayResY: {height}",
            "WrapStyle: 2", "ScaledBorderAndShadow: yes", "",
            "[V4+ Styles]",
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, "
            "Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
            "Alignment, MarginL, MarginR, MarginV, Encoding",
            f"Style: Race,{font},{size},{ink},{ink},{ground},{ground},0,0,0,0,100,100,0,0,1,0,0,7,0,0,0,1",
            "", "[Events]",
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text"]
    return "\n".join(head + events) + "\n", total
