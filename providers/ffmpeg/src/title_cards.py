"""Animated titles from a text file: names in the lower third, big titles, places and rolling credits.

libass draws the words, so it also measures them: every line is drawn once on an empty frame before anything is
placed. That is right for every script and for letters that come from another font on the computer.
"""
import re
import unicodedata

KINDS = ("name", "title", "place", "credits")
CAPS = {"name": (0.036, 0.024), "title": (0.074, 0.030), "place": (0.027, 0.019), "credits": (0.030, 0.022)}
HOLD = {"name": 5.0, "title": 4.0, "place": 4.0}
SHORTEST = 1.0
MOST_CREDITS = 300
FASTEST_ROLL = 0.45         # of the picture height a second; faster than this nobody can read it
CLOCK = r"(?:\d+:)?\d{1,3}:\d{2}(?:[.,]\d{1,3})?"
HEADER = re.compile(rf"({CLOCK})\s*(?:(?:-->|-|\u2013|\u2014|to)\s*({CLOCK})\s*)?([A-Za-z][A-Za-z -]*)?:?", re.IGNORECASE)


class TitleError(ValueError):
    pass


def seconds(stamp):
    parts = [float(part) for part in stamp.replace(",", ".").split(":")]
    if any(part >= 60 for part in parts[1:]):
        raise TitleError(f"{stamp} is not a time: minutes and seconds go up to 59")
    return sum(part * 60 ** place for place, part in enumerate(reversed(parts)))


def clock(at):
    whole = f"{int(at // 60)}:{at % 60:05.2f}"
    return whole.rstrip("0").rstrip(".") if "." in whole else whole


def read_titles(text):
    """The titles of a file: each starts with a line such as `0:05-0:10 name`, and its words follow."""
    titles, blank = [], True
    for number, raw in enumerate(re.split(r"\r\n|[\n\r\v\f\x85\u2028\u2029]", text), 1):
        line = "".join(" " if char == "\t" else char for char in raw if char == "\t" or unicodedata.category(char) != "Cc").strip()
        if titles == [] and line.startswith("#"):
            continue
        found = HEADER.fullmatch(line) if blank else None
        if found:
            kind = (found[3] or "").strip().lower()
            if kind not in KINDS:
                said = f"{kind!r} is not a kind of title" if kind else "the kind of title is missing"
                raise TitleError(f"line {number}: {said}. Write {', '.join(KINDS[:-1])} or {KINDS[-1]} after the time")
            start, end = seconds(found[1]), seconds(found[2]) if found[2] else None
            if end is not None and end - start < SHORTEST - 1e-9:
                raise TitleError(f"line {number}: a title needs at least {SHORTEST:g} second, and this one runs from {found[1]} to {found[2]}")
            titles.append({"kind": kind, "start": start, "end": end, "lines": [], "line": number})
        elif line and blank and re.match(rf"{CLOCK}(?:\s*(?:-|\u2013|\u2014)|\s+(?:{'|'.join(KINDS)})\b)", line, re.IGNORECASE):
            raise TitleError(f"line {number}: {line!r} looks like the start of a title but cannot be read. Write it as 0:05-0:10 name, "
                             "with the words on the lines below")
        elif titles:
            titles[-1]["lines"].append(line)
        elif line:
            raise TitleError(f"line {number}: the file has to start with a time and a kind, such as 0:05-0:10 name")
        blank = not line
    if not titles:
        raise TitleError("the file has no titles in it")
    for title in titles:
        while title["lines"] and not title["lines"][-1]:
            title["lines"].pop()
        while title["lines"] and not title["lines"][0]:
            title["lines"].pop(0)
        if not title["lines"]:
            raise TitleError(f"line {title['line']}: the {title['kind']} has no words below it")
        if title["kind"] != "credits":
            title["lines"] = [line for line in title["lines"] if line]
            if len(title["lines"]) > 3:
                raise TitleError(f"line {title['line']}: a {title['kind']} has at most 3 lines, and this one has {len(title['lines'])}")
        elif len(title["lines"]) > MOST_CREDITS:
            raise TitleError(f"line {title['line']}: credits can have up to {MOST_CREDITS} lines")
    return sorted(titles, key=lambda title: title["start"])


def set_times(titles, length):
    """Give every title an end, and refuse a title that would not be seen. Returns what had to be shortened."""
    notes = []
    for n, title in enumerate(titles):
        what = f"the {title['kind']} at {clock(title['start'])}"
        if title["start"] >= length:
            raise TitleError(f"{what} starts after the end of the video, which lasts {clock(length)}")
        asked = title["end"]
        if asked is None and title["kind"] == "credits":
            title["end"] = length
        elif asked is None:
            title["end"] = title["start"] + max(HOLD[title["kind"]], 1.5 + sum(map(len, title["lines"])) / 14)
            following = next((other["start"] for other in titles[n + 1:] if other["kind"] == title["kind"]), None)
            if following is not None and following < title["end"]:
                title["end"] = following
        if title["end"] > length:
            title["end"] = length
            if asked is not None and asked - length > 0.05:
                notes.append(f"{what} ends with the video at {clock(length)}, not at {clock(asked)}")
        if title["end"] - title["start"] < SHORTEST - 1e-9:
            raise TitleError(f"{what} would be on screen for less than {SHORTEST:g} second")
    return notes


# ---------------------------------------------------------------- words

def right_to_left(text):
    return next((kind != "L" for kind in map(unicodedata.bidirectional, text) if kind in ("L", "R", "AL")), False)


def escaped(text):
    mark = "\u200f" if right_to_left(text) else "\u200e"        # libass looks at each line by itself
    return mark + text.replace("\\", "\\\u2060").replace("{", "\\{").replace("}", "\\}")


def stamp(at):
    cs = max(0, round(at * 100))
    return f"{cs // 360000}:{cs // 6000 % 60:02d}:{cs // 100 % 60:02d}.{cs % 100:02d}"


def colour(rgb):
    return f"&H{rgb[4:6]}{rgb[2:4]}{rgb[0:2]}&"


def script(width, height, faces, events):
    """`faces` are (family, bold) of the strong and the light letters."""
    styles = [f"Style: {name},{family},20,&H00FFFFFF,&H00FFFFFF,&H00000000,&H00000000,{bold},0,0,0,100,100,0,0,1,0,0,7,0,0,0,-1"
              for name, (family, bold) in zip(("Strong", "Light"), faces)]
    return "\n".join([
        "[Script Info]", "ScriptType: v4.00+", f"PlayResX: {width}", f"PlayResY: {height}", "WrapStyle: 2",
        "ScaledBorderAndShadow: yes", "", "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, "
        "StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        *styles, "", "[Events]", "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text", *events, ""])


class Ruler:
    """Measures lines by drawing them. `draw` takes (style, size, text) items and returns their ink as (x1, y1, x2, y2)."""

    def __init__(self, draw, covered):
        self.draw, self.covered, self.known = draw, covered, {}
        self.cap, self.base = {}, {}
        for style, ink in zip(("Strong", "Light"), draw([("Strong", 200.0, "H"), ("Light", 200.0, "H")])):
            self.cap[style], self.base[style] = (ink[3] - ink[1]) / 200, ink[3] / 200

    def measure(self, items):
        new = [item for item in dict.fromkeys(items) if item not in self.known]
        if new:
            self.known.update(zip(new, self.draw(new)))
        return [self.known[item] for item in items]


def _wrap(text, widths, room, gap):
    """Break into the fewest lines that fit, about equally long."""
    words = text.split()

    def lines_for(limit):
        lines, used = [[]], 0
        for word in words:
            wide = widths[word]
            if lines[-1] and used + gap + wide > limit:
                lines.append([])
                used = 0
            used += wide + (gap if lines[-1] else 0)
            lines[-1].append(word)
        return [" ".join(line) for line in lines]
    best = lines_for(room)
    for step in range(1, 40):
        narrower = lines_for(room * (1 - step / 50))
        if len(narrower) > len(best):
            break
        if all(sum(widths[word] for word in line.split()) + gap * line.count(" ") <= room for line in narrower):
            best = narrower
    return best


def set_words(ruler, wanted, room, most):
    """Lay out texts, each (style, cap height, text), in lines at most `room` wide. Too long texts get smaller.

    Returns for each text its lines: dicts with style, size, cap, text, ink, and `high`, the space the line takes.
    """
    sizes, results = [cap / ruler.cap[style] for style, cap, _ in wanted], [None] * len(wanted)
    for _ in range(30):
        open_ones = [n for n, result in enumerate(results) if result is None]
        if not open_ones:
            return results
        ruler.measure([(wanted[n][0], sizes[n], piece) for n in open_ones for piece in (wanted[n][2], *wanted[n][2].split())])
        broken = {}
        for n in open_ones:
            style, _, text = wanted[n]
            limit = room[n] if isinstance(room, list) else room
            ink = ruler.known[(style, sizes[n], text)]
            if ink[2] - ink[0] <= limit:
                broken[n] = [text]
            else:
                widths = {word: max(0, box[2] - box[0]) for word in text.split() for box in [ruler.known[(style, sizes[n], word)]]}
                broken[n] = _wrap(text, widths, limit, 0.45 * ruler.cap[style] * sizes[n])
        ruler.measure([(wanted[n][0], sizes[n], line) for n, lines in broken.items() for line in lines])
        for n, lines in broken.items():
            style, _, text = wanted[n]
            limit = room[n] if isinstance(room, list) else room
            inks = [ruler.known[(style, sizes[n], line)] for line in lines]
            if len(lines) <= most and all(ink[2] - ink[0] <= limit for ink in inks):
                cap = ruler.cap[style] * sizes[n]
                results[n] = [{"style": style, "size": sizes[n], "cap": cap, "text": line, "ink": ink,
                               "own": ruler.covered(style, line)} for line, ink in zip(lines, inks)]
            else:
                sizes[n] *= 0.92
                if sizes[n] * ruler.cap[style] < 5:
                    raise TitleError(f"{text!r} is too long to be readable on this video. Use fewer words")
    raise TitleError("some words are too long to be readable on this video. Use fewer words")


def stack(lines, gap):
    """Place lines under each other. Returns the height; each line gets `top`, the y of its libass position."""
    y = 0.0
    for n, line in enumerate(lines):
        cap, ink = line["cap"], line["ink"]
        if n:
            y += gap if line.get("first") else 0.75 * cap
        if line["own"]:         # letters of our font: its capitals decide, so names of any shape sit on the same line
            line["top"], tall = y - (line["base"] * line["size"] - cap), cap
        else:                   # another script: what is really drawn decides
            line["top"], tall = y - ink[1], ink[3] - ink[1]
        y += tall
    return y


# ---------------------------------------------------------------- drawing

class Stage:
    def __init__(self, width, height, look):
        self.width, self.height, self.look, self.events = width, height, look, []

    def _event(self, layer, start, end, style, text):
        if stamp(start) != stamp(end):
            self.events.append(f"Dialogue: {layer},{stamp(start)},{stamp(end)},{style},,0,0,0,,{text}")

    def shape(self, layer, box, rgb, opacity, when, moves):
        x1, y1, x2, y2 = (round(v) for v in box)
        path = f"m {x1} {y1} l {x2} {y1} {x2} {y2} {x1} {y2}"
        for start, end, tags in _phases(when, moves, (x1, y1, x2, y2), None):
            self._event(layer, start, end, "Strong", f"{{\\an7\\pos(0,0)\\bord0\\shad0\\1c{colour(rgb)}\\1a&H{round(255 * (1 - opacity)):02X}&{tags}\\p1}}{path}{{\\p0}}")

    def words(self, line, x, y, rgb, when, moves, box, shade):
        """`x` is where the ink starts."""
        place = (x - line["ink"][0], y + line["top"])
        edge = f"\\bord{max(1.0, line['cap'] * 0.07):.1f}\\blur{max(1.0, line['cap'] * 0.09):.1f}\\3c&H000000&\\3a&H38&" if shade else "\\bord0"
        for start, end, tags in _phases(when, moves, box, place):
            self._event(3, start, end, line["style"], f"{{\\an7{tags}\\fs{line['size']:.2f}\\1c{colour(rgb)}\\shad0{edge}}}{escaped(line['text'])}")


def _phases(when, moves, box, place):
    """The event that comes in and stays, and the one that leaves. libass can move an event only once.

    moves: wipe is the side the picture opens from (left, right, middle, centre) or None, fade says whether it fades,
    shift is how far words travel, and late is the part of the entrance to wait first. with_panel opens words together
    with the panel behind them, so that they never stand outside it.
    """
    start, end, enter, leave = when
    out = []
    for coming in (True, False):
        length = enter if coming else leave
        first, last = (start, end - leave) if coming else (end - leave, end)
        wait = round(1000 * length * moves.get("late", 0)) if coming else 0
        done = max(wait + 1, round(1000 * length))
        tags = ""
        if place:
            dx, dy = moves.get("shift", (0, 0)) if length else (0, 0)
            away, home = (place[0] + dx, place[1] + dy), place
            a, b = (away, home) if coming else (home, away)
            tags += f"\\move({a[0]:.2f},{a[1]:.2f},{b[0]:.2f},{b[1]:.2f},{wait},{done})" if dx or dy else f"\\pos({home[0]:.2f},{home[1]:.2f})"
        if length and moves.get("wipe"):
            x1, y1, x2, y2 = (round(v) for v in box)
            shut = {"left": (x1, y1, x1, y2), "right": (x2, y1, x2, y2), "middle": (x1, (y1 + y2) // 2, x2, (y1 + y2) // 2),
                    "centre": ((x1 + x2) // 2, y1, (x1 + x2) // 2, y2)}[moves["wipe"]]
            a, b, speed = (shut, (x1, y1, x2, y2), 0.45) if coming else ((x1, y1, x2, y2), shut, 2.2)
            tags += "\\clip(%d,%d,%d,%d)" % a + "\\t(%d,%d,%s,\\clip(%d,%d,%d,%d))" % (0 if moves.get("with_panel") else wait, done, speed, *b)
        if length and moves.get("fade"):
            tags += f"\\fade(255,0,255,{wait},{done},999999999,999999999)" if coming else f"\\fade(0,255,255,0,{done},999999999,999999999)"
        out.append((first, last, tags))
        if not length:
            return [(start, end, tags)]
    return out


def _timing(title, animation):
    """When a title comes and goes, and how long it takes over it."""
    if animation == "none":
        return title["start"], title["end"], 0, 0
    spare = min(1.0, (title["end"] - title["start"]) / 2.5)
    return title["start"], title["end"], round(0.8 * spare, 2), round(0.45 * spare, 2)


def _card(stage, title, lines, side, edge):
    """A name or a place: words beside a coloured bar, or on a panel, or by themselves."""
    look, cap = stage.look, lines[0]["cap"]
    when, style, smooth = _timing(title, look["animation"]), look["style"], look["animation"] == "smooth"
    high = stack(lines, 0.85 * cap)
    wide = max(line["ink"][2] - line["ink"][0] for line in lines)
    bar = max(3, round(cap * 0.2)) if style != "plain" else 0
    inner = {"bar": cap * 0.55, "box": cap * 0.8, "plain": 0}[style]
    above = {"bar": cap * 0.3, "box": cap * 0.8, "plain": 0}[style]
    whole_w, whole_h = bar + inner + wide + (inner if style == "box" else 0), high + 2 * above
    left = edge[0] if side == "left" else stage.width - edge[0] - whole_w
    top = edge[1] if title["kind"] == "place" else stage.height - edge[1] - whole_h
    box = (left, top, left + whole_w, top + whole_h)
    bar_box = (left, top, left + bar, box[3]) if side == "left" else (box[2] - bar, top, box[2], box[3])
    if style == "box":
        stage.shape(0, box, look["panel"], look["opacity"], when, {"wipe": side} if smooth else {"fade": True})
    if bar:
        stage.shape(1, bar_box, look["accent"], 1, when, {"wipe": "middle"} if smooth else {"fade": True})
    pad = cap      # room for descenders, accents and the soft edge
    begin = left + bar + inner if side == "left" else box[2] - bar - inner - wide
    for n, line in enumerate(lines):
        ink = line["ink"][2] - line["ink"][0]
        x = begin if side == "left" else begin + wide - ink
        moves = {"fade": True}
        if smooth and style != "plain":
            moves = {"wipe": side, "late": 0.25 + 0.15 * min(n, 1), "shift": ((-1 if side == "left" else 1) * cap * 0.9, 0)}
        elif smooth:
            moves = {"fade": True, "shift": (0, cap * 0.35), "late": 0.2 * min(n, 1)}
        room = (left + bar, top - pad, begin + wide + pad, box[3] + pad) if side == "left" else (begin - pad, top - pad, box[2] - bar, box[3] + pad)
        stage.words(line, x, top + above, look["text"] if line["style"] == "Strong" else look["second"], when, moves, room, style != "box")
    return box


def _title(stage, title, lines):
    look, cap = stage.look, lines[0]["cap"]
    when, smooth, style = _timing(title, look["animation"]), look["animation"] == "smooth", look["style"]
    second = any(line["style"] == "Light" for line in lines)
    rule = max(2, round(cap * 0.07)) if second and style != "plain" else 0
    gap = cap * (1.3 if rule else 0.8)
    high = stack(lines, gap)
    wide = max(line["ink"][2] - line["ink"][0] for line in lines)
    top, centre = (stage.height - high) / 2, stage.width / 2
    pad = cap * 0.9 if style == "box" else 0
    box = (max(0, centre - wide / 2 - pad), max(0, top - pad), min(stage.width, centre + wide / 2 + pad), min(stage.height, top + high + pad))
    if style == "box":
        stage.shape(0, box, look["panel"], look["opacity"], when, {"wipe": "centre"} if smooth else {"fade": True})
    if rule:
        first = next(line for line in lines if line["style"] == "Light")
        middle = top + (first["top"] + (first["base"] * first["size"] - first["cap"] if first["own"] else first["ink"][1])) - gap / 2
        half = min(wide / 2, cap * 1.6)
        stage.shape(1, (centre - half, middle - rule / 2, centre + half, middle - rule / 2 + rule), look["accent"], 1, when,
                    {"wipe": "centre", "late": 0.2} if smooth else {"fade": True})
    for line in lines:
        light = line["style"] == "Light"
        moves = {"fade": True, "shift": (0, cap * (0.2 if light else 0.35)), "late": 0.35 if light else 0.1} if smooth else {"fade": True}
        if smooth and style == "box":
            moves.update(wipe="centre", with_panel=True)
        stage.words(line, centre - (line["ink"][2] - line["ink"][0]) / 2, top, look["second"] if light else look["text"], when, moves, box, style != "box")
    return box


def credit_rows(lines):
    """`Music: Ali Raza` is a role and a name, any other line is a heading, and an empty line is a gap."""
    rows = []
    for line in lines:
        role, colon, name = line.partition(": ")
        if colon and role.strip() and name.strip():
            rows.append(("pair", role.strip(), name.strip()))
        else:
            rows.append(("heading", line.removesuffix(":").strip()) if line else ("gap",))
    return rows


def _credits(stage, title, ruler, scale, short):
    look, caps = stage.look, [cap * short * scale for cap in CAPS["credits"]]
    rows, gutter = credit_rows(title["lines"]), caps[1] * 1.6
    half = stage.width * 0.44 - gutter / 2
    wanted, room = [], []
    for row in rows:
        if row[0] == "pair":
            wanted += [("Light", caps[1], row[1]), ("Strong", caps[1], row[2])]
            room += [half, half]
        elif row[0] == "heading":
            wanted.append(("Strong", caps[0], row[1]))
            room.append(stage.width * 0.86)
    ready, placed, y, centre = iter(set_words(ruler, wanted, room, 3)), [], 0.0, stage.width / 2
    for n, row in enumerate(rows):
        if row[0] == "gap":
            y += caps[1] * 1.6
            continue
        cells = [_based(ruler, next(ready)) for _ in row[1:]]
        tall = [stack(cell, 0) for cell in cells]
        for column, cell in enumerate(cells):
            for line in cell:
                wide = line["ink"][2] - line["ink"][0]
                before = (column == 0) != (row[0] == "pair" and right_to_left(row[1]) and right_to_left(row[2]))
                x = centre - wide / 2 if row[0] == "heading" else centre - gutter / 2 - wide if before else centre + gutter / 2
                placed.append((line, x, y, look["second"] if row[0] == "pair" and column == 0 else look["text"]))
        y += max(tall) + caps[1] * (1.5 if row[0] == "pair" else 1.8)
    start, end = title["start"], title["end"]
    travel, needed = stage.height + y, (stage.height + y) / (FASTEST_ROLL * stage.height)
    if end - start < needed:
        raise TitleError(f"the credits at {clock(start)} have {end - start:.1f} s to roll by and need at least {needed:.1f} s to be readable. "
                         "Start them earlier, or make the video longer")
    if look["opacity"]:
        stage.shape(0, (0, 0, stage.width, stage.height), look["panel"], look["opacity"], (start, end, min(0.8, (end - start) / 4), 0), {"fade": True})
    for line, x, at, rgb in placed:
        stage.words(line, x, stage.height + at, rgb, (start, end, end - start, 0), {}, None, look["opacity"] < 0.4)
        # the entrance is the whole roll: from below the picture to above it
        event = stage.events[-1]
        found = re.search(r"\\pos\(([-\d.]+),([-\d.]+)\)", event)
        stage.events[-1] = event.replace(found[0], f"\\move({found[1]},{found[2]},{found[1]},{float(found[2]) - travel:.2f})")
    return (0, 0, stage.width, stage.height)


def _based(ruler, lines):
    for line in lines:
        line["base"] = ruler.base[line["style"]]
    return lines


def compose(titles, width, height, look, ruler):
    """The events of all titles. Two that would cover each other are refused."""
    stage, short, scale = Stage(width, height, look), min(width, height), look["size"]
    edge = (width * 0.06, height * look["margin"] / 100)
    boxes = []
    for title in titles:
        if title["kind"] == "credits":
            box = _credits(stage, title, ruler, scale, short)
        else:
            big, small = (cap * short * scale for cap in CAPS[title["kind"]])
            wanted = [("Light" if n else "Strong", small if n else big, text) for n, text in enumerate(title["lines"])]
            most = {"title": 4}.get(title["kind"], 2)
            texts = [_based(ruler, lines) for lines in set_words(ruler, wanted, width * (0.8 if title["kind"] == "title" else 0.74), most)]
            for number, lines in enumerate(texts):
                lines[0]["first"] = number == 1
            lines = [line for lines in texts for line in lines]
            box = _title(stage, title, lines) if title["kind"] == "title" else _card(stage, title, lines, look["side"], edge)
            if box[0] < 0 or box[1] < 0 or box[2] > width or box[3] > height:
                raise TitleError(f"the {title['kind']} at {clock(title['start'])} does not fit on the picture. Use fewer words, a smaller size or a smaller margin")
        for other, there in boxes:
            if title["start"] < other["end"] - 0.005 and other["start"] < title["end"] - 0.005 and \
                    box[0] < there[2] and there[0] < box[2] and box[1] < there[3] and there[1] < box[3]:
                raise TitleError(f"the {other['kind']} at {clock(other['start'])} is still on screen when the {title['kind']} at "
                                 f"{clock(title['start'])} comes to the same place. Change one of the times")
        boxes.append((title, box))
    return stage.events
