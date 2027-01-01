"""Round the sharp corners of the shapes in an SVG (vector.path.round-corners)."""
import math
import os
import re
from xml.dom import minidom
from xml.parsers.expat import ExpatError

from stop import Stop

NUMBER = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
TOKEN = re.compile(rf"\s*,?\s*(?:([A-Za-z])|({NUMBER.pattern}))")
FLAG = re.compile(r"\s*,?\s*([01])")
SIZES = {"M": 2, "L": 2, "H": 1, "V": 1, "C": 6, "S": 4, "Q": 4, "T": 2, "A": 7, "Z": 0}
# these shapes cut, repeat or point; rounding them changes other things than the drawing
SKIPPED = {"clipPath", "mask", "pattern", "marker"}
SHAPES = {"path", "polygon", "polyline", "rect"}
STRAIGHT_BACK = math.radians(179.5)     # a line that returns over itself has no corner to round


def read_path(d):
    """The path as [start, segments, closed] per piece, in absolute numbers. A segment is (letter, numbers, from, to)."""
    pieces, at, x, y, letter = [], 0, 0.0, 0.0, None
    begin = (0.0, 0.0)
    d = d.rstrip()
    while at < len(d):
        found = TOKEN.match(d, at)
        if not found:
            raise ValueError(f"unreadable path data at {d[at:at + 12]!r}")
        if found[1]:
            letter, at = found[1], found.end()
            if letter.upper() not in SIZES or not pieces and letter.upper() != "M":
                raise ValueError(f"unexpected {letter!r} in path data")
        elif letter is None or letter in "Zz":
            raise ValueError("path data has numbers without a command")
        upper, numbers = letter.upper(), []
        if upper == "Z":
            pieces[-1][2], (x, y) = True, begin
            continue
        while len(numbers) < SIZES[upper]:
            # the two flags of an arc may be glued to what follows, as in "0 011 1"
            found = (FLAG if upper == "A" and len(numbers) in (3, 4) else TOKEN).match(d, at)
            text = found and found[found.lastindex]
            if not found or text.isalpha():
                raise ValueError(f"too few numbers after {letter!r} in path data")
            numbers.append(float(text))
            at = found.end()
        if letter.islower():
            if upper == "H":
                numbers[0] += x
            elif upper == "V":
                numbers[0] += y
            elif upper == "A":
                numbers[5:] = numbers[5] + x, numbers[6] + y
            else:
                numbers = [value + (y if i % 2 else x) for i, value in enumerate(numbers)]
        before = x, y
        x, y = {"H": (numbers[0], y), "V": (x, numbers[0])}.get(upper, tuple(numbers[-2:]))
        if upper == "M":
            begin = x, y
            pieces.append([begin, [], False])
            letter = "l" if letter == "m" else "L"
            continue
        if pieces[-1][2]:       # drawing goes on after a Z without a new start
            pieces.append([begin, [], False])
        pieces[-1][1].append(("L" if upper in "HV" else upper, [x, y] if upper in "HV" else numbers, before, (x, y)))
    return pieces


def _write(value):
    text = f"{value:.6f}".rstrip("0").rstrip(".")
    return "0" if text == "-0" else text


def _command(letter, *numbers):
    return letter + " ".join(map(_write, numbers))


def round_piece(start, segments, closed, radius, least, chamfer):
    """The new path data of one piece, and how many corners changed."""
    reach = max((abs(value) for *_, end in segments for value in end), default=0.0) + max(map(abs, start))
    tiny = max(reach * 1e-9, 1e-9)
    segments = [each for each in segments if each[0] != "L" or math.dist(each[2], each[3]) > tiny]
    if closed and segments and math.dist(segments[-1][3], start) > tiny:
        segments.append(("L", [*start], segments[-1][3], start))
        closing = True
    else:
        closing = False
    ways = [((c - a) / math.dist((a, b), (c, d)), (d - b) / math.dist((a, b), (c, d))) if letter == "L" else None
            for letter, _, (a, b), (c, d) in segments]
    cuts = {}       # by the segment before the corner: length taken off both sides, radius, direction
    for i in range(len(segments) if closed else len(segments) - 1):
        after = (i + 1) % len(segments)
        one, two = ways[i], ways[after]
        if one is None or two is None or i == after:
            continue
        cross = one[0] * two[1] - one[1] * two[0]
        turn = math.atan2(abs(cross), one[0] * two[0] + one[1] * two[1])
        if turn <= max(least, 1e-6) or turn > STRAIGHT_BACK:
            continue
        # corners share the line between them, half for each
        half = min(math.dist(*segments[i][2:]), math.dist(*segments[after][2:])) / 2
        cut = min(radius if chamfer else radius * math.tan(turn / 2), half)
        cuts[i] = cut, cut / math.tan(turn / 2), cross > 0

    def past(i, cut):       # the point that far into a line
        return segments[i][2][0] + ways[i][0] * cut, segments[i][2][1] + ways[i][1] * cut

    last = len(segments) - 1
    pen = past(0, cuts[last][0]) if closed and last in cuts else start
    out = [_command("M", *pen)]
    for i, (letter, numbers, _, end) in enumerate(segments):
        if i not in cuts:
            if not (i == last and closing):     # Z draws this one
                out.append(_command(letter, *numbers))
            pen = end
            continue
        cut, bend, clockwise = cuts[i]
        stop = end[0] - ways[i][0] * cut, end[1] - ways[i][1] * cut
        if math.dist(pen, stop) > tiny:
            out.append(_command("L", *stop))
        pen = past((i + 1) % len(segments), cut)
        out.append(_command("L", *pen) if chamfer else _command("A", bend, bend, 0, 0, int(clockwise), *pen))
    return "".join(out) + ("Z" if closed else ""), len(cuts)


def round_path(d, radius, least, chamfer):
    """The new path data and the number of corners. The text stays as it was when no corner changed."""
    done = [round_piece(*piece, radius, least, chamfer) for piece in read_path(d)]
    count = sum(corners for _, corners in done)
    return ("".join(text for text, _ in done) if count else d), count


def _scale(elem):
    """How much larger the transforms of an element and its groups draw it."""
    scale = 1.0
    while elem is not None and elem.nodeType == elem.ELEMENT_NODE:
        for name, inside in re.findall(r"(\w+)\s*\(([^)]*)\)", elem.getAttribute("transform")):
            v = [float(number) for number in NUMBER.findall(inside)]
            if name == "scale" and v:
                scale *= math.sqrt(abs(v[0] * v[-1]))
            elif name == "matrix" and len(v) == 6:
                scale *= math.sqrt(abs(v[0] * v[3] - v[1] * v[2]))
            elif name in ("skewX", "skewY"):
                continue    # keeps the area
        elem = elem.parentNode
    return scale


class _Sheets:
    """What the style sheets say about a kind of element. A polygon that becomes a path would lose the rules for polygons."""

    def __init__(self, doc):
        text = "".join(child.data for elem in doc.getElementsByTagName("*") if elem.localName == "style" or elem.tagName == "style"
                       for child in elem.childNodes if child.nodeType in (child.TEXT_NODE, child.CDATA_SECTION_NODE))
        text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
        text = re.sub(r"@font-face\s*\{[^{}]*\}|@(?:charset|import|namespace)[^;{]*;", "", text)
        self.rules = [(selectors.strip(), body) for selectors, body in re.findall(r"([^{}]+)\{([^{}]*)\}", text)]
        self.conditional = "@" in text

    def rounds(self):
        return any(re.search(r"(?:^|[;\s])r[xy]\s*:", body) for _, body in self.rules)

    def for_tag(self, tag):
        """The declarations of plain rules such as `polygon { ... }`, or None if a rule is too involved to carry over."""
        found = {}
        for selectors, body in self.rules:
            # Replacement loses geometry attributes and adds d. Either can change a match.
            if "[" in selectors:
                return None
            for selector in map(str.strip, selectors.split(",")):
                if not re.search(rf"(?<![\w.#-]){tag}(?![\w-])", selector):
                    continue
                if selector != tag or self.conditional or "!" in body:
                    return None
                found.update((name.strip(), value.strip()) for name, _, value in (line.partition(":") for line in body.split(";")) if value.strip())
        return found


def _become_path(doc, elem, d, without, rules):
    """The same element as a <path>, with everything else it had."""
    prefix = elem.tagName.rpartition(":")[0]
    path = doc.createElementNS(elem.namespaceURI, f"{prefix}:path" if prefix else "path")
    for i in range(elem.attributes.length):
        attribute = elem.attributes.item(i)
        if attribute.name not in without:
            path.setAttribute(attribute.name, attribute.value)
    for name, value in rules.items():       # a rule for the tag wins over attributes, and loses to classes and style
        path.setAttribute(name, value)
    path.setAttribute("d", d)
    while elem.firstChild:
        path.appendChild(elem.firstChild)
    elem.parentNode.replaceChild(path, elem)


def _rect(elem):
    """x, y, width and height of a rectangle in plain numbers. None if it has units or percentages."""
    values = []
    for name in ("x", "y", "width", "height"):
        found = re.fullmatch(rf"\s*({NUMBER.pattern})(?:px)?\s*", elem.getAttribute(name) or "0")
        if not found:
            return None
        values.append(float(found[1]))
    return values


def _in_skipped(elem):
    while elem is not None and elem.nodeType == elem.ELEMENT_NODE:
        if elem.tagName.rpartition(":")[2] in SKIPPED:
            return True
        elem = elem.parentNode
    return False


def _round_shape(doc, elem, radius, least, chamfer, sheets):
    """Change one shape. Returns the number of corners, or why it stays as it is."""
    tag = elem.tagName.rpartition(":")[2]
    if any(child.nodeType == child.ELEMENT_NODE and child.getAttribute("attributeName") in ("d", "points") for child in elem.childNodes):
        return "its outline is animated"
    if tag == "path":
        d, corners = round_path(elem.getAttribute("d"), radius, least, chamfer)
        if corners:
            elem.setAttribute("d", d)
        return corners
    if tag == "rect":
        style = elem.getAttribute("style")
        if sheets.rounds() or re.search(r"(?:^|[;\s])r[xy]\s*:", style):
            return "its corners are set in CSS"
        if any(float((NUMBER.findall(elem.getAttribute(name)) or [0])[0]) > 0 for name in ("rx", "ry")) or least >= math.pi / 2:
            return 0
        if not chamfer:
            size = _rect(elem)
            if size and min(size[2:]) <= 0:
                return 0
            value = _write(min(radius, *(side / 2 for side in size[2:])) if size else radius)
            elem.setAttribute("rx", value)
            elem.setAttribute("ry", value)
            return 4
        size = _rect(elem)
        if size is None:
            return "its size is not in plain numbers"
        x, y, width, height = size
        if min(width, height) <= 0:
            return 0
        points, closed, without = [(x, y), (x + width, y), (x + width, y + height), (x, y + height)], True, ("x", "y", "width", "height", "rx", "ry")
    else:
        numbers = [float(number) for number in NUMBER.findall(elem.getAttribute("points"))]
        points, closed, without = list(zip(numbers[::2], numbers[1::2])), tag == "polygon", ("points",)
        if len(points) < 2:
            return 0
    d, corners = round_path("M" + " ".join(f"{px!r} {py!r}" for px, py in points) + ("Z" if closed else ""), radius, least, chamfer)
    if corners:
        rules = sheets.for_tag(tag)
        # A new path would also pick up rules that never applied to the original shape.
        if rules is None or sheets.for_tag("path") != {}:
            return f"a style sheet rule needs it to stay a {tag}"
        _become_path(doc, elem, d, without, rules)
    return corners


def _setting(s, name, default, low, high):
    value = float(s.get(name, default))
    if not low <= value <= high:
        raise Stop("vector.bad-setting", f"{name} must be between {low} and {high}", f"change {name}")
    return value


def run(source, s, out_dir):
    radius, angle = _setting(s, "radius", 4, 0, 10000), _setting(s, "min_angle", 5, 0, 180)
    style = str(s.get("style", "round"))
    if style not in ("round", "chamfer"):
        raise Stop("vector.bad-setting", "style must be round or chamfer", "choose one of the two")
    with open(source, "rb") as f:
        data = f.read()
    try:
        doc = minidom.parseString(data)
    except (ExpatError, ValueError, LookupError) as exc:
        raise Stop("vector.unreadable", f"This SVG cannot be read: {exc}", "open it in a drawing program and save it as plain SVG") from exc
    if doc.documentElement.tagName.rpartition(":")[2] != "svg":
        raise Stop("vector.unreadable", "This file is not an SVG", "choose an SVG file")
    sheets, corners, shapes, warnings = _Sheets(doc), 0, 0, []
    for elem in list(doc.getElementsByTagName("*")):
        tag = elem.tagName.rpartition(":")[2]
        if tag not in SHAPES or not radius or _in_skipped(elem):
            continue
        scale = _scale(elem)
        if not scale:
            continue
        try:
            done = _round_shape(doc, elem, radius / scale, math.radians(angle), style == "chamfer", sheets)
        except ValueError as exc:
            done = str(exc)
        if isinstance(done, str):
            label = elem.getAttribute("id")
            warnings.append(f"{tag}{f' #{label}' if label else ''} was left as it is: {done}")
        elif done:
            corners, shapes = corners + done, shapes + 1
    if not corners and not warnings:
        warnings.append("no sharp corners were found between straight lines")
    out = os.path.join(out_dir, "rounded.svg")
    with open(out, "wb") as f:
        # an untouched drawing stays byte for byte the same
        f.write(doc.toxml(encoding="utf-8") + b"\n" if corners else data)
    return {"vector": {"path": out, "format": "svg", "props": {"corners": corners, "shapes": shapes, "warnings": warnings[:20]}}}
