"""Draw the HTML labels of an SVG as text.

Mermaid and other diagram programs write each label as HTML in a <foreignObject>. resvg has no HTML and leaves those out
without a word, so a flowchart comes out as empty boxes. The words, their colours, fonts, line breaks and place are
written as SVG text instead. Pictures, tables and boxes placed by hand are more than text, and the run says so.
"""
import re
import xml.etree.ElementTree as ET

SVG = "{http://www.w3.org/2000/svg}"
# What a label takes over from the parts around it
INHERITED = {"color", "font-family", "font-size", "font-style", "font-weight", "text-align", "line-height", "white-space",
             "visibility", "direction", "font-variant", "font-stretch", "letter-spacing", "word-spacing"}
SVG_ATTRIBUTES = INHERITED - {"text-align", "line-height", "white-space"}
# What text looks like unless the label says otherwise. All of it is written, so that no rule for SVG text gets in.
PLAIN = {"font-family": "serif", "font-weight": "normal", "font-style": "normal", "font-variant": "normal", "font-stretch": "normal"}
START = {**PLAIN, "color": "black", "font-size": 16.0, "line-height": "normal", "white-space": "normal", "text-align": "start"}
BLOCKS = {"address", "article", "aside", "blockquote", "body", "dd", "div", "dl", "dt", "figure", "footer", "form", "h1", "h2",
          "h3", "h4", "h5", "h6", "header", "html", "li", "main", "nav", "ol", "p", "pre", "section", "table", "tr", "ul"}
BROWSER_STYLE = {
    **dict.fromkeys(("b", "strong", "th"), {"font-weight": "bold"}), **dict.fromkeys(("i", "em"), {"font-style": "italic"}),
    **dict.fromkeys(("code", "kbd", "samp"), {"font-family": "monospace"}), "pre": {"font-family": "monospace", "white-space": "pre"},
    "small": {"font-size": "0.83em"}, "center": {"text-align": "center"},
    **{f"h{n}": {"font-size": f"{size}em", "font-weight": "bold"} for n, size in enumerate((2, 1.5, 1.17, 1, 0.83, 0.67), 1)}}
# The space that a browser leaves above and below, in the size of the letters. Most diagram programs turn it off.
MARGINS = {**dict.fromkeys(("blockquote", "dl", "ol", "p", "pre", "ul"), 1), "h1": 0.67, "h2": 0.83, "h3": 1, "h4": 1.33,
           "h5": 1.67, "h6": 2.33}
SILENT = {"head", "script", "style", "template", "title"}
NOT_TEXT = {"audio", "button", "canvas", "embed", "iframe", "img", "input", "math", "object", "picture", "select", "svg",
            "table", "textarea", "video"}
UNITS = {"px": 1, "pt": 4 / 3, "pc": 16, "in": 96, "cm": 96 / 2.54, "mm": 96 / 25.4, "rem": 16}
NUMBER = re.compile(r"([-+]?(?:\d+\.?\d*|\.\d+))([a-z]*|%)")
COLOR = re.compile(r"#[0-9a-fA-F]{3,8}|[a-zA-Z]+|(?:rgb|hsl)a?\([\d\s.,%/a-z+-]+\)")
FONT = re.compile(r"((?:[a-z-]+\s+|\d00\s+)*)([\d.]+(?:px|pt|em|rem|%))(?:\s*/\s*([\d.]+[a-z%]*))?\s+(.+)", re.I | re.S)
COMPOUND = re.compile(r"(\*|[a-zA-Z][\w-]*)?((?:[.#][\w-]+)*)")


def _tag(element):
    return element.tag.rpartition("}")[2].lower() if isinstance(element.tag, str) else ""


def _length(text, size=16.0, whole=0.0):
    """A length in pixels, or None. size is what an em is, and whole what 100% is."""
    found = NUMBER.fullmatch(str(text).strip().lower())
    if not found:
        return None
    number, unit = float(found[1]), found[2]
    return number * {"": 1, "em": size, "ex": size / 2, "%": whole / 100, **UNITS}.get(unit, 1)


def _declared(css):
    """{property: (is it important, value)} of a style attribute or a rule."""
    found = {}
    for part in re.split(r";(?![^(]*\))", re.sub(r"/\*.*?\*/", "", css or "", flags=re.S)):
        name, colon, value = part.partition(":")
        name, value = name.strip().lower(), value.strip()
        if not colon or not value:
            continue
        plain = re.sub(r"\s*!\s*important$", "", value, flags=re.I)
        important, values = plain != value, {name: plain}
        if name == "font" and (font := FONT.fullmatch(plain)):
            looks = font[1].lower().split()
            values = {"font-size": font[2], "line-height": font[3] or "normal", "font-family": font[4],
                      "font-style": next((look for look in looks if look in ("italic", "oblique")), "normal"),
                      "font-weight": next((look for look in looks if look in ("bold", "bolder", "lighter") or look.isdigit()), "normal")}
        elif name == "background" and COLOR.fullmatch(plain):
            values = {"background-color": plain}
        elif name == "margin":
            sides = plain.split()
            values = {"margin-top": sides[0], "margin-bottom": sides[2 if len(sides) > 2 else 0]}
        for key, text in values.items():
            if important or not found.get(key, (False,))[0]:
                found[key] = (important, text)
    return found


def _selector(text):
    """A selector as [(does it have to be the direct parent, tag, ids and classes)], or None when it says more than that."""
    parts, direct = [], False
    for word in text.replace(">", " > ").split():
        if word == ">":
            direct = True
            continue
        found = COMPOUND.fullmatch(word)
        if not found:
            return None
        parts.append((direct, (found[1] or "*").lower(), re.findall(r"[.#][\w-]+", found[2])))
        direct = False
    return parts or None


def _fits(element, part):
    _, tag, marks = part
    names = {f".{name}" for name in element.get("class", "").split()} | {f"#{element.get('id')}"}
    return tag in ("*", _tag(element)) and names.issuperset(marks)


def _matches(path, selector):
    """Whether the last element of a path from the root is one that the selector means."""
    if not _fits(path[-1], selector[-1]):
        return False
    if len(selector) == 1:
        return True
    above = range(len(path) - 1, max(0, len(path) - 2) if selector[-1][0] else 0, -1)
    return any(_matches(path[:end], selector[:-1]) for end in above)


class _Styles:
    def __init__(self, root, read_rules):
        self.rules = []
        for sheet in root.iter():
            if _tag(sheet) != "style":
                continue
            for selectors, css in read_rules(sheet.text or ""):
                declared = _declared(css)
                for selector in sorted(selectors):
                    parts = _selector(selector)
                    if parts and declared:
                        marks = [mark for _, _, found in parts for mark in found]
                        weight = (sum(mark[0] == "#" for mark in marks), sum(mark[0] == "." for mark in marks),
                                  sum(tag != "*" for _, tag, _ in parts))
                        self.rules.append((weight, len(self.rules), parts, declared))
        self.rules.sort(key=lambda rule: rule[:2])

    def of(self, path, above, is_html):
        """The style of the last element in the path, given that of the one it is in."""
        element, chosen = path[-1], {}
        own = BROWSER_STYLE.get(_tag(element), {}) if is_html else {key: element.get(key) for key in SVG_ATTRIBUTES if element.get(key)}
        layers = [{key: (False, value) for key, value in own.items()}]
        layers += [declared for _, _, parts, declared in self.rules if _matches(path, parts)]
        for declared in (*layers, _declared(element.get("style"))):
            for key, (important, value) in declared.items():
                if important or not chosen.get(key, (False,))[0]:
                    chosen[key] = (important, value)
        style = {key: value for key, value in above.items() if key in INHERITED}
        for key, (_, value) in chosen.items():
            low = value.lower()
            if low in ("inherit", "unset") and key in INHERITED:
                continue
            if key == "font-size":
                value = _length(low, above["font-size"], above["font-size"])
                if value is None or value < 0:
                    continue
            elif key == "line-height" and low != "normal":
                # A plain number goes with the size of the letters. Everything else is fixed here and passed on.
                fixed = None if re.fullmatch(r"[\d.]+", low) else low
                value = low if fixed is None else (fixed, None)
            elif key == "color" and (low == "currentcolor" or not COLOR.fullmatch(value)):
                continue
            style[key] = value
        if isinstance(style["line-height"], tuple):
            style["line-height"] = _length(style["line-height"][0], style["font-size"], style["font-size"])
        return style


def _line_height(style):
    value, size = style["line-height"], style["font-size"]
    if isinstance(value, float):
        return value
    try:
        return float(value) * size
    except (TypeError, ValueError):
        return 1.2 * size


class _Line:
    def __init__(self, style):
        self.style, self.runs = style, []       # a run is (text, style)
        self.above = 0.0                        # the space between this line and the one before


class _Label:
    """The lines of one <foreignObject>, before they are broken to fit its width."""

    def __init__(self, styles, left_out):
        self.styles, self.left_out = styles, left_out
        self.lines, self.middle, self.paper = [], False, None
        self.new = True                         # whether the next word starts a line
        self.gap = 0.0                          # the space that the next line has above it

    def read(self, element, path, above):
        tag, path = _tag(element), [*path, element]
        if not tag or tag in SILENT:
            return
        style = self.styles.of(path, above, True)
        if style.get("display") == "none":
            return
        if tag in NOT_TEXT:
            self.left_out.add(f"<{tag}>")
            if tag != "table":
                return
        if style.get("position") in ("absolute", "fixed") or style.get("display") in ("grid", "inline-grid") or style.get("float", "none") != "none":
            self.left_out.add("the places of boxes")
        if "flex" in style.get("display", ""):
            across, down = style.get("justify-content", ""), style.get("align-items", "")
            if style.get("flex-direction", "row").startswith("column"):
                across, down = down, across
            self.middle = self.middle or "center" in down
            if "center" in across:
                style["text-align"] = "center"
        elif style.get("vertical-align") == "middle" and style.get("display") == "table-cell":
            self.middle = True
        if element.get("dir", "").lower() == "rtl":
            style["direction"] = "rtl"
        paper = style.get("background-color", "")
        if self.paper is None and COLOR.fullmatch(paper) and paper.lower() != "transparent":
            self.paper = paper
        block = tag in BLOCKS or style.get("display") in ("block", "flex", "list-item", "table")
        if tag == "br":
            if self.new:
                self.start(style)
            self.new = True
            return
        if block:
            self.new = True
            self.margin("margin-top", tag, style)
        if tag == "li":
            self.words("\u2022 ", style)
        self.words(element.text, style)
        for child in element:
            self.read(child, path, style)
            self.words(child.tail, style)
            if tag == "tr":
                self.words(" ", style)
        if block:
            self.new = True
            self.margin("margin-bottom", tag, style)

    def margin(self, side, tag, style):
        """Two margins that meet become one, the larger."""
        size = style["font-size"]
        wanted = _length(style.get(side, f"{MARGINS.get(tag, 0)}em"), size)
        self.gap = max(self.gap, wanted or 0.0)

    def start(self, style):
        self.lines.append(_Line(style))
        self.lines[-1].above, self.gap = self.gap, 0.0

    def words(self, text, style):
        if not text or style.get("visibility") in ("hidden", "collapse"):
            return
        keep = style["white-space"] in ("pre", "pre-wrap", "break-spaces")
        pieces = text.replace("\r\n", "\n").split("\n") if keep or style["white-space"] == "pre-line" else [text]
        for number, piece in enumerate(pieces):
            if number:
                if self.new:
                    self.start(style)
                self.new = True
            # the spaces that only lay out the file are not part of the words
            piece = piece.replace("\t", "    ") if keep else re.sub(r"[ \t\n\r\f]+", " ", piece)
            fresh = self.new or not self.lines
            if not keep and (fresh or not self.lines[-1].runs or self.lines[-1].runs[-1][0].endswith(" ")):
                piece = piece.lstrip(" ")
            if not piece or fresh and not piece.strip(" ") and not number:
                continue
            if fresh:
                self.start(style)
                self.new = False
            self.lines[-1].runs.append((piece, style))

    def finish(self):
        for line in self.lines:
            while line.runs and not line.runs[-1][0].rstrip(" "):
                line.runs.pop()
            if line.runs:
                text, style = line.runs[-1]
                line.runs[-1] = (text.rstrip(" "), style)
        while self.lines and not self.lines[-1].runs:
            self.lines.pop()
        return self.lines


def _write(parent, runs, anchor="start", **place):
    """One line of SVG text. Its whole look is in the style attribute, which wins over rules such as `.label text {fill: …}`."""
    text = ET.SubElement(parent, f"{SVG}text", {
        **place, "style": f"text-anchor:{anchor};dominant-baseline:auto;baseline-shift:baseline;text-decoration:none;opacity:1", "{http://www.w3.org/XML/1998/namespace}space": "preserve"})
    for words, style in runs:
        look = {"fill": style["color"], "fill-opacity": 1, "stroke": "none", "text-decoration": "none",
                "font-size": f"{style['font-size']:g}px"}
        for key, usual in PLAIN.items():
            value = str(style.get(key, usual))
            look[key] = usual if re.search(r"[;{}<>]", value) else value
        for key in ("letter-spacing", "word-spacing"):
            look[key] = f"{_length(style.get(key, 0), style['font-size']) or 0:g}"
        span = ET.SubElement(text, f"{SVG}tspan", {"style": ";".join(f"{key}:{value}" for key, value in look.items())})
        span.text = words
    return text


def _split(runs):
    """The words of a line as (the spaces before it, its runs): a word can be half bold."""
    words, spaces, fresh = [], "", True
    for text, style in runs:
        for piece in re.findall(r" +|[^ ]+", text):
            if piece[0] == " ":
                spaces, fresh = spaces + piece, True
            elif fresh:
                words.append((spaces, [(piece, style)]))
                spaces, fresh = "", False
            else:
                words[-1][1].append((piece, style))
    return words


def _joined(words, first=True):
    """The words with the spaces between them. Those before the first one count only where the line was not broken."""
    runs = []
    for number, (spaces, word) in enumerate(words):
        if number or first:
            word = [(spaces + word[0][0], word[0][1]), *word[1:]]
        for text, style in word:
            if runs and runs[-1][1] is style:
                runs[-1] = (runs[-1][0] + text, style)
            else:
                runs.append((text, style))
    return runs


def _break(lines, measure):
    """Break the lines that are wider than their label. lines: [(line, the width it has)]. Gives a list of lines for each."""
    probes, waiting = [], []
    for line, room in lines:
        words = _split(line.runs)
        if len(words) < 2 or room <= 0 or line.style["white-space"] in ("nowrap", "pre"):
            waiting.append(None)
            continue
        first = len(probes)
        probes += [_joined(words[:end + 1]) for end in range(len(words))]
        probes += [[("n n", line.style)], [("nn", line.style)]]
        waiting.append((words, first))
    widths, result = measure(probes) if probes else [], []
    for (line, room), found in zip(lines, waiting):
        if found is None:
            result.append([line.runs])
            continue
        words, first = found
        ends = widths[first:first + len(words)]
        space = widths[first + len(words)] - widths[first + len(words) + 1]
        made, start = [], 0
        for index in range(1, len(words)):
            before = ends[start - 1] + space * len(words[start][0]) if start else 0.0
            # Another font than the one the label was measured with can be a little wider.
            if ends[index] - before > room * 1.02:
                made.append(_joined(words[start:index], not start))
                start = index
        result.append([*made, _joined(words[start:], not start)])
    return result


def _page(root):
    box = [_length(part) for part in re.split(r"[\s,]+", root.get("viewBox", "").strip())]
    if len(box) == 4 and None not in box:
        return box[2], box[3]
    return tuple(_length(root.get(key, "0").replace("%", "x")) or 0.0 for key in ("width", "height"))


def draw(root, read_rules, measure, font="serif"):
    """Replace the HTML labels in the tree. Gives how many were written as text, and what of them cannot be shown.

    measure(list of runs) gives the width of each in pixels, in the fonts that will be used. font is for words without one.
    """
    styles, page = _Styles(root, read_rules), _page(root)
    labels, left_out = [], set()

    def walk(parent, path, above):
        children = list(parent)
        for child in children:
            if not isinstance(child.tag, str):
                continue
            style = styles.of([*path, child], above, False)
            if _tag(child) != "foreignobject":
                walk(child, [*path, child], style)
                continue
            # draw.io writes the same label as plain text beside it, for programs without HTML
            if _tag(parent) == "switch" and any(_tag(other) not in ("", "foreignobject") for other in children):
                continue
            label = _Label(styles, left_out)
            label.words(child.text, style)
            for part in child:
                label.read(part, [*path, child], style)
                label.words(part.tail, style)
            lines = label.finish()
            x, y, width, height = (_length(child.get(key, "0"), style["font-size"], page[key in ("y", "height")]) or 0.0
                                   for key in ("x", "y", "width", "height"))
            shown = width > 0 and height > 0 or style.get("overflow") == "visible" or "visible" in child.get("overflow", "")
            if shown and (lines or label.paper):
                labels.append((child, label, lines, (x, y, width, height)))

    first = styles.of([root], {**START, "font-family": font}, False)
    walk(root, [root], first)
    flat = [(line, box[2]) for _, _, lines, box in labels for line in lines]
    broken = iter(_break(flat, measure))
    for element, label, lines, (x, y, width, height) in labels:
        for child in list(element):
            element.remove(child)
        element.tag, element.text = f"{SVG}g", None
        for key in ("x", "y", "width", "height", "requiredFeatures", "requiredExtensions"):
            element.attrib.pop(key, None)
        if label.paper and width > 0 and height > 0:
            ET.SubElement(element, f"{SVG}rect", {"x": f"{x:g}", "y": f"{y:g}", "width": f"{width:g}", "height": f"{height:g}",
                                                  "style": f"fill:{label.paper};stroke:none"})
        rows = [(line, runs, 0.0 if number else line.above) for line in lines for number, runs in enumerate(next(broken))]
        heights = [max([_line_height(line.style), *(_line_height(style) for _, style in runs)]) for line, runs, _ in rows]
        below = label.gap
        # The program measured the label on its own page, which may have turned margins off without saying so in the SVG.
        # What does not fit was not there.
        if sum(heights) + below + sum(above for _, _, above in rows) > height * 1.05:
            rows, below = [(line, runs, 0.0) for line, runs, _ in rows], 0.0
        while rows and not rows[0][1] and sum(heights) > height * 1.05:
            del rows[0], heights[0]
        tall = sum(heights) + below + sum(above for _, _, above in rows)
        top = y + ((height - tall) / 2 if label.middle else 0)
        for (line, runs, above), tall in zip(rows, heights):
            top += above
            align = line.style["text-align"]
            if align in ("start", "justify", "end"):
                align = "right" if (line.style.get("direction") == "rtl") != (align == "end") else "left"
            across, anchor = {"center": (width / 2, "middle"), "right": (width, "end")}.get(align, (0, "start"))
            size = max((style["font-size"] for _, style in runs), default=0)
            if runs:        # letters stand 0.35 of their size below the middle of the line
                _write(element, runs, x=f"{x + across:g}", y=f"{top + tall / 2 + 0.35 * size:g}", anchor=anchor)
            top += tall
    return sum(bool(lines) for _, _, lines, _ in labels), sorted(left_out)


def probes(lines):
    """An SVG with one text for each line, to measure them by."""
    root = ET.Element(f"{SVG}svg", {"width": "100", "height": "100"})
    for number, runs in enumerate(lines):
        _write(root, runs, id=f"probe-{number}", x="0", y="0")
    return root


def widths(root, count):
    """How far each text reaches, from the outlines usvg made of them."""
    named = {element.get("id"): element for element in root.iter() if element.get("id")}
    found = []
    for number in range(count):
        element, reach = named.get(f"probe-{number}"), 0.0
        for path in element.iter(f"{SVG}path") if element is not None else ():
            numbers = re.findall(r"-?[\d.]+(?:e-?\d+)?", path.get("d", ""))
            reach = max([reach, *map(float, numbers[::2])])
        found.append(reach)
    return found
