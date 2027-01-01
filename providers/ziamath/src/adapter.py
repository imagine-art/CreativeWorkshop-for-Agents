"""ziamath provider: speaks provider-protocol@1 and draws formulas written in LaTeX."""
import json
import os
import re
import sys
import xml.etree.ElementTree as ET
from importlib.metadata import version

import ziamath
from latex2mathml import exceptions as tex
from latex2mathml.converter import convert
from ziamath.zmath import loadedfonts

PROVIDER = "ziamath"
CAPABILITY = "design.typeset.math"
MOST = 200              # lines in one picture
LONGEST = 5000          # signs in one line
LEADING = 0.55          # space between lines, in letter sizes
RELATIONS = ("leq", "geq", "le", "ge", "neq", "ne", "approx", "equiv", "sim", "simeq", "cong", "propto", "to", "rightarrow", "Rightarrow",
             "implies", "iff", "Leftrightarrow", "leftrightarrow", "mapsto", "in", "subset", "subseteq", "ll", "gg", "doteq")
NUMBERED = "align|equation|gather|alignat|multline|eqnarray|flalign"
WRONG = {               # what the reader of LaTeX says, for people
    tex.DoubleSubscriptsError: "a letter has two subscripts; use { }, such as x_{a_b}",
    tex.DoubleSuperscriptsError: "a letter has two powers; use { }, such as x^{a^b}",
    tex.ExtraLeftOrMissingRightError: "a \\left has no \\right",
    tex.MissingEndError: "a \\begin has no \\end",
    tex.MissingSuperScriptOrSubscriptError: "something is missing after ^ or _",
    tex.NoAvailableTokensError: "something is missing after the last command",
}

SIGNS = set("-−+±∓")
BEFORE_A_SIGN = set("=<>≤≥≈≠≡∼≃≅∝∈→⇒⇔↦([{,;:·×÷/∗+−±∓-")
ziamath.config.svg2 = False     # plain paths, which every program reads
ziamath.config.precision = 3


class Stop(Exception):
    def __init__(self, code, message, fix):
        super().__init__(message)
        self.code, self.fix = code, fix


def read(path):
    with open(path, "rb") as f:
        data = f.read()
    try:
        text = data.decode("utf-16" if data[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig")
    except UnicodeDecodeError as exc:
        raise Stop("math.not-text", "this file is not text in UTF-8", "give a text file with a formula in LaTeX, such as E = mc^2") from exc
    if "\0" in text:
        raise Stop("math.not-text", "this file is not text", "give a text file with a formula in LaTeX, such as E = mc^2")
    text = re.sub(r"(?<!\\)((?:\\\\)*)%.*", r"\1", text.replace("\r\n", "\n").replace("\r", "\n"))      # comments
    if "\\begin{document}" in text:
        raise Stop("math.whole-document", "this is a whole LaTeX document", "give only its formulas, one on each line")
    return text


def tokens(text):
    """(sign or command, start, end), so that \\{ is not taken for {."""
    for found in re.finditer(r"\\[a-zA-Z]+\*?|\\.|[^\\]|\\", text, re.S):
        yield found[0], found.start(), found.end()


def lines_of(text):
    """Every formula on its own line. Lines inside braces or \\begin ... \\end belong together."""
    text = re.sub(r"\\begin\{(aligned|align|equation|gather|gathered|split|displaymath|math)(\*?)\}(.*?)\\end\{\1\2\}",
                  lambda found: "\n" + found[3] + "\n", text, flags=re.S)
    rows, depth, start = [], 0, 0
    for token, at, end in tokens(text):
        if token in ("{", "\\begin", "\\left"):
            depth += 1
        elif token in ("}", "\\end", "\\right"):
            depth -= 1
        elif depth <= 0 and token in ("\n", "\\\\"):
            rows.append(text[start:at])
            start, depth = end, 0
    rows.append(text[start:])
    out = []
    for row in rows:
        row = " ".join(row.split())
        for before, after in (("$$", "$$"), ("\\[", "\\]"), ("\\(", "\\)")):
            if row.startswith(before) and row.endswith(after) and len(row) >= 4:
                row = row[2:-2].strip()
        if row in ("", "$$", "\\[", "\\]"):
            continue
        out.append(words_around(row))
    return out


def words_around(row):
    """`The area is $\\pi r^2$.` is a sentence with a formula in it."""
    dollars = [(at, end) for token, at, end in tokens(row) if token == "$"]
    if not dollars:
        return row
    if len(dollars) == 2 and dollars[0][0] == 0 and dollars[1][1] == len(row):
        return row[1:-1]
    if len(dollars) % 2:
        raise Stop("math.dollar", f"a $ is missing in {row!r}", "write a formula in a sentence between two $ signs, and an amount as \\$5")
    out, last = [], 0
    for (at, start), (end, after) in zip(dollars[::2], dollars[1::2]):
        if re.match(r"\.?\d", row[after:]):      # "$5 and $10": a formula does not close against a number
            raise Stop("math.dollar", f"these $ signs look like amounts of money in {row!r}",
                       "write an amount as \\$5, and a formula between two $ signs with a space before any number after it")
        if row[last:at].strip():
            out.append("\\text{" + row[last:at] + "}")
        out.append("{" + row[start:end] + "}")
        last = after
    if row[last:].strip():
        out.append("\\text{" + row[last:] + "}")
    return " ".join(out)


def cut(row, relations):
    """The two sides of the first & outside braces, or else of the first = or other relation."""
    depth, first, marks = 0, None, []
    for token, at, end in tokens(row):
        if token in ("{", "\\begin", "\\left"):
            depth += 1
        elif token in ("}", "\\end", "\\right"):
            depth -= 1
        elif depth == 0 and token == "&":
            marks.append(at)
        elif depth == 0 and first is None and (token in "=<>≤≥≈≠" or token[0] == "\\" and token[1:] in RELATIONS):
            first = at
    if marks:
        # Strip only alignment separators. A nested matrix needs its own column markers.
        chars = list(row)
        for at in marks[1:]:
            chars[at] = " "
        return row[:marks[0]], "".join(chars[marks[0] + 1:])
    return (row[:first], row[first:]) if relations and first is not None else None


def join_signs(root):
    """The sign of -3 stays at its number after = or ( or a comma, where the drawing would space it like a - b."""
    for row in root.iter():
        for before, sign in zip(row, row[1:]):
            if (before.tag.endswith("}mo") and sign.tag.endswith("}mo") and (sign.text or "") in SIGNS
                    and (before.text or "") in BEFORE_A_SIGN and before.get("form") != "postfix"):
                sign.set("lspace", "0")
                sign.set("rspace", "0")


class Formula:
    def __init__(self, source, where, size, colour, start=False):
        """start: the formula goes on after something, so a sign at its start keeps its space."""
        self.where = where
        self.drawn = None
        if not source.strip():
            return
        depth = 0
        for token, _, _ in tokens(source):
            depth += (token == "{") - (token == "}")
            if depth < 0:
                break
        if depth:
            raise Stop("math.brace", f"{where} has a {'{' if depth > 0 else '}'} without its other half", "close every { with a }, and write \\{ to show one")
        source = re.sub(r"\\begin\{(" + NUMBERED + r")\}", r"\\begin{\1*}", source)      # numbers come from the setting
        source = re.sub(r"\\end\{(" + NUMBERED + r")\}", r"\\end{\1*}", source)
        source = re.sub(r"\\tag\*?\{([^{}]*)\}", r"\\qquad\\text{(\1)}", source)
        source = re.sub(r"\\label\{[^{}]*\}|\\nonumber\b|\\notag\b", "", source)
        try:
            root = ET.fromstring(convert(("{}" if start else "") + source, display="block"))
            self.check(root)
            join_signs(root)
            root.set("mathcolor", colour)
            self.drawn = ziamath.Math(root, size=size)
        except Stop:
            raise
        except RecursionError as exc:
            raise Stop("math.too-deep", f"{where} is nested too deeply", "write it in shorter parts") from exc
        except Exception as exc:
            wrong = next((words for kind, words in WRONG.items() if isinstance(exc, kind)), "a part of a command is missing, such as the second { } of \\frac")
            raise Stop("math.invalid", f"{where} cannot be read: {wrong}", "correct the formula and try again") from exc

    def check(self, root):
        """An unknown command or letter would be drawn as itself or as an empty box."""
        font = loadedfonts["default"]
        for element in root.iter():
            text = element.text or ""
            if element.tag.endswith(("}mi", "}mo", "}mn")) and re.match(r"\\[a-zA-Z]", text):
                raise Stop("math.unknown-command", f"{self.where} has {text}, which is not known here", "use a command of LaTeX math, or \\operatorname{...} for a name")
            for letter in text:
                if not letter.isspace() and letter.isprintable() and font.glyphindex(letter) == 0:
                    raise Stop("font.missing-letter", f"{self.where} has {letter!r}, which the math font does not have",
                               "use Latin, Greek or Cyrillic letters and math signs")

    @property
    def box(self):
        """left, right, above the line, below the line"""
        if not self.drawn:
            return 0, 0, 0, 0
        box = self.drawn.node.bbox
        return box.xmin, box.xmax, box.ymax, -box.ymin

    @property
    def width(self):
        return self.box[1] - self.box[0]

    def put(self, svg, x, y):
        if self.drawn:
            self.drawn.node.draw(x - self.box[0], y, ET.SubElement(svg, "g"))


def _colour(value, name):
    found = re.fullmatch(r"#?([0-9a-fA-F]{3}|[0-9a-fA-F]{6})", value.strip())
    if not found:
        raise Stop("setting.invalid", f"{name} has {value.strip()!r}, which is not a colour", "use a hex colour such as #336699")
    short = found[1].lower()
    return "#" + ("".join(c * 2 for c in short) if len(short) == 3 else short)


def draw(path, settings, out_dir):
    sources = lines_of(read(path))
    if not sources:
        raise Stop("math.empty", "there is no formula in this file", "write a formula in LaTeX, such as E = mc^2")
    if len(sources) > MOST:
        raise Stop("math.too-long", f"{len(sources)} lines do not fit into one picture", f"give at most {MOST}")
    if max(map(len, sources)) > LONGEST:
        raise Stop("math.too-long", "a line is too long for one picture", "write it on several lines")
    size, margin = float(settings.get("size", 48)), int(settings.get("margin", 24))
    colour = _colour(str(settings.get("color", "#000000")), "color")
    background = str(settings.get("background", "transparent")).strip()
    align = settings.get("align", "auto")

    halves = [cut(source, align in ("auto", "relation")) for source in sources]
    pairs = align in ("auto", "relation") and len(sources) > 1 and (align == "relation" or all(halves))
    rows = []
    for number, (source, half) in enumerate(zip(sources, halves), 1):
        where = f"line {number}" if len(sources) > 1 else "the formula"
        if pairs and half:
            rows.append((Formula(half[0], where, size, colour), Formula(half[1], where, size, colour, start=bool(half[0].strip()))))
        else:
            rows.append((Formula("".join(half) if half else source, where, size, colour), None))
    middle = max([left.width for left, right in rows if right] or [0])
    after = max([right.width for _, right in rows if right] or [0])
    inner = max([middle + after] + [left.width for left, right in rows if not right])
    labels = [Formula(f"\\text{{({n})}}", "the number", size, colour) for n in range(1, len(rows) + 1)] if settings.get("numbers") else []
    gutter = size * 1.5 + max(label.width for label in labels) if labels else 0

    # A number stands to the right; the same space to the left keeps the formula in the middle.
    centred = align == "center" or align == "auto" and not pairs
    before = gutter if centred else 0
    width = before + inner + gutter + 2 * margin
    svg = ET.Element("svg")
    y = float(margin)
    for at, (left, right) in enumerate(rows):
        parts = [part for part in (left, right) if part] + labels[at:at + 1]
        above, below = max(part.box[2] for part in parts), max(part.box[3] for part in parts)
        y += above + (size * LEADING if at else 0)
        x = margin + before
        if right:
            left.put(svg, x + middle - left.width, y)
            right.put(svg, x + middle, y)
        else:
            left.put(svg, x + (inner - left.width) / 2 if centred else x, y)
        if labels:
            labels[at].put(svg, width - margin - labels[at].width, y)
        y += below
    whole = max(1, round(width)), max(1, round(y + margin))
    if max(whole) > 20000:
        raise Stop("math.too-long", f"the picture would be {whole[0]} x {whole[1]} pixels", "make size smaller or give fewer lines")
    svg.attrib.update({"xmlns": "http://www.w3.org/2000/svg", "width": str(whole[0]), "height": str(whole[1]),
                       "viewBox": f"0 0 {whole[0]} {whole[1]}", "role": "img", "aria-label": "; ".join(sources)})
    if background != "transparent":
        svg.insert(0, ET.Element("rect", {"width": str(whole[0]), "height": str(whole[1]), "fill": _colour(background, "background")}))
    title = ET.Element("title")
    title.text = "; ".join(sources)
    svg.insert(0, title)
    out = os.path.join(out_dir, "formula.svg")
    ET.ElementTree(svg).write(out, encoding="utf-8", xml_declaration=False)
    return {"vector": {"path": out, "format": "svg", "props": {"format": "svg", "width": whole[0], "height": whole[1], "lines": len(rows)}}}


def describe(_params):
    return {"provider": PROVIDER, "upstream_version": version("ziamath"), "bindings": [f"{CAPABILITY}@1"]}


def invoke(params):
    if params["capability"].split("@")[0] != CAPABILITY:
        raise LookupError(params["capability"])
    return {"outputs": draw(params["inputs"]["source"]["path"], params.get("settings") or {}, params["output_dir"])}


METHODS = {"describe": describe, "invoke": invoke}


def _error(request_id, code, message, fix):
    return {"jsonrpc": "2.0", "id": request_id,
            "error": {"code": -32000, "message": message, "data": {"code": code, "message": message, "fix": fix}}}


def main():
    out, sys.stdout = sys.stdout, sys.stderr        # stray prints must never corrupt the protocol
    for line in sys.stdin:
        if not line.strip():
            continue
        request = json.loads(line)
        request_id, method = request.get("id"), METHODS.get(request.get("method"))
        try:
            if method is None:
                response = _error(request_id, "protocol.unknown-method", f"unknown method {request.get('method')!r}", "use describe or invoke")
            else:
                response = {"jsonrpc": "2.0", "id": request_id, "result": method(request.get("params") or {})}
        except Stop as exc:
            response = _error(request_id, exc.code, str(exc), exc.fix)
        except LookupError as exc:
            response = _error(request_id, "provider.unsupported", f"{PROVIDER} does not implement {exc}", "check machine.yaml bindings")
        except Exception as exc:
            response = _error(request_id, "provider.failed", f"{type(exc).__name__}: {exc}", "check that the file holds LaTeX formulas")
        out.write(json.dumps(response) + "\n")
        out.flush()


if __name__ == "__main__":
    main()
