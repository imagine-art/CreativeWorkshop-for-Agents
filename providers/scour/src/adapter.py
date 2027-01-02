"""scour provider: SVG minification, recoloring, and tight viewBox cropping."""
import codecs
import colorsys
import functools
import itertools
import json
import math
import os
import re
import sys
import unicodedata
import xml.etree.ElementTree as ET
from xml.dom import minidom

import cssselect2
import tinycss2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import svg_validate  # noqa: E402
from scour import scour as scour_mod

_SVG_NS = "http://www.w3.org/2000/svg"
ET.register_namespace("", _SVG_NS)
_XLINK_NS = "http://www.w3.org/1999/xlink"
ET.register_namespace("xlink", _XLINK_NS)

_NUM_RE = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def _channel(text, full):
    """One number of an rgb() colour, as a share of its full value from 0 to 1."""
    number = text.removesuffix("%")
    if not _NUM_RE.fullmatch(number) or not math.isfinite(float(number)):
        raise ValueError("invalid colour channel")
    share = float(number) / (100 if text.endswith("%") else full)
    return max(0.0, min(1.0, share))


def _hue(text):
    """The angle of an hsl() colour, as a share of the full circle."""
    number, turn = next((text.removesuffix(unit), size) for unit, size in (("grad", 400), ("rad", math.tau), ("turn", 1), ("deg", 360), ("", 360))
                        if text.endswith(unit))
    if not _NUM_RE.fullmatch(number) or not math.isfinite(float(number)):
        raise ValueError("invalid hue")
    return float(number) / turn % 1


def _norm_hex(val):
    """One spelling for each solid colour: red, #f00, #ff0000ff, rgb(255, 0, 0) and hsl(0, 100%, 50%) are all #ff0000.

    Anything else, see-through colours included, keeps its own spelling.
    """
    if not val:
        return ""
    s = val.strip().lower()
    solid = scour_mod.colors.get(s, s)
    if re.fullmatch(r"#(?:[0-9a-f]{3,4}|[0-9a-f]{6}|[0-9a-f]{8})", solid):
        h = solid[1:]
        if len(h) < 6:
            h = "".join(c * 2 for c in h)
        return "#" + h[:6] if h[6:] in ("", "ff") else s
    color = re.fullmatch(r"(rgb|hsl)a?\(([^()]*)\)", solid)
    if color:
        if "," in color[2]:
            parts = [part.strip() for part in color[2].split(",")]
        else:
            channels, slash, alpha = color[2].partition("/")
            parts = channels.split()
            if len(parts) != 3:
                return s
            if slash:
                parts.append(alpha.strip())
        try:
            if len(parts) == 3 or (len(parts) == 4 and _channel(parts[3], 1) == 1):
                if color[1] == "hsl":
                    hue, saturation, lightness = _hue(parts[0]), _channel(parts[1], 100), _channel(parts[2], 100)
                    rgb = colorsys.hls_to_rgb(hue, lightness, saturation)
                else:
                    rgb = [_channel(part, 255) for part in parts[:3]]
                return "#" + "".join(f"{math.floor(round(share * 255, 6) + 0.5):02x}" for share in rgb)
        except ValueError:  # not numbers, such as rgb(var(--brand))
            pass
    return s


_VAR_RE = re.compile(r"\bvar\(\s*(--[\w-]+)", re.I)
_COLOR_FUNCTIONS = ("rgb(", "rgba(", "hsl(", "hsla(", "hwb(", "lab(", "lch(", "oklab(", "oklch(", "color(", "color-mix(")


def _is_color(val):
    """Whether a CSS variable holds a colour, and not a width or the bare numbers of one."""
    cur = _norm_hex(val)
    return cur.startswith(("#", "var(", *_COLOR_FUNCTIONS)) or cur in scour_mod.colors


def _variable_call(val):
    """(name, fallback) of a value that is one var(), with None for no fallback, or nothing when it is something else."""
    tokens = [token for token in tinycss2.parse_component_value_list(val) if token.type not in ("comment", "whitespace")]
    if len(tokens) != 1 or tokens[0].type != "function" or tokens[0].lower_name != "var":
        return None
    name, comma, fallback = tinycss2.serialize(tokens[0].arguments).partition(",")
    return name.strip(), fallback.strip() if comma else None


def _filled_in(val, known, done=None):
    """The value with the variables in it replaced by what they hold, as far as that is known."""
    done, parts = {} if done is None else done, []
    for token in tinycss2.parse_component_value_list(val):
        text = token.serialize()
        if token.type == "function":
            call = _variable_call(text)
            if not call:
                text = f"{token.name}({_filled_in(tinycss2.serialize(token.arguments), known, done)})"
            elif call[0] in known:
                if call[0] not in done:
                    done[call[0]] = text        # one that leads back to itself stays as it is
                    done[call[0]] = _filled_in(known[call[0]], known, done)
                text = done[call[0]]
            elif call[1] is not None:
                text = _filled_in(call[1], known, done)
        parts.append(text)
    filled = "".join(parts)
    return filled if len(filled) < 5000 else val


def _recolor_value(val, src_norm, dst_hex, known=None):
    cur = _norm_hex(val)
    if "var(" in cur:
        call = _variable_call(val)
        if call:        # the colour is changed where the variable gets its value. Only the spare one is here
            spare, did = _recolor_value(call[1], src_norm, dst_hex, known) if call[1] else ("", False)
            return (f"var({call[0]}, {spare})", True) if did else (val, False)
        cur = _norm_hex(_filled_in(val, known or {}))       # such as hsl(var(--brand)), which holds bare numbers
    if (not cur or cur in ("none", "transparent", "inherit", "initial", "unset", "revert", "revert-layer", "context-fill", "context-stroke")
            or cur == "currentcolor" and src_norm or cur.startswith(("url(", "var("))):
        return val, False
    if not src_norm or cur == src_norm:
        return dst_hex, True
    return val, False


_PAINT = ("fill", "stroke", "stop-color")
_FILLABLE_SHAPES = {"path", "rect", "circle", "ellipse", "polygon", "polyline"}
_TEXTS = {"text", "tspan", "textPath"}


def _is_style(elem):
    return isinstance(elem.tag, str) and elem.tag.split("}")[-1] == "style"


def _name(elem):
    return elem.tag.split("}")[-1] if isinstance(elem.tag, str) else ""


def _css_rules(tokens):
    """Find declaration blocks, including rules inside conditional and animation blocks."""
    stack = [(iter(tinycss2.parse_stylesheet(tokens)), True)]
    while stack:
        rules, unconditional = stack[-1]
        rule = next(rules, None)
        if rule is None:
            stack.pop()
        elif rule.type == "qualified-rule":
            yield rule, unconditional
        elif rule.type == "at-rule" and rule.content and (
                rule.lower_at_keyword in ("media", "supports", "layer", "container", "scope", "starting-style")
                or rule.lower_at_keyword.endswith("keyframes")):
            stack.append((iter(tinycss2.parse_rule_list(rule.content)), False))


def _css_values(tokens, names):
    for declaration in tinycss2.parse_declaration_list(tokens, skip_comments=True, skip_whitespace=True):
        if declaration.type != "declaration":
            continue
        if (declaration.name if declaration.name.startswith("--") else declaration.lower_name) not in names:     # variables are case-sensitive
            continue
        value = [token for token in declaration.value if token.type not in ("comment", "whitespace")]
        if value:
            yield declaration, tinycss2.serialize([token for token in declaration.value if token.type != "comment"]).strip(), value


def _fill_rules(root, sheets):
    """Match complete selectors against the SVG before deciding whether a fill is implicit."""
    matcher = cssselect2.Matcher()
    for elem, (_, rules) in sheets.items():
        if elem.get("media", "all") not in ("all", ""):
            continue
        for rule, unconditional in rules:
            fills = list(_css_values(rule.content, ("fill",)))
            if unconditional and fills:
                plain = re.fullmatch(r"[.#]?[\w-]+", tinycss2.serialize(rule.prelude).strip()) is not None
                try:
                    selectors = cssselect2.compile_selector_list(rule.prelude)
                except cssselect2.SelectorError:
                    continue
                for selector in selectors:
                    for declaration, fill, _ in fills:
                        matcher.add_selector(selector, (fill, declaration.important, plain))
    return {wrapped.etree_element: [payload for _, _, pseudo, payload in matcher.match(wrapped) if pseudo is None]
            for wrapped in cssselect2.ElementWrapper.from_xml_root(root).iter_subtree()}


def _has_inline(elem, property_name):
    return any(_css_values(elem.get("style", ""), (property_name,)))


def _has_fill(elem, fills):
    """Whether an element gets a fill itself, not from a parent."""
    return "fill" in elem.attrib or _has_inline(elem, "fill") or bool(fills[elem])


def _paints_default_black(root, rules):
    """Whether something is drawn black because neither it nor a parent says otherwise."""
    ids = {elem.get("id"): elem for elem in root.iter()}
    todo, seen = [root], set()
    while todo:
        elem = todo.pop()
        name = _name(elem)
        if elem in seen or name in ("mask", "clipPath") or _has_fill(elem, rules):
            continue
        seen.add(elem)
        if name in _FILLABLE_SHAPES or name in _TEXTS and "".join([elem.text or "", *(child.tail or "" for child in elem)]).strip():
            return True
        if name == "use":       # what it draws takes the fill from here
            link = (elem.get("href") or elem.get(f"{{{_XLINK_NS}}}href") or "").strip()
            target = ids.get(link[1:])
            if target is not None:
                todo.extend(target if _name(target) == "symbol" else [target])
        elif name == "defs":
            todo.extend(child for child in elem if _name(child) not in _FILLABLE_SHAPES | _TEXTS | {"g", "use"})
        elif name != "symbol":
            todo.extend(elem)
    return False


def _variables(root, sheets, inline):
    """The CSS variables that colours go through, and the value of each that has only one."""
    values, uses = {}, {name for elem in root.iter() for paint in _PAINT for name in _VAR_RE.findall(elem.get(paint) or "")}
    blocks = [*inline.values(), *(rule.content for _, rules in sheets.values() for rule, _ in rules)]
    for tokens in blocks:
        for declaration in tinycss2.parse_declaration_list(tokens, skip_comments=True, skip_whitespace=True):
            if declaration.type != "declaration":
                continue
            value = tinycss2.serialize(declaration.value).strip()
            if declaration.name.startswith("--"):
                values.setdefault(declaration.name, set()).add(value)
            elif declaration.lower_name in _PAINT:
                uses.update(_VAR_RE.findall(value))
    found, waiting = set(), list(uses)
    while waiting:
        name = waiting.pop()
        if name not in found:
            found.add(name)
            waiting += [other for value in values.get(name, ()) for other in _VAR_RE.findall(value)]
    return tuple(sorted(found)), {name: next(iter(own)) for name, own in values.items() if len(own) == 1}


def _replace_css(tokens, names, src_color, dst_color, known):
    """Change declaration values while retaining the surrounding CSS tokens, including !important."""
    edits = {}
    changed = 0
    for declaration, value, value_tokens in _css_values(tokens, names):
        if declaration.name.startswith("--") and not _is_color(value):
            continue
        replacement, did = _recolor_value(value, src_color, dst_color, known)
        if did:
            changed += 1
            edits.update({id(token): [] for token in value_tokens})
            edits[id(value_tokens[0])] = tinycss2.parse_component_value_list(replacement)
    if edits:
        tokens[:] = [item for token in tokens for item in edits.get(id(token), [token])]
    return changed


def _recolor_svg(svg_text, from_color, to_color):
    root = ET.fromstring(svg_text)
    src_norm = _norm_hex(from_color) if from_color else ""
    dst_hex = _norm_hex(to_color) or "#111111"
    changed = 0
    sheets, inline = {}, {}
    for elem in root.iter():
        if _is_style(elem):
            tokens = tinycss2.parse_component_value_list(elem.text or "")
            sheets[elem] = tokens, list(_css_rules(tokens))
        if elem.get("style"):
            inline[elem] = tinycss2.parse_component_value_list(elem.get("style"))
    variables, known = _variables(root, sheets, inline)
    paints = (*_PAINT, *variables)
    # `color` paints through currentColor. Comments and unrelated declarations do not use it.
    follows_color = src_norm and (
        any((elem.get(name) or "").strip().lower() == "currentcolor" for elem in root.iter() for name in _PAINT)
        or any(value.lower() == "currentcolor" for tokens in inline.values() for _, value, _ in _css_values(tokens, paints))
        or any(value.lower() == "currentcolor" for _, rules in sheets.values() for rule, _ in rules
               for _, value, _ in _css_values(rule.content, paints)))
    names = (*paints, "color") if follows_color else paints
    # The shades of a mask say how much shows through. They are not colours of the picture.
    masks = [elem for elem in root.iter() if _name(elem) == "mask"]
    shades = {elem for mask in masks for elem in mask.iter()}
    rules = _fill_rules(root, sheets)
    conditional = any(elem.get("media", "all") not in ("all", "") or any(not unconditional for _, unconditional in rules)
                      for elem, (_, rules) in sheets.items())
    for elem in shades:
        # A variable that is about to change must not change a shade with it.
        for name in _PAINT:
            if _VAR_RE.search(elem.get(name) or ""):
                elem.set(name, _filled_in(elem.get(name), known))
        if _VAR_RE.search(elem.get("style") or ""):
            elem.set("style", _filled_in(elem.get("style"), known))
        found = [(_filled_in(fill, known), important, plain) for fill, important, plain in rules[elem]]
        # Write the shade on the element when its rule is about to change, and it is clear that this rule decides.
        if len(found) == 1 and not conditional:
            fill, important, plain = found[0]
            if plain and not _has_inline(elem, "fill") and _recolor_value(fill, src_norm, dst_hex)[1]:
                elem.set("style", f"{elem.get('style', '')};fill:{fill}{'!important' if important else ''}".lstrip(";"))

    # Write the black that is there by default on the root, where it can be replaced like any other colour.
    if src_norm in ("", "#000000") and _paints_default_black(root, rules):
        parents = {child: elem for elem in root.iter() for child in elem}
        for mask in masks:
            above = mask
            while above is not None and not _has_fill(above, rules):
                above = parents.get(above)
            if above is None:
                mask.set("fill", "#000000")
        root.attrib["fill"] = "#000000"
    if src_norm == "#000000" and follows_color and not _has_inline(root, "color"):
        root.attrib.setdefault("color", "#000000")

    for elem in root.iter():
        if elem in sheets:
            tokens, sheet_rules = sheets[elem]
            edits = sum(_replace_css(rule.content, names, src_norm, dst_hex, known) for rule, _ in sheet_rules)
            if edits:
                elem.text = tinycss2.serialize(tokens)
                changed += edits
        if elem in shades:
            continue
        for attr in names:
            if attr in elem.attrib:
                new_val, did = _recolor_value(elem.attrib[attr], src_norm, dst_hex, known)
                if did:
                    elem.attrib[attr] = new_val
                    changed += 1
        if elem in inline:
            tokens = inline[elem]
            edits = _replace_css(tokens, names, src_norm, dst_hex, known)
            if edits:
                elem.set("style", tinycss2.serialize(tokens))
                changed += edits
    return ET.tostring(root, encoding="unicode", xml_declaration=False), changed


def _f(val, default=0.0):
    if val is None:
        return default
    m = _NUM_RE.search(str(val))
    return float(m.group(0)) if m else default


def _arc(x1, y1, rx, ry, angle, large, sweep, x2, y2):
    """An arc as centre + across * cos(t) + down * sin(t), with t from start to start + span. None where it is a straight line."""
    rx, ry, phi = abs(rx), abs(ry), math.radians(angle)
    cos, sin = math.cos(phi), math.sin(phi)
    u = (cos * (x1 - x2) + sin * (y1 - y2)) / 2
    v = (cos * (y1 - y2) - sin * (x1 - x2)) / 2
    if not rx or not ry or not (u or v):
        return None
    grow = max(1.0, math.hypot(u / rx, v / ry))  # radii too small to reach are scaled up, as renderers do
    rx, ry = rx * grow, ry * grow
    num = (rx * ry) ** 2 - (rx * v) ** 2 - (ry * u) ** 2
    k = math.sqrt(max(0.0, num) / ((rx * v) ** 2 + (ry * u) ** 2))
    if bool(large) == bool(sweep):
        k = -k
    cu, cv = k * rx * v / ry, -k * ry * u / rx
    cx = cos * cu - sin * cv + (x1 + x2) / 2
    cy = sin * cu + cos * cv + (y1 + y2) / 2
    start = math.atan2((v - cv) / ry, (u - cu) / rx)
    span = (math.atan2((-v - cv) / ry, (-u - cu) / rx) - start) % math.tau
    if not sweep:
        span -= math.tau
    return [(cx, cy), (rx * cos, rx * sin), (-ry * sin, ry * cos)], (start, span)


def _arc_points(arc):
    """The leftmost, rightmost, top and bottom points an arc passes through."""
    ((cx, cy), (ax, ay), (bx, by)), (start, span) = arc
    pts = []
    for t in (math.atan2(bx, ax), math.atan2(by, ay)):
        for t in (t, t + math.pi):
            if (t - start if span > 0 else start - t) % math.tau <= abs(span):
                pts.append((cx + ax * math.cos(t) + bx * math.sin(t), cy + ay * math.cos(t) + by * math.sin(t)))
    return pts


def _path_points(d):
    """Points around the path, and its outline: [pieces, closed] per subpath, each piece an _arc or (Bezier points, None)."""
    tokens = re.findall(r"[A-Za-z]|[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", d or "")
    pts = []
    i = 0
    cmd = ""
    cx, cy = 0.0, 0.0
    sx, sy = 0.0, 0.0
    outline = [[[], False]]
    before, handle = "Z", (0.0, 0.0)  # the last command and control point, which S and T continue from
    while i < len(tokens):
        if tokens[i].isalpha():
            cmd = tokens[i]
            i += 1
            if cmd in ("Z", "z"):
                outline[-1][0].append(([(cx, cy), (sx, sy)], None))
                outline[-1][1] = True
                outline.append([[], False])
                cx, cy = sx, sy
                before = "Z"
                continue
        if not cmd:
            break
        u = cmd.upper()
        rel = cmd.islower()
        x0, y0, seen, arc = cx, cy, len(pts), None
        try:
            if u in ("M", "L", "T"):
                x, y = float(tokens[i]), float(tokens[i + 1])
                i += 2
                cx, cy = (cx + x, cy + y) if rel else (x, y)
                if u == "M":
                    sx, sy = cx, cy
                    cmd = "l" if rel else "L"
                    outline.append([[], False])
                pts.append((cx, cy))
            elif u == "H":
                x = float(tokens[i])
                i += 1
                cx = cx + x if rel else x
                pts.append((cx, cy))
            elif u == "V":
                y = float(tokens[i])
                i += 1
                cy = cy + y if rel else y
                pts.append((cx, cy))
            elif u == "C":
                vals = [float(tokens[i + k]) for k in range(6)]
                i += 6
                for k in (0, 2, 4):
                    px, py = (cx + vals[k], cy + vals[k + 1]) if rel else (vals[k], vals[k + 1])
                    pts.append((px, py))
                cx, cy = pts[-1]
            elif u in ("S", "Q"):
                vals = [float(tokens[i + k]) for k in range(4)]
                i += 4
                for k in (0, 2):
                    px, py = (cx + vals[k], cy + vals[k + 1]) if rel else (vals[k], vals[k + 1])
                    pts.append((px, py))
                cx, cy = pts[-1]
            elif u == "A":
                for k in (3, 4):  # minified paths glue the two flags to what follows: "0 011 1"
                    flag = tokens[i + k]
                    if len(flag) > 1 and flag[0] in "01":
                        tokens[i + k:i + k + 1] = [flag[0], flag[1:]]
                rx, ry, angle, large, sweep, x, y = [float(tokens[i + k]) for k in range(7)]
                i += 7
                if rel:
                    x, y = cx + x, cy + y
                arc = _arc(cx, cy, rx, ry, angle, large, sweep, x, y)
                pts.extend(_arc_points(arc) if arc else [])
                pts.append((x, y))
                cx, cy = x, y
            else:
                i += 1
        except (IndexError, ValueError):
            break
        if arc:
            outline[-1][0].append(arc)
        elif u != "M" and len(pts) > seen:
            curve = [(x0, y0)] + pts[seen:]
            if u in ("S", "T"):
                curve.insert(1, (2 * x0 - handle[0], 2 * y0 - handle[1]) if before in ("CS" if u == "S" else "QT") else (x0, y0))
            handle = curve[-2]
            outline[-1][0].append((curve, None))
        before = u
    return pts, outline


def _transform(value):
    """A transform attribute as one (a, b, c, d, e, f) matrix."""
    total = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
    for name, args in re.findall(r"(\w+)\s*\(([^)]*)\)", value or ""):
        v = [float(n) for n in _NUM_RE.findall(args)]
        if not v:
            continue
        m = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
        if name == "matrix" and len(v) == 6:
            m = tuple(v)
        elif name == "translate":
            m = (1.0, 0.0, 0.0, 1.0, v[0], v[1] if len(v) > 1 else 0.0)
        elif name == "scale":
            m = (v[0], 0.0, 0.0, v[1] if len(v) > 1 else v[0], 0.0, 0.0)
        elif name == "rotate":
            cos, sin = math.cos(math.radians(v[0])), math.sin(math.radians(v[0]))
            cx, cy = v[1:3] if len(v) > 2 else (0.0, 0.0)
            m = (cos, sin, -sin, cos, cx - cos * cx + sin * cy, cy - sin * cx - cos * cy)
        elif name == "skewX":
            m = (1.0, 0.0, math.tan(math.radians(v[0])), 1.0, 0.0, 0.0)
        elif name == "skewY":
            m = (1.0, math.tan(math.radians(v[0])), 0.0, 1.0, 0.0, 0.0)
        total = _compose(total, m)
    return total


def _compose(outer, inner):
    a, b, c, d, e, f = outer
    g, h, i, j, k, l = inner
    return (a * g + c * h, b * g + d * h, a * i + c * j, b * i + d * j, a * k + c * l + e, b * k + d * l + f)


# Presentation settings that decide where a shape paints, and whether it does.
_STYLE = {"font-size": 16.0, "stroke": "none", "stroke-width": 1.0, "stroke-linejoin": "miter", "stroke-linecap": "butt",
          "stroke-miterlimit": 4.0, "stroke-dasharray": "none", "vector-effect": "none", "filter": "none",
          "marker-start": "none", "marker-mid": "none", "marker-end": "none", "overflow": "hidden"}
_LEAST = {"stroke-width": 0, "stroke-miterlimit": 1}
_UNITS = {"": 1.0, "px": 1.0, "pt": 96 / 72, "pc": 16.0, "in": 96.0, "cm": 96 / 2.54, "mm": 96 / 25.4, "q": 96 / 101.6}
_STYLE.update({"text-anchor": "start", "letter-spacing": "0", "word-spacing": "0", "text-transform": "none", "direction": "ltr",
               "writing-mode": "horizontal-tb", "dominant-baseline": "auto", "alignment-baseline": "auto", "baseline-shift": "0",
               "white-space": "normal"})
_STYLE.update({"fill": "black", "fill-opacity": "1", "stroke-opacity": "1", "visibility": "visible"})
# Settings that children do not take over. The last ones exist in CSS only, or mean something else as an attribute.
_SIZES = {"x", "y", "width", "height", "cx", "cy", "r", "rx", "ry", "x1", "y1", "x2", "y2"}
_CSS_ONLY = {"transform", "translate", "rotate", "scale", "d"}
_ALONE = {"display", "opacity", "clip-path", "mask", "transform-origin", "transform-box", *_SIZES, *_CSS_ONLY}
_ATTRIBUTES = {*_STYLE, *_ALONE} - _CSS_ONLY
_FONT_SIZES = {"xx-small": 0.6, "x-small": 0.75, "small": 0.89, "medium": 1.0, "large": 1.2, "x-large": 1.5, "xx-large": 2.0,
               "xxx-large": 3.0}


@functools.lru_cache(4096)
def _length(value, em=16.0, full=100.0):
    """A length in user units, or None if it is not one. ex and ch count as a whole em, which is never too thin."""
    found = re.fullmatch(rf"({_NUM_RE.pattern})(%|[a-z]*)", value.strip().lower())
    unit = {**_UNITS, "em": em, "rem": em, "ex": em, "ch": em, "%": full / 100}.get(found[2]) if found else None
    return None if unit is None else float(found[1]) * unit


def _uncomment(css):
    """CSS without its comments. One that is never closed runs to the end."""
    return re.sub(r"/\*.*?(?:\*/|\Z)", "", css, flags=re.DOTALL)


def _font_shorthand(found):
    """The size in a declaration such as "font: bold 24px/1.2 Arial"."""
    size = re.search(rf"(?<!\S)({_NUM_RE.pattern}(?:%|[a-z]+)|(?:xx?x?-)?(?:small|large)|medium)(?=[\s/])", found[1].lower())
    return f"font-size:{size[1]}{'!important' if '!' in found[1] else ''}" if size else ""


def _declared(css):
    """The presentation settings in a list of CSS declarations: the plain ones and the !important ones."""
    plain, important = {}, {}
    for item in re.sub(r"(?:^|(?<=;))\s*font\s*:([^;]*)", _font_shorthand, _uncomment(css), flags=re.I).split(";"):
        name, _, value = item.partition(":")
        value, bang, _ = value.partition("!")
        name, value = name.strip().lower(), value.strip()
        # the fragment of a URL is a case-sensitive id, and path data has its own capitals
        if name not in ("filter", "marker", "marker-start", "marker-mid", "marker-end", "clip-path", "mask", "d") or "(" not in value:
            value = value.lower()
        if name in _LEAST and value not in ("initial", "inherit", "unset", "revert", "revert-layer"):
            size = _length(value)
            if size is None or size < _LEAST[name]:  # renderers skip these, so a setting underneath still counts
                continue
        # "marker" is a CSS shorthand for all three; as an XML attribute it means nothing
        for key in ("marker-start", "marker-mid", "marker-end") if name == "marker" else (name,):
            if (key in _STYLE or key in _ALONE) and value:
                (important if bang else plain)[key] = value
    return plain, important


def _style_rules(root, media):
    """The CSS rules about these settings as (strength, selector, settings), listed under the last #id, .class or tag they ask for."""
    rules, order = {}, itertools.count()
    for elem in filter(_is_style, root.iter()):
        css = _uncomment(elem.text or "").replace("<!--", "").replace("-->", "")
        if not media:
            css = re.sub(r"@media[^{}@]*\{(?:[^{}]*\{[^{}]*\})*[^{}]*\}", "", css)
        for rule in css.split("}"):
            head, _, body = rule.rpartition("{")
            settings = _declared(body)
            for selector in re.split("[{;]", head)[-1].split(",") if any(settings) else ():
                parts = re.findall(r">|[^\s>]+", selector)
                strength = selector.count("#"), selector.count("."), sum(part[0] not in ".#*>" for part in parts), next(order)
                if parts:
                    rules.setdefault(re.split("(?=[.#])", parts[-1])[-1], []).append((strength, parts, settings))
    return rules


def _matches(elem, selector, parents):
    """Whether a selector of tags, .classes, #ids, spaces and > picks this element. Any other kind picks nothing."""
    if not selector:
        return False
    *above, last = selector
    tag, *marks = re.split(r"(?=[.#])", last)
    classes = (elem.get("class") or "").split()
    if tag not in ("", "*", elem.tag.split("}")[-1]) or not all(
            mark[1:] == elem.get("id") if mark[0] == "#" else mark[1:] in classes for mark in marks):
        return False
    if not above:
        return True
    elem = parents.get(elem)
    if above[-1] == ">":
        return elem is not None and _matches(elem, above[:-1], parents)
    while elem is not None and not _matches(elem, above, parents):
        elem = parents.get(elem)
    return elem is not None


def _own_style(elem, rules, parents):
    """The presentation settings on this element itself. Attributes give way to CSS rules, those to inline style, and all to !important."""
    keys = {"*", elem.tag.split("}")[-1], f"#{elem.get('id')}", *(f".{name}" for name in (elem.get("class") or "").split())}
    matching = sorted(rule for key in keys for rule in rules.get(key, ()) if _matches(elem, rule[1], parents))
    layers = [_declared(";".join(f"{name}:{elem.get(name)}" for name in _ATTRIBUTES if elem.get(name))),
              *(settings for _, _, settings in matching), _declared(elem.get("style") or "")]
    own = {}
    for layer in (*(plain for plain, _ in layers), *(important for _, important in layers)):
        own.update(layer)
    if own.get("stroke-width", "").endswith("%"):  # a share of the canvas, which the crop changes: write down today's size
        view = elem
        while view in parents and not view.get("viewBox"):
            view = parents[view]
        own["stroke-width"] = f"{_length(own['stroke-width'], full=math.hypot(*_canvas(view)) / math.sqrt(2)):g}"
        elem.set("style", f"{elem.get('style') or ''};stroke-width:{own['stroke-width']}".lstrip(";"))
    return own


def _font_size(value, parent):
    if value in _FONT_SIZES:
        return 16 * _FONT_SIZES[value]
    if value.endswith("rem"):  # relative to the size of the whole page, which depends on where the SVG is used
        parent = max(parent, 16.0)
    return _length({"larger": "1.2em", "smaller": "1em"}.get(value, value), parent, parent) or parent


def _inherit(parent, own):
    """The settings an element is drawn with, given those of the element around it."""
    if not own and parent["vector-effect"] == parent["filter"] == "none":
        return parent
    style = {**parent, "vector-effect": "none", "filter": "none"}
    for name, value in sorted(own.items()):  # font-size comes before stroke-width, which can be in em
        if name in _ALONE:
            continue
        if value == "initial":
            style[name] = _STYLE[name]
        elif name == "filter" and value == "inherit":
            style[name] = parent[name]
        elif value not in ("inherit", "unset", "revert", "revert-layer"):
            if name == "font-size":
                value = _font_size(value, style[name])
            style[name] = _length(value, style["font-size"]) if name in _LEAST else value
    return style


_NON_RENDERED = {"defs", "symbol", "clippath", "mask", "pattern", "marker", "lineargradient",
                 "radialgradient", "filter"}
_CROP_SHAPES = {"path", "line", "polyline", "polygon", "rect", "circle", "ellipse"}
_MAX_USES = 50_000
_KNOWN_EXTENSIONS = {"http://www.w3.org/1999/xhtml", "http://www.w3.org/1998/Math/MathML"}
_SURE_TO_SHOW = _CROP_SHAPES | {"g", "a", "svg", "switch", "use", "image", "text"}


def _shown_children(elem):
    """The children that can show. Of a <switch> that is the first one that the viewer supports, and viewers differ:
    the ones after it count too, unless it is a plain shape or group that every viewer shows."""
    space, _, tag = str(elem.tag).rpartition("}")
    for child in elem:
        # Browsers know no extensions. Illustrator puts a small placeholder that needs one in front of the artwork.
        needs = child.get("requiredExtensions")
        if needs is not None and not (needs.split() and set(needs.split()) <= _KNOWN_EXTENSIONS):
            continue
        yield child
        if (tag == "switch" and needs is None and child.get("systemLanguage") is None and child.get("requiredFeatures") is None
                and child.tag in {f"{space}}}{name}" if space else name for name in _SURE_TO_SHOW}):
            return


def _view_box(elem):
    box = [float(n) for n in _NUM_RE.findall(elem.get("viewBox") or "")]
    return box if len(box) == 4 and box[2] > 0 and box[3] > 0 else None


def _fit(box, align, width, height):
    """The matrix that scales and aligns a viewBox inside a viewport, as preserveAspectRatio says."""
    sx, sy = width / box[2], height / box[3]
    align = align or "xMidYMid"
    if "none" not in align:
        sx = sy = max(sx, sy) if "slice" in align else min(sx, sy)
    x, y = (0.0 if f"{axis}Min" in align else 1.0 if f"{axis}Max" in align else 0.5 for axis in ("x", "Y"))
    return (sx, 0.0, 0.0, sy, (width - box[2] * sx) * x - box[0] * sx, (height - box[3] * sy) * y - box[1] * sy)


def _vertices(outline):
    """(role, x, y, angle) for every point of a path that can carry a marker."""
    found = []
    for pieces, closed in _path_points(outline)[1]:
        if not pieces:
            continue
        ends = []  # per piece: (start point, end point, angle leaving, angle arriving)
        for points, sweep in pieces:
            trace = _trace(points, sweep, ((1.0, 0.0), (0.0, 1.0)))
            if trace:
                first, last = trace[0], trace[-1]
                ends.append((first[:2], last[:2], math.atan2(first[3], first[2]), math.atan2(last[3], last[2])))
            else:  # no length, so no direction of its own
                ends.append((points[0], points[0], None, None))
        # Carry the nearest direction across zero-length pieces once in each direction.
        before = [None]
        for _, _, _, arrival in ends:
            before.append(arrival if arrival is not None else before[-1])
        after = [None] * (len(ends) + 1)
        for n in reversed(range(len(ends))):
            departure = ends[n][2]
            after[n] = departure if departure is not None else after[n + 1]
        if closed:
            before[0], after[-1] = before[-1], after[0]
        for n in range(len(ends) + 1):
            x, y = ends[n][0] if n < len(ends) else ends[-1][1]
            angles = [a for a in (before[n], after[n]) if a is not None]
            angle = sum(angles) / len(angles) if angles else 0.0
            if len(angles) == 2 and abs(angles[0] - angles[1]) > math.pi:
                angle += math.pi  # bisect the smaller of the two angles
            turns = [angle]
            if closed and n in (0, len(ends)):  # SVG bisects here, some renderers use one side only: fit both
                side = after[n] if n == 0 else before[n]
                if side is not None:
                    turns.append(side)
            found.append((x, y, turns))
    last = len(found) - 1
    # the first and last vertex of the whole path are start and end, all others are mid
    return [(role, x, y, angle) for n, (x, y, turns) in enumerate(found)
            for role, applies in (("start", n == 0), ("mid", 0 < n < last), ("end", n == last)) if applies
            for angle in turns]


def _marker_matrix(marker, role, x, y, angle, stroke_width, em):
    """Maps a marker's contents onto its vertex, with the viewport size. None if it paints nothing."""
    width, height = (_length(marker.get(name) or "3", em) for name in ("markerWidth", "markerHeight"))
    scale = 1.0 if marker.get("markerUnits") == "userSpaceOnUse" else stroke_width
    if not width or not height or width < 0 or height < 0 or not scale:
        return None
    box = _view_box(marker)
    content = _fit(box, marker.get("preserveAspectRatio"), width, height) if box else _IDENTITY
    ref = []
    for name, full, words in (("refX", box[2] if box else width, ("left", "center", "right")),
                              ("refY", box[3] if box else height, ("top", "center", "bottom"))):
        value = (marker.get(name) or "0").strip()
        ref.append(full * words.index(value) / 2 if value in words else _length(value, em, full) or 0.0)
    a, b, c, d, e, f = content
    rx, ry = a * ref[0] + c * ref[1] + e, b * ref[0] + d * ref[1] + f
    orient = (marker.get("orient") or "0").strip()
    if orient in ("auto", "auto-start-reverse"):
        turn = angle + (math.pi if orient == "auto-start-reverse" and role == "start" else 0.0)
    else:
        number = re.fullmatch(rf"({_NUM_RE.pattern})(deg|rad|grad|turn)?", orient)
        units = {None: math.pi / 180, "deg": math.pi / 180, "rad": 1.0, "grad": math.pi / 200, "turn": math.tau}
        turn = float(number[1]) * units[number[2]] if number else 0.0
    cos, sin = math.cos(turn) * scale, math.sin(turn) * scale
    placed = _compose((cos, sin, -sin, cos, x, y), (1.0, 0.0, 0.0, 1.0, -rx, -ry))
    return placed, content, width, height


def _canvas(root):
    """The size percentages refer to: the viewBox, else the width and height."""
    box = [float(n) for n in _NUM_RE.findall(root.get("viewBox") or "")]
    return box[2:] if len(box) == 4 else tuple(_length(root.get(name) or "") or 100.0 for name in ("width", "height"))


def _ids(root):
    """Elements by id. Browsers take the first one when an id repeats."""
    return {elem.get("id"): elem for elem in reversed(list(root.iter())) if elem.get("id")}


def _known_size(root):
    """Whether the file says how large its canvas is. If not, that depends on where it is shown."""
    return _view_box(root) is not None or all(_length(root.get(name) or "") and "%" not in root.get(name) for name in ("width", "height"))


_IDENTITY = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
_URL = re.compile(r"""url\(\s*['"]?#([^'")\s]+)['"]?\s*\)""", re.I)
_LIVELY = re.compile(r"<(?:\w+:)?(?:animate|set|script)|@keyframes|\son[a-z]+\s*=", re.I)
_REACTS = re.compile(r":(?:hover|focus|active|target)")
_UNKNOWN_SIZE = re.compile(r"[a-z-]+\(|\d(?:ex|ch|ic|lh|rlh|cap|[sld]?v(?:w|h|i|b|min|max))$")


def _plain_css(root):
    """Whether _style_rules reads all of the CSS. If not, a rule it skips may show what another one hides."""
    copies = any(elem.tag.split("}")[-1] == "use" for elem in root.iter())
    for elem in filter(_is_style, root.iter()):
        if elem.get("media", "all") != "all" or elem.get("type", "text/css") != "text/css" or elem.tag[:-5] != root.tag[:-3]:
            return False
        css = _uncomment(elem.text or "").replace("<!--", "").replace("-->", "")
        css = re.sub(r"@[\w-]*keyframes[^{}@]*\{(?:[^{}]*\{[^{}]*\})*[^{}]*\}|@font-face[^{}@]*\{[^{}]*\}|@(?:charset|namespace)[^;{}@]*;", "", css)
        for rule in css.split("}"):
            for selector in rule.partition("{")[0].split(","):
                parts = selector.replace(">", " > ").split()
                # In a copy that <use> makes, the parents that a selector asks for are other ones.
                if len(parts) > 1 and copies or not all(re.fullmatch(r"(?:\*|[A-Za-z][\w-]*)?(?:[.#][A-Za-z_][\w-]*)*|>", part) for part in parts):
                    return False
    return True


def _still(root, svg_text):
    """Whether what is hidden or clipped now stays that way, and every url(#id) means one thing."""
    ids = [elem.get("id") for elem in root.iter() if elem.get("id")]
    return _plain_css(root) and not _LIVELY.search(svg_text) and len(ids) == len(set(ids))


class _BadCss(Exception):
    """Browsers skip this declaration, so what stands underneath it counts."""


def _gone(opacity):
    return bool(re.fullmatch(rf"{_NUM_RE.pattern}%?", opacity)) and float(opacity.rstrip("%")) <= 0


def _clear(paint, opacity="1"):
    """Whether a fill or stroke leaves nothing to see."""
    alpha = re.fullmatch(r"#[0-9a-f]{3}([0-9a-f])|#[0-9a-f]{6}([0-9a-f]{2})|(?:rgb|hsl)a?\((?:[^,]*,){3}([^,]*)\)"
                         r"|(?:rgb|hsl)a?\([^/]*/([^/]*)\)", paint)
    return paint in ("none", "transparent") or _gone(opacity) or bool(alpha) and _gone("".join(filter(None, alpha.groups())).strip())


_DROP_SHADOW = re.compile(r"\bdrop-shadow\(((?:[^()]|\([^()]*\))*)\)", re.I)


def _shadow_offsets(value, em):
    """Read the offsets and blur of CSS shadows. An unknown filter chain needs the original viewport."""
    if not re.search(r"\bdrop-shadow\(", value, re.I):
        return ()
    if re.search(r"\b(?:blur|drop-shadow)\(", _DROP_SHADOW.sub("", value), re.I):
        return None
    shadows = []
    for shadow in _DROP_SHADOW.finditer(value):
        if re.search(r"\b(?:var|env|calc|min|max|clamp)\(", shadow[1], re.I):
            return None
        parts = re.findall(r"[\w-]+\([^()]*\)|[^\s()]+", shadow[1].lower())
        offsets = [_length(part, em) for part in parts]
        dimensions = [offset for offset in offsets if offset is not None]
        if not 2 <= len(dimensions) <= 3 or len(parts) - len(dimensions) > 1 or not all(map(math.isfinite, dimensions)):
            return None
        dx, dy, blur = (dimensions + [0])[:3]
        if blur < 0:
            return None
        shadows.append((dx, dy, blur))
    return shadows


def _angle(text):
    found = re.fullmatch(rf"({_NUM_RE.pattern})(deg|rad|grad|turn)?", text)
    if not found or not found[2] and float(found[1]) or not math.isfinite(float(found[1])):
        raise _BadCss
    return float(found[1]) * {None: 1.0, "deg": math.pi / 180, "rad": 1.0, "grad": math.pi / 200, "turn": math.tau}[found[2]]


def _css_transform(value, canvas, em):
    """A CSS transform as one matrix, or None if browsers would skip it."""
    try:
        return _css_matrix(value, canvas, em)
    except _BadCss:
        return None


def _css_matrix(value, canvas, em):
    if re.search(r"\b(?:var|calc|min|max|clamp|env|perspective|matrix3d|rotatex|rotatey|rotate3d)\(", value):
        raise ValueError(f"this SVG has a transform that cannot be measured here: {value[:80]}. Write it as 2D functions in px and deg")

    def size(text, full):
        length = _length(text, em, full)
        if length is None or length and _NUM_RE.fullmatch(text):
            raise _BadCss
        return length

    def number(text):
        if not re.fullmatch(rf"{_NUM_RE.pattern}%?", text):
            raise _BadCss
        return _length(text, full=1)

    total = _IDENTITY
    if value in ("none", "initial", "unset", "revert", "revert-layer"):
        return total
    if not re.fullmatch(r"(?:[a-z0-9]+\([^()]*\)\s*)+", value):
        raise _BadCss
    for name, listed in re.findall(r"([a-z0-9]+)\(([^()]*)\)", value):
        args = [arg.strip() for arg in listed.split(",")]
        if name == "matrix" and len(args) == 6:
            m = tuple(map(number, args))
        elif name == "translate" and len(args) <= 2 or name == "translate3d" and len(args) == 3:
            m = (1.0, 0.0, 0.0, 1.0, size(args[0], canvas[0]), size(args[1], canvas[1]) if len(args) > 1 else 0.0)
        elif name in ("translatex", "translatey", "translatez") and len(args) == 1:
            m = (1.0, 0.0, 0.0, 1.0, *(size(args[0], full) if name[-1] == axis else 0.0 for axis, full in zip("xy", canvas)))
        elif name == "scale" and len(args) <= 2 or name == "scale3d" and len(args) == 3:
            m = (number(args[0]), 0.0, 0.0, number(args[1] if len(args) > 1 else args[0]), 0.0, 0.0)
        elif name in ("scalex", "scaley", "scalez") and len(args) == 1:
            x, y = (number(args[0]) if name[-1] == axis else 1.0 for axis in "xy")
            m = (x, 0.0, 0.0, y, 0.0, 0.0)
        elif name in ("rotate", "rotatez") and len(args) == 1:
            cos, sin = math.cos(_angle(args[0])), math.sin(_angle(args[0]))
            m = (cos, sin, -sin, cos, 0.0, 0.0)
        elif name in ("skewx", "skewy") and len(args) == 1 or name == "skew" and len(args) <= 2:
            across = 0.0 if name == "skewy" else math.tan(_angle(args[0]))
            down = math.tan(_angle(args[-1])) if name == "skewy" or len(args) == 2 else 0.0
            m = (1.0, down, across, 1.0, 0.0, 0.0)
        else:
            raise _BadCss
        total = _compose(total, m)
    return total


def _origin(value, box, em, attribute):
    """The point a transform turns and scales around, inside a reference box (x, y, width, height)."""
    if "(" in value:
        raise ValueError(f"this SVG has a transform-origin that cannot be measured here: {value[:80]}. Write it in px")
    words = value.split()[:2] or ["0", "0"]
    if len(words) == 2 and (words[0] in ("top", "bottom") or words[1] in ("left", "right")):
        words.reverse()  # only words can stand in this order, a length cannot
        if not {*words} <= {"left", "right", "top", "bottom", "center"}:
            return box[:2]
    if len(words) == 1:
        words = ["center", *words] if words[0] in ("top", "bottom") else [*words, "center"]
    point = []
    for word, start, full in zip(words, box, box[2:]):
        length = {"left": 0.0, "top": 0.0, "center": full / 2, "right": full, "bottom": full}.get(word, _length(word, em, full))
        if length is None or length and not attribute and _NUM_RE.fullmatch(word):
            return box[:2]  # browsers skip what they cannot read, and CSS lengths need a unit
        point.append(start + length)
    return point


def _clip(box, other):
    """The part two boxes share. None stands for no limit."""
    if box is None or other is None:
        return other if box is None else box
    return [max(box[0], other[0]), max(box[1], other[1]), min(box[2], other[2]), min(box[3], other[3])]


def _region(pts, matrix):
    box = _empty_box()
    _cover(box, pts, matrix)
    return box


def _full(name, canvas):
    """What 100% stands for: the width, the height, or something between them for a radius."""
    return math.hypot(*canvas) / math.sqrt(2) if name == "r" else canvas[name in ("y", "height", "cy", "ry", "fy", "y1", "y2")]


_SHARES = {  # what counts in units of the canvas, and what it is by default
    "linearGradient": ("gradientUnits", {"x1": "0%", "y1": "0%", "x2": "100%", "y2": "0%"}),
    "radialGradient": ("gradientUnits", {"cx": "50%", "cy": "50%", "r": "50%", "fx": "", "fy": ""}),
    "pattern": ("patternUnits", {"x": "", "y": "", "width": "", "height": ""}),
    "mask": ("maskUnits", {"x": "-10%", "y": "-10%", "width": "120%", "height": "120%"})}


def _pin_shares(root, ids, fixed):
    """Write down the percentages in gradients, patterns, masks and filters, and in what they draw. They would follow the cropped canvas."""
    todo, canvas = [(root, False)], _canvas(root)

    def pin(elem, name, value):
        size = _length(value or "", full=_full(name, canvas))
        if size is not None and value.strip().endswith("%"):
            fixed.setdefault(elem, {}).setdefault(name, f"{size:.12g}")

    while todo:
        elem, inside = todo.pop()
        tag = elem.tag.split("}")[-1]
        content = {"mask": "maskContentUnits", "pattern": "patternContentUnits", "clipPath": "clipPathUnits", "filter": "primitiveUnits"}.get(tag, "")
        if elem.get(content) != "objectBoundingBox" and not (tag == "pattern" and elem.get("viewBox")):
            # Shapes that are drawn themselves are written down while they are measured, where their view is known.
            todo.extend((child, inside or bool(content)) for child in elem if child.tag.split("}")[-1] not in ("svg", "symbol", "marker"))
        if tag in _SHARES:
            units, defaults = _SHARES[tag]
            chain = [elem]  # what a gradient or pattern does not say, the one it links to says
            while tag != "mask" and len(chain) < 99:
                link = (chain[-1].get("href") or chain[-1].get("{http://www.w3.org/1999/xlink}href") or "").strip()
                if ids.get(link[1:]) is None or ids[link[1:]] in chain:
                    break
                chain.append(ids[link[1:]])
            if next((item.get(units) for item in chain if item.get(units)), "") == "userSpaceOnUse":
                for name, default in defaults.items():
                    pin(elem, name, next((item.get(name) for item in chain if item.get(name)), default))
        elif inside and (tag.lower() in _CROP_SHAPES or tag in ("image", "use", "foreignObject") or tag.startswith("fe")):
            for name in _SIZES.intersection(elem.keys()):
                pin(elem, name, elem.get(name))
def _walk(root, media, fixed, hide, freeze):
    """Shapes and filter regions in drawing order, including each instance drawn through <use>, and the box each is clipped to.

    With `hide`, what cannot be seen is left out, and with `freeze`, transforms are written down too. A view is the size that
    percentages refer to, and where to write them down.
    """
    clips, measured, em_of_root = {}, {}, _STYLE["font-size"]
    ids, uses = _ids(root), itertools.count(1)
    rules, parents = _style_rules(root, media), {child: parent for parent in root.iter() for child in parent}
    own = functools.cache(lambda elem: _own_style(elem, rules, parents))

    @functools.cache
    def filters(value):
        refs = re.findall(r"""url\(\s*['"]?#([^'")\s]+)['"]?\s*\)""", value, re.I)
        return [ids[key] for key in refs if key in ids and ids[key].tag.split("}")[-1].lower() == "filter"]

    @functools.cache
    def context(elem):  # marker contents inherit other styles, but overflow is not inherited
        parent = context(parents[elem]) if elem in parents else {**_STYLE, "overflow": "visible"}
        declared = own(elem)
        style = dict(_inherit(parent, declared))
        value = declared.get("overflow")
        if value == "inherit":
            style["overflow"] = parent["overflow"]
        elif value in ("initial", "unset"):
            style["overflow"] = "visible"
        elif value in ("revert", "revert-layer") or value is None:
            style["overflow"] = "hidden" if elem.tag.split("}")[-1].lower() == "marker" else "visible"
        else:
            style["overflow"] = value
        return style

    def reader(elem, style, view):
        """Reads the sizes of an element, and writes down the ones that would follow the cropped canvas."""
        found, (canvas, pins), tag = own(elem), view, elem.tag.split("}")[-1]

        def get(name, default=0.0):
            # Browsers do not take these from CSS.
            raw = (elem if tag in ("svg", "symbol", "mask") or tag == "use" and name in ("width", "height") else found).get(name) or ""
            if name == "d":
                css = re.fullmatch(r"""path\(\s*(["'])(.*)\1\s*\)""", raw, re.DOTALL)
                return css[2] if css else "" if raw == "none" else elem.get("d", "")
            if _UNKNOWN_SIZE.search(raw):
                raise ValueError(f"this SVG has a size that cannot be measured here: {name} is {raw[:80]}. Write it in px")
            value = _length(raw, em_of_root if raw.endswith("rem") else style["font-size"], _full(name, canvas))
            if value is None:
                return default
            attribute = (elem.get(name) or "").strip().lower() == raw.strip().lower()
            if raw.strip().endswith("%"):
                pins.setdefault(elem, {})[name if attribute else ("css", name)] = f"{value:.12g}{'' if attribute else 'px'}"
            return value

        return get

    def extent(elem, matrix, style, drawing, view, box, use=None):
        """Cover the geometry of an element, seen or not, which is what transform-box: fill-box refers to."""
        style, get, tag = _inherit(style, own(elem)), reader(elem, style, view), elem.tag.split("}")[-1].lower()
        if tag == "text" and "".join(elem.itertext()).strip():
            raise ValueError("this SVG moves text relative to its own size, which depends on the font. "
                             "Use transform-box: view-box and a transform-origin in px")
        pts, outline = _shape_points(elem, get)
        if tag == "path":  # exactly the curve, without its control points
            axes = (matrix[0], matrix[2]), (matrix[1], matrix[3])
            pts = [(x, y) for pieces, _ in _path_points(outline)[1] for points, sweep in pieces for x, y, _, _ in _trace(points, sweep, axes)]
        _cover(box, pts, matrix)
        link = (elem.get("href") or elem.get("{http://www.w3.org/1999/xlink}href") or "").strip() if tag == "use" else ""
        target = ids.get(link[1:]) if link not in drawing else None
        if tag == "symbol" or tag == "svg" and elem is not root:
            start, fit, view, _ = viewport(elem, use, style, view)
            matrix = _compose(matrix, _compose(start, fit))
        for child in _shown_children(elem) if target is None else [target]:
            name = child.tag.split("}")[-1].lower()
            if own(child).get("display") == "none" or name in _NON_RENDERED and target is None:
                continue
            there = _compose(matrix, placed(child, style, _inherit(style, own(child)), drawing | {link}, view))
            if name == "use":
                x, y = map(reader(child, style, view), ("x", "y"))
                there = _compose(there, (1.0, 0.0, 0.0, 1.0, x, y))
            extent(child, there, style, drawing | {link}, view, box, None if target is None else elem)

    def placed(elem, before, style, drawing, view):
        """The matrix of an element's own transform, from CSS or else its attribute."""
        found, (canvas, pins), em = own(elem), view, style["font-size"]
        moves = []
        for name in ("translate", "rotate", "scale"):
            args = found.get(name, "none").split()
            if args[0] == "z" and len(args) == 2:
                args = args[1:]
            if args[0] != "none":
                moves.append(f"{name}({','.join(args[:1] if name == 'rotate' and len(args) == 1 else args[:2])})")
        origin, kind = found.get("transform-origin", ""), found.get("transform-box", "view-box")
        origin = "center" if origin in ("initial", "unset") else origin
        attribute = (elem.get("transform-origin") or "").strip().lower() == origin
        if origin and kind == "view-box" and not freeze and (len(origin.split()) < 2 or re.search("%|center|right|bottom", origin)):
            x, y = _origin(origin, [0.0, 0.0, *canvas], em, attribute)  # for the transforms that an animation sets
            pins.setdefault(elem, {})[("css", "transform-origin")] = f"{x:.12g}px {y:.12g}px"
        if not moves and "transform" not in found and not (elem.get("transform") and (origin or kind != "view-box")):
            return _transform(elem.get("transform"))
        box, shares = [0.0, 0.0, *canvas], " ".join([*moves, found.get("transform", "")])
        if kind != "view-box" and ("transform" in found or not elem.get("transform")) and re.fullmatch(r"(?:(?:translate[xyz3d]*\([^%()]*\)|none)\s*)*", shares):
            kind = "view-box"  # a move by a plain length does not need the box
        if kind in ("fill-box", "content-box"):
            key = elem, *canvas, before["font-size"]
            if key not in measured:  # once each, because nested ones would double the work at every level
                box = _empty_box()
                extent(elem, _IDENTITY, before, drawing, (canvas, {}), box)
                measured[key] = [box[0], box[1], box[2] - box[0], box[3] - box[1]] if box[0] <= box[2] else [0.0] * 4
            box = measured[key]
        elif kind != "view-box":
            raise ValueError(f"this SVG uses transform-box: {kind}, which cannot be measured here. Use fill-box or view-box")
        matrix = _IDENTITY
        for move in moves:
            matrix = _compose(matrix, _css_transform(move, box[2:], em) or _IDENTITY)
        css = _css_transform(found["transform"], box[2:], em) if "transform" in found else None
        matrix = _compose(matrix, css or _transform(elem.get("transform")))
        turned = matrix[:4] != _IDENTITY[:4]
        if turned:
            x, y = _origin(origin, box, em, attribute)
            matrix = _compose(_compose((1.0, 0.0, 0.0, 1.0, x, y), matrix), (1.0, 0.0, 0.0, 1.0, -x, -y))
        # A share of the canvas would follow the crop. An origin of one word has the middle for the other.
        relative = turned and origin and (len(origin.split()) < 2 or re.search("%|center|right|bottom", origin))
        if freeze and kind == "view-box" and (relative or "%" in shares and (css or moves)):
            pins.setdefault(elem, {}).update({
                ("css", "transform"): f"matrix({','.join(f'{n:.12g}' for n in matrix)})", ("css", "transform-origin"): "0 0",
                **{("css", name): "none" for name in ("translate", "rotate", "scale") if name in found}})
        return matrix

    def home(elem):
        """The view where an element is defined, which its percentages refer to wherever it is used."""
        while elem in parents and elem.tag.split("}")[-1] != "svg":
            elem = parents[elem]
        return (_canvas(elem), fixed if elem is root and _known_size(root) else {})

    def clip_box(target, drawing):
        """The box around a <clipPath> in its own coordinates, or None when it takes a font or the clipped shape itself to tell."""
        name = f"#{target.get('id')}"
        if target.get("clipPathUnits") == "objectBoundingBox" or own(target).get("display") == "none" or name in drawing:
            return None
        drawing, box, view, around = drawing | {name}, _empty_box(), home(target), _inherit(_STYLE, own(target))
        start = placed(target, _STYLE, around, drawing, view)
        for child in target:
            style = _inherit(around, own(child))
            if own(child).get("display") == "none" or style["visibility"] in ("hidden", "collapse"):
                continue
            matrix = _compose(start, placed(child, around, style, drawing, view))
            if child.tag.split("}")[-1] == "use":
                x, y = map(reader(child, style, view), ("x", "y"))
                link = (child.get("href") or child.get("{http://www.w3.org/1999/xlink}href") or "").strip()
                matrix, child = _compose(matrix, (1.0, 0.0, 0.0, 1.0, x, y)), ids.get(link[1:])
                if child is None:
                    continue
                matrix = _compose(matrix, placed(child, style, style, drawing, view))
            tag = child.tag.split("}")[-1].lower()
            if tag in _CROP_SHAPES:
                _cover(box, _shape_points(child, reader(child, style, view))[0], matrix)
            elif tag not in ("title", "desc", "metadata", "style"):
                return None
        return _clip(box, limits(target, start, drawing))

    def limits(elem, matrix, drawing):
        """The box that the clip path and the mask of an element leave of it, or None."""
        limit = None
        for name in ("clip-path", "mask"):
            found = _URL.fullmatch(own(elem).get(name, ""))
            target = ids.get(found[1]) if found else None
            kind = target.tag.split("}")[-1] if target is not None else ""
            if (name, kind) == ("clip-path", "clipPath"):
                if target not in clips or len(drawing) > 1:
                    clips[target] = clip_box(target, drawing)
                box = clips[target]
            elif (name, kind) == ("mask", "mask") and target.get("maskUnits") == "userSpaceOnUse":
                view = home(target)
                get, (width, height) = reader(target, _STYLE, view), view[0]
                x, y = get("x", width * -0.1), get("y", height * -0.1)
                box = [x, y, x + get("width", width * 1.2), y + get("height", height * 1.2)]
            else:
                continue
            if box is not None:
                limit = _clip(limit, _region(_box(*box), matrix) if box[0] <= box[2] and box[1] <= box[3] else _empty_box())
        return limit

    def viewport(elem, use, style, view):
        """Where a nested <svg> or a <symbol> starts, the matrix and view of its contents, and its size."""
        size, owners = [], [owner for owner in (use, elem) if owner is not None]
        for name, full in zip(("width", "height"), view[0]):
            value = next((value for owner in owners if (value := reader(owner, style, view)(name, None)) is not None), None)
            if value is None:  # all of the canvas, which the crop changes: write down today's size
                value = full
                view[1].setdefault(owners[0], {})[name] = f"{full:.12g}"
            size.append(value)
        get, box = reader(elem, style, view), _view_box(elem)
        start = (1.0, 0.0, 0.0, 1.0, get("x"), get("y")) if elem.tag.split("}")[-1] == "svg" else _IDENTITY
        return start, _fit(box, elem.get("preserveAspectRatio"), *size) if box else _IDENTITY, (box[2:] if box else size, {}), size

    def markers(outline, matrix, style, drawing, clip):
        refs = {}
        for role in ("start", "mid", "end"):
            found = re.fullmatch(r"""url\(\s*['"]?#([^'")\s]+)['"]?\s*\)""", style[f"marker-{role}"])
            marker = ids.get(found[1]) if found else None
            if marker is not None and marker.tag.split("}")[-1] == "marker" and f"#{found[1]}" not in drawing:
                refs[role] = marker, drawing | {f"#{found[1]}"}
        for role, x, y, angle in _vertices(outline) if refs else ():
            if role not in refs:
                continue
            marker, inside = refs[role]
            placed = _marker_matrix(marker, role, x, y, angle, style["stroke-width"], style["font-size"])
            if not placed:
                continue
            if next(uses) > _MAX_USES:
                raise ValueError(f"this SVG repeats its artwork through markers and <use> more than {_MAX_USES} times, too many to measure")
            to_vertex, content, width, height = placed
            if context(marker)["overflow"] in ("visible", "auto"):  # nothing is clipped: measure what is drawn
                for child in marker:
                    yield from walk(child, _compose(matrix, _compose(to_vertex, content)), context(marker), inside, (),
                                    ((width, height), {}), clip)
            else:  # clipped to the marker's viewport, which is never smaller than the paint
                yield _box(0, 0, width, height), "", _compose(matrix, to_vertex), _STYLE, clip

    def walk(elem, matrix, style, drawing, active, view, clip=None, shown=True, use=None):
        tag, found = elem.tag.split("}")[-1].lower(), own(elem)
        if tag in _NON_RENDERED and not (tag == "symbol" and use is not None):
            return
        if hide and elem is not root and found.get("display") == "none":
            return
        before, style = style, _inherit(style, found)
        local = _IDENTITY if elem is root else placed(elem, before, style, drawing, view)
        drawing = drawing | {f"#{elem.get('id')}"}
        get = reader(elem, style, view)
        if tag == "use":
            local = _compose(local, (1.0, 0.0, 0.0, 1.0, get("x"), get("y")))
        # Renderers disagree on where a clip path or mask of these goes, so they stay unclipped.
        cut = tag in ("svg", "symbol") and ("clip-path" in found or "mask" in found)
        if hide and elem is not root:
            shown = shown and not _gone(found.get("opacity", "1"))
            clip = clip if cut else _clip(clip, limits(elem, _compose(matrix, local), frozenset()))
        room = clip  # of a filter, which paints on top of what the viewport clips
        if tag == "symbol" or tag == "svg" and elem is not root:
            start, fit, inside, size = viewport(elem, use, style, view)
            local = _compose(local, start)
            if hide and not cut and found.get("overflow", "hidden") not in ("visible", "auto"):
                clip = _clip(clip, _region(_box(0, 0, *size), _compose(matrix, local)))
            local, view = _compose(local, fit), inside
        matrix = _compose(matrix, local)

        # A filter measures the geometry in its own coordinates, before its rotation or scale.
        # Keep an independent box for every instance, even when two uses share the same XML.
        active = [(box, _compose(relative, local)) for box, relative in active]
        regions = [(flt, _empty_box()) for flt in filters(style["filter"])]
        active.extend((box, _IDENTITY) for _, box in regions)
        pts, outline = _shape_points(elem, get)
        if tag == "text":
            pts = _text_points(elem, style, own, parents, ids, *view)
        for box, relative in active:
            _cover(box, pts, relative)
        seen = style["visibility"] not in ("hidden", "collapse")
        inked = (tag in ("image", "foreignobject") or tag != "line" and not _clear(style["fill"], style["fill-opacity"])
                 or not _clear(style["stroke"], style["stroke-opacity"]))
        if tag == "text":  # its parts can have settings of their own
            parts = [own(part) for part in elem.iter() if part is not elem]
            seen = seen or any("visibility" in part for part in parts)
            inked = inked or any("fill" in part or "stroke" in part for part in parts)
        def paint():
            if pts and (not hide or shown and seen and inked):
                yield pts, outline, matrix, style, clip
            if tag in _CROP_SHAPES and (not hide or shown and seen):
                yield from markers(outline, matrix, style, drawing, clip)

            for child in _shown_children(elem) if tag != "foreignobject" else ():
                yield from walk(child, matrix, style, drawing, active, view, clip, shown)
            if tag == "use":
                link = (elem.get("href") or elem.get("{http://www.w3.org/1999/xlink}href") or "").strip()
                target = ids.get(link[1:]) if link.startswith("#") else None
                if target is not None and link not in drawing:
                    if next(uses) > _MAX_USES:  # <use> inside <use> can double at every level
                        raise ValueError(f"this SVG repeats its artwork through <use> more than {_MAX_USES} times, too many to measure")
                    yield from walk(target, matrix, style, drawing, active, view, clip, shown, elem)
            for flt, box in regions:
                if box[0] <= box[2] and (shown or not hide):
                    yield _filter_region(flt, ids, box, *view), "", matrix, style, room

        shadows = _shadow_offsets(style["filter"], style["font-size"]) if shown or not hide else ()
        if not shadows:
            yield from paint()
            if shadows is None:
                x, y, w, h = _view_box(root) or (0, 0, *_canvas(root))
                yield _box(x, y, x + w, y + h), "", _IDENTITY, _STYLE, None
            return

        bounds = _empty_box()
        for marks, path, position, ink, clipped in paint():
            yield marks, path, position, ink, clipped
            # The filter can move a piece of paint back inside the output clip.
            _cover(bounds, marks, position)
            if path and not _clear(ink["stroke"], ink["stroke-opacity"]) and ink["stroke-width"]:
                _cover(bounds, _stroke_points(_path_points(path)[1], position, ink, bounds), position)
                if ink["vector-effect"] == "non-scaling-stroke":
                    edge = ink["stroke-width"] * ink["stroke-miterlimit"] / 2
                    x0, y0, x1, y1 = _region(marks, position)
                    _cover(bounds, _box(x0 - edge, y0 - edge, x1 + edge, y1 + edge), _IDENTITY)
        if bounds[0] <= bounds[2]:
            a, b, c, d, _, _ = matrix
            for dx, dy, blur in shadows:
                x, y = a * dx + c * dy, b * dx + d * dy
                bx, by = 4 * blur * math.hypot(a, c), 4 * blur * math.hypot(b, d)
                x0, y0, x1, y1 = bounds
                shadow = (x0 + x - bx, y0 + y - by, x1 + x + bx, y1 + y + by)
                yield _box(*shadow), "", _IDENTITY, _STYLE, room
                _cover(bounds, _box(*shadow), _IDENTITY)

    em_of_root = _inherit(_STYLE, own(root))["font-size"]
    return walk(root, _IDENTITY, _STYLE, frozenset(), (), (_canvas(root), fixed if _known_size(root) else {}))


def _trace(points, sweep, axes):
    """(x, y, direction x, direction y) along a piece of outline: its ends, wherever it turns back in x or y, and steps between."""
    if not sweep and max(math.dist(points[0], p) for p in points) < 1e-9:  # no length, or what rounding leaves of none
        return []
    if len(points) == 2:
        (x0, y0), (x1, y1) = points
        size = math.dist(*points)
        return [(x, y, (x1 - x0) / size, (y1 - y0) / size) for x, y in points]
    stops = [n / 32 for n in range(33)]
    if sweep:
        (centre, across, down), (start, span) = points, sweep

        def at(t):
            cos, sin = math.cos(start + span * t), math.sin(start + span * t)
            return [(c + a * cos + d * sin, span * (d * cos - a * sin)) for c, a, d in zip(centre, across, down)]

        for g, h in axes:
            turn = math.atan2(g * down[0] + h * down[1], g * across[0] + h * across[1]) - start
            stops += [(turn + n * math.pi) / span for n in range(-4, 5)]
    else:
        if len(points) == 3:  # the same curve with two control points
            a, b, c = points
            points = [a, *([(p + 2 * q) / 3 for p, q in zip(end, b)] for end in (a, c)), c]
        cubic = [(a, 3 * (b - a), 3 * (a - 2 * b + c), d - a + 3 * (b - c)) for a, b, c, d in zip(*points)]

        def at(t):
            return [(((k3 * t + k2) * t + k1) * t + k0, (3 * k3 * t + 2 * k2) * t + k1) for k0, k1, k2, k3 in cubic]

        for g, h in axes:
            k1, k2, k3 = (g * x + h * y for x, y in zip(cubic[0][1:], cubic[1][1:]))
            if k2 * k2 >= 3 * k3 * k1:
                q = -k2 - math.copysign(math.sqrt(k2 * k2 - 3 * k3 * k1), k2)
                stops += [over / under for over, under in ((q, 3 * k3), (k1, q)) if under]
    traced = []
    for t in sorted(t for t in stops if 0 <= t <= 1):
        (x, dx), (y, dy) = at(t)
        sides = [(dx, dy)]
        if math.hypot(dx, dy) < 1e-9:  # it stops here to turn round, or starts on its own control point: look just beside
            sides = [[slope for _, slope in at(near)] for near in (t - 1e-6, t + 1e-6) if 0 <= near <= 1]
        for dx, dy in sides:
            size = math.hypot(dx, dy)
            if size:
                traced.append((x, y, dx / size, dy / size))
    return traced


def _stroke_points(outline, matrix, style, covered):
    """Points around everything the stroke paints beyond the covered area, before the matrix: exact, or slightly outside it where
    a comment says so."""
    half, join, cap = style["stroke-width"] / 2, style["stroke-linejoin"], style["stroke-linecap"]
    limit, dashed = style["stroke-miterlimit"], style["stroke-dasharray"] != "none" and cap != "butt"
    axes = (matrix[0], matrix[2]), (matrix[1], matrix[3])
    margin = half * (limit + 1)  # no join or cap reaches further
    # The points of a round pen that end up furthest left, right, up and down
    rim = [(sign * g / size, sign * h / size) for g, h in axes if (size := math.hypot(g, h)) for sign in (1, -1)]
    pts = []

    def put(x, y, offsets, reach=1.0):
        pts.extend((x + dx * reach * half, y + dy * reach * half) for dx, dy in offsets)

    def turn(x, y, ax, ay, bx, by):
        """The round corner between arriving in direction a and leaving in direction b."""
        put(x, y, [(dx, dy) for dx, dy in rim if dx * ax + dy * ay >= 0 >= dx * bx + dy * by])

    def inside(points, sweep):
        for (g, h), shift, low, high in zip(axes, matrix[4:], covered[:2], covered[2:]):
            at, reach = [g * x + h * y for x, y in points], margin * math.hypot(g, h)
            if sweep:  # centre and radii
                at = [at[0] - abs(at[1]) - abs(at[2]), at[0] + abs(at[1]) + abs(at[2])]
            if min(at) + shift - reach < low or max(at) + shift + reach > high:
                return False
        return True

    for pieces, closed in outline:
        runs = []
        for points, sweep in pieces:
            if inside(points, sweep):  # neither the piece nor its corners need measuring, which spares large drawings minutes
                runs.append(None)
                continue
            run = _trace(points, sweep, axes)
            if run:
                runs.append(run)
            for (x0, y0, ax, ay), (x1, y1, bx, by) in zip(run, run[1:]):
                a, b = [(-ay, ax), (ay, -ax)], [(-by, bx), (by, -bx)]
                put(x0, y0, a)
                put(x1, y1, b)
                bend, step = abs(math.atan2(ax * by - ay * bx, ax * bx + ay * by)), math.dist((x0, y0), (x1, y1))
                if bend * half * 2 > step:  # bends tighter than the pen, so an edge can swing out between these two
                    # Slightly outside it. On the tightest Bezier bends renderers, Chrome too, paint up to 4% too wide
                    loose = 1.04 if bend * half > step * 4 and not sweep else 1.0
                    put(x0, y0, a + b, loose)
                    put(x1, y1, a + b, loose)
                    if bend > 1.5:
                        put(x0, y0, rim, loose)
                if dashed:  # a dash can end anywhere, so there is a cap everywhere
                    square = [(u * ax - v * ay, u * ay + v * ax) for u, v in _box(-1, -1, 1, 1)]
                    for x, y in (x0, y0), (x1, y1):
                        if cap == "round" or len(points) > 2:  # square caps on a curve point anywhere: a circle around them
                            put(x, y, rim, 1 if cap == "round" else math.sqrt(2))
                        else:
                            put(x, y, square)
        if pieces and not runs and cap != "butt":  # a dot: it has no length, but its caps show
            put(*pieces[0][0][0], rim if cap == "round" else _box(-1, -1, 1, 1))
        for run, following in zip(runs, runs[1:] + runs[:1] if closed else runs[1:]):
            if not run or not following:
                continue
            (x, y, ax, ay), (_, _, bx, by) = run[-1], following[0]
            if join == "round":
                turn(x, y, ax, ay, bx, by)
            elif join != "bevel":
                dot, side = ax * bx + ay * by, -1 if ax * by - ay * bx > 0 else 1
                cos, sin = math.sqrt(max(0.0, 1 + dot) / 2), math.sqrt(max(0.0, 1 - dot) / 2)  # of half the turn
                # How far both edges run on past the corner. 1 / cos is the miter length that the limit applies to
                past = sin / cos if limit * cos >= 1 else (limit - cos) / sin if join == "miter-clip" else 0.0
                put(x, y, [(past * ax - side * ay, past * ay + side * ax), (-past * bx - side * by, -past * by + side * bx)])
        if runs and not closed:
            for run, end, way in (runs[0], 0, -1), (runs[-1], -1, 1):
                if not run:
                    continue
                x, y, dx, dy = run[end]
                dx, dy = way * dx, way * dy
                if cap == "round":
                    turn(x, y, dx, dy, -dx, -dy)
                elif cap == "square":
                    put(x, y, [(dx - dy, dy + dx), (dx + dy, dy - dx)])
    return pts


def _box(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x0, y1), (x1, y1)]


def _shape_points(elem, get=None):
    """Points around a shape, and its outline as path data if it can have a stroke. `get` reads its sizes."""
    get = get or (lambda name, default=0.0: elem.get("d", "") if name == "d" else _length(elem.get(name) or "") or default)
    tag = elem.tag.split("}")[-1].lower()
    if tag in ("rect", "image", "foreignobject"):
        x, y, w, h = map(get, ("x", "y", "width", "height"))
        if w > 0 and h > 0:
            rx, ry = get("rx", None), get("ry", None)
            rx, ry = max(0.0, (ry if rx is None else rx) or 0.0), max(0.0, (rx if ry is None else ry) or 0.0)
            rx, ry = min(rx, w / 2), min(ry, h / 2)
            corner = f"A{rx} {ry} 0 0 1 "
            return _box(x, y, x + w, y + h), "" if tag != "rect" else (
                f"M{x + rx} {y}H{x + w - rx}{corner}{x + w} {y + ry}V{y + h - ry}{corner}{x + w - rx} {y + h}"
                f"H{x + rx}{corner}{x} {y + h - ry}V{y + ry}{corner}{x + rx} {y}z")
    elif tag in ("circle", "ellipse"):
        cx, cy = get("cx"), get("cy")
        rx, ry = (get(name, None) for name in (("r", "r") if tag == "circle" else ("rx", "ry")))
        rx, ry = (ry if rx is None else rx) or 0.0, (rx if ry is None else ry) or 0.0
        if rx > 0 and ry > 0:
            return (_box(cx - rx, cy - ry, cx + rx, cy + ry),
                    f"M{cx - rx} {cy}A{rx} {ry} 0 0 1 {cx + rx} {cy}A{rx} {ry} 0 0 1 {cx - rx} {cy}z")
    elif tag == "line":
        x1, y1, x2, y2 = map(get, ("x1", "y1", "x2", "y2"))
        return [(x1, y1), (x2, y2)], f"M{x1} {y1}L{x2} {y2}"
    elif tag in ("polygon", "polyline"):
        nums = [float(n) for n in _NUM_RE.findall(elem.get("points", ""))]
        pts = list(zip(nums[0::2], nums[1::2]))
        return pts, "M" + " ".join(f"{x} {y}" for x, y in pts) + ("z" if tag == "polygon" else "")
    elif tag == "path":
        return _path_points(get("d"))[0], get("d")
    return [], ""


# The font is up to the viewer, so these are the widest letters of some 30 common fonts, in em. Other plain letters: 0.95.
_WIDTHS = {char: width for width, chars in (
    (0.45, " !',.ijl"), (0.6, "()I[]fr\"z:;t"), (0.75, "-?sv|/FJL\\abcdegkopqxy$*0123456789EPSTZ_`hnu{}"), (1.3, "@MmW%"))
    for char in chars}
_ABOVE, _BELOW, _BESIDE = 1.1, 0.35, 0.2  # how far letters reach from where they are placed, accents and slanted ones included
# How far other baselines move them. Not every viewer follows these, so the crop also fits the usual baseline.
_BASELINES = {"hanging": (1.1, 1.1), "text-before-edge": (1.1, 1.4), "text-top": (1.1, 1.4), "middle": (1.1, 0.7),
              "central": (1.1, 0.8), "mathematical": (1.1, 0.9), "text-after-edge": (1.4, 0.35), "text-bottom": (1.4, 0.35),
              "ideographic": (1.4, 0.35)}


@functools.cache
def _letter_width(char):
    plain = unicodedata.normalize("NFD", char)[0]
    if unicodedata.category(char) in ("Mn", "Me", "Cf"):  # drawn on top of the letter before
        return 0.0
    if plain.isascii():
        return _WIDTHS.get(plain, 0.95)
    return 1.4 if unicodedata.category(char) == "So" else 1.1


def _text_letters(text, style, own, parents, ids, canvas, fixed):
    """Every visible letter of a <text> with its settings and position lists, and points around text that follows a path."""
    letters, pts = [], []

    def collect(elem, style, scopes, moved, keep):
        found, placed = own(elem), {}
        space = elem.get("{http://www.w3.org/XML/1998/namespace}space")
        keep = space == "preserve" if space else keep
        up, down = _BASELINES.get(style["dominant-baseline"], (_ABOVE, _BELOW))
        if elem is not text:  # neither of these is inherited
            other = _BASELINES.get(found.get("alignment-baseline"), (up, down))
            shift = found.get("baseline-shift", "0")
            shift = {"super": 0.6, "sub": -0.4}.get(shift, 0) * style["font-size"] or _length(
                shift, style["font-size"], style["font-size"] * 1.2) or 0.0
            up, down, moved = max(up, other[0]), max(down, other[1]), (min(moved[0], moved[0] + shift), max(moved[1], moved[1] + shift))
        for name, full in ("x", canvas[0]), ("y", canvas[1]), ("dx", canvas[0]), ("dy", canvas[1]), ("textLength", canvas[0]):
            values = re.split(r"[\s,]+", (elem.get(name) or "").strip())
            placed[name] = [size for value in values if (size := _length(value, style["font-size"], full)) is not None]
            if "%" in "".join(values):  # a share of the canvas, which the crop changes: write down today's place
                fixed.setdefault(elem, {})[name] = " ".join(f"{size:.12g}" for size in placed[name])
        scopes, first = [*scopes, (placed, len(letters))], len(letters)
        turned = any(_f(n) for scope in (elem, parents.get(elem)) if scope is not None for n in _NUM_RE.findall(scope.get("rotate") or ""))

        def add(run):
            preserve = keep or style["white-space"].startswith(("pre", "break"))
            for char in run or "":
                if char in " \t\r\n":
                    char = " "
                    if not preserve and (not letters or letters[-1]["char"] == " "):
                        continue
                at = {name: next((values[name][len(letters) - start] for values, start in reversed(scopes)
                                  if len(letters) - start < len(values[name])), None) for name in ("x", "y", "dx", "dy")}
                letters.append({**at, "char": char, "style": style, "turned": turned, "stretch": 1.0, "keep": preserve,
                                "up": up * style["font-size"] + moved[1], "down": down * style["font-size"] - moved[0]})

        add(elem.text)
        for child in elem:
            tag = child.tag.split("}")[-1].lower()
            inner = _inherit(style, own(child))
            if tag in ("tspan", "a", "tref", "altglyph"):
                collect(child, inner, scopes, moved, keep)
            elif tag == "textpath":
                link = child.get("href") or child.get("{http://www.w3.org/1999/xlink}href") or ""
                target = ids.get(link.strip()[1:])
                if target is not None:  # anywhere along the path, on either side
                    size = max(_inherit(style, own(e))["font-size"] for e in child.iter())
                    moves = sum(abs(_f(n)) for e in child.iter() for n in (e.get("dy") or "").split())
                    reach = size * 1.4 + _text_stroke(inner) + moves
                    line, matrix = _shape_points(target)[0], _transform(target.get("transform"))
                    a, b, c, d, e, f = matrix
                    pts.extend(corner for x, y in line for corner in _around(a * x + c * y + e, b * x + d * y + f, reach))
            add(child.tail)
        if placed["textLength"]:
            total = sum(_letter_width(item["char"]) * item["style"]["font-size"] for item in letters[first:])
            for item in letters[first:] if total else ():
                item["stretch"] = placed["textLength"][0] / total

    keep, above = False, text
    while above is not None and above.get("{http://www.w3.org/XML/1998/namespace}space") is None:
        above = parents.get(above)
    if above is not None:
        keep = above.get("{http://www.w3.org/XML/1998/namespace}space") == "preserve"
    collect(text, style, [], (0.0, 0.0), keep)
    while letters and letters[-1]["char"] == " " and not letters[-1]["keep"]:
        letters.pop()
    return letters, pts


def _around(x, y, reach):
    return _box(x - reach, y - reach, x + reach, y + reach)


def _text_stroke(style):
    """How far a stroke reaches beyond the letters, sharp corners included."""
    if style["stroke"] in ("none", "transparent"):
        return 0.0
    return style["stroke-width"] / 2 * (style["stroke-miterlimit"] if style["stroke-linejoin"].startswith("miter") else 1.0)


def _text_points(text, style, own, parents, ids, canvas, fixed):
    """Points around a <text>. Its size depends on the font of the viewer, so this is generous rather than exact."""
    letters, pts = _text_letters(text, style, own, parents, ids, canvas, fixed)
    vertical = style["writing-mode"].startswith(("tb", "vertical"))
    along, across = ("y", "x") if vertical else ("x", "y")
    # Urdu, Arabic or Hebrew letters alone do not move a text: it still starts at x and runs right, unless
    # its direction says otherwise.
    backwards = style["direction"] == "rtl" or any(item["style"]["direction"] == "rtl" for item in letters)

    def wide(item):
        return max(_letter_width(item["char"]), 1.1 if vertical else 0.0)

    # Where a letter ends up follows from the widths before it, so lay the text out in narrow, wide and typewriter letters.
    layouts = [lambda item: min(0.2, _letter_width(item["char"])), wide, lambda item: max(0.61, wide(item) if wide(item) > 1 else 0)]
    if any(item["stretch"] != 1 for item in letters):  # textLength, which some viewers ignore
        layouts.append(lambda item: _letter_width(item["char"]) * item["stretch"])
    for width, sign in itertools.product(layouts, (1, -1) if backwards else (1,)):
        place, line, chunk, began = 0.0, 0.0, [], 0.0

        def finish():
            anchor = chunk[0][-1]["style"]["text-anchor"] if chunk else "start"
            part = {"middle": 0.5, "end": 1.0}.get(anchor, 0.0)
            shift = shifted = part * (began - place)
            if chunk:  # where text steps back, SVG 2 viewers anchor its outer ends and older ones where the pen starts and stops
                ends = [end for start, _, size, _ in chunk for end in (start, start + size)][::sign]
                first, last = (min(ends), max(ends))[::sign]
                shifted = chunk[0][0] - first - part * (last - first)
                if abs(shifted - shift) < 1e-6:
                    shifted = shift
            rows = {}  # letters side by side share one box
            for shift, (start, base, size, item) in itertools.product({shift, shifted}, chunk):
                em, stroke = item["style"]["font-size"], _text_stroke(item["style"])
                left, right = sorted((start + shift, start + shift + size))
                side = _BESIDE * em + stroke
                box = None
                if item["turned"]:
                    box = _around(start + shift, base, math.hypot(max(size, em), max(item["up"], item["down"])) + side)
                else:
                    up, down = (em, em) if vertical else (item["up"], item["down"])
                    row = rows.setdefault((base - up - stroke, base + down + stroke), [math.inf, -math.inf])
                    row[:] = min(row[0], left - side), max(row[1], right + side)
                pts.extend((y, x) if vertical else (x, y) for x, y in box or ())
            for (top, bottom), (left, right) in rows.items():
                pts.extend((y, x) if vertical else (x, y) for x, y in _box(left, top, right, bottom))
            return place + part * (began - place)

        for item in letters:
            if item[along] is not None or item[across] is not None:  # each new position is anchored on its own
                place = finish()
                place = began = place if item[along] is None else item[along]
                line, chunk = line if item[across] is None else item[across], []
            em = item["style"]["font-size"]
            place, line = place + (item["d" + along] or 0.0), line + (item["d" + across] or 0.0)
            size = sign * width(item) * em
            if item["char"] != " ":
                chunk.append((place, line, size, item))
            gaps = [item["style"]["letter-spacing"], *([item["style"]["word-spacing"]] if item["char"] == " " else [])]
            place += size + sign * sum(max(0.0, _length(gap, em) or 0.0) for gap in gaps)
        finish()
    return pts


def _filter_region(flt, ids, box, canvas, fixed):
    """Resolve the filter template before deciding which coordinate system its lengths use."""
    attrs, seen, node = {}, set(), flt
    while node is not None and node not in seen:
        seen.add(node)
        for name in ("x", "y", "width", "height", "filterUnits"):
            if node.get(name) is not None:
                attrs.setdefault(name, node.get(name))
        link = (node.get("href") or node.get("{http://www.w3.org/1999/xlink}href") or "").strip()
        node = ids.get(link[1:]) if link.startswith("#") else None

    user_space = attrs.get("filterUnits") == "userSpaceOnUse"

    def size(name, full, default):
        raw = attrs.get(name, default)
        value = _length(raw, full=full)
        if value is None:
            raw, value = default, _length(default, full=full)
        if user_space and raw.strip().endswith("%"):
            # Freeze percentages against the original viewport, after all templates have been read.
            fixed.setdefault(flt, {})[name] = f"{value:.12g}"
        return value

    width, height = canvas if user_space else (1, 1)
    x, y = size("x", width, "-10%"), size("y", height, "-10%")
    w, h = size("width", width, "120%"), size("height", height, "120%")
    if not user_space:
        left, top, right, bottom = box
        x, y = left + x * (right - left), top + y * (bottom - top)
        w, h = w * (right - left), h * (bottom - top)
    return _box(x, y, x + w, y + h) if w > 0 and h > 0 else []


def _empty_box():
    return [math.inf, math.inf, -math.inf, -math.inf]


def _cover(bounds, pts, matrix):
    x0, y0, x1, y1 = bounds
    a, b, c, d, e, f = matrix
    for px, py in pts:
        x, y = round(a * px + c * py + e, 9) + 0.0, round(b * px + d * py + f, 9) + 0.0  # no "-3e-16" after a rotate
        x0, y0, x1, y1 = min(x0, x), min(y0, y), max(x1, x), max(y1, y)
    bounds[:] = x0, y0, x1, y1


def _merge(bounds, pts, matrix, clip):
    if clip is not None:
        x0, y0, x1, y1 = _clip(clip, _region(pts, matrix))
        pts, matrix = [(x0, y0), (x1, y1)] if x0 <= x1 and y0 <= y1 else [], _IDENTITY
    _cover(bounds, pts, matrix)


def _measure(root, media, hide, freeze):
    """The box around the artwork, and the percentages to write down because they would follow the cropped canvas."""
    bounds, strokes, found = _empty_box(), [], [{} for _ in media]
    for rules, fixed in zip(media, found):
        for pts, outline, matrix, style, clip in _walk(root, rules, fixed, hide, freeze):
            if not outline or _clear(style["stroke"], style["stroke-opacity"]) or not style["stroke-width"]:
                _merge(bounds, pts, matrix, clip)
                continue
            outline = _path_points(outline)[1]
            strokes.append((outline, matrix, style, clip))
            if style["vector-effect"] == "non-scaling-stroke":
                # Drawn at full width after the matrix, but some renderers scale it like any other: fit both
                a, b, c, d, e, f = matrix
                outline = [([([(a * x + c * y, b * x + d * y) for x, y in points], sweep) for points, sweep in pieces], closed)
                           for pieces, closed in outline]
                strokes.append((outline, (1.0, 0.0, 0.0, 1.0, e, f), style, clip))
    for outline, matrix, style, clip in strokes:  # first where each line starts, which leaves most of a large drawing well inside
        starts = [points[0] for pieces, _ in outline for points, sweep in pieces if not sweep]
        for start in [starts] if clip is None else ([point] for point in starts):
            _merge(bounds, start, matrix, clip)
    for outline, matrix, style, clip in strokes:
        if clip is None or clip[0] < bounds[0] or clip[1] < bounds[1] or clip[2] > bounds[2] or clip[3] > bounds[3]:
            _merge(bounds, _stroke_points(outline, matrix, style, bounds), matrix, clip)
    # Only what holds with and without the @media rules can be written down for good.
    first, *others = found
    fixed = {elem: {name: value for name, value in settings.items() if all(other.get(elem, {}).get(name) == value for other in others)}
             for elem, settings in first.items()}
    return bounds, fixed


def _drawing_scale(root):
    """How large one unit of the viewBox is shown, across and down. 1 if the file does not say."""
    box = _view_box(root)
    sizes = [_length(root.get(name) or "") if re.fullmatch(r"\s*[\d.+e-]+\s*(?:px|mm|cm|in|pt|pc|q)?\s*", root.get(name) or "", re.I) else None
             for name in ("width", "height")]
    scales = [size / unit for size, unit in zip(sizes, box[2:]) if size and size > 0] if box else []
    if not scales:
        return 1.0, 1.0
    align = root.get("preserveAspectRatio", "")
    if "none" in align and len(scales) == 2:
        return tuple(scales)
    return (max(scales) if "slice" in align else min(scales),) * 2


def _crop_svg(svg_text, padding):
    root = ET.fromstring(svg_text)
    across, down = _drawing_scale(root)
    if re.search(r"\bdrop-shadow\(", svg_text, re.I) and not _plain_css(root):
        # A selector this cropper cannot follow may still paint a shadow.
        return svg_text, root.get("viewBox", "")
    media = {False, "@media" in svg_text}  # such rules depend on the viewer, so fit the artwork with and without them
    freeze = not _LIVELY.search(svg_text) and not _REACTS.search(svg_text)
    bounds, fixed = _measure(root, media, _still(root, svg_text), freeze)
    if bounds[0] > bounds[2]:  # nothing to see, so go by what is there
        bounds, fixed = _measure(root, media, False, freeze)
    if _known_size(root):
        _pin_shares(root, _ids(root), fixed)
    for elem, settings in fixed.items():
        elem.attrib.update({name: value for name, value in settings.items() if isinstance(name, str)})
        css = ";".join(f"{name[1]}:{value}!important" for name, value in settings.items() if not isinstance(name, str))
        if css:
            elem.set("style", f"{elem.get('style') or ''};{css}".lstrip(";"))
    x0, y0, x1, y1 = bounds
    if x0 <= x1:
        min_x, max_x = x0 - padding, x1 + padding
        min_y, max_y = y0 - padding, y1 + padding
        w, h = max_x - min_x, max_y - min_y
        # A canvas needs a size both ways. Artwork without one, such as a line with no width, gets a thousandth of its
        # longer side, shared between both sides of it, and a single point gets one unit. Small artwork stays small.
        least = max(w, h) / 1000 or 1.0
        if w <= 0:
            min_x, w = min_x - (least - w) / 2, least
        if h <= 0:
            min_y, h = min_y - (least - h) / 2, least
        fine = min(0.001, max(w, h) / 100000)  # short numbers where they are near enough for artwork of this size
        root.attrib["viewBox"] = " ".join(f"{n:g}" if abs(float(f"{n:g}") - n) < fine else f"{n:.12g}" for n in (min_x, min_y, w, h))
        root.attrib["width"] = f"{w * across:g}"
        root.attrib["height"] = f"{h * down:g}"
    return ET.tostring(root, encoding="unicode", xml_declaration=False), root.attrib.get("viewBox", "")


def _properties(svg_text):
    root = ET.fromstring(svg_text)
    if root.tag.split("}")[-1] != "svg":
        raise ValueError("not an SVG file")
    elements, colors = 0, set()
    for elem in root.iter():
        elements += 1
        values = [elem.get(attr) for attr in _PAINT]
        values.extend(value for _, value, _ in _css_values(elem.get("style", ""), _PAINT))
        if _is_style(elem):
            tokens = tinycss2.parse_component_value_list(elem.text or "")
            values.extend(value for rule, _ in _css_rules(tokens) for _, value, _ in _css_values(rule.content, _PAINT))
        for value in values:
            color = _norm_hex(value)
            if color and color not in ("none", "transparent", "currentcolor", "inherit") and not color.startswith("url("):
                colors.add(color)
    return {"width": root.get("width"), "height": root.get("height"), "view_box": root.get("viewBox"),
            "elements": elements, "colors": len(colors), "source_format": "svg"}


def _far_digits(root):
    """How many more digits the numbers need because what the drawing shows is far from zero, as on a map.

    Four digits are plenty for 0 to 200, but turn 100020 into 100000. The distance is measured in the units of every
    group, since Inkscape and others move far away drawings into view with a transform."""
    most = 0.0
    todo = [(root, _IDENTITY, _view_box(root) or [0.0, 0.0, *_canvas(root)])]
    while todo:
        elem, matrix, box = todo.pop()
        moved = next((elem.get(name) for name in ("transform", "gradientTransform", "patternTransform") if elem.get(name)), None)
        if moved:
            matrix = _compose(matrix, _transform(moved))
        if str(elem.tag).endswith(("}use", "}svg")) and elem is not root:
            matrix = _compose(matrix, (1.0, 0.0, 0.0, 1.0, _length(elem.get("x") or "") or 0.0, _length(elem.get("y") or "") or 0.0))
        if elem is not root and _view_box(elem):
            matrix, box = _IDENTITY, _view_box(elem)
        a, b, c, d, e, f = matrix
        area = a * d - b * c
        if area and math.isfinite(area):
            corners = [(x - e, y - f) for x in (box[0], box[0] + box[2]) for y in (box[1], box[1] + box[3])]
            xs = [(d * x - c * y) / area for x, y in corners]
            ys = [(a * y - b * x) / area for x, y in corners]
            for side in (xs, ys):               # each for itself: a chart can be 86400 seconds wide and 10 high
                size, far = max(side) - min(side), max(map(abs, side)) * 0.999      # the very edge is mostly a round number
                if size and math.isfinite(size + far):
                    most = max(most, math.floor(math.log10(far)) - math.log10(size))
        todo.extend((child, matrix, box) for child in elem)
    # The last digit may then be worth up to twice as much of the drawing as in one that starts at zero.
    return max(0, math.ceil(most - math.log10(2)))


def _optimize_svg(svg_text, options):
    """Scour only follows xlink:href. It drops what a plain href points to as unused, so spell the links its way meanwhile."""
    doc = minidom.parseString(svg_text)
    try:
        options.digits += _far_digits(ET.fromstring(svg_text))
    except ET.ParseError:
        pass                            # an entity from a DTD outside the file, which minidom and Scour leave out
    elems = doc.getElementsByTagName("*")
    named = {elem.getAttribute("id") for elem in elems}
    links = [elem for elem in elems if elem.hasAttribute("href") and elem.namespaceURI in (_SVG_NS, None)]
    mixed = any(elem.attributes.item(i).namespaceURI == _XLINK_NS for elem in elems for i in range(elem.attributes.length))
    restore = bool(links) and not mixed and " xlink:" not in svg_text      # nothing else in the file looks like one
    for elem in links:
        # A plain href wins when an element has both.
        if elem.hasAttributeNS(_XLINK_NS, "href"):
            elem.removeAttributeNS(_XLINK_NS, "href")
        elem.setAttributeNS(_XLINK_NS, "xlink:href", elem.getAttribute("href").strip())
        elem.removeAttribute("href")
    for elem in elems:
        link = elem.getAttributeNodeNS(_XLINK_NS, "href")
        if link is not None and link.prefix != "xlink":       # Scour writes xlink:href, whatever the file calls it
            links.append(elem)
            elem.removeAttributeNode(link)
            elem.setAttributeNS(_XLINK_NS, "xlink:href", link.value)
    if links:
        doc.documentElement.setAttribute("xmlns:xlink", _XLINK_NS)
    # Scour would swap the width and height for a viewBox. The drawing then fills the page it is on, so add the viewBox here and keep both.
    root = doc.documentElement
    size = [re.fullmatch(r"\s*(\d+(?:\.\d+)?|\.\d+)(?:px)?\s*", root.getAttribute(name)) for name in ("width", "height")]
    boxed = not root.hasAttribute("viewBox") and all(number and float(number[1]) > 0 for number in size)
    if boxed:
        root.setAttribute("viewBox", f"0 0 {size[0][1]} {size[1][1]}")
    if links or boxed:
        svg_text = doc.toxml()
    # Scour does not rename #id{...} or url("#id") in a style sheet, nor timings and labels. Keep the names when one is used there.
    used = {name for elem in elems if elem.localName == "style" for child in elem.childNodes
            for name in re.findall(r"(?<!url\()#([\w.-]+)", child.nodeValue or "")}
    used.update(name for elem in elems for attr in ("begin", "end", "aria-labelledby", "aria-describedby")
                for name in re.findall(r"[\w-]+", elem.getAttribute(attr)))
    if used & named:
        options.shorten_ids = False
    # Scour drops fill="#000" and the like, because a shape has them anyway, unless a group around the shape sets
    # another value. A colour can also reach a shape from the place where it is used, or from a style sheet.
    # There the plain value is what holds that colour off, so it has to stay.
    sheet = any(elem.localName == "style" and "".join(child.nodeValue or "" for child in elem.childNodes).strip()
                for elem in elems)
    if sheet:
        options.style_to_xml = False        # as an attribute, a colour loses to the sheet that the style attribute beat
        options.group_collapse = False      # rules such as "g > path" count on the groups
    drop_defaults = scour_mod.removeDefaultAttributeValues
    if sheet or any(elem.localName == "use" for elem in elems):
        scour_mod.removeDefaultAttributeValues = lambda node, options, tainted=None: drop_defaults(
            node, options, set(scour_mod.default_properties) if tainted is None else tainted)
    try:
        optimized = scour_mod.scourString(svg_text, options=options)
    finally:
        scour_mod.removeDefaultAttributeValues = drop_defaults
    if restore:
        optimized = optimized.replace(" xlink:href=", " href=").replace(f' xmlns:xlink="{_XLINK_NS}"', "", 1)
    return optimized


def _svg_encoding(data):
    """Use the byte order mark or XML signature before consulting the declaration."""
    if data.startswith((codecs.BOM_UTF32_LE, codecs.BOM_UTF32_BE)):
        return "utf-32"
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return "utf-16"
    if data.startswith(b"<\0"):
        return "utf-16-le"
    if data.startswith(b"\0<"):
        return "utf-16-be"
    declared = re.match(rb"<\?xml\s[^>]*?\bencoding\s*=\s*[\"']([\w.-]+)[\"']", data)
    if declared:
        try:
            name = codecs.lookup(declared.group(1).decode("ascii")).name
        except LookupError:
            return "utf-8"
        # Only accept character sets here. Python also registers transforms such as unicode_escape.
        if name.startswith(("iso8859-", "cp", "mac-", "koi8-", "shift_jis", "euc_", "big5", "gb")):
            return name
    return "utf-8-sig"


def invoke(params):
    cap = params["capability"]
    src = params["inputs"]["vector"]["path"]
    s = params.get("settings") or {}
    out_dir = params["output_dir"]
    with open(src, "rb") as f:
        data = f.read()
    svg_text = data.decode(_svg_encoding(data), errors="replace")

    if cap == "vector.analyze.properties@1":
        props = _properties(svg_text)
        out = os.path.join(out_dir, "properties.json")
        with open(out, "w", encoding="utf-8", newline="\n") as f:
            json.dump(props, f, indent=2)
        return {"outputs": {"properties": {"path": out, "format": "json", "props": props}}}

    if cap == "vector.svg.optimize@1":
        opts = scour_mod.generateDefaultOptions()
        opts.digits = int(s.get("precision", 4))
        opts.strip_comments = bool(s.get("strip_comments", True))
        opts.remove_metadata = True
        opts.strip_ids = False
        opts.shorten_ids = bool(s.get("shorten_ids", False))
        opts.enable_viewboxing = False      # it drops the width and height. _optimize_svg adds the viewBox
        opts.embed_rasters = False      # on by default, and it would open any file or web address the SVG links to
        opts.indent_type = "none"
        opts.newlines = False
        optimized = _optimize_svg(svg_text, opts)
        out = os.path.join(out_dir, "optimized.svg")
        with open(out, "w", encoding="utf-8", newline="\n") as f:
            f.write(optimized)
        return {"outputs": {"vector": {"path": out, "format": "svg",
                                       "props": {"bytes_in": len(data),
                                                 "bytes_out": os.path.getsize(out)}}}}

    if cap == "vector.svg.recolor@1":
        out_svg, count = _recolor_svg(svg_text, str(s.get("from_color", "")), str(s.get("to_color", "#111111")))
        out = os.path.join(out_dir, "recolored.svg")
        with open(out, "w", encoding="utf-8", newline="\n") as f:
            f.write(out_svg)
        return {"outputs": {"vector": {"path": out, "format": "svg", "props": {"replaced": count}}}}

    if cap == "vector.svg.crop-to-content@1":
        out_svg, vb = _crop_svg(svg_text, float(s.get("padding", 0.0)))
        out = os.path.join(out_dir, "cropped.svg")
        with open(out, "w", encoding="utf-8", newline="\n") as f:
            f.write(out_svg)
        return {"outputs": {"vector": {"path": out, "format": "svg", "props": {"viewBox": vb}}}}

    if cap == "vector.svg.validate@1":
        report = svg_validate.validate_svg(
            svg_text,
            strict=bool(s.get("strict", False)),
            check_security=bool(s.get("check_security", True)),
            max_issues=int(s.get("max_issues", 100)),
        )
        out = os.path.join(out_dir, "validation.json")
        with open(out, "w", encoding="utf-8", newline="\n") as f:
            json.dump(report, f, indent=2)
            f.write("\n")
        return {"outputs": {"report": {"path": out, "format": "json", "props": {"valid": report["valid"], "errors": report["error_count"], "warnings": report["warning_count"]}}}}

    raise ValueError(f"unsupported capability: {cap}")


def main():
    for line in sys.stdin:
        if not line.strip():
            continue
        req = json.loads(line)
        rid = req.get("id")
        try:
            method = req.get("method")
            if method == "describe":
                res = {"provider": 'scour', "upstream_version": '0.38.2', "bindings": ['vector.svg.optimize@1', 'vector.svg.recolor@1', 'vector.svg.crop-to-content@1', 'vector.analyze.properties@1', 'vector.svg.validate@1']}
            elif method == "invoke":
                res = invoke(req.get("params") or {})
            elif method == "shutdown":
                sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": rid, "result": {"ok": True}}) + "\n")
                sys.stdout.flush()
                return
            else:
                raise ValueError(f"unknown method: {method}")
            sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": rid, "result": res}) + "\n")
        except Exception as exc:
            err = {"code": -32000, "message": str(exc),
                   "data": {"code": "scour.failed", "message": str(exc), "fix": ""}}
            sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": rid, "error": err}) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
