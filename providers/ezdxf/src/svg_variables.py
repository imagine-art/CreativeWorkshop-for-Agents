"""Write the values of CSS variables into an SVG.

Design apps and websites write colours as var(--brand). usvg does not know those and paints black, so every colour of a
drawing became the same one. The other tools that read an SVG through usvg have this file too.
"""
import re
import xml.etree.ElementTree as ET

# CSS variables also work in these attributes, but not in others, such as transform.
STYLE_ATTRIBUTES = {
    "color", "fill", "fill-opacity", "flood-color", "flood-opacity", "font-family", "font-size", "font-weight", "lighting-color", "opacity",
    "stop-color", "stop-opacity", "stroke", "stroke-dasharray", "stroke-opacity", "stroke-width", "style"}
DEFINITION = re.compile(r"(?:^|(?<=;))\s*(--[\w-]+)\s*:([^;{}]*);?")


def _fill_in(css, find, depth=0):
    """Replace each var(--name, fallback) that has a value, and leave the others. find(name) gives a text, None, or False for "not sure"."""
    done, at = [], 0
    while found := re.compile(r"\bvar\(", re.I).search(css, at):
        level, comma = 1, None
        for mark in re.compile("[(),]").finditer(css, found.end()):
            level += {"(": 1, ")": -1}.get(mark[0], 0)
            if mark[0] == "," and level == 1 and comma is None:
                comma = mark.start()
            if not level:
                break
        if level:
            break
        value = find(css[found.end():comma or mark.start()].strip())
        if value is None and comma and depth < 50:
            value = _final(css[comma + 1:mark.start()], find, depth + 1)
        done += [css[at:found.start()], value.strip() if value else css[found.start():mark.end()]]
        at = mark.end()
    return "".join(done) + css[at:]


def _final(css, find, depth=0):
    """A value without any variable left. None if there is none, or if it grows without an end."""
    value = _fill_in(css, find, depth)
    return value if len(value) < 5000 and "var(" not in value.lower() else None


def _definitions(css):
    return {name: value.replace("!important", "").strip() for name, value in DEFINITION.findall(css)}


def _rules(css):
    """The selectors and contents of the rules in a style sheet, but not of those inside a block such as @media."""
    text, at = [], 0
    while (start := css.find("/*", at)) >= 0:
        text.append(css[at:start])
        at = css.find("*/", start) + 2
        if at < 2:
            at = len(css)
    css = "".join(text) + css[at:]
    level = start = 0
    for mark in re.finditer("[{}]", css):
        if mark[0] == "{":
            level += 1
            if level == 1:
                selectors, start = css[start:mark.start()].rpartition(";")[2], mark.end()
        elif level:
            level -= 1
            if not level:
                if not selectors.lstrip().startswith("@"):
                    yield {selector.strip() for selector in selectors.split(",")}, css[start:mark.start()]
                start = mark.end()


class _Variables:
    """Resolve a custom property in the scope where it was declared."""

    def __init__(self, definitions, unsure, parent=None):
        self.definitions = definitions
        self.unsure = unsure
        self.parent = parent
        self.values = {}
        self.active = parent.active if parent is not None else []

    def find(self, name):
        if name in self.unsure or len(self.active) > 50:
            return False
        scope = self
        while scope and name not in scope.definitions:
            scope = scope.parent
        if scope is None:
            return None
        if name not in scope.values:
            key = (scope, name)
            if key in self.active:
                # Every member of the cycle is invalid, even if a declaration
                # inside it provides a fallback. The caller may use its own.
                for owner, prop in self.active[self.active.index(key):]:
                    owner.values[prop] = None
                return None
            self.active.append(key)
            value = _final(scope.definitions[name], scope.find)
            self.active.pop()
            scope.values.setdefault(name, value)
        return scope.values[name]


def write(data):
    """An SVG in UTF-8 with the values of its CSS variables filled in.

    A variable that a part of the drawing changes through a class stays as it is, because that needs all rules of CSS.
    """
    if b"var(" not in data.lower():
        return data
    try:        # as text, or the parser believes a first line that says UTF-16
        root = ET.fromstring(re.sub(r"\A<\?xml\s[^>]*\?>", "", data.decode("utf-8-sig")))
    except (ET.ParseError, ValueError):
        return data     # usvg explains what is wrong
    sheets = [element for element in root.iter() if element.tag.rpartition("}")[2] == "style" and element.text]
    general, unsure = {}, set()
    for sheet in sheets:
        for selectors, css in _rules(sheet.text):
            if selectors <= {":root", "svg"}:
                general.update(_definitions(css))
            else:
                unsure |= _definitions(css).keys()
    general.update(_definitions(root.get("style", "")))
    if any(element.tag.rpartition("}")[2] == "use" for element in root.iter()):     # its variables reach what it refers to
        for element in root.iter():
            if element is not root:
                unsure |= _definitions(element.get("style", "")).keys()
    variables = _Variables(general, unsure)
    changed = set()     # by the style of a part of the drawing
    waiting = [(root, variables)]
    while waiting:
        element, local = waiting.pop()
        own = _definitions(element.get("style", "")) if element is not root else {}
        if own:
            changed |= own.keys()
            local = _Variables(own, unsure, local)
        for name in STYLE_ATTRIBUTES.intersection(element.keys()):
            css = element.get(name)
            if name == "style":
                # usvg stops parsing inline styles at the first custom property.
                css = DEFINITION.sub("", css)
            if "var(" in css.lower():
                css = _fill_in(css, local.find)
            element.set(name, css)
        waiting += [(child, local) for child in element]
    for sheet in sheets:
        sheet.text = _fill_in(sheet.text, lambda name: False if name in changed else variables.find(name))
    return ET.tostring(root, encoding="utf-8")
