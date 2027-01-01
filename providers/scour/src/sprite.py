"""Put many icons into one SVG file, each as a symbol that a web page shows by its name."""
import html
import os
import re
import xml.etree.ElementTree as ET
import zipfile

import cssselect2
import tinycss2

SVG, XLINK = "http://www.w3.org/2000/svg", "http://www.w3.org/1999/xlink"
ACTIVE = {"script", "foreignObject", "animate", "animateMotion", "animateTransform", "set", "handler"}
MOST_BYTES = 20_000_000
LINK = re.compile(r"url\(\s*(['\"]?)#([^)'\"]+)\1\s*\)")
PAINTS = ("fill", "stroke", "stop-color", "flood-color", "lighting-color", "color")


def _tag(elem):
    return elem.tag.rsplit("}", 1)[-1] if isinstance(elem.tag, str) else ""


def slug(name):
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def _read(path, prefix):
    """The icons of a ZIP as (id, root), by name. Folders become part of a name, so two "home" icons can live together."""
    with zipfile.ZipFile(path) as archive:
        entries = [entry for entry in archive.infolist() if entry.filename.lower().endswith(".svg")
                   and "__MACOSX" not in entry.filename and not os.path.basename(entry.filename).startswith(".")]
        if sum(entry.file_size for entry in entries) > MOST_BYTES:
            raise ValueError("the icons are larger than 20 MB in total. Optimize them first")
        names = [entry.filename for entry in entries]
        twice = sorted({name for name in names if names.count(name) > 1})
        if twice:
            raise ValueError(f"the ZIP holds more than one file named {twice[0]}. Rename one of them")
        files = {entry.filename: archive.read(entry) for entry in entries}
    if not files:
        raise ValueError("the ZIP holds no SVG files")
    stems = {name: name.replace("\\", "/")[:-4].split("/") for name in files}
    plain = [slug(parts[-1]) for parts in stems.values()]
    icons = {}
    for name in sorted(files, key=lambda n: (stems[n][-1].lower(), n)):
        short = slug(stems[name][-1])
        ident = short if plain.count(short) == 1 else slug("-".join(stems[name]))
        if not ident:
            raise ValueError(f"{name}: the file name needs a letter or a digit")
        ident = f"{prefix}{ident}"
        if not re.match(r"[A-Za-z_]", ident):       # a name that begins with a digit needs escapes in CSS
            ident = f"icon-{ident}"
        if ident in icons:
            raise ValueError(f"{name}: another icon is already named {ident}. Rename one of them")
        try:
            root = ET.fromstring(files[name])
        except ET.ParseError as exc:
            raise ValueError(f"{name} is not a valid SVG: {exc}") from None
        if _tag(root) != "svg":
            raise ValueError(f"{name} is not an SVG drawing")
        icons[ident] = root
    return icons


def _box(root, name):
    numbers = re.findall(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", root.get("viewBox", ""))
    if len(numbers) == 4 and float(numbers[2]) > 0 and float(numbers[3]) > 0:
        return " ".join(numbers)
    sides = [re.fullmatch(r"\s*(\d+\.?\d*|\.\d+)\s*(?:px)?\s*", root.get(side, "")) for side in ("width", "height")]
    if all(sides) and all(float(side[1]) > 0 for side in sides):
        return f"0 0 {sides[0][1]} {sides[1][1]}"
    raise ValueError(f"{name} has neither a viewBox nor a size in pixels, so nobody knows how large it is. "
                     "Run vector.svg.crop-to-content on it first")


def _style(elem):
    """The declarations of a style attribute as [name, value, important], with exact property names."""
    return [[one.lower_name, tinycss2.serialize(one.value).strip(), one.important]
            for one in tinycss2.parse_blocks_contents(elem.get("style", ""), skip_comments=True, skip_whitespace=True)
            if one.type == "declaration"]


def _inline(root):
    """Move the rules of style sheets onto the shapes. In one file, a class such as cls-1 of one icon would paint them all."""
    sheets = [elem for elem in root.iter() if _tag(elem) == "style"]
    if not sheets:
        return
    matcher, order = cssselect2.Matcher(), 0
    for sheet in sheets:
        for rule in tinycss2.parse_stylesheet("".join(sheet.itertext()), skip_comments=True, skip_whitespace=True):
            if rule.type != "qualified-rule":
                continue                # animations, fonts and rules for some screens only
            found = [d for d in tinycss2.parse_blocks_contents(rule.content) if d.type == "declaration"]
            try:
                selectors = cssselect2.compile_selector_list(rule.prelude)
            except cssselect2.SelectorError:
                continue
            for selector in selectors:
                if selector.pseudo_element is None:
                    order += 1
                    matcher.add_selector(selector, (order, found))
    for elem in cssselect2.ElementWrapper.from_xml_root(root).iter_subtree():
        hits, values = matcher.match(elem), {}
        for specificity, _, _, (number, found) in sorted(hits, key=lambda hit: (hit[0], hit[3][0])):
            for one in found:
                if one.important or not values.get(one.name, ("", False))[1]:
                    values[one.name] = (tinycss2.serialize(one.value).strip(), one.important)
        for one in tinycss2.parse_blocks_contents(elem.etree_element.get("style", "")):
            if one.type == "declaration" and (one.important or not values.get(one.name, ("", False))[1]):
                values[one.name] = (tinycss2.serialize(one.value).strip(), one.important)
        if hits:
            elem.etree_element.set("style", ";".join(f"{name}:{value}" for name, (value, _) in values.items()))
    for parent in root.iter():
        for child in [child for child in parent if _tag(child) == "style"]:
            parent.remove(child)


def _own_names(root, ident):
    """Give every id inside an icon the name of the icon, as exported files all call their first gradient "a"."""
    ids = {elem.get("id"): f"{ident}--{elem.get('id')}" for elem in root.iter() if elem.get("id")}
    used = set()

    def link(match):
        used.add(match[2])
        return f"url(#{ids.get(match[2], match[2])})"

    for elem in root.iter():
        for key, value in list(elem.attrib.items()):
            if key in ("href", f"{{{XLINK}}}href") and value.startswith("#"):
                used.add(value[1:])
                elem.set(key, f"#{ids.get(value[1:], value[1:])}")
            elif "url(" in value:
                elem.set(key, LINK.sub(link, value))
    for elem in root.iter():
        if elem.get("id"):
            if elem.get("id") in used:
                elem.set("id", ids[elem.get("id")])
            else:
                del elem.attrib["id"]
        elem.attrib.pop("class", None)


def _one_colour(root):
    """Let the page decide the colour. What is not painted, and the white of a mask, stays. Gradients and patterns become
    the one colour too, and no group keeps a colour of its own, or currentColor would mean that one and not the page's."""
    # A mask inherits paint from its ancestors even if we skip all the shapes inside it.
    # Keep the original fill at that boundary before the icon starts following the page.
    pending = [(root, "black")]
    while pending:
        elem, inherited = pending.pop()
        fill = elem.get("fill", "inherit")
        if "style" in elem.attrib:
            for name, value, _ in sorted(_style(elem), key=lambda rule: rule[2]):
                if name == "fill":
                    fill = value
        if fill.strip().lower() in ("inherit", "unset"):
            fill = inherited
            if _tag(elem) == "mask" and "style" in elem.attrib:
                # An inline fill overrides the presentation attribute, including when it says to inherit.
                elem.set("style", ";".join(
                    f"{name}:{fill if name == 'fill' else value}{'!important' if important else ''}"
                    for name, value, important in _style(elem)))
        if _tag(elem) == "mask":
            if elem.get("fill", "inherit").strip().lower() in ("inherit", "unset"):
                elem.set("fill", fill)
        else:
            pending.extend((child, fill) for child in elem)

    masks = {id(part) for elem in root.iter() if _tag(elem) in ("mask", "clipPath") for part in elem.iter()}

    def paint(value):
        return value if value.strip().lower() in ("none", "transparent", "inherit") else "currentColor"

    for elem in root.iter():
        if id(elem) in masks:
            continue
        elem.attrib.pop("color", None)
        for key in ("fill", "stroke"):
            if key in elem.attrib:
                elem.set(key, paint(elem.get(key)))
        if "style" in elem.attrib:
            elem.set("style", ";".join(
                f"{name}:{paint(value) if name in ('fill', 'stroke') else value}{'!important' if important else ''}"
                for name, value, important in _style(elem) if name != "color"))


def _clean(root, name):
    for parent in root.iter():
        for child in list(parent):
            kind, space = _tag(child), child.tag.partition("}")[0] if isinstance(child.tag, str) else ""
            if kind in ACTIVE:
                raise ValueError(f"{name} holds {kind}, which does not work inside a sprite. Export the icon as plain shapes")
            if not kind or kind in ("metadata", "title", "desc") or space not in ("{" + SVG, "svg", kind):
                parent.remove(child)            # notes of the drawing program
    for elem in root.iter():
        if not elem.tag.startswith("{"):
            elem.tag = f"{{{SVG}}}{elem.tag}"
        for key in list(elem.attrib):
            if key.startswith("{") and not key.startswith(("{" + XLINK, "{http://www.w3.org/XML")) or key.lower().startswith("on"):
                del elem.attrib[key]


def write(path, s, out_dir):
    prefix = str(s.get("prefix", ""))
    if not re.fullmatch(r"[A-Za-z0-9_-]*", prefix):
        raise ValueError("prefix can have letters, digits, - and _")
    icons, mono = _read(path, prefix), str(s.get("colors", "keep")) == "text"
    ET.register_namespace("", SVG)
    ET.register_namespace("xlink", XLINK)
    sprite, names = ET.Element(f"{{{SVG}}}svg"), []
    for ident, root in icons.items():
        box = _box(root, ident)
        _clean(root, ident)
        _inline(root)
        if mono:
            _one_colour(root)
        _own_names(root, ident)
        symbol = ET.SubElement(sprite, f"{{{SVG}}}symbol", {"id": ident, "viewBox": box})
        # What the drawing sets for all of its shapes moves along, such as fill="none" on an outline icon.
        kept = {key: value for key, value in root.attrib.items() if key not in (
            "id", "viewBox", "width", "height", "x", "y", "version", "baseProfile") and not key.startswith("{")}
        if mono and "fill" not in kept and all(name != "fill" for name, _, _ in _style(root)):
            kept["fill"] = "currentColor"
        symbol.attrib.update(kept)
        symbol.extend(list(root))
        names.append(ident)
    out = os.path.join(out_dir, "sprite.svg")
    ET.indent(sprite, "")
    text = ET.tostring(sprite, encoding="unicode")
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write(text + "\n")
    cells = "\n".join(f'<figure><svg width="48" height="48" aria-hidden="true"><use href="#{name}"/></svg>'
                      f"<figcaption>{html.escape(name)}</figcaption></figure>" for name in names)
    page = os.path.join(out_dir, "preview.html")
    with open(page, "w", encoding="utf-8", newline="\n") as f:
        f.write(f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><title>{len(names)} icons</title>
<style>body{{font:14px system-ui,sans-serif;color:#222;margin:2rem;display:flex;flex-wrap:wrap;gap:1rem}}
figure{{margin:0;width:8rem;text-align:center;overflow-wrap:anywhere}}</style>
<div hidden>{text}</div>
{cells}
<pre>&lt;svg width="24" height="24" aria-hidden="true"&gt;&lt;use href="sprite.svg#{names[0]}"/&gt;&lt;/svg&gt;</pre>
</html>
""")
    return {"vector": {"path": out, "format": "svg", "props": {"icons": len(names), "names": names[:200],
                                                              "bytes": os.path.getsize(out)}},
            "preview": {"path": page, "format": "html", "props": {"bytes": os.path.getsize(page)}}}
