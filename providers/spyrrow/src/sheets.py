"""Write the sheets: all below each other in one SVG, and each as a file of its own in a ZIP."""
import copy
import os
import re
import xml.etree.ElementTree as ET
import zipfile

from nest import Nest
from parts import MM, SVG, Drawing
from stop import Stop

XLINK = "http://www.w3.org/1999/xlink"
SIZES = {"a4": (297, 210), "a3": (420, 297), "letter": (279.4, 215.9), "12x12in": (304.8, 304.8), "600x400": (600, 400), "1200x600": (1200, 600)}
BETWEEN = 10                    # millimetres between two sheets in the picture of all


def _n(value):
    return f"{value:.4f}".rstrip("0").rstrip(".").replace("-0", "0", 1) if abs(value) < 5e-5 else f"{value:.4f}".rstrip("0").rstrip(".")


def counts(text, parts):
    """How often each part is wanted: 3 for all of them, or star=12, leaf=4, or both."""
    every, single = 1, {}
    names = [part.name for part in parts]
    for piece in filter(None, (piece.strip() for piece in str(text).split(","))):
        name, mark, number = piece.rpartition("=")
        if not re.fullmatch(r"\d{1,4}", number.strip()):
            raise Stop("setting.invalid", f"copies: {piece!r} is not a number", "write a number for all parts, or name=number such as star=12")
        if not mark:
            every = int(number)
        elif name.strip() not in names:
            raise Stop("parts.unknown-name", f"there is no part {name.strip()!r}", "names in this drawing: " + ", ".join(names[:20]))
        else:
            single[name.strip()] = int(number)
    found = [single.get(name, every) for name in names]
    if not sum(found):
        raise Stop("setting.invalid", "copies leaves no parts", "use a number above 0")
    return found


def _svg(wide, high):
    return ET.Element(f"{SVG}svg", {"width": f"{_n(wide)}mm", "height": f"{_n(high)}mm", "viewBox": f"0 0 {_n(wide)} {_n(high)}"})


def _draw(nest, drawing, sheet, copies):
    seen, out = {}, []
    for item in sheet:
        n, degrees, x, y = nest.shift(item)
        seen[n] = seen.get(n, 0) + 1
        group = ET.Element(f"{SVG}g", {"transform": f"translate({_n(x)} {_n(y)}) rotate({_n(degrees)}) scale({MM:.8f})"})
        ET.SubElement(group, f"{SVG}title").text = nest.parts[n].name
        group.extend(copy.deepcopy(copies[n]))
        out.append(group)
    return out


def write(path, settings, out_dir):
    ET.register_namespace("", SVG[1:-1])
    ET.register_namespace("xlink", XLINK)
    wide, high = SIZES[settings.get("sheet", "600x400")]
    wide, high = float(settings.get("width", 0)) or wide, float(settings.get("height", 0)) or high
    drawing = Drawing(path, out_dir, settings.get("parts", "auto"))
    wanted = counts(settings.get("copies", "1"), drawing.parts)
    nest = Nest(drawing.parts, wanted, (wide, high), float(settings.get("gap", 2)), float(settings.get("margin", 5)), settings.get("turning", "quarter"), settings.get("effort", "normal"))
    copies = [drawing.copy_of(part) for part in drawing.parts]
    total = _svg(wide, len(nest.sheets) * (high + BETWEEN) - BETWEEN)
    total.extend(drawing.definitions())
    outs = os.path.join(out_dir, "sheets.svg"), os.path.join(out_dir, "sheets.zip")
    with zipfile.ZipFile(outs[1], "w", zipfile.ZIP_DEFLATED) as archive:
        for n, sheet in enumerate(nest.sheets):
            single = _svg(wide, high)
            single.extend(drawing.definitions())
            single.extend(_draw(nest, drawing, sheet, copies))
            entry = zipfile.ZipInfo(f"sheet-{n + 1:02d}.svg", (1980, 1, 1, 0, 0, 0))
            entry.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(entry, ET.tostring(single, encoding="utf-8", xml_declaration=True))
            group = ET.SubElement(total, f"{SVG}g", {"id": f"sheet-{n + 1}", "transform": f"translate(0 {_n(n * (high + BETWEEN))})"})
            if settings.get("edge", True):
                ET.SubElement(group, f"{SVG}rect", {"x": "0.25", "y": "0.25", "width": _n(wide - 0.5), "height": _n(high - 0.5), "fill": "none", "stroke": "#9a9a9a", "stroke-width": "0.5"})
            group.extend(_draw(nest, drawing, sheet, copies))
    ET.ElementTree(total).write(outs[0], encoding="utf-8", xml_declaration=True)
    props = {"format": "svg", "sheets": len(nest.sheets), "parts": sum(wanted), "sheet_mm": [wide, high], "used_percent": [round(100 * part, 1) for part in nest.used()], "last_sheet_length_mm": round(nest.lengths()[-1], 1)}
    notes = {"background": "a rectangle as large as the page was left out as background", "effects": "shadows and blurs may reach over the gap"}
    if drawing.notes:
        props["notes"] = [notes[note] for note in drawing.notes]
    return {"vector": {"path": outs[0], "format": "svg", "props": props}, "archive": {"path": outs[1], "format": "zip", "props": {"format": "zip", "files": len(nest.sheets)}}}
