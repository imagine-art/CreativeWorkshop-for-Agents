"""Fill an SVG design with the rows of a list: one finished picture or PDF for each row."""
import base64
import csv
import io
import math
import os
import re
import tempfile
import unicodedata
import xml.etree.ElementTree as ET
import zipfile
from array import array

import typst
from PIL import Image, ImageCms, ImageOps

SVG, XLINK = "{http://www.w3.org/2000/svg}", "{http://www.w3.org/1999/xlink}"
LABEL = "{http://www.inkscape.org/namespaces/inkscape}label"
FORMATS = ("JPEG", "PNG", "WEBP", "AVIF", "TIFF", "BMP", "GIF")
MOST_ROWS, MOST_PIXELS, MOST_BYTES = 500, 100_000_000, 400_000_000
AT_ONCE = 25                # pages made in one go, so that a long list does not fill the memory
UNITS = {"": 1, "px": 1, "pt": 4 / 3, "pc": 16, "mm": 96 / 25.4, "cm": 96 / 2.54, "in": 96}
FIELD = re.compile(r"\{([^{}]{1,100})\}")
MARK = re.compile(r"\{([^{}]{1,100})\}([ _-]?box)?")
SMALLEST = 0.2              # of the size in the design
SEEN = "display:inline;visibility:visible;filter:none;clip-path:none;mask:none"
LOOK = 300                  # pixels across the design when the space that words take is measured
STAMP = (2020, 1, 1, 0, 0, 0)
RESERVED = {"con", "prn", "aux", "nul", *(f"{port}{n}" for port in ("com", "lpt") for n in range(1, 10))}
SIMILAR = {                 # fonts of the same widths, for computers without the first ones
    "arial": "Liberation Sans", "helvetica": "Liberation Sans", "helvetica neue": "Liberation Sans",
    "times new roman": "Liberation Serif", "times": "Liberation Serif", "courier new": "Liberation Mono",
    "courier": "Liberation Mono", "calibri": "Carlito", "cambria": "Caladea"}
WEIGHTS = {"thin": 100, "extralight": 200, "light": 300, "": 400, "regular": 400, "roman": 400, "medium": 500,
           "semibold": 600, "demibold": 600, "bold": 700, "extrabold": 800, "black": 900, "heavy": 900}
GENERIC = {"serif": ("Times New Roman", "Liberation Serif", "Noto Serif", "DejaVu Serif"),
           "sans-serif": ("Arial", "Liberation Sans", "Helvetica", "Noto Sans", "DejaVu Sans"),
           "monospace": ("Courier New", "Liberation Mono", "Menlo", "DejaVu Sans Mono")}


def _plain(name):
    """A heading or file name as it is compared: without regard to capitals, spaces and the way accents are stored."""
    return " ".join(unicodedata.normalize("NFC", str(name)).split()).casefold()


# ---------------------------------------------------------------- the list

def read_rows(text):
    """The list as (headings, rows), each row a dictionary with the plain headings."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip("\n")
    csv.field_size_limit(10_000_000)
    text = re.sub("^sep=.\n", "", text)                # Excel's note about the sign between the cells
    text = re.sub("[\x00-\x08\x0b\x0c\x0e-\x1f\ufffe\uffff]", " ", text)
    first = re.sub(r'"[^"]*"', "", text).split("\n", 1)[0]
    lines = [row for row in csv.reader(io.StringIO(text), delimiter=max(",;\t", key=first.count))
             if any(cell.strip() for cell in row)]
    if not lines:
        raise ValueError("the list is empty")
    head, cells = [name.strip() for name in lines[0]], [[cell.strip() for cell in row] for row in lines[1:]]
    while head and not head[-1]:                # spreadsheets write empty columns at the end
        head.pop()
    for number, row in enumerate(cells, 1):
        if any(row[len(head):]):
            raise ValueError(f"row {number} has more cells than there are headings. "
                             "Put text that has a comma in it into quotation marks")
    names = [_plain(name) for name in head]
    if not all(names) or len(set(names)) < len(names):
        raise ValueError("every column of the list needs a heading of its own in the first row")
    if not cells:
        raise ValueError("the list has headings but no rows")
    if len(cells) > MOST_ROWS:
        raise ValueError(f"the list has {len(cells)} rows, and {MOST_ROWS} is the most. Split it")
    return head, [dict(zip(names, row + [""] * len(names))) for row in cells]


def _value(name, row, number, head):
    name = _plain(name)
    if name in row:
        return row[name]
    if name == "row":
        return str(number)
    raise ValueError(f"the list has no column {{{name}}}. It has: {', '.join(head)}")


# ---------------------------------------------------------------- the photos

class Photos:
    """The pictures of a ZIP by their names, with or without folder and ending."""

    def __init__(self, path):
        self.archive, self.names, self.ready = zipfile.ZipFile(path) if path else None, {}, {}
        if not path:
            return
        entries = [entry for entry in self.archive.infolist() if not entry.is_dir() and "__MACOSX" not in entry.filename]
        if sum(entry.file_size for entry in entries) > MOST_BYTES:
            raise ValueError("the photos are larger than 400 MB in total. Make them smaller first")
        for entry in entries:
            name = entry.filename
            if not entry.flag_bits & 0x800:         # the Finder writes UTF-8 without saying so
                try:
                    name = name.encode("cp437").decode("utf-8")
                except UnicodeError:
                    pass
            whole = _plain(name.replace("\\", "/"))
            short = whole.rpartition("/")[2]
            for name in {whole, short, whole.rpartition(".")[0], short.rpartition(".")[0]} - {""}:
                self.names.setdefault(name, []).append(entry)

    def link(self, name, number):
        """The picture as a data link, upright and no larger than a card needs."""
        if self.archive is None:
            raise ValueError(f"the design has a place for {name}. Give a ZIP with the pictures as photos")
        found = self.names.get(_plain(name.replace("\\", "/")), [])
        if not found:
            raise ValueError(f"row {number} asks for the picture {name}, which is not in the ZIP")
        if len(found) > 1:
            raise ValueError(f"row {number} asks for the picture {name}, and the ZIP has {len(found)} of that name. "
                             "Write the folder or the ending too")
        entry = found[0]
        if entry.filename not in self.ready:
            try:
                with self.archive.open(entry) as stream, Image.open(stream, formats=FORMATS) as image:
                    if image.width * image.height > MOST_PIXELS:
                        raise ValueError("it is too large")
                    self.ready[entry.filename] = _data_link(image)
            except (OSError, ValueError, SyntaxError, RuntimeError, NotImplementedError, zipfile.BadZipFile,
                    Image.DecompressionBombError) as exc:
                raise ValueError(f"the picture {entry.filename} cannot be read: {exc}") from exc
        return self.ready[entry.filename]


def _eight_bit(image):
    """A gray picture of 16 or 32 bits with 8, as it looks. Pillow's own convert() clips the samples instead."""
    if image.mode == "F":
        # The same limits as the other picture tools: 0 is black, 1 is white, and decimals may go a little past both.
        low, high = image.getextrema()
        # The extrema skip samples that are not a number. One of those is enough to spoil the sum.
        if not math.isfinite(sum(array("f", image.tobytes()))) or low < -0.125 or high > 2:
            raise ValueError("its gray values are not between 0 for black and 1 for white. Save it as a 16-bit PNG")
        return image.point(lambda value: value * 255 + 0.5).convert("L")
    image = image.convert("I")
    low, high = image.getextrema()
    if low < 0 or high > 65535:
        raise ValueError("its gray values are not between 0 for black and 65535 for white. Save it as a 16-bit PNG")
    gray = image.point(lambda value: (value + 128) / 257).convert("L")
    # A PNG transparency key names one 16-bit sample. Adjacent shades can round to the same gray.
    clear = image.info.get("transparency")
    if clear is not None:
        alpha = bytearray([255]) * 65536
        alpha[clear] = 0
        gray.info.pop("transparency", None)
        gray.putalpha(image.point(alpha, "L"))
    return gray


def _data_link(image):
    icc = image.info.get("icc_profile")
    image.draft("RGB", (3000, 3000))
    image = ImageOps.exif_transpose(image)
    if image.mode.startswith(("I", "F")):
        image = _eight_bit(image)
    clear = image.has_transparency_data
    if icc and image.mode in ("RGB", "CMYK", "L"):
        try:
            image = ImageCms.profileToProfile(image, io.BytesIO(icc), ImageCms.createProfile("sRGB"), outputMode="RGB")
        except ImageCms.PyCMSError:
            pass                    # a damaged profile: show the colours as they are
    image = image.convert("RGBA" if clear else "RGB")
    image.thumbnail((2000, 2000), Image.Resampling.LANCZOS)
    image.info = {}
    data, kind = io.BytesIO(), "png" if clear else "jpeg"
    image.save(data, kind, **({} if clear else {"quality": 92, "subsampling": 0}))
    return f"data:image/{kind};base64," + base64.b64encode(data.getvalue()).decode()


# ---------------------------------------------------------------- the design

def _length(text, what):
    match = re.fullmatch(r"\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:e[-+]?\d+)?)\s*([a-z]*)\s*", text or "0", re.I)
    if not match or match[2].lower() not in UNITS:
        raise ValueError(f"{what} has the size {text!r} in the design. Write it as a number")
    return float(match[1]) * UNITS[match[2].lower()]


def _decoded(name):
    """An id as it was typed: Illustrator writes the braces of {photo} as codes."""
    return re.sub(r"_x([0-9A-Fa-f]{2,4})_", lambda match: chr(int(match[1], 16)), name)


class Design:
    def __init__(self, data):
        try:
            self.root = ET.fromstring(data)
        except (ET.ParseError, LookupError, ValueError) as exc:
            raise ValueError(f"the design is not a readable SVG: {exc}") from exc
        if self.root.tag != SVG + "svg":
            raise ValueError("the design has to be an SVG file")
        try:
            view = [float(part) for part in re.split(r"[\s,]+", self.root.get("viewBox", "").strip()) if part]
        except ValueError:
            view = []
        sides = []
        for side, index in (("width", 2), ("height", 3)):
            text = self.root.get(side, "")
            if (not text or text.strip().endswith("%")) and len(view) == 4:
                sides.append(view[index])
            else:
                sides.append(_length(text, "the page"))
        self.width, self.height = sides
        if not (self.width > 0 and self.height > 0 and math.isfinite(self.width * self.height)):
            raise ValueError("the design does not say how large it is. Give the svg a width and a height")
        inner = {text for child in self.root for svg in child.iter(SVG + "svg") for text in svg.iter(SVG + "text")}
        for text in self.root.iter(SVG + "text"):
            for element in text.iter() if text not in inner else ():
                for name, side in (("x", self.width if len(view) != 4 else view[2]), ("y", self.height if len(view) != 4 else view[3])):
                    if re.fullmatch(r"\s*[-+.\d]+%\s*", element.get(name, "")):
                        element.set(name, f"{float(element.get(name).strip()[:-1]) / 100 * side:.10g}")
        self.view = view if len(view) == 4 and view[2] > 0 and view[3] > 0 else [0, 0, self.width, self.height]
        self.root.set("width", f"{self.width:.10g}")
        self.root.set("height", f"{self.height:.10g}")
        self.root.set("viewBox", " ".join(f"{part:.10g}" for part in self.view))
        self.notes = []
        self._unlink()

    def _unlink(self):
        """Take out pictures that are only linked: the engine puts those it finds next to the design into the file."""
        for parent in self.root.iter():
            for child in list(parent):
                if child.tag not in (SVG + "image", SVG + "feImage"):
                    continue
                link = (child.get("href") or child.get(XLINK + "href") or "").strip()
                if link and not link.startswith("data:") and not (child.tag == SVG + "image" and FIELD.fullmatch(link)):
                    self.notes.append(f"The design links to a picture that is missing: {link[:100]}")
                    parent.remove(child)

    def use_fonts(self, installed):
        """Name an installed font for each one that is missing, and say so. Otherwise a font with serifs comes in."""
        installed = {name.casefold(): name for name in installed}
        plain = next((name for name in GENERIC["sans-serif"] if name.casefold() in installed), "Libertinus Serif")
        without_spaces = {name.replace(" ", ""): real for name, real in installed.items()}
        similar = {name.replace(" ", ""): other.replace(" ", "").casefold() for name, other in SIMILAR.items()}
        missing = {}

        def split(family):
            """The parts of a name such as OpenSans-BoldItalic, with which some programs name one font of a family."""
            name, _, kind = family.partition("-")
            kind = kind.removesuffix("MT").lower()
            slanted = next((end for end in ("italic", "oblique", "ital") if kind.endswith(end)), "")
            if kind.removesuffix(slanted) not in WEIGHTS:
                name, kind, slanted = family, "", ""
            name = re.sub(r"(PS)?(MT)?$", "", name)
            return name, str(WEIGHTS[kind.removesuffix(slanted)]) if kind else "", slanted

        def better(families):
            """(installed name, weight, slant): the last two only where the name of the font has them."""
            wanted = []
            for family in families.split(","):
                family = family.strip().strip("\"'").strip()
                name = family.casefold()
                known = [family, SIMILAR.get(name, ""), *GENERIC.get(name, ())]
                found = next((installed[one.casefold()] for one in known if one.casefold() in installed), None)
                if found:
                    return found, "", ""
                name, weight, slanted = split(family)
                closed = name.replace(" ", "").casefold()               # such names have no spaces
                for one in (closed, similar.get(closed, "")):
                    if one in without_spaces:
                        return without_spaces[one], weight, slanted and "italic"
                wanted.append(family)
            missing.update((family.casefold(), family) for family in wanted[:1] if family and family.casefold() not in GENERIC)
            return plain, "", ""

        def in_css(css):
            def name(match):
                family, weight, slant = better(match[1].replace("!important", ""))
                return (f"font-family:'{family}'" + (f";font-weight:{weight}" if weight else "")
                        + (f";font-style:{slant}" if slant else ""))
            return re.sub(r"font-family\s*:\s*([^;{}]+)", name, css, flags=re.I)

        for element in self.root.iter():
            if element.tag == SVG + "style" and element.text:
                element.text = in_css(element.text)
            if element.get("style"):
                element.set("style", in_css(element.get("style")))
            if element.get("font-family"):
                family, weight, slant = better(element.get("font-family"))
                element.set("font-family", family)
                for name, value in (("font-weight", weight), ("font-style", slant)):
                    if value and not element.get(name):
                        element.set(name, value)
        if not self.root.get("font-family") and "font-family" not in self.root.get("style", ""):
            self.root.set("font-family", plain)
        self.notes += [f"Font not installed, another one is used: {name}" for name in missing.values()]

    def marks(self):
        """(shapes for pictures, shapes that words have to fit into) as {element: heading}."""
        places, boxes = {}, {}
        for element in self.root.iter():
            if not isinstance(element.tag, str):
                continue
            # Figma and Illustrator put a number behind a name that is there twice.
            own = re.sub(r"(?<=\}|x)_\d+_?$", "", _decoded(element.get("id") or ""))
            names = [element.get(LABEL), element.get("data-name"), own]
            if element.tag == SVG + "image":
                names = [element.get("href"), element.get(XLINK + "href"), *names]
            match = next((match for name in names if name and (match := MARK.fullmatch(name.strip()))), None)
            if not match or element.tag.removeprefix(SVG) in ("text", "tspan", "textPath"):     # named after their words
                continue
            if match[2]:
                boxes[element] = _plain(match[1])
                continue
            # A layer with an effect is a group around the shape.
            if any(True for _ in element.iter(SVG + "text")):
                continue
            shapes = [shape for shape in element.iter() if shape.tag in (SVG + "image", SVG + "rect", SVG + "circle", SVG + "ellipse")]
            if len(shapes) == 1:
                places[shapes[0]] = _plain(match[1])
            else:
                self.notes.append(f"The layer {match[0]} is not one circle, ellipse or rectangle, so no photo is put there")
        return places, boxes

    def texts(self):
        return [element for element in self.root.iter(SVG + "text")]


def _pieces(text):
    """The strings of a text element in the order of reading, as (element, "text" or "tail")."""
    yield text, "text"
    for child in text:
        if isinstance(child.tag, str) and child.tag not in (SVG + "title", SVG + "desc"):
            yield from _pieces(child)
        yield child, "tail"


def _fill_text(text, value):
    """Write the values into a text. Returns whether it has any. A design program can cut {name} into several pieces."""
    pieces = [(element, kind, getattr(element, kind) or "") for element, kind in _pieces(text)]
    whole = "".join(piece for *_, piece in pieces)
    found = [(match.start(), match.end(), " ".join(value(match[1]).split())) for match in FIELD.finditer(whole)]
    if not found:
        return False
    parents = {child: parent for parent in text.iter() for child in parent}
    start = 0
    for element, kind, piece in pieces:
        end, made, at = start + len(piece), [], start
        for first, last, words in found:
            if last <= start or first >= end:
                continue
            made += [whole[at:max(at, first)], words if first >= start else ""]
            at = min(last, end)
        if at > start or made:
            setattr(element, kind, "".join(made) + whole[at:end])
            holder = parents.get(element) if kind == "tail" else element
            while holder is not None:       # places for single letters of {name} do not fit those of the value
                for name in ("x", "y"):
                    if len((holder.get(name) or "").replace(",", " ").split()) > 1:
                        holder.set(name, holder.get(name).replace(",", " ").split()[0])
                for name in ("dx", "dy", "rotate"):
                    if len((holder.get(name) or "").replace(",", " ").split()) > 1:
                        del holder.attrib[name]
                for name in ("textLength", "lengthAdjust"):
                    holder.attrib.pop(name, None)
                holder = parents.get(holder)
        start = end
    return True


def _add_style(element, css):
    old = element.get("style", "").strip().rstrip("; ")
    element.set("style", f"{old};{css}" if old else css)        # nothing after an empty part is read


def _put_photo(parent, element, link, turn):
    """Show a picture in the place of a shape, cut to its outline."""
    if element.tag == SVG + "image":
        element.attrib.pop(XLINK + "href", None)
        element.set("href", link)
        if not element.get("preserveAspectRatio"):
            element.set("preserveAspectRatio", "xMidYMid slice")
        return
    kind = element.tag.removeprefix(SVG)
    size = {name: _length(element.get(name), f"the {kind} for a picture") for name in
            ("x", "y", "width", "height", "cx", "cy", "r", "rx", "ry") if element.get(name, "auto") != "auto"}
    if kind == "rect":
        x, y, width, height = (size.get(name, 0) for name in ("x", "y", "width", "height"))
    else:
        rx, ry = (size.get("r", 0),) * 2 if kind == "circle" else (size.get("rx", 0), size.get("ry", 0))
        x, y, width, height = size.get("cx", 0) - rx, size.get("cy", 0) - ry, 2 * rx, 2 * ry
    if width <= 0 or height <= 0:
        raise ValueError(f"the {kind} for a picture has no size in the design")
    group = ET.Element(SVG + "g", {name: element.get(name) for name in
                                   ("transform", "clip-path", "mask", "filter", "opacity", "display", "visibility", "id")
                                   if element.get(name)})
    outline = f"cw-outline-{turn}"
    clip = ET.SubElement(ET.SubElement(group, SVG + "defs"), SVG + "clipPath", {"id": outline})
    shape = {name: element.get(name) for name in ("x", "y", "width", "height", "cx", "cy", "r", "rx", "ry") if element.get(name)}
    ET.SubElement(clip, element.tag, shape)
    ET.SubElement(group, SVG + "image", {
        "href": link, "x": f"{x:.10g}", "y": f"{y:.10g}", "width": f"{width:.10g}", "height": f"{height:.10g}",
        "preserveAspectRatio": "xMidYMid slice", "clip-path": f"url(#{outline})"})
    # The shape again without its filling: a frame around the picture stays.
    style = [part for part in element.get("style", "").split(";")
             if part.partition(":")[0].strip() in ("opacity", "clip-path", "mask", "filter", "display", "visibility")]
    if style:
        group.set("style", ";".join(style))
    frame = ET.SubElement(group, element.tag, {name: text for name, text in element.attrib.items()
                                               if name not in ("transform", "clip-path", "mask", "filter", "opacity", "id")})
    _add_style(frame, "fill:none" + ";opacity:1;clip-path:none;mask:none;filter:none" * bool(style))
    group.tail = element.tail
    parent[list(parent).index(element)] = group


# ---------------------------------------------------------------- pages

class Printer:
    """Turns SVG pages into pictures or a PDF. It reads the fonts of the computer once."""

    def __init__(self, folder, fonts):
        self.folder, self.source = folder, os.path.join(folder, "pages.typ")
        self.fonts, self.compiler = fonts, None

    def make(self, pages, size, ppi=None, clear=False):
        """`pages` are SVG texts, `size` is (width, height) in pixels of the design. Pictures as a list, or one PDF."""
        for number, page in enumerate(pages):
            with open(os.path.join(self.folder, f"{number}.svg"), "wb") as f:
                f.write(page)
        width, height = (side * 0.75 for side in size)
        with open(self.source, "w", encoding="utf-8") as f:
            f.write(f"#set document(date: none)\n#set page(width: {width:.10f}pt, height: {height:.10f}pt, margin: 0pt"
                    + (", fill: none" if clear else "") + ")\n#set image(width: 100%, height: 100%, fit: \"stretch\")\n"
                    + "#pagebreak()\n".join(f'#image("{number}.svg")\n' for number in range(len(pages))))
        self.compiler = self.compiler or typst.Compiler(self.source, root=self.folder, font_paths=self.fonts)
        made = self.compiler.compile(self.source, **({"format": "png", "ppi": ppi} if ppi else {"format": "pdf"}))
        return made if not ppi or isinstance(made, list) else [made]


def _only(design_root, wanted, solid):
    """The page with nothing but one element, on paper three times as large, to see how far it reaches."""
    def copy(element):
        if element is wanted:
            own = ET.fromstring(ET.tostring(element))
            own.tail = None
            for part in own.iter():         # colours can come from a gradient, which is not on this page
                if solid:
                    part.attrib.pop("class", None)
                    part.attrib.pop("style", None)
                _add_style(part, "fill:black;fill-opacity:1;opacity:1;stroke:none;" + SEEN)
            return own
        if element.tag == SVG + "style":
            return ET.fromstring(ET.tostring(element))
        inside = [made for child in element if isinstance(child.tag, str) and (made := copy(child)) is not None]
        if not any(child.tag != SVG + "style" for child in inside) and element.tag != SVG + "defs":
            return None
        attributes = dict(element.attrib)
        for name in ("opacity", "mask", "filter", "clip-path"):
            attributes.pop(name, None)
        made = ET.Element(element.tag, attributes)
        _add_style(made, "opacity:1;" + SEEN)
        made.extend(inside)
        return made

    root = copy(design_root)
    if root is None:
        return None
    x, y, width, height = (float(part) for part in design_root.get("viewBox").split())
    root.set("viewBox", f"{x - width:.10g} {y - height:.10g} {3 * width:.10g} {3 * height:.10g}")
    root.set("width", f"{3 * float(design_root.get('width')):.10g}")
    root.set("height", f"{3 * float(design_root.get('height')):.10g}")
    return ET.tostring(root)


def _reach(printer, pages, design):
    """The box of what is drawn on each page, in shares of the design from 0 to 1, or None for an empty one."""
    boxes = []
    ppi = 96 * LOOK / max(design.width, design.height)
    for start in range(0, len(pages), AT_ONCE):
        for data in printer.make(pages[start:start + AT_ONCE], (3 * design.width, 3 * design.height), ppi, clear=True):
            with Image.open(io.BytesIO(data)) as image:
                box = image.convert("RGBA").getchannel("A").point(lambda value: 255 * (value > 8)).getbbox()
                wide, tall = image.width / 3, image.height / 3
            boxes.append(box and (box[0] / wide - 1, box[1] / tall - 1, box[2] / wide - 1, box[3] / tall - 1))
    return boxes


def _anchor(text):
    """The point where a text is set."""
    point = [next((element.get(name) for element in text.iter() if (element.get(name) or "").strip()), "0").replace(",", " ").split()[0]
             for name in ("x", "y")]
    return [_length(side, "a text") for side in point]


def _smaller(text, factor):
    """Make a text smaller around the point where it is set, so that it stays on its line."""
    x, y = _anchor(text)
    old = text.get("transform", "")
    text.set("transform", f"{old} translate({x:.10g} {y:.10g}) scale({factor:.6g}) translate({-x:.10g} {-y:.10g})".strip())


def _fit(printer, design, pages, box_of):
    """Make words smaller that run over the edge of the page or out of their box. `pages` are (row, root, filled texts)."""
    waiting = {}
    for number, root, texts in pages:
        for heading, text in texts:
            key = (heading, _only(root, text, solid=False))
            waiting.setdefault(key, []).append((number, root, text))
    jobs, notes = [], []
    for key, places in waiting.items():
        try:
            _anchor(places[0][2])
            jobs.append((key, places))
        except ValueError:
            notes.append(f"Row {places[0][0]}: the size of a text is not checked, as its place is not given in numbers")

    def look(todo, factors=None):
        """How far the words reach at these sizes. Without sizes, how far two letters in their place do."""
        shown = []
        for index, (_, places) in enumerate(todo):
            _, root, text = places[0]
            old = text.get("transform")
            pieces = [] if factors else [(element, kind, getattr(element, kind)) for element, kind in _pieces(text)]
            for turn, (element, kind, words) in enumerate((piece for piece in pieces if (piece[2] or "").strip())):
                setattr(element, kind, "\u00c1g" if not turn or kind == "text" and element.get("y") else "")
            if factors and factors[index] < 1:
                _smaller(text, factors[index])
            shown.append(_only(root, text, solid=False))
            for element, kind, words in pieces:
                setattr(element, kind, words)
            if old is None:
                text.attrib.pop("transform", None)
            else:
                text.set("transform", old)
        return _reach(printer, shown, design)

    def both(limit, box):
        return box and (min(limit[0], box[0]), min(limit[1], box[1]), max(limit[2], box[2]), max(limit[3], box[3])) or limit

    near = 1 / LOOK               # what a measurement can be off

    def inside(box, limit):
        return box is None or (box[0] >= limit[0] - near and box[1] >= limit[1] - near
                               and box[2] <= limit[2] + near and box[3] <= limit[3] + near)

    page = (0.02, 0, 0.98, 1)
    limits = [page] * len(jobs)
    if box_of:
        for index, letters in enumerate(look(jobs)):
            for box in box_of.get(jobs[index][0][0], ()) if letters else ():
                if letters[0] <= box[2] and letters[2] >= box[0] and letters[1] <= box[3] and letters[3] >= box[1]:
                    limits[index] = (box[0], min(box[1], letters[1]), box[2], max(box[3], letters[3]))
                    break                               # further lines can be below the box
    over = [each for each in zip(jobs, limits, look(jobs, [1] * len(jobs))) if not inside(each[2], each[1])]
    # Where even two letters stand out, as by design, longer words may stand out as far.
    over = [(job, both(limit, letters) if limit[0] == page[0] and limit[2] == page[2] else limit, box)
            for (job, limit, box), letters in zip(over, look([job for job, *_ in over]) if over else [])]
    over = [each for each in over if not inside(each[2], each[1])]
    if not over:
        return 0, notes
    todo, full = [job for job, *_ in over], [box for *_, box in over]
    over = [(job, limit) for job, limit, _ in over]
    # Thin letters can be too faint to see at the smallest size: then measure a larger one.
    small, least = [SMALLEST] * len(todo), look(todo, [SMALLEST] * len(todo))
    for size in (0.4, 0.6, 0.8):
        faint = [index for index, box in enumerate(least) if box is None]
        for index, box in zip(faint, look([todo[index] for index in faint], [size] * len(faint)) if faint else ()):
            small[index], least[index] = size, box
    bounds, tight = [], set()
    for (key, places), (_, limit), box in zip(todo, over, least):
        if not inside(box, limit):
            tight.add(len(bounds))
            words = " ".join("".join(places[0][2].itertext()).split())
            notes.append(f"Row {places[0][0]}: there is no room for {words[:60]!r}")
            limit = both(limit, box)
        bounds.append(limit)

    def fitting(index, size, box):
        """The size that just fits. Each side moves evenly with the size, so this one and the smallest tell it."""
        if index in tight or least[index] is None:
            return SMALLEST
        best = size
        for side, sign in enumerate((-1, -1, 1, 1)):
            near_end, large, limit = least[index][side], box[side], bounds[index][side]
            if sign * (large - limit) > 0 and sign * (large - near_end) > 1e-9:
                best = min(best, small[index] + (size - small[index]) * (limit - near_end) / (large - near_end))
        return max(SMALLEST, best)

    sizes = [fitting(index, 1.0, box) for index, box in enumerate(full)]
    wrong = range(len(todo))
    for _ in range(8):              # very long words went on behind what was looked at, so look again
        boxes = look([todo[index] for index in wrong], [sizes[index] for index in wrong])
        wrong = [(index, box) for index, box in zip(wrong, boxes) if not inside(box, bounds[index])]
        for index, box in wrong:
            sizes[index] = max(SMALLEST, 0.995 * fitting(index, sizes[index], box))
        wrong = [index for index, _ in wrong if sizes[index] > SMALLEST]
        if not wrong:
            break
    notes += [f"Row {todo[index][1][0][0]}: some words may still be too long" for index in wrong]
    changed = 0
    for (_, places), factor in zip(todo, sizes):
        for _, _, text in places if factor < 0.99 else ():
            _smaller(text, factor)
            changed += 1
    return changed, notes


def _file_name(words, number, used):
    # Vowel signs, as in Hindi, are no letters for Python.
    kept = (c if c.isalnum() or c in "_.-" or unicodedata.category(c)[0] == "M" else "-" for c in unicodedata.normalize("NFC", words))
    name = re.sub("-{2,}", "-", "".join(kept)).strip("-._")[:80].rstrip("-._") or f"{number:04d}"
    if name.lower().split(".")[0] in RESERVED:
        name = f"card-{name}"
    base, turn = name, 2
    while name.casefold() in used:
        name, turn = f"{base}-{turn}", turn + 1
    used.add(name.casefold())
    return name


def write(template, text, photos, s, out_dir):
    with open(template, "rb") as f:
        data = f.read()
    ET.register_namespace("", SVG[1:-1])
    ET.register_namespace("xlink", XLINK[1:-1])
    design, (head, rows), photos = Design(data), read_rows(text), Photos(photos)
    kind = "pdf" if s.get("format") == "pdf" else "png"
    wide = int(s.get("width") or 0) or max(1, round(design.width))
    tall = max(1, round(wide * design.height / design.width))
    if kind == "png" and wide * tall > MOST_PIXELS:
        raise ValueError(f"{wide} x {tall} pixels is too large for a picture. Choose a smaller width")
    available = typst.Fonts()
    design.use_fonts(available.families())
    places, boxes = design.marks()
    file_name = str(s.get("name") or "").strip() or "{" + head[0] + "}"
    links = {}

    def shelve(link):
        """Pictures wait in files next to the pages: a long list would hold each one a thousand times."""
        match = re.fullmatch(r"\s*data:image/(png|jpe?g);base64,([A-Za-z0-9+/\s]+={0,2}\s*)", link)
        if match and len("".join(match[2].split())) % 4:
            match = None                # damaged: it is left out, as in a browser
        return links.setdefault(link, f"picture-{len(links)}.{match[1]}") if match else link
    for element in design.root.iter(SVG + "image"):
        for name in ("href", XLINK + "href"):
            if element.get(name):
                element.set(name, shelve(element.get(name)))
    whole = ET.tostring(design.root)
    order = {element: index for index, element in enumerate(design.root.iter())}
    places = {order[element]: name for element, name in places.items()}
    for name in [*places.values(), *boxes.values()]:
        _value(name, rows[0], 1, head)              # a heading that the list does not have

    pages, used, names, fields = [], set(), [], 0
    for number, row in enumerate(rows, 1):
        root = ET.fromstring(whole)
        elements = list(root.iter())
        parents = {child: parent for parent in elements for child in parent}
        texts = []
        for element in elements:
            if element.tag == SVG + "text":
                headings = [_plain(name) for name in FIELD.findall("".join(
                    getattr(piece, side) or "" for piece, side in _pieces(element)))]
                if _fill_text(element, lambda name: _value(name, row, number, head)):
                    texts.append((next((name for name in headings if name in boxes.values()), headings[0]), element))
        for index, element in enumerate(elements):
            for name, value in element.attrib.items():
                if index not in places and "{" in value and name not in ("id", "data-name", LABEL, "href", XLINK + "href"):
                    filled = FIELD.sub(lambda match: {"row": str(number), **row}.get(_plain(match[1]), match[0]), value)
                    fields += filled != value
                    if number == 1 and filled == value and FIELD.search(value):
                        design.notes.append(f"The list has no column for {value[:60]} in the design")
                    element.set(name, filled)
        for index, heading in places.items():
            element, picture = elements[index], _value(heading, row, number, head)
            if picture:
                _put_photo(parents[element], element, shelve(photos.link(picture, number)), index)
            elif element.tag == SVG + "image":
                parents[element].remove(element)
        fields += len(texts) + len(places)
        pages.append((number, root, texts))
        names.append(_file_name(FIELD.sub(lambda match: _value(match[1], row, number, head), file_name), number, used))
    if not fields:
        raise ValueError(f"the design has no field to fill. Write a heading in braces into a text, such as {{{head[0]}}}")

    drafts = (ET.tostring(root) for _, root, _ in pages)
    weights = {name.encode(): len(link) * 3 // 4 for link, name in links.items()}
    if weights and sum(weights.get(name, 0) for page in drafts for name in re.findall(rb"picture-\d+\.\w+", page)) > MOST_BYTES:
        raise ValueError("all pages together would hold more than 400 MB of pictures. "
                         "Make the pictures in the design smaller, or split the list")

    out = os.path.join(out_dir, "cards.zip")
    with tempfile.TemporaryDirectory() as folder, zipfile.ZipFile(out, "w") as archive:
        printer, smaller, notes = Printer(folder, available), 0, []
        for link, name in links.items():
            with open(os.path.join(folder, name), "wb") as f:
                f.write(base64.b64decode(link.split(",", 1)[1]))
        if s.get("fit_text", True):
            box_of = {}
            if boxes:
                shapes = [(name, shown) for element, name in boxes.items() if (shown := _only(design.root, element, solid=True))]
                for (name, _), box in zip(shapes, _reach(printer, [shown for _, shown in shapes], design)):
                    if box:
                        box_of.setdefault(name, []).append(box)
            smaller, notes = _fit(printer, design, pages, box_of)

        def store(name, body):
            archive.writestr(zipfile.ZipInfo(name, date_time=STAMP), body, zipfile.ZIP_STORED if name.endswith("png") else zipfile.ZIP_DEFLATED)

        size, finished = (design.width, design.height), [ET.tostring(root) for _, root, _ in pages]
        if kind == "pdf":
            for name, page in zip(names, finished):
                store(name + ".pdf", printer.make([page], size))
        else:
            at_once = max(1, min(AT_ONCE, MOST_PIXELS // (wide * tall)))
            for start in range(0, len(finished), at_once):
                made = printer.make(finished[start:start + at_once], size, 96 * wide / design.width)
                for name, picture in zip(names[start:], made):
                    with Image.open(io.BytesIO(picture)) as image:
                        if image.size != (wide, tall):          # rounded up by a pixel
                            data = io.BytesIO()
                            image.resize((wide, tall), Image.Resampling.LANCZOS).save(data, "PNG")
                            picture = data.getvalue()
                    store(name + ".png", picture)
        store(_file_name("all", 0, used) + ".pdf", printer.make(finished, size))
    props = {"cards": len(rows), "texts_made_smaller": smaller, "bytes": os.path.getsize(out)}
    if kind == "png":
        props |= {"width": wide, "height": tall}
    notes = list(dict.fromkeys(design.notes + notes))
    if notes:
        props["warnings"] = notes[:50]
    return {"archive": {"path": out, "format": "zip", "props": props}}
