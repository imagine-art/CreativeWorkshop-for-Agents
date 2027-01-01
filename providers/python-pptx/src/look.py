"""The look of a deck: our own light or dark theme, or a presentation given as the template."""
import copy
import re

from lxml import etree
from pptx import Presentation
from pptx.enum.shapes import PP_PLACEHOLDER as KIND
from pptx.oxml.ns import qn
from pptx.util import Inches

from stop import Stop

ACCENTS = ("257DE0", "F47230", "00A884", "F2A600", "D9508A", "6A4CE2")
PAPER, INK = "FFFFFF", "1B1F24"
TITLES = (KIND.TITLE, KIND.CENTER_TITLE)
BODIES = (KIND.OBJECT, KIND.BODY, KIND.SUBTITLE)
SMALL = (KIND.DATE, KIND.FOOTER, KIND.SLIDE_NUMBER)


def colour(value):
    found = re.fullmatch(r"#?([0-9a-fA-F]{3}|[0-9a-fA-F]{6})", str(value).strip())
    if not found:
        raise Stop("setting.invalid", f"accent has {value!r}, which is not a colour", "use a hex colour such as #1d4ed8")
    return ("".join(c * 2 for c in found[1]) if len(found[1]) == 3 else found[1]).upper()


def on(back):
    """White or dark, whichever is easier to read on this colour."""
    def light(hexes):
        parts = [int(hexes[i:i + 2], 16) / 255 for i in (0, 2, 4)]
        parts = [part / 12.92 if part <= 0.03928 else ((part + 0.055) / 1.055) ** 2.4 for part in parts]
        return 0.2126 * parts[0] + 0.7152 * parts[1] + 0.0722 * parts[2]

    def contrast(one, other):
        high, low = sorted((light(one), light(other)), reverse=True)
        return (high + 0.05) / (low + 0.05)

    return PAPER if contrast(back, PAPER) >= min(3.0, contrast(back, INK)) else INK


def fill(hexes):
    return etree.fromstring(f'<a:solidFill xmlns:a="{A}"><a:srgbClr val="{hexes}"/></a:solidFill>')


A = "http://schemas.openxmlformats.org/drawingml/2006/main"


class Look:
    def __init__(self, settings, template):
        self.own = template is None
        if self.own:
            self._theme(settings)
        else:
            try:
                self.deck = Presentation(template)
            except Exception as exc:
                raise Stop("template.unreadable", "the template is not a PPTX presentation", "open it in your presentation program and save it as PPTX") from exc
            for entry in list(self.deck.slides._sldIdLst):              # its own slides go, its look stays
                self.deck.part.drop_rel(entry.rId)
                self.deck.slides._sldIdLst.remove(entry)
        self.width, self.height = self.deck.slide_width / 914400, self.deck.slide_height / 914400
        self._layouts()

    # ------------------------------------------------------------ our own theme

    def _theme(self, settings):
        self.deck = deck = Presentation()
        wide = 13.333 if settings.get("shape", "wide") == "wide" else 10.0
        deck.slide_width, deck.slide_height = Inches(wide), Inches(7.5)
        for number in (10, 9, 8, 7, 4):
            deck.slide_layouts.remove(deck.slide_layouts[number])
        master, dark = deck.slide_master, settings.get("theme", "light") == "dark"
        accent = colour(settings.get("accent", "#257de0"))
        part = next(rel.target_part for rel in master.part.rels.values() if rel.reltype.endswith("/theme"))
        theme = etree.fromstring(part.blob)
        scheme = theme.find(f".//{{{A}}}clrScheme")
        colours = {"dk1": INK, "lt1": PAPER, "dk2": "343A42", "lt2": "E8EBEF", "hlink": "7DB5F5" if dark else "1A5FB4", "folHlink": "B9A5F0" if dark else "6A4CA0"}
        colours |= {f"accent{i + 1}": hexes for i, hexes in enumerate((accent,) + tuple(c for c in ACCENTS if c != accent)[:5])}
        for name, hexes in colours.items():
            place = scheme.find(f"{{{A}}}{name}")
            for old in list(place):
                place.remove(old)
            etree.SubElement(place, f"{{{A}}}srgbClr", val=hexes)
        font = str(settings.get("font", "")).strip() or "Arial"
        for latin in theme.iterfind(f".//{{{A}}}fontScheme//{{{A}}}latin"):
            latin.set("typeface", font)
        part._blob = etree.tostring(theme, xml_declaration=True, encoding="UTF-8", standalone=True)
        if dark:
            names = master._element.find(qn("p:clrMap"))
            for name, value in (("bg1", "dk1"), ("tx1", "lt1"), ("bg2", "dk2"), ("tx2", "lt2")):
                names.set(name, value)

        def put(shape, x, y, w, h):
            shape.left, shape.top, shape.width, shape.height = map(Inches, (x, y, w, h))

        inner = wide - 1.2
        for page in [master, *deck.slide_layouts]:
            for shape in page.placeholders:
                kind = shape.placeholder_format.type
                if kind in TITLES:
                    put(shape, 0.6, 0.4, inner, 1.0)
                elif kind == KIND.DATE:
                    shape._element.getparent().remove(shape._element)
                elif kind == KIND.FOOTER:
                    put(shape, 0.6, 6.95, inner * 0.7, 0.35)
                elif kind == KIND.SLIDE_NUMBER:
                    put(shape, wide - 1.6, 6.95, 1.0, 0.35)
                else:
                    put(shape, 0.6, 1.6, inner, 5.2)
        for shape in master.placeholders:
            if shape.placeholder_format.type == KIND.FOOTER:
                for level in shape._element.iter(qn("a:lvl1pPr")):
                    level.set("algn", "l")
        styles = master._element.find(qn("p:txStyles"))
        title = styles.find(qn("p:titleStyle")).find(qn("a:lvl1pPr"))
        title.set("algn", "l")
        title.find(qn("a:defRPr")).set("sz", "3200")
        title.find(qn("a:defRPr")).set("b", "1")
        for level, size in zip(styles.find(qn("p:bodyStyle")), (2400, 2200, 2000, 2000, 2000)):
            level.find(qn("a:defRPr")).set("sz", str(size))
        self._bar(master, 0, 0.55, 0.14, 0.7)

        first, section = deck.slide_layouts[0], deck.slide_layouts[2]
        for page, top, size in ((first, 1.9, 4400), (section, 2.2, 4000)):
            page._element.set("showMasterSp", "0")
            for shape in page.placeholders:
                kind = shape.placeholder_format.type
                if kind in TITLES:
                    put(shape, 0.9, top, wide - 1.8, 1.9)
                    self._style(shape, size, "b", None if page is first else on(accent), True)
                elif kind in BODIES:
                    put(shape, 0.9, top + 2.15, wide - 1.8, 1.7)
                    self._style(shape, 2200, "t", None if page is first else on(accent), False)
                elif kind in SMALL and page is section:
                    for letters in shape._element.iter(qn("a:defRPr"), qn("a:rPr")):
                        letters.append(fill(on(accent)))
        self._bar(first, 0.98, 3.9, 1.2, 0.07)
        back = etree.fromstring(f'<p:bg xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" xmlns:a="{A}"><p:bgPr>'
                                '<a:solidFill><a:schemeClr val="accent1"/></a:solidFill><a:effectLst/></p:bgPr></p:bg>')
        section._element.find(qn("p:cSld")).insert(0, back)

    @staticmethod
    def _bar(page, x, y, w, h):
        """A rectangle in the first accent colour."""
        tree = page.shapes._spTree
        number = max(int(e.get("id")) for e in tree.iter(qn("p:cNvPr"))) + 1
        x, y, w, h = (Inches(v) for v in (x, y, w, h))
        tree.insert(2, etree.fromstring(
            f'<p:sp xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" xmlns:a="{A}"><p:nvSpPr><p:cNvPr id="{number}" name="Accent"/><p:cNvSpPr/><p:nvPr userDrawn="1"/></p:nvSpPr>'
            f'<p:spPr><a:xfrm><a:off x="{x}" y="{y}"/><a:ext cx="{w}" cy="{h}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom>'
            '<a:solidFill><a:schemeClr val="accent1"/></a:solidFill><a:ln><a:noFill/></a:ln></p:spPr></p:sp>'))

    @staticmethod
    def _style(shape, size, anchor, hexes, bold):
        body = shape._element.find(qn("p:txBody"))
        body.find(qn("a:bodyPr")).set("anchor", anchor)
        listed = body.find(qn("a:lstStyle"))
        for old in list(listed):
            listed.remove(old)
        level = etree.SubElement(listed, qn("a:lvl1pPr"), marL="0", indent="0", algn="l")
        etree.SubElement(level, qn("a:buNone"))
        letters = etree.SubElement(level, qn("a:defRPr"), sz=str(size), b="1" if bold else "0", cap="none")
        if hexes:
            letters.append(fill(hexes))

    # ------------------------------------------------------------ layouts

    def _layouts(self):
        """Find the layouts by what they hold, since every template has its own names and order."""
        found = {}
        for layout in self.deck.slide_layouts:
            kinds = [shape.placeholder_format.type for shape in layout.placeholders if shape.placeholder_format.type not in SMALL]
            titles, bodies = sum(kind in TITLES for kind in kinds), sum(kind in BODIES for kind in kinds)
            other = len(kinds) - titles - bodies
            if KIND.SUBTITLE in kinds and titles:
                found.setdefault("first", layout)
            elif layout._element.get("type") == "secHead":
                found.setdefault("section", layout)
            elif titles and not other and bodies < 3:
                found.setdefault(("only", "content", "two")[bodies], layout)
        self.layouts = found
        base = found.get("content") or found.get("only") or next(iter(self.deck.slide_layouts), None)
        if base is None:
            raise Stop("template.no-layouts", "the template has no layouts", "use a presentation with the usual slide layouts")
        for name in ("first", "section", "only", "content", "two"):
            found.setdefault(name, base)
        boxes = {}
        for shape in base.placeholders:
            kind = shape.placeholder_format.type
            boxes.setdefault("title" if kind in TITLES else "body" if kind in BODIES else "small", self.box(shape))
        edge = self.width * 0.045
        self.title_box = boxes.get("title") or (edge, self.height * 0.05, self.width - 2 * edge, self.height * 0.14)
        top, bottom = self.height * 0.22, self.height * 0.9
        gap = self.height * 0.02
        above, below = self.title_box[1] - gap, self.title_box[1] + self.title_box[3] + gap
        if below > top:                                     # a title that stands lower than usual: take the larger space, above or below it
            over, under = (self.height * 0.08, above), (below, bottom)
            space = max(under, over, key=lambda ends: ends[1] - ends[0])
            if space[1] - space[0] > self.height * 0.1:
                top, bottom = space
        self.body_box = boxes.get("body") or (edge, top, self.width - 2 * edge, bottom - top)

    @staticmethod
    def box(shape):
        return tuple(value / 914400 for value in (shape.left, shape.top, shape.width, shape.height))

    def size_of(self, layout, idx, title):
        """The size of the letters that a placeholder has from its layout or the master."""
        kind = TITLES if title else BODIES
        for page in (layout, self.deck.slide_master):
            for shape in page.placeholders:
                if shape.placeholder_format.type in kind and (page is not layout or shape.placeholder_format.idx == idx):
                    size = next((e.get("sz") for e in shape._element.iter(qn("a:defRPr")) if e.get("sz")), None)
                    if size:
                        return int(size) / 100
        styles = self.deck.slide_master._element.find(qn("p:txStyles"))
        level = styles.find(qn("p:titleStyle" if title else "p:bodyStyle")) if styles is not None else None
        size = next((e.get("sz") for e in level.iter(qn("a:defRPr")) if e.get("sz")), None) if level is not None else None
        return int(size) / 100 if size else 32.0

    def has_body(self, name):
        """Whether a layout has a place for words below the title. Some templates have none."""
        return any(shape.placeholder_format.type in BODIES for shape in self.layouts[name].placeholders)

    def add(self, name):
        return self.deck.slides.add_slide(self.layouts[name])

    @staticmethod
    def copy_small(slide, kind, text=None):
        """Put the page number or the footer of the layout onto a slide."""
        for shape in slide.slide_layout.placeholders:
            if shape.placeholder_format.type == kind:
                new = copy.deepcopy(shape._element)
                new.find(qn("p:nvSpPr")).find(qn("p:cNvPr")).set("id", str(max(int(e.get("id")) for e in slide.shapes._spTree.iter(qn("p:cNvPr"))) + 1))
                slide.shapes._spTree.append(new)
                if text is not None:
                    slide.shapes[-1].text_frame.text = text
                return
