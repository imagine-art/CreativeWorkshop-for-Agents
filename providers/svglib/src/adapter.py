"""svglib provider: speaks provider-protocol@1 for vector SVG to PDF conversion."""
import base64
import contextlib
import copy
import importlib.metadata
import io
import json
import os
import re
import sys
import tempfile
import unicodedata

from PIL import ExifTags, Image, ImageOps
from reportlab.graphics import renderPDF
from reportlab.graphics.shapes import DirectDraw, Group, Rect, String, getPointsBounds, getRectsBounds
from reportlab.graphics.transform import inverse, mmult, transformPoints
from reportlab.lib.colors import Color
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfdoc, pdfmetrics
from reportlab.pdfgen import textobject
from reportlab.pdfgen.canvas import Canvas
from svglib import svglib
from svglib.svglib import SvgRenderer, load_svg_file

PROVIDER = "svglib"


class GradientColor(Color):
    """Stands for a gradient wherever ReportLab expects a colour."""

    def __init__(self, gradient, alpha=1):
        super().__init__(0, 0, 0, alpha)
        self.gradient = gradient

    def __eq__(self, other):
        return self is other

    def __ne__(self, other):
        return self is not other

    __hash__ = object.__hash__


def _checked_canvas(missing):
    """Collect unsupported characters only from text drawn on this document's canvas."""
    class CheckedText(textobject.PDFTextObject):
        def _formatText(self, text):
            if isinstance(text, bytes):
                text = text.decode("utf-8")
            font = pdfmetrics.getFont(self._fontname)
            if not getattr(font, "shapable", False):  # shaped text carries a position for every character
                # Do not require a visible glyph for zero-width formatting or emoji presentation.
                text = "".join(" " if unicodedata.category(c) == "Zs" else c for c in text
                               if unicodedata.category(c) != "Cf" and not "\ufe00" <= c <= "\ufe0f")
            if font._dynamicFont:
                missing.update(c for c in text if not font.face.charToGlyph.get(ord(c))
                               and unicodedata.category(c) not in ("Cc", "Cf"))
            elif not font._multiByte:
                for c in set(text) - {"\u25a0"}:
                    (used, code), = pdfmetrics.unicode2T1(c, [font] + font.substitutionFonts)
                    if used is font._notdefFont and code == font._notdefChar:
                        missing.add(c)
            return super()._formatText(text)

    class CheckedCanvas(Canvas):
        text_gradient = None

        def beginText(self, x=0, y=0, direction=None):
            return CheckedText(self, x, y, direction=direction)

        def drawImage(self, image, x, y, width=None, height=None, mask=None, **options):
            # ReportLab leaves out the transparency of a picture unless it is asked for it.
            return super().drawImage(image, x, y, width, height, mask or "auto", **options)

        def drawInlineImage(self, image, x, y, width=None, height=None, **options):
            return self.drawImage(ImageReader(image), x, y, width, height, **options)

        def setStrokeColor(self, color, alpha=None):
            if isinstance(color, GradientColor):
                self._code.append(f"/Pattern CS /{self._pattern(color.gradient)} SCN")
            else:
                super().setStrokeColor(color, alpha)

        def drawString(self, x, y, text, mode=None, **options):
            if not self.text_gradient:
                return super().drawString(x, y, text, mode=mode, **options)
            super().drawString(x, y, text, mode=7, **options)    # 7: paint only inside the letters
            self.transform(*self.text_gradient._transform)
            _paint(self, self.text_gradient, self.text_gradient._rl_colors)

        def _shading(self, gradient, colors):
            _paint(self, gradient, colors)
            return pdfdoc.PDFObjectReference(self._code.pop().split()[0][1:])   # was "/name sh"

        def _pattern(self, gradient):
            """ReportLab only fills an area with a gradient. As a pattern it can colour outlines too."""
            return self._own_resource("Pattern", pdfdoc.PDFDictionary({
                "PatternType": 2, "Shading": self._shading(gradient, gradient._rl_colors),
                "Matrix": pdfdoc.PDFArray(list(mmult(self._currentMatrix, gradient._transform or UNCHANGED)))}))

        def fade(self, gradient, bounds):
            """Let whatever is drawn next inside the bounds shine through as much as the gradient's colours do."""
            opacities = [Color(c.alpha, c.alpha, c.alpha) for c in gradient._rl_colors]
            matrix = " ".join(pdfdoc.fp_str(number) for number in gradient._transform or UNCHANGED)
            mask = pdfdoc.PDFStream(pdfdoc.PDFDictionary({
                "Type": pdfdoc.PDFName("XObject"), "Subtype": pdfdoc.PDFName("Form"), "BBox": pdfdoc.PDFArray(list(bounds)),
                "Group": pdfdoc.PDFDictionary({"S": pdfdoc.PDFName("Transparency"), "CS": pdfdoc.PDFName("DeviceRGB")}),
                "Resources": pdfdoc.PDFDictionary({"Shading": pdfdoc.PDFDictionary({"S": self._shading(gradient, opacities)})})}),
                f"{matrix} cm /S sh")
            name = self._own_resource("ExtGState", pdfdoc.PDFDictionary({"SMask": pdfdoc.PDFDictionary({
                "S": pdfdoc.PDFName("Luminosity"), "G": self._doc.Reference(mask)})}))
            self._code.append(f"/{name} gs")

        def draw_as_one(self, opacity, draw):
            """Let everything that draw() adds shine through together, so that overlapping shapes do not show in each other."""
            start, outer = len(self._code), self._extgstate
            self._extgstate = outer.pushCopy()
            self._extgstate._d = {}    # a PDF starts every group without transparency
            draw()
            self._extgstate = outer
            numbers = [" ".join(map(pdfdoc.fp_str, matrix)) for matrix in (self._currentMatrix, inverse(self._currentMatrix))]
            content = "\n".join([f"{numbers[0]} cm", *self._code[start:]])
            del self._code[start:]
            group = pdfdoc.PDFStream(pdfdoc.PDFDictionary({
                "Type": pdfdoc.PDFName("XObject"), "Subtype": pdfdoc.PDFName("Form"),
                "BBox": pdfdoc.PDFArray([0, 0, *self._pagesize]),
                "Group": pdfdoc.PDFDictionary({"S": pdfdoc.PDFName("Transparency"), "CS": pdfdoc.PDFName("DeviceRGB"), "I": "true"})}),
                pdfdoc.pdfdocEnc(content), [pdfdoc.PDFZCompress] if self._pageCompression else None)
            state = self._own_resource("ExtGState", pdfdoc.PDFDictionary({"ca": opacity, "CA": opacity}))
            # The gradients inside are placed on the page, so the group is too.
            self._code.append(f"q {numbers[1]} cm /{state} gs /{self._own_resource('XObject', group)} Do Q")

        def _own_resource(self, kind, value):
            own = self.__dict__.setdefault("_own", {"Pattern": {}, "ExtGState": {}, "XObject": {}})[kind]
            name = f"Own{len(own)}"
            own[name] = value
            return name

        def _setShadingUsed(self, page):
            """ReportLab fills in the resources of a page here, and has no place for these."""
            super()._setShadingUsed(page)
            check, own = page.check_format, self.__dict__.get("_own", {})

            def check_format(document):
                check(document)
                resources, groups = page.Resources, own.get("XObject")
                if groups:    # a group draws with the resources of its page
                    page.Resources = document.Reference(resources)
                    for group in groups.values():
                        group.dictionary["Resources"] = page.Resources
                    own["XObject"] = {name: document.Reference(group) for name, group in groups.items()}
                for kind, values in own.items():
                    if values:
                        listed = getattr(resources, kind, None)
                        setattr(resources, kind, pdfdoc.PDFDictionary({**(listed.dict if listed else {}), **values}))

            page.check_format = check_format

    return CheckedCanvas


def _require_drawn(missing):
    if missing:
        raise ValueError(f"the PDF fonts cannot draw these characters: {''.join(sorted(missing))!r}. Choose a font-family that has them, or convert the text to paths")


UNCHANGED = (1, 0, 0, 1, 0, 0)


def _paint(canvas, gradient, colors):
    if isinstance(gradient, svglib.LinearGradientShape):
        canvas.linearGradient(gradient._x0, gradient._y0, gradient._x1, gradient._y1, colors, gradient._positions, True)
    else:
        canvas.radialGradient(gradient._cx, gradient._cy, gradient._r, colors, gradient._positions, True)


def _fades(gradient):
    return any(color.alpha != 1 for color in gradient._rl_colors)


def _fill_with_gradient(shape, renderer):
    """svglib ignores the opacity of the colours, and paints the shape black before the gradient."""
    canvas = renderer._canvas
    path = svglib._shape_to_pdf_path(canvas, shape._clip_shape)
    if not path:
        return
    canvas.saveState()
    canvas.clipPath(path, fill=0, stroke=0)
    canvas.setFillAlpha(shape._alpha)
    if _fades(shape):
        canvas.fade(shape, shape.getBounds())
    if shape._transform:
        canvas.transform(*shape._transform)
    _paint(canvas, shape, shape._rl_colors)
    canvas.restoreState()


svglib.LinearGradientShape.drawDirectly = svglib.RadialGradientShape.drawDirectly = _fill_with_gradient


class WithGradient(DirectDraw):
    """Text with a gradient, or an outline whose gradient lets something shine through."""

    def __init__(self, shape, color):
        self._shape, self._gradient = shape, color.gradient

    def getBounds(self):
        return self._shape.getBounds()

    def drawDirectly(self, renderer):
        canvas = renderer._canvas
        canvas.saveState()
        if _fades(self._gradient):
            x0, y0, x1, y1 = _ink_bounds(self._shape)
            room = 10 * getattr(self._shape, "strokeWidth", 0) + getattr(self._shape, "fontSize", 0)    # for sharp corners and accents
            canvas.fade(self._gradient, (x0 - room, y0 - room, x1 + room, y1 + room))
        if isinstance(self._shape, String):
            canvas.text_gradient = self._gradient
        renderer.drawNode(self._shape)
        canvas.text_gradient = None
        canvas.restoreState()


class TextOutline(DirectDraw):
    """Without the limit of SVG, sharp corners of letters such as M become long spikes."""

    def __init__(self, text):
        self._text = text

    def getBounds(self):
        return self._text.getBounds()

    def drawDirectly(self, renderer):
        renderer._canvas.saveState()
        renderer._canvas.setMiterLimit(self._text._miter_limit)
        renderer.drawNode(self._text)
        renderer._canvas.restoreState()


def _separate_paints(group):
    """Draw the outline of text, and whatever lets something shine through, on its own."""
    for i, item in enumerate(group.contents):
        if isinstance(item, Group):
            _separate_paints(item)
        elif isinstance(item, String):
            parts = []
            if isinstance(item.fillColor, GradientColor):
                text = copy.copy(item)
                text.fillColor = Color(0, 0, 0, item.fillColor.alpha)
                parts.append(WithGradient(text, item.fillColor))
            elif item.fillColor:
                parts.append(item)
            outline = getattr(item, "_outline", None)
            if outline and outline.strokeColor and outline.strokeWidth:
                text = copy.copy(item)
                # A String takes these from its dictionary only. 1: draw the outline of the letters
                text.__dict__.update({name: value for name, value in outline.__dict__.items() if name.startswith("stroke")},
                                     fillColor=None, textRenderMode=1)
                parts.insert(0 if item._outline_first else len(parts), TextOutline(text))
            group.contents[i] = Group(*parts)
        elif isinstance(getattr(item, "strokeColor", None), GradientColor) and _fades(item.strokeColor.gradient):
            parts = [WithGradient(item, item.strokeColor)]
            if getattr(item, "fillColor", None):
                inside, item.fillColor = copy.copy(item), None
                inside.strokeColor = None
                parts.insert(0, inside)
            group.contents[i] = Group(*parts)


def _draw_group(renderer, group, draw=renderPDF._PDFRenderer.drawGroup):
    opacity, (a, b, c, d, _, _) = getattr(group, "_opacity", 1), renderer._canvas._currentMatrix
    if opacity == 1 or a * d == b * c:    # flattened to nothing
        return draw(renderer, group)
    renderer._canvas.draw_as_one(opacity, lambda: draw(renderer, group))


renderPDF._PDFRenderer.drawGroup = _draw_group


def _leaves(item, matrix=UNCHANGED):
    """The shapes and texts in an item: the list each one is in, its place in it, and how it is moved."""
    for i, child in enumerate(item.contents):
        if isinstance(child, Group):
            yield from _leaves(child, mmult(matrix, child.transform))
        elif not getattr(child, "isClipPath", 0):
            yield item.contents, i, child, matrix


def _reference(value):
    found = re.match(r"""\s*url\(\s*["']?#([^)"']+)""", value or "")
    return found and found[1].strip()


def _identity_filter(node, value):
    """Only allow SourceGraphic blended normally over a transparent flood.

    The same primitives with different inputs can remove or recolor the
    drawing. Restrict attributes too, since filter regions can clip it.
    """
    ref = re.fullmatch(r"""url\(\s*(["']?)#([^)"']+)\1\s*\)""", value, re.I)
    if not ref:
        return False
    tree = node.etree_element.getroottree()
    filters = tree.xpath("//*[@id=$id]", id=ref[2].strip())
    if len(filters) != 1 or tree.xpath("//*[local-name()='style']"):
        return False
    effect = filters[0]
    steps = [step for step in effect if isinstance(step.tag, str)]
    # svglib marks nodes after applying the stylesheet.
    if effect.tag.rpartition("}")[2] != "filter" or set(effect.attrib) - {"id", "__rules_applied"} or len(steps) != 2:
        return False
    flood, blend = steps
    name = flood.get("result")
    return (flood.tag.rpartition("}")[2] == "feFlood" and not len(flood)
            and name and name not in {"SourceGraphic", "SourceAlpha", "BackgroundImage", "BackgroundAlpha", "FillPaint", "StrokePaint"}
            and dict(flood.attrib) == {"flood-opacity": "0", "result": name}
            and blend.tag.rpartition("}")[2] == "feBlend" and not len(blend)
            and set(blend.attrib) <= {"in", "in2", "mode", "result"}
            and blend.get("in") == "SourceGraphic" and blend.get("in2") == name and blend.get("mode", "normal") == "normal")


def _as_shown(picture):
    """A picture as browsers show it. ReportLab leaves a turned phone photo on its side, and makes 16-bit grays white."""
    picture = ImageOps.exif_transpose(picture)
    if picture.mode.startswith("I;16"):
        picture = picture.convert("I").point(lambda value: (value + 128) / 257).convert("L")
    return svglib._convert_palette_to_rgba(picture)


class Renderer(SvgRenderer):
    """svglib leaves out the outlines of text, gradients in outlines and text, and shadows and other effects, without a warning.

    It also forgets a shape's own transform when it fills it, fills the clip path of a shape that has one, and gives
    the opacity of a group to each shape in it, which then show through each other.
    """

    def __init__(self, *args, **options):
        super().__init__(*args, **options)
        apply_style, self._text_nodes = self.shape_converter.applyStyleOnShape, {}

        def remember_node(shape, node, *more, **options):
            if isinstance(shape, String):
                self._text_nodes[id(shape)] = shape, node
            return apply_style(shape, node, *more, **options)

        self.shape_converter.applyStyleOnShape = remember_node
        self.attrConverter.findOpacity = self._opacity_of_shape

    def xlink_href_target(self, node, group=None):
        """svglib reads only JPEG and PNG among the pictures that are inside the file, and leaves out the others."""
        link = svglib._href_of(node)
        embedded = re.match(r"data:image/(?!svg)[^,]*;base64,", link, re.I)
        if embedded:
            with contextlib.suppress(OSError, SyntaxError, ValueError, Image.DecompressionBombError):    # svglib reports a damaged one
                with Image.open(io.BytesIO(base64.b64decode(link[embedded.end():])), formats=svglib._file_image_formats()) as picture:
                    return _as_shown(picture)
        target = super().xlink_href_target(node, group)
        if isinstance(target, str):         # the path of a picture, which goes into the PDF as it is when nothing has to change
            with Image.open(target) as picture:
                if picture.getexif().get(ExifTags.Base.Orientation) in range(2, 9) or picture.mode.startswith("I;16"):
                    return _as_shown(picture)
        return target

    def _check_effects(self, node):
        self.attrConverter.findAttr(node, "display")    # applies the style sheet to the node
        if self._is_hidden(node):
            return
        for name, default in (("filter", "none"), ("mix-blend-mode", "normal")):
            value = node.attrib.get(name, "").strip()
            if value.lower() in ("", default, "initial", "unset", "inherit"):
                continue
            if name == "filter" and _identity_filter(node, value):
                continue
            raise ValueError(f"the PDF cannot show this SVG's {name} correctly. Use vector.render.raster for a picture instead")

    def _own_opacity(self, node):
        try:
            return self.attrConverter.convertOpacity(node.attrib.get("opacity", "").strip() or "1")
        except ValueError:
            return 1

    def _drawn_as_one(self, node):
        """Whether the opacity of this node is for the finished picture of it, and not for each shape."""
        find = self.attrConverter.findAttr
        find(node, "opacity")    # applies the style sheet to the node
        if not 0 < self._own_opacity(node) < 1:
            return False
        name, parent = svglib.node_name(node), node.parent and svglib.node_name(node.parent)
        if name == "svg":
            return parent != "use"    # svglib renders that one on its own
        if name in ("g", "a", "switch", "use"):
            return True
        # an outline covers half of its own width of the inside
        return name in self.handled_shapes and find(node, "stroke") not in ("", "none") and find(node, "fill") != "none"

    def _opacity_of_shape(self, node):
        opacity = 1
        while node is not None:
            if not self._drawn_as_one(node):
                opacity *= self._own_opacity(node)
            node = node.parent
        return opacity

    def renderSvg(self, node, outermost=False):
        if outermost:    # svglib bypasses renderNode for the root
            self._check_effects(node)
        group = super().renderSvg(node, outermost)
        if outermost and self._drawn_as_one(node):
            group._opacity = self._own_opacity(node)
        return group

    def renderNode(self, node, parent=None):
        self._check_effects(node)
        before = len(parent.contents) if parent is not None else 0
        super().renderNode(node, parent)
        if parent is not None and len(parent.contents) > before and self._drawn_as_one(node):
            group = Group(*parent.contents[before:])
            group._opacity = self._own_opacity(node)
            parent.contents[before:] = [group]

    def _is_hidden(self, node):
        return node is not None and (node.attrib.get("display") == "none" or self._is_hidden(node.parent))

    def _gradient_color(self, bounds, gradient):
        x0, x1, y0, y1 = *sorted(bounds[::2]), *sorted(bounds[1::2])    # a line can start at any end
        if gradient.get("gradientUnits", "objectBoundingBox") == "objectBoundingBox" and (x0 == x1 or y0 == y1):
            return None     # as in browsers: a flat line has no box to stretch the gradient over
        stand_in = Rect(x0, y0, x1 - x0, y1 - y0, fillColor=None)
        painted = super()._apply_gradient_fill(stand_in, gradient)
        # a gradient without any length is its last colour, or nothing
        return stand_in.fillColor if painted is stand_in else GradientColor(painted.contents[0])

    def _style_text(self, node, item):
        """Every piece of text is turned upright on its own. The gradient runs through all of them."""
        own = Group()
        self.shape_converter.applyTransformOnGroup(self.attrConverter.getTransform(node), own)
        if own.transform[0] * own.transform[3] == own.transform[1] * own.transform[2]:
            return
        pieces = [(piece, mmult(inverse(own.transform), matrix)) for _, _, piece, matrix in _leaves(Group(item))]
        bounds = getRectsBounds([Group(piece, transform=matrix).getBounds() for piece, matrix in pieces]) if pieces else None
        for piece, matrix in pieces:
            _, styled = self._text_nodes.get(id(piece), (piece, node))
            piece._outline = Rect(0, 0, 1, 1)
            self.shape_converter.applyStyleOnShape(piece._outline, styled)
            find = self.attrConverter.findAttr
            order = find(styled, "paint-order").split()
            piece._outline_first = "stroke" in order and "fill" not in order[:order.index("stroke")]
            limit = re.fullmatch(r"\d+\.?\d*|\.\d+", find(styled, "stroke-miterlimit"))
            piece._miter_limit = max(1, float(limit[0])) if limit else 4
            gradient = self._resolve_gradient(_reference(find(styled, "stroke")))
            stops = gradient["stops"] if gradient else ()
            visible = self.attrConverter.convertOpacity(find(styled, "stroke-opacity") or "1") * self.attrConverter.findOpacity(styled)
            if len(stops) > 1 and visible and piece._outline.strokeWidth:
                raise ValueError("not every PDF viewer can show a gradient in the outline of text. Run vector.text.to-path first")
            if len(stops) == 1:
                svglib._set_stroke(piece._outline, stops[0][1])
            gradient = self._resolve_gradient(_reference(self.attrConverter.findAttr(styled, "fill")))
            if gradient and gradient["stops"]:
                piece.fillColor = self._gradient_color(bounds, gradient)
                if isinstance(piece.fillColor, GradientColor):
                    moved = copy.copy(piece.fillColor.gradient)
                    moved._transform = mmult(inverse(matrix), moved._transform or UNCHANGED)
                    opacity = self.attrConverter.convertOpacity(self.attrConverter.findAttr(styled, "fill-opacity") or "1")
                    piece.fillColor = GradientColor(moved, opacity * self.attrConverter.findOpacity(styled))

    def _apply_solid_stroke(self, node, item):
        super()._apply_solid_stroke(node, item)
        shapes = [shape for _, _, shape, _ in _leaves(Group(item))]
        if any(isinstance(shape, String) for shape in shapes):
            return self._style_text(node, item)
        gradient = self._resolve_gradient(_reference(self.attrConverter.findAttr(node, "stroke")))
        if gradient and len(gradient["stops"]) > 1:
            if len(shapes) == 2:    # svglib draws the inside of an open line as a closed copy without an outline
                del shapes[0]
            for shape in shapes:
                if getattr(shape, "strokeWidth", 0) and shape.getBounds():
                    color = self._gradient_color(shape.getBounds(), gradient)
                    if color:
                        svglib._set_stroke(shape, color)

    def _apply_gradient_fill(self, item, gradient):
        whole = Group(item)
        for contents, i, shape, _ in _leaves(whole):
            if svglib._find_clip_shape(shape):
                contents[i] = super()._apply_gradient_fill(shape, gradient)
                break
        return whole.contents[0]


svglib.SvgRenderer = Renderer    # also for an SVG inside the SVG


def _clear_fill(item, clear=svglib._clear_fill):
    """svglib does this before it paints a gradient. Text already has its colours."""
    if not any(isinstance(shape, String) for _, _, shape, _ in _leaves(Group(item))):
        clear(item)


svglib._clear_fill = _clear_fill


def _ink_bounds(shape):
    """ReportLab's geometric bounds omit strokes, leaving a horizontal line with no height."""
    if isinstance(shape, Group):
        bounds = getRectsBounds([_ink_bounds(child) for child in shape.contents])
        if bounds is None:
            return None
        x0, y0, x1, y1 = bounds
        corners = [(x0, y0), (x0, y1), (x1, y0), (x1, y1)]
        return getPointsBounds(transformPoints(shape.transform, corners))
    bounds = shape.getBounds()
    shape = getattr(shape, "_outline", shape)
    if bounds and getattr(shape, "strokeColor", None):
        # Lines can list their endpoints in either order.
        x0, y0, x1, y1 = bounds
        pad = shape.strokeWidth / 2
        return min(x0, x1) - pad, min(y0, y1) - pad, max(x0, x1) + pad, max(y0, y1) + pad
    return bounds


def _size_to_content(drawing):
    """Fit only the missing axes, keeping any space before the artwork."""
    left, bottom, right, top = _ink_bounds(drawing) or (0, 0, 0, 0)
    # PDF coordinates point up. With no height, svglib puts the SVG origin at y=0.
    dx = 0 if drawing.width else -min(0, left)
    dy = 0 if drawing.height else -bottom
    width = drawing.width or right + dx
    height = drawing.height or max(0, top) + dy
    if width <= 0 or height <= 0:
        raise ValueError("SVG has no size and no measurable artwork. Add width and height or a viewBox.")
    drawing.translate(dx, dy)
    drawing.width, drawing.height = width, height


def _covers(mask, root):
    """Design tools wrap whole pictures in a mask that is just a box around everything, which hides nothing."""
    shapes = [el for el in mask.iter() if el is not mask and isinstance(el.tag, str)]
    axes = ("x", "y", "width", "height")

    def covers_canvas(element):
        left, top, width, height = (float(element.get(key, 0)) for key in axes)
        return left <= x and top <= y and left + width >= x + w and top + height >= y + h

    try:
        x, y, w, h = map(float, (root.get("viewBox") or f"0 0 {root.get('width')} {root.get('height')}").replace(",", " ").split())
        box, = shapes
        if not covers_canvas(box):
            return False
        if any(key in mask.attrib for key in axes):
            if mask.get("maskUnits") != "userSpaceOnUse" or not covers_canvas(mask):
                return False
    except ValueError:
        return False
    # A full-size black rectangle hides everything in a luminance mask. Only a plain,
    # opaque white rectangle with no further clipping can safely be ignored.
    if (set(mask.attrib) - {"id", "maskUnits", "maskContentUnits", *axes}
            or mask.get("maskContentUnits", "userSpaceOnUse") != "userSpaceOnUse"
            or set(box.attrib) - {"id", "fill", *axes}
            or any(isinstance(el.tag, str) and el.tag.endswith("}style") for el in root.iter())):
        return False
    return box.tag.endswith("}rect") and box.get("fill", "").strip().lower() in ("white", "#fff", "#ffffff")


def _require_supported(root):
    """Patterns come out blank, masks show what they should hide, and arrowheads disappear, all without a warning."""
    elements = [el for el in root.iter() if isinstance(el.tag, str)]
    styles = [text for el in elements for text in (*el.attrib.values(), el.text if el.tag.endswith("}style") else "")]
    used = set(re.findall(r"""url\(\s*["']?#([^)"']+)""", " ".join(text or "" for text in styles)))
    kinds = {el.tag.rpartition("}")[2] for el in elements if el.get("id") in used
             and not (el.tag.endswith("}mask") and _covers(el, root))}
    if "marker" in kinds:
        raise ValueError("line markers such as arrowheads would be missing from the PDF. "
                         "Run vector.svg.normalize first to turn them into shapes")
    if kinds & {"pattern", "mask"}:
        raise ValueError(f"the PDF cannot show this SVG's {' and '.join(sorted(kinds & {'pattern', 'mask'}))} correctly. "
                         "Use vector.render.raster for a picture instead")


def convert_pdf(inp, s, out_dir):
    root = load_svg_file(inp)
    if root is None:
        raise ValueError("could not parse SVG file")
    _require_supported(root)
    if root.get("viewBox"):
        # svglib has nothing to take a percentage of, so "100%" becomes 100px; let the viewBox set the size
        for name in ("width", "height"):
            if root.get(name, "").strip().endswith("%"):
                del root.attrib[name]
    drawing = Renderer(inp).render(root)
    if not (drawing.width and drawing.height):
        _size_to_content(drawing)
    _separate_paints(drawing)
    out = os.path.join(out_dir, "vector.pdf")
    missing = set()
    with tempfile.TemporaryDirectory(dir=out_dir) as tmp:
        staged = os.path.join(tmp, "document.pdf")
        # invariant: the same date and ID every time, not the current time and a random ID
        renderPDF.drawToFile(drawing, staged, canvasMaker=_checked_canvas(missing), invariant=1)
        _require_drawn(missing)
        os.replace(staged, out)
    return {"document": {"path": out, "format": "pdf",
                         "props": {"format": "pdf", "width": round(float(drawing.width), 2),
                                   "height": round(float(drawing.height), 2),
                                   "bytes": os.path.getsize(out)}}}


def invoke(params):
    cap = params["capability"].split("@")[0]
    if cap != "vector.convert.pdf":
        raise LookupError(cap)
    return {"outputs": convert_pdf(params["inputs"]["vector"]["path"],
                                   params.get("settings") or {}, params["output_dir"])}


def describe(_params):
    try:
        ver = importlib.metadata.version("svglib")
    except Exception:
        ver = "2.6.0"
    return {"provider": PROVIDER, "upstream_version": ver,
            "bindings": ["vector.convert.pdf@1"]}


METHODS = {"describe": describe, "invoke": invoke}


def _error(request_id, code, message, fix):
    return {"jsonrpc": "2.0", "id": request_id,
            "error": {"code": -32000, "message": message,
                      "data": {"code": code, "message": message, "fix": fix}}}


def main():
    for line in sys.stdin:
        if not line.strip():
            continue
        req = json.loads(line)
        rid = req.get("id")
        method = METHODS.get(req.get("method"))
        try:
            if method is None:
                resp = _error(rid, "protocol.unknown-method", f"unknown method {req.get('method')!r}", "use describe or invoke")
            else:
                resp = {"jsonrpc": "2.0", "id": rid, "result": method(req.get("params") or {})}
        except LookupError as exc:
            resp = _error(rid, "provider.unsupported", f"svglib does not implement {exc}", "check machine.yaml bindings")
        except Exception as exc:
            resp = _error(rid, "provider.failed", f"{type(exc).__name__}: {exc}", "check that the input is a valid SVG")
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
