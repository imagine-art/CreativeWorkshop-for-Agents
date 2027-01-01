"""xhtml2pdf provider: speaks provider-protocol@1 for HTML and CSS to PDF conversion."""
import base64
import codecs
import importlib.metadata
import io
import itertools
import json
import logging
import os
import re
import sys
import tempfile
import threading
import unicodedata
from urllib.parse import urlsplit

from PIL import Image
from reportlab import rl_config
from reportlab.lib.fonts import addMapping
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import textobject
from reportlab.platypus import paragraph
from reportlab.platypus.flowables import Flowable
from xhtml2pdf import context, files, parser, pisa, reportlab_paragraph, tags, xhtml2pdf_reportlab
from xhtml2pdf.config.resources import ResourceAccessPolicy
from xhtml2pdf.default import DEFAULT_CSS, DEFAULT_FONT
from xhtml2pdf.util import getSize, shape_frag_text

logging.getLogger("xhtml2pdf").setLevel(logging.ERROR)
# ReportLab writes the current time and a random ID into every PDF unless asked for repeatable output.
rl_config.invariant = 1

PROVIDER = "xhtml2pdf"

# The renderer knows the elements of HTML 4. It ran later ones together in one line, and printed what a page hides.
CSS = DEFAULT_CSS + """
article, aside, details, dialog, figcaption, figure, footer, header, hgroup, legend, main, nav, search, section, summary {
    display: block;
}
figure { margin: 1em 0; }
[hidden], template, datalist { display: none; }
"""


# xhtml2pdf selects its printed-page canvas internally. Limit the override to one build.
_RENDER_LOCK = threading.RLock()
_MARKED_CANVAS = xhtml2pdf_reportlab.MarkedCanvas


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

    class CheckedCanvas(_MARKED_CANVAS):
        def beginText(self, x=0, y=0, direction=None):
            return CheckedText(self, x, y, direction=direction)

    return CheckedCanvas


# Family: its files for regular, bold, italic and bold italic text. The first that has a letter draws it.
_FALLBACK = {
    "cw-sans": ("NotoSans-Regular", "NotoSans-Bold", "NotoSans-Italic", "NotoSans-BoldItalic"),
    "cw-arabic": ("NotoSansArabic-Regular", "NotoSansArabic-Bold") * 2,
    "cw-hebrew": ("NotoSansHebrew-Regular", "NotoSansHebrew-Bold") * 2,
    "cw-cjk": ("DroidSansFallbackFull",) * 4,
    "cw-korean": ("NanumGothic-Regular",) * 4,
}
_BUILT_IN = {name for name in DEFAULT_FONT.values() if not name.startswith("Courier")}


def _load_fallback():
    folder = os.environ.get("CW_FILES_DIR") or os.path.join(sys.prefix, "files")
    for family, faces in _FALLBACK.items():
        for style, face in enumerate(faces):
            if face not in pdfmetrics.getRegisteredFontNames():
                pdfmetrics.registerFont(TTFont(face, os.path.join(folder, "font", face + ".ttf")))
            addMapping(family, style & 1, style >> 1, face)


_EAST_ASIAN = re.compile("[\u1100-\u11ff\u2e80-\ua4cf\ua960-\ua97f\uac00-\ud7ff\uf900-\ufaff\uff00-\uffef\U00020000-\U0003ffff]")


def _text_methods(more_fonts):
    """How the renderer sets text, with what it leaves to the author of the page."""
    find_fonts, style_of, append = (vars(context.pisaContext)[name] for name in ("getFontNames", "toParagraphStyle", "_appendFrag"))

    def fonts(self, wanted):
        """The built-in fonts are replaced for the whole text, or a word like Zażółć would mix two of them.
        The page's own fonts still come first, and so does Courier, which keeps columns of code in line."""
        return [name for name in find_fonts(self, wanted) if name not in _BUILT_IN] + [*_FALLBACK, "symbol", "zapfdingbats"]

    def style(self, first):
        """Chinese, Japanese and Korean lines may end between any two letters. Without spaces, a long one ran off the page."""
        made = style_of(self, first)
        if any(isinstance(getattr(frag, "text", ""), str) and _EAST_ASIAN.search(getattr(frag, "text", "")) for frag in self.fragList):
            made.wordWrap = "CJK"
        return made

    def add(self, frag):
        """Arabic letters were only joined in text whose spaces may collapse."""
        if isinstance(getattr(frag, "text", None), str) and frag.whiteSpace in ("pre", "pre-wrap", "pre-line", "nowrap"):
            frag.text = shape_frag_text(frag.text) or frag.text
        append(self, frag)

    return {"toParagraphStyle": style, "_appendFrag": add, **({"getFontNames": fonts} if more_fonts else {})}


def _split_pages(split):
    """The renderer puts a space between the lines of a paragraph that goes on to the next page. Lines that end between
    any two letters have none there, and the longer text no longer fitted the page."""
    def pieces(made, start, stop):
        if not getattr(made, "any_letter", False):
            return split(made, start, stop)
        return [word for line in made.lines[start:stop] for word in line.words]
    return pieces


def _break_lines(*args):
    made = paragraph.cjkFragSplit(*args)
    made.any_letter = True
    return made


def _require_drawn(missing):
    if missing:
        raise ValueError(f"the PDF fonts cannot draw these characters: {''.join(sorted(missing))!r}. Remove them, or embed a font that has them with @font-face and a data:font/ttf URL")


class MissingResource(ValueError):
    """The PDF would lose an image or styling that the page uses."""


def _is_required(uri):
    if not uri or uri.startswith("#"):
        return False
    link = urlsplit(uri)
    # A font has a fallback, and characters the fallback cannot draw are refused separately.
    return link.hostname != "fonts.googleapis.com" and not link.path.lower().endswith(
        (".ttf", ".otf", ".ttc", ".woff", ".woff2", ".eot", ".pfb"))


def _checked_files(unloaded):
    """Collect the files a page uses that could not be loaded. The renderer only logs them."""
    def get_file(uri, *args, **kwargs):
        uri = str(uri).strip()
        if uri[:5].lower() == "data:":
            uri = "data:" + uri[5:]     # the renderer knows only the lowercase spelling
        file = files.getFile(uri, *args, **kwargs)
        load = file.instance.get_data

        def get_data():
            data = load()
            if data is None and _is_required(uri):
                unloaded[uri] = None
            return data

        file.instance.get_data = get_data
        return file

    return get_file


def _href(node):
    return node.getAttribute("href") or node.getAttribute("xlink:href")


def _svg_tag(undrawn):
    """Draws <svg> elements as the images they would be in files of their own. The renderer only prints their labels."""
    shared = {}

    def complete(svg, c):
        """Bring in what the drawing uses from the rest of the page."""
        page = svg.ownerDocument
        svg.setAttribute("xmlns", "http://www.w3.org/2000/svg")
        svg.setAttribute("xmlns:xlink", "http://www.w3.org/1999/xlink")
        styles = "".join(child.data for style in page.getElementsByTagName("style")
                         for child in style.childNodes if child.nodeType == child.TEXT_NODE)
        if styles:
            style = page.createElement("style")
            style.appendChild(page.createTextNode(styles))
            svg.insertBefore(style, svg.firstChild)
        own = {node.getAttribute("id") for node in svg.getElementsByTagName("*")}
        uses = svg.getElementsByTagName("use")
        while uses:
            link = _href(uses.pop())
            target = shared.get(link[1:]) if link.startswith("#") else None
            if link[1:] in own:
                continue
            if target is None:
                undrawn.add(f"<use> {link}")
                return False
                continue
            defs = page.createElement("defs")
            defs.appendChild(target.cloneNode(True))
            svg.insertBefore(defs, svg.firstChild)
            own.update(node.getAttribute("id") for node in defs.getElementsByTagName("*"))
            uses += defs.getElementsByTagName("use")
        for image in svg.getElementsByTagName("image"):
            data = c.getFile(_href(image)).getData()
            if not data:
                image.parentNode.removeChild(image)
            else:
                png = io.BytesIO()
                with Image.open(io.BytesIO(data)) as im:
                    im.convert("RGBA").save(png, "PNG")
                image.setAttribute("xlink:href", "data:image/png;base64," + base64.b64encode(png.getvalue()).decode())
                if image.hasAttribute("href"):
                    image.removeAttribute("href")

        return True

    class InlineSvg(tags.pisaTag):
        def start(self, c):
            svg = self.node
            if not shared:
                shared.update((node.getAttribute("id"), node.cloneNode(True)) for drawing in svg.ownerDocument.getElementsByTagName("svg")
                              for node in drawing.getElementsByTagName("*") if node.hasAttribute("id"))
            # A zero-size drawing only holds definitions for others.
            if "0" not in (svg.getAttribute("width").strip(), svg.getAttribute("height").strip()):
                self.draw(svg, c)
            while svg.firstChild:       # its labels are not page text
                svg.removeChild(svg.firstChild)

        def draw(self, svg, c):
            if svg.getElementsByTagName("foreignObject"):       # HTML inside a drawing
                undrawn.add("<foreignObject>")
                return
            try:
                if not complete(svg, c):
                    return
                color = c.frag.textColor.hexval().replace("0x", "#") if c.frag.textColor else "#000000"
                # Replace paint values only. Labels and IDs may literally contain "currentColor".
                paint = re.compile(r"((?:^|[;{])\s*(?:fill|stroke|stop-color|color)\s*:)\s*currentcolor\b", re.I)
                for node in [svg, *svg.getElementsByTagName("*")]:
                    for attr in ("fill", "stroke", "color", "stop-color"):
                        if node.getAttribute(attr).strip().lower() == "currentcolor":
                            node.setAttribute(attr, color)
                    if node.hasAttribute("style"):
                        node.setAttribute("style", paint.sub(r"\g<1>" + color, node.getAttribute("style")))
                    if node.tagName == "style":
                        for child in node.childNodes:
                            if child.nodeType == child.TEXT_NODE:
                                child.data = paint.sub(r"\g<1>" + color, child.data)
                data = svg.toxml().encode("utf-8")
                drawing = xhtml2pdf_reportlab.svg2rlg(io.BytesIO(data), resolve_entities=False)
                if drawing is None:
                    raise ValueError("unreadable drawing")
            except Exception:
                undrawn.add("<svg>")
                return
            if not drawing.width or not drawing.height:
                return
            # The renderer would size the drawing by its contents and distort it.
            width, height = (getSize(size or 0) for size in (c.frag.width, c.frag.height))
            if not width and not height:    # percentages count as unset
                width = drawing.width
            c.frag.width = width or height * drawing.width / drawing.height
            c.frag.height = height or width * drawing.height / drawing.width
            source = c.getFile("data:image/svg+xml;base64," + base64.b64encode(data).decode())
            tags.pisaTagIMG(svg, parser.AttrContainer(src=source, align=None, width=None, height=None)).start(c)

    return InlineSvg


class _Radio(Flowable):
    def __init__(self, chosen):
        super().__init__()
        self.width = self.height = 10
        self.chosen = chosen

    def draw(self):
        self.canv.circle(5, 5, 4.5)
        if self.chosen:
            self.canv.circle(5, 5, 2.5, fill=1)


class _TextareaField(xhtml2pdf_reportlab.PmlInput):
    def __init__(self, name, rows, cols, value, line_height):
        self.requested_width = max(1, cols) * 5
        self.requested_height = max(1, rows) * 15
        self.line_height = line_height
        super().__init__(name, width=self.requested_width, height=self.requested_height,
                         default=value, multiline=int(rows > 1))

    def wrap(self, available_width, available_height):
        frame = getattr(self, "_frame", None)
        if frame is None:
            frame = getattr(getattr(self.canv, "_doctemplate", None), "frame", None)
        # Leave room for the paragraph that holds the inline field.
        if frame:
            available_width = min(available_width, frame._aW)
            available_height = max(1, frame._aH - self.line_height)
        self.width = min(self.requested_width, available_width)
        self.height = min(self.requested_height, available_height)
        return super().wrap(available_width, available_height)


def _form_tags():
    """Draws the fields of a form as they are filled in on the page.

    The renderer ticks a checkbox when it has a value, not when it is checked, and skips fields without a name.
    """
    numbers = itertools.count(1)
    reserved = None

    def named(tag):
        nonlocal reserved
        if tag.attr.name:
            return
        if reserved is None:
            document = tag.node.ownerDocument
            reserved = {node.getAttribute("name") for kind in ("input", "textarea", "select")
                        for node in document.getElementsByTagName(kind)}
        name = f"unnamed-field-{next(numbers)}"
        while name in reserved:
            name = f"unnamed-field-{next(numbers)}"
        tag.attr["name"] = name

    class Input(tags.pisaTagINPUT):
        def end(self, c):
            kind = self.node.getAttribute("type").strip().lower()
            if kind in ("submit", "button", "reset"):
                c.addFrag(f" {self.node.getAttribute('value')} ")
                return
            if kind in ("file", "image") or kind == "hidden" and not self.attr.name:
                return
            checked = self.node.hasAttribute("checked")
            if kind == "radio":
                c.addPara()
                c.addStory(_Radio(checked))
                c.addPara()
                return
            if kind == "checkbox":
                self.attr["value"] = "Yes" if checked else ""
            elif kind == "password":
                self.attr["value"] = "*" * len(self.node.getAttribute("value"))
            named(self)
            super().end(c)

    class TextArea(tags.pisaTagTEXTAREA):
        def end(self, c):
            named(self)
            super().end(c)

        def _render(self, c, attr):
            c.addStory(_TextareaField(attr.name, int(attr.rows), int(attr.cols), tags.nodeText(self.node),
                                      max(15, c.frag.fontSize)))

    class Select(tags.pisaTagSELECT):
        def end(self, c):
            named(self)
            super().end(c)

    return {"pisaTagINPUT": Input, "pisaTagTEXTAREA": TextArea, "pisaTagSELECT": Select}


def _undrawn_tag(undrawn):
    """Stands in for elements the renderer skips. It is only created for those the page displays."""
    class Undrawn(tags.pisaTag):
        def start(self, _context):
            undrawn.add(f"<{self.node.tagName}>")

    return Undrawn


def _require_resources(missing, undrawn, log):
    if undrawn:
        raise MissingResource(f"conversion stopped because these elements would be missing from the PDF: {', '.join(sorted(undrawn))}")
    if missing:
        names = ", ".join(uri if len(uri) <= 100 else uri[:97] + "..." for uri in list(missing)[:5])
        more = f" and {len(missing) - 5} more" if len(missing) > 5 else ""
        raise MissingResource(f"conversion stopped because these files could not be loaded and would be missing from the PDF: {names}{more}")
    if any(message.startswith(("Cannot identify image", "Error in handling image"))
           for _, _, message, _ in log):
        raise MissingResource("conversion stopped because an image on the page cannot be read")


_CHARSET = re.compile(rb"""<meta[^>]+charset\s*=\s*["']?\s*([\w.:-]+)""", re.I)


def _read_page(path, encoding):
    """The text of a page. Prefer a byte-order mark, an explicit legacy encoding, valid UTF-8, then the declared charset."""
    with open(path, "rb") as f:
        data = f.read()
    if data.startswith(codecs.BOM_UTF8):
        return data.decode("utf-8-sig", "replace")
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return data.decode("utf-16", "replace")
    try:
        name = codecs.lookup(encoding).name
    except LookupError:  # would otherwise be reported as an unimplemented capability
        raise ValueError(f"unknown encoding {encoding!r}, use a name such as utf-8, utf-16 or latin-1") from None
    if name != "utf-8":
        return data.decode(name, "replace")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        pass
    declared = _CHARSET.search(data[:4096])
    try:
        name = codecs.lookup(declared[1].decode("ascii")).name if declared else "cp1252"
        # Pages that name Latin-1 or ASCII are read as Windows-1252, which adds curly quotes and the euro sign.
        return data.decode("cp1252" if name in ("iso8859-1", "ascii") else name, "replace")
    except LookupError:
        return data.decode("cp1252", "replace")


# Every document format arrives here as a Document. Read as HTML, the others gave pages of file code.
_CONTAINERS = {b"%PDF-": "a PDF", b"PK\x03\x04": "a zipped document such as DOCX, ODT or EPUB",
               b"{\\rtf": "an RTF document", b"\xd0\xcf\x11\xe0": "an old Office document"}
_MARKUP = {".md": "Markdown", ".markdown": "Markdown", ".rst": "reStructuredText", ".tex": "LaTeX", ".typ": "Typst"}


class NotHtml(ValueError):
    """The input is a document of another kind."""

    def __init__(self, kind, fix):
        super().__init__(f"this is {kind}, not an HTML page")
        self.fix = fix


def _require_html(path):
    with open(path, "rb") as f:
        head = f.read(8)
    for magic, kind in _CONTAINERS.items():
        if head.startswith(magic):
            fix = "it is already a PDF" if magic == b"%PDF-" else "convert it to HTML first, then try again"
            raise NotHtml(kind, fix)
    ending = os.path.splitext(path)[1].lower()
    if ending in _MARKUP:
        fix = "run recipes/document/convert/markdown-to-pdf.yaml" if _MARKUP[ending] == "Markdown" else "convert it to HTML first, then try again"
        raise NotHtml(f"{_MARKUP[ending]}", fix)


def html_to_pdf(inp, s, out_dir):
    _require_html(inp)
    enc = str(s.get("encoding", "utf-8")).strip() or "utf-8"
    html_text = _read_page(inp, enc)
    out = os.path.join(out_dir, "document.pdf")
    with tempfile.TemporaryDirectory(dir=out_dir) as tmp:
        staged = os.path.join(tmp, "document.pdf")
        # Pages that need no other fonts stay as they are.
        if missing := _render(html_text, staged):
            missing = _render(html_text, staged, more_fonts=True)
        _require_drawn(missing)
        os.replace(staged, out)
    return {"document": {"path": out, "format": "pdf",
                         "props": {"format": "pdf", "bytes": os.path.getsize(out)}}}


def _render(html_text, staged, more_fonts=False):
    """Write the PDF and return the characters that its fonts lack."""
    missing, unloaded, undrawn = set(), {}, set()
    with open(staged, "wb") as dst, _RENDER_LOCK:
        original = xhtml2pdf_reportlab.MarkedCanvas
        form = _form_tags()
        plain_form = {name: vars(parser)[name] for name in form}
        if more_fonts:
            _load_fallback()
        text = _text_methods(more_fonts)
        plain_text = {name: vars(context.pisaContext)[name] for name in text}
        split, compare, cut = reportlab_paragraph.cjkFragSplit, paragraph.sameFrag, reportlab_paragraph._split_blParaHard
        try:
            # ReportLab keeps explicit breaks and whole words. The renderer also
            # compares background colors when deciding which fragments can join.
            reportlab_paragraph.cjkFragSplit = _break_lines
            reportlab_paragraph._split_blParaHard = _split_pages(cut)
            paragraph.sameFrag = reportlab_paragraph._sameFrag
            for name, method in text.items():
                setattr(context.pisaContext, name, method)
            xhtml2pdf_reportlab.MarkedCanvas = _checked_canvas(missing)
            context.getFile = _checked_files(unloaded)
            parser.pisaTagSVG = _svg_tag(undrawn)
            vars(parser).update(form)
            parser.pisaTagOBJECT = parser.pisaTagEMBED = _undrawn_tag(undrawn)
            policy = ResourceAccessPolicy(allow_remote=False, base_dir=None)
            status = pisa.CreatePDF(html_text, dest=dst, encoding="utf-8", resource_policy=policy, default_css=CSS)
        finally:
            reportlab_paragraph.cjkFragSplit = split
            reportlab_paragraph._split_blParaHard = cut
            paragraph.sameFrag = compare
            for name, method in plain_text.items():
                setattr(context.pisaContext, name, method)
            xhtml2pdf_reportlab.MarkedCanvas = original
            context.getFile = files.getFile
            vars(parser).update(plain_form)
            for name in ("pisaTagSVG", "pisaTagOBJECT", "pisaTagEMBED"):
                vars(parser).pop(name, None)
    if status.err:
        raise RuntimeError(f"HTML to PDF rendering reported {status.err} error(s)")
    _require_resources(unloaded, undrawn, status.log)
    return missing


def invoke(params):
    cap = params["capability"].split("@")[0]
    if cap != "document.convert.html-to-pdf":
        raise LookupError(cap)
    return {"outputs": html_to_pdf(params["inputs"]["document"]["path"],
                                   params.get("settings") or {}, params["output_dir"])}


def describe(_params):
    try:
        ver = importlib.metadata.version("xhtml2pdf")
    except Exception:
        ver = "0.2.29"
    return {"provider": PROVIDER, "upstream_version": ver,
            "bindings": ["document.convert.html-to-pdf@1"]}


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
        except NotHtml as exc:
            resp = _error(rid, "input.unsupported", str(exc), exc.fix)
        except MissingResource as exc:
            resp = _error(rid, "provider.failed", str(exc),
                          "embed images as <img> tags with data: URLs and paste stylesheets into a <style> tag, or remove the links, then try again")
        except LookupError as exc:
            resp = _error(rid, "provider.unsupported", f"xhtml2pdf does not implement {exc}", "check machine.yaml bindings")
        except Exception as exc:
            resp = _error(rid, "provider.failed", f"{type(exc).__name__}: {exc}", "check that the input is valid HTML")
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
