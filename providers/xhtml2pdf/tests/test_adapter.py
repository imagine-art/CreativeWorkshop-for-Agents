"""Provider tests for xhtml2pdf adapter."""
import base64
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image, ImageColor
from pypdf import PdfReader
from reportlab.pdfgen import textobject
from xhtml2pdf import reportlab_paragraph

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")
FONT = os.path.join(ROOT, "conformance", "fixtures", "font", "sample.ttf")
HTML = os.path.join(ROOT, "conformance", "fixtures", "document", "sample.html")


ORIGINAL_FORMAT = textobject.PDFTextObject._formatText
sys.path.insert(0, os.path.dirname(ADAPTER))
import adapter  # noqa: E402


class Xhtml2PdfTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def call(self, *requests):
        lines = "".join(json.dumps({"jsonrpc": "2.0", "id": i, **r}) + "\n" for i, r in enumerate(requests))
        env = {**os.environ, "PYTHONUTF8": "1"}
        out = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=lines, capture_output=True,
                             text=True, encoding="utf-8", env=env).stdout
        return [json.loads(line) for line in out.splitlines()]

    def test_refuses_documents_that_are_not_html(self):
        for name, data, kind in (("page.pdf", b"%PDF-1.7 stream", "a PDF"), ("page.docx", b"PK\x03\x04rest", "zipped"),
                                 ("page.rtf", b"{\\rtf1 text}", "RTF"), ("page.doc", b"\xd0\xcf\x11\xe0rest", "old Office"),
                                 ("page.md", b"# Title", "Markdown"), ("page.RST", b"Title\n=====", "reStructuredText")):
            with self.subTest(name):
                path = os.path.join(self.tmp, name)
                with open(path, "wb") as f:
                    f.write(data)
                error = self.call({"method": "invoke", "params": {
                    "capability": "document.convert.html-to-pdf@1", "settings": {},
                    "inputs": {"document": {"path": path}}, "output_dir": self.tmp,
                }})[0]["error"]["data"]
                self.assertEqual(error["code"], "input.unsupported")
                self.assertIn(kind, error["message"])
                self.assertFalse(os.path.exists(os.path.join(self.tmp, "document.pdf")))

    def test_refuses_latex_and_typst_and_guides_markdown(self):
        for name, data, kind, hint in (
            ("notes.tex", b"\\documentclass{article}", "LaTeX", "HTML"),
            ("notes.typ", b"= Heading", "Typst", "HTML"),
            ("notes.markdown", b"# Title", "Markdown", "markdown-to-pdf.yaml"),
        ):
            with self.subTest(name):
                path = os.path.join(self.tmp, name)
                with open(path, "wb") as f:
                    f.write(data)
                error = self.call({"method": "invoke", "params": {
                    "capability": "document.convert.html-to-pdf@1", "settings": {},
                    "inputs": {"document": {"path": path}}, "output_dir": self.tmp,
                }})[0]["error"]["data"]
                self.assertEqual(error["code"], "input.unsupported")
                self.assertIn(kind, error["message"])
                self.assertIn(hint, error["fix"])
                self.assertFalse(os.path.exists(os.path.join(self.tmp, "document.pdf")))

    def test_converts_html_to_pdf(self):
        doc = self.call({"method": "invoke", "params": {
            "capability": "document.convert.html-to-pdf@1", "settings": {"encoding": "utf-8"},
            "inputs": {"document": {"path": HTML, "format": "html"}}, "output_dir": self.tmp,
        }})[0]["result"]["outputs"]["document"]
        with open(doc["path"], "rb") as f:
            self.assertTrue(f.read(5).startswith(b"%PDF-"))
        self.assertGreater(doc["props"]["bytes"], 500)

    def convert(self, html):
        path = os.path.join(self.tmp, "page.html")
        with open(path, "w", encoding="utf-8") as f:
            f.write(html)
        return self.call({"method": "invoke", "params": {
            "capability": "document.convert.html-to-pdf@1", "settings": {},
            "inputs": {"document": {"path": path, "format": "html"}}, "output_dir": self.tmp,
        }})[0]

    def lines(self, html):
        """The lines of text in the PDF, as the renderer draws them."""
        drawn = []
        original = adapter.textobject.PDFTextObject._formatText

        def note(text_object, text):
            drawn.append((text_object, round(text_object.getY(), 1), text if isinstance(text, str) else text.decode("utf-8")))
            return original(text_object, text)

        path = os.path.join(self.tmp, "page.html")
        with open(path, "w", encoding="utf-8") as f:
            f.write(html)
        with patch.object(adapter.textobject.PDFTextObject, "_formatText", note):
            adapter.html_to_pdf(path, {}, self.tmp)
        rows = {}
        for block, y, text in drawn:        # positions start again in every block
            rows[id(block), y] = rows.get((id(block), y), "") + text
        return [text.strip() for text in rows.values() if text.strip()]

    def test_sections_of_a_page_start_on_their_own_line(self):
        for tag in ("article", "aside", "details", "figcaption", "figure", "footer", "header", "hgroup", "legend",
                    "main", "nav", "section", "summary"):
            with self.subTest(tag=tag):
                self.assertEqual(self.lines(f"<{tag}>one</{tag}><{tag}>two</{tag}>"), ["one", "two"])
        # the styles of the page still decide
        self.assertEqual(self.lines("<style>section{display:inline}</style><section>one</section><section>two</section>"), ["onetwo"])
        many = "".join(f"<p>line {n}</p>" for n in range(150))
        self.assertGreater(len(self.lines(f'<section style="border:1px solid #000">{many}</section>')), 40)

    def test_what_a_page_hides_is_not_printed(self):
        self.assertEqual(self.lines("<p>a</p><p hidden>b</p><template><p>c</p></template><section hidden>d</section><p>e</p>"), ["a", "e"])
        self.assertEqual(self.lines("<style>.on{display:block}</style><p hidden class=on>a</p>"), ["a"])

    def fields(self, html):
        """The fields in the PDF: the value of a text or a box, and whether a round button is chosen."""
        found = []
        forms = adapter.xhtml2pdf_reportlab.pdfform
        with patch.object(forms, "textFieldRelative", lambda *a, value, **k: found.append(value)), \
                patch.object(forms, "selectFieldRelative", lambda c, title, value, *a: found.append(value)), \
                patch.object(forms, "buttonFieldRelative", lambda c, title, value, *a: found.append(value)), \
                patch.object(adapter._Radio, "draw", lambda radio: found.append(radio.chosen)):
            text = self.lines(html)
        return found, " ".join(text)

    def test_boxes_are_ticked_when_the_page_ticks_them(self):
        for attributes, value in (("name=a", "Off"), ("name=a value=news", "Off"), ("name=a checked", "Yes"),
                                  ("name=a value=news checked", "Yes"), ("checked", "Yes"), ("", "Off")):
            with self.subTest(attributes=attributes):
                self.assertEqual(self.fields(f"<p><input type=checkbox {attributes}> x</p>")[0], [value])
        self.assertEqual(self.fields("<p><input type=radio name=r><input type=radio name=r checked></p>")[0], [False, True])

    def test_fields_without_a_name_are_drawn(self):
        self.assertEqual(self.fields("<p><input value=one><textarea>two</textarea><select><option>x<option selected>three</select></p>")[0],
                         ["one", "two", "three"])
        found, text = self.fields('<p><input type=password name=p value=secret><input type=hidden value=no>'
                                  '<input type=submit value=Send><button>Go</button><input type=file></p>')
        self.assertEqual(found, ["******"])
        self.assertEqual(" ".join(text.split()), "Send Go")
        self.assertEqual(self.fields("<p>A</p><textarea rows=90>long</textarea><p>B</p>"), (["long"], "A B"))

    def test_large_textarea_fits_the_page_frame(self):
        for style in ("@page {size:a6;}", "@page {size:a4; margin:30mm;}"):
            with self.subTest(style=style):
                result = self.convert(f"<style>{style}</style><p>Before</p>"
                                      "<textarea rows=50 cols=120>Memo</textarea><p>After</p>")
                reader = PdfReader(result["result"]["outputs"]["document"]["path"])
                fields = [(page, ref.get_object()) for page in reader.pages for ref in page.get("/Annots", [])]
                self.assertEqual(len(fields), 1)
                page, field = fields[0]
                self.assertEqual(field["/V"], "Memo")
                left, bottom, right, top = field["/Rect"]
                self.assertLessEqual(page.mediabox.left, left)
                self.assertLessEqual(page.mediabox.bottom, bottom)
                self.assertLessEqual(right, page.mediabox.right)
                self.assertLessEqual(top, page.mediabox.top)
                text = " ".join(page.extract_text() for page in reader.pages)
                self.assertIn("Before", text)
                self.assertIn("After", text)

    def test_generated_names_do_not_collide_with_named_fields(self):
        result = self.convert("<input value=one><input name=unnamed-field-1 value=two>"
                              "<textarea name=unnamed-field-2>three</textarea><input value=four>")
        reader = PdfReader(result["result"]["outputs"]["document"]["path"])
        self.assertEqual({name: field["/V"] for name, field in reader.get_fields().items()},
                         {"unnamed-field-3": "one", "unnamed-field-1": "two",
                          "unnamed-field-2": "three", "unnamed-field-4": "four"})

    def test_renderer_exception_restores_the_original_canvas(self):
        original = adapter.xhtml2pdf_reportlab.MarkedCanvas
        with patch.object(adapter.pisa, "CreatePDF", side_effect=RuntimeError("render failed")):
            with self.assertRaisesRegex(RuntimeError, "render failed"):
                adapter.html_to_pdf(HTML, {}, self.tmp)
        self.assertIs(adapter.xhtml2pdf_reportlab.MarkedCanvas, original)
        self.assertFalse(os.listdir(self.tmp))

    def test_import_does_not_change_reportlab(self):
        self.assertIs(textobject.PDFTextObject._formatText, ORIGINAL_FORMAT)

    def test_rejected_glyphs_do_not_leak_into_the_next_file(self):
        src = os.path.join(self.tmp, "text.html")
        out = os.path.join(self.tmp, "document.pdf")
        template = '<p>%s</p>'
        with open(out, "wb") as f:
            f.write(b"previous PDF")
        with open(src, "w", encoding="utf-8") as f:
            f.write(template % "price \u20b9")
        with self.assertRaisesRegex(ValueError, "cannot draw"):
            adapter.html_to_pdf(src, {}, self.tmp)
        with open(out, "rb") as f:
            self.assertEqual(f.read(32), b"previous PDF")
        self.assertIs(textobject.PDFTextObject._formatText, ORIGINAL_FORMAT)
        with open(src, "w", encoding="utf-8") as f:
            f.write(template % "price 25")
        adapter.html_to_pdf(src, {}, self.tmp)
        with open(out, "rb") as f:
            self.assertTrue(f.read(5).startswith(b"%PDF-"))
        self.assertIs(textobject.PDFTextObject._formatText, ORIGINAL_FORMAT)

    def test_characters_the_font_lacks_are_refused(self):
        res = self.convert("<h1>\u20b9500</h1><p>Caf\u00e9 \u0141</p>")
        self.assertIn("cannot draw these characters: '\u0141\u20b9'", res["error"]["message"])
        self.assertIn("result", self.convert("<ul><li>Caf\u00e9 \u00a35 \u20ac9 \u2013 \u201cok\u201d\u2026 \u25a0 a\u202fb\u200b \u2764\ufe0f</li></ul>"))

    def test_embedded_font_is_used(self):
        with open(FONT, "rb") as f:
            font = base64.b64encode(f.read()).decode()
        style = "<style>@font-face{font-family:Own;src:url(data:font/ttf;base64,%s)} p{font-family:Own}</style>" % font
        self.assertIn("result", self.convert(style + "<p>Creative</p>"))
        res = self.convert(style + "<p>Caf\u00e9</p>")
        self.assertIn("cannot draw these characters: '\u00e9'", res["error"]["message"])

    def test_content_that_would_be_missing_stops_the_conversion(self):
        pages = {
            "photo.png": "<img src='photo.png'>",
            "https://example.com/a.png": "<table><tr><td><img src='https://example.com/a.png'></td></tr></table>",
            "back.png": "<p style='background-image:url(back.png)'>text</p>",
            "dot.png": "<ul style='list-style-image:url(dot.png)'><li>text</li></ul>",
            "print.css": "<link rel='stylesheet' href='print.css'><p>text</p>",
            "theme.css": "<style>@import url('theme.css');</style><p>text</p>",
            "an image on the page cannot be read": "<img src='data:image/png;base64,AAAA'>",
            "inner.png": "<svg width='20' height='20'><image href='inner.png' width='20' height='20'/></svg>",
            "<use> icons.svg#a": "<svg width='20' height='20'><use href='icons.svg#a'/></svg>",
            "<foreignObject>": "<svg width='20' height='20'><foreignObject><p>text</p></foreignObject></svg>",
            "<object>": "<object data='chart.svg'></object>",
        }
        for name, html in pages.items():
            with self.subTest(name=name):
                src = os.path.join(self.tmp, "page.html")
                with open(src, "w", encoding="utf-8") as f:
                    f.write(html)
                with patch.object(adapter.files.NetworkFileUri, "get_data", return_value=None), \
                        self.assertRaisesRegex(adapter.MissingResource, re.escape(name)):
                    adapter.html_to_pdf(src, {}, self.tmp)
                self.assertEqual(os.listdir(self.tmp), ["page.html"])
        self.assertIn("data: URLs", self.convert(pages["photo.png"])["error"]["data"]["fix"])
        self.assertFalse(hasattr(adapter.parser, "pisaTagSVG"))

    def test_embedded_images_and_unused_links_convert(self):
        svg = "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='9' height='9'%3E%3Crect width='9' height='9'/%3E%3C/svg%3E"
        with open(os.path.join(ROOT, "conformance", "fixtures", "image", "landscape.png"), "rb") as f:
            png = "data:image/png;base64," + base64.b64encode(f.read()).decode()
        page = f"""<link rel="icon" href="favicon.ico"><link rel="stylesheet" media="screen" href="screen.css">
            <link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter">
            <style>@font-face{{font-family:Own;src:url(own.woff2)}} p{{font-family:Own,Helvetica}} .unused{{background-image:url(unused.png)}}</style>
            <p>text <a href="next.html">next</a></p><img src="{png}" width="40"><img src="{png.replace('data:', 'DATA:', 1)}" width="40">
            <img src="{svg}"><div style="display:none"><img src="hidden.png"><svg></svg></div><svg width="0" height="0"></svg>"""
        self.assertNotIn("error", self.convert(page))

    def test_pictures_look_as_in_a_browser(self):
        def link(image, kind, **options):
            data = io.BytesIO()
            image.save(data, kind, **options)
            return f"data:image/{kind.lower()};base64,{base64.b64encode(data.getvalue()).decode()}"

        halves = Image.new("RGB", (32, 16), "blue")
        halves.paste("red", (0, 0, 16, 16))
        turned = Image.Exif()
        turned[0x0112] = 6                  # a phone photo: turn it to the right to look at it
        src = os.path.join(self.tmp, "page.html")
        for picture, size, *colours in (
                (link(halves, "JPEG", quality=95, exif=turned), (16, 32), "red", "blue"),
                (link(halves.convert("CMYK"), "JPEG", quality=95, exif=turned), (16, 32), "red", "blue"),
                (link(halves, "WEBP", lossless=True, exif=turned), (16, 32), "red", "blue"),
                (link(Image.new("I;16", (32, 16), 0x8000), "PNG"), (32, 16), "#808080", "#808080")):
            for tag in (f'<img src="{picture}">', f'<svg width="32" height="32"><image width="32" height="32" href="{picture}"/></svg>'):
                with self.subTest(tag=tag[:60]):
                    with open(src, "w", encoding="utf-8") as f:
                        f.write(tag)
                    reader = PdfReader(adapter.html_to_pdf(src, {}, self.tmp)["document"]["path"])
                    shown, = (image.image.convert("RGB") for image in reader.pages[0].images)
                    self.assertEqual(shown.size, size)
                    for spot, colour in zip(((2, 2), (size[0] - 3, size[1] - 3)), colours):
                        self.assertLess(max(abs(a - b) for a, b in zip(shown.getpixel(spot), ImageColor.getrgb(colour))), 40)

    def test_inline_drawings_are_drawn_at_their_own_size(self):
        page = """<style>.bar{fill:#ff0000}</style><p style="color:#0000ff">a
            <svg width="80" height="40"><rect class="bar" width="20" height="40"/><text x="30" y="20">Q1</text></svg>
            <svg width="20" height="20"><path fill="currentColor" d="M0 0h20v20H0z"/></svg>
            <svg width="20" height="20"><use href="#dot"/></svg> <svg width="20" height="20"></svg></p>
            <svg style="display:none"><symbol id="dot"><title>Hidden</title><rect width="20" height="20" fill="#00ff00"/></symbol></svg>"""
        src = os.path.join(self.tmp, "page.html")
        with open(src, "w", encoding="utf-8") as f:
            f.write(page)
        sizes = []
        draw = reportlab_paragraph._paintInlineImage
        with patch.object(reportlab_paragraph, "_paintInlineImage",
                          side_effect=lambda *args: (sizes.append(tuple(map(round, args[3][2:]))), draw(*args))):
            reader = PdfReader(adapter.html_to_pdf(src, {}, self.tmp)["document"]["path"])
        self.assertEqual(sizes, [(60, 30), (15, 15), (15, 15), (15, 15)])     # points, 3/4 of a pixel
        content = reader.pages[0].get_contents().get_data()
        for colour in (b"1 0 0 rg", b"0 0 1 rg", b"0 1 0 rg"):
            self.assertIn(colour, content)
        text = reader.pages[0].extract_text()
        self.assertEqual(text.count("Q1"), 1)
        self.assertNotIn("Hidden", text)

    def test_colour_keywords_in_visible_text_are_preserved(self):
        src = os.path.join(self.tmp, "page.html")
        with open(src, "w", encoding="utf-8") as f:
            f.write('<svg width="300" height="40"><text x="5" y="24" fill="currentColor">currentColor Test</text></svg>')
        reader = PdfReader(adapter.html_to_pdf(src, {}, self.tmp)["document"]["path"])
        self.assertIn("currentColor Test", reader.pages[0].extract_text())

    def test_remote_images_are_not_fetched(self):
        src = os.path.join(self.tmp, "page.html")
        for tag in ('<img src="https://example.com/a.png">',
                    '<svg width="20" height="20"><image href="https://example.com/a.png"/></svg>'):
            with open(src, "w", encoding="utf-8") as f:
                f.write(tag)
            with patch("socket.getaddrinfo") as resolve, self.assertRaisesRegex(adapter.MissingResource, "example.com"):
                adapter.html_to_pdf(src, {}, self.tmp)
            resolve.assert_not_called()
        self.assertIs(adapter.context.getFile, adapter.files.getFile)

    def test_names_an_unknown_encoding(self):
        error = self.call({"method": "invoke", "params": {
            "capability": "document.convert.html-to-pdf@1", "settings": {"encoding": "utf8x"},
            "inputs": {"document": {"path": HTML, "format": "html"}}, "output_dir": self.tmp,
        }})[0]["error"]["data"]
        self.assertEqual(error["code"], "provider.failed")
        self.assertIn("unknown encoding 'utf8x'", error["message"])

    def test_pages_that_are_not_utf_8(self):
        page = '<html><head><meta charset="{}"></head><body><p>Caf\u00e9 \u201ctea\u201d 5 \u20ac</p></body></html>'
        path = os.path.join(self.tmp, "old.html")
        for declared, encoding, setting in (("windows-1252", "cp1252", "utf-8"), ("iso-8859-1", "cp1252", "utf-8"), ("nonsense", "cp1252", "utf-8"),
                                            ("utf-8", "utf-8-sig", "windows-1252"),
                                            ("utf-8", "utf-8-sig", "utf-8"), ("utf-8", "utf-16", "utf-8"), ("x", "cp1252", "windows-1252")):
            with self.subTest(declared=declared, encoding=encoding, setting=setting):
                with open(path, "w", encoding=encoding) as f:
                    f.write(page.format(declared))
                self.assertEqual(adapter._read_page(path, setting), page.format(declared))
                adapter.html_to_pdf(path, {"encoding": setting}, self.tmp)      # refuses characters it cannot draw
        with open(path, "wb") as f:
            f.write('<meta http-equiv="Content-Type" content="text/html; charset=iso-8859-2"><p>\u0141\u00f3d\u017a</p>'.encode("iso-8859-2"))
        self.assertTrue(adapter._read_page(path, "utf-8").endswith("<p>\u0141\u00f3d\u017a</p>"))


    def test_the_same_input_gives_the_same_pdf(self):
        pdfs = []
        for _ in range(2):
            reply = self.call({"method": "invoke", "params": {
                "capability": "document.convert.html-to-pdf@1", "settings": {},
                "inputs": {"document": {"path": HTML, "format": "html"}}, "output_dir": tempfile.mkdtemp(dir=self.tmp)}})[0]
            with open(reply["result"]["outputs"]["document"]["path"], "rb") as f:
                pdfs.append(f.read())
        self.assertEqual(pdfs[0], pdfs[1])


if __name__ == "__main__":
    unittest.main()
