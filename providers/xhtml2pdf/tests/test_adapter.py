"""Provider tests for xhtml2pdf adapter."""
import base64
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from pypdf import PdfReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfgen import textobject
from reportlab.platypus import paragraph
from xhtml2pdf import reportlab_paragraph

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")
FONT = os.path.join(ROOT, "conformance", "fixtures", "font", "sample.ttf")
HTML = os.path.join(ROOT, "conformance", "fixtures", "document", "sample.html")


ORIGINAL_FORMAT = textobject.PDFTextObject._formatText
ORIGINAL_COMPARE = paragraph.sameFrag
ORIGINAL_SPLIT = reportlab_paragraph.cjkFragSplit
ORIGINAL_CUT = reportlab_paragraph._split_blParaHard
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
        self.assertIs(paragraph.sameFrag, ORIGINAL_COMPARE)
        self.assertIs(reportlab_paragraph.cjkFragSplit, ORIGINAL_SPLIT)
        self.assertIs(reportlab_paragraph._split_blParaHard, ORIGINAL_CUT)

    def test_rejected_glyphs_do_not_leak_into_the_next_file(self):
        src = os.path.join(self.tmp, "text.html")
        out = os.path.join(self.tmp, "document.pdf")
        template = '<p>%s</p>'
        with open(out, "wb") as f:
            f.write(b"previous PDF")
        with open(src, "w", encoding="utf-8") as f:
            f.write(template % "\U0001f600")
        with self.assertRaisesRegex(ValueError, "cannot draw"):
            adapter.html_to_pdf(src, {}, self.tmp)
        with open(out, "rb") as f:
            self.assertEqual(f.read(32), b"previous PDF")
        self.assertIs(textobject.PDFTextObject._formatText, ORIGINAL_FORMAT)
        self.assertIs(paragraph.sameFrag, ORIGINAL_COMPARE)
        self.assertIs(reportlab_paragraph.cjkFragSplit, ORIGINAL_SPLIT)
        self.assertIs(reportlab_paragraph._split_blParaHard, ORIGINAL_CUT)
        with open(src, "w", encoding="utf-8") as f:
            f.write(template % "price 25")
        adapter.html_to_pdf(src, {}, self.tmp)
        with open(out, "rb") as f:
            self.assertTrue(f.read(5).startswith(b"%PDF-"))
        self.assertIs(textobject.PDFTextObject._formatText, ORIGINAL_FORMAT)
        self.assertIs(paragraph.sameFrag, ORIGINAL_COMPARE)
        self.assertIs(reportlab_paragraph.cjkFragSplit, ORIGINAL_SPLIT)
        self.assertIs(reportlab_paragraph._split_blParaHard, ORIGINAL_CUT)

    def test_characters_the_font_lacks_are_refused(self):
        # Hindi and Thai need their letters put together, which the renderer cannot do.
        res = self.convert("<h1>\u0928\u092e</h1><p>Caf\u00e9 \u0e01 \u0141</p>")
        self.assertIn("cannot draw these characters: '\u0928\u092e\u0e01'", res["error"]["message"])
        self.assertIn("result", self.convert("<ul><li>Caf\u00e9 \u00a35 \u20ac9 \u2013 \u201cok\u201d\u2026 \u25a0 a\u202fb\u200b \u2764\ufe0f</li></ul>"))

    def test_embedded_font_is_used(self):
        with open(FONT, "rb") as f:
            font = base64.b64encode(f.read()).decode()
        for name in ("Own", "HelveticaNeue", "TimesFamily", "Symbolic"):       # some begin like a built-in font
            with self.subTest(name=name):
                style = "<style>@font-face{font-family:%s;src:url(data:font/ttf;base64,%s)} p{font-family:%s}</style>" % (name, font, name)
                self.assertIn("result", self.convert(style + "<p>Creative</p>"))
                # Only the letter that it lacks comes from another font.
                self.assertEqual(self.fonts(self.convert(style + "<p>Caf\u00e9</p>")), {"Workshop-Sample", "NotoSans-Regular"})

    def fonts(self, res):
        """The embedded fonts that write the letters of a converted page."""
        used = set()

        def visit(text, _cm, _tm, font, _size):
            if text.strip() and font and "+" in font["/BaseFont"]:
                used.add(font["/BaseFont"].split("+")[1])
        for page in PdfReader(res["result"]["outputs"]["document"]["path"]).pages:
            page.extract_text(visitor_text=visit)
        return used

    def test_writes_many_alphabets(self):
        for words, font in (
                ("Za\u017c\u00f3\u0142\u0107 g\u0119\u015bl\u0105 \u20b9500", "NotoSans-Regular"), ("<b>\u041f\u0440\u0438\u0432\u0435\u0442</b>", "NotoSans-Bold"),
                ("<i>\u039a\u03b1\u03bb\u03b7\u03bc\u03ad\u03c1\u03b1</i>", "NotoSans-Italic"), ("<b><i>Ti\u1ebfng Vi\u1ec7t</i></b>", "NotoSans-BoldItalic"),
                ("\u05e9\u05dc\u05d5\u05dd", "NotoSansHebrew-Regular"), ("\u4f60\u597d\uff0c\u4e16\u754c", "DroidSansFallback"),
                ("\u3053\u3093\u306b\u3061\u306f", "DroidSansFallback"), ("\uc548\ub155\ud558\uc138\uc694", "NanumGothic")):
            with self.subTest(words=words):
                self.assertEqual(self.fonts(self.convert(f"<p>{words}</p>")), {font})

    def test_text_that_worked_keeps_its_fonts(self):
        self.assertEqual(self.fonts(self.convert("<p>Caf\u00e9 \u20ac9 \u201cok\u201d</p>")), set())

    def test_arabic_and_urdu_letters_are_joined(self):
        """Joined letters are stored as the shapes for the start, middle and end of a word."""
        for words in ("\u0645\u0631\u062d\u0628\u0627", "\u067e\u0627\u06a9\u0633\u062a\u0627\u0646"):
            for page in ("<p dir='rtl'>%s</p>", "<pre>%s</pre>", "<p style='white-space: nowrap'>%s</p>"):
                with self.subTest(words=words, page=page):
                    res = self.convert(page % words)
                    self.assertEqual(self.fonts(res), {"NotoSansArabic-Regular"})
                    text = PdfReader(res["result"]["outputs"]["document"]["path"]).pages[0].extract_text()
                    self.assertGreaterEqual(len(re.findall("[\ufb50-\ufdff\ufe70-\ufeff]", text)), 4)

    def test_chinese_and_japanese_stay_on_the_page(self):
        """They have no spaces, so a long paragraph used to run off the page."""
        for words in ("\u4eba\u4eba\u751f\u800c\u81ea\u7531\uff0c", "\u3059\u3079\u3066\u306e\u4eba\u9593\u306f\u3001"):
            for page in ("<p>%s</p>", "<p>ABC %s</p>", "<table><tr><td>%s</td><td>x</td></tr></table>"):
                with self.subTest(words=words, page=page):
                    res = self.convert("<style>p, td { font-size: 10pt }</style>" + page % (words * 40))
                    lines = PdfReader(res["result"]["outputs"]["document"]["path"]).pages[0].extract_text().splitlines()
                    # Each letter is 10 points wide, and 539 fit between the margins. A comma may hang over the edge.
                    self.assertLessEqual(max(len(re.sub("[ -~]", "", line)) for line in lines), 54)
                    self.assertEqual("".join(lines).count(words[0] + words[1]), 40)

    def rows(self, html):
        """The rows of text on the page, from the top, as (height, left edge, right edge, text)."""
        res = self.convert("<style>p, pre, td, li { font-size: 10pt }</style>" + html)
        adapter._load_fallback()       # to know how wide the letters are
        faces = {}
        for name in pdfmetrics.getRegisteredFontNames():
            inner = pdfmetrics.getFont(name).face.name
            faces[inner.decode() if isinstance(inner, bytes) else inner] = name
        rows = {}

        def note(text, cm, tm, font, size):
            text = text.strip("\n")
            if text.strip():
                face = faces[font["/BaseFont"].split("+")[-1]]
                left, y = tm[4] * cm[0] + cm[4], round(tm[5] * cm[3] + cm[5], 1)
                rows.setdefault(y, []).append((left, left + pdfmetrics.stringWidth(text, face, size), text))

        page = PdfReader(res["result"]["outputs"]["document"]["path"]).pages[0]
        page.extract_text(visitor_text=note)
        return [(y, min(r[0] for r in row), max(r[1] for r in row), "".join(r[2] for r in row))
                for y, row in sorted(rows.items(), reverse=True)]

    def test_line_breaks_stay_in_chinese_japanese_and_korean(self):
        """The renderer dropped them from text that may end a line between any two letters."""
        for first, second in (("\u6771\u4eac", "\u5927\u962a"), ("\uc11c\uc6b8", "\ubd80\uc0b0")):
            for page in ("<p>%s<br/>%s</p>", "<pre>%s\n%s</pre>", "<p style='white-space: pre-line'>%s\n%s</p>",
                         "<p><b>%s</b><br/><i>%s</i></p>", "<table><tr><td>%s<br/>%s</td></tr></table>"):
                with self.subTest(first=first, page=page):
                    rows = self.rows(page % (first, second))
                    self.assertEqual([row[3] for row in rows], [first, second])
                    self.assertGreater(rows[0][0] - rows[1][0], 9)
                    self.assertAlmostEqual(rows[0][1], rows[1][1], 1)
            one, two = self.rows(f"<p>{first}<br/>{second}</p>"), self.rows(f"<p>{first}<br/><br/>{second}</p>")
            self.assertGreater(two[0][0] - two[1][0], 1.5 * (one[0][0] - one[1][0]))      # the empty line has a height

    def test_long_text_without_spaces_stays_on_the_page(self):
        korean, chinese = "\ub300\ud55c\ubbfc\uad6d\ud55c\uae00\ud14c\uc2a4\ud2b8" * 26, "\u4eba\u4eba\u751f\u800c\u81ea\u7531" * 30
        for words, short in ((korean, "\uc11c\uc6b8"), (chinese, "\u6771\u4eac")):
            for page, before, after in (("<p>%s</p>", "", ""), ("<p><b>%s</b></p>", "", ""), (f"<p>{short}<br/>%s</p>", short, ""),
                                        (f"<p>%s<br/>{short}</p>", "", short), (f"<pre>{short}\n%s\n{short}</pre>", short, short)):
                with self.subTest(short=short, page=page):
                    rows = self.rows(page % words)
                    texts = [row[3] for row in rows]
                    self.assertEqual("".join(texts), before + words + after)
                    self.assertGreaterEqual(min(row[1] for row in rows), 0)
                    self.assertLessEqual(max(row[2] for row in rows), 595)
                    self.assertGreaterEqual(len(rows), 4)
                    if before:
                        self.assertEqual(texts[0], before)
                    if after:
                        self.assertEqual(texts[-1], after)

    def test_a_long_paragraph_goes_on_to_the_next_page(self):
        """The renderer put a space at the end of each line there, and then the text no longer fitted."""
        chinese, korean = "\u4eba\u4eba\u751f\u800c\u81ea\u7531\uff0c", "\ub300\ud55c\ubbfc\uad6d\ud55c\uae00\ud14c\uc2a4\ud2b8"
        for page, words in (("<p>%s</p>", chinese * 1600), ("<p>%s</p>", korean * 1000), ("<p>\u6771\u4eac<br/><b>\u5927\u962a</b>%s</p>", chinese * 1600),
                            ("<ul><li>%s</li></ul>", chinese * 1600), ("<p>%s</p>", "Za\u017c\u00f3\u0142\u0107 g\u0119\u015bl\u0105 " * 1600)):
            with self.subTest(page=page, words=words[:7]):
                pages = PdfReader(self.convert(page % words)["result"]["outputs"]["document"]["path"]).pages
                self.assertGreater(len(pages), 1)
                seen = re.sub(r"\s|\u2022", "", "".join(part.extract_text() for part in pages))
                self.assertEqual(seen, re.sub(r"<[^>]+>|\s", "", page % words))

    def test_english_words_stay_whole_between_chinese_ones(self):
        rows = self.rows("<p>" + "\u4eba\u4eba\u751f\u800c<b>Website</b> hosting costs 2027 euro " * 9 + "</p>")
        self.assertGreater(len(rows), 2)
        self.assertEqual(sum(len(re.findall(r"Website|hosting|costs|2027|euro", row[3])) for row in rows), 45)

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
