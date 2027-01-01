"""Tests for document.pdf.hidden-text."""
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import fitz
from PIL import Image

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, SRC)
import hidden_text  # noqa: E402

SECRET = "pay account 999"
WHITE, BLACK = (1, 1, 1), (0, 0, 0)


def noise(width=240, height=40):
    data = io.BytesIO()
    dots = bytes((x * 97 + y * 57 + x * y * 31) % 256 for y in range(height) for x in range(width))
    Image.frombytes("L", (width, height), dots).save(data, "PNG")
    return data.getvalue()


def bitmap_font(page, shade=0):
    """Letters as LaTeX writes them: the font says it is 0.24 points high."""
    doc = page.parent
    glyph, font, stream = (doc.get_new_xref() for _ in range(3))
    doc.update_object(glyph, "<<>>")
    doc.update_stream(glyph, f"40 0 d0 {shade} g 0 0 36 36 re f".encode())
    doc.update_object(font, "<</Type/Font/Subtype/Type3/Name/T1/FontMatrix[1 0 0 1 0 0]/FontBBox[0 0 1 1]/FirstChar 97"
                            f"/LastChar 97/Widths[40]/CharProcs<</a {glyph} 0 R>>/Resources<<>>"
                            "/Encoding<</Type/Encoding/Differences[97/a]>>>>")
    doc.xref_set_key(page.xref, "Resources", f"<</Font<</T1 {font} 0 R>>>>")
    doc.update_object(stream, "<<>>")
    doc.update_stream(stream, b"q BT /T1 0.24 Tf 72 600 Td (aaaa) Tj ET Q")
    doc.xref_set_key(page.xref, "Contents", f"{stream} 0 R")


class HiddenTextTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def ask(self, path, **settings):
        """The report, or the message when the check refuses the file."""
        folder = tempfile.mkdtemp(dir=self.tmp)
        try:
            made = hidden_text.write(path, settings, folder)["report"]["path"]
        except ValueError as exc:
            return str(exc)
        self.assertEqual(os.listdir(folder), ["hidden-text.json"])      # no working files stay behind
        with open(made, encoding="utf-8") as f:
            return json.load(f)

    def check(self, draw, pages=1, **save):
        """The report on a PDF whose first page has one ordinary line and whatever draw adds."""
        path = os.path.join(self.tmp, "in.pdf")
        with fitz.open() as doc:
            for _ in range(pages):
                doc.new_page(width=595, height=842).insert_text((72, 72), "Invoice 1042. Total due: 120 euro.", fontsize=14)
            draw(doc[0])
            doc.save(path, **save)
        return self.ask(path)

    def found(self, draw, **save):
        return [(finding["reason"], finding["text"]) for finding in self.check(draw, **save)["findings"]]

    def test_each_way_to_hide_text_is_found_with_its_reason(self):
        def write(**how):
            return lambda page: page.insert_text((72, 200), SECRET, **how)

        def under_box(page):
            page.insert_text((72, 200), SECRET)
            page.draw_rect((60, 180, 300, 210), color=None, fill=WHITE)

        def under_picture(page):
            page.insert_text((72, 200), SECRET)
            page.insert_image((60, 180, 300, 220), stream=noise())

        def under_note(page):
            page.insert_text((72, 200), SECRET)
            note = page.add_rect_annot((60, 180, 300, 210))
            note.set_colors(stroke=WHITE, fill=WHITE)
            note.update()

        def on_colour(page):
            page.draw_rect((60, 180, 300, 210), color=None, fill=(0.1, 0.3, 0.6))
            page.insert_text((72, 200), SECRET, color=(0.1, 0.3, 0.6))

        def layer(page):
            page.insert_text((72, 200), SECRET, oc=page.parent.add_ocg("notes", on=False))

        def shrunk(page):
            page.insert_text((72, 200), SECRET, fontsize=12, morph=(fitz.Point(72, 200), fitz.Matrix(0.05, 0.05)))

        def cropped(page):
            page.insert_text((72, 800), SECRET)
            page.set_cropbox(fitz.Rect(0, 0, 595, 700))

        def in_a_form(page):
            with fitz.open() as other:
                other.new_page(width=300, height=40).insert_text((10, 20), SECRET, color=WHITE)
                page.show_pdf_page(fitz.Rect(60, 180, 360, 220), other)

        for name, draw, reason in (
                ("white", write(color=WHITE), "same-colour"), ("nearly white", write(color=(0.97, 0.97, 0.97)), "same-colour"),
                ("white in CMYK", write(color=(0, 0, 0, 0)), "same-colour"), ("white in gray", write(color=(1,)), "same-colour"),
                ("colour on colour", on_colour, "same-colour"), ("white in a form", in_a_form, "same-colour"),
                ("invisible", write(render_mode=3), "invisible"), ("transparent", write(fill_opacity=0), "invisible"),
                ("tiny", write(fontsize=0.6), "too-small"), ("shrunk", shrunk, "too-small"),
                ("off page", lambda page: page.insert_text((700, 200), SECRET), "outside-page"), ("cropped", cropped, "outside-page"),
                ("under a box", under_box, "covered"), ("under a picture", under_picture, "covered"), ("under a note", under_note, "covered"),
                ("layer", layer, "hidden-layer")):
            with self.subTest(name):
                self.assertEqual(self.found(draw), [(reason, SECRET)])

    def test_faint_text_is_told_apart_from_covered_text(self):
        def faint(page):
            page.insert_text((72, 200), "Draft", fontsize=26, fill_opacity=0.08)

        def box(opacity, fill=WHITE):
            return lambda page: page.draw_rect((60, 170, 300, 215), color=None, fill=fill, fill_opacity=opacity)

        def beside_a_covered_word(page):
            faint(page)
            page.insert_text((72, 320), "Paid", fontsize=26)
            page.draw_rect((60, 290, 300, 335), color=None, fill=WHITE)

        def on_a_dark_box(page):
            box(1, BLACK)(page)
            page.insert_text((72, 200), "Draft", fontsize=26, color=WHITE, fill_opacity=0.08)

        def in_a_bitmap_font(page):
            bitmap_font(page, shade=0.95)

        def framed(page, fill=None):
            bitmap_font(page, shade=0.95)
            page.draw_rect((60, 220, 300, 260), color=BLACK, fill=fill)

        def both(*draws):
            return lambda page: [draw(page) for draw in draws]

        def black(page):
            page.insert_text((72, 200), "Draft", fontsize=26)

        for name, draw, expected in (
                ("beside a covered word", beside_a_covered_word, [("low-contrast", "Draft"), ("covered", "Paid")]),
                ("white on a dark box", on_a_dark_box, [("low-contrast", "Draft")]),
                ("in a bitmap font", in_a_bitmap_font, [("low-contrast", "aaaa")]),
                ("framed bitmap letters", framed, [("low-contrast", "aaaa")]),
                ("covered bitmap letters", lambda page: framed(page, WHITE), [("covered", "aaaa")]),
                ("faint under a box", both(faint, box(1)), [("covered", "Draft")]),
                ("faint under a light veil", both(faint, box(0.2)), [("low-contrast", "Draft")]),
                ("black under a box that is almost solid", both(black, box(0.95)), [("covered", "Draft")])):
            with self.subTest(name):
                self.assertEqual(self.found(draw), expected)

    def test_text_hidden_on_the_spot_of_other_text(self):
        def white_on_black(page):
            page.insert_text((72, 200), "ordinary words", color=BLACK)
            page.insert_text((72, 200), SECRET, color=WHITE, overlay=False)

        def under_a_box_with_text(page):
            page.insert_text((72, 200), "send 555 now", fontname="cour")
            page.draw_rect((60, 180, 300, 210), color=None, fill=WHITE)
            page.insert_text((72, 200), "have a day!!", fontname="cour")

        self.assertEqual(self.found(white_on_black), [("same-colour", SECRET)])
        reasons, texts = zip(*self.found(under_a_box_with_text))
        self.assertEqual((set(reasons), " ".join(texts)), ({"behind-text"}, "send 555 now"))

    def test_text_that_reads_differently_than_it_looks(self):
        def swap(page):
            page.insert_text((72, 200), "Thank you")
            xref = page.get_contents()[-1]
            stream = page.parent.xref_stream(xref).replace(b"BT", b"/Span <</ActualText (" + SECRET.encode() + b")>> BDC BT", 1)
            page.parent.update_stream(xref, stream.replace(b"ET", b"ET EMC", 1))

        finding, = self.check(swap)["findings"]
        self.assertEqual((finding["reason"], finding["text"], finding["shown"]), ("replaced", SECRET, "Thank you"))

    def test_characters_that_no_font_shows_are_spelled_out(self):
        def tags(page):
            page.insert_text((72, 200), "wxyz", fontname="cour")
            doc, font = page.parent, next(font[0] for font in page.get_fonts() if font[3] == "Courier")
            pairs = "".join(f"<{ord(letter):02x}> <{chr(0xE0000 + ord(means)).encode('utf-16-be').hex()}>\n"
                            for letter, means in zip("wxyz", "obey"))
            table = doc.get_new_xref()
            doc.update_object(table, "<<>>")
            doc.update_stream(table, ("/CIDInit /ProcSet findresource begin 12 dict begin begincmap /CMapName /T def /CMapType 2 def\n"
                                      "1 begincodespacerange <00> <ff> endcodespacerange\n"
                                      f"4 beginbfchar\n{pairs}endbfchar endcmap end end").encode())
            doc.xref_set_key(font, "ToUnicode", f"{table} 0 R")

        self.assertEqual(self.found(tags), [("invisible-characters", "obey")])

    def test_it_runs_as_a_tool(self):
        self.check(lambda page: page.insert_text((72, 200), SECRET, color=WHITE))
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "document.pdf.hidden-text@1", "output_dir": self.tmp,
            "inputs": {"document": {"path": os.path.join(self.tmp, "in.pdf")}}}}
        reply = json.loads(subprocess.run([sys.executable, "-I", "-X", "utf8", os.path.join(SRC, "adapter.py")],
                                          input=json.dumps(request) + "\n", capture_output=True, text=True, encoding="utf-8").stdout)
        self.assertEqual(reply["result"]["outputs"]["report"]["props"]["findings"], 1)

    def test_ordinary_pages_are_not_flagged(self):
        def grey(page):
            page.insert_text((72, 200), "Small print in grey", fontsize=5, color=(0.6, 0.6, 0.6))

        def white_on_dark(page):
            page.draw_rect((60, 180, 300, 210), color=None, fill=(0.1, 0.1, 0.1))
            page.insert_text((72, 200), "White on dark", color=WHITE)

        def on_picture(page):
            page.insert_image((60, 180, 300, 220), stream=noise())
            page.insert_text((72, 205), "RED TITLE", fontsize=20, color=(1, 0, 0))

        def shadow(page):
            page.insert_text((72.6, 200.6), "Shadow", fontsize=20, color=(0.7, 0.7, 0.7))
            page.insert_text((72, 200), "Shadow", fontsize=20)

        def outline(page):
            page.insert_text((72, 200), "Outline", fontsize=40, color=BLACK, fill=WHITE, render_mode=2, border_width=0.05)

        def marked(page):
            page.insert_text((72, 200), "Marked words")
            page.add_highlight_annot(page.search_for("Marked words"))

        def watermark(page):
            page.insert_text((100, 500), "DRAFT", fontsize=120, color=(0.85, 0.85, 0.85))

        def layer(page):
            page.insert_text((72, 200), "Shown layer", oc=page.parent.add_ocg("notes", on=True))

        def field(page):
            widget = fitz.Widget()
            widget.field_name, widget.field_type, widget.rect = "name", fitz.PDF_WIDGET_TYPE_TEXT, fitz.Rect(72, 180, 300, 200)
            widget.field_value = "Sara Khan"
            page.add_widget(widget)

        def turned_text(page):
            page.insert_text((300, 400), "Sideways", rotate=90)

        for draw in (lambda page: None, bitmap_font, grey, white_on_dark, on_picture, shadow, outline, marked, watermark, layer, field, turned_text):
            with self.subTest(draw.__name__):
                report = self.check(draw)
                self.assertEqual((report["findings"], report["hidden_text_found"], report["scanned_pages"]), ([], False, []))

    def test_a_searchable_scan_is_counted_and_only_text_beside_its_words_is_flagged(self):
        def scan(page):
            with fitz.open() as paper:
                sheet = paper.new_page(width=595, height=842)
                sheet.insert_text((72, 300), "Scanned words here", fontsize=14)
                picture = sheet.get_pixmap(dpi=150).tobytes("png")
            page.insert_image(page.rect, stream=picture)
            page.insert_text((72, 300), "Scanned words here", fontsize=14, render_mode=3)
            page.insert_text((72, 600), SECRET, render_mode=3)

        report = self.check(scan)
        self.assertEqual(report["scanned_pages"], [{"page": 1, "words": 3}])
        self.assertEqual([(f["reason"], f["text"]) for f in report["findings"] if f["box"][1] > 500], [("invisible", SECRET)])

    def test_the_box_is_where_a_reader_sees_the_place(self):
        for turn, expected in ((0, (72, 189, 153, 203)), (90, (639, 72, 653, 153)), (180, (442, 639, 523, 653)), (270, (189, 442, 203, 523))):
            def draw(page):
                page.insert_text((72, 200), SECRET, color=WHITE)
                page.set_rotation(turn)
            with self.subTest(turn):
                finding, = self.check(draw)["findings"]
                for value, wanted in zip(finding["box"], expected):
                    self.assertAlmostEqual(value, wanted, delta=3)

    def test_pages_can_be_chosen_and_the_input_stays_the_same(self):
        path = os.path.join(self.tmp, "in.pdf")
        report = self.check(lambda page: page.insert_text((72, 200), SECRET, color=WHITE), pages=3)
        self.assertEqual((report["pages_checked"], [f["page"] for f in report["findings"]]), (3, [1]))
        with open(path, "rb") as f:
            before = f.read()
        self.assertEqual(self.ask(path, pages="2-")["findings"], [])
        self.assertEqual(self.ask(path, pages="1"), self.ask(path, pages="1"))
        self.assertIn("out of range", self.ask(path, pages="9"))
        with open(path, "rb") as f:
            self.assertEqual(f.read(), before)

    def test_locked_and_other_files(self):
        hide = {"encryption": fitz.PDF_ENCRYPT_AES_256, "owner_pw": "owner"}
        self.assertIn("document.pdf.decrypt", self.locked(user_pw="secret", **hide))
        self.assertEqual(self.found(lambda page: page.insert_text((72, 200), SECRET, color=WHITE), **hide), [("same-colour", SECRET)])
        picture = os.path.join(self.tmp, "picture.png")
        Image.new("RGB", (20, 20)).save(picture)
        self.assertIn("provide a PDF", self.ask(picture))

    def locked(self, **save):
        path = os.path.join(self.tmp, "locked.pdf")
        with fitz.open() as doc:
            doc.new_page()
            doc.save(path, **save)
        return self.ask(path)


if __name__ == "__main__":
    unittest.main()
