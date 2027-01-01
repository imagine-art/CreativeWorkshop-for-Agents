"""Provider tests for pdf2docx adapter."""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile
from unittest import mock

import docx
import fitz
from docx.enum.text import WD_ALIGN_PARAGRAPH
from pdf2docx.page.Page import Page

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")
PDF = os.path.join(ROOT, "conformance", "fixtures", "document", "sample.pdf")
sys.path.insert(0, os.path.dirname(ADAPTER))
import adapter  # noqa: E402

LINES = ["Quarterly report", "First line of the report", "Second line of the report", "The last line"]


class Pdf2DocxTests(unittest.TestCase):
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

    def test_converts_pdf_to_valid_docx(self):
        doc = self.call({"method": "invoke", "params": {
            "capability": "document.convert.pdf-to-docx@1", "settings": {"start_page": 0, "end_page": 0},
            "inputs": {"document": {"path": PDF, "format": "pdf"}}, "output_dir": self.tmp,
        }})[0]["result"]["outputs"]["document"]
        self.assertEqual(doc["format"], "docx")
        self.assertTrue(zipfile.is_zipfile(doc["path"]))
        with zipfile.ZipFile(doc["path"]) as zf:
            self.assertIn("word/document.xml", zf.namelist())

    def test_names_the_settings_when_no_page_is_selected(self):
        response = self.call({"method": "invoke", "params": {
            "capability": "document.convert.pdf-to-docx@1", "settings": {"start_page": 99},
            "inputs": {"document": {"path": PDF, "format": "pdf"}}, "output_dir": self.tmp,
        }})[0]
        self.assertIn("start_page 99", response["error"]["message"])

    def convert(self, draw, **settings):
        """Draw a PDF, convert it and return the Word document."""
        source = os.path.join(self.tmp, "drawn.pdf")
        with fitz.open() as pdf:
            save = draw(pdf) or {}
            pdf.save(source, **save)
        return docx.Document(adapter.convert_pdf_to_docx(source, settings, self.tmp)["document"]["path"])

    def words(self, document):
        text = [p.text for p in document.paragraphs]
        for table in document.tables:
            text += [cell.text for row in table.rows for cell in row.cells]
        return " ".join(" ".join(text).split())

    def report(self, angle=0, rotation=0):
        def draw(pdf):
            page = pdf.new_page()
            for i, line in enumerate(LINES):
                page.insert_text((150, 300 + i * 40), line, morph=(fitz.Point(300, 400), fitz.Matrix(angle)))
            page.set_rotation(rotation)
        return draw

    def test_keeps_text_whichever_way_the_page_is_turned(self):
        for angle in (0, 0.05, -0.5, 2, -7, 30, 90, 180, 270):
            for rotation in (0, 90, 180, 270):
                with self.subTest(angle=angle, rotation=rotation):
                    paragraphs = [p.text.strip() for p in self.convert(self.report(angle, rotation)).paragraphs]
                    self.assertEqual([p for p in paragraphs if p], LINES)

    def test_keeps_tables_links_and_notes_on_turned_pages(self):
        cells = [["Item", "Qty", "Price"], ["Apples", "2", "1,200.50"], ["Pears", "7", "3.00"], ["Plums", "10", "4.50"]]
        sheet = fitz.open()
        page = sheet.new_page(width=700, height=450)
        page.insert_text((50, 40), "Quarterly report", fontsize=18)
        page.insert_text((50, 80), "A wide page, drawn sideways on tall paper and turned for the reader.")
        for i, row in enumerate(cells):
            for text, left, right in zip(row, (50, 200, 260), (200, 260, 350)):
                page.draw_rect(fitz.Rect(left, 130 + 24 * i, right, 154 + 24 * i))
                page.insert_text((left + 4, 146 + 24 * i), text, fontsize=10)
        page.insert_text((50, 300), "Read more on the website")

        def report(rotation, offset, cropped):
            def draw(pdf):
                turned = pdf.new_page(width=450 if rotation % 180 else 700, height=700 if rotation % 180 else 450)
                turned.show_pdf_page(turned.rect, sheet, 0, rotate=rotation)
                turned.set_rotation(rotation)
                back = turned.derotation_matrix
                turned.insert_link({"kind": fitz.LINK_URI, "uri": "https://example.com",
                                    "from": fitz.Rect(48, 288, 200, 304) * back})
                turned.add_highlight_annot(fitz.Rect(50, 24, 180, 44) * back)
                if cropped:
                    turned.set_cropbox(fitz.Rect(20, 10, 690, 440) * back)
                if offset:      # pages cut out of a larger sheet do not start at 0
                    wide, high = turned.mediabox.width, turned.mediabox.height
                    for note in turned.annot_xrefs():
                        if rect := pdf.xref_get_key(note[0], "Rect")[1]:
                            x0, y0, x1, y1 = (float(side) for side in rect.strip("[]").split())
                            pdf.xref_set_key(note[0], "Rect", f"[{x0 + 100} {y0 - 50} {x1 + 100} {y1 - 50}]")
                    turned.set_contents(turned.get_contents()[0])
                    pdf.update_stream(turned.get_contents()[0], b"q 1 0 0 1 100 -50 cm " + turned.read_contents() + b" Q")
                    pdf.xref_set_key(turned.xref, "MediaBox", f"[100 -50 {100 + wide} {high - 50}]")
            return draw

        for rotation in (0, 90, 180, 270):
            for offset, cropped in ((False, False), (True, False), (False, True)):
                with self.subTest(rotation=rotation, offset=offset, cropped=cropped):
                    document = self.convert(report(rotation, offset, cropped))
                    self.assertEqual([[[cell.text.strip() for cell in row.cells] for row in table.rows]
                                      for table in document.tables], [cells])
                    text = " ".join(" ".join(p.text.split()) for p in document.paragraphs).strip()
                    self.assertEqual(" ".join(text.split()), "Quarterly report A wide page, drawn sideways on tall paper "
                                     "and turned for the reader. Read more on the website")
                    self.assertIn("https://example.com", [r.target_ref for r in document.part.rels.values() if r.is_external])
                    self.assertEqual(document.sections[0].page_width.pt, 670 if cropped else 700)

    def test_turned_pages_look_the_same_once_they_are_laid_flat(self):
        """Also with a unit of their own, and with fills that are placed on the page instead of in the drawing."""
        content = (b"q 20 20 60 60 re W n /Direct sh Q /Pattern cs /Shade scn 100 20 80 60 re f "
                   b"/Tiles scn 200 20 80 60 re f /Inline scn 20 110 260 70 re f")
        shading = "/ShadingType 2/ColorSpace/DeviceRGB/Coords[%s]/Extend[true true]" \
                  "/Function<</FunctionType 2/Domain[0 1]/C0[1 0 0]/C1[0 0 1]/N 1>>"
        for rotation in (0, 90, 180, 270):
            for unit in (1, 2):
                with self.subTest(rotation=rotation, unit=unit), fitz.open() as doc:
                    for _ in range(2):          # the second page shares the fills and is not turned
                        doc.new_page(width=300, height=200)
                    shared = doc.get_new_xref()
                    doc.update_object(shared, "<</PatternType 2/Matrix[.5 0 0 1 60 0]/Shading<<%s>>>>" % (shading % "80 0 240 0"))
                    tiles = doc.get_new_xref()
                    doc.update_object(tiles, "<</PatternType 1/PaintType 1/TilingType 1/BBox[0 0 20 10]/XStep 20/YStep 10"
                                             "/Resources<<>>/Matrix[1 .2 0 1 3 4]>>")
                    doc.update_stream(tiles, b"0 .6 0 rg 0 0 9 4 re f 1 .5 0 rg 9 4 8 6 re f")
                    resources = doc.get_new_xref()
                    doc.update_object(resources, "<</Shading<</Direct<<%s>>>>/Pattern<</Shade %d 0 R/Tiles %d 0 R/Inline"
                                      "<</PatternType 2/Shading<<%s>>>>>>>>" % (shading % "20 0 80 0", shared, tiles,
                                                                              shading % "20 0 280 60"))
                    for page in doc:
                        contents = doc.get_new_xref()
                        doc.update_object(contents, "<<>>")
                        doc.update_stream(contents, content)
                        page.set_contents(contents)
                        doc.xref_set_key(page.xref, "Resources", f"{resources} 0 R")
                        doc.xref_set_key(page.xref, "UserUnit", str(unit))
                    doc[0].set_rotation(rotation)
                    doc = fitz.open("pdf", doc.tobytes())
                    before = [page.get_pixmap() for page in doc]
                    adapter._lay_flat(doc, range(2))
                    self.assertEqual(doc[0].rotation, 0)
                    after = [page.get_pixmap() for page in fitz.open("pdf", doc.tobytes())]
                    for old, new in zip(before, after):
                        self.assertEqual((old.width, old.height), (new.width, new.height))
                        far = sum(abs(a - b) > 40 for a, b in zip(old.samples, new.samples))
                        self.assertLess(far, 0.01 * len(old.samples))

    def test_keeps_links_written_inside_the_list_of_a_turned_page(self):
        for rotation in (0, 90, 180, 270):
            for words in (True, False):
                with self.subTest(rotation=rotation, words=words):
                    def draw(pdf):
                        page = pdf.new_page(width=400, height=500)
                        page.set_rotation(rotation)
                        spot = fitz.Rect(60, 80, 200, 110) * page.derotation_matrix
                        if words:
                            page.insert_text(fitz.Point(64, 100) * page.derotation_matrix, "Workshop", rotate=rotation)
                        page.draw_rect(fitz.Rect(60, 200, 200, 300) * page.derotation_matrix, fill=(1, 0, 0))
                        rect = (spot.x0, 500 - spot.y1, spot.x1, 500 - spot.y0)
                        pdf.xref_set_key(page.xref, "Annots", "[<</Type/Annot/Subtype/Link/Rect[%g %g %g %g]"
                                         "/A<</S/URI/URI(https://example.com)>>>>]" % rect)
                    document = self.convert(draw)
                    text = "".join(p.text for p in document.paragraphs).strip()
                    self.assertEqual(text, "Workshop" if words else "")
                    targets = [r.target_ref for r in document.part.rels.values() if r.is_external]
                    self.assertEqual(targets, ["https://example.com"] if words else [])

    def test_keeps_table_headings_that_read_downwards(self):
        def draw(pdf):
            page = pdf.new_page()
            for x in (100, 160, 220):
                page.draw_line((x, 100), (x, 230))
            for y in (100, 200, 230):
                page.draw_line((100, y), (220, y))
            for i, side in enumerate(("North", "South")):
                page.insert_text((135 + 60 * i, 106), side, rotate=270)
                page.insert_text((120 + 60 * i, 106), "region", rotate=270)
                page.insert_text((108 + 60 * i, 220), f"value {i}")
            page.insert_text((100, 300), "Normal text below the table")
        rows = self.convert(draw).tables[0].rows
        self.assertEqual([[" ".join(cell.text.split()) for cell in row.cells] for row in rows],
                         [["North region", "South region"], ["value 0", "value 1"]])

    def test_keeps_vertical_japanese(self):
        def draw(pdf):
            page = pdf.new_page()
            page.insert_text((400, 100), "\u65e5\u672c\u8a9e", fontname="japan")
            page.insert_text((370, 100), "\u4e8c\u884c\u76ee", fontname="japan")
            for xref in range(1, pdf.xref_length()):
                encoding = pdf.xref_get_key(xref, "Encoding")[1]
                if encoding.endswith("-H"):
                    pdf.xref_set_key(xref, "Encoding", encoding[:-1] + "V")
        self.assertEqual(self.words(self.convert(draw)), "\u65e5\u672c\u8a9e \u4e8c\u884c\u76ee")

    def test_keeps_a_space_in_another_font_than_the_words_around_it(self):
        def draw(pdf):
            text = fitz.TextWriter(pdf.new_page().rect)
            end = fitz.Point(72, 100)
            for word, font in (("Call", "hebo"), (" ", "helv"), ("Monday", "hebo"), ("  ", "tiro"), ("only", "helv")):
                _, end = text.append(end, word, font=fitz.Font(font), fontsize=12)
            text.write_text(pdf[0])
        self.assertEqual(self.words(self.convert(draw)), "Call Monday only")

    def test_a_large_space_does_not_cost_a_line(self):
        def draw(pdf):
            page = pdf.new_page()
            for i in range(6):
                page.insert_text((72, 100 + 14 * i), f"Line {i} of the")
                if i == 2:
                    page.insert_text((139, 100 + 14 * i), " ", fontname="tiro", fontsize=30)
                page.insert_text((147, 100 + 14 * i), "report")
        self.assertEqual(self.words(self.convert(draw)), " ".join(f"Line {i} of the report" for i in range(6)))

    def test_slanted_label_stays_and_watermark_does_not_break_the_text(self):
        def draw(pdf):
            page = pdf.new_page()
            page.insert_text((72, 100), "Body text of the page")
            page.insert_text((100, 130), "DRAFT", fontsize=40, morph=(fitz.Point(100, 130), fitz.Matrix(45)))
            page.insert_text((300, 500), "Label", morph=(fitz.Point(300, 500), fitz.Matrix(45)))
        self.assertEqual(self.words(self.convert(draw)), "Body text of the page Label")

    def test_picture_is_not_turned_for_a_sideways_credit(self):
        def draw(pdf):
            page = pdf.new_page()
            page.insert_image(fitz.Rect(72, 72, 372, 172), pixmap=fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 60, 20)))
            page.insert_text((400, 80), "Photo: A. Person", rotate=270)
        document = self.convert(draw)
        self.assertGreater(document.inline_shapes[0].width, document.inline_shapes[0].height)
        self.assertIn("Photo: A. Person", self.words(document))

    def test_invisible_text_does_not_take_visible_text_with_it(self):
        def draw(pdf):
            page = pdf.new_page()
            page.insert_text((72, 100), "Visible title")
            page.insert_text((72, 103), "Visible title", render_mode=3)
            page.insert_text((72, 118), "Second visible line")
        self.assertEqual(self.words(self.convert(draw)), "Visible title Second visible line")

    def test_links_keep_their_words_and_look(self):
        def draw(pdf):
            page = pdf.new_page()
            page.insert_text((72, 100), "Read the ")
            page.insert_text((120, 100), "terms of use", color=(0, 0, 1))
            page.insert_text((190, 100), "before you buy.")
            page.insert_link({"kind": fitz.LINK_URI, "from": fitz.Rect(119, 88, 187, 104),
                              "uri": "https://example.com/a?b=1&c=2"})
        document = self.convert(draw)
        self.assertEqual(self.words(document), "Read the terms of use before you buy.")
        link, = [link for p in document.paragraphs for link in p.hyperlinks]
        self.assertEqual((link.text.strip(), link.address), ("terms of use", "https://example.com/a?b=1&c=2"))
        self.assertEqual(str(link.runs[0].font.color.rgb), "0000FF")
    def from_letters(self, *lines, draw="", after="", step=2):
        """Convert a page with lines, each as (x, y, letters from left to right, size). Lam and alef are one shape.

        A letter can be a pair, of the name that the font has for its shape and a note that says which letter it is.
        A pair can also hold several letters under one note. A line feed in it moves the next ones to a new line.
        """
        codes = {}
        for x, y, line, size in lines:
            draw += f"\nBT /F1 {size} Tf {x} {y} Td"
            for shape in re.findall("\u0644\u0627|.", line) if isinstance(line, str) else line:
                name, note = shape if isinstance(shape, tuple) else (shape, "")
                show = " ".join(f"0 {-step * size} Td" if part == "\n" else f"<{codes.setdefault(part, len(codes) + 65):02x}> Tj"
                                for part in re.findall("\u0644\u0627|(?s:.)", name))
                words = note.encode("utf-16-be", "surrogatepass").hex()
                draw += f" /Span<</ActualText<FEFF{words}>>>BDC {show} EMC" if note else f" {show}"
            draw += " ET"
        draw += after
        names = "\n".join(f"<{code:02x}> <{shape.encode('utf-16-be').hex()}>" for shape, code in codes.items())
        letters = ("/CIDInit /ProcSet findresource begin 12 dict begin begincmap\n"
                   "1 begincodespacerange <00> <ff> endcodespacerange\n"
                   f"{len(codes)} beginbfchar\n{names}\nendbfchar\nendcmap end end")
        objects = [
            "<</Type/Catalog/Pages 2 0 R>>", "<</Type/Pages/Kids[3 0 R]/Count 1>>",
            "<</Type/Page/Parent 2 0 R/MediaBox[0 0 400 400]/Contents 4 0 R/Resources<</Font<</F1 5 0 R>>>>>>",
            f"<</Length {len(draw)}>>stream\n{draw}\nendstream",
            "<</Type/Font/Subtype/Type1/BaseFont/Helvetica-Bold/FirstChar 0/LastChar 255"
            f"/Widths[{'600 ' * 256}]/ToUnicode 6 0 R>>",
            f"<</Length {len(letters)}>>stream\n{letters}\nendstream"]
        path = os.path.join(self.tmp, "letters.pdf")
        with open(path, "w", encoding="ascii", newline="\n") as f:
            f.write("%PDF-1.7\n" + "".join(f"{n} 0 obj\n{body}\nendobj\n" for n, body in enumerate(objects, 1))
                    + "trailer\n<</Root 1 0 R/Size 7>>\n%%EOF")
        return docx.Document(adapter.convert_pdf_to_docx(path, {}, self.tmp)["document"]["path"])

    def settings(self, element, *names):
        return [element.find(".//{*}" + name) is not None for name in names]

    def test_reads_arabic_urdu_and_hebrew_from_the_right(self):
        for shown, read in (
            ("یلع دمحم", "محمد علی"),
            ("2024 رہش", "شہر 2024"),
            ("%12.5 ناخ Office 15 دمحم", "محمد Office 15 خان 12.5%"),
            ("(250) םולש", "שלום (250)"),
            ("روہلا", "لاہور"),
        ):
            with self.subTest(read=read):
                document = self.from_letters((40, 200, shown, 20))
                self.assertEqual(self.words(document), read)
                paragraph = next(p for p in document.paragraphs if p.text.strip())
                self.assertEqual(self.settings(paragraph._p, "bidi"), [True])
                # Word has a font size and weight of its own for these letters
                run = next(run for run in paragraph.runs if read[0] in run.text)
                self.assertEqual(self.settings(run._r, "rtl", "szCs", "bCs"), [True] * 3)
                self.assertEqual(run._r.find(".//{*}szCs").values(), ["40"])

    def test_uses_the_notes_about_letters_that_a_font_puts_together(self):
        document = self.from_letters((40, 200, ["د", "م", ("ٮ", "ب"), ("\x01", "م")], 20))
        self.assertEqual(self.words(document), "مبمد")

    def test_a_note_about_a_whole_phrase_costs_no_letters(self):
        phrase, shown = "علی محمد علی", "یلع دمحم یلع"
        plain = self.words(self.from_letters((40, 200, shown, 20)))
        self.assertEqual(plain, phrase)
        for name, line in (("one note", [(shown, phrase)]),
                           ("words around it", [*"ناخ ", (shown, phrase), *" رہش"]),
                           ("a short word", [*"یلع دمحم ", ("یلع", "علی")]),
                           ("a letter and a phrase", [("ٮ", "ب"), " ", (shown, phrase)])):
            with self.subTest(name):
                read = {"one note": phrase, "words around it": f"شہر {phrase} خان", "a short word": phrase,
                        "a letter and a phrase": f"{phrase} ب"}[name]
                self.assertEqual(self.words(self.from_letters((40, 200, line, 20))), read)

    def test_a_short_note_over_two_lines_costs_no_letters(self):
        for step in (1.2, 2):
            with self.subTest(step=step):
                document = self.from_letters((40, 200, [("دمحم\nیلع", "محمدعلی")], 20), step=step)
                self.assertEqual(self.words(document).split(), ["محمد", "علی"])

    def test_a_note_about_a_phrase_with_punctuation_costs_no_words(self):
        """The library keeps only the full stop of such a phrase, so nothing in its text says that there is Arabic."""
        for sign in ".،!:؟۔":
            with self.subTest(sign=sign):
                document = self.from_letters((40, 200, [(sign + "یلع دمحم", "محمد علی" + sign)], 20))
                self.assertEqual(self.words(document), "محمد علی" + sign)
        document = self.from_letters((40, 200, [*"He said ", ("یلع دمحم", "محمد علی"), "."], 20))
        self.assertEqual(self.words(document), "He said محمد علی.")

    def test_a_note_inside_a_note_repeats_no_letters(self):
        for inner in (0, 1, 2):
            with self.subTest(inner=inner):
                line = [(letter, letter) if n == inner else letter for n, letter in enumerate("یلع")]
                document = self.from_letters((40, 200, line, 20), after=" EMC",
                                             draw="/Span<</ActualText<FEFF0639064406CC>>>BDC")
                self.assertEqual(self.words(document), "علی")

    def test_a_damaged_note_about_a_letter_is_ignored(self):
        document = self.from_letters((40, 200, ["د", "م", ("ح", "\ud800"), "م"], 20))
        self.assertEqual(self.words(document), "محمد")

    def test_keeps_text_that_cuts_out_a_picture(self):
        document = self.from_letters((40, 200, "ناونع", 20), draw="7 Tr")
        self.assertEqual(sorted(self.words(document)), sorted("عنوان"))

    def test_letters_drawn_twice_to_look_bold_are_read_once(self):
        document = self.from_letters((40, 200, "دممحم 11", 20), (41, 199, "دممحم 11", 20))
        self.assertEqual(self.words(document), "11 محممد")

    def test_puts_words_that_a_pdf_draws_one_by_one_in_order(self):
        # Chrome draws a line in pieces, which do not go from one side to the other
        document = self.from_letters((100, 200, "دمحم", 10), (70, 200, "یلع ", 10),
                                     (130, 200, "Ali ", 10), (76, 186, "ناخ", 10), (100, 186, "ب", 10))
        self.assertEqual(self.words(document),
                         "Ali محمد علی ب خان")

    def test_starts_right_to_left_paragraphs_at_the_right(self):
        document = self.from_letters((280, 200, "یلع دمحم", 10), (40, 100, "ناخ", 10))
        first, last = [p for p in document.paragraphs if p.text.strip()]
        # In such a paragraph, "left" is what Word calls the side where lines start
        self.assertEqual((first.alignment, last.alignment), (WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.RIGHT))

    def test_reads_every_cell_of_a_right_to_left_table_by_itself(self):
        borders = "".join(f"{x} 150 m {x} 230 l S " for x in (40, 140, 240)) + "".join(
            f"40 {y} m 240 {y} l S " for y in (150, 190, 230))
        document = self.from_letters((50, 205, "رہش", 10), (150, 205, "مان", 10),
                                     (50, 165, "2024 روہلا", 10), (150, 165, "یلع دمحم", 10),
                                     draw=borders)
        self.assertEqual([[cell.text.strip() for cell in row.cells] for row in document.tables[0].rows],
                         [["شہر", "نام"], ["لاہور 2024", "محمد علی"]])

    def test_leaves_english_text_running_to_the_right(self):
        for shown, read in (("The report (2024).", None), ("The word یلع دمحم is a name.",
                                                           "The word محمد علی is a name.")):
            with self.subTest(shown=shown):
                document = self.from_letters((40, 200, shown, 10))
                self.assertEqual(self.words(document), read or shown)
                self.assertEqual(self.settings(document.element, "bidi", "rtl"), [False, read is not None])
                self.assertFalse(any(run.font.rtl for p in document.paragraphs for run in p.runs if "T" in run.text))

    def test_names_a_page_that_cannot_be_converted(self):
        def draw(pdf):
            for number in range(3):
                pdf.new_page().insert_text((72, 100), f"Page {number}")
        real = Page.parse

        def fail(page, **settings):
            if page.id == 1:
                raise IndexError("broken table")
            return real(page, **settings)
        with mock.patch.object(Page, "parse", fail), self.assertRaisesRegex(ValueError, "page 2.*start_page"):
            self.convert(draw)

    def test_locked_pdf_says_what_to_do(self):
        def draw(pdf):
            pdf.new_page()
            return {"encryption": fitz.PDF_ENCRYPT_AES_256, "user_pw": "u", "owner_pw": "o"}
        with self.assertRaisesRegex(ValueError, "document.pdf.decrypt"):
            self.convert(draw)


    def test_the_same_pdf_gives_the_same_docx(self):
        files = []
        for _ in range(2):
            reply = self.call({"method": "invoke", "params": {
                "capability": "document.convert.pdf-to-docx@1", "settings": {},
                "inputs": {"document": {"path": PDF, "format": "pdf"}}, "output_dir": tempfile.mkdtemp(dir=self.tmp)}})[0]
            path = reply["result"]["outputs"]["document"]["path"]
            with zipfile.ZipFile(path) as zf:  # every part was stamped with the time it was written
                self.assertEqual({info.date_time for info in zf.infolist()}, {(1980, 1, 1, 0, 0, 0)})
                self.assertIsNone(zf.testzip())
            with open(path, "rb") as f:
                files.append(f.read())
        self.assertEqual(files[0], files[1])


if __name__ == "__main__":
    unittest.main()
