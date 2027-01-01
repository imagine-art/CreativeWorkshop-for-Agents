"""Provider tests for PyMuPDF redaction adapter."""
import base64
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
import zipfile

import fitz
from PIL import Image, ImageChops, ImageCms, ImageDraw, ImageStat

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")
PDF = os.path.join(ROOT, "conformance", "fixtures", "document", "sample.pdf")


class AdapterTestCase(unittest.TestCase):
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


class LockedPdfTests(AdapterTestCase):
    def test_a_password_protected_pdf_is_not_called_invalid(self):
        path = os.path.join(self.tmp, "locked.pdf")
        with fitz.open() as doc:
            doc.new_page()
            doc.save(path, encryption=fitz.PDF_ENCRYPT_AES_256, user_pw="open", owner_pw="own")
        for capability, settings in (("document.pdf.redact", {"terms": "a"}), ("document.pdf.compress", {})):
            error = self.call({"method": "invoke", "params": {
                "capability": capability + "@1", "settings": settings, "inputs": {"document": {"path": path}},
                "output_dir": tempfile.mkdtemp(dir=self.tmp)}})[0]["error"]["data"]
            self.assertIn("document.pdf.decrypt", error["fix"], capability)

    def test_a_missing_file_is_not_treated_as_a_locked_pdf_because_of_its_name(self):
        path = os.path.join(self.tmp, "this PDF is password-protected.pdf")
        error = self.call({"method": "invoke", "params": {
            "capability": "document.pdf.compress@1", "settings": {}, "inputs": {"document": {"path": path}},
            "output_dir": tempfile.mkdtemp(dir=self.tmp)}})[0]["error"]["data"]
        self.assertNotIn("document.pdf.decrypt", error["fix"])


class PyMuPdfTests(AdapterTestCase):
    def test_redacts_matching_text_permanently(self):
        res = self.call({"method": "invoke", "params": {
            "capability": "document.pdf.redact@1",
            "settings": {"terms": "CreativeWorkshop", "box": "", "page": 0, "fill": "#000000"},
            "inputs": {"document": {"path": PDF, "format": "pdf"}}, "output_dir": self.tmp,
        }})[0]["result"]["outputs"]["document"]
        self.assertGreater(res["props"]["redactions"], 0)
        with fitz.open(res["path"]) as doc:
            text = "\n".join(p.get_text() for p in doc)
        self.assertNotIn("CreativeWorkshop", text)

    def test_box_must_intersect_the_selected_page(self):
        valid, *invalid = self.call(*({"method": "invoke", "params": {
            "capability": "document.pdf.redact@1",
            "settings": {"terms": "", "box": box, "page": page},
            "inputs": {"document": {"path": PDF}}, "output_dir": tempfile.mkdtemp(dir=self.tmp),
        }} for page, box in [(2, "0,0,20,20"), (3, "0,0,20,20"), (1, "20,0,10,20"),
                            (1, "3000,3000,3050,3050"), (1, "0,0,inf,10")]))
        self.assertEqual(valid["result"]["outputs"]["document"]["props"]["redactions"], 1)
        for response in invalid:
            self.assertIn("error", response)

    def redact_lines(self, lines, term, *, spacing=14, angle=0):
        """Redact a term on a page with the lines, and return what can still be read."""
        path = os.path.join(self.tmp, "lines.pdf")
        with fitz.open() as doc:
            page = doc.new_page()
            across, down = {0: (0, spacing), 90: (spacing, 0), 180: (0, -spacing), 270: (-spacing, 0)}[angle]
            writer = fitz.TextWriter(page.rect)
            plain = all(line.isascii() for line in lines)
            for i, line in enumerate(lines):
                if plain:
                    page.insert_text((300 + across * i, 400 + down * i), line, fontsize=12, rotate=angle)
                else:
                    writer.append((100, 400 + spacing * i), line, font=fitz.Font("cjk"), fontsize=12)
            if not plain:
                writer.write_text(page)
            doc.save(path)
        output = self.call({"method": "invoke", "params": {
            "capability": "document.pdf.redact@1", "settings": {"terms": term}, "inputs": {"document": {"path": path}},
            "output_dir": self.tmp}})[0]["result"]["outputs"]["document"]
        with fitz.open(output["path"]) as doc:
            text = doc[0].get_text(flags=fitz.TEXTFLAGS_TEXT & ~fitz.TEXT_DEHYPHENATE)
        return " ".join(text.split()), output["props"]["redactions"]

    def test_redacts_a_term_however_the_pdf_writes_it(self):
        for lines, term, rest in (
            (("the Confi-", "dential file"), "Confidential", "the file"),
            (("the Confi\u2010", "dential file"), "confidential", "the file"),
            (("mail jane.roe@exam", "ple.com now"), "jane.roe@example.com", "mail now"),
            (("id 35202-", "1234567-1 ok"), "35202-1234567-1", "id ok"),
            (("O\u2019Brien said",), "O'Brien", "said"),
            (("Mr O'Brien",), "O\u2019Brien", "Mr"),
            (("call 0300\u20131234567 now",), "0300-1234567", "call now"),
            (("Con\u00adfidential text",), "Confidential", "text"),
            (("Jose\u0301 lives",), "Jos\u00e9", "lives"),
            (("John", "Smith left"), "john smith", "left"),
        ):
            with self.subTest(lines=lines, term=term):
                self.assertEqual(self.redact_lines(lines, term)[0], rest)

    def test_redacts_soft_hyphens_at_line_breaks(self):
        for lines, term in ((("Confi\u00ad", "dential file"), "Confidential"),
                            (("S\u00ad", "ecret file"), "Secret"),
                            (("Se\u00ad ", "cret file"), "Secret")):
            with self.subTest(lines=lines):
                text, count = self.redact_lines(lines, term)
                self.assertEqual(text, "file")
                self.assertGreater(count, 0)

    def test_redaction_does_not_join_separate_words(self):
        for lines, term in (
            (("we play music", "at home"), "cat"),
            (("Rooms 20", "24 beds", "Tel 555-0", "199 people"), "2024, 555-0199"),
            (("pages 20-", "24 are missing"), "2024"),
            (("1,2,3,1", "2,30"), "12"),
            (("Jos\u00e9 and Ren\u00e9e", "x\u00b2"), "Jose, Rene, x2"),
        ):
            with self.subTest(lines=lines, term=term):
                self.assertEqual(self.redact_lines(lines, term), (" ".join(lines), 0))

    def test_redaction_also_applies_the_marks_already_in_the_file(self):
        path = os.path.join(self.tmp, "marked.pdf")
        with fitz.open() as doc:
            page = doc.new_page()
            page.insert_text((50, 100), "John is here")
            page.insert_text((50, 200), "pending SECRETWORD there")
            page.add_redact_annot(page.search_for("SECRETWORD")[0])
            doc.save(path)
        out = self.call({"method": "invoke", "params": {
            "capability": "document.pdf.redact@1", "settings": {"terms": "John"}, "inputs": {"document": {"path": path}},
            "output_dir": self.tmp}})[0]["result"]["outputs"]["document"]["path"]
        with fitz.open(out) as doc:
            self.assertEqual(doc[0].get_text().split(), ["is", "here", "pending", "there"])

    def test_redaction_keeps_the_lines_around_a_term(self):
        for angle in (0, 90, 180, 270):
            for spacing in (12, 14, 18):
                with self.subTest(angle=angle, spacing=spacing):
                    self.assertEqual(self.redact_lines(("Agjy Agjy Agjy", "xx yy John yy", "Agjy Agjy Agjy"), "John", spacing=spacing, angle=angle),
                                     ("Agjy Agjy Agjy xx yy yy Agjy Agjy Agjy", 1))

    def test_redaction_covers_the_whole_word_and_the_picture_below(self):
        path = os.path.join(self.tmp, "scan.pdf")
        with fitz.open() as doc:
            page = doc.new_page()
            picture = fitz.Pixmap(fitz.csRGB, (0, 0, 200, 60))
            picture.clear_with(255)
            picture.set_rect((50, 0, 100, 60), (255, 0, 0))
            page.insert_image((50, 50, 250, 110), pixmap=picture)
            page.insert_text((102, 85), "John", render_mode=3)
            place = page.search_for("John")[0]
            page.insert_text((60, 200), "a page with words")
            doc.save(path)
        out = self.call({"method": "invoke", "params": {
            "capability": "document.pdf.redact@1", "settings": {"terms": "John"}, "inputs": {"document": {"path": path}},
            "output_dir": self.tmp}})[0]["result"]["outputs"]["document"]["path"]
        with fitz.open(out) as doc:
            shown = doc[0].get_pixmap(clip=place + (1, 1, -1, -1))
            self.assertTrue(shown.is_unicolor)
            self.assertEqual(shown.pixel(1, 1), (0, 0, 0))
            for image in doc[0].get_images():
                inside = fitz.Pixmap(doc, image[0])
                self.assertNotEqual(inside.pixel(int((place.x0 + place.x1) / 2 - 50), int((place.y0 + place.y1) / 2 - 50))[:3], (255, 0, 0))

    def test_a_box_covers_what_it_covers_on_the_page_as_shown(self):
        """Scanners and phones often store a page lying on its side and only note how it has to be turned."""
        for turn in (0, 90, 180, 270):
            with self.subTest(turn=turn):
                source = os.path.join(self.tmp, f"turned-{turn}.pdf")
                with fitz.open() as doc:
                    page = doc.new_page(width=300, height=420)
                    page.set_rotation(turn)
                    back = page.derotation_matrix
                    page.insert_text(fitz.Point(20, 40) * back, "SECRET", rotate=turn)
                    page.insert_text(fitz.Point(150, 200) * back, "public", rotate=turn)
                    field = fitz.Widget()
                    field.field_type, field.field_name, field.field_value = fitz.PDF_WIDGET_TYPE_TEXT, "n", "SECRET"
                    field.rect = (fitz.Rect(20, 60, 90, 80) * back).normalize()
                    page.add_widget(field)
                    page.add_highlight_annot((fitz.Rect(20, 85, 90, 95) * back).normalize()).set_info(content="SECRET")
                    page.add_highlight_annot((fitz.Rect(150, 210, 200, 220) * back).normalize()).set_info(content="public")
                    doc.save(source)
                res = self.call({"method": "invoke", "params": {
                    "capability": "document.pdf.redact@1", "settings": {"terms": "", "box": "10,10,100,100"},
                    "inputs": {"document": {"path": source}}, "output_dir": tempfile.mkdtemp(dir=self.tmp),
                }})[0]["result"]["outputs"]["document"]
                with fitz.open(res["path"]) as doc:
                    page = doc[0]
                    self.assertEqual(page.get_text().split(), ["public"])
                    self.assertEqual(list(page.widgets()), [])
                    self.assertEqual([note.info["content"] for note in page.annots()], ["public"])
                    seen = page.get_pixmap(annots=False)
                    self.assertEqual({seen.pixel(*place) for place in ((12, 12), (98, 12), (12, 98), (98, 98))}, {(0, 0, 0)})
                    self.assertEqual({seen.pixel(*place) for place in ((8, 50), (102, 50), (50, 8), (50, 102))}, {(255, 255, 255)})

    def test_redacts_notes_fields_bookmarks_and_metadata(self):
        source = os.path.join(self.tmp, "hidden.pdf")
        with fitz.open() as doc:
            page = doc.new_page()
            page.add_text_annot((72, 200), "SECRET note")
            field = fitz.Widget()
            field.field_type, field.field_name, field.field_value = fitz.PDF_WIDGET_TYPE_TEXT, "n", "SECRET"
            field.rect = fitz.Rect(72, 300, 350, 330)
            page.add_widget(field)
            doc.set_toc([[1, "SECRET chapter", 1]])
            doc.set_metadata({"title": "SECRET title"})
            doc.save(source)
        for settings in ({"terms": "secret"}, {"terms": "", "box": "60,180,400,340"}):
            with self.subTest(settings=settings):
                res = self.call({"method": "invoke", "params": {
                    "capability": "document.pdf.redact@1", "settings": settings,
                    "inputs": {"document": {"path": source}}, "output_dir": tempfile.mkdtemp(dir=self.tmp),
                }})[0]["result"]["outputs"]["document"]
                with fitz.open(res["path"]) as doc:
                    self.assertEqual(list(doc[0].annots()), [])
                    self.assertEqual(list(doc[0].widgets()), [])
                    if settings["terms"]:
                        self.assertEqual(doc.get_toc(), [[1, "[redacted]", 1]])
                        self.assertEqual(doc.metadata["title"], "")

    def test_redacts_what_the_page_does_not_show(self):
        source = os.path.join(self.tmp, "unseen.pdf")
        with fitz.open() as doc:
            page = doc.new_page()
            page.insert_text((72, 200), "SECRET layer", oc=doc.add_ocg("draft", on=False))
            page.insert_text((72, 60), "SECRET cropped")
            page.insert_text((72, 300), "keep")
            field = fitz.Widget()
            field.field_type, field.field_name = fitz.PDF_WIDGET_TYPE_COMBOBOX, "n"
            field.choice_values, field.field_value = ["SECRET", "other"], "other"
            field.rect = fitz.Rect(72, 400, 350, 430)
            page.add_widget(field)
            page.set_cropbox(fitz.Rect(0, 100, 595, 842))
            doc.save(source)
        res = self.call({"method": "invoke", "params": {
            "capability": "document.pdf.redact@1", "settings": {"terms": "secret"},
            "inputs": {"document": {"path": source}}, "output_dir": self.tmp,
        }})[0]["result"]["outputs"]["document"]
        self.assertEqual(res["props"]["redactions"], 3)
        with fitz.open(res["path"]) as doc:
            self.assertEqual([layer["on"] for layer in doc.get_ocgs().values()], [False])
            self.assertEqual(doc[0].get_text().strip(), "keep")
            for xref in range(1, doc.xref_length()):
                saved = doc.xref_object(xref).encode() + (doc.xref_stream(xref) or b"" if doc.xref_is_stream(xref) else b"")
                self.assertNotIn(b"SECRET", saved)
                self.assertNotIn("SECRET".encode().hex().encode(), saved)

    def redact(self, source, terms):
        return self.call({"method": "invoke", "params": {
            "capability": "document.pdf.redact@1", "settings": {"terms": terms},
            "inputs": {"document": {"path": source}}, "output_dir": tempfile.mkdtemp(dir=self.tmp),
        }})[0]

    def test_redacts_text_stored_outside_the_pages(self):
        source = os.path.join(self.tmp, "stored.pdf")
        with fitz.open() as doc:
            page = doc.new_page()
            page.insert_text((72, 72), "keep", oc=doc.add_ocg("SECRET layer name"))
            doc.set_metadata({"title": "keep"})
            doc.xref_set_key(int(doc.xref_get_key(-1, "Info")[1].split()[0]), "Client", "(SECRET property)")
            root, figure, xml = (doc.get_new_xref() for _ in range(3))
            doc.update_object(figure, f"<</Type/StructElem/S/Figure/P {root} 0 R/Alt(Photo of SECRET)>>")
            doc.update_object(root, f"<</Type/StructTreeRoot/K[{figure} 0 R]>>")
            doc.update_object(xml, "<</Type/Metadata/Subtype/XML>>")
            doc.update_stream(xml, b"<a>SECRET</a>")
            doc.xref_set_key(page.xref, "Metadata", f"{xml} 0 R")
            doc.xref_set_key(doc.pdf_catalog(), "StructTreeRoot", f"{root} 0 R")
            doc.xref_set_key(doc.pdf_catalog(), "OpenAction", "<</S/JavaScript/JS(var n='SECRET')>>")
            doc.save(source)
        res = self.redact(source, "secret")["result"]["outputs"]["document"]
        self.assertEqual(res["props"]["redactions"], 5)
        with fitz.open(res["path"]) as doc:
            self.assertEqual((doc[0].get_text().strip(), doc.metadata["title"]), ("keep", "keep"))
            for xref in range(1, doc.xref_length()):
                self.assertNotIn("SECRET", doc.xref_object(xref))
                self.assertNotIn(b"SECRET", doc.xref_stream(xref) or b"")

    def test_redacts_the_copies_of_page_text(self):
        source = os.path.join(self.tmp, "copies.pdf")
        with fitz.open() as doc:
            for number in range(2):     # the second page only has the term in its hidden text
                page = doc.new_page()
                page.insert_text((72, 72), "SECRET" if number == 0 else "other")
                page.insert_text((72, 300), "keep")
                xref = page.get_contents()[0]
                doc.update_stream(xref, b"/Span <</ActualText (a \\(SECRET\\)) /MCID 0>> BDC\n"
                                  + doc.xref_stream(xref) + b"\nEMC /Span <</Alt (SEC)>> BDC EMC /Span <</Alt (RET)>> BDC EMC")
                thumb, private = doc.get_new_xref(), doc.get_new_xref()
                doc.update_object(thumb, "<</Width 1/Height 1/ColorSpace/DeviceGray/BitsPerComponent 8>>")
                doc.update_stream(thumb, b"\0")
                doc.update_object(private, "<<>>")
                doc.update_stream(private, b"SECRET")
                doc.xref_set_key(page.xref, "Thumb", f"{thumb} 0 R")
                doc.xref_set_key(page.xref, "PieceInfo", f"<</App<</Private {private} 0 R>>>>")
            form = doc.get_new_xref()
            doc.update_object(form, "<<>>")
            doc.update_stream(form, b"<name>SECRET</name>")
            doc.xref_set_key(doc.pdf_catalog(), "AcroForm", f"<</Fields[]/XFA[(datasets) {form} 0 R]>>")
            doc.save(source)
        for settings in ({"terms": "secret"}, {"terms": "", "box": "60,50,200,90", "page": 1}):
            res = self.call({"method": "invoke", "params": {
                "capability": "document.pdf.redact@1", "settings": settings,
                "inputs": {"document": {"path": source}}, "output_dir": tempfile.mkdtemp(dir=self.tmp),
            }})[0]["result"]["outputs"]["document"]
            with fitz.open(res["path"]) as doc, self.subTest(settings=settings):
                self.assertIn("keep", doc[0].get_text())
                self.assertNotIn("SECRET", doc[0].get_text())
                self.assertNotIn(b"ActualText", doc[0].read_contents())
                self.assertEqual(doc.xref_get_key(doc[0].xref, "Thumb")[0], "null")
                if settings["terms"]:
                    for xref in range(1, doc.xref_length()):
                        self.assertNotIn(b"SECRET", doc.xref_stream(xref) or b"")

    def test_scan_without_matches_is_refused(self):
        source = os.path.join(self.tmp, "scan.pdf")
        with fitz.open(PDF) as typed, fitz.open() as doc:
            page = doc.new_page()
            page.insert_image(page.rect, pixmap=typed[0].get_pixmap())
            page.insert_text((72, 20), "Page 1")
            doc.save(source)
        self.assertIn("page 1 is a picture", self.redact(source, "CreativeWorkshop")["error"]["message"])
        self.assertIn("page 1 is a picture", self.redact(source, "Page")["error"]["message"])

    def test_redaction_keeps_unrelated_reading_text(self):
        source = os.path.join(self.tmp, "reading.pdf")
        with fitz.open() as doc:
            page = doc.new_page()
            for y, words, spoken in [(72, "Hello Jane Roe", "Hello Jane Roe"), (300, "Other", "Useful description")]:
                page.insert_text((72, y), words)
                x = page.get_contents()[-1]
                doc.update_stream(x, b"/Span <</ActualText (" + spoken.encode() + b") /MCID 0>> BDC\n"
                                  + doc.xref_stream(x) + b"\nEMC\n")
            doc.save(source)
        for settings in ({"terms": "Jane Roe"}, {"box": "101,60,154,80", "terms": ""}):
            with self.subTest(settings=settings):
                output = self.call({"method": "invoke", "params": {
                    "capability": "document.pdf.redact@1", "settings": settings,
                    "inputs": {"document": {"path": source}}, "output_dir": tempfile.mkdtemp(dir=self.tmp),
                }})[0]["result"]["outputs"]["document"]
                with fitz.open(output["path"]) as saved:
                    self.assertNotIn("Jane Roe", saved[0].get_text())
                    self.assertNotIn(b"Jane Roe", saved[0].read_contents())
                    self.assertIn("Useful description", saved[0].get_text())

    def test_hidden_terms_with_comments_and_split_tags(self):
        source = os.path.join(self.tmp, "tags.pdf")
        with fitz.open() as doc:
            page = doc.new_page()
            page.insert_text((72, 72), "keep")
            x = page.get_contents()[0]
            doc.update_stream(x, doc.xref_stream(x)
                              + b"\n/Span << /Alt (Jane Roe) >>  % producer comment between tokens\n              DP"
                              + b"\n/Span << /ActualText (Ja) >> BDC EMC /Span << /ActualText (ne Roe) >> BDC EMC"
                              + b"\n/Span << /Alt (keep this) >> DP")
            doc.save(source)
        output = self.redact(source, "Jane Roe")["result"]["outputs"]["document"]
        with fitz.open(output["path"]) as saved:
            data = saved[0].read_contents()
            self.assertNotIn(b"Jane Roe", data)
            self.assertNotIn(b"ne Roe", data)
            self.assertIn(b"keep this", data)

    def test_redaction_keeps_other_named_destinations(self):
        source = os.path.join(self.tmp, "names.pdf")
        for tree in (False, True):
            with self.subTest(tree=tree):
                with fitz.open() as doc:
                    page = doc.new_page()
                    page.insert_text((72, 72), "keep")
                    spot = f"[{page.xref} 0 R /Fit]"
                    if tree:
                        doc.xref_set_key(doc.pdf_catalog(), "Names", f"<</Dests<</Kids[<</Limits[(A)(Jane Roe)]"
                                         f"/Names[(A){spot}(Jane Roe){spot}]>><</Limits[(Z)(Z)]/Names[(Z){spot}]>>]>>>>")
                    else:
                        doc.xref_set_key(doc.pdf_catalog(), "Dests", f"<</A{spot}/Jane#20Roe{spot}/Z{spot}>>")
                    doc.save(source)
                output = self.redact(source, "Jane Roe")["result"]["outputs"]["document"]
                with fitz.open(output["path"]) as saved:
                    self.assertEqual(set(saved.resolve_names()), {"A", "Z"})
                    self.assertEqual(saved.resolve_names()["Z"]["page"], 0)
                    self.assertNotIn("Jane", saved.xref_object(saved.pdf_catalog()))

    def test_a_scan_cannot_be_skipped_after_an_unrelated_match(self):
        source = os.path.join(self.tmp, "mixed.pdf")
        with fitz.open(PDF) as typed, fitz.open() as doc:
            doc.new_page().insert_text((72, 72), "SECRET")
            scan = doc.new_page(width=200, height=400)
            for y in [0, 200]:
                scan.insert_image((0, y, 200, y + 200), pixmap=typed[0].get_pixmap(), keep_proportion=False)
            scan.set_rotation(90)
            doc.set_metadata({"title": "SECRET"})
            doc.save(source)
        self.assertIn("page 2 is a picture", self.redact(source, "SECRET")["error"]["message"])

    def test_private_metadata_does_not_count_as_a_match(self):
        source = os.path.join(self.tmp, "private.pdf")
        with fitz.open() as doc:
            page = doc.new_page()
            page.insert_text((72, 72), "keep")
            doc.xref_set_key(page.xref, "PieceInfo", "<</App<</Private (unrelated)>>>>")
            x = doc.get_new_xref()
            doc.update_object(x, "<< /Unused (unused) >>")
            doc._deleteObject(x)
            doc.save(source)
        output = self.redact(source, "missing")["result"]["outputs"]["document"]
        self.assertEqual(output["props"]["redactions"], 0)
        with fitz.open(output["path"]) as saved:
            self.assertIn("unrelated", saved.xref_get_key(saved[0].xref, "PieceInfo")[1])

    def test_redacts_link_and_bookmark_addresses(self):
        source = os.path.join(self.tmp, "links.pdf")
        area = fitz.Rect(72, 60, 150, 76)
        with fitz.open() as doc:
            page = doc.new_page()
            page.insert_text((72, 72), "Email me")
            for uri in ("mailto:jane.roe@example.com", "https://example.com/?q=jane%2Eroe",
                        "https://example.com/?q=Re:+jane.roe", "https://example.com/ok"):
                page.insert_link({"kind": fitz.LINK_URI, "from": area, "uri": uri})
            page.insert_link({"kind": fitz.LINK_GOTOR, "from": area, "file": "jane.roe.pdf", "page": 0})
            doc.set_toc([[1, "Contact", 1, {"kind": fitz.LINK_URI, "uri": "mailto:jane.roe@example.com"}],
                         [1, "Start", 1]])
            doc.save(source)
        res = self.call({"method": "invoke", "params": {
            "capability": "document.pdf.redact@1", "settings": {"terms": "Jane.Roe,re: jane"},
            "inputs": {"document": {"path": source}}, "output_dir": self.tmp,
        }})[0]["result"]["outputs"]["document"]
        self.assertEqual(res["props"]["redactions"], 5)
        with fitz.open(res["path"]) as doc:
            self.assertEqual([link["uri"] for link in doc[0].get_links()], ["https://example.com/ok"])
            contact, start = doc.get_toc(simple=False)
            self.assertEqual((contact[1], contact[3].get("uri")), ("Contact", None))
            self.assertEqual(start[1:3], ["Start", 1])
            objects = "".join(doc.xref_object(x) for x in range(1, doc.xref_length()))
        self.assertNotIn("roe", objects)

    def test_redacts_every_kind_of_link(self):
        for name, link in (("written in the page", "/A<</S/URI/URI(mailto:jane.roe@example.com)>>"),
                           ("description", "/Contents(Mail jane.roe)/A<</S/URI/URI(https://example.com/a)>>"),
                           ("named place", "/Dest(jane.roe)"), ("named place, old style", "/Dest/jane.roe"),
                           ("script", "/A<</S/JavaScript/JS(app.alert\\('jane.roe'\\))>>"),
                           ("second action", "/A<</S/Named/N/NextPage/Next[<</S/URI/URI(mailto:jane.roe@e.com)>>]>>"),
                           ("form address", "/A<</S/SubmitForm/F<</FS/URL/F(https://example.com/jane.roe)>>>>")):
            for inline in (True, False):
                with self.subTest(name=name, inline=inline):
                    source = os.path.join(self.tmp, "links.pdf")
                    body = "<</Type/Annot/Subtype/Link/Rect[72 700 150 720]%s>>"
                    with fitz.open() as doc:
                        page, items = doc.new_page(), []
                        for text in (link, "/A<</S/URI/URI(https://example.com/ok)>>"):
                            items.append(body % text)
                            if not inline:
                                xref = doc.get_new_xref()
                                doc.update_object(xref, items[-1])
                                items[-1] = f"{xref} 0 R"
                                # tagged PDFs, such as Word's, also refer to each link from their structure
                                doc.xref_set_key(doc.pdf_catalog(), f"StructTreeRoot/K{xref}", items[-1])
                        doc.xref_set_key(page.xref, "Annots", f"[{' '.join(items)}]")
                        doc.save(source)
                    res = self.call({"method": "invoke", "params": {
                        "capability": "document.pdf.redact@1", "settings": {"terms": "jane.roe"},
                        "inputs": {"document": {"path": source}}, "output_dir": self.tmp,
                    }})[0]["result"]["outputs"]["document"]
                    self.assertEqual(res["props"]["redactions"], 1)
                    with fitz.open(res["path"]) as doc:
                        self.assertEqual([link["uri"] for link in doc[0].get_links()], ["https://example.com/ok"])
                        self.assertNotIn("roe", "".join(doc.xref_object(x) for x in range(1, doc.xref_length())))

    def test_box_on_a_rotated_page_removes_only_the_links_it_covers(self):
        for rotation in (0, 90, 180, 270):
            with self.subTest(rotation=rotation):
                source = os.path.join(self.tmp, "rotated.pdf")
                with fitz.open() as doc:
                    page = doc.new_page()
                    page.set_rotation(rotation)
                    back = page.derotation_matrix
                    page.set_rotation(0)
                    # The first is under the box as the page is shown. The second would be, if the turn were forgotten.
                    stored = fitz.Rect(110, 310, 150, 330)
                    beside = fitz.Rect(300, 100, 340, 120) * back if rotation == 0 else stored
                    for uri, area in (("covered", stored * back), ("a", beside), ("b", fitz.Rect(200, 110, 290, 150) * back)):
                        page.insert_link({"kind": fitz.LINK_URI, "from": area.normalize(), "uri": f"https://e.com/{uri}"})
                    page.set_rotation(rotation)
                    doc.save(source)
                res = self.call({"method": "invoke", "params": {
                    "capability": "document.pdf.redact@1", "settings": {"terms": "", "box": "100,300,160,520"},
                    "inputs": {"document": {"path": source}}, "output_dir": self.tmp,
                }})[0]["result"]["outputs"]["document"]
                with fitz.open(res["path"]) as doc:
                    self.assertEqual([link["uri"] for link in doc[0].get_links()], ["https://e.com/a", "https://e.com/b"])

    def test_refuses_terms_when_files_are_attached(self):
        embedded, pinned, associated = (os.path.join(self.tmp, f"{n}.pdf") for n in ("embedded", "pinned", "associated"))
        with fitz.open() as doc:
            doc.new_page()
            doc.embfile_add("notes.txt", b"SECRET")
            doc.save(embedded)
        with fitz.open() as doc:
            doc.new_page().add_file_annot((72, 72), b"SECRET", "notes.txt")
            doc.save(pinned)
        with fitz.open() as doc:
            doc.new_page()
            note, spec = doc.get_new_xref(), doc.get_new_xref()
            doc.update_object(note, "<</Type/EmbeddedFile>>")
            doc.update_stream(note, b"SECRET")
            doc.update_object(spec, f"<</Type/Filespec/F(notes.txt)/EF<</F {note} 0 R>>>>")
            doc.xref_set_key(doc.pdf_catalog(), "AF", f"[{spec} 0 R]")
            doc.save(associated)
        for source in (embedded, pinned, associated):
            with self.subTest(source=os.path.basename(source)):
                by_term, by_box = self.call(*({"method": "invoke", "params": {
                    "capability": "document.pdf.redact@1", "settings": settings,
                    "inputs": {"document": {"path": source}}, "output_dir": tempfile.mkdtemp(dir=self.tmp),
                }} for settings in ({"terms": "SECRET"}, {"terms": "", "box": "300,300,350,350"})))
                self.assertIn("files attached", by_term["error"]["message"])
                self.assertIn("result", by_box)

    def test_compress_and_to_svg(self):
        comp = self.call({"method": "invoke", "params": {
            "capability": "document.pdf.compress@1",
            "settings": {"dpi": 120, "jpeg_quality": 70, "deflate": True},
            "inputs": {"document": {"path": PDF, "format": "pdf"}}, "output_dir": self.tmp,
        }})[0]["result"]["outputs"]["document"]
        self.assertTrue(os.path.isfile(comp["path"]))
        self.assertGreaterEqual(comp["props"]["pages"], 1)

        svg = self.call({"method": "invoke", "params": {
            "capability": "vector.convert.to-svg@1",
            "settings": {"page": 1, "text_as_path": True},
            "inputs": {"document": {"path": PDF, "format": "pdf"}}, "output_dir": self.tmp,
        }})[0]["result"]["outputs"]["vector"]
        with open(svg["path"], encoding="utf-8") as f:
            self.assertIn("<svg", f.read())

    def compress(self, doc, **settings):
        """Compress a document, returning the one before and the one after."""
        folder = tempfile.mkdtemp(dir=self.tmp)
        source = os.path.join(folder, "before.pdf")
        doc.save(source)
        doc.close()
        response = self.call({"method": "invoke", "params": {
            "capability": "document.pdf.compress@1", "settings": {"dpi": 72, "jpeg_quality": 80, **settings},
            "inputs": {"document": {"path": source}}, "output_dir": folder}})[0]
        out = response["result"]["outputs"]["document"]
        self.assertEqual(out["props"]["bytes"], os.path.getsize(out["path"]))
        before, after = fitz.open(source), fitz.open(out["path"])
        self.addCleanup(before.close)
        self.addCleanup(after.close)
        return before, after

    def difference(self, before, after):
        """The average difference between two first pages, from 0 (the same) to 255."""
        a, b = (doc[0].get_pixmap(dpi=72).samples for doc in (before, after))
        self.assertEqual(len(a), len(b))
        return sum(abs(x - y) for x, y in zip(a, b)) / len(a)

    @staticmethod
    def photo(width=600, height=400, space=fitz.csRGB):
        """A smooth colorful picture, like a photo."""
        pixels = bytes(channel for y in range(height) for x in range(width)
                       for channel in (x * 255 // width, y * 255 // height, 90 + (x + y) % 40))
        picture = fitz.Pixmap(fitz.csRGB, width, height, pixels, False)
        return picture if space is fitz.csRGB else fitz.Pixmap(space, picture)

    @staticmethod
    def raw(doc, dictionary, data=None):
        """Add an object written in PDF's own language."""
        xref = doc.get_new_xref()
        doc.update_object(xref, dictionary)
        if data is not None:
            doc.update_stream(xref, data, new=True)
        return xref

    def test_compressing_keeps_gradients_and_the_text_they_fill(self):
        doc = fitz.open()
        page = doc.new_page(width=200, height=200)
        font = self.raw(doc, "<</Type/Font/Subtype/Type1/BaseFont/Helvetica-Bold>>")
        shade = self.raw(doc, "<</ShadingType 2/ColorSpace/DeviceRGB/Coords[0 0 200 0]/Extend[true true]"
                              "/Function<</FunctionType 2/Domain[0 1]/C0[1 0 0]/C1[0 0 1]/N 1>>>>")
        page.insert_image((120, 20, 180, 60), pixmap=self.photo())
        photo = page.get_images()[0]
        doc.xref_set_key(page.xref, "Resources", f"<</Font<</F {font} 0 R>>/Shading<</S {shade} 0 R>>"
                         f"/Pattern<</P<</PatternType 2/Shading {shade} 0 R>>>>/XObject<</{photo[7]} {photo[0]} 0 R>>>>")
        doc.update_stream(page.get_contents()[-1], page.read_contents() + b"\nq 10 10 180 40 re W n /S sh Q "
                          b"/Pattern cs /P scn BT /F 40 Tf 10 80 Td (Title) Tj ET 10 60 100 10 re f")
        before, after = self.compress(doc)
        self.assertLess(self.difference(before, after), 1)
        self.assertLess(after[0].get_images()[0][2], 100)       # the photo on the same page is still made smaller

    def test_pictures_shrink_to_the_size_they_are_shown_at(self):
        for name, space in (("color", fitz.csRGB), ("gray", fitz.csGRAY), ("print", fitz.csCMYK)):
            with self.subTest(space=name):
                doc = fitz.open()
                page = doc.new_page(width=200, height=200)
                page.insert_image((10, 10, 160, 110), pixmap=self.photo(space=space))
                before, after = self.compress(doc)
                self.assertEqual(after[0].get_images()[0][2:4], (150, 100))
                self.assertLess(self.difference(before, after), 2)
                self.assertLess(os.path.getsize(after.name), os.path.getsize(before.name) / 2)

    def test_a_picture_used_twice_stays_sharp_in_its_larger_place(self):
        doc = fitz.open()
        page = doc.new_page(width=700, height=500)
        xref = page.insert_image((10, 10, 40, 30), pixmap=self.photo())
        page.insert_image((50, 50, 350, 250), xref=xref)
        self.assertEqual(self.compress(doc)[1][0].get_images()[0][2:4], (300, 200))

    def test_see_through_pictures_stay_see_through(self):
        picture = fitz.Pixmap(self.photo(), 1)
        picture.set_alpha(bytes(255 if x < 300 else 60 for _ in range(400) for x in range(600)))
        doc = fitz.open()
        page = doc.new_page(width=200, height=200)
        page.draw_rect((0, 0, 200, 200), fill=(0, 0.6, 0))
        page.insert_image((10, 10, 160, 110), pixmap=picture)
        before, after = self.compress(doc)
        self.assertLess(self.difference(before, after), 2)
        self.assertEqual(after[0].get_images()[0][2:4], (150, 100))
        mask = after[0].get_images()[0][1]
        self.assertEqual([after.xref_get_key(mask, key)[1] for key in ("Width", "Height")], ["150", "100"])

    def test_shared_transparency_keeps_enough_pixels_for_both_pictures(self):
        doc = fitz.open()
        page = doc.new_page(width=350, height=150)
        picture = fitz.Pixmap(self.photo(), 1)
        picture.set_alpha(bytes(255 if x % 40 < 20 else 60 for _ in range(400) for x in range(600)))
        first = page.insert_image((0, 0, 60, 40), pixmap=picture)
        second = page.insert_image((100, 0, 250, 100), pixmap=self.photo(space=fitz.csGRAY))
        doc.xref_set_key(second, "SMask", doc.xref_get_key(first, "SMask")[1])
        before, after = self.compress(doc)
        images = after[0].get_images()
        self.assertEqual([image[2] for image in images], [150, 150])
        self.assertEqual(images[0][1], images[1][1])
        self.assertGreaterEqual(int(after.xref_get_key(images[0][1], "Width")[1]), 150)
        self.assertLess(self.difference(before, after), 2)

    def test_pictures_that_state_their_color_range_are_shrunk_too(self):
        for name, space, decode in (("usual", fitz.csRGB, "[0 1 0 1 0 1]"), ("negative", fitz.csRGB, "[1 0 1 0 1 0]"),
                                    ("print photo from Photoshop", fitz.csCMYK, "[1 0 1 0 1 0 1 0]")):
            with self.subTest(range=name):
                doc = fitz.open()
                page = doc.new_page(width=200, height=200)
                xref = page.insert_image((10, 10, 160, 110), pixmap=self.photo(space=space))
                doc.xref_set_key(xref, "Decode", decode)
                before, after = self.compress(doc)
                self.assertEqual(after[0].get_images()[0][2:4], (150, 100))
                self.assertLess(self.difference(before, after), 2)

    def test_pictures_that_would_be_harmed_are_left_alone(self):
        stripes = bytes(0xF0 if (y // 2) % 2 else 0x0F for y in range(600) for _ in range(75))
        colors = bytes((x // 60) % 4 for _ in range(400) for x in range(600))
        for name, dictionary, data in (
                ("scan", "/Width 600/Height 600/BitsPerComponent 1/ColorSpace/DeviceGray", stripes),
                ("stencil", "/Width 600/Height 600/BitsPerComponent 1/ImageMask true", stripes),
                ("color key", "/Width 600/Height 400/BitsPerComponent 8/Mask[1 1]"
                              "/ColorSpace[/Indexed/DeviceRGB 3<FF000000FF000000FFFFFF00>]", colors)):
            with self.subTest(picture=name):
                doc = fitz.open()
                page = doc.new_page(width=200, height=200)
                page.draw_rect((0, 0, 200, 200), fill=(0.8, 0.9, 1))
                image = self.raw(doc, f"<</Type/XObject/Subtype/Image{dictionary}>>", data)
                doc.xref_set_key(page.xref, "Resources", f"<</XObject<</I {image} 0 R>>>>")
                doc.update_stream(page.get_contents()[-1], page.read_contents() + b"\nq 60 0 0 60 50 50 cm /I Do Q")
                before, after = self.compress(doc)
                self.assertEqual(self.difference(before, after), 0)
                self.assertEqual(after[0].get_images()[0][2:4], before[0].get_images()[0][2:4])

    def test_a_slightly_damaged_pdf_still_works(self):
        path = os.path.join(self.tmp, "damaged.pdf")
        doc = fitz.open()
        page = doc.new_page()
        page.insert_text((72, 72), "Still readable")
        doc.update_stream(page.get_contents()[-1], page.read_contents() + b"\n/Tag <<1 2>> BDC EMC")
        doc.save(path)      # a mistake in the page: MuPDF skips it and prints a warning
        doc.close()
        for name in ("document.pdf.compress", "document.pdf.redact", "vector.convert.to-svg"):
            with self.subTest(utility=name):
                replies = self.call({"method": "invoke", "params": {
                    "capability": f"{name}@1", "settings": {"terms": "readable"}, "inputs": {"document": {"path": path}},
                    "output_dir": tempfile.mkdtemp(dir=self.tmp)}})
                self.assertEqual(len(replies), 1)
                self.assertIn("result", replies[0])

    def test_a_picture_with_its_own_transparency_is_left_alone(self):
        data = io.BytesIO()
        Image.linear_gradient("L").resize((600, 400)).convert("LA").save(data, "JPEG2000")
        doc = fitz.open()
        page = doc.new_page(width=200, height=200)
        xref = page.insert_image((10, 10, 160, 110), pixmap=self.photo(space=fitz.csGRAY))
        doc.update_stream(xref, data.getvalue(), compress=False)
        doc.xref_set_key(xref, "Filter", "/JPXDecode")
        before, after = self.compress(doc)
        self.assertEqual(self.difference(before, after), 0)

    def test_one_damaged_picture_does_not_stop_the_others(self):
        doc = fitz.open()
        page = doc.new_page(width=200, height=200)
        page.insert_image((10, 10, 160, 110), pixmap=self.photo())
        damaged = page.insert_image((10, 120, 85, 170), pixmap=self.photo(500, 400))
        doc.update_stream(damaged, b"not a picture", compress=False)
        doc.xref_set_key(damaged, "Filter", "/DCTDecode")
        _, after = self.compress(doc)
        self.assertEqual({image[2] for image in after[0].get_images()}, {150, 500})

    def test_compressing_never_makes_a_pdf_bigger(self):
        doc = fitz.open()
        doc.new_page().insert_text((72, 72), "Already small")
        path = os.path.join(self.tmp, "small.pdf")
        doc.ez_save(path)
        doc.close()
        before, after = self.compress(fitz.open(path), deflate=False)
        self.assertLessEqual(os.path.getsize(after.name), os.path.getsize(before.name))
        self.assertIn("Already small", after[0].get_text())

    def test_fill_reads_short_hex_and_rejects_other_text(self):
        short, named = self.call(*({"method": "invoke", "params": {
            "capability": "document.pdf.redact@1",
            "settings": {"terms": "", "box": "0,0,20,20", "page": 1, "fill": fill},
            "inputs": {"document": {"path": PDF}}, "output_dir": tempfile.mkdtemp(dir=self.tmp),
        }} for fill in ("#fff", "white")))
        with fitz.open(short["result"]["outputs"]["document"]["path"]) as doc:
            self.assertEqual(doc[0].get_pixmap().pixel(10, 10), (255, 255, 255))
        self.assertIn("hex colour", named["error"]["message"])

    def test_redact_removes_links_that_carry_the_term(self):
        src = os.path.join(self.tmp, "linked.pdf")
        with fitz.open() as doc:
            page = doc.new_page()
            page.insert_text((72, 72), "Email us")
            for top, uri in ((60, "mailto:john%40acme.com"), (200, "https://example.com")):
                page.insert_link({"kind": fitz.LINK_URI, "from": fitz.Rect(60, top, 130, top + 20), "uri": uri})
            doc.save(src)
        res = self.call({"method": "invoke", "params": {
            "capability": "document.pdf.redact@1", "settings": {"terms": "john@acme.com"},
            "inputs": {"document": {"path": src}}, "output_dir": self.tmp,
        }})[0]
        with fitz.open(res["result"]["outputs"]["document"]["path"]) as doc:
            self.assertEqual([link["uri"] for link in doc[0].get_links()], ["https://example.com"])

    def booklet_request(self, source, out_dir, **settings):
        return {"method": "invoke", "params": {
            "capability": "document.pdf.booklet@1", "settings": settings,
            "inputs": {"document": {"path": source}}, "output_dir": out_dir,
        }}

    def booklet(self, source, **settings):
        return self.call(self.booklet_request(source, self.tmp, **settings))[0]

    def numbered_pdf(self, count, blank=None):
        path = os.path.join(self.tmp, "pages.pdf")
        with fitz.open() as doc:
            for number in range(1, count + 1):
                page = doc.new_page(width=200, height=300)
                if number != blank:
                    page.insert_text((95, 150), str(number))
            doc.save(path)
        return path

    def assert_booklet(self, source, expected, blanks, **settings):
        result = self.booklet(source, **settings)["result"]["outputs"]["document"]
        self.assertEqual(result["props"]["blank_pages"], blanks)
        self.assertEqual(result["props"]["pages"], len(expected))
        self.assertEqual(result["props"]["sheets"], len(expected) // 2)
        with fitz.open(result["path"]) as doc:
            self.assertEqual(len(doc), len(expected))
            for page, pair in zip(doc, expected):
                self.assertEqual(page.rect, fitz.Rect(0, 0, 842, 595))
                self.assertEqual(page.rotation, 0)
                halves = (fitz.Rect(x, 0, x + 421, 595) for x in (0, 421))
                self.assertEqual(tuple(page.get_text(clip=r).strip() for r in halves), pair)

    def test_print_layouts_keep_the_title_and_author(self):
        source = os.path.join(self.tmp, "titled.pdf")
        with fitz.open() as doc:
            doc.new_page().insert_text((50, 50), "Hello")
            doc.set_metadata({"title": "Annual report", "author": "Sara", "subject": "Sales", "keywords": "a, b"})
            doc.save(source)
        for layout in ("booklet", "impose", "mini-zine"):
            reply = self.call({"method": "invoke", "params": {
                "capability": f"document.pdf.{layout}@1", "settings": {},
                "inputs": {"document": {"path": source, "format": "pdf"}}, "output_dir": tempfile.mkdtemp(dir=self.tmp)}})[0]
            with fitz.open(reply["result"]["outputs"]["document"]["path"]) as made:
                told = [made.metadata[key] for key in ("title", "author", "subject", "keywords")]
            self.assertEqual(told, ["Annual report", "Sara", "Sales", "a, b"], layout)

    def test_booklet_produces_identical_pdf_bytes(self):
        source = self.numbered_pdf(4)
        replies = self.call(*(self.booklet_request(source, tempfile.mkdtemp(dir=self.tmp)) for _ in range(2)))
        first, second = (reply["result"]["outputs"]["document"]["path"] for reply in replies)
        with open(first, "rb") as a, open(second, "rb") as b:
            self.assertEqual(a.read(), b.read())

    def test_redact_produces_identical_pdf_bytes(self):
        replies = self.call(*({"method": "invoke", "params": {
            "capability": "document.pdf.redact@1", "settings": {"terms": "sample"},
            "inputs": {"document": {"path": PDF, "format": "pdf"}}, "output_dir": tempfile.mkdtemp(dir=self.tmp)}}
            for _ in range(2)))
        first, second = (reply["result"]["outputs"]["document"]["path"] for reply in replies)
        with open(first, "rb") as a, open(second, "rb") as b:
            self.assertEqual(a.read(), b.read())

    def test_compress_produces_identical_pdf_bytes(self):
        replies = self.call(*({"method": "invoke", "params": {
            "capability": "document.pdf.compress@1", "settings": {},
            "inputs": {"document": {"path": PDF, "format": "pdf"}}, "output_dir": tempfile.mkdtemp(dir=self.tmp)}}
            for _ in range(2)))
        first, second = (reply["result"]["outputs"]["document"]["path"] for reply in replies)
        with open(first, "rb") as a, open(second, "rb") as b:
            self.assertEqual(a.read(), b.read())

    def test_booklet_refuses_layers_before_hidden_artwork_can_appear(self):
        source = os.path.join(self.tmp, "layers.pdf")
        with fitz.open() as doc:
            draft = doc.add_ocg("Draft", on=False)
            page = doc.new_page()
            page.insert_text((50, 50), "Approved")
            page.insert_text((50, 90), "Proof only", oc=draft)
            doc.save(source)
        with fitz.open(source) as doc:
            self.assertNotIn("Proof only", doc[0].get_text())
        reply = self.booklet(source)
        self.assertIn("error", reply)
        self.assertIn("layers", reply["error"]["message"])
        self.assertFalse(os.path.exists(os.path.join(self.tmp, "booklet.pdf")))

    def test_booklet_orders_both_sides_from_the_outer_sheet_in(self):
        source = self.numbered_pdf(8)
        pairs = [("8", "1"), ("2", "7"), ("6", "3"), ("4", "5")]
        self.assert_booklet(source, pairs, 0)
        self.assert_booklet(source, [(b, a) for a, b in pairs], 0, binding="right")

    def test_booklet_pads_only_at_the_end_and_keeps_blank_backs(self):
        self.assert_booklet(self.numbered_pdf(1), [("", "1"), ("", "")], 3)
        self.assert_booklet(self.numbered_pdf(2), [("", "1"), ("2", "")], 2)
        self.assert_booklet(self.numbered_pdf(3), [("1", ""), ("3", "2")], 1, binding="right")
        self.assert_booklet(self.numbered_pdf(5, blank=3),
                            [("", "1"), ("2", ""), ("", ""), ("4", "5")], 3)

    def test_booklet_fits_rotated_crops_without_stretching_or_rasterizing(self):
        source = os.path.join(self.tmp, "mixed.pdf")
        with fitz.open() as doc:
            for angle in (0, 90, 180, 270):
                size = 100 if angle in (90, 180) else 200
                page = doc.new_page(width=320, height=500)
                crop = fitz.Rect(40, 50, 40 + size, 50 + 2 * size)
                page.draw_rect(crop, color=None, fill=(0, 0, 1))
                page.draw_rect((40, 50, 80, 90), color=None, fill=(1, 0, 0))
                page.insert_text((80, 160), "Sharp")
                page.set_cropbox(crop)
                page.set_rotation(angle)
            doc.save(source)

        result = self.booklet(source, paper="us-letter", margin_mm=12.7)["result"]["outputs"]["document"]
        with fitz.open(result["path"]) as doc:
            # Half a Letter sheet minus a half-inch inset leaves 324 x 540 points.
            # A 1:2 crop fills the height, a 2:1 crop fills the width.
            for page, corners in zip(doc, [((55, 370), (470, 55)), ((340, 240), (720, 550))]):
                self.assertEqual(page.rect, fitz.Rect(0, 0, 792, 612))
                self.assertEqual(page.get_images(), [])
                self.assertEqual(page.get_text().count("Sharp"), 2)
                boxes = [d["rect"] for d in page.get_drawings() if d["fill"] == (0, 0, 1)]
                self.assertEqual(len(boxes), 2)
                for box, target in zip(boxes, [(36, 225, 360, 387), (459, 36, 729, 576)]):
                    for actual, expected in zip(box, target):
                        self.assertAlmostEqual(actual, expected, places=2)
                pixels = page.get_pixmap()
                for x, y in corners:
                    self.assertEqual(pixels.pixel(x, y), (255, 0, 0))
        with fitz.open(source) as doc:
            self.assertEqual([p.rotation for p in doc], [0, 90, 180, 270])

    def test_booklet_prints_annotations_and_filled_fields_without_screen_notes(self):
        source = os.path.join(self.tmp, "form.pdf")
        with fitz.open() as doc:
            page = doc.new_page(width=300, height=400)
            page.add_freetext_annot((20, 20, 250, 50), "Approved")
            stamp = page.add_rect_annot((20, 60, 80, 120))
            stamp.set_colors(fill=(1, 0, 0))
            stamp.update()
            for y, flags in [(140, 0), (190, fitz.PDF_ANNOT_IS_PRINT | fitz.PDF_ANNOT_IS_HIDDEN)]:
                note = page.add_freetext_annot((20, y, 250, y + 30), "Private")
                note.set_flags(flags)
            field = fitz.Widget()
            field.field_type = fitz.PDF_WIDGET_TYPE_TEXT
            field.field_name, field.field_value = "attendee", "Alex"
            field.rect = fitz.Rect(20, 240, 200, 270)
            page.add_widget(field)
            page.set_rotation(90)
            doc.save(source)

        result = self.booklet(source, paper="us-letter", margin_mm=0)["result"]["outputs"]["document"]
        with fitz.open(result["path"]) as doc:
            page = doc[0]
            self.assertIn("Approved", page.get_text())
            self.assertIn("Alex", page.get_text())
            self.assertNotIn("Private", page.get_text())
            self.assertEqual(page.get_pixmap().pixel(703, 207), (255, 0, 0))
            self.assertFalse(list(page.widgets()))
            self.assertFalse(list(page.annots()))
        with fitz.open(source) as doc:
            page = doc[0]
            self.assertEqual(page.first_widget.field_value, "Alex")
            self.assertEqual(len(list(page.annots())), 4)

    def test_booklet_paper_sizes_and_margin_limits(self):
        source = self.numbered_pdf(1)
        for paper, width, height, margin in (("a5", 595, 420, 50), ("a3", 1191, 842, 0),
                                              ("us-legal", 1008, 612, 5)):
            with self.subTest(paper=paper):
                result = self.booklet(source, paper=paper, margin_mm=margin)["result"]["outputs"]["document"]
                with fitz.open(result["path"]) as doc:
                    self.assertEqual(doc[0].rect, fitz.Rect(0, 0, width, height))
                    self.assertEqual(doc[0].get_text().strip(), "1")

    def test_booklet_rejects_invalid_settings(self):
        for key, value in (("binding", "top"), ("paper", "unknown"), ("margin_mm", -1),
                           ("margin_mm", 51), ("margin_mm", True), ("margin_mm", "wide")):
            with self.subTest(key=key, value=value):
                self.assertIn(key, self.booklet(PDF, **{key: value})["error"]["message"])

    def test_password_protected_pdf_says_to_decrypt_first(self):
        src = os.path.join(self.tmp, "locked.pdf")
        with fitz.open(PDF) as doc:
            doc.save(src, encryption=fitz.PDF_ENCRYPT_AES_256, user_pw="x", owner_pw="y")
        replies = self.call(*({"method": "invoke", "params": {
            "capability": cap, "settings": {}, "inputs": {"document": {"path": src}}, "output_dir": self.tmp,
        }} for cap in ("document.pdf.redact@1", "document.pdf.compress@1", "document.pdf.booklet@1",
                       "vector.convert.to-svg@1")))
        for reply in replies:
            self.assertIn("document.pdf.decrypt", reply["error"]["message"])


class PreflightTests(AdapterTestCase):
    def request(self, path, **settings):
        return {"method": "invoke", "params": {
            "capability": "document.pdf.preflight@1", "settings": settings,
            "inputs": {"document": {"path": path}}, "output_dir": self.tmp,
        }}

    def report(self, path, **settings):
        result = self.call(self.request(path, **settings))[0]
        self.assertIn("result", result)
        out = result["result"]["outputs"]["report"]
        self.assertEqual(out["format"], "json")
        with open(out["path"], encoding="utf-8") as stream:
            report = json.load(stream)
        self.assertEqual(out["props"]["pages"], len(report["pages"]))
        self.assertEqual(out["props"]["pages_with_issues"], len(report["pages_with_issues"]))
        return report

    def test_compare_image_dpi_before_rounding_for_display(self):
        path = os.path.join(self.tmp, "near-limit.pdf")
        image = io.BytesIO()
        Image.new("RGB", (300, 300), "blue").save(image, "PNG")
        with fitz.open() as doc:
            for width in (72.001, 72, 71.999):
                page = doc.new_page()
                page.insert_image(fitz.Rect(0, 0, width, 72), stream=image.getvalue(), keep_proportion=False)
            doc.save(path)
        pages = self.report(path, min_dpi=300)["pages"]
        failures = [(p["page"], issue["dpi"]) for p in pages for issue in p["issues"]
                    if issue["code"] == "low_image_dpi"]
        self.assertEqual([number for number, _ in failures], [1])
        self.assertLess(failures[0][1][0], 300)

    def test_print_proof_flags_only_the_wider_sheet_and_reports_each_reason(self):
        path = os.path.join(os.path.dirname(__file__), "fixtures", "preflight.pdf")
        report = self.report(path, min_bleed_mm=3)
        self.assertEqual(report["pages_with_issues"], [2])
        first, second = report["pages"]
        self.assertEqual(first["issues"], [])
        self.assertEqual({issue["code"] for issue in second["issues"]},
                         {"font_not_embedded", "insufficient_bleed", "low_image_dpi", "page_size_mismatch"})

    def test_checks_each_placement_including_a_rotated_stretched_copy(self):
        path = os.path.join(self.tmp, "placements.pdf")
        with fitz.open() as doc:
            page = doc.new_page()
            picture = io.BytesIO()
            Image.new("RGB", (300, 150), "green").save(picture, "PNG")
            ref = page.insert_image((0, 0, 72, 36), stream=picture.getvalue())
            page.insert_image((100, 0, 172, 72), xref=ref, rotate=90, keep_proportion=False)
            doc.save(path)
        page = self.report(path)["pages"][0]
        self.assertEqual(page["image_count"], 2)
        self.assertEqual(len(page["issues"]), 1)
        issue = page["issues"][0]
        self.assertEqual((issue["code"], issue["image"]), ("low_image_dpi", 2))
        self.assertEqual(issue["dpi"], [300, 150])
        self.assertEqual(self.report(path, min_dpi=150)["pages_with_issues"], [])

    def test_distinguishes_embedded_fonts_and_keeps_the_source_unchanged(self):
        path = os.path.join(self.tmp, "fonts.pdf")
        with fitz.open() as doc:
            page = doc.new_page()
            page.insert_text((30, 60), "embedded", fontname="sample",
                             fontfile=os.path.join(ROOT, "conformance", "fixtures", "font", "sample.ttf"))
            page = doc.new_page()
            page.insert_text((30, 60), "Standard font", fontname="helv")
            doc.save(path)
        with open(path, "rb") as stream:
            original = stream.read()
        report = self.report(path)
        self.assertEqual(report["pages_with_issues"], [2])
        one, two = report["pages"]
        self.assertTrue(one["fonts"][0]["embedded"])
        self.assertEqual(two["issues"], [{"code": "font_not_embedded", "font": "Helvetica"}])
        self.assertEqual(report, self.report(path))
        with open(path, "rb") as stream:
            self.assertEqual(stream.read(), original)

    def test_checks_each_edge_and_compares_finished_page_sizes(self):
        path = os.path.join(self.tmp, "flyer.pdf")
        with fitz.open() as doc:
            for left in (0, 8):
                page = doc.new_page(width=220, height=320)
                page.set_trimbox(fitz.Rect(10, 10, 210, 310))
                page.set_bleedbox(fitz.Rect(left, 0, 220, 320))
            doc.new_page(width=200, height=300)
            doc.new_page(width=250, height=300)
            doc.save(path)
        self.assertEqual(self.report(path)["pages_with_issues"], [4])
        report = self.report(path, min_bleed_mm=3)
        self.assertEqual(report["pages_with_issues"], [2, 3, 4])
        first, second, third, last = report["pages"]
        self.assertEqual(first["trim_size_mm"], third["trim_size_mm"])
        self.assertEqual(second["issues"], [{"code": "insufficient_bleed", "edges": ["left"]}])
        self.assertAlmostEqual(second["bleed_mm"]["left"], 0.706, places=3)
        self.assertEqual({i["code"] for i in third["issues"]}, {"missing_trim_box", "missing_bleed_box"})
        self.assertIn("page_size_mismatch", [i["code"] for i in last["issues"]])

    def test_rotation_user_units_and_crop_origin_are_respected(self):
        path = os.path.join(self.tmp, "scaled.pdf")
        with fitz.open() as doc:
            doc.new_page(width=680, height=540)
            page = doc.new_page()
            for key, value in (("MediaBox", "[10 10 310 410]"), ("CropBox", "[20 60 290 400]"),
                               ("UserUnit", "2"), ("Rotate", "90")):
                doc.xref_set_key(page.xref, key, value)
            doc.save(path)
        report = self.report(path)
        self.assertEqual(report["pages_with_issues"], [])
        first, rotated = report["pages"]
        self.assertEqual(first["trim_size_mm"], rotated["trim_size_mm"])

    def test_invalid_and_crossed_boxes_are_reported_even_without_a_bleed_target(self):
        path = os.path.join(self.tmp, "bad-boxes.pdf")
        with fitz.open() as doc:
            page = doc.new_page(width=200, height=300)
            doc.xref_set_key(page.xref, "TrimBox", "[10 10 190 290]")
            doc.xref_set_key(page.xref, "BleedBox", "[-1 0 200 275]")
            page = doc.new_page()
            doc.xref_set_key(page.xref, "TrimBox", "[20 20 20 90]")
            doc.xref_set_key(page.xref, "BleedBox", "[20 20]")
            doc.save(path)
        first, second = self.report(path)["pages"]
        self.assertIn({"code": "box_outside_media", "box": "BleedBox"}, first["issues"])
        self.assertIn({"code": "trim_outside_bleed", "edges": ["top"]}, first["issues"])
        self.assertIsNone(second["trim_size_mm"])
        self.assertEqual(second["issues"], [{"code": "invalid_box", "box": "TrimBox"},
                                             {"code": "invalid_box", "box": "BleedBox"}])

    def test_rejects_invalid_inputs_and_can_continue_after_errors(self):
        locked = os.path.join(self.tmp, "locked.pdf")
        with fitz.open(PDF) as doc:
            doc.save(locked, encryption=fitz.PDF_ENCRYPT_AES_256, user_pw="test", owner_pw="owner")
        bad = os.path.join(self.tmp, "bad.pdf")
        with open(bad, "wb") as stream:
            stream.write(b"not a PDF")
        replies = self.call(self.request(locked), self.request(bad), self.request(PDF, min_dpi=0),
                            self.request(PDF, min_bleed_mm=-1), self.request(PDF))
        self.assertIn("document.pdf.decrypt", replies[0]["error"]["message"])
        for reply in replies[:-1]:
            self.assertEqual(reply["error"]["data"]["code"], "provider.failed")
        self.assertIn("result", replies[-1])


class ImposeTests(AdapterTestCase):
    def request(self, source, *, out_dir=None, **settings):
        return {"method": "invoke", "params": {
            "capability": "document.pdf.impose@1", "settings": settings,
            "inputs": {"document": {"path": source}}, "output_dir": out_dir or self.tmp,
        }}

    def impose(self, source, **settings):
        return self.call(self.request(source, **settings))[0]["result"]["outputs"]["document"]

    def test_places_two_or_four_pages_in_reading_order(self):
        source = os.path.join(self.tmp, "numbered.pdf")
        with fitz.open() as doc:
            for number in range(1, 8):
                page = doc.new_page(width=200, height=300)
                if number != 3:
                    page.insert_text((95, 150), str(number))
            doc.save(source)

        for per_sheet, left, right in (
            (2, [("1", "2"), ("", "4"), ("5", "6"), ("7", "")],
                [("2", "1"), ("4", ""), ("6", "5"), ("", "7")]),
            (4, [("1", "2", "", "4"), ("5", "6", "7", "")],
                [("2", "1", "4", ""), ("6", "5", "", "7")]),
        ):
            for binding, expected in (("left", left), ("right", right)):
                with self.subTest(pages_per_sheet=per_sheet, binding=binding):
                    width, height = 842, 595
                    row_height = height / (per_sheet // 2)
                    cells = [fitz.Rect(x, row * row_height, x + width / 2, (row + 1) * row_height)
                             for row in range(per_sheet // 2) for x in (0, width / 2)]
                    result = self.impose(source, pages_per_sheet=per_sheet, binding=binding)
                    self.assertEqual(result["props"]["pages"], len(expected))
                    with fitz.open(result["path"]) as output:
                        self.assertEqual(len(output), len(expected))
                        for sheet, numbers in zip(output, expected, strict=True):
                            self.assertEqual(sheet.rect, fitz.Rect(0, 0, width, height))
                            self.assertEqual(tuple(sheet.get_text(clip=cell).strip() for cell in cells), numbers)

    def test_rotated_crops_keep_vector_art_and_align_links_with_their_targets(self):
        source = os.path.join(self.tmp, "links.pdf")
        with fitz.open() as doc:
            for angle in (90, 180, 270):
                page = doc.new_page(width=300, height=400)
                page.set_cropbox(fitz.Rect(20, 40, 220, 340))
                page.draw_rect((10, 20, 60, 40), color=None, fill=(0, 0, 1))
                page.insert_text((80, 90), f"Page {len(doc)}")
            area = fitz.Rect(10, 20, 60, 40)
            first = doc[0]
            first.insert_link({"kind": fitz.LINK_URI, "from": area, "uri": "https://example.com/handout"})
            first.insert_link({"kind": fitz.LINK_URI, "from": area + (80, 0, 80, 0),
                               "uri": "https://example.com/hidden"})
            links = doc.reload_page(first).get_links()
            hidden_link = next(link for link in links if link["uri"].endswith("/hidden"))
            doc.xref_set_key(hidden_link["xref"], "F", str(fitz.PDF_ANNOT_IS_HIDDEN))
            doc[1].insert_link({"kind": fitz.LINK_GOTO, "from": area, "page": 2, "to": fitz.Point(35, 30)})
            doc[2].insert_link({"kind": fitz.LINK_GOTO, "from": area, "page": 0, "to": fitz.Point(35, 30)})
            for page, angle in zip(doc, (90, 180, 270), strict=True):
                page.set_rotation(angle)
            doc.save(source)

        result = self.impose(source, paper="us-letter", orientation="portrait", binding="right")
        with fitz.open(result["path"]) as output:
            self.assertEqual(len(output), 2)
            drawings = [[d["rect"] for d in sheet.get_drawings() if d["fill"] == (0, 0, 1)]
                        for sheet in output]
            self.assertEqual(list(map(len, drawings)), [2, 1])
            for index, sheet in enumerate(output):
                self.assertEqual(sheet.rect, fitz.Rect(0, 0, 612, 792))
                self.assertEqual(sheet.get_images(), [])
                self.assertIn(f"Page {2 * index + 1}", sheet.get_text())
                links = sheet.get_links()
                self.assertEqual(len(links), len(drawings[index]))
                for link, box in zip(links, drawings[index], strict=True):
                    for actual, expected in zip(link["from"], box, strict=True):
                        self.assertAlmostEqual(actual, expected, places=2)
            uri, forward = output[0].get_links()
            back, = output[1].get_links()
            self.assertEqual(uri["uri"], "https://example.com/handout")
            for link, target in ((forward, 1), (back, 0)):
                self.assertEqual(link["page"], target)
                box = drawings[target][0]
                for actual, expected in zip(link["to"], (box.tl + box.br) / 2, strict=True):
                    self.assertAlmostEqual(actual, expected, places=2)
        with fitz.open(source) as doc:
            self.assertEqual([page.rotation for page in doc], [90, 180, 270])

    def test_sample_is_reproducible_and_keeps_the_print_handout_links(self):
        source = os.path.join(os.path.dirname(__file__), "fixtures", "handout.pdf")
        requests = [self.request(source, pages_per_sheet=4, out_dir=tempfile.mkdtemp(dir=self.tmp))
                    for _ in range(2)]
        first, second = (reply["result"]["outputs"]["document"]["path"] for reply in self.call(*requests))
        with open(first, "rb") as a, open(second, "rb") as b:
            self.assertEqual(a.read(), b.read())
        with fitz.open(first) as doc:
            self.assertEqual(len(doc), 2)
            self.assertIn("Follow-up", doc[1].get_text())
            self.assertEqual([link["kind"] for link in doc[0].get_links()], [fitz.LINK_URI, fitz.LINK_GOTO])
            self.assertEqual(doc[0].get_links()[1]["page"], 1)

    def test_margin_must_leave_room_in_each_cell(self):
        reply = self.call(self.request(PDF, pages_per_sheet=4, paper="a5", orientation="portrait", margin_mm=50))[0]
        self.assertIn("Reduce margin_mm or choose larger paper", reply["error"]["message"])
        self.assertFalse(os.path.exists(os.path.join(self.tmp, "imposed.pdf")))

    def test_refuses_layers_before_hidden_artwork_can_appear(self):
        source = os.path.join(self.tmp, "layered.pdf")
        with fitz.open() as doc:
            page = doc.new_page()
            hidden = doc.add_ocg("Hidden", on=False)
            page.insert_text((40, 40), "Hidden artwork", oc=hidden)
            doc.save(source)
        reply = self.call(self.request(source))[0]
        self.assertIn("could reveal hidden artwork", reply["error"]["message"])
        self.assertFalse(os.path.exists(os.path.join(self.tmp, "imposed.pdf")))


class InterleaveTests(AdapterTestCase):
    def scan(self, name, numbers):
        path = os.path.join(self.tmp, name + ".pdf")
        with fitz.open() as doc:
            for number in numbers:
                page = doc.new_page(width=200 + number, height=300)
                page.set_cropbox(fitz.Rect(10, 10, 190, 290))
                page.set_rotation(90 * (number % 4))
                if number:
                    page.insert_text((40, 60), str(number))
            doc.save(path)
        return path

    def interleave(self, fronts, backs, **settings):
        inputs = {"document": {"path": fronts}}
        if backs:
            inputs["backs"] = {"path": backs}
        return self.call({"method": "invoke", "params": {
            "capability": "document.pdf.interleave@1", "settings": settings,
            "inputs": inputs, "output_dir": self.tmp,
        }})[0]

    def test_both_back_orders_preserve_page_geometry_and_searchable_text(self):
        fronts = self.scan("fronts", [1, 3, 5])
        for numbers, settings in [([2, 4, 6], {}), ([6, 4, 2], {"back_order": "reversed"})]:
            with self.subTest(numbers=numbers):
                backs = self.scan("backs", numbers)
                result = self.interleave(fronts, backs, **settings)["result"]["outputs"]["document"]
                self.assertEqual(result["props"]["pages"], 6)
                with fitz.open(result["path"]) as doc:
                    self.assertEqual(len(doc), 6)
                    for number, page in enumerate(doc, 1):
                        self.assertEqual(page.get_text().strip(), str(number))
                        self.assertEqual(page.mediabox.width, 200 + number)
                        self.assertEqual(page.cropbox, fitz.Rect(10, 10, 190, 290))
                        self.assertEqual(page.rotation, 90 * (number % 4))

    def test_blank_back_is_kept_and_last_front_stays_last(self):
        fronts = self.scan("fronts", [1, 3, 5])
        backs = self.scan("backs", [4, 0])
        result = self.interleave(fronts, backs, back_order="reversed")["result"]["outputs"]["document"]
        self.assertEqual(result["props"]["front_pages"], 3)
        self.assertEqual(result["props"]["back_pages"], 2)
        with fitz.open(result["path"]) as doc:
            self.assertEqual([page.get_text().strip() for page in doc], ["1", "", "3", "4", "5"])

    def test_internal_links_follow_pages_from_each_scan(self):
        fronts, backs = [os.path.join(self.tmp, name + ".pdf") for name in ("fronts", "backs")]
        area, target = fitz.Rect(35, 45, 140, 75), fitz.Point(25, 40)
        for path in (fronts, backs):
            with fitz.open() as doc:
                for _ in range(2):
                    doc.new_page()
                doc[1].set_cropbox(fitz.Rect(10, 15, 500, 700))
                doc[1].set_rotation(90)
                doc[0].insert_link({"kind": fitz.LINK_GOTO, "from": area, "page": 1, "to": target})
                doc[0].insert_link({"kind": fitz.LINK_URI, "from": area + (0, 40, 0, 40),
                                    "uri": "https://example.com"})
                doc.save(path)
        with fitz.open(fronts) as source:
            expected = source[0].get_links()[0]
        result = self.interleave(fronts, backs, back_order="reversed")["result"]["outputs"]["document"]
        with fitz.open(result["path"]) as doc:
            for first, second in ((0, 2), (3, 1)):
                link, external = doc[first].get_links()
                self.assertEqual((link["kind"], link["page"], link["from"], link["to"]),
                                 (fitz.LINK_GOTO, second, expected["from"], expected["to"]))
                self.assertEqual(external["uri"], "https://example.com")

    def test_mismatches_report_both_counts_before_writing(self):
        for a, b in [(1, 2), (3, 1)]:
            fronts = self.scan("fronts", range(a))
            backs = self.scan("backs", range(b))
            message = self.interleave(fronts, backs)["error"]["message"]
            self.assertIn(f"{a} front pages and {b} back pages", message)
            self.assertFalse(os.path.exists(os.path.join(self.tmp, "interleaved.pdf")))

    def test_missing_backs_and_invalid_order(self):
        self.assertIn("backs", self.interleave(PDF, None)["error"]["message"])
        self.assertIn("back_order", self.interleave(PDF, PDF, back_order="auto")["error"]["message"])

    def test_rejects_locked_and_layered_scans_on_either_side(self):
        locked = os.path.join(self.tmp, "locked.pdf")
        layered = os.path.join(self.tmp, "layers.pdf")
        with fitz.open(PDF) as doc:
            doc.save(locked, encryption=fitz.PDF_ENCRYPT_AES_256, user_pw="x", owner_pw="y")
            doc.add_ocg("Hidden", on=False)
            doc.save(layered)
        for source, message in [(locked, "decrypt"), (layered, "layers")]:
            for inputs in [(source, PDF), (PDF, source)]:
                self.assertIn(message, self.interleave(*inputs)["error"]["message"])


class ChapterTests(AdapterTestCase):
    def split(self, source, depth=1):
        return self.call({"method": "invoke", "params": {
            "capability": "document.pdf.split-bookmarks@1", "settings": {"depth": depth},
            "inputs": {"document": {"path": source}}, "output_dir": self.tmp,
        }})[0]

    def book(self, outline):
        path = os.path.join(self.tmp, "book.pdf")
        with fitz.open() as doc:
            for number in range(1, 7):
                page = doc.new_page(width=300 + number, height=400)
                page.insert_text((40, 70), f"Sheet {number}")
                if number == 3:
                    page.set_rotation(90)
            doc.set_toc(outline)
            doc.save(path)
        return path

    def test_chapters_keep_front_matter_order_and_nested_destinations(self):
        path = self.book([[1, "../Start", 2], [2, "Tools", 3], [1, "Finish", 5], [1, "Index", 5]])
        for depth, ranges in [(1, [(1, 1), (2, 4), (5, 6)]), (2, [(1, 1), (2, 2), (3, 4), (5, 6)])]:
            reply = self.split(path, depth)
            self.assertNotIn("error", reply)
            archive = reply["result"]["outputs"]["archive"]
            with zipfile.ZipFile(archive["path"]) as bundle, fitz.open(path) as original:
                chapters = json.loads(bundle.read("manifest.json"))["chapters"]
                self.assertEqual([(c["first_page"], c["last_page"]) for c in chapters], ranges)
                self.assertEqual(chapters[-1]["titles"], ["Finish", "Index"])
                for i, chapter in enumerate(chapters, 1):
                    label = (chapter["titles"] or ["Front matter"])[0].lstrip("./")
                    self.assertEqual(chapter["file"], f"{i:04d} - {label}.pdf")
                    with fitz.open(stream=bundle.read(chapter["file"]), filetype="pdf") as part:
                        self.assertEqual(len(part), chapter["last_page"] - chapter["first_page"] + 1)
                        for page in part:
                            before = original[chapter["first_page"] - 1 + page.number]
                            self.assertEqual(page.get_text(), before.get_text())
                            self.assertEqual(page.rect, before.rect)
                            self.assertEqual(page.get_pixmap().samples, before.get_pixmap().samples)
                        if depth == 1 and i == 2:
                            self.assertEqual(part.get_toc(), [[1, "../Start", 1], [2, "Tools", 2]])

    def test_chapter_links_keep_rotated_targets_and_omit_other_chapters(self):
        path = os.path.join(self.tmp, "linked.pdf")
        with fitz.open(self.book([[1, "Chapter", 2], [1, "End", 5]])) as doc:
            for page, top in ((2, 40), (5, 100)):
                doc[1].insert_link({"kind": fitz.LINK_GOTO, "from": fitz.Rect(10, top, 100, top + 20),
                                    "page": page, "to": fitz.Point(30, 75)})
            doc.save(path)
        with fitz.open(path) as doc:
            expected = doc[1].get_links()[0]
        result = self.split(path)["result"]["outputs"]["archive"]
        with zipfile.ZipFile(result["path"]) as bundle:
            with fitz.open(stream=bundle.read("0002 - Chapter.pdf"), filetype="pdf") as part:
                link, = part[0].get_links()
                self.assertEqual((link["page"], link["from"], link["to"]), (1, expected["from"], expected["to"]))

    def test_repeated_titles_and_out_of_order_bookmarks(self):
        path = self.book([[1, "Café", 4], [1, "Café", 1], [1, "///", 6]])
        result = self.split(path)["result"]["outputs"]["archive"]
        with zipfile.ZipFile(result["path"]) as bundle:
            self.assertEqual(bundle.namelist(), ["0001 - Café.pdf", "0002 - Café.pdf",
                                                "0003 - Chapter.pdf", "manifest.json"])
            chapters = json.loads(bundle.read("manifest.json"))["chapters"]
            self.assertEqual([c["first_page"] for c in chapters], [1, 4, 6])

    def test_no_useful_break_and_invalid_depth_leave_no_archive(self):
        for outline, depth in [([], 1), ([[1, "Only", 1]], 1), ([[1, "First", 1]], 0)]:
            reply = self.split(self.book(outline), depth)
            self.assertIn("error", reply)
            self.assertFalse(os.path.exists(os.path.join(self.tmp, "chapters.zip")))


class BookmarkTests(AdapterTestCase):
    def bookmarks(self, source, **settings):
        return self.call({"method": "invoke", "params": {
            "capability": "document.pdf.bookmarks@1", "settings": settings,
            "inputs": {"document": {"path": source}}, "output_dir": self.tmp,
        }})[0]

    def test_headings_link_to_sections_without_changing_the_pages(self):
        source = os.path.join(self.tmp, "manual.pdf")
        with fitz.open() as doc:
            for chapter in ("Getting started", "Printing"):
                page = doc.new_page()
                page.insert_text((40, 40), "Workshop handbook", fontsize=22)
                page.insert_text((40, 160), chapter, fontsize=20)
                page.insert_text((40, 320), "Materials", fontsize=15)
                page.insert_text((40, 360), "Pack two sheets of paper and a pencil for each participant.")
                page.insert_text((40, 500), "Hidden notes", fontsize=25, render_mode=3)
            doc.save(source)
        reply = self.bookmarks(source)
        self.assertNotIn("error", reply)
        with fitz.open(reply["result"]["outputs"]["document"]["path"]) as out, fitz.open(source) as original:
            self.assertEqual(out.get_toc(), [[1, "Getting started", 1], [2, "Materials", 1],
                                             [1, "Printing", 2], [2, "Materials", 2]])
            for entry, baseline in zip(out.get_toc(False), [160, 320, 160, 320]):
                dest = entry[3]
                self.assertEqual(dest["page"], entry[2] - 1)
                self.assertTrue(baseline - 50 < dest["to"].y < baseline)
            self.assertEqual(len(out), len(original))
            for before, after in zip(original, out):
                self.assertEqual(before.get_pixmap().samples, after.get_pixmap().samples)
                self.assertEqual(before.get_text(), after.get_text())

    def test_a_long_heading_is_one_bookmark(self):
        source = os.path.join(self.tmp, "long.pdf")
        with fitz.open() as doc:
            for number in (1, 2):
                page = doc.new_page()
                page.insert_text((40, 30), ["Workshop handbook for", "teachers and parents"], fontsize=20, lineheight=1.2)
                page.insert_text((40, 160), [f"{number}. How to prepare the room,", "the tables and the well-", "known tools"],
                                 fontsize=20, lineheight=1.2)
                page.insert_text((40, 300), "1.2", fontsize=16)
                page.insert_text((80, 300), "Materials", fontsize=16)
                page.insert_text((40, 340), "Name", fontsize=16)
                page.insert_text((110, 340), "Price", fontsize=16)
                page.insert_text((40, 400), "Paper", fontsize=16)
                page.insert_text((40, 500), ["Pack two sheets of paper and a pencil for all."] * 3)
            doc.save(source)
        with fitz.open(self.bookmarks(source)["result"]["outputs"]["document"]["path"]) as doc:
            self.assertEqual([entry[:2] for entry in doc.get_toc() if entry[2] == 2], [
                [1, "2. How to prepare the room, the tables and the well-known tools"],
                [2, "1.2 Materials"], [2, "Name"], [2, "Price"], [2, "Paper"]])

    def test_short_headings_and_page_headers_are_not_joined(self):
        source = os.path.join(self.tmp, "short.pdf")
        with fitz.open() as doc:
            for number in (1, 2):
                page = doc.new_page()
                page.insert_text((40, 40), str(number), fontsize=16)
                page.insert_text((70, 40), "Workshop handbook", fontsize=16)
                page.insert_text((40, 160), ["1. Introduction", "2. Materials", "3. Results", "Paper", "2024", "2025"],
                                 fontsize=20, lineheight=1.2)
                page.insert_text((40, 500), ["Pack two sheets of paper and a pencil for each participant."] * 3)
            doc.save(source)
        with fitz.open(self.bookmarks(source)["result"]["outputs"]["document"]["path"]) as doc:
            self.assertEqual([entry[1] for entry in doc.get_toc() if entry[2] == 2],
                             ["1. Introduction", "2. Materials", "3. Results", "Paper"])

    def test_targets_follow_the_displayed_crop_at_every_rotation(self):
        source = os.path.join(self.tmp, "rotated.pdf")
        with fitz.open() as doc:
            for angle in (0, 90, 180, 270):
                page = doc.new_page(width=400, height=600)
                page.insert_text((100, 180), f"Part {angle}", fontsize=20)
                page.set_cropbox(fitz.Rect(30, 70, 370, 490))
                page.set_rotation(angle)
            doc.save(source)
        reply = self.bookmarks(source, min_size=18)
        with fitz.open(reply["result"]["outputs"]["document"]["path"]) as doc:
            entries = doc.get_toc(False)
            self.assertEqual(len(entries), 4)
            for page, entry in zip(doc, entries):
                heading = page.search_for(entry[1])[0] * page.rotation_matrix
                self.assertEqual(entry[3]["page"], page.number)
                self.assertAlmostEqual(entry[3]["to"].x, 0, places=2)
                self.assertAlmostEqual(entry[3]["to"].y, heading.y0 - 12, places=2)

    def test_minimum_size_and_existing_bookmarks(self):
        source = os.path.join(self.tmp, "slides.pdf")
        with fitz.open() as doc:
            doc.new_page().insert_text((50, 120), "Overview", fontsize=18)
            doc.save(source)
        self.assertIn("no headings", self.bookmarks(source)["error"]["message"])
        reply = self.bookmarks(source, min_size=18)
        output = reply["result"]["outputs"]["document"]["path"]
        self.assertIn("already", self.bookmarks(output)["error"]["message"])
        with fitz.open(output) as doc:
            self.assertEqual(doc.get_toc(), [[1, "Overview", 1]])

    def test_scans_and_certified_documents_are_not_rewritten(self):
        scan = os.path.join(os.path.dirname(PDF), "scan.pdf")
        self.assertIn("no headings", self.bookmarks(scan)["error"]["message"])
        source = os.path.join(self.tmp, "certified.pdf")
        with fitz.open(PDF) as doc:
            doc.xref_set_key(doc.pdf_catalog(), "Perms", "<</DocMDP << /Type /Sig >>>>")
            doc.save(source)
        self.assertIn("signed", self.bookmarks(source)["error"]["message"])
        self.assertFalse(os.path.exists(os.path.join(self.tmp, "bookmarked.pdf")))


class TrimMarginsTests(AdapterTestCase):
    def trim(self, doc, **settings):
        """Trim a document, returning what was reported, the document before and the one after."""
        folder = tempfile.mkdtemp(dir=self.tmp)
        source = os.path.join(folder, "before.pdf")
        doc.save(source)
        doc.close()
        response = self.call({"method": "invoke", "params": {
            "capability": "document.pdf.trim-margins@1", "settings": settings,
            "inputs": {"document": {"path": source}}, "output_dir": folder}})[0]
        out = response["result"]["outputs"]["document"]
        self.assertEqual(out["props"]["bytes"], os.path.getsize(out["path"]))
        before, after = fitz.open(source), fitz.open(out["path"])
        self.addCleanup(before.close)
        self.addCleanup(after.close)
        return out["props"], before, after

    def refused(self, source, **settings):
        return self.call({"method": "invoke", "params": {
            "capability": "document.pdf.trim-margins@1", "settings": settings,
            "inputs": {"document": {"path": source}}, "output_dir": self.tmp}})[0]["error"]["data"]

    @staticmethod
    def picture(page):
        shown = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
        return Image.frombytes("RGB", (shown.width, shown.height), shown.samples)

    @staticmethod
    def frame(before, after):
        """Where the page after lies on the page before, as both are shown: left, top, right, bottom in points."""
        old, new = before.cropbox, after.cropbox
        unit = (before.rect.get_area() / old.get_area()) ** 0.5
        inner = fitz.Rect(new.x0 - old.x0, new.y0 - old.y0, new.x1 - old.x0, new.y1 - old.y0) * before.rotation_matrix
        return tuple(round(unit * value, 2) for value in inner.normalize())     # a page is turned in its own unit

    def assert_part(self, before, after, frame=None):
        """The page after shows a part of the page before, dot for dot, and nothing else."""
        inner = self.frame(before, after)
        if frame is not None:
            self.assertEqual(inner, frame)
        part = self.picture(before).crop(tuple(round(2 * value) for value in inner))
        self.assertEqual(part.size, self.picture(after).size)
        self.assertEqual(part.tobytes(), self.picture(after).tobytes())

    @staticmethod
    def sheet(doc, *boxes, width=600, height=800):
        page = doc.new_page(width=width, height=height)
        for box in boxes:
            page.draw_rect(fitz.Rect(box), color=None, fill=(0.1, 0.2, 0.6))
        return page

    def test_margins_go_and_the_rest_of_the_document_stays(self):
        doc = fitz.open()
        page = self.sheet(doc, (100, 150, 300, 400))
        page.insert_text((104, 200), "Trim me", fontsize=14, color=(1, 1, 1))
        page.insert_link({"kind": fitz.LINK_URI, "from": fitz.Rect(100, 150, 300, 170), "uri": "https://example.org/"})
        self.sheet(doc, (40, 60, 500, 700))
        doc.set_toc([[1, "First", 1], [1, "Second", 2]])
        props, before, after = self.trim(doc)

        self.assert_part(before[0], after[0], (90, 140, 310, 410))      # what the page shows, and 10 points around it
        self.assert_part(before[1], after[1], (30, 50, 510, 710))
        self.assertEqual((after[0].rect.width, after[0].rect.height), (220, 270))
        self.assertEqual(after[0].mediabox, before[0].mediabox)         # the sheet itself is as large as it was
        self.assertEqual(after[0].get_text(), before[0].get_text())
        self.assertEqual(after.get_toc(), before.get_toc())
        link, = after[0].get_links()
        self.assertEqual((link["uri"], link["from"]), ("https://example.org/", fitz.Rect(10, 10, 210, 30)))
        self.assertEqual((props["pages"], props["trimmed"]), (2, 2))
        # How much larger a page is on a screen that it fills: the first by its width, the second by its height.
        self.assertEqual(props["zoom"], round((600 / 220 + 800 / 660) / 2, 2))
        self.assertEqual(props["zoom_width"], round((600 / 220 + 600 / 480) / 2, 2))    # on a screen as wide as the page
        self.assertNotIn("warnings", props)

    def test_a_turned_page_is_trimmed_as_it_is_shown(self):
        for turn, frame in ((0, (30, 60, 210, 250)), (90, (290, 30, 480, 210)),
                            (180, (160, 290, 340, 480)), (270, (60, 160, 250, 340))):
            doc = fitz.open()
            page = doc.new_page(width=400, height=600)
            # The sheet does not start at zero, and an earlier crop already hides a part of it.
            doc.xref_set_key(page.xref, "MediaBox", "[50 60 450 660]")
            doc.xref_set_key(page.xref, "CropBox", "[70 100 440 640]")
            ink = doc.get_new_xref()
            doc.update_object(ink, "<<>>")
            doc.update_stream(ink, b"0 0 1 rg 110 400 160 170 re f 1 0 0 rg 0 0 1000 99 re f")
            doc.xref_set_key(page.xref, "Contents", f"{ink} 0 R")
            doc.xref_set_key(page.xref, "Rotate", str(turn))
            props, before, after = self.trim(fitz.open("pdf", doc.tobytes()))
            with self.subTest(turn=turn):
                self.assert_part(before[0], after[0], frame)
                self.assertEqual(after[0].rotation, turn)
                self.assertEqual(props["trimmed"], 1)

    def inked(self, sheet, ink, turn=0, unit=1):
        """A page of 400 by 600 on a sheet that starts where it is told to, with these drawing commands on it."""
        doc = fitz.open()
        page = doc.new_page(width=400, height=600)
        doc.xref_set_key(page.xref, "MediaBox", sheet)
        drawn = doc.get_new_xref()
        doc.update_object(drawn, "<<>>")
        doc.update_stream(drawn, ink)
        doc.xref_set_key(page.xref, "Contents", f"{drawn} 0 R")
        doc.xref_set_key(page.xref, "Rotate", str(turn))
        if unit != 1:
            doc.xref_set_key(page.xref, "UserUnit", str(unit))
        return fitz.open("pdf", doc.tobytes())

    def test_a_sheet_that_starts_above_or_below_zero_keeps_what_is_at_its_top(self):
        # The frame of a page is counted down from the top of its sheet, not from zero.
        for sheet, ink, frame in (("[0 100 400 700]", b"0 0 1 rg 60 600 200 80 re f", (50, 10, 270, 110)),
                                  ("[0 -100 400 500]", b"0 0 1 rg 60 400 200 80 re f", (50, 10, 270, 110)),
                                  ("[0 -100 400 500]", b"0 0 1 rg 60 -80 200 60 re f", (50, 510, 270, 590)),
                                  ("[30 250 430 850]", b"0 0 1 rg 90 270 200 60 re f", (50, 510, 270, 590))):
            for turn in (0, 90, 180, 270):
                props, before, after = self.trim(self.inked(sheet, ink, turn))
                with self.subTest(sheet=sheet, ink=ink, turn=turn):
                    self.assertEqual(props["trimmed"], 1)
                    self.assert_part(before[0], after[0], frame if turn == 0 else None)
                    blue = self.picture(after[0]).getpixel((40, 40))
                    self.assertEqual(blue, (0, 0, 255))                     # the drawing is still on the page
                    sides = sorted((after[0].rect.width, after[0].rect.height))
                    self.assertEqual(sides, sorted((frame[2] - frame[0], frame[3] - frame[1])))

    def test_a_turned_page_with_its_own_unit(self):
        ink = b"0 0 1 rg 60 100 200 80 re f"
        for turn, unit, frame in ((90, 2, (190, 110, 370, 530)), (180, 2, (270, 190, 690, 370)),
                                  (270, 2, (830, 270, 1010, 690)), (90, 0.5, (40, 20, 100, 140)),
                                  (270, 0.5, (200, 60, 260, 180))):
            props, before, after = self.trim(self.inked("[0 0 400 600]", ink, turn, unit))
            with self.subTest(turn=turn, unit=unit):
                self.assert_part(before[0], after[0], frame)
                self.assertEqual(self.picture(after[0]).getpixel((40, 40)), (0, 0, 255))
                self.assertEqual((props["trimmed"], after[0].rotation), (1, turn))

    def test_a_page_with_its_own_unit_and_a_poster(self):
        doc = fitz.open()
        page = self.sheet(doc, (100, 150, 300, 400))
        doc.xref_set_key(page.xref, "UserUnit", "2")                    # every point of this page counts double
        self.sheet(doc, (1000, 2000, 5000, 4000), width=7000, height=9000)
        props, before, after = self.trim(fitz.open("pdf", doc.tobytes()))
        self.assert_part(before[0], after[0], (190, 290, 610, 810))
        left, top, right, bottom = self.frame(before[1], after[1])      # a poster is measured more coarsely
        self.assertTrue(986 <= left <= 990 and 1986 <= top <= 1990 and 5010 <= right <= 5014 and 4010 <= bottom <= 4014)

    def test_nothing_that_a_page_shows_is_cut(self):
        doc = fitz.open()
        page = self.sheet(doc, (200, 300, 400, 500))
        page.draw_line((20, 780), (580, 780), color=(0.97, 0.97, 0.97), width=1)        # a rule that is barely there
        page.add_text_annot((30, 40), "a comment in the margin")
        page = self.sheet(doc, (200, 300, 400, 500))
        field = fitz.Widget()               # an empty field draws nothing, and is still there to be filled in
        field.field_name, field.field_type, field.rect = "name", fitz.PDF_WIDGET_TYPE_TEXT, fitz.Rect(420, 740, 560, 760)
        page.add_widget(field)
        props, before, after = self.trim(doc, margin=0)
        self.assert_part(before[0], after[0])
        left, top, right, bottom = self.frame(before[0], after[0])
        self.assertTrue(left <= 20 and top <= 40 and right >= 580 and 780.5 <= bottom < 790, (left, top, right, bottom))
        # Outside the new frame the old page has nothing but paper.
        paper = self.picture(before[0])
        paper.paste((255, 255, 255), tuple(round(2 * value) for value in (left, top, right, bottom)))
        self.assertEqual(paper.getextrema(), ((255, 255),) * 3)
        self.assertEqual(self.frame(before[1], after[1]), (200, 300, 560, 760))
        self.assertEqual([widget.field_name for widget in after[1].widgets()], ["name"])

    def test_pages_can_share_a_frame(self):
        def book():
            doc = fitz.open()
            for number in range(4):         # the text sits further in on left pages, as in a bound book
                self.sheet(doc, (120, 100, 520, 700 - 50 * number) if number % 2 else (80, 100, 480, 700))
            doc.new_page(width=600, height=800)
            self.sheet(doc, (100, 100, 700, 300), width=800, height=600)
            return doc

        props, before, after = self.trim(book(), frame="same")
        for number in range(5):             # also the empty page, so every page is the same size
            self.assertEqual(self.frame(before[number], after[number]), (70, 90, 530, 710))
        self.assertEqual(self.frame(before[5], after[5]), (90, 90, 710, 310))     # a page of another size is on its own
        self.assertEqual(props["trimmed"], 6)

        props, before, after = self.trim(book(), frame="left-right")
        self.assertEqual([self.frame(before[number], after[number]) for number in range(5)],
                         [(70, 90, 490, 710), (110, 90, 530, 660)] * 2 + [(70, 90, 490, 710)])

        props, before, after = self.trim(book())
        self.assertEqual(self.frame(before[3], after[3]), (110, 90, 530, 560))
        self.assertEqual(after[4].rect, before[4].rect)
        self.assertEqual(props["warnings"], ["Page 5 shows nothing but its background and kept its size."])

    def test_the_margin_and_the_pages_are_chosen(self):
        def three():
            doc = fitz.open()
            for _ in range(3):
                self.sheet(doc, (100, 150, 300, 400))
            return doc

        props, before, after = self.trim(three(), margin=0, pages="2-")
        self.assertEqual(after[0].rect, before[0].rect)
        self.assertEqual(self.frame(before[1], after[1]), (100, 150, 300, 400))
        self.assertEqual(props["trimmed"], 2)
        props, before, after = self.trim(three(), margin=36.5, pages="odd")
        self.assertEqual([self.frame(before[number], after[number]) for number in range(3)],
                         [(63.5, 113.5, 336.5, 436.5), (0, 0, 600, 800), (63.5, 113.5, 336.5, 436.5)])
        props, before, after = self.trim(three(), margin=200)       # never more than the page had
        self.assertEqual(self.frame(before[0], after[0]), (0, 0, 500, 600))

        source = os.path.join(self.tmp, "three.pdf")
        three().save(source)
        props, before, after = self.trim(three(), pages="l")
        self.assertEqual([page.rect.width for page in after], [600, 600, 220])

        for settings, said in (({"pages": "4"}, "out of range: this PDF has 3 pages"), ({"pages": "1-x"}, "cannot read the page"),
                               ({"pages": "0"}, "out of range"), ({"margin": -1}, "margin must be between"),
                               ({"margin": "wide"}, "margin must be between"), ({"frame": "all"}, "frame must be one of")):
            self.assertIn(said, self.refused(source, **settings)["message"], settings)

    def test_a_coloured_page_and_a_page_filled_to_its_edges(self):
        doc = fitz.open()
        page = doc.new_page(width=720, height=405)
        page.draw_rect(page.rect, color=None, fill=(0.1, 0.15, 0.3))        # a dark slide: its border is the margin
        page.draw_rect(fitz.Rect(200, 100, 500, 300), color=None, fill=(1, 1, 1))
        props, before, after = self.trim(doc)
        self.assert_part(before[0], after[0], (190, 90, 510, 310))

        doc = fitz.open()
        page = doc.new_page(width=600, height=800)
        photo = io.BytesIO()
        Image.effect_noise((300, 400), 70).save(photo, "JPEG")
        page.insert_image(page.rect, stream=photo.getvalue())               # a photo that fills its page
        self.sheet(doc, (0, 300, 600, 500))                                 # only above and below is there a margin
        self.sheet(doc, (0, 0, 600, 800))                                   # one plain colour and nothing else
        props, before, after = self.trim(doc, pages="1")
        self.assertEqual(after[0].rect, before[0].rect)
        self.assertEqual((props["trimmed"], props["zoom"]), (0, 1.0))
        self.assertEqual(props["warnings"], ["Nothing was trimmed: what the pages show already reaches their edges."])
        props, before, after = self.trim(fitz.open("pdf", before.tobytes()), pages="2-")
        self.assert_part(before[1], after[1], (0, 290, 600, 510))
        self.assertEqual((props["trimmed"], props["zoom"], props["zoom_width"]), (1, 1.0, 1.0))     # shorter, no larger
        self.assertEqual(after[2].rect, before[2].rect)
        self.assertEqual(props["warnings"], ["Page 3 shows nothing but its background and kept its size."])

    def scan(self, *, edge=False, note=False, paper=(236, 228, 205)):
        """A page that is one picture: lines of type and a page number on uneven paper with dust on it."""
        wide, high = 1200, 1600                                             # 2 dots for each point of a 600 x 800 page
        sheet = Image.new("RGB", (wide, high), paper)
        draw = ImageDraw.Draw(sheet)
        for y in range(high):                                               # the paper darkens towards the bottom
            draw.line((0, y, wide, y), fill=tuple(value - 60 * y // high for value in paper))
        for row in range(20):
            draw.rectangle((300, 300 + row * 50, 899, 317 + row * 50), fill=(30, 30, 30))
        draw.rectangle((594, 1400, 605, 1419), fill=(30, 30, 30))           # the page number
        for speck in range(60):
            x, y = 40 + speck * 19 % 1100, 30 + speck * 157 % 1540
            draw.rectangle((x, y, x + 1, y + 1), fill=(70, 70, 70))
        if edge:
            draw.rectangle((0, 0, 59, high), fill=(12, 12, 12))             # the dark edge a scanner leaves
        if note:
            draw.rectangle((160, 300, 259, 339), fill=(255, 250, 140))      # a pale yellow marker beside the text
        packed = io.BytesIO()
        sheet.save(packed, "JPEG", quality=80)
        doc = fitz.open()
        page = doc.new_page(width=600, height=800)
        page.insert_image(page.rect, stream=packed.getvalue())
        return doc

    def assert_close(self, frame, wanted):
        self.assertTrue(all(abs(found - value) <= 1.5 for found, value in zip(frame, wanted)), (frame, wanted))

    def test_dust_on_a_scan_is_not_content(self):
        props, before, after = self.trim(self.scan())
        self.assert_close(self.frame(before[0], after[0]), (140, 140, 460, 720))    # the type, with the page number
        self.assertEqual(props["trimmed"], 1)
        props, before, after = self.trim(self.scan(paper=(255, 255, 255)), margin=0)
        self.assert_close(self.frame(before[0], after[0]), (150, 150, 450, 710))

    def test_turning_a_scan_does_not_make_dust_count_as_content(self):
        for rotation in (90, 270):
            with self.subTest(rotation=rotation):
                doc = self.scan()
                doc[0].set_rotation(rotation)
                _, before, after = self.trim(doc)
                wanted = fitz.Rect(140, 140, 460, 720) * before[0].rotation_matrix
                self.assert_close(self.frame(before[0], after[0]), tuple(wanted))

    def test_a_turned_scan_with_its_own_unit_is_still_a_scan(self):
        sizes = []
        for rotation in (0, 90, 270):
            doc = self.scan(paper=(255, 255, 255))
            doc[0].set_rotation(rotation)
            doc.xref_set_key(doc[0].xref, "UserUnit", "0.5")        # every point of this page counts half
            props, before, after = self.trim(fitz.open("pdf", doc.tobytes()), margin=0)
            self.assertEqual(sorted((before[0].rect.width, before[0].rect.height)), [300, 400])
            sizes.append(sorted((after[0].rect.width, after[0].rect.height)))
        self.assert_close(sizes[0], (157.5, 286))                   # the type and the page number, at half the size
        for turned in sizes[1:]:                                    # the dust is no more content than on the upright page
            self.assert_close(turned, sizes[0])

    def test_untrimmed_signed_pages_keep_the_original_bytes(self):
        doc = fitz.open()
        doc.new_page()
        doc.xref_set_key(doc.pdf_catalog(), "AcroForm", "<</SigFlags 3 /Fields []>>")
        path = os.path.join(self.tmp, "untouched.pdf")
        doc.save(path, pretty=True)
        doc.close()
        reply = self.call({"method": "invoke", "params": {
            "capability": "document.pdf.trim-margins@1", "settings": {},
            "inputs": {"document": {"path": path}}, "output_dir": self.tmp}})[0]
        out = reply["result"]["outputs"]["document"]
        self.assertEqual(out["props"]["trimmed"], 0)
        with open(path, "rb") as original, open(out["path"], "rb") as result:
            self.assertEqual(result.read(), original.read())

    def test_a_scan_keeps_a_pale_note_and_the_edge_of_the_scanner(self):
        props, before, after = self.trim(self.scan(note=True))
        self.assert_close(self.frame(before[0], after[0]), (70, 140, 460, 720))
        props, before, after = self.trim(self.scan(edge=True), margin=0)
        left, top, right, bottom = self.frame(before[0], after[0])
        self.assertEqual((left, top, bottom), (0, 0, 800))                  # the edge is drawn, so it is not cut
        self.assert_close((right,), (450,))

    def test_locked_signed_and_other_files(self):
        doc = fitz.open()
        self.sheet(doc, (100, 150, 300, 400))
        locked = os.path.join(self.tmp, "locked.pdf")
        doc.save(locked, encryption=fitz.PDF_ENCRYPT_AES_256, user_pw="open", owner_pw="own")
        self.assertIn("password-protected", self.refused(locked)["message"])
        self.assertIn("1,3-5", self.refused(locked)["fix"])
        picture = os.path.join(self.tmp, "picture.png")
        Image.new("RGB", (60, 80), "white").save(picture)
        self.assertIn("not a PDF", self.refused(picture)["message"])

        doc = fitz.open()
        self.sheet(doc, (100, 150, 300, 400))
        doc.xref_set_key(doc.pdf_catalog(), "AcroForm", "<</SigFlags 3 /Fields []>>")
        props, before, after = self.trim(doc)
        self.assertEqual(props["warnings"], ["This PDF was signed. The signature no longer holds, because the pages have changed."])

    def test_the_same_file_gives_the_same_bytes(self):
        results = []
        for _ in range(2):
            out = self.call({"method": "invoke", "params": {
                "capability": "document.pdf.trim-margins@1", "settings": {"frame": "same"},
                "inputs": {"document": {"path": PDF}}, "output_dir": tempfile.mkdtemp(dir=self.tmp)}})[0]
            out = out["result"]["outputs"]["document"]
            with open(out["path"], "rb") as stream:
                results.append(stream.read())
            with fitz.open(PDF) as before, fitz.open(out["path"]) as after:
                self.assertEqual([page.get_text() for page in after], [page.get_text() for page in before])
                self.assertEqual(after.get_toc(), before.get_toc())
                self.assertEqual(out["props"]["trimmed"], len(before))
        self.assertEqual(results[0], results[1])


class ScanCleanupTests(AdapterTestCase):
    def clean(self, source, **settings):
        return self.call({"method": "invoke", "params": {
            "capability": "document.scan.cleanup@1", "settings": settings,
            "inputs": {"document": {"path": source}}, "output_dir": self.tmp,
        }})[0]

    def test_clean_straightens_text_and_lifts_the_shadow(self):
        source = os.path.join(os.path.dirname(PDF), "scan.pdf")
        result = self.clean(source, dpi=144)["result"]["outputs"]["document"]
        with fitz.open(result["path"]) as doc:
            self.assertEqual(doc[0].rect, fitz.Rect(0, 0, 360, 450))
            pix = doc[0].get_pixmap(dpi=144, colorspace=fitz.csGRAY)
            image = Image.frombytes("L", (pix.width, pix.height), pix.samples)
            self.assertGreater(image.getpixel((100, 720)), 240)
            # The label and value in the first row should now share a baseline.
            ink = image.point(lambda v: 255 if v < 100 else 0)
            left = ink.crop((40, 150, 200, 230)).getbbox()
            right = ink.crop((215, 150, 455, 230)).getbbox()
            self.assertLessEqual(abs(left[3] - right[3]), 3)

    def test_shadow_only_keeps_the_input_angle(self):
        source = os.path.join(os.path.dirname(PDF), "scan.pdf")
        result = self.clean(source, dpi=144, deskew=False)["result"]["outputs"]["document"]
        with fitz.open(result["path"]) as doc:
            pix = doc[0].get_pixmap(dpi=144, colorspace=fitz.csGRAY)
            image = Image.frombytes("L", (pix.width, pix.height), pix.samples)
            self.assertGreater(image.getpixel((100, 720)), 240)
            ink = image.point(lambda v: 255 if v < 100 else 0)
            left = ink.crop((20, 150, 190, 230)).getbbox()
            right = ink.crop((210, 150, 455, 230)).getbbox()
            self.assertGreater(left[3] - right[3], 10)

    def test_clean_checks_render_size_before_allocating_pixels(self):
        source = os.path.join(self.tmp, "poster.pdf")
        with fitz.open() as doc:
            doc.new_page(width=3000, height=3000)
            doc.save(source)
        self.assertIn("dpi", self.clean(source, dpi=0)["error"]["message"])
        self.assertIn("25 million", self.clean(source, dpi=300)["error"]["message"])

    def test_clean_keeps_blank_pages_and_rotated_page_sizes(self):
        source = os.path.join(self.tmp, "pages.pdf")
        with fitz.open() as doc:
            blank = doc.new_page(width=200, height=300)
            blank.set_rotation(90)
            doc.xref_set_key(blank.xref, "Annots", "[]")
            page = doc.new_page(width=100, height=120)
            scan = fitz.Pixmap(fitz.csGRAY, fitz.IRect(0, 0, 100, 120), False)
            scan.clear_with(220)
            page.insert_image(page.rect, pixmap=scan)
            doc.save(source)
        result = self.clean(source, dpi=72)["result"]["outputs"]["document"]
        with fitz.open(result["path"]) as doc:
            self.assertEqual([p.rect for p in doc], [fitz.Rect(0, 0, 300, 200), fitz.Rect(0, 0, 100, 120)])
            self.assertEqual(doc[0].get_pixmap().pixel(10, 10), (255, 255, 255))

    def test_clean_refuses_to_flatten_text_and_forms(self):
        for name in ("sample.pdf", "form.pdf"):
            reply = self.clean(os.path.join(os.path.dirname(PDF), name))
            self.assertIn("image-only", reply["error"]["message"])
            self.assertEqual(os.listdir(self.tmp), [])

    def test_clean_rejects_named_links_and_widgets_outside_acroform(self):
        scan = os.path.join(os.path.dirname(PDF), "scan.pdf")
        source = os.path.join(self.tmp, "annotated.pdf")
        annotations = ("/Subtype /Link /A << /S /Named /N /Print >>", "/Subtype /Widget /FT /Tx /T (Field)")
        for entries in annotations:
            with self.subTest(entries=entries):
                with fitz.open(scan) as doc:
                    annotation, annots = doc.get_new_xref(), doc.get_new_xref()
                    doc.update_object(annotation, f"<< /Type /Annot /Rect [10 10 50 30] {entries} >>")
                    doc.update_object(annots, f"[{annotation} 0 R]")
                    doc.xref_set_key(doc[0].xref, "Annots", f"{annots} 0 R")
                    doc.save(source)
                reply = self.clean(source, dpi=72)
                self.assertIn("page 1 is not an image-only scan", reply.get("error", {}).get("message", ""))
                self.assertEqual(os.listdir(self.tmp), ["annotated.pdf"])


class SplitSpreadsTests(AdapterTestCase):
    def split(self, doc, save=None, **settings):
        """Cut a document, returning what was reported, the document before and the one after."""
        folder = tempfile.mkdtemp(dir=self.tmp)
        source = os.path.join(folder, "before.pdf")
        doc.save(source, **(save or {}))
        doc.close()
        response = self.call({"method": "invoke", "params": {
            "capability": "document.pdf.split-spreads@1", "settings": settings,
            "inputs": {"document": {"path": source}}, "output_dir": folder}})[0]
        out = response["result"]["outputs"]["document"]
        self.assertEqual(out["props"]["bytes"], os.path.getsize(out["path"]))
        before, after = fitz.open(source), fitz.open(out["path"])
        self.addCleanup(before.close)
        self.addCleanup(after.close)
        self.assertEqual(out["props"]["pages"], len(after))
        return out["props"], before, after

    def refused(self, source, **settings):
        return self.call({"method": "invoke", "params": {
            "capability": "document.pdf.split-spreads@1", "settings": settings,
            "inputs": {"document": {"path": source}}, "output_dir": self.tmp}})[0]["error"]["data"]

    @staticmethod
    def picture(page, part=None):
        shown = page.get_pixmap(matrix=fitz.Matrix(2, 2), clip=part, alpha=False, annots=False)
        return Image.frombytes("RGB", (shown.width, shown.height), shown.samples)

    def assert_halves(self, sheet, left, right, cut=None):
        """The two pages show the two halves of the sheet, dot for dot, and are as large as what they show."""
        wide, high = sheet.rect.width, sheet.rect.height
        cut = wide / 2 if cut is None else cut
        self.assertEqual((left.rect.width, right.rect.width, left.rect.height, right.rect.height),
                         (cut, wide - cut, high, high))
        for half, part in ((left, fitz.Rect(0, 0, cut, high)), (right, fitz.Rect(cut, 0, wide, high))):
            there, here = self.picture(sheet, part), self.picture(half)
            self.assertEqual(there.size, here.size)
            # Words that were written out again without the other half can differ by a shade at their edges.
            apart = max(most for _, most in ImageChops.difference(there, here).getextrema())
            self.assertLessEqual(apart, 2)

    @staticmethod
    def every_word(page):
        """The words in the page, also the ones outside its frame."""
        copy = fitz.open("pdf", page.parent.tobytes())
        sheet = copy[page.number]
        copy.xref_set_key(sheet.xref, "CropBox", "null")
        copy.xref_set_key(sheet.xref, "MediaBox", "[-5000 -5000 5000 5000]")
        return copy[page.number].get_text().split()

    @staticmethod
    def sheet(doc, number, width=800, height=500):
        """A double page: words and a coloured box on each half."""
        page = doc.new_page(width=width, height=height)
        for name, x, colour in (("left", 40, (0.1, 0.2, 0.6)), ("right", width / 2 + 40, (0.7, 0.2, 0.1))):
            page.insert_text((x, 80), f"{name}{number} words", fontsize=16)
            page.draw_rect(fitz.Rect(x, 150, x + 250, 400), color=None, fill=colour)
        return page

    @staticmethod
    def scan(doc, turn=0):
        """A double page that is one picture, as a scanner stores it: often on its side, telling the reader to turn it."""
        picture = Image.new("L", (1600, 1000), 236)
        draw = ImageDraw.Draw(picture)
        for start in (140, 860):
            for row in range(100, 900, 26):
                draw.rectangle((start, row, start + 600 - (row * 7) % 90, row + 9), fill=50)
        draw.rectangle((300, 40, 1300, 70), fill=120)       # a band over both pages, so each half shows where it was cut
        data = io.BytesIO()
        picture.rotate(turn, expand=True).save(data, "PNG")     # turned one way here, and back by the reader
        page = doc.new_page(width=500 if turn % 180 else 800, height=800 if turn % 180 else 500)
        page.insert_image(page.rect, stream=data.getvalue())
        page.set_rotation(turn)
        return page

    def test_double_pages_become_single_pages_in_reading_order(self):
        doc = fitz.open()
        doc.new_page(width=400, height=500).insert_text((40, 80), "cover", fontsize=16)
        self.sheet(doc, 1)
        self.sheet(doc, 2)
        doc.set_metadata({"title": "Two to a sheet"})
        props, before, after = self.split(doc, keep_cover=True)

        self.assertEqual(props["pages"], 5)
        self.assertNotIn("warnings", props)
        self.assertEqual(self.picture(after[0]).tobytes(), self.picture(before[0]).tobytes())     # a cover stays whole
        self.assert_halves(before[1], after[1], after[2])
        self.assert_halves(before[2], after[3], after[4])
        self.assertEqual([page.get_text().split() for page in after],
                         [["cover"], ["left1", "words"], ["right1", "words"], ["left2", "words"], ["right2", "words"]])
        # Each half is a page of its own for a program that looks at the sheet, and for one that reads every word.
        self.assertEqual([tuple(page.mediabox) for page in after[1:3]], [(0, 0, 400, 500), (400, 0, 800, 500)])
        self.assertEqual([self.every_word(page) for page in after[1:3]], [["left1", "words"], ["right1", "words"]])
        self.assertEqual(after.metadata["title"], "Two to a sheet")
        self.assertLess(props["bytes"], 2 * os.path.getsize(before.name))

    def test_an_example_in_a_title_is_not_a_bookmark(self):
        doc = fitz.open()
        page = doc.new_page(width=800, height=600)
        title = f"Example (PDF): [{page.xref} 0 R /XYZ 600 490 0]"
        doc.set_metadata({"title": title})
        doc.set_toc([[1, title, 1, {"kind": fitz.LINK_GOTO, "to": fitz.Point(600, 110)}]])
        _, before, after = self.split(doc)
        self.assertEqual(after.metadata["title"], title)
        self.assertEqual(before.get_toc(), [[1, title, 1]])
        self.assertEqual(after.get_toc(), [[1, title, 2]])

    def test_a_link_without_an_action_does_not_hide_its_neighbour(self):
        doc = fitz.open()
        page = doc.new_page(width=800, height=600)
        for x in (100, 500):
            page.insert_link({"kind": fitz.LINK_URI, "from": fitz.Rect(x, 110, x + 100, 130),
                              "uri": "https://example.org/" + str(x)})
        page = doc.reload_page(page)
        doc.xref_set_key(page.get_links()[0]["xref"], "A", "null")
        _, before, after = self.split(doc)
        self.assertEqual(before[0].get_links()[0]["uri"], "https://example.org/500")
        self.assertFalse(after[0].get_links())
        link, = after[1].get_links()
        self.assertEqual(link["uri"], "https://example.org/500")
        self.assertEqual(link["from"].x0, 100)

    def test_links_notes_fields_and_bookmarks_go_to_their_half(self):
        def book():
            doc = fitz.open()
            for number in (1, 2):
                self.sheet(doc, number)
            page = doc[0]
            page.insert_link({"kind": fitz.LINK_URI, "from": fitz.Rect(40, 60, 200, 90), "uri": "https://example.org/left"})
            page.insert_link({"kind": fitz.LINK_URI, "from": fitz.Rect(440, 60, 600, 90), "uri": "https://example.org/right"})
            page.insert_link({"kind": fitz.LINK_GOTO, "from": fitz.Rect(40, 420, 200, 440), "page": 1, "to": fitz.Point(440, 60)})
            page.insert_link({"kind": fitz.LINK_GOTO, "from": fitz.Rect(440, 420, 600, 440), "page": 1, "to": fitz.Point(40, 60)})
            page.add_highlight_annot(fitz.Rect(440, 64, 560, 84))
            page.add_text_annot((60, 300), "a note on the left")
            field = fitz.Widget()
            field.field_name, field.field_type, field.rect = "name", fitz.PDF_WIDGET_TYPE_TEXT, fitz.Rect(440, 450, 640, 470)
            field.field_value = "Ada"
            page.add_widget(field)
            # Many programs write down the page of a field.
            doc.xref_set_key(next(page.widgets()).xref, "P", f"{page.xref} 0 R")
            doc.set_toc([[1, "One", 1, {"kind": fitz.LINK_GOTO, "to": fitz.Point(40, 200)}],
                         [2, "One, right", 1, {"kind": fitz.LINK_GOTO, "to": fitz.Point(440, 60)}],
                         [2, "One, at the fold", 1, {"kind": fitz.LINK_GOTO, "to": fitz.Point(400, 60)}],
                         [1, "Two", 2], [2, "Two, right", 2, {"kind": fitz.LINK_GOTO, "to": fitz.Point(440, 300)}]])
            # Some programs keep a place as an object of its own and give it a name.
            place = doc.get_new_xref()
            doc.update_object(place, f"[{doc[1].xref} 0 R /XYZ 440 440 0]")
            last = doc.get_outline_xrefs()[-1]
            doc.xref_set_key(last, "A", "null")
            doc.xref_set_key(last, "Dest", f"{place} 0 R")
            doc.xref_set_key(doc.pdf_catalog(), "Names", f"<</Dests<</Names[(far) {place} 0 R]>>>>")
            return fitz.open("pdf", doc.tobytes())

        def found(page):
            return ([(link.get("uri") or link["page"], tuple(link["from"])) for link in page.get_links()],
                    [note.type[1] for note in page.annots()], [(field.field_name, field.field_value, tuple(field.rect))
                                                               for field in page.widgets()])

        props, before, after = self.split(book())
        self.assertEqual(found(after[0]), ([("https://example.org/left", (40, 60, 200, 90)), (3, (40, 420, 200, 440))],
                                           ["Text"], []))
        self.assertEqual(found(after[1]), ([("https://example.org/right", (40, 60, 200, 90)), (2, (40, 420, 200, 440))],
                                           ["Highlight"], [("name", "Ada", (40, 450, 240, 470))]))
        self.assertEqual([entry[:3] for entry in after.get_toc()],     # the fold is the left edge of the right page
                         [[1, "One", 1], [2, "One, right", 2], [2, "One, at the fold", 2], [1, "Two", 3],
                          [2, "Two, right", 4]])
        self.assertEqual(after.resolve_names()["far"]["page"], 3)
        for page in after:                  # a note that names its page names the one it is on now
            for note in list(page.annots()) + list(page.widgets()):
                self.assertIn(after.xref_get_key(note.xref, "P")[1], ("null", f"{page.xref} 0 R"))
        self.assertEqual(after.xref_get_key(next(after[1].widgets()).xref, "P")[1], f"{after[1].xref} 0 R")
        self.assertEqual(after[0].get_links()[1]["to"], fitz.Point(40, 60))       # the same spot, on its new page
        self.assertTrue(after.is_form_pdf)

        props, before, after = self.split(book(), right_to_left=True)
        self.assert_halves(before[0], after[1], after[0])
        self.assertEqual([page.get_text().split()[0] for page in after], ["right1", "left1", "right2", "left2"])
        # A bookmark made for a page points into the top left inch of the sheet, and means the sheet: "Two" leads to
        # its first page in reading order, which is the right one here. A spot further in leads to the page it is on.
        self.assertEqual([entry[:3] for entry in after.get_toc()],
                         [[1, "One", 2], [2, "One, right", 1], [2, "One, at the fold", 1], [1, "Two", 3],
                          [2, "Two, right", 3]])
        self.assertEqual(after.get_toc(simple=False)[3][3]["to"], fitz.Point(0, 0))    # the corner of that page
        self.assertEqual(found(after[0])[1:], (["Highlight"], [("name", "Ada", (40, 450, 240, 470))]))
        self.assertEqual([link.get("uri") or link["page"] for link in after[1].get_links()], ["https://example.org/left", 2])

    def test_a_turned_page_is_cut_as_it_is_shown(self):
        for turn in (0, 90, 180, 270):
            doc = fitz.open()
            flat = turn in (0, 180)
            page = doc.new_page(width=900 if flat else 600, height=600 if flat else 900)
            for at in ((150, 150), (150, 350), (600, 150), (600, 350)) if flat else ((150, 250), (350, 250), (150, 650), (350, 650)):
                page.insert_text(at, f"word{at[0]}x{at[1]}", fontsize=12)
                page.add_text_annot((at[0] + 20, at[1] + 20), f"word{at[0]}x{at[1]}")
                page.insert_link({"kind": fitz.LINK_URI, "from": fitz.Rect(at[0], at[1] - 12, at[0] + 60, at[1] + 4),
                                  "uri": f"https://example.org/word{at[0]}x{at[1]}"})
                page.draw_rect(fitz.Rect(at[0], at[1] + 10, at[0] + 90, at[1] + 60), color=None, fill=(0, 0, 1))
            # The sheet does not start at zero, an earlier crop hides a part of it, and its unit is two points.
            doc.xref_set_key(page.xref, "MediaBox", "[50 60 950 660]" if flat else "[50 60 650 960]")
            doc.xref_set_key(page.xref, "CropBox", "[70 200 830 660]" if flat else "[70 200 530 960]")
            doc.xref_set_key(page.xref, "TrimBox", "[80 210 820 650]" if flat else "[80 210 520 950]")
            doc.xref_set_key(page.xref, "UserUnit", "2")
            doc.xref_set_key(page.xref, "Rotate", str(turn))
            props, before, after = self.split(fitz.open("pdf", doc.tobytes()))
            with self.subTest(turn=turn):
                self.assertEqual((before[0].rect.width, before[0].rect.height), (1520, 920))
                self.assert_halves(before[0], after[0], after[1])
                self.assertEqual([page.rotation for page in after], [turn, turn])
                self.assertEqual(after.xref_get_key(after[0].xref, "TrimBox"), ("null", "null"))
                # Each half has the two words it shows and their links, and not the two it hides.
                words = [page.get_text().split() for page in after]
                self.assertEqual([len(found) for found in words], [2, 2])
                self.assertEqual(sorted(words[0] + words[1]), sorted(before[0].get_text().split()))
                for page, found in zip(after, words):
                    self.assertEqual(self.every_word(page), found)
                    self.assertEqual(sorted(link["uri"][20:] for link in page.get_links()), sorted(found))
                    self.assertEqual(sorted(note.info["content"] for note in page.annots()), sorted(found))
                    for link in page.get_links():
                        self.assertTrue(link["from"] in page.rect, link["from"])

    def test_a_scan_is_cut_as_it_is_shown_and_its_picture_is_stored_once(self):
        for turn in (0, 90, 180, 270):
            doc = fitz.open()
            self.scan(doc, turn)
            page = self.scan(doc, turn)
            doc.xref_set_key(page.xref, "UserUnit", "2")            # and a page that counts in its own unit
            props, before, after = self.split(fitz.open("pdf", doc.tobytes()), split_percent=45)
            with self.subTest(turn=turn):
                self.assertEqual([(page.rect.width, page.rect.height) for page in before], [(800, 500), (1600, 1000)])
                self.assertEqual([page.rect.width for page in after], [360, 440, 720, 880])
                self.assertEqual([page.rotation for page in after], [turn] * 4)
                for number in (0, 1):
                    left, right = after[2 * number], after[2 * number + 1]
                    self.assertEqual(left.get_images()[0][0], right.get_images()[0][0])
                    self.assert_halves(before[number], left, right, cut=left.rect.width)
                self.assertLess(props["bytes"], 1.1 * os.path.getsize(before.name))

    def test_the_place_to_cut_can_be_given_and_a_cover_kept(self):
        def book():
            doc = fitz.open()
            self.sheet(doc, 0)              # a cover as wide as a double page
            for number in (1, 2, 3):
                self.sheet(doc, number)
            return doc

        props, before, after = self.split(book(), keep_cover=True)
        self.assertEqual(props["pages"], 7)                                     # a cover and three double pages
        self.assertEqual(self.picture(after[0]).tobytes(), self.picture(before[0]).tobytes())
        self.assertEqual([page.get_text().split()[0] for page in after],
                         ["left0", "left1", "right1", "left2", "right2", "left3", "right3"])

        props, before, after = self.split(book(), split_percent=40)
        self.assertEqual([page.rect.width for page in after], [320, 480] * 4)
        for number in range(4):
            self.assert_halves(before[number], after[2 * number], after[2 * number + 1], cut=320)
        props, before, after = self.split(book(), split_percent=62.5, right_to_left=True, keep_cover=True)
        self.assertEqual([page.rect.width for page in after], [800, 300, 500, 300, 500, 300, 500])
        self.assert_halves(before[1], after[2], after[1], cut=500)

    def test_a_file_in_which_nothing_is_cut_comes_back_as_it_was(self):
        doc = fitz.open()
        self.sheet(doc, 1)
        doc.xref_set_key(doc.pdf_catalog(), "AcroForm", "<</SigFlags 3/Fields[]>>")     # signed: every byte counts
        props, before, after = self.split(fitz.open("pdf", doc.tobytes()), keep_cover=True, save={"deflate": True})
        with open(before.name, "rb") as old, open(after.name, "rb") as new:
            self.assertEqual(new.read(), old.read())
        # Nothing was cut, so the signature holds and only that is said.
        self.assertEqual(props["warnings"], ["Nothing was cut: the only page is the cover, and keep_cover leaves it whole."])

    def test_words_and_notes_across_the_fold_stay_whole(self):
        doc = fitz.open()
        page = self.sheet(doc, 1)
        page.insert_text((330, 40), "A heading across the fold", fontsize=18)
        page.insert_link({"kind": fitz.LINK_URI, "from": fitz.Rect(330, 20, 520, 45), "uri": "https://example.org/"})
        page.add_highlight_annot(fitz.Rect(300, 60, 480, 90))
        props, before, after = self.split(doc)
        self.assert_halves(before[0], after[0], after[1])                   # the letter on the cut shows on both
        self.assertEqual([len(page.get_links()) for page in after], [0, 1])  # a link goes where most of it is
        self.assertEqual([len(list(page.annots())) for page in after], [1, 0])
        left, right = (sorted(self.every_word(page)) for page in after)     # the n of "heading" stands on the cut
        self.assertEqual(left, ["A", "headin", "left1", "words"])
        self.assertEqual(right, ["across", "fold", "ng", "right1", "the", "words"])

    def test_page_numbers_go_on_and_settings_that_make_no_sense_are_refused(self):
        def book():
            doc = fitz.open()
            for number in (1, 2, 3):
                self.sheet(doc, number)
            doc.set_page_labels([{"startpage": 0, "prefix": "", "style": "r", "firstpagenum": 1},
                                 {"startpage": 2, "prefix": "A-", "style": "D", "firstpagenum": 5}])
            return doc

        props, before, after = self.split(book())
        self.assertEqual([page.get_label() for page in after], ["i", "ii", "iii", "iv", "A-5", "A-6"])

        source = os.path.join(self.tmp, "book.pdf")
        book().save(source)
        for settings, said in (({"split_percent": 100}, "split_percent must be between 1 and 99"),
                               ({"split_percent": 0.5}, "split_percent must be between 1 and 99"),
                               ({"split_percent": 0}, "split_percent must be between 1 and 99"),
                               ({"split_percent": "40"}, "split_percent must be"), ({"split_percent": True}, "split_percent"),
                               ({"right_to_left": "yes"}, "right_to_left must be true or false"),
                               ({"keep_cover": 1}, "keep_cover must be true or false")):
            with self.subTest(settings=settings):
                self.assertIn(said, self.refused(source, **settings)["message"])

    def test_a_locked_or_signed_pdf_and_a_file_that_is_no_pdf(self):
        doc = fitz.open()
        self.sheet(doc, 1)
        doc.xref_set_key(doc.pdf_catalog(), "AcroForm", "<</SigFlags 3/Fields[]>>")
        locked = {"encryption": fitz.PDF_ENCRYPT_AES_256, "owner_pw": "owner", "user_pw": ""}
        props, before, after = self.split(fitz.open("pdf", doc.tobytes()), save=locked)
        self.assertEqual(after.metadata["encryption"], before.metadata["encryption"])   # what was not allowed still is not
        self.assertIn("AES", after.metadata["encryption"])
        self.assert_halves(before[0], after[0], after[1])
        self.assertEqual(props["warnings"], ["This PDF was signed. The signature no longer holds, because the pages "
                                             "have changed."])

        source = os.path.join(self.tmp, "closed.pdf")
        doc = fitz.open()
        self.sheet(doc, 1)
        doc.save(source, encryption=fitz.PDF_ENCRYPT_AES_256, owner_pw="owner", user_pw="reader")
        refusal = self.refused(source)
        self.assertIn("password-protected", refusal["message"])
        self.assertIn("document.pdf.decrypt", refusal["fix"])
        picture = os.path.join(self.tmp, "picture.png")
        Image.new("RGB", (80, 50), "white").save(picture)
        self.assertIn("supply a scanned PDF", self.refused(picture)["message"])

    def test_the_same_file_comes_out_twice(self):
        folder = tempfile.mkdtemp(dir=self.tmp)
        source = os.path.join(folder, "book.pdf")
        doc = fitz.open()
        self.sheet(doc, 1)
        self.scan(doc, 90)
        doc.save(source, no_new_id=True)        # a file that has no identifier of its own must not be given the time
        made = []
        for run in ("one", "two"):
            out = self.call({"method": "invoke", "params": {
                "capability": "document.pdf.split-spreads@1", "settings": {},
                "inputs": {"document": {"path": source}},
                "output_dir": tempfile.mkdtemp(dir=folder)}})[0]["result"]["outputs"]["document"]
            with open(out["path"], "rb") as file:
                made.append(file.read())
        self.assertEqual(made[0], made[1])


class SpreadTests(AdapterTestCase):
    def test_bookmarks_title_attachments_and_xml_metadata_are_kept(self):
        path = os.path.join(self.tmp, "annual.pdf")
        with fitz.open() as book:
            for _ in range(3):
                book.new_page(width=800, height=600).insert_text((50, 50), "spread")
            book.set_toc([[1, "One", 1], [2, "Three", 3]])
            book.set_metadata({"title": "My Book"})
            book.set_xml_metadata('<x:xmpmeta xmlns:x="adobe:ns:meta/">kept-marker</x:xmpmeta>')
            book.embfile_add("notes", b"hi", filename="fallback.txt", ufilename="R\u00e9sum\u00e9.txt",
                             desc="my notes")
            book.save(path)

        def split():
            reply = self.call({"method": "invoke", "params": {
                "capability": "document.pdf.split-spreads@1", "settings": {},
                "inputs": {"document": {"path": path}}, "output_dir": tempfile.mkdtemp(dir=self.tmp)}})[0]
            return reply["result"]["outputs"]["document"]["path"]

        first = split()
        time.sleep(1.1)             # dates made anew would differ
        with open(first, "rb") as one, open(split(), "rb") as two:
            self.assertEqual(one.read(), two.read())
        with fitz.open(path) as source, fitz.open(first) as result:
            self.assertEqual(result.get_toc(), [[1, "One", 1], [2, "Three", 5]])
            self.assertEqual(result.metadata["title"], "My Book")
            self.assertEqual(result.get_xml_metadata(), source.get_xml_metadata())
            self.assertEqual(result.embfile_names(), source.embfile_names())
            kept, given = result.embfile_info("notes"), source.embfile_info("notes")
            del kept["length"], given["length"]         # the stored bytes may be compressed on saving
            self.assertEqual(kept, given)
            self.assertEqual(result.embfile_get("notes"), b"hi")

    def test_split_preserves_web_bookmarks_but_not_conformance_claims(self):
        path = os.path.join(self.tmp, "book.pdf")
        url = "https://example.org/index"
        with fitz.open() as book:
            for _ in range(3):
                book.new_page(width=800, height=400)
            book.set_toc([[1, "Third", 3], [1, "Index", -1, {"kind": fitz.LINK_URI, "uri": url}]])
            book.set_xml_metadata(
                '<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
                '<rdf:Description xmlns:a="http://www.aiim.org/pdfa/ns/id/" xmlns:u="http://www.aiim.org/pdfua/ns/id/" '
                'xmlns:dc="http://purl.org/dc/elements/1.1/" a:part="3" a:conformance="B">'
                '<u:part>1</u:part><dc:title>My book</dc:title></rdf:Description></rdf:RDF></x:xmpmeta>')
            book.save(path)
        reply = self.call({"method": "invoke", "params": {
            "capability": "document.pdf.split-spreads@1", "settings": {"keep_cover": True, "right_to_left": True},
            "inputs": {"document": {"path": path}}, "output_dir": self.tmp}})[0]
        with fitz.open(reply["result"]["outputs"]["document"]["path"]) as result:
            xml = result.get_xml_metadata()
            self.assertIn("<dc:title>My book</dc:title>", xml)
            self.assertNotIn("a:part", xml)
            self.assertNotIn("a:conformance", xml)
            self.assertNotIn("u:part", xml)
            first, site = result.get_toc(simple=False)
            self.assertEqual(first[:3], [1, "Third", 4])
            self.assertEqual(site[3].get("uri"), url)

    def test_split_removes_print_claims_but_keeps_custom_press_metadata(self):
        path = os.path.join(self.tmp, "print.pdf")
        with fitz.open() as book:
            sheet = book.new_page(width=800, height=400)
            book.xref_set_key(sheet.xref, "TrimBox", "[5 5 795 395]")
            book.xref_set_key(book.pdf_catalog(), "OutputIntents", "[<< /S /GTS_PDFX /OutputConditionIdentifier (FOGRA39) >>]")
            book.set_xml_metadata(
                '<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
                '<rdf:Description xmlns:p="http://www.npes.org/pdfx/ns/id/" xmlns:custom="http://ns.adobe.com/pdfx/1.3/" '
                'p:GTS_PDFXVersion="PDF/X-4" custom:Press="Station 2">'
                '<custom:GTS_PDFXConformance>PDF/X-4</custom:GTS_PDFXConformance>'
                '</rdf:Description></rdf:RDF></x:xmpmeta>')
            book.save(path)
        reply = self.call({"method": "invoke", "params": {
            "capability": "document.pdf.split-spreads@1", "settings": {},
            "inputs": {"document": {"path": path}}, "output_dir": self.tmp}})[0]
        with fitz.open(reply["result"]["outputs"]["document"]["path"]) as result:
            xml = result.get_xml_metadata()
            self.assertIn('custom:Press="Station 2"', xml)
            self.assertNotIn("GTS_PDFX", xml)

    def split(self, rotation=0, **settings):
        path = os.path.join(self.tmp, "book.pdf")
        with fitz.open() as book:
            book.new_page(width=100, height=100)
            for _ in range(3):
                page = book.new_page(width=200, height=100)
                page.draw_rect((0, 0, 100, 100), fill=(1, 0, 0), color=None)
                page.draw_rect((100, 0, 200, 100), fill=(0, 0, 1), color=None)
                page.set_rotation(rotation)
            book.save(path)
        return self.call({"method": "invoke", "params": {
            "capability": "document.pdf.split-spreads@1", "settings": settings,
            "inputs": {"document": {"path": path}}, "output_dir": self.tmp}})[0]

    def test_cropped_rotated_pages_reassemble_pixel_for_pixel(self):
        path = os.path.join(self.tmp, "cropped.pdf")
        with fitz.open() as book:
            originals = []
            for unit in (1, 2):
                for crop in (False, True):
                    for angle in (0, 90, 180, 270):
                        page = book.new_page(width=200, height=100)
                        page.draw_rect((20, 10, 100, 80), fill=(1, 0, 0), color=None)
                        page.draw_rect((100, 25, 175, 90), fill=(0, 0, 1), color=None)
                        if crop:
                            page.set_cropbox(fitz.Rect(10, 5, 190, 95))
                        page.set_rotation(angle)
                        book.xref_set_key(page.xref, "UserUnit", str(unit))
                        originals.append(page.get_pixmap())
            book.save(path)
        reply = self.call({"method": "invoke", "params": {
            "capability": "document.pdf.split-spreads@1", "settings": {"split_percent": 40},
            "inputs": {"document": {"path": path}}, "output_dir": self.tmp}})[0]
        with fitz.open(reply["result"]["outputs"]["document"]["path"]) as doc:
            self.assertEqual(len(doc), 2 * len(originals))
            for i, original in enumerate(originals):
                fold = original.width * 2 // 5
                for j, (start, stop) in enumerate(((0, fold), (fold, original.width))):
                    half = doc[2 * i + j].get_pixmap()
                    self.assertEqual((half.width, half.height), (stop - start, original.height))
                    pixels = original.samples
                    expected = b"".join(pixels[y + start * 3:y + stop * 3]
                                        for y in range(0, len(pixels), original.stride))
                    self.assertEqual(half.samples, expected)

    def test_hidden_layers_are_not_exposed(self):
        path = os.path.join(self.tmp, "layers.pdf")
        with fitz.open() as book:
            layer = book.add_ocg("Private", on=0)
            book.new_page().insert_text((40, 50), "Hidden", oc=layer)
            book.save(path)
        reply = self.call({"method": "invoke", "params": {
            "capability": "document.pdf.split-spreads@1", "settings": {},
            "inputs": {"document": {"path": path}}, "output_dir": self.tmp}})[0]
        self.assertIn("layers", reply["error"]["message"])

    def test_cover_and_three_spreads(self):
        reply = self.split(keep_cover=True)
        with fitz.open(reply["result"]["outputs"]["document"]["path"]) as doc:
            self.assertEqual(len(doc), 7)
            self.assertEqual([p.get_pixmap().pixel(50, 50) for p in doc][1:], [(255, 0, 0), (0, 0, 255)] * 3)

    def test_offset_fold_and_right_first(self):
        reply = self.split(right_to_left=True, split_percent=40)
        with fitz.open(reply["result"]["outputs"]["document"]["path"]) as doc:
            self.assertEqual([p.rect.width for p in doc], [60, 40] + [120, 80] * 3)
            self.assertEqual(doc[2].get_pixmap().pixel(70, 50), (0, 0, 255))

    def test_upside_down_scan(self):
        reply = self.split(rotation=180, keep_cover=True)
        with fitz.open(reply["result"]["outputs"]["document"]["path"]) as doc:
            self.assertEqual(doc[1].get_pixmap().pixel(50, 50), (0, 0, 255))

    def test_reject_edge(self):
        self.assertIn("error", self.split(split_percent=100))


class CompareTests(AdapterTestCase):
    def pdf(self, name, draw, size=(120, 90), rotation=0):
        path = os.path.join(self.tmp, name)
        with fitz.open() as doc:
            for marks in draw:
                page = doc.new_page(width=size[0], height=size[1])
                for x, colour in marks:
                    page.draw_rect((x, 10, x + 10, 20), color=None, fill=colour)
                page.set_rotation(rotation)
            doc.save(path)
        return path

    def comparison_request(self, original, revised, **settings):
        inputs = {"document": {"path": original}}
        if revised:
            inputs["revised"] = {"path": revised}
        return {"method": "invoke", "params": {
            "capability": "document.pdf.compare@1", "settings": settings, "inputs": inputs,
            "output_dir": tempfile.mkdtemp(dir=self.tmp),
        }}

    def compare(self, original, revised, **settings):
        return self.call(self.comparison_request(original, revised, **settings))[0]

    def report(self, *args, **settings):
        result = self.compare(*args, **settings)["result"]["outputs"]["document"]
        self.assertEqual(result["props"]["bytes"], os.path.getsize(result["path"]))
        return fitz.open(result["path"]), result["props"]

    def test_same_comparison_produces_identical_pdf_bytes(self):
        original = self.pdf("old.pdf", [[]])
        revised = self.pdf("new.pdf", [[(20, (0, 0, 0))]])
        replies = self.call(*(self.comparison_request(original, revised) for _ in range(2)))
        first, second = (reply["result"]["outputs"]["document"]["path"] for reply in replies)
        with open(first, "rb") as a, open(second, "rb") as b:
            self.assertEqual(a.read(), b.read())

    def test_highlights_both_directions_and_colour_only_changes(self):
        black = (0, 0, 0)
        old = self.pdf("old.pdf", [[(10, black), (50, (1, 0, 0)), (70, black)]])
        new = self.pdf("new.pdf", [[(30, black), (50, (0, 0, 1)), (70, black)]])
        # The red to blue change is also detectable when luminance differences are ignored.
        report, props = self.report(old, new, dpi=72, tolerance=60)
        with report:
            self.assertEqual(props["changed_pages"], 1)
            pixels = report[0].get_pixmap()
            self.assertEqual(pixels.pixel(15, 61), (0, 93, 194))
            self.assertEqual(pixels.pixel(35, 61), (197, 77, 0))
            self.assertEqual(pixels.pixel(55, 61), (118, 41, 165))
            self.assertEqual(pixels.pixel(75, 61), (119, 119, 119))
            self.assertEqual(pixels.pixel(95, 61), (255, 255, 255))

    def test_changed_only_keeps_original_numbers_and_blank_added_or_removed_pages(self):
        old = self.pdf("old.pdf", [[], [], []])
        new = self.pdf("new.pdf", [[], [(10, (0, 0, 0))], [], []])
        for left, right, label in ((old, new, "Added"), (new, old, "Removed")):
            report, props = self.report(left, right, pages="changed")
            with report:
                self.assertEqual((props["compared_pages"], props["changed_pages"], len(report)), (4, 2, 2))
                self.assertEqual(props[label.lower() + "_pages"], 1)
                self.assertIn("Page 2 - Changed", report[0].get_text())
                self.assertIn("Page 4 - " + label, report[1].get_text())
        report, props = self.report(old, new)
        with report:
            self.assertEqual(len(report), 4)
            self.assertIn("Page 1 - Unchanged", report[0].get_text())

    def test_same_appearance_and_tolerance_produce_a_valid_summary(self):
        old = self.pdf("old.pdf", [[(10, (0, 0, 0))]])
        new = self.pdf("new.pdf", [[(10, (1 / 255, 0, 0))]])
        for other, tolerance in ((old, 0), (new, 1)):
            report, props = self.report(old, other, pages="changed", tolerance=tolerance)
            with report:
                self.assertEqual(props["changed_pages"], 0)
                self.assertIn("No visual differences", report[0].get_text())
        report, props = self.report(old, new)
        with report:
            self.assertEqual(props["changed_pages"], 1)

    def test_same_visible_crop_ignores_metadata_and_hidden_artwork(self):
        paths = []
        for index in range(2):
            path = os.path.join(self.tmp, f"crop{index}.pdf")
            with fitz.open() as doc:
                page = doc.new_page(width=200, height=200)
                page.insert_text((60, 80), "Same price")
                if index:
                    page.insert_text((10, 20), "Outside the crop")
                    doc.set_metadata({"title": "Second edition"})
                page.set_cropbox(fitz.Rect(50, 50, 170, 140))
                doc.save(path)
            paths.append(path)
        report, props = self.report(*paths)
        with report:
            self.assertEqual(props["changed_pages"], 0)
            self.assertIn("Unchanged", report[0].get_text())

    def test_rotated_pages_and_size_only_changes(self):
        marks = [[(10, (0, 0, 0))]]
        original = self.pdf("old.pdf", marks)
        rotated = self.pdf("rotated.pdf", marks, rotation=90)
        report, props = self.report(original, rotated, dpi=72)
        with report:
            self.assertEqual(props["changed_pages"], 1)
            self.assertIn("120 x 90 to 90 x 120", report[0].get_text())
            self.assertEqual(report[0].get_pixmap().pixel(75, 61), (197, 77, 0))
        bigger = self.pdf("larger.pdf", marks, size=(130, 90))
        report, props = self.report(original, bigger, pages="changed")
        with report:
            self.assertEqual(props["changed_pages"], 1)
            self.assertIn("Size:", report[0].get_text())

    def test_scan_and_visible_note_changes(self):
        paths = []
        for index in range(3):
            path = os.path.join(self.tmp, f"scan{index}.pdf")
            with fitz.open() as doc:
                page = doc.new_page(width=120, height=90)
                png = io.BytesIO()
                Image.new("RGB", (40, 40), "white" if index == 0 else "black").save(png, "PNG")
                page.insert_image((10, 10, 50, 50), stream=png.getvalue())
                if index == 2:
                    page.add_freetext_annot((60, 10, 115, 40), "New")
                doc.save(path)
            paths.append(path)
        for first, second in zip(paths, paths[1:]):
            report, props = self.report(first, second)
            with report:
                self.assertEqual(props["changed_pages"], 1)

    def test_refuses_bad_settings_missing_input_locked_pdf_and_oversized_page(self):
        for settings in ({"dpi": 0}, {"dpi": 301}, {"tolerance": -1}, {"tolerance": True}, {"pages": "odd"}):
            with self.subTest(settings=settings):
                self.assertIn(next(iter(settings)), self.compare(PDF, PDF, **settings)["error"]["message"])
        self.assertIn("revised", self.compare(PDF, None)["error"]["message"])
        png = os.path.join(self.tmp, "image.png")
        Image.new("RGB", (10, 10)).save(png)
        self.assertIn("both inputs", self.compare(PDF, png)["error"]["message"])
        locked = os.path.join(self.tmp, "locked.pdf")
        with fitz.open(PDF) as doc:
            doc.save(locked, encryption=fitz.PDF_ENCRYPT_AES_256, user_pw="x", owner_pw="y")
        for left, right in ((PDF, locked), (locked, PDF)):
            self.assertIn("decrypt", self.compare(left, right)["error"]["message"])
        huge = self.pdf("huge.pdf", [[]], size=(10000, 10000))
        self.assertIn("lower the dpi", self.compare(PDF, huge)["error"]["message"])


class FillFormTests(AdapterTestCase):
    """Values are checked twice: what the file stores, and what a reader sees on the page."""
    BOXES = {"name": (150, 70, 400, 90), "auto": (150, 110, 400, 130), "notes": (150, 150, 400, 190),
             "agree": (150, 200, 165, 215), "country": (150, 230, 300, 250), "size": (150, 260, 300, 300),
             "locked": (150, 320, 400, 340), "code": (150, 350, 400, 370)}

    def form(self, name="form.pdf", *, checked=False):
        path = os.path.join(self.tmp, name)
        kinds = {"agree": fitz.PDF_WIDGET_TYPE_CHECKBOX, "country": fitz.PDF_WIDGET_TYPE_COMBOBOX,
                 "size": fitz.PDF_WIDGET_TYPE_LISTBOX}
        with fitz.open() as doc:
            page = doc.new_page()
            for key, box in self.BOXES.items():
                field = fitz.Widget()
                field.field_type, field.field_name = kinds.get(key, fitz.PDF_WIDGET_TYPE_TEXT), key
                field.rect, field.border_width, field.border_color = fitz.Rect(box), 1, (0, 0, 0)
                field.text_fontsize = 0 if key == "auto" else 12
                if key in ("country", "size"):
                    field.choice_values = ["Pakistan", "Japan", "Peru"] if key == "country" else ["S", "M", "L", "XL", "XXL"]
                field.field_value = {"agree": checked, "country": "Pakistan", "size": "S", "locked": "fixed"}.get(key, "")
                field.field_flags = {"notes": fitz.PDF_TX_FIELD_IS_MULTILINE, "locked": 1}.get(key, 0)
                field.text_maxlen = 4 if key == "code" else 0
                page.add_widget(field)
            doc.save(path)
        return path

    def radio_form(self, states=("basic", "pro"), flags=49152):
        """Two round buttons that share one field, which PyMuPDF cannot create by itself."""
        path = os.path.join(self.tmp, "radio.pdf")
        with fitz.open() as doc:
            page = doc.new_page()
            parent, kids = doc.get_new_xref(), []
            for n, state in enumerate(states):
                looks = []
                for drawing in (b"0 0 0 rg 4 4 7 7 re f", b" "):
                    looks.append(doc.get_new_xref())
                    doc.update_object(looks[-1], "<</Type/XObject/Subtype/Form/BBox[0 0 15 15]>>")
                    doc.update_stream(looks[-1], drawing, new=True)
                kids.append(doc.get_new_xref())
                doc.update_object(kids[-1], f"<</Type/Annot/Subtype/Widget/Rect[50 {600 - n * 40} 65 {615 - n * 40}]/F 4/AS/Off"
                                            f"/Parent {parent} 0 R/AP<</N<</{state.replace(" ", "#20")} {looks[0]} 0 R/Off {looks[1]} 0 R>>>>>>")
            refs = " ".join(f"{kid} 0 R" for kid in kids)
            doc.update_object(parent, f"<</FT/Btn/Ff {flags}/T(plan)/V/Off/Kids[{refs}]>>")
            doc.xref_set_key(page.xref, "Annots", f"[{refs}]")
            doc.xref_set_key(doc.pdf_catalog(), "AcroForm", f"<</Fields[{parent} 0 R]>>")
            doc.save(path)
        return path

    def mail_merge(self, csv_text, form=None, encoding="utf-8"):
        data = os.path.join(self.tmp, "people.csv")
        with open(data, "w", encoding=encoding, newline="") as f:
            f.write(csv_text)
        out = tempfile.mkdtemp(dir=self.tmp)
        reply = self.call({"method": "invoke", "params": {
            "capability": "document.pdf.mail-merge@1", "output_dir": out,
            "inputs": {"document": {"path": form or self.form()}, "data": {"path": data}}}})[0]
        return reply, out

    def test_mail_merge_keeps_rows_separate_and_in_order(self):
        reply, _ = self.mail_merge('\ufeffname,code\r\n"Li, Mei",0012\r\n\r\nAda,0042\r\n')
        self.assertNotIn("error", reply)
        with zipfile.ZipFile(reply["result"]["outputs"]["archive"]["path"]) as archive:
            self.assertEqual(archive.namelist(), ["0001.pdf", "0002.pdf"])
            for path, expected in zip(archive.namelist(), [("Li, Mei", "0012"), ("Ada", "0042")]):
                with fitz.open(stream=archive.read(path), filetype="pdf") as doc:
                    fields = {w.field_name: w.field_value for w in doc[0].widgets()}
                    self.assertEqual((fields["name"], fields["code"]), expected)
                    self.assertEqual(fields["country"], "Pakistan")

    def test_mail_merge_skips_empty_rows(self):
        reply, _ = self.mail_merge("name,code\r\nMei,0012\r\n,\r\nAda,\r\n , \r\n,\r\n")
        self.assertNotIn("error", reply)
        with zipfile.ZipFile(reply["result"]["outputs"]["archive"]["path"]) as archive:
            names = []
            for path in archive.namelist():
                with fitz.open(stream=archive.read(path), filetype="pdf") as doc:
                    names.append({w.field_name: w.field_value for w in doc[0].widgets()}["name"])
        self.assertEqual(names, ["Mei", "Ada"])
        reply, out = self.mail_merge("name,code\r\n,\r\n")
        self.assertIn("no data rows", reply["error"]["message"])
        self.assertEqual(os.listdir(out), [])

    def test_mail_merge_reads_booleans_only_for_checkboxes(self):
        form = self.form(checked=True)
        self.assertEqual(self.stored(form)["agree"], "Yes")
        reply, _ = self.mail_merge("agree,name,notes\ntrue,false,123456789012345.68\nfalse,true,123.40\n", form)
        self.assertNotIn("error", reply)
        with zipfile.ZipFile(reply["result"]["outputs"]["archive"]["path"]) as archive:
            expected_fields = [("Yes", "false", "123456789012345.68"), ("Off", "true", "123.40")]
            for path, expected in zip(archive.namelist(), expected_fields, strict=True):
                with fitz.open(stream=archive.read(path), filetype="pdf") as doc:
                    fields = {w.field_name: w.field_value for w in doc[0].widgets()}
                    self.assertEqual((fields["agree"], fields["name"], fields["notes"]), expected)

    def test_mail_merge_preserves_native_button_states(self):
        for flags in (49152, 0):
            with self.subTest(flags=flags):
                form = self.radio_form(("false", "not sure"), flags)
                reply, _ = self.mail_merge("plan\nfalse\nnot sure\nOff\n", form)
                self.assertNotIn("error", reply)
                with zipfile.ZipFile(reply["result"]["outputs"]["archive"]["path"]) as archive:
                    expected_states = [["/false", "/Off"], ["/Off", "/not sure"], ["/Off", "/Off"]]
                    for path, expected in zip(archive.namelist(), expected_states, strict=True):
                        with fitz.open(stream=archive.read(path), filetype="pdf") as doc:
                            self.assertEqual([doc.xref_get_key(w.xref, "AS")[1] for w in doc[0].widgets()], expected)

    def test_mail_merge_reads_what_excel_saves(self):
        plain = "name,code\r\nZo\u00eb,0012\r\nAda,0042\r\n"
        for title, csv_text, encoding in (("quoted header", plain.replace("name,code", '"name","code"').replace(",", ";"), "utf-8"),
                                          ("quoted tabs", plain.replace("name,code", '"name","code"').replace(",", "\t"), "utf-8"),
                                          ("semicolons", plain.replace(",", ";"), "utf-8-sig"),
                                          ("Unicode Text", plain.replace(",", "\t"), "utf-16")):
            with self.subTest(title):
                reply, _ = self.mail_merge(csv_text, encoding=encoding)
                self.assertNotIn("error", reply)
                people = []
                with zipfile.ZipFile(reply["result"]["outputs"]["archive"]["path"]) as archive:
                    for name in archive.namelist():
                        with fitz.open(stream=archive.read(name), filetype="pdf") as doc:
                            fields = {w.field_name: w.field_value for w in doc[0].widgets()}
                            people.append((fields["name"], fields["code"]))
                self.assertEqual(people, [("Zo\u00eb", "0012"), ("Ada", "0042")])

    def test_mail_merge_names_the_encoding_it_needs(self):
        reply, out = self.mail_merge("name\nZo\u00eb\n", encoding="cp1252")
        self.assertIn("CSV UTF-8", reply["error"]["message"])
        self.assertEqual(os.listdir(out), [])

    def test_mail_merge_rejects_invalid_input_without_partial_files(self):
        for data, message in [("name,name\na,b", "duplicate"), (",code\na,b", "header"),
                              ("name\n", "no data"), ("missing\na", "missing"),
                              ("name\na\nb,c", "row 3"), ("country\nJapan\ninvalid", "row 3"),
                              ('name\na\n"open', "row 3")]:
            with self.subTest(data=data):
                reply, out = self.mail_merge(data)
                self.assertIn(message, reply["error"]["message"])
                self.assertEqual(os.listdir(out), [])

    def fill(self, data, form=None, settings=None, encoding="utf-8"):
        answers = os.path.join(tempfile.mkdtemp(dir=self.tmp), "answers.json")
        with open(answers, "w", encoding=encoding) as f:
            f.write(data if isinstance(data, str) else json.dumps(data))
        return self.call({"method": "invoke", "params": {
            "capability": "document.pdf.fill-form@1", "settings": settings or {}, "output_dir": tempfile.mkdtemp(dir=self.tmp),
            "inputs": {"document": {"path": form or self.form()}, "data": {"path": answers}}}})[0]

    def filled(self, data, form=None, settings=None):
        res = self.fill(data, form, settings)
        self.assertNotIn("error", res)
        return res["result"]["outputs"]["document"]

    def stored(self, path):
        with fitz.open(path) as doc:
            return {w.field_name: w.field_value for page in doc for w in page.widgets()}

    def ink(self, path, key):
        """Rows of the picture, in points from the top of the box, that have ink inside the border."""
        with fitz.open(path) as doc:
            box = fitz.Rect(self.BOXES[key]) + (2, 2, -2, -2)
            pix = doc[0].get_pixmap(dpi=144, clip=box, colorspace=fitz.csGRAY)
            return [y / 2 for y in range(pix.height) if min(pix.samples[y * pix.stride:(y + 1) * pix.stride]) < 128]

    def seen(self, path, key):
        with fitz.open(path) as doc:
            return doc[0].get_text(clip=fitz.Rect(self.BOXES[key])).strip()

    def test_fill_keeps_exact_decimal_text(self):
        for number in ("123456789012345.68", "123456789012345.69", "123.40", "1e309"):
            with self.subTest(number=number):
                path = self.filled('{"name":' + number + '}')["path"]
                self.assertEqual(self.stored(path)["name"], number)
                self.assertEqual(self.seen(path, "name"), number)
        conflict = '{"name":123456789012345.68,"name":123456789012345.69}'
        self.assertIn("more than one answer", self.fill(conflict)["error"]["message"])

    def test_fill_reads_answers_saved_by_windows_programs(self):
        for encoding in ("utf-8-sig", "utf-16"):
            with self.subTest(encoding=encoding):
                reply = self.fill('{"name": "Zo\u00eb", "code": 1.50}', encoding=encoding)
                self.assertIn("result", reply, reply)
                stored = self.stored(reply["result"]["outputs"]["document"]["path"])
                self.assertEqual((stored["name"], stored["code"]), ("Zo\u00eb", "1.50"))

    def test_fill_text_checkbox_and_choices(self):
        out = self.filled({"name": "Ayesha Khan", "notes": "Line one\nLine two", "agree": True, "country": "Japan", "code": 42})
        self.assertEqual(out["props"]["filled"], 5)
        stored = self.stored(out["path"])
        self.assertEqual((stored["name"], stored["country"], stored["code"]), ("Ayesha Khan", "Japan", "42"))
        self.assertEqual((stored["locked"], stored["size"]), ("fixed", "S"))
        for key, text in (("name", "Ayesha Khan"), ("notes", "Line one\nLine two"), ("country", "Japan"), ("code", "42")):
            self.assertEqual(self.seen(out["path"], key), text)
        self.assertTrue(self.ink(out["path"], "agree"))
        off = self.filled({"agree": False}, form=out["path"])
        self.assertFalse(self.ink(off["path"], "agree"))

    def test_fill_draws_other_scripts_whole_and_inside_the_box(self):
        for key in ("name", "auto", "notes"):
            for text in ("\u0633\u0627\u0631\u0645 \u062e\u0627\u0646", "\u673a\u5bc6", "Zo\u00eb \u0141ukasz"):
                with self.subTest(key=key, text=text):
                    path = self.filled({key: text})["path"]
                    self.assertEqual(self.stored(path)[key], text)
                    rows = self.ink(path, key)
                    self.assertGreater(len(rows) / 2, 5)
                    self.assertGreater(rows[0], 0)
                    self.assertLess(rows[-1], 15.5)
                    with fitz.open(path) as doc:
                        field = next(w for w in doc[0].widgets() if w.field_name == key)
                        self.assertEqual(field.field_flags, fitz.PDF_TX_FIELD_IS_MULTILINE if key == "notes" else 0)

    def test_fill_does_not_cut_other_scripts_in_a_low_box(self):
        for height in (12, 14, 17, 40):
            path = os.path.join(self.tmp, f"low{height}.pdf")
            with fitz.open() as doc:
                field = fitz.Widget()
                field.field_type, field.field_name, field.text_fontsize = fitz.PDF_WIDGET_TYPE_TEXT, "name", 12
                field.rect = fitz.Rect(50, 100, 250, 100 + height)
                doc.new_page().add_widget(field)
                doc.save(path)
            for text in ("\u0639\u0627\u0626\u0634\u06c1 \u062e\u0627\u0646", "\u673a\u5bc6", "\u0141ukasz gy"):
                with self.subTest(height=height, text=text), fitz.open(self.filled({"name": text}, path)["path"]) as doc:
                    pix = doc[0].get_pixmap(dpi=288, clip=(50, 100, 250, 100 + height), colorspace=fitz.csGRAY)
                    rows = [y / 4 for y in range(pix.height) if min(pix.samples[y * pix.stride:(y + 1) * pix.stride]) < 200]
                    # text that reaches the edge of the drawing area, 1 point inside the box, has been cut
                    self.assertGreater(rows[0], 1)
                    self.assertLess(rows[-1], height - 1.25)
                    self.assertLess(abs(rows[0] + rows[-1] - height), 5)

    def test_fill_list_shows_which_items_are_chosen(self):
        for choice in ("M", "XXL"):        # the second one is further down than the box can show
            with self.subTest(choice=choice):
                path = self.filled({"size": choice})["path"]
                self.assertEqual(self.stored(path)["size"], choice)
                self.assertIn(choice, self.seen(path, "size").split())
                with fitz.open(path) as doc:
                    word = next(w for w in doc[0].get_text("words") if w[4] == choice)
                    pix = doc[0].get_pixmap(dpi=72, clip=fitz.Rect(250, word[1] + 4, 260, word[3] - 4))
                    self.assertLess(pix.pixel(2, 2)[0], 230)

    def test_fill_list_marks_choices_in_other_scripts(self):
        path = os.path.join(self.tmp, "cities.pdf")
        cities = ["\u0644\u0627\u06c1\u0648\u0631", "\u0141\u00f3d\u017a", "\u06a9\u0631\u0627\u0686\u06cc", "Paris", "\u0645\u0644\u062a\u0627\u0646"]
        with fitz.open() as doc:
            field = fitz.Widget()
            field.field_type, field.field_name, field.rect = fitz.PDF_WIDGET_TYPE_LISTBOX, "size", fitz.Rect(self.BOXES["size"])
            field.choice_values, field.text_fontsize = cities, 12
            doc.new_page().add_widget(field)
            doc.save(path)
        for city in cities:
            with self.subTest(city=city), fitz.open(self.filled({"size": city}, path)["path"]) as doc:
                pix = doc[0].get_pixmap(dpi=72, clip=(280, 261, 281, 299))
                marked = [y for y in range(pix.height) if pix.pixel(0, y)[0] < 230]
                self.assertGreater(len(marked), 8)
                area = (150, 261 + marked[0], 298, 262 + marked[-1])
                self.assertLess(min(doc[0].get_pixmap(dpi=144, clip=area, colorspace=fitz.csGRAY).samples), 80)
                field = next(doc[0].widgets())
                self.assertEqual((field.choice_values, field.field_value, field.text_fontsize), (cities, city, 12))

    def test_fill_picks_one_radio_button(self):
        form = self.radio_form()
        for choice, on, off in (("basic", 0, 1), ("pro", 1, 0)):
            with self.subTest(choice=choice):
                path = self.filled({"plan": choice}, form)["path"]
                with fitz.open(path) as doc:
                    buttons = list(doc[0].widgets())
                    states = [doc.xref_get_key(w.xref, "AS")[1] for w in buttons]
                    self.assertEqual((states[on], states[off]), (f"/{choice}", "/Off"))
                    parent = int(doc.xref_get_key(buttons[0].xref, "Parent")[1].split()[0])
                    self.assertEqual(doc.xref_get_key(parent, "V"), ("name", f"/{choice}"))
        self.assertIn("basic, pro", self.fill({"plan": "gold"}, form)["error"]["message"])

    def test_fill_buttons_with_spaces_and_checkboxes_that_share_a_name(self):
        for flags in (49152, 0):
            form = self.radio_form(("not sure", "yes"), flags)
            with self.subTest(flags=flags):
                path = self.filled({"plan": "not sure"}, form)["path"]
                with fitz.open(path) as doc:
                    self.assertLess(min(doc[0].get_pixmap(clip=(50, 227, 65, 242)).samples), 100)
                    self.assertEqual(min(doc[0].get_pixmap(clip=(50, 267, 65, 282)).samples), 255)
                self.assertEqual(self.filled({"plan": "not sure"}, path)["props"]["filled"], 1)
                self.assertIn("not sure, yes", self.fill({"plan": True}, form)["error"]["message"])

    def test_fill_ticks_a_box_that_came_without_a_drawn_tick(self):
        path = self.form()
        with fitz.open(path) as doc:
            box = next(w for w in doc[0].widgets() if w.field_name == "agree")
            doc.xref_set_key(box.xref, "AP", "null")
            doc.saveIncr()
        self.assertTrue(self.ink(self.filled({"agree": True}, path)["path"], "agree"))

    def test_fill_every_copy_of_a_repeated_field(self):
        path = os.path.join(self.tmp, "twice.pdf")
        with fitz.open() as doc:
            page = doc.new_page()
            parent, kids = doc.get_new_xref(), [doc.get_new_xref(), doc.get_new_xref()]
            for kid, y in zip(kids, (700, 600)):
                doc.update_object(kid, f"<</Type/Annot/Subtype/Widget/Rect[50 {y} 300 {y + 20}]/F 4/Parent {parent} 0 R>>")
            refs = " ".join(f"{kid} 0 R" for kid in kids)
            doc.update_object(parent, f"<</FT/Tx/T(name)/DA(/Helv 12 Tf 0 g)/Kids[{refs}]>>")
            doc.xref_set_key(page.xref, "Annots", f"[{refs}]")
            doc.xref_set_key(doc.pdf_catalog(), "AcroForm", f"<</Fields[{parent} 0 R]/DA(/Helv 12 Tf 0 g)>>")
            doc.save(path)
        for text in ("Ali", "\u0633\u0627\u0631\u0645"):
            with fitz.open(self.filled({"name": text}, path)["path"]) as doc:
                self.assertEqual([w.field_value for w in doc[0].widgets()], [text, text])
                for top in (122, 222):
                    self.assertLess(min(doc[0].get_pixmap(clip=(52, top + 2, 298, top + 18)).samples), 128)

    def test_inherited_choices_keep_label_value_and_index_together(self):
        path = os.path.join(self.tmp, "parent.pdf")
        for flags in (0, fitz.PDF_CH_FIELD_IS_COMBO, fitz.PDF_CH_FIELD_IS_COMBO | fitz.PDF_CH_FIELD_IS_EDIT):
            with fitz.open() as doc:
                page = doc.new_page()
                parent, kid = doc.get_new_xref(), doc.get_new_xref()
                doc.update_object(parent, f"<</FT/Ch/T(country)/Ff {flags}/V(PK)/I[0]/Opt[[(PK)(Pakistan)][(JP)(Japan)]]"
                                          f"/DA(/Helv 12 Tf 0 g)/Kids[{kid} 0 R]>>")
                doc.update_object(kid, f"<</Type/Annot/Subtype/Widget/Rect[50 600 300 640]/F 4/Parent {parent} 0 R>>")
                doc.xref_set_key(page.xref, "Annots", f"[{kid} 0 R]")
                doc.xref_set_key(doc.pdf_catalog(), "AcroForm", f"<</Fields[{parent} 0 R]>>")
                doc.save(path)
            cases = [("Japan", "JP", "[1]"), ("JP", "JP", "[1]"), ("", "null", "null")]
            if flags & fitz.PDF_CH_FIELD_IS_EDIT:
                cases.append(("Other", "Other", "null"))
            for answer, stored, index in cases:
                with self.subTest(flags=flags, answer=answer), fitz.open(self.filled({"country": answer}, path)["path"]) as doc:
                    page = doc[0]
                    widget = next(page.widgets())
                    owner = int(doc.xref_get_key(widget.xref, "Parent")[1].split()[0])
                    self.assertEqual(doc.xref_get_key(owner, "V")[1], stored)
                    self.assertEqual(doc.xref_get_key(owner, "I")[1], index)
                    self.assertEqual(doc.xref_get_key(widget.xref, "Opt")[0], "null")
                    if stored == "JP":
                        self.assertIn("Japan", page.get_text())

    def test_conflicting_boolean_and_numeric_answers(self):
        for data in ('{"agree": 1, "agree": true}', '{"code": false, "code": 0}', '{"size": [true], "size": [1]}'):
            with self.subTest(data=data):
                self.assertIn("more than one answer", self.fill(data)["error"]["message"])

    def test_fill_lists_with_labels_and_several_choices(self):
        path = os.path.join(self.tmp, "labels.pdf")
        with fitz.open() as doc:
            page = doc.new_page()
            for key, kind in (("country", fitz.PDF_WIDGET_TYPE_COMBOBOX), ("size", fitz.PDF_WIDGET_TYPE_LISTBOX)):
                field = fitz.Widget()
                field.field_type, field.field_name, field.rect = kind, key, fitz.Rect(self.BOXES[key])
                field.choice_values = [("PK", "Pakistan"), ("JP", "Japan"), ("PE", "Peru")]
                field.text_fontsize, field.field_value = 11, "PK"
                field.field_flags = fitz.PDF_CH_FIELD_IS_MULTI_SELECT if key == "size" else 0
                page.add_widget(field)
            doc.save(path)
        for country in ("Japan", "JP"):
            out = self.filled({"country": country, "size": ["Peru", "Pakistan"]}, path)["path"]
            self.assertEqual(self.seen(out, "country"), "Japan")
            with fitz.open(out) as doc:
                combo, several = doc[0].widgets()
                self.assertEqual(doc.xref_get_key(combo.xref, "V")[1], "JP")
                self.assertEqual(doc.xref_get_key(several.xref, "V")[1].replace(" ", ""), "[(PK)(PE)]")
                self.assertEqual(doc.xref_get_key(several.xref, "I")[1], "[0 2]")
                self.assertEqual([tuple(c) for c in several.choice_values], [("PK", "Pakistan"), ("JP", "Japan"), ("PE", "Peru")])
        self.assertIn("one choice", self.fill({"country": ["PK", "JP"]}, path)["error"]["message"])

    def test_fill_refuses_hybrid_forms_without_discarding_other_answers(self):
        path = self.form()
        with fitz.open(path) as doc:
            xml = doc.get_new_xref()
            doc.update_object(xml, "<<>>")
            doc.update_stream(xml, b"<data><other>not an AcroForm field</other></data>")
            doc.xref_set_key(doc.pdf_catalog(), "AcroForm/XFA", f"[(datasets) {xml} 0 R]")
            doc.saveIncr()
        self.assertIn("XFA", self.fill({"name": "Ali"}, path)["error"]["message"])
        with fitz.open(path) as doc:
            self.assertIn(b"not an AcroForm field", doc.xref_stream(xml))

    def test_fill_checks_every_copy_before_updating(self):
        for key, value, reason in (("Ff", "1", "read-only"), ("MaxLen", "2", "characters")):
            with self.subTest(key=key):
                path = self.form(f"{key}.pdf")
                with fitz.open(path) as doc:
                    fields = list(doc[0].widgets())
                    doc.xref_set_key(fields[1].xref, "T", "(name)")
                    doc.xref_set_key(fields[1].xref, key, value)
                    doc.saveIncr()
                self.assertIn(reason, self.fill({"name": "Jane"}, path)["error"]["message"])

    def test_fill_checks_the_field_tree_and_document_permissions(self):
        for location in ("parent", "hidden", "document", "empty"):
            with self.subTest(location=location):
                path = self.form(location + ".pdf")
                with fitz.open(path) as doc:
                    catalog = doc.pdf_catalog()
                    field, widget, signature = (doc.get_new_xref() for _ in range(3))
                    doc.update_object(signature, "<</Type/Sig/Contents<00>/ByteRange[0 1 2 3]>>")
                    doc.update_object(widget, f"<</Type/Annot/Subtype/Widget/Parent {field} 0 R/Rect[30 30 80 80]>>")
                    doc.update_object(field, "<</FT/Sig/T(approval)>>")
                    if location == "document":
                        doc.xref_set_key(catalog, "Perms", f"<</DocMDP {signature} 0 R>>")
                    else:
                        fields = doc.xref_get_key(catalog, "AcroForm/Fields")[1]
                        doc.xref_set_key(catalog, "AcroForm/Fields", fields[:-1] + f" {field} 0 R]")
                        if location != "empty":
                            doc.xref_set_key(field, "V", f"{signature} 0 R")
                        if location == "parent":
                            doc.xref_set_key(field, "Kids", f"[{widget} 0 R]")
                            page = doc[0].xref
                            refs = doc.xref_get_key(page, "Annots")[1]
                            doc.xref_set_key(page, "Annots", refs[:-1] + f" {widget} 0 R]")
                    doc.saveIncr()
                if location == "empty":
                    self.assertEqual(self.stored(self.filled({"name": "Jane"}, path)["path"])["name"], "Jane")
                else:
                    self.assertIn("signed", self.fill({"name": "Jane"}, path)["error"]["message"])

    def test_fill_skips_missing_values_and_rejects_conflicting_answers(self):
        form = {"textfield": [{"name": "name", "value": "Jane"}, {"name": "auto"}]}
        result = self.filled({"forms": [form]})
        self.assertEqual(result["props"]["filled"], 1)
        self.assertEqual(self.stored(result["path"])["name"], "Jane")
        form["textfield"].append({"name": "name", "value": "John"})
        self.assertIn("more than one", self.fill({"forms": [form]})["error"]["message"])
        self.assertIn("more than one", self.fill('{"name":"Jane","name":"John"}')["error"]["message"])

    def test_fill_shrinks_long_latin_answers_without_changing_the_field_style(self):
        text = "Long but readable name with forty letters here"
        out = self.filled({"name": text})["path"]
        self.assertEqual(self.seen(out, "name"), text)
        with fitz.open(out) as doc:
            self.assertEqual(next(doc[0].widgets()).text_fontsize, 12)
        self.assertIn("fit", self.fill({"name": "W" * 200})["error"]["message"])

    def one_field(self, box, turn=0, page_turn=0, value="", **options):
        """A form with one text field, whose text can be turned the way it is on a landscape page."""
        path = os.path.join(tempfile.mkdtemp(dir=self.tmp), "one.pdf")
        with fitz.open() as doc:
            field = fitz.Widget()
            field.field_type, field.field_name, field.field_value = fitz.PDF_WIDGET_TYPE_TEXT, "name", value
            field.rect, field.text_fontsize = fitz.Rect(box), 12
            for option, setting in options.items():
                setattr(field, option, setting)
            page = doc.new_page()
            page.add_widget(field)
            doc.xref_set_key(next(page.widgets()).xref, "MK", f"<</R {turn}>>")
            page.set_rotation(page_turn)
            doc.save(path)
        return path

    def picture(self, path, box, turn=0):
        """The inside of a box, turned back so that its text runs from left to right."""
        with fitz.open(path) as doc:
            doc[0].set_rotation(0)
            pix = doc[0].get_pixmap(dpi=144, clip=fitz.Rect(box), colorspace=fitz.csGRAY)
        return Image.frombytes("L", (pix.width, pix.height), pix.samples).rotate(-turn, expand=True)

    def test_fill_keeps_every_letter_inside_narrow_single_line_fields(self):
        box = (50, 50, 130, 72)
        for size in (12, 0):
            form = self.one_field(box, text_fontsize=size)
            for value in ("café" * 8, "Łódź" * 4, "محمد" * 5):
                with self.subTest(value=value, size=size):
                    path = self.filled({"name": value}, form)["path"]
                    with fitz.open(path) as doc:
                        page = doc[0]
                        field = next(page.widgets())
                        self.assertEqual((field.field_value, field.text_fontsize), (value, size))
                        # Arabic text may be shaped and reordered in the appearance.
                        self.assertEqual(len(page.get_text(clip=field.rect).strip()), len(value))
            for value in ("café" * 30, "محمد" * 30):
                with self.subTest(value=value, size=size):
                    self.assertIn("cannot fit", self.fill({"name": value}, form)["error"]["message"])

    def test_fill_checks_the_inner_clip_for_fallback_fonts(self):
        value = "Łódź" * 4
        for size in (12, 0):
            with self.subTest(size=size):
                small = self.one_field((50, 50, 90, 80), text_fontsize=size)
                self.assertIn("cannot fit", self.fill({"name": value}, small)["error"]["message"])
                larger = self.one_field((50, 50, 91, 80), text_fontsize=size)
                path = self.filled({"name": value}, larger)["path"]
                with fitz.open(path) as doc:
                    page = doc[0]
                    field = next(page.widgets())
                    self.assertEqual(page.get_text(clip=field.rect).strip(), value)
                    self.assertEqual(field.text_fontsize, size)

    def test_fill_draws_the_same_text_in_sideways_fields(self):
        upright, sideways = (50, 100, 250, 122), (50, 100, 72, 300)
        for text in ("\u0633\u0627\u0631\u0645 \u062e\u0627\u0646", "\u673a\u5bc6", "\u0141ukasz", "Mohammad Sarim Khan"):
            expected = self.picture(self.filled({"name": text}, self.one_field(upright))["path"], upright)
            rows = expected.point(lambda v: 255 * (v < 128)).getbbox()
            self.assertIsNotNone(rows)
            for turn, page_turn in ((90, 0), (270, 0), (180, 0), (90, 90), (0, 90)):
                with self.subTest(text=text, turn=turn, page_turn=page_turn):
                    box = sideways if turn % 180 else upright
                    out = self.filled({"name": text}, self.one_field(box, turn, page_turn))["path"]
                    drawn = self.picture(out, box, turn).point(lambda v: 255 * (v < 128)).getbbox()
                    self.assertIsNotNone(drawn, "nothing shows on the page")
                    for a, b in zip(drawn, rows):
                        self.assertLessEqual(abs(a - b), 3)

    def test_fill_marks_the_choice_in_a_sideways_list(self):
        pictures = []
        for turn, box in ((0, (50, 100, 150, 140)), (90, (50, 100, 90, 200))):
            form = self.one_field(box, turn, field_type=fitz.PDF_WIDGET_TYPE_LISTBOX, choice_values=["S", "M", "L", "XL", "XXL"])
            pictures.append(self.picture(self.filled({"name": "XXL"}, form)["path"], box, turn))
        for picture in pictures:        # the choice is marked in blue, which is a light grey here
            marked = picture.crop((120, 0, 190, picture.height)).point(lambda v: 255 * (128 < v < 230)).getbbox()
            self.assertIsNotNone(marked)
            self.assertGreater(marked[2] - marked[0], 60)
        self.assertLess(sum(a != b for a, b in zip(*(p.tobytes() for p in pictures))) / len(pictures[0].tobytes()), 0.05)

    def test_fill_shows_long_answers_whole_in_a_field_with_several_lines(self):
        for size in (12, 0):
            for turn, box in ((0, (50, 100, 250, 160)), (90, (50, 100, 110, 300))):
                form = self.one_field(box, turn, field_flags=fitz.PDF_TX_FIELD_IS_MULTILINE, text_fontsize=size)
                for text in (" ".join(f"word{n}" for n in range(45)), "one\ntwo\nthree\nfour\nfive\nsix", "W" * 25,
                             "\u0645\u062d\u0645\u062f \u0635\u0627\u0631\u0645 " * 15, "\u673a\u5bc6" * 12, "\u0141\u00f3d\u017a " * 40):
                    with self.subTest(size=size, turn=turn, text=text[:8]):
                        out = self.filled({"name": text}, form)["path"]
                        with fitz.open(out) as doc:
                            field = next(doc[0].widgets())
                            self.assertEqual((field.field_value, field.text_fontsize), (text, size))
                        image = self.picture(out, box, turn).point(lambda v: 255 * (v < 200))
                        left, top, right, bottom = image.getbbox()
                        # text that reaches the edge of the drawing area, 1 point inside the box, has been cut
                        self.assertGreater(min(left, top), 2)
                        self.assertLess(right, image.width - 2)
                        self.assertLess(bottom, image.height - 2)

    def test_fill_refuses_answers_that_cannot_be_shown_whole(self):
        several = self.one_field((50, 100, 250, 160), field_flags=fitz.PDF_TX_FIELD_IS_MULTILINE)
        for form, text in ((several, "word " * 900), (several, "W" * 200), (several, "\u0645\u062d\u0645\u062f " * 900),
                           (several, "\u673a\u5bc6" * 60), (several, "a\n" * 60), (self.one_field((50, 100, 250, 120)), "\u673a\u5bc6" * 60)):
            with self.subTest(text=text[:8]):
                self.assertIn("cannot fit", self.fill({"name": text}, form)["error"]["message"])

    def test_fill_keeps_an_answer_with_room_at_its_own_size(self):
        box = (50, 100, 250, 160)
        out = self.filled({"name": "one\ntwo\nthree"}, self.one_field(box, field_flags=fitz.PDF_TX_FIELD_IS_MULTILINE))["path"]
        with fitz.open(out) as doc:
            look = int(doc.xref_get_key(next(doc[0].widgets()).xref, "AP/N")[1].split()[0])
            self.assertIn(b" 12 Tf", doc.xref_stream(look))

    def test_fill_never_writes_a_password_into_the_file(self):
        box, secret = (50, 100, 250, 120), 1 << 13
        message = self.fill({"name": "hunter2"}, self.one_field(box, field_flags=secret))["error"]["message"]
        self.assertIn("password", message)
        self.assertNotIn("hunter2", message)
        # an exported form carries its empty password field along
        self.assertEqual(self.filled({"name": ""}, self.one_field(box, field_flags=secret))["props"]["filled"], 0)

    def totals_form(self, formulas, flags=0, stream=False):
        path = os.path.join(tempfile.mkdtemp(dir=self.tmp), "totals.pdf")
        with fitz.open() as doc:
            page = doc.new_page()
            for n, (name, value) in enumerate({"price.a": "60", "price.b": "40", "note": "", **dict.fromkeys(formulas, "100")}.items()):
                field = fitz.Widget()
                field.field_type, field.field_name, field.field_value = fitz.PDF_WIDGET_TYPE_TEXT, name, value
                field.rect, field.script_calc = fitz.Rect(50, 50 + 30 * n, 250, 70 + 30 * n), formulas.get(name)
                field.field_flags = flags if name in formulas else 0
                page.add_widget(field)
                if stream and name in formulas:
                    xref = doc.get_new_xref()
                    doc.update_object(xref, "<<>>")
                    doc.update_stream(xref, formulas[name].encode(), new=True)
                    doc.xref_set_key(list(page.widgets())[-1].xref, "AA/C", f"<</S/JavaScript/JS {xref} 0 R>>")
            doc.save(path)
        return path

    SUM = 'AFSimple_Calculate("SUM", new Array ("price.a", "price.b"));'

    def test_fill_does_not_leave_a_total_out_of_date(self):
        for formula in (self.SUM, 'AFSimple_Calculate("SUM", "price.a, price.b");', 'AFSimple_Calculate("SUM", ["price"]);',
                        '/** BVCALC **/event.value=AFMakeNumber(getField("price.a").value)-AFMakeNumber(getField("price.b").value)',
                        "addEverything();", 'event.value = this.getField("price." + "b").value;', "var f = this.getField; event.value = f('price.b').value;"):
            for stream in (False, True):
                with self.subTest(formula=formula, stream=stream):
                    form = self.totals_form({"total": formula}, stream=stream)
                    for answers in ({"price.b": 500}, {"price.b": 500, "total": "100"}):
                        self.assertIn("'total'", self.fill(answers, form)["error"]["message"])
                    stored = self.stored(self.filled({"price.b": 500, "total": 560}, form)["path"])
                    self.assertEqual((stored["price.b"], stored["total"]), ("500", "560"))

    def test_fill_leaves_totals_that_the_answers_do_not_touch(self):
        form = self.totals_form({"total": self.SUM, "other": 'event.value = this.getField("price.a").value * 2;'})
        self.assertEqual(self.stored(self.filled({"note": "hello"}, form)["path"])["total"], "100")
        self.assertEqual(self.filled({"price.b": 40, "total": 100}, form)["props"]["filled"], 2)     # nothing changes
        self.assertEqual(self.stored(self.filled({"price.b": 5, "total": 65}, form)["path"])["other"], "100")

    def test_fill_follows_totals_of_totals(self):
        form = self.totals_form({"grand": 'AFSimple_Calculate("SUM", new Array ("total"));', "total": self.SUM})
        message = self.fill({"price.b": 500, "total": 560}, form)["error"]["message"]
        self.assertIn("'grand'", message)
        self.assertNotIn("'total'", message)
        self.assertIn("'grand', 'total'", self.fill({"price.b": 500}, form)["error"]["message"])

    def test_fill_accepts_a_read_only_total_but_no_other_read_only_field(self):
        form = self.totals_form({"total": self.SUM}, flags=fitz.PDF_FIELD_IS_READ_ONLY)
        out = self.filled({"price.b": 500, "total": 560}, form)["path"]
        self.assertEqual(self.stored(out)["total"], "560")
        with fitz.open(out) as doc:
            total = [w for w in doc[0].widgets() if w.field_name == "total"][0]
            self.assertEqual(total.field_flags & fitz.PDF_FIELD_IS_READ_ONLY, fitz.PDF_FIELD_IS_READ_ONLY)
            self.assertIn("AFSimple_Calculate", total.script_calc)

    def test_fill_can_leave_totals_and_says_which(self):
        out = self.filled({"price.b": 500}, self.totals_form({"total": self.SUM}), {"totals": "leave"})
        self.assertEqual(out["props"]["totals_not_updated"], ["total"])
        self.assertEqual(self.stored(out["path"])["total"], "100")
        self.assertNotIn("totals_not_updated", self.filled({"name": "x"})["props"])

    def test_fill_accepts_an_edited_read_form_result(self):
        fields = {"forms": [{
            "textfield": [{"name": "name", "value": "Ali", "locked": False}, {"name": "locked", "value": "fixed", "locked": True}],
            "checkbox": [{"name": "agree", "value": True}], "listbox": [{"name": "size", "values": ["L"]}]}]}
        stored = self.stored(self.filled(fields)["path"])
        self.assertEqual((stored["name"], stored["size"], stored["locked"]), ("Ali", "L", "fixed"))

    def test_fill_says_what_is_wrong_instead_of_guessing(self):
        for data, words in (({"nmae": "x"}, ("nmae", "name")), ({"country": "Mars"}, ("Mars", "Pakistan, Japan, Peru")),
                            ({"size": "XS"}, ("XS", "S, M")), ({"locked": "new"}, ("locked", "read-only")),
                            ({"code": "ABCDE"}, ("code", "4")), ({"agree": "maybe"}, ("agree", "true or false")),
                            ({"name": ["a"]}, ("name", "text")), ({}, ("no values",)), ("[1]", ("field names",)),
                            ("{", ("JSON",))):
            with self.subTest(data=data):
                message = self.fill(data)["error"]["message"]
                for word in words:
                    self.assertIn(word, message)
        self.assertIn("no form fields", self.fill({"name": "x"}, form=PDF)["error"]["message"])

    def test_fill_does_not_break_a_signed_pdf(self):
        path = self.form("signed.pdf")
        with fitz.open(path) as doc:
            xref = doc.get_new_xref()
            doc.update_object(xref, "<</Type/Annot/Subtype/Widget/FT/Sig/T(sign)/F 4/Rect[50 50 90 90]"
                                    "/V<</Type/Sig/Filter/Adobe.PPKLite/SubFilter/adbe.pkcs7.detached/Contents<00>/ByteRange[0 1 2 3]>>>>")
            kind, annots = doc.xref_get_key(doc[0].xref, "Annots")
            doc.xref_set_key(doc[0].xref, "Annots", annots[:-1] + f" {xref} 0 R]")
            doc.saveIncr()
        self.assertIn("signed", self.fill({"name": "x"}, form=path)["error"]["message"])



class ExtractAttachmentsTests(AdapterTestCase):
    def attached(self, files, notes=()):
        """A two-page PDF with (name, contents) files embedded in the document and (page, name, contents) page notes."""
        path = os.path.join(self.tmp, f"attached-{len(os.listdir(self.tmp))}.pdf")
        with fitz.open() as doc:
            doc.new_page()
            doc.new_page()
            entries = []
            for i, (name, data) in enumerate(files):
                stream = doc.get_new_xref()
                doc.update_object(stream, "<</Type/EmbeddedFile>>")
                doc.update_stream(stream, data, new=True)
                spec = f"<FEFF{name.encode('utf-16-be').hex()}>"   # exactly these characters, controls included
                entries.append(f"({i:03d})<</Type/Filespec/F{spec}/UF{spec}/Desc(file {i})/EF<</F {stream} 0 R>>>>")
            if entries:
                doc.xref_set_key(doc.pdf_catalog(), "Names", f"<</EmbeddedFiles<</Names[{''.join(entries)}]>>>>")
            for page, name, data in notes:
                doc[page - 1].add_file_annot((72, 72), data, name, ufilename=name, desc="note")
            doc.save(path)
        return path

    def extract(self, source, **settings):
        self.out = tempfile.mkdtemp(dir=self.tmp)
        return self.call({"method": "invoke", "params": {
            "capability": "document.extract.attachments@1", "settings": settings,
            "inputs": {"document": {"path": source, "format": "pdf"}}, "output_dir": self.out,
        }})[0]

    def test_extracts_files_with_their_names_contents_and_a_manifest(self):
        receipt, notes, photo = "رسید.csv".encode(), b"Ship on Monday.\n", bytes(range(256)) * 40
        reply = self.extract(self.attached([("رسید.csv", receipt), ("notes.txt", notes)],
                                           [(2, "photo.bin", photo)]))
        archive = reply["result"]["outputs"]["archive"]
        self.assertEqual(archive["props"]["count"], 3)
        with zipfile.ZipFile(archive["path"]) as zf:
            self.assertEqual(zf.namelist(), ["رسید.csv", "notes.txt", "photo.bin", "manifest.json"])
            self.assertEqual([zf.read(n) for n in zf.namelist()[:3]], [receipt, notes, photo])
            manifest = json.loads(zf.read("manifest.json"))
        self.assertEqual([(f["name"], f["bytes"], f["description"], f["page"]) for f in manifest["files"]],
                         [("رسید.csv", len(receipt), "file 0", None), ("notes.txt", len(notes), "file 1", None),
                          ("photo.bin", len(photo), "note", 2)])
        self.assertEqual(manifest["files"][2]["sha256"], hashlib.sha256(photo).hexdigest())

    def test_gives_the_same_archive_every_time(self):
        source = self.attached([("a.txt", b"alpha")], [(1, "b.txt", b"beta")])
        first, second = (self.extract(source)["result"]["outputs"]["archive"]["path"] for _ in range(2))
        with open(first, "rb") as a, open(second, "rb") as b:
            self.assertEqual(a.read(), b.read())

    def test_review_can_request_an_empty_manifest(self):
        record = self.extract(PDF, allow_empty=True)["result"]["outputs"]["archive"]
        self.assertEqual(record["props"]["count"], 0)
        with zipfile.ZipFile(record["path"]) as archive:
            self.assertEqual(archive.namelist(), ["manifest.json"])
            self.assertEqual(json.loads(archive.read("manifest.json")), {"files": []})

    def test_says_when_a_pdf_has_no_embedded_files(self):
        reply = self.extract(PDF)
        self.assertIn("no embedded files", reply["error"]["message"])
        self.assertIn("files attached", reply["error"]["data"]["fix"])

    def test_refuses_names_that_could_leave_the_folder(self):
        for name in ["../up.txt", "/etc/passwd", "C:\\boot.ini", "D:notes.txt", "sub/file.txt", "..", " . ", "bell\a.txt"]:
            with self.subTest(name=name):
                reply = self.extract(self.attached([("ok.txt", b"ok"), (name, b"x")]))
                self.assertIn("outside the folder", reply["error"]["message"])
                self.assertEqual(os.listdir(self.out), [])
        reply = self.extract(self.attached([], [(1, "../note.txt", b"x")]))
        self.assertIn("outside the folder", reply["error"]["message"])

    def test_refuses_names_that_would_overwrite_each_other(self):
        for first, second in [("Data.csv", "data.csv"), ("caf\u00e9.txt", "cafe\u0301.txt"),
                              ("report.pdf", "report.pdf. "), ("manifest.json", "other.txt"), ("a.txt", "MANIFEST.JSON")]:
            with self.subTest(names=(first, second)):
                reply = self.extract(self.attached([(first, b"one")], [(2, second, b"two")]))
                self.assertIn("would overwrite", reply["error"]["message"])
                self.assertEqual(os.listdir(self.out), [])

    def test_refuses_names_windows_would_replace_or_reserve(self):
        for name in ("price?.csv", "price*.csv", 'price".csv', "price<.csv", "price>.csv", "price|.csv",
                     "NUL", "con.txt", "Com1.data.csv", "lpt\u00b2.txt", "aux .pdf", "prn", "price.csv. "):
            with self.subTest(name=name):
                source = self.attached([("price_.csv", b"one"), (name, b"two")])
                reply = self.extract(source)
                self.assertIn("Windows", reply["error"]["message"])
                self.assertEqual(os.listdir(self.out), [])

    def test_keeps_one_copy_of_a_file_attached_twice(self):
        reply = self.extract(self.attached([("logo.svg", b"<svg/>")], [(1, "logo.svg", b"<svg/>")]))
        with zipfile.ZipFile(reply["result"]["outputs"]["archive"]["path"]) as zf:
            self.assertEqual(zf.namelist(), ["logo.svg", "manifest.json"])


class ImagesToPdfTests(AdapterTestCase):
    def picture(self, name, size=(300, 200), turn=None, **options):
        """A blue picture whose upper left corner is red when it is held upright."""
        image = Image.new("RGB", size, (30, 60, 200))
        ImageDraw.Draw(image).rectangle((0, 0, size[0] // 3, size[1] // 3), fill=(230, 20, 20))
        exif = Image.Exif()
        exif[0x010F] = "SecretCamera"
        if turn:
            exif[0x0112] = turn
            image = image.transpose({2: Image.Transpose.FLIP_LEFT_RIGHT, 3: Image.Transpose.ROTATE_180,
                                     4: Image.Transpose.FLIP_TOP_BOTTOM, 5: Image.Transpose.TRANSPOSE,
                                     6: Image.Transpose.ROTATE_90, 7: Image.Transpose.TRANSVERSE,
                                     8: Image.Transpose.ROTATE_270}[turn])
        path = os.path.join(self.tmp, name)
        image.save(path, exif=exif, **options)
        return path

    def convert(self, *paths, **settings):
        return self.call({"method": "invoke", "params": {
            "capability": "image.convert.pdf@1", "settings": {**settings, "extra_images": ",".join(paths[1:])},
            "inputs": {"image": {"path": paths[0]}}, "output_dir": self.tmp}})[0]

    def pdf(self, *paths, **settings):
        result = self.convert(*paths, **settings)["result"]["outputs"]["document"]
        with open(result["path"], "rb") as f:       # Windows can't replace a PDF that is still open
            doc = fitz.open(stream=f.read(), filetype="pdf")
        self.addCleanup(doc.close)
        self.assertEqual(result["props"]["pages"], len(doc))
        return doc

    def assertUpright(self, page, size):
        """The picture is whole and in the middle, with its red corner at the upper left."""
        box = fitz.Rect(page.get_image_info()[0]["bbox"])
        self.assertAlmostEqual(box.width / box.height, size[0] / size[1], delta=0.01)
        self.assertAlmostEqual(box.x0 + box.x1, page.rect.width, delta=0.5)
        self.assertAlmostEqual(box.y0 + box.y1, page.rect.height, delta=0.5)
        pix = page.get_pixmap()
        for x, y, red in ((0.1, 0.1, True), (0.9, 0.1, False), (0.1, 0.9, False), (0.9, 0.9, False)):
            r, _, b = pix.pixel(int(box.x0 + box.width * x), int(box.y0 + box.height * y))
            self.assertEqual(r > b, red, (x, y))

    def test_pictures_become_pages_in_the_order_given(self):
        wide, tall, comma = self.picture("wide.jpg"), self.picture("tall.png", (200, 300)), self.picture("a, b.jpg")
        doc = self.pdf(wide, tall, comma)
        self.assertEqual([(round(p.rect.width), round(p.rect.height)) for p in doc], [(842, 595), (595, 842), (842, 595)])
        for page, size in zip(doc, ((300, 200), (200, 300), (300, 200))):
            self.assertUpright(page, size)

    def test_photos_taken_sideways_or_mirrored_stand_upright(self):
        for size in ((300, 200), (200, 300)):
            doc = self.pdf(*(self.picture(f"{turn}.jpg", size, turn) for turn in range(2, 9)))
            for turn, page in enumerate(doc, 2):
                with self.subTest(size=size, turn=turn):
                    self.assertEqual(page.rect.width > page.rect.height, size[0] > size[1])
                    self.assertUpright(page, size)

    def test_a_photo_keeps_its_pixels_and_loses_its_camera_notes(self):
        icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        for options in ({}, {"progressive": True}, {"icc_profile": icc}, {"restart_marker_blocks": 2}):
            with self.subTest(options=list(options)):
                photo = self.picture("photo.jpg", turn=6, comment="SecretPlace", **options)
                with open(photo, "r+b") as f:           # phones add a second picture, with its own notes
                    f.write(f.read() * 2)
                doc = self.pdf(photo)
                xref = doc[0].get_images()[0][0]
                stored = doc.xref_stream_raw(xref)
                self.assertNotIn(b"Secret", stored)
                space = doc.xref_object(int(doc.xref_get_key(xref, "ColorSpace")[1].split()[0]))
                profile = doc.xref_stream(int(re.search(r"ICCBased (\d+)", space)[1]))
                self.assertEqual(profile == icc, "icc_profile" in options)
                with Image.open(photo) as before, Image.open(io.BytesIO(stored)) as after:
                    self.assertEqual(before.tobytes(), after.tobytes())
                self.assertUpright(doc[0], (300, 200))

    def test_a_preview_inside_the_photo_is_left_out(self):
        photo = self.picture("photo.jpg")
        with open(photo, "rb") as f:
            data = f.read()
        self.assertEqual(data[2:11], b"\xff\xe0\x00\x10JFIF\0")
        preview = b"Secret" * 2                     # 2 x 2 pixels of 3 bytes
        inside = data[:4] + (16 + len(preview)).to_bytes(2, "big") + data[6:18] + b"\x02\x02" + preview + data[20:]
        extension = b"JFXX\0\x13\x02\x02" + preview
        after = data[:20] + b"\xff\xe0" + (2 + len(extension)).to_bytes(2, "big") + extension + data[20:]
        for name, changed in (("inside", inside), ("after", after)):
            with self.subTest(name=name):
                with open(photo, "wb") as f:
                    f.write(changed)
                doc = self.pdf(photo)
                stored = doc.xref_stream_raw(doc[0].get_images()[0][0])
                self.assertNotIn(b"Secret", stored)
                with Image.open(photo) as before, Image.open(io.BytesIO(stored)) as kept:
                    self.assertEqual(before.tobytes(), kept.tobytes())

    def test_every_page_of_a_scanned_tiff_is_kept(self):
        path = os.path.join(self.tmp, "scan.tiff")
        Image.new("1", (200, 300), 1).save(path, save_all=True, append_images=[Image.new("L", (300, 200), 90)])
        doc = self.pdf(path)
        self.assertEqual([p.get_pixmap().pixel(300, 300)[0] for p in doc], [255, 90])

    def test_transparency_is_white_and_deep_or_print_colours_are_right(self):
        cases = {"clear.png": (Image.new("RGBA", (50, 50), (200, 0, 0, 0)), (255, 255, 255)),
                 "deep.png": (Image.new("I;16", (50, 50), 128 * 257), (128, 128, 128)),
                 "whole.tiff": (Image.new("I", (50, 50), 128 * 257), (128, 128, 128)),
                 "decimal.tiff": (Image.new("F", (50, 50), 0.5), (128, 128, 128)),
                 "print.tiff": (Image.new("CMYK", (50, 50), (0, 255, 255, 0)), (255, 0, 0)),
                 "print.jpg": (Image.new("CMYK", (50, 50), (0, 255, 255, 0)), (255, 0, 0)),
                 "indexed.gif": (Image.new("RGB", (50, 50), (0, 0, 255)).convert("P"), (0, 0, 255))}
        for name, (image, expected) in cases.items():
            with self.subTest(name=name):
                path = os.path.join(self.tmp, name)
                image.save(path)
                seen = self.pdf(path)[0].get_pixmap().pixel(297, 421)
                for a, b in zip(seen, expected):
                    self.assertAlmostEqual(a, b, delta=3)

    def test_paper_orientation_and_margin(self):
        photo = self.picture("photo.jpg")
        for settings, page, box in (
                ({"paper": "us-letter", "margin_mm": 0, "orientation": "portrait"}, (612, 792), (612, 408)),
                ({"paper": "a5", "margin_mm": 25.4, "orientation": "landscape"}, (595, 420), (414, 276)),
                ({"paper": "picture", "margin_mm": 0}, (842, 561.3), (842, 561.3)),
                ({"paper": "picture", "margin_mm": 25.4}, (986, 705.3), (842, 561.3))):
            with self.subTest(settings=settings):
                shown = self.pdf(photo, **settings)[0]
                found = fitz.Rect(shown.get_image_info()[0]["bbox"])
                for a, b in zip((*shown.rect.br, found.width, found.height), (*page, *box)):
                    self.assertAlmostEqual(a, b, delta=1)
        for bad in ({"paper": "a9"}, {"orientation": "up"}, {"margin_mm": 51}, {"margin_mm": float("nan")}):
            self.assertIn("error", self.convert(photo, **bad))

    def test_a_picture_that_cannot_be_used_is_named_and_no_pdf_is_made(self):
        good = self.picture("good.jpg")
        broken = self.picture("broken.jpg", (900, 900))
        with open(broken, "r+b") as f:
            f.truncate(os.path.getsize(broken) // 2)
        moving = os.path.join(self.tmp, "moving.gif")
        Image.new("L", (9, 9)).save(moving, save_all=True, append_images=[Image.new("L", (9, 9), 255)])
        notes = os.path.join(self.tmp, "notes.png")
        with open(notes, "w") as f:
            f.write("words")
        for bad in (broken, moving, notes, os.path.join(self.tmp, "missing.jpg")):
            with self.subTest(bad=os.path.basename(bad)):
                self.assertIn(os.path.basename(bad), self.convert(good, bad)["error"]["message"])
                self.assertFalse(os.path.exists(os.path.join(self.tmp, "pictures.pdf")))


class BlankPageTests(AdapterTestCase):
    def cleaned(self, *draw, **settings):
        """A PDF with one page per function, and the text and the list of what is left."""
        path = os.path.join(self.tmp, "scan.pdf")
        with fitz.open() as doc:
            for number, paint in enumerate(draw, 1):
                page = doc.new_page()
                if paint:
                    paint(page)
            doc.set_toc([[1, f"Page {n}", n] for n in range(1, len(draw) + 1)])
            doc.save(path)
        reply = self.call({"method": "invoke", "params": {
            "capability": "document.pdf.remove-blank-pages@1", "settings": settings,
            "inputs": {"document": {"path": path}}, "output_dir": tempfile.mkdtemp(dir=self.tmp)}})[0]
        if "error" in reply:
            return reply["error"]["message"]
        out = reply["result"]["outputs"]["document"]
        with fitz.open(out["path"]) as doc:
            self.assertEqual(len(doc), out["props"]["pages"])
            self.toc = doc.get_toc()
        return out["props"]["removed_pages"]

    @staticmethod
    def text(words="Chapter one", size=12, color=(0, 0, 0)):
        return lambda page: page.insert_text((200, 400), words, fontsize=size, color=color)

    @staticmethod
    def scan(paper=235, specks=0, ghost=0, shadow=False):
        """An empty sheet as a scanner sees it."""
        def paint(page):
            import random
            chance = random.Random(3)
            image = Image.new("L", (1240, 1754), paper)
            draw = ImageDraw.Draw(image)
            if ghost:
                for y in range(200, 1500, 40):
                    for x in range(150, 1050, 24):
                        draw.rectangle((x, y, x + 14, y + 18), fill=paper - ghost)
            if shadow:
                draw.rectangle((0, 0, 24, 1754), fill=30)
            for _ in range(specks):
                x, y = chance.randrange(1238), chance.randrange(1752)
                draw.rectangle((x, y, x + 1, y + 1), fill=40)
            data = io.BytesIO()
            image.save(data, "PNG")
            page.insert_image(page.rect, stream=data.getvalue())
        return paint

    def test_link_only_page_survives_blank_removal(self):
        def link(page):
            page.insert_link({"kind": fitz.LINK_URI, "from": fitz.Rect(40, 40, 160, 80),
                              "uri": "https://example.org/"})

        for tolerance in (0, 0.002):
            self.assertEqual(self.cleaned(self.text(), link, None, tolerance=tolerance), [3])

    def test_named_print_action_keeps_its_page_even_without_a_resolved_link(self):
        def print_link(page):
            doc = page.parent
            link = doc.get_new_xref()
            doc.update_object(link, "<< /Type /Annot /Subtype /Link /Rect [10 10 50 30] /A << /S /Named /N /Print >> >>")
            doc.xref_set_key(page.xref, "Annots", f"[{link} 0 R]")

        for tolerance in (0, 0.002):
            self.assertEqual(self.cleaned(self.text(), print_link, None, tolerance=tolerance), [3])

    def test_empty_pages_go_and_written_ones_stay(self):
        self.assertEqual(self.cleaned(self.text(), None, self.text("7", 9), None), [2, 4])
        self.assertEqual([title for _, title, page in self.toc if page > 0], ["Page 1", "Page 3"])
        self.assertEqual(self.cleaned(self.text(), self.text("Two")), [])

    def test_scanned_paper_that_is_not_clean_is_still_empty(self):
        sheets = {"gray": self.scan(200), "specks": self.scan(specks=40), "other side": self.scan(ghost=28),
                  "shadow": self.scan(shadow=True)}
        for name, sheet in sheets.items():
            with self.subTest(sheet=name):
                self.assertEqual(self.cleaned(self.text(), sheet), [2])

    def test_faint_dark_and_thin_content_stays(self):
        pages = {"line": lambda page: page.draw_line((100, 300), (400, 300), width=0.5),
                 "gray words": self.text("a short remark in gray", 11, (0.5, 0.5, 0.5)),
                 "white on yellow paper": lambda page: (page.draw_rect(page.rect, fill=(0.9, 0.85, 0.6)),
                                                        self.text("signed on Monday")(page)),
                 "black": lambda page: page.draw_rect(page.rect, fill=(0, 0, 0)),
                 "note": lambda page: page.add_text_annot((300, 300), "check this")}
        for name, paint in pages.items():
            with self.subTest(page=name):
                self.assertEqual(self.cleaned(self.text(), paint, None), [3])

    def test_no_tolerance_keeps_every_mark(self):
        def at(place, words, color=(0, 0, 0)):
            return lambda page: page.insert_text(place, words, fontsize=11, color=color)
        pages = {"footer": at((75, 833), "Page 2 of 9"), "pale words": at((40, 400), "a pale remark", (0.9, 0.9, 0.9)),
                 "yellow words": at((40, 400), "a yellow remark", (1, 1, 0.8)), "corner": at((580, 10), "x"),
                 "hairline": lambda page: page.draw_line((2, 2), (2, 60), width=0.1, color=(0.8, 0.8, 0.8)),
                 "speck": self.scan(paper=255, specks=1), "black": lambda page: page.draw_rect(page.rect, fill=(0, 0, 0))}
        for name, paint in pages.items():
            with self.subTest(page=name):
                self.assertEqual(self.cleaned(self.text(), paint, None, tolerance=0), [3])
        self.assertEqual(self.cleaned(self.text(), None, self.scan(255), self.scan(200), tolerance=0), [2, 3, 4])

    def test_light_text_on_gray_paper_survives_blank_removal(self):
        def gray(page):
            page.draw_rect(page.rect, color=None, fill=(0.55, 0.55, 0.55))

        def title(page):
            gray(page)
            self.text("Section two", 30, (1, 1, 1))(page)

        self.assertEqual(self.cleaned(self.text(), gray, title, None), [2, 4])

    def test_colour_only_marks_on_a_scan_keep_the_sheet(self):
        def chart(page):
            image = Image.new("RGB", (600, 800), "white")
            draw = ImageDraw.Draw(image)
            for x, height in enumerate((80, 180, 120)):
                left = 100 + 100 * x
                draw.rectangle((left, 500 - height, left + 60, 500), fill="cyan")
            data = io.BytesIO()
            image.save(data, "PNG")
            page.insert_image(page.rect, stream=data.getvalue())

        self.assertEqual(self.cleaned(self.text(), None, chart, None, None, None, keep_pairs=True), [5, 6])

    def test_tinted_paper_with_faint_show_through_is_still_blank(self):
        def paper(page):
            page.draw_rect(page.rect, color=None, fill=(1, 0.9, 0.65))
            self.text("other side", 20, (0.9, 0.8, 0.55))(page)

        self.assertEqual(self.cleaned(self.text(), paper), [2])

    def test_tolerance_pairs_and_nothing_left(self):
        number = self.text("12", 9)
        self.assertEqual(self.cleaned(self.text("Many words " * 4), number), [])
        self.assertEqual(self.cleaned(self.text("Many words " * 4), number, tolerance=0.05), [2])
        words = self.text()
        self.assertEqual(self.cleaned(words, None, None, None, None, words, None, keep_pairs=True), [3, 4, 7])
        self.assertIn("every page is empty", self.cleaned(None, None))

class CrossStitchTests(AdapterTestCase):
    def stitch(self, image, name="picture.png", **settings):
        path = os.path.join(self.tmp, name)
        image.save(path)
        reply = self.call({"method": "invoke", "params": {"capability": "image.convert.cross-stitch@1", "settings": settings,
                           "inputs": {"image": {"path": path}}, "output_dir": tempfile.mkdtemp(dir=self.tmp)}})[0]
        return reply["result"]["outputs"] if "result" in reply else reply["error"]["message"]

    def flag(self):
        image = Image.new("RGB", (400, 200), "#cc2222")
        image.paste("#2233bb", (200, 0, 400, 200))
        image.paste("#ffffff", (0, 100, 200, 200))
        return image

    def test_every_stitch_is_on_the_chart_and_in_the_list(self):
        out = self.stitch(self.flag(), width_stitches=40, colors=5)
        props = out["document"]["props"]
        self.assertEqual((props["stitches"], props["stitches_total"], props["colors"]), ([40, 20], 800, 3))
        self.assertEqual(props["finished_cm"], [7.3, 3.6])
        with fitz.open(out["document"]["path"]) as doc:
            self.assertEqual(len(doc), 3)
            listed, chart = doc[1].get_text(), doc[2]
            self.assertIn("#2233bb", listed)
            self.assertIn("400", listed)
            signs = [span["text"].replace(" ", "") for block in chart.get_text("dict")["blocks"] for line in block.get("lines", [])
                     for span in line["spans"] if span["size"] > 7 and "Bold" in span["font"]]
            letters = "".join(signs)
            self.assertEqual({sign: letters.count(sign) for sign in "XO+"}, {"X": 400, "O": 200, "+": 200})
            fills = {tuple(round(value * 255) for value in item["fill"]) for item in chart.get_drawings() if item.get("fill")}
            self.assertTrue({(204, 34, 34), (34, 51, 187), (255, 255, 255)} <= fills)
        with Image.open(out["preview"]["path"]) as preview:
            self.assertEqual(preview.size, (out["preview"]["props"]["width"], out["preview"]["props"]["height"]))
        again = self.stitch(self.flag(), width_stitches=40, colors=5)
        with open(out["document"]["path"], "rb") as one, open(again["document"]["path"], "rb") as two:
            self.assertEqual(one.read(), two.read())

    def test_a_wide_chart_goes_over_pages_that_share_stitches(self):
        out = self.stitch(self.flag(), width_stitches=150, colors=3, chart="black-and-white", paper="letter")
        with fitz.open(out["document"]["path"]) as doc:
            self.assertEqual(round(doc[0].rect.width), 612)
            names = [page.get_text().split("\n")[0] for page in doc][2:]
            spans = sorted({tuple(map(int, re.search(r"columns (\d+) to (\d+)", name).groups())) for name in names})
            self.assertEqual((spans[0][0], spans[-1][1]), (1, 150))
            for (_, last), (first, _) in zip(spans, spans[1:]):
                self.assertEqual(last - first + 1, 2)
            colored = [item for item in doc[2].get_drawings() if item.get("fill") and max(item["rect"].width, item["rect"].height) > 7]
            self.assertEqual(colored, [])

    def test_see_through_parts_and_the_background_get_no_stitches(self):
        cutout = Image.new("RGBA", (100, 100), (0, 255, 0, 0))          # green hides where nothing is seen
        cutout.paste((200, 30, 30, 255), (25, 25, 75, 75))
        props = self.stitch(cutout, width_stitches=20)["document"]["props"]
        self.assertEqual((props["stitches_total"], props["colors"]), (100, 1))
        logo = Image.new("RGB", (100, 100), "white")
        logo.paste("#102080", (20, 20, 80, 80))
        logo.paste("white", (40, 40, 60, 60))           # white inside the logo is part of it
        props = self.stitch(logo, width_stitches=20, leave_background=True)["document"]["props"]
        self.assertEqual((props["stitches_total"], props["colors"]), (144, 2))
        self.assertIn("nothing to stitch", self.stitch(Image.new("RGBA", (9, 9))))
        self.assertIn("leave_background", self.stitch(Image.new("RGB", (50, 50), "red"), leave_background=True))
        self.assertIn("stitches high", self.stitch(Image.new("RGB", (10, 900)), width_stitches=50))

    def test_single_stitches_and_colours_that_look_alike(self):
        image = Image.new("RGB", (40, 40), "#3060a0")
        image.putpixel((20, 20), (250, 240, 20))
        image.paste("#fafafa", (0, 30, 40, 40))
        image.paste("#3264a2", (0, 0, 40, 5))           # a shade that nobody can tell apart in thread
        tidy = self.stitch(image, width_stitches=40)["document"]["props"]
        self.assertEqual((tidy["colors"], tidy["tidied"]), (2, 1))
        self.assertEqual(self.stitch(image, width_stitches=40, tidy=False)["document"]["props"]["colors"], 3)

    def test_sixteen_bit_grays_keep_their_shades(self):
        deep = Image.new("I;16", (256, 64))
        deep.putdata([x * 257 for _ in range(64) for x in range(256)])
        plain = Image.new("L", (256, 64))
        plain.putdata([x for _ in range(64) for x in range(256)])
        def pattern(image, name):
            with Image.open(self.stitch(image, name, width_stitches=40, colors=6)["preview"]["path"]) as made:
                return made.tobytes()

        wanted = pattern(plain, "plain.png")
        for name, image in (("deep.png", deep), ("whole.tif", deep.convert("I")),
                            ("decimal.tif", plain.convert("F").point(lambda value: value / 255))):
            with self.subTest(name):
                self.assertEqual(pattern(image, name), wanted)

    def test_grays_without_a_known_brightness_are_refused(self):
        for mode, value in (("I", 70000), ("I", -1), ("F", 200.0), ("F", float("nan"))):
            with self.subTest(mode=mode, value=value):
                self.assertIn("for black", self.stitch(Image.new(mode, (40, 40), value), "odd.tif"))

    def test_an_animation_is_refused_and_a_phone_photo_is_not(self):
        frames = [Image.new("RGB", (40, 40), color) for color in ("red", "blue")]
        for name, save in (("moving.gif", {"save_all": True}), ("phone.jpg", {"format": "MPO", "save_all": True})):
            path = os.path.join(self.tmp, name)
            frames[0].save(path, append_images=frames[1:], **save)
            reply = self.call({"method": "invoke", "params": {"capability": "image.convert.cross-stitch@1", "settings": {},
                               "inputs": {"image": {"path": path}}, "output_dir": tempfile.mkdtemp(dir=self.tmp)}})[0]
            if name == "moving.gif":
                self.assertIn("several frames", reply["error"]["message"])
            else:
                self.assertIn("result", reply)

    def test_the_look_on_the_first_page_keeps_its_shape(self):
        for size in ((200, 200), (400, 100), (100, 300)):
            out = self.stitch(Image.new("RGB", size, "#3060a0"), width_stitches=20)
            with fitz.open(out["document"]["path"]) as doc:
                x0, y0, x1, y1 = doc[0].get_image_info()[0]["bbox"]
                self.assertAlmostEqual((x1 - x0) / (y1 - y0), size[0] / size[1], delta=0.02)
                self.assertTrue(doc[0].rect.contains(fitz.Rect(x0, y0, x1, y1)))

    def test_thread_to_buy(self):
        sys.path.insert(0, os.path.dirname(ADAPTER))
        import cross_stitch
        # A cross on 14 count takes 8.76 mm of doubled thread, and a fifth is lost at the ends.
        self.assertEqual([cross_stitch.skeins(n, 14, 2) for n in (1, 2282, 2284)], [1, 1, 2])
        self.assertEqual(len(set(cross_stitch.SIGNS)), len(cross_stitch.SIGNS))
        self.assertGreaterEqual(len(cross_stitch.SIGNS), 40)


class PrintMarksTests(AdapterTestCase):
    fixture = os.path.join(os.path.dirname(__file__), "fixtures", "print-marks.pdf")
    settings = {"length_mm": 6.35, "gap_mm": 5.85}  # 36 pt per edge with padding

    def mark(self, path, settings=None):
        return self.call({"method": "invoke", "params": {
            "capability": "document.pdf.print-marks@1",
            "settings": self.settings if settings is None else settings,
            "inputs": {"document": {"path": path, "format": "pdf"}},
            "output_dir": tempfile.mkdtemp(dir=self.tmp),
        }})[0]

    def test_original_pixels_boxes_links_and_page_order(self):
        with open(self.fixture, "rb") as original:
            before = hashlib.sha256(original.read()).digest()
        result = self.mark(self.fixture)["result"]["outputs"]["document"]
        self.assertEqual(result["props"]["marks"], 16)
        self.assertEqual(result["props"]["pages"], 2)
        with fitz.open(self.fixture) as source, fitz.open(result["path"]) as marked:
            self.assertEqual(source.get_toc(), marked.get_toc())
            self.assertEqual(source.metadata["title"], marked.metadata["title"])
            for old, new in zip(source, marked):
                self.assertEqual(old.rotation, new.rotation)
                self.assertAlmostEqual(new.rect.width - old.rect.width, 72, places=3)
                self.assertAlmostEqual(new.rect.height - old.rect.height, 72, places=3)
                for box in ("TrimBox", "BleedBox", "ArtBox"):
                    self.assertEqual(source.xref_get_key(old.xref, box),
                                     marked.xref_get_key(new.xref, box))
                self.assertEqual(old.get_text(), new.get_text())
                visible = fitz.Rect(36, 36, 36 + old.rect.width, 36 + old.rect.height)
                a = old.get_pixmap(matrix=fitz.Matrix(2, 2)).pil_image()
                b = new.get_pixmap(matrix=fitz.Matrix(2, 2), clip=visible).pil_image()
                self.assertIsNone(ImageChops.difference(a, b).getbbox())
                lines = new.get_drawings()[-1]["items"]
                self.assertEqual(len(lines), 8)
                # The raw PDF path must align to the original, unrotated trim corners,
                # with the gap measured from the old crop, not from the bleed.
                def coords(name):
                    return tuple(map(float, source.xref_get_key(old.xref, name)[1][1:-1].split()))
                cx0, cy0, cx1, cy1 = coords("CropBox")
                tx0, ty0, tx1, ty1 = coords("TrimBox")
                gap = 5.85 * 72 / 25.4
                expected = [
                    (x, a, x, b) for x in (tx0, tx1)
                    for a, b in ((cy0 - gap - 18, cy0 - gap), (cy1 + gap, cy1 + gap + 18))
                ] + [
                    (a, y, b, y) for y in (ty0, ty1)
                    for a, b in ((cx0 - gap - 18, cx0 - gap), (cx1 + gap, cx1 + gap + 18))
                ]
                raw = marked.xref_stream(new.get_contents()[-1]).decode("ascii")
                actual = [tuple(map(float, match)) for match in re.findall(
                    r"(-?[\d.]+) (-?[\d.]+) m (-?[\d.]+) (-?[\d.]+) l", raw)]
                self.assertEqual(len(actual), len(expected))
                for got, want in zip(actual, expected):
                    for x, y in zip(got, want):
                        self.assertAlmostEqual(x, y, places=5)
                # get_drawings returns unrotated, top-left coordinates.
                unrotated = visible * new.derotation_matrix
                for kind, start, end in lines:
                    self.assertEqual(kind, "l")
                    self.assertAlmostEqual(abs(start - end), 18, places=3)
                    self.assertFalse(unrotated.contains(start))
                    self.assertFalse(unrotated.contains(end))
                    self.assertTrue((new.rect * new.derotation_matrix).contains(start))
                    self.assertTrue((new.rect * new.derotation_matrix).contains(end))
            links, new_links = source[0].get_links(), marked[0].get_links()
            self.assertEqual(len(links), len(new_links))
            for old, new in zip(links, new_links):
                self.assertEqual(old["kind"], new["kind"])
                self.assertEqual(old.get("uri"), new.get("uri"))
                self.assertEqual(old.get("page"), new.get("page"))
                self.assertEqual(new["from"], old["from"] + (36, 36, 36, 36))
                if "to" in old:
                    self.assertEqual(new["to"], old["to"] + (36, 36))
            # Originally invisible red artwork must not reappear in the new margin.
            image = marked[0].get_pixmap().pil_image()
            self.assertEqual(image.getpixel((25, 400)), (255, 255, 255))
        with open(self.fixture, "rb") as original:
            self.assertEqual(hashlib.sha256(original.read()).digest(), before)
        second = self.mark(self.fixture)["result"]["outputs"]["document"]
        with open(result["path"], "rb") as first, open(second["path"], "rb") as other:
            self.assertEqual(first.read(), other.read())

    def test_default_boxes_inherited_crop_rotation_and_user_unit(self):
        path = os.path.join(self.tmp, "units.pdf")
        with fitz.open() as doc:
            for rotation in (0, 90, 180, 270):
                p = doc.new_page(width=200, height=300)
                p.insert_text((40, 60), "Unscaled text")
                p.set_rotation(rotation)
                doc.xref_set_key(p.xref, "UserUnit", "2")
                parent = int(doc.xref_get_key(p.xref, "Parent")[1].split()[0])
                doc.xref_set_key(parent, "CropBox", "[10 10 190 290]")
                doc.xref_set_key(parent, "MediaBox", "[0 0 200 300]")
                doc.xref_set_key(p.xref, "MediaBox", "null")
            doc.save(path)
        result = self.mark(path)["result"]["outputs"]["document"]
        with fitz.open(path) as source, fitz.open(result["path"]) as marked:
            for old, new in zip(source, marked):
                self.assertEqual(old.rotation, new.rotation)
                self.assertAlmostEqual(new.rect.width - old.rect.width, 72, places=3)
                self.assertAlmostEqual(new.rect.height - old.rect.height, 72, places=3)
                self.assertEqual(old.get_text(), new.get_text())
                for name in ("TrimBox", "BleedBox"):
                    self.assertEqual(marked.xref_get_key(new.xref, name)[1], "[10 10 190 290]")
                self.assertEqual(len(new.get_drawings()[-1]["items"]), 8)

    def test_rejects_invalid_geometry_annotations_and_settings(self):
        for key, value in (("TrimBox", "[0 0 400 400]"),
                           ("BleedBox", "[20 20 20 40]"),
                           ("UserUnit", "0")):
            with self.subTest(key=key):
                path = os.path.join(self.tmp, key + ".pdf")
                with fitz.open() as doc:
                    p = doc.new_page(width=200, height=300)
                    doc.xref_set_key(p.xref, key, value)
                    doc.save(path)
                self.assertIn("error", self.mark(path))
        path = os.path.join(self.tmp, "annotation.pdf")
        with fitz.open() as doc:
            p = doc.new_page(width=200, height=300)
            p.add_rect_annot(fitz.Rect(5, 5, 15, 15))
            doc.xref_set_key(p.xref, "CropBox", "[20 20 180 280]")
            doc.save(path)
        response = self.mark(path)
        self.assertIn("annotation outside", response["error"]["message"])
        for settings in ({"length_mm": 0}, {"gap_mm": 31}, {"gap_mm": True},
                         {"length_mm": "5"}, {"gap_mm": float("nan")}):
            with self.subTest(settings=settings):
                self.assertIn("error", self.mark(self.fixture, settings))

    def test_preserves_unsigned_form_and_rejects_encrypted_or_signed_pdf(self):
        path = os.path.join(self.tmp, "form.pdf")
        with fitz.open() as doc:
            p = doc.new_page(width=200, height=300)
            widget = fitz.Widget()
            widget.field_type = fitz.PDF_WIDGET_TYPE_TEXT
            widget.field_name = "name"
            widget.field_value = "Printed name"
            widget.rect = fitz.Rect(30, 40, 160, 70)
            p.add_widget(widget)
            doc.save(path)
        result = self.mark(path)["result"]["outputs"]["document"]
        with fitz.open(result["path"]) as doc:
            widget = doc[0].first_widget
            self.assertEqual(widget.field_name, "name")
            self.assertEqual(widget.field_value, "Printed name")
            self.assertEqual(widget.rect, fitz.Rect(66, 76, 196, 106))
        encrypted = os.path.join(self.tmp, "encrypted.pdf")
        with fitz.open(path) as doc:
            doc.save(encrypted, encryption=fitz.PDF_ENCRYPT_AES_256, owner_pw="fixture-owner")
        self.assertIn("decrypt", self.mark(encrypted)["error"]["message"])
        signed = os.path.join(self.tmp, "signature.pdf")
        with fitz.open(path) as doc:
            # A synthetic signature dictionary, not an actual cryptographic signature.
            doc.xref_set_key(doc.pdf_catalog(), "Perms", "<</DocMDP <</Type /Sig>>>>")
            doc.save(signed)
        self.assertIn("signed", self.mark(signed)["error"]["message"])

    def test_blank_page_and_default_settings(self):
        path = os.path.join(self.tmp, "blank.pdf")
        with fitz.open() as doc:
            doc.new_page(width=200, height=300)
            doc.save(path)
        result = self.mark(path, {})["result"]["outputs"]["document"]
        with fitz.open(result["path"]) as doc:
            page = doc[0]
            self.assertEqual(doc.xref_get_key(page.xref, "TrimBox")[1], "[0 0 200 300]")
            self.assertEqual(len(page.get_drawings()[-1]["items"]), 8)
            self.assertEqual(page.get_text(), "")


sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_table_of_contents import PdfTableOfContentsTests  # noqa: E402, F401


class GrayscaleTests(AdapterTestCase):
    def gray(self, doc, **settings):
        """Convert a document, returning what was reported, the document before and the one after."""
        folder = tempfile.mkdtemp(dir=self.tmp)
        source = os.path.join(folder, "before.pdf")
        doc.save(source)
        doc.close()
        response = self.call({"method": "invoke", "params": {
            "capability": "document.pdf.grayscale@1", "settings": settings,
            "inputs": {"document": {"path": source}}, "output_dir": folder}})[0]
        out = response["result"]["outputs"]["document"]
        self.assertEqual(out["props"]["bytes"], os.path.getsize(out["path"]))
        before, after = fitz.open(source), fitz.open(out["path"])
        self.addCleanup(before.close)
        self.addCleanup(after.close)
        return out["props"], before, after

    def refused(self, source, **settings):
        return self.call({"method": "invoke", "params": {
            "capability": "document.pdf.grayscale@1", "settings": settings,
            "inputs": {"document": {"path": source}}, "output_dir": self.tmp}})[0]["error"]["data"]

    @staticmethod
    def picture(page, clip=None):
        shown = page.get_pixmap(dpi=72, clip=clip, alpha=False)
        return Image.frombytes("RGB", (shown.width, shown.height), shown.samples)

    def colour(self, page, clip=None):
        """How far apart the red, green and blue of any dot on the page are: 0 on a page without colour."""
        red, green, blue = self.picture(page, clip).split()
        return max(ImageChops.difference(one, other).getextrema()[1] for one, other in ((red, green), (green, blue), (red, blue)))

    def off(self, before, after, clip=None):
        """How far the converted page is, on average, from a black and white copy of the page before."""
        wanted, made = self.picture(before, clip).convert("L"), self.picture(after, clip).convert("L")
        return ImageStat.Stat(ImageChops.difference(wanted, made)).mean[0]

    @staticmethod
    def raw(doc, dictionary, data=None):
        xref = doc.get_new_xref()
        doc.update_object(xref, dictionary)
        if data is not None:
            doc.update_stream(xref, data, new=True)
        return xref

    def drawn(self, doc, page, resources, content):
        doc.xref_set_key(page.xref, "Resources", resources)
        doc.xref_set_key(page.xref, "Contents", f"{self.raw(doc, '<<>>', content)} 0 R")

    def test_the_colour_goes_and_the_document_stays(self):
        doc = fitz.open()
        for title in ("Budget", "Notes"):
            page = doc.new_page()
            page.insert_text((72, 100), f"{title} in red", fontsize=24, color=(0.8, 0, 0))
            page.draw_rect((72, 150, 300, 250), color=(0, 0, 1), fill=(1, 0.8, 0), width=3)
        doc[0].insert_link({"kind": fitz.LINK_URI, "from": fitz.Rect(72, 80, 300, 110), "uri": "https://example.org/"})
        doc[0].insert_link({"kind": fitz.LINK_GOTO, "from": fitz.Rect(72, 300, 300, 320), "page": 1, "to": fitz.Point(0, 0)})
        doc.set_toc([[1, "Budget", 1], [1, "Notes", 2]])
        doc.embfile_add("figures.csv", b"a,b\n1,2\n")
        props, before, after = self.gray(doc)
        self.assertEqual((props["pages"], props["converted"], props["colour_pages"]), (2, 2, 2))
        self.assertNotIn("warnings", props)
        for was, now in zip(before, after):
            self.assertGreater(self.colour(was), 200)
            self.assertEqual(self.colour(now), 0)
            self.assertLess(self.off(was, now), 1)
            self.assertEqual(now.get_text("words"), was.get_text("words"))
            self.assertEqual([(link["kind"], link.get("uri"), link.get("page")) for link in now.get_links()],
                             [(link["kind"], link.get("uri"), link.get("page")) for link in was.get_links()])
        self.assertEqual(after.get_toc(), before.get_toc())
        self.assertEqual(after.embfile_get("figures.csv"), b"a,b\n1,2\n")
        self.assertNotRegex(after[0].read_contents(), rb"\b(rg|RG|k|K)\b")

    def test_black_ink_stays_black(self):
        # Print-ready files write black text as black ink alone. A dark gray instead would be printed as dots.
        doc = fitz.open()
        page = doc.new_page(width=300, height=100)
        self.drawn(doc, page, "<<>>", b"0 0 0 1 k 0 0 50 100 re f 0 0 0 0.5 k 50 0 50 100 re f 0 0 0 rg 100 0 50 100 re f "
                                      b"1 0 0 rg 150 0 50 100 re f 0.5 0.5 0.5 rg 200 0 50 100 re f 0.6 0.4 0.4 1 k 250 0 50 100 re f")
        _, before, after = self.gray(doc)
        shades = [self.picture(after[0]).getpixel((x, 50)) for x in range(25, 300, 50)]
        self.assertEqual(shades[0], (0, 0, 0))
        self.assertEqual(shades[2], (0, 0, 0))
        self.assertEqual(shades[5], (0, 0, 0))
        self.assertAlmostEqual(shades[1][0], 128, delta=1)
        self.assertAlmostEqual(shades[3][0], 77, delta=1)        # red is three tenths as light as white
        self.assertAlmostEqual(shades[4][0], 128, delta=1)

    def shared(self):
        """Two pages that draw the same form, gradient, hatch and drawn letter from the very same objects."""
        doc = fitz.open()
        form = self.raw(doc, "<</Type/XObject/Subtype/Form/BBox[0 0 50 50]/Resources<<>>>>", b"1 0.5 0 rg 0 0 50 50 re f")
        shade = self.raw(doc, "<</ShadingType 2/ColorSpace/DeviceRGB/Coords[0 0 100 0]/Extend[true true]"
                              "/Function<</FunctionType 2/Domain[0 1]/C0[1 0 0]/C1[0 0 1]/N 1>>>>")
        near = self.raw(doc, f"<</PatternType 2/Shading {shade} 0 R/Matrix[1 0 0 1 20 0]>>")
        far = self.raw(doc, f"<</PatternType 2/Shading {shade} 0 R/Matrix[1 0 0 1 180 0]>>")
        hatch = self.raw(doc, "<</PatternType 1/PaintType 2/TilingType 1/BBox[0 0 10 10]/XStep 10/YStep 10/Resources<<>>>>",
                         b"0 0 6 6 re f")
        glyph = self.raw(doc, "<<>>", b"500 0 d0 0 0.6 0.9 rg 0 0 500 500 re f")
        font = self.raw(doc, f"<</Type/Font/Subtype/Type3/FontBBox[0 0 500 500]/FontMatrix[0.001 0 0 0.001 0 0]"
                             f"/CharProcs<</a {glyph} 0 R>>/Encoding<</Type/Encoding/Differences[97/a]>>"
                             "/FirstChar 97/LastChar 97/Widths[500]/Resources<<>>>>")
        resources = self.raw(doc, f"<</XObject<</Fm {form} 0 R>>/Pattern<</Near {near} 0 R/Far {far} 0 R/Hatch {hatch} 0 R>>"
                                  f"/Shading<</Sh {shade} 0 R>>/ColorSpace<</Inked[/Pattern/DeviceRGB]>>/Font<</T3 {font} 0 R>>>>")
        content = self.raw(doc, "<<>>", b"q 1 0 0 1 20 20 cm /Fm Do Q /Pattern cs /Near scn 20 100 100 50 re f "
                                        b"/Far scn 180 100 100 50 re f q 1 0 0 1 20 170 cm 0 0 100 50 re W n /Sh sh Q "
                                        b"/Inked cs 0 0.8 0 /Hatch scn 180 170 100 50 re f BT /T3 60 Tf 20 240 Td (aa) Tj ET")
        for _ in range(2):
            page = doc.new_page(width=300, height=320)
            doc.xref_set_key(page.xref, "Resources", f"{resources} 0 R")
            doc.xref_set_key(page.xref, "Contents", f"{content} 0 R")
        return doc

    def test_what_pages_share_is_converted_on_all_of_them(self):
        props, before, after = self.gray(self.shared())
        self.assertEqual(props["colour_pages"], 2)
        for was, now in zip(before, after):
            self.assertLessEqual(self.colour(now), 1)       # a gradient may be drawn with a rounding step
            self.assertLess(self.off(was, now), 1)

    def test_pages_left_out_keep_their_colour(self):
        for pages, kept in (("1", 1), ("2", 0)):
            with self.subTest(pages=pages):
                props, before, after = self.gray(self.shared(), pages=pages)
                self.assertEqual((props["converted"], props["colour_pages"]), (1, 1))
                self.assertEqual(self.picture(after[kept]).tobytes(), self.picture(before[kept]).tobytes())
                self.assertLessEqual(self.colour(after[1 - kept]), 1)
                self.assertLess(self.off(before[1 - kept], after[1 - kept]), 1)

    def test_a_gradient_stays_where_it_was(self):
        # MuPDF leaves out where a gradient that fills a shape lies, and draws one gradient for all that share its colours.
        _, before, after = self.gray(self.shared())
        for clip in ((20, 170, 120, 220), (180, 170, 280, 220)):
            self.assertLess(self.off(before[0], after[0], clip), 1)
            left, right = (self.picture(after[0], clip).getpixel((x, 25))[0] for x in (5, 95))
            self.assertGreater(left - right, 30)

    def test_a_hatch_keeps_its_shade(self):
        # MuPDF writes the hatch colour as a gray with three numbers: black in one reader, nothing at all in another.
        _, before, after = self.gray(self.shared())
        clip = (180, 100, 280, 150)
        self.assertLess(self.off(before[0], after[0], clip), 1)
        written = after[0].read_contents()
        self.assertRegex(written, rb"/GrayHatch cs 0?\.472 /\w+ scn")
        self.assertEqual(after.xref_get_key(after[0].xref, "Resources/ColorSpace/GrayHatch")[1], "[/Pattern/DeviceGray]")
        hatch = next(xref for xref in range(1, after.xref_length()) if after.xref_get_key(xref, "PaintType")[1] == "2")
        self.assertEqual(after.xref_stream(hatch), b"0 0 6 6 re f")     # a hatch may not name a colour of its own

    def test_a_hatch_inside_a_form_in_an_ink_of_its_own(self):
        doc = fitz.open()
        page = doc.new_page(width=300, height=150)
        hatch = self.raw(doc, "<</PatternType 1/PaintType 2/TilingType 1/BBox[0 0 10 10]/XStep 10/YStep 10/Resources<<>>>>",
                         b"0 0 6 6 re f")
        tint = self.raw(doc, "<</FunctionType 2/Domain[0 1]/C0[0 0 0 0]/C1[0 1 1 0]/N 1>>")
        form = self.raw(doc, f"<</Type/XObject/Subtype/Form/BBox[0 0 300 150]/Resources<</Pattern<</H {hatch} 0 R>>"
                             f"/ColorSpace<</Ink[/Pattern[/Separation/Spot/DeviceCMYK {tint} 0 R]]>>>>>>",
                        b"/Ink cs 1 /H scn 20 20 100 100 re f /Ink CS 0.5 /H SCN 8 w 160 20 100 100 re S")
        self.drawn(doc, page, f"<</XObject<</Fm {form} 0 R>>>>", b"/Fm Do")
        _, before, after = self.gray(doc)
        self.assertGreater(self.colour(before[0]), 100)
        self.assertEqual(self.colour(after[0]), 0)
        self.assertLess(self.off(before[0], after[0]), 1.5)
        written = after.xref_stream(next(int(found) for found in re.findall(r"(\d+) 0 R", after.xref_get_key(after[0].xref, "Resources/XObject")[1])))
        self.assertRegex(written, rb"/GrayHatch cs 0?\.\d+ /\w+ scn")
        self.assertRegex(written, rb"/GrayHatch CS 0?\.\d+ /\w+ SCN")

    def photos(self):
        doc = fitz.open()
        page = doc.new_page(width=400, height=300)
        photo = Image.merge("RGB", [Image.linear_gradient("L").resize((400, 300)).rotate(angle, expand=False) for angle in (0, 90, 180)])
        photo = Image.blend(photo, Image.effect_noise((400, 300), 60).convert("RGB"), 0.3)
        colour, scan, exact = io.BytesIO(), io.BytesIO(), io.BytesIO()
        photo.save(colour, "JPEG", quality=60)
        photo.convert("L").save(scan, "JPEG", quality=60)
        photo.resize((40, 30)).save(exact, "PNG")
        page.insert_image((0, 0, 200, 150), stream=colour.getvalue())
        page.insert_image((200, 0, 400, 150), stream=scan.getvalue())
        page.insert_image((0, 150, 200, 300), stream=exact.getvalue())
        return doc, scan.getvalue()

    def test_a_photo_stays_a_jpeg_and_a_gray_scan_is_left_alone(self):
        # MuPDF stores every picture again without loss, which made this file over three times larger.
        doc, scan = self.photos()
        props, before, after = self.gray(doc)
        self.assertEqual(self.colour(after[0]), 0)
        self.assertLess(self.off(before[0], after[0]), 1.5)
        self.assertLess(props["bytes"], props["bytes_in"])
        stored = [item[0] for item in after[0].get_images(full=True)]
        self.assertEqual(sorted(after.xref_get_key(xref, "Filter")[1] for xref in stored), ["/DCTDecode", "/DCTDecode", "/FlateDecode"])
        self.assertIn(scan, [after.xref_stream_raw(xref) for xref in stored])
        was = Image.open(io.BytesIO(next(before.xref_stream_raw(item[0]) for item in before[0].get_images()
                                         if item[2] == 400 and before.xref_stream_raw(item[0]) != scan)))
        photo = next(xref for xref in stored if after.xref_get_key(xref, "Filter")[1] == "/DCTDecode" and after.xref_stream_raw(xref) != scan)
        now = Image.open(io.BytesIO(after.xref_stream_raw(photo)))
        self.assertEqual((now.mode, after.xref_get_key(photo, "ColorSpace")[1]), ("L", "/DeviceGray"))
        self.assertEqual(list(now.quantization[0]), list(was.quantization[0]))      # as fine as it was, and no finer

    def test_a_photo_wrapped_in_a_second_encoding_stays_a_jpeg(self):
        doc, scan = self.photos()
        photo = next(item[0] for item in doc[0].get_images() if item[2] == 400 and doc.xref_stream_raw(item[0]) != scan)
        wrapped = base64.a85encode(doc.xref_stream_raw(photo), adobe=True)[2:]
        doc.update_stream(photo, wrapped, compress=False)
        doc.xref_set_key(photo, "Filter", "[/ASCII85Decode/DCTDecode]")
        props, before, after = self.gray(doc)
        self.assertLess(self.off(before[0], after[0]), 1.5)
        self.assertEqual(sorted(after.xref_get_key(item[0], "Filter")[1] for item in after[0].get_images()),
                         ["/DCTDecode", "/DCTDecode", "/FlateDecode"])
        self.assertLess(props["bytes"], props["bytes_in"])

    def test_fields_and_notes_turn_gray_too(self):
        doc = fitz.open()
        page = doc.new_page(width=300, height=200)
        for kind, name, value, rect in ((fitz.PDF_WIDGET_TYPE_TEXT, "name", "Blue words", (20, 20, 200, 50)),
                                        (fitz.PDF_WIDGET_TYPE_CHECKBOX, "agree", True, (220, 20, 250, 50))):
            field = fitz.Widget()
            field.field_type, field.field_name, field.field_value, field.rect = kind, name, value, fitz.Rect(rect)
            field.fill_color, field.border_color, field.text_color = (1, 0.9, 0.5), (0, 0, 1), (0, 0, 0.8)
            page.add_widget(field)
        page.add_freetext_annot((20, 70, 200, 110), "A green note", fontsize=14, text_color=(0, 0.5, 0), fill_color=(1, 1, 0.6))
        page.add_highlight_annot(fitz.Rect(20, 130, 200, 150))
        props, before, after = self.gray(doc)
        self.assertGreater(self.colour(before[0]), 200)
        self.assertEqual(self.colour(after[0]), 0)
        self.assertLess(self.off(before[0], after[0]), 1.5)
        fields = {field.field_name: field for field in after[0].widgets()}
        self.assertEqual({name: field.field_value for name, field in fields.items()},
                         {field.field_name: field.field_value for field in before[0].widgets()})
        self.assertEqual(fields["name"].field_value, "Blue words")
        for field in fields.values():       # a reader that draws the field again after typing uses these
            self.assertRegex(after.xref_get_key(field.xref, "MK/BG")[1], r"^\[[\d.]+\]$")
            self.assertRegex(after.xref_get_key(field.xref, "MK/BC")[1], r"^\[[\d.]+\]$")
            self.assertRegex(after.xref_get_key(field.xref, "DA")[1], r"^\(?[\d.]+ g ")
        for note in after[0].annots():
            self.assertRegex(after.xref_get_key(note.xref, "C")[1], r"^\[[\d.]+\]$")
        states = after.xref_get_key(fields["agree"].xref, "AP/N")[1]
        for look in re.findall(r"(\d+) 0 R", states):       # ticked and empty
            self.assertNotRegex(after.xref_stream(int(look)), rb"\b(rg|RG|k|K)\b")
        self.assertEqual(len(re.findall(r"(\d+) 0 R", states)), 2)

    def test_a_field_on_a_page_left_out_keeps_the_look_it_shares(self):
        doc = fitz.open()
        for name in ("one", "two"):
            page = doc.new_page(width=200, height=100)
            field = fitz.Widget()
            field.field_type, field.field_name, field.field_value, field.rect = fitz.PDF_WIDGET_TYPE_CHECKBOX, name, True, fitz.Rect(20, 20, 60, 60)
            field.fill_color, field.border_color = (1, 0.8, 0.2), (0, 0, 1)
            page.add_widget(field)
        first, second = (next(page.widgets()).xref for page in doc)
        doc.xref_set_key(second, "AP", doc.xref_get_key(first, "AP")[1])
        _, before, after = self.gray(doc, pages="1")
        self.assertEqual(self.colour(after[0]), 0)
        self.assertEqual(self.picture(after[1]).tobytes(), self.picture(before[1]).tobytes())

    def test_page_selection(self):
        def pages(selection):
            doc = fitz.open()
            for _ in range(5):
                doc.new_page(width=100, height=100).draw_rect((10, 10, 90, 90), fill=(1, 0, 0))
            props, _, after = self.gray(doc, pages=selection)
            return props["converted"], [number + 1 for number, page in enumerate(after) if not self.colour(page)]
        self.assertEqual(pages(""), (5, [1, 2, 3, 4, 5]))
        self.assertEqual(pages("2,4-"), (3, [2, 4, 5]))
        self.assertEqual(pages("odd"), (3, [1, 3, 5]))
        self.assertEqual(pages("l, 1\u20132, 2"), (3, [1, 2, 5]))
        doc = fitz.open()
        doc.new_page()
        source = os.path.join(self.tmp, "one.pdf")
        doc.save(source)
        self.assertIn("this PDF has 1 page", self.refused(source, pages="3")["message"])
        self.assertIn("cannot read the page selection 'two'", self.refused(source, pages="two")["message"])
        self.assertIn("1,3-5", self.refused(source, pages="two")["fix"])

    def test_a_page_without_colour_is_said_to_have_none(self):
        props, before, after = self.gray(fitz.open(PDF))
        self.assertEqual((props["colour_pages"], props["converted"]), (0, len(before)))
        self.assertEqual(len(props["warnings"]), 1)
        self.assertIn("No colour showed", props["warnings"][0])
        for was, now in zip(before, after):
            self.assertEqual(self.picture(now).tobytes(), self.picture(was).tobytes())

    def test_grayscale_keeps_owner_permissions(self):
        path = os.path.join(self.tmp, "restricted.pdf")
        with fitz.open() as doc:
            doc.new_page().insert_text((32, 32), "red", color=(1, 0, 0))
            doc.save(path, encryption=fitz.PDF_ENCRYPT_AES_256, owner_pw="owner", permissions=fitz.PDF_PERM_PRINT)
        reply = self.call({"method": "invoke", "params": {
            "capability": "document.pdf.grayscale@1", "settings": {},
            "inputs": {"document": {"path": path}}, "output_dir": self.tmp}})[0]
        with fitz.open(path) as before, fitz.open(reply["result"]["outputs"]["document"]["path"]) as after:
            self.assertEqual(after.permissions, before.permissions)
            self.assertEqual(after.metadata["encryption"], before.metadata["encryption"])
            self.assertFalse(self.colour(after[0]))

    def test_locked_and_signed_documents(self):
        locked = os.path.join(self.tmp, "locked.pdf")
        doc = fitz.open()
        doc.new_page()
        doc.save(locked, encryption=fitz.PDF_ENCRYPT_AES_256, user_pw="x", owner_pw="y")
        self.assertIn("document.pdf.decrypt", self.refused(locked)["message"])
        doc = fitz.open()
        page = doc.new_page(width=200, height=100)
        page.draw_rect((10, 10, 90, 90), fill=(1, 0, 0))
        field = fitz.Widget()
        field.field_type, field.field_name, field.rect = fitz.PDF_WIDGET_TYPE_TEXT, "name", fitz.Rect(100, 20, 190, 50)
        page.add_widget(field)
        doc.xref_set_key(doc.pdf_catalog(), "AcroForm/SigFlags", "3")
        props, _, _ = self.gray(doc)
        self.assertEqual(props["warnings"], ["This PDF was signed. The signature no longer holds, because the pages have changed."])

    def test_the_result_is_the_same_every_time(self):
        source, made = os.path.join(self.tmp, "photos.pdf"), []
        self.photos()[0].save(source)
        for _ in range(2):
            result = self.call({"method": "invoke", "params": {
                "capability": "document.pdf.grayscale@1", "settings": {}, "inputs": {"document": {"path": source}},
                "output_dir": tempfile.mkdtemp(dir=self.tmp)}})[0]["result"]
            with open(result["outputs"]["document"]["path"], "rb") as f:
                made.append(hashlib.sha256(f.read()).hexdigest())
        self.assertEqual(made[0], made[1])

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_text_compare import TextCompareTests  # noqa: E402,F401

class MiniZineTests(AdapterTestCase):
    def request(self, source, out_dir, **settings):
        return {"method": "invoke", "params": {
            "capability": "document.pdf.mini-zine@1", "settings": settings,
            "inputs": {"document": {"path": source}}, "output_dir": out_dir,
        }}

    def zine(self, source, **settings):
        return self.call(self.request(source, self.tmp, **settings))[0]

    def numbered_pdf(self, count, name="pages.pdf", blank=None):
        path = os.path.join(self.tmp, name)
        with fitz.open() as doc:
            for number in range(1, count + 1):
                page = doc.new_page(width=200, height=300)
                if number != blank:
                    page.insert_text((80, 170), str(number), fontsize=40)
            doc.save(path)
        return path

    def numbers(self, path):
        """Map each printed page number to its (row, column) and whether it reads upside down."""
        found = {}
        with fitz.open(path) as doc:
            self.assertEqual(len(doc), 1)
            sheet = doc[0]
            cell_width, cell_height = sheet.rect.width / 4, sheet.rect.height / 2
            for block in sheet.get_text("dict")["blocks"]:
                for line in block.get("lines", []):
                    text = "".join(span["text"] for span in line["spans"]).strip()
                    if not text.isdigit():
                        continue
                    box = fitz.Rect(line["bbox"])
                    centre = (box.tl + box.br) / 2
                    cell = (int(centre.y // cell_height), int(centre.x // cell_width))
                    direction = tuple(round(v) for v in line["dir"])
                    self.assertIn(direction, ((1, 0), (-1, 0)))
                    self.assertNotIn(int(text), found)
                    found[int(text)] = (cell, direction == (-1, 0))
        return found

    @staticmethod
    def fold(cells, binding):
        """Fold the printed sheet flat, independently of the adapter's layout table.

        Cells are unit squares, rows top to bottom, columns left to right. Every
        cell meets its row neighbours along a short fold, and the two rows stay
        joined only at the outer columns because the cut runs along the middle
        half of the long centre line. Folding a cell flat over a shared edge
        reflects it across that edge, so walking the joins from the cover gives
        every cell's place in the closed zine as an affine map (a, b, c, d, e, f):
        x' = a x + b y + e, y' = c x + d y + f.
        """
        edges = {}
        for row in (0, 1):
            for column in range(3):
                edges[frozenset({(row, column), (row, column + 1)})] = ("x", column + 1)
        for column in (0, 3):
            edges[frozenset({(0, column), (1, column)})] = ("y", 1)

        def reflect(axis, at):
            return (-1, 0, 0, 1, 2 * at, 0) if axis == "x" else (1, 0, 0, -1, 0, 2 * at)

        def compose(m, n):  # m after n
            a, b, c, d, e, f = m
            p, q, r, s, t, u = n
            return (a * p + b * r, a * q + b * s, c * p + d * r, c * q + d * s,
                    a * t + b * u + e, c * t + d * u + f)

        cover = cells[1]
        maps = {cover: (1, 0, 0, 1, -cover[1], -cover[0])}
        queue = [cover]
        while queue:
            cell = queue.pop(0)
            for edge, (axis, at) in edges.items():
                if cell not in edge:
                    continue
                (other,) = edge - {cell}
                placed = compose(maps[cell], reflect(axis, at))
                if other in maps:
                    assert maps[other] == placed, "the joins of the sheet do not fold flat"
                else:
                    maps[other] = placed
                    queue.append(other)
        spine = 0 if binding == "left" else 1
        hinges = {}
        for edge, (axis, at) in edges.items():
            cell = next(iter(edge))
            a, b, c, d, e, f = maps[cell]
            if axis == "y":
                ends = [(cell[1] + k, at) for k in (0, 1)]
            else:
                ends = [(at, cell[0] + k) for k in (0, 1)]
            folded = [(a * x + b * y + e, c * x + d * y + f) for x, y in ends]
            hinges[edge] = "spine" if all(abs(x - spine) < 1e-9 for x, _ in folded) else "leaf"
        return maps, hinges

    def assert_folds_in_reading_order(self, path, binding):
        printed = self.numbers(path)
        self.assertEqual(sorted(printed), list(range(1, 9)))
        cells = {number: cell for number, (cell, _) in printed.items()}
        maps, hinges = self.fold(cells, binding)
        for number, (cell, upside_down) in printed.items():
            a, b, c, d, _, _ = maps[cell]
            # The head of the printed page points up the sheet, or down when upside down.
            up = (0, 1) if upside_down else (0, -1)
            self.assertEqual((a * up[0] + b * up[1], c * up[0] + d * up[1]), (0, -1), f"page {number} is not upright")
            # With the zine closed and the cover on top, right-hand pages face up.
            self.assertEqual(a * d - b * c, 1 if number % 2 else -1, f"page {number} faces the wrong way")
        for first, second, kind in [(1, 2, "leaf"), (2, 3, "spine"), (3, 4, "leaf"), (4, 5, "spine"),
                                    (5, 6, "leaf"), (6, 7, "spine"), (7, 8, "leaf"), (8, 1, "spine")]:
            edge = frozenset({cells[first], cells[second]})
            self.assertIn(edge, hinges, f"pages {first} and {second} are not joined")
            self.assertEqual(hinges[edge], kind, f"pages {first} and {second}")

    def test_mini_zine_folds_into_reading_order(self):
        source = self.numbered_pdf(8)
        for binding in ("left", "right"):
            with self.subTest(binding=binding):
                out_dir = tempfile.mkdtemp(dir=self.tmp)
                result = self.call(self.request(source, out_dir, binding=binding))[0]["result"]["outputs"]["document"]
                self.assertEqual(result["props"]["pages"], 1)
                self.assertEqual(result["props"]["zine_pages"], 8)
                self.assertEqual(result["props"]["blank_pages"], 0)
                with fitz.open(result["path"]) as doc:
                    self.assertEqual(doc[0].rect, fitz.Rect(0, 0, 842, 595))
                    self.assertEqual(doc[0].rotation, 0)
                self.assert_folds_in_reading_order(result["path"], binding)

    def test_fold_check_rejects_a_wrong_layout(self):
        # The independent check must notice a plausible but wrong arrangement.
        right = {1: (1, 3), 2: (0, 3), 3: (0, 2), 4: (0, 1), 5: (0, 0), 6: (1, 0), 7: (1, 1), 8: (1, 2)}
        wrong = {**right, 3: (0, 1), 4: (0, 2)}
        maps, hinges = self.fold(right, "left")
        self.assertEqual(hinges[frozenset({right[2], right[3]})], "spine")
        maps, hinges = self.fold(wrong, "left")
        self.assertNotIn(frozenset({wrong[2], wrong[3]}), hinges)
        _, hinges = self.fold(right, "right")
        self.assertEqual(hinges[frozenset({right[2], right[3]})], "leaf")

    def test_mini_zine_pads_short_pdfs_with_blank_pages(self):
        for count in (1, 3, 5, 7):
            with self.subTest(count=count):
                out_dir = tempfile.mkdtemp(dir=self.tmp)
                source = self.numbered_pdf(count, name=f"{count}.pdf")
                result = self.call(self.request(source, out_dir))[0]["result"]["outputs"]["document"]
                self.assertEqual(result["props"]["blank_pages"], 8 - count)
                printed = self.numbers(result["path"])
                self.assertEqual(sorted(printed), list(range(1, count + 1)))
                full = self.numbers(self.zine(self.numbered_pdf(8, name="full.pdf"))["result"]["outputs"]["document"]["path"])
                for number in printed:
                    self.assertEqual(printed[number], full[number])

    def test_mini_zine_keeps_a_blank_page_in_its_place(self):
        printed = self.numbers(self.zine(self.numbered_pdf(8, blank=4))["result"]["outputs"]["document"]["path"])
        self.assertEqual(sorted(printed), [1, 2, 3, 5, 6, 7, 8])
        self.assertEqual(printed[5][0], (0, 0))

    def test_mini_zine_refuses_more_than_eight_pages(self):
        reply = self.zine(self.numbered_pdf(9))
        self.assertIn("at most 8 pages", reply["error"]["message"])
        self.assertIn("this PDF has 9", reply["error"]["message"])
        self.assertIn("document.pdf.extract-pages", reply["error"]["message"])
        self.assertIn("1 to 8 pages", reply["error"]["data"]["fix"])
        self.assertFalse(os.path.exists(os.path.join(self.tmp, "mini-zine.pdf")))

    def upright_render(self, page):
        pixels = page.get_pixmap(dpi=36)
        return pixels.width, pixels.height, pixels.samples

    def test_mini_zine_fits_rotated_crops_without_stretching_or_rasterizing(self):
        # Each page shows a 1:2 blue page with its number upright, stored
        # with a different /Rotate and a crop box inside a larger media box.
        angles = (0, 90, 180, 270, 0, 90, 180, 270)
        upright = os.path.join(self.tmp, "upright.pdf")
        with fitz.open() as doc:
            for number in range(1, 9):
                page = doc.new_page(width=120, height=240)
                page.draw_rect(page.rect, color=None, fill=(0, 0, 1))
                page.draw_rect((0, 0, 30, 30), color=None, fill=(1, 0, 0))
                page.insert_text((45, 130), str(number), fontsize=30, color=(1, 1, 1))
            doc.save(upright)
        source = os.path.join(self.tmp, "mixed.pdf")
        with fitz.open(upright) as reference, fitz.open() as doc:
            for index, angle in enumerate(angles):
                wanted = self.upright_render(reference[index])
                for turn in (0, 90, 180, 270):
                    width, height = (120, 240) if angle in (0, 180) else (240, 120)
                    page = doc.new_page(width=width + 100, height=height + 80)
                    crop = fitz.Rect(60, 30, 60 + width, 30 + height)
                    page.show_pdf_page(crop, reference, index, rotate=turn)
                    page.set_cropbox(crop)
                    page.set_rotation(angle)
                    if self.upright_render(page) == wanted:
                        break
                    doc.delete_page(-1)
                else:
                    self.fail(f"could not build a page shown upright with rotation {angle}")
            doc.save(source)
        with fitz.open(source) as doc:
            self.assertEqual([p.rotation for p in doc], list(angles))
            self.assertTrue(all(p.rect == fitz.Rect(0, 0, 120, 240) for p in doc))

        result = self.zine(source, paper="us-letter", margin_mm=0, guides=False)["result"]["outputs"]["document"]
        self.assert_folds_in_reading_order(result["path"], "left")
        with fitz.open(result["path"]) as doc:
            sheet = doc[0]
            self.assertEqual(sheet.rect, fitz.Rect(0, 0, 792, 612))
            self.assertEqual(sheet.get_images(), [])
            boxes = [d["rect"] for d in sheet.get_drawings() if d["fill"] == (0, 0, 1)]
            self.assertEqual(len(boxes), 8)
            # Each cell is 198 x 306 points; a 1:2 page fills the cell height
            # and keeps its shape, centred across the cell.
            for box in boxes:
                self.assertAlmostEqual(box.height, 306, places=2)
                self.assertAlmostEqual(box.width, 153, places=2)
                column = int(box.x0 // 198)
                self.assertAlmostEqual((box.x0 + box.x1) / 2, column * 198 + 99, places=2)
        with fitz.open(source) as doc:
            self.assertEqual([p.rotation for p in doc], list(angles))

    def test_mini_zine_fits_landscape_pages_inside_their_cell(self):
        source = os.path.join(self.tmp, "wide.pdf")
        with fitz.open() as doc:
            page = doc.new_page(width=600, height=300)
            page.draw_rect(page.rect, color=None, fill=(0, 0, 1))
            doc.save(source)
        result = self.zine(source, margin_mm=0, guides=False)["result"]["outputs"]["document"]
        with fitz.open(result["path"]) as doc:
            (box,) = [d["rect"] for d in doc[0].get_drawings() if d["fill"] == (0, 0, 1)]
        cell = fitz.Rect(3 * 842 / 4, 595 / 2, 842, 595)
        self.assertAlmostEqual(box.width, cell.width, places=2)
        self.assertAlmostEqual(box.height, cell.width / 2, places=2)
        self.assertTrue(cell.contains(box))

    def test_mini_zine_draws_cut_and_fold_guides(self):
        source = self.numbered_pdf(8)
        with_guides = self.zine(source, paper="a4")["result"]["outputs"]["document"]["path"]
        with fitz.open(with_guides) as doc:
            lines = [d for d in doc[0].get_drawings() if d["items"][0][0] == "l"]
        cuts = [d for d in lines if d["color"] == (0, 0, 0)]
        self.assertEqual(len(cuts), 1)
        start, end = cuts[0]["items"][0][1:]
        self.assertAlmostEqual(start.x, 842 / 4, places=1)
        self.assertAlmostEqual(end.x, 842 * 3 / 4, places=1)
        self.assertAlmostEqual(start.y, 595 / 2, places=1)
        self.assertTrue(cuts[0]["dashes"].startswith("[ 6 3 ]") or cuts[0]["dashes"].startswith("[6 3]"))
        folds = [d for d in lines if d["color"] != (0, 0, 0)]
        self.assertEqual(len(folds), 5)
        out_dir = tempfile.mkdtemp(dir=self.tmp)
        plain = self.call(self.request(source, out_dir, guides=False))[0]["result"]["outputs"]["document"]["path"]
        with fitz.open(plain) as doc:
            self.assertEqual(doc[0].get_drawings(), [])

    def test_mini_zine_prints_annotations_without_screen_notes(self):
        source = os.path.join(self.tmp, "form.pdf")
        with fitz.open() as doc:
            page = doc.new_page(width=300, height=400)
            page.add_freetext_annot((20, 20, 250, 50), "Approved")
            note = page.add_freetext_annot((20, 140, 250, 170), "Private")
            note.set_flags(0)
            doc.save(source)
        result = self.zine(source)["result"]["outputs"]["document"]
        with fitz.open(result["path"]) as doc:
            self.assertIn("Approved", doc[0].get_text())
            self.assertNotIn("Private", doc[0].get_text())
            self.assertFalse(list(doc[0].annots()))

    def test_mini_zine_refuses_layers_before_hidden_artwork_can_appear(self):
        source = os.path.join(self.tmp, "layers.pdf")
        with fitz.open() as doc:
            draft = doc.add_ocg("Draft", on=False)
            page = doc.new_page()
            page.insert_text((50, 90), "Proof only", oc=draft)
            doc.save(source)
        reply = self.zine(source)
        self.assertIn("layers", reply["error"]["message"])
        self.assertFalse(os.path.exists(os.path.join(self.tmp, "mini-zine.pdf")))

    def test_mini_zine_paper_sizes_and_margins(self):
        source = self.numbered_pdf(8)
        for paper, width, height, margin in (("a5", 595, 420, 20), ("a3", 1191, 842, 0),
                                              ("us-letter", 792, 612, 4), ("us-legal", 1008, 612, 12.5)):
            with self.subTest(paper=paper):
                out_dir = tempfile.mkdtemp(dir=self.tmp)
                result = self.call(self.request(source, out_dir, paper=paper, margin_mm=margin))[0]
                path = result["result"]["outputs"]["document"]["path"]
                with fitz.open(path) as doc:
                    self.assertEqual(doc[0].rect, fitz.Rect(0, 0, width, height))
                    inset = margin * 72 / 25.4
                    for line in (l for b in doc[0].get_text("dict")["blocks"] for l in b.get("lines", [])):
                        box = fitz.Rect(line["bbox"])
                        column, row = int(box.x0 // (width / 4)), int(box.y0 // (height / 2))
                        self.assertGreaterEqual(box.x0, column * width / 4 + inset - 0.5)
                        self.assertGreaterEqual(box.y0, row * height / 2 + inset - 0.5)
                self.assert_folds_in_reading_order(path, "left")

    def test_mini_zine_produces_identical_pdf_bytes(self):
        source = self.numbered_pdf(6)
        replies = self.call(*(self.request(source, tempfile.mkdtemp(dir=self.tmp)) for _ in range(2)))
        first, second = (reply["result"]["outputs"]["document"]["path"] for reply in replies)
        with open(first, "rb") as a, open(second, "rb") as b:
            self.assertEqual(a.read(), b.read())

    def test_mini_zine_rejects_invalid_settings(self):
        for key, value in (("binding", "top"), ("paper", "unknown"), ("margin_mm", -1), ("margin_mm", 21),
                           ("margin_mm", True), ("margin_mm", "wide"), ("guides", "yes"), ("guides", 1)):
            with self.subTest(key=key, value=value):
                self.assertIn(key, self.zine(PDF, **{key: value})["error"]["message"])

    def test_mini_zine_rejects_locked_and_non_pdf_input(self):
        locked = os.path.join(self.tmp, "locked.pdf")
        with fitz.open(PDF) as doc:
            doc.save(locked, encryption=fitz.PDF_ENCRYPT_AES_256, user_pw="x", owner_pw="y")
        self.assertIn("document.pdf.decrypt", self.zine(locked)["error"]["message"])
        picture = os.path.join(self.tmp, "picture.png")
        Image.new("RGB", (20, 20), "white").save(picture)
        self.assertIn("error", self.zine(picture))


if __name__ == "__main__":
    unittest.main()
