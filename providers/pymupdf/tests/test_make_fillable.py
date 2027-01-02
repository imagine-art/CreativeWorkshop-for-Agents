"""Tests for document.pdf.make-fillable on forms that they draw themselves."""
import json
import os
import subprocess
import sys
import tempfile
import unittest

import fitz

ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")


def form(draw, width=400, height=300):
    doc = fitz.open()
    draw(doc.new_page(width=width, height=height))
    return doc


def sample(page):
    page.insert_text((30, 50), "Full name:")
    page.draw_line((90, 52), (300, 52))
    page.insert_text((30, 100), "Notes")
    page.draw_rect((30, 110, 300, 170))
    page.draw_rect((30, 190, 42, 202))
    page.insert_text((48, 200), "I agree")
    page.insert_text((140, 203), "Customer no.")
    for n in range(6):
        page.draw_rect((220 + n * 16, 190, 236 + n * 16, 208))
    page.insert_text((30, 240), "City ____________  ZIP ______")


class MakeFillableTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.tmp = folder.name

    def run_tool(self, capability, settings, **inputs):
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": f"{capability}@1", "settings": settings, "inputs": {name: {"path": path} for name, path in inputs.items()},
            "output_dir": tempfile.mkdtemp(dir=self.tmp)}}
        done = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=json.dumps(request) + "\n",
                              capture_output=True, text=True, encoding="utf-8", check=True)
        reply = json.loads(done.stdout.splitlines()[-1])
        return reply["error"]["message"] if "error" in reply else reply["result"]["outputs"]["document"]

    def fields(self, doc, **settings):
        """{name: (kind, box as the page is seen)}, or the error."""
        path = os.path.join(self.tmp, "form.pdf")
        doc.save(path)
        made = self.run_tool("document.pdf.make-fillable", settings, document=path)
        if isinstance(made, str):
            return made
        self.made, self.props = made["path"], made["props"]
        with fitz.open(self.made) as result:
            return {widget.field_name: (widget.field_type_string, [round(n) for n in widget.rect * page.rotation_matrix])
                    for page in result for widget in page.widgets()}

    def test_lines_boxes_ticks_and_letter_boxes(self):
        found = self.fields(form(sample))
        self.assertEqual({name: kind for name, (kind, _) in found.items()}, {
            "Full name": "Text", "Notes": "Text", "I agree": "CheckBox", "Customer no": "Text", "City": "Text", "ZIP": "Text"})
        self.assertEqual(found["Full name"][1], [90, 34, 300, 52])
        self.assertEqual(found["I agree"][1], [30, 190, 42, 202])
        self.assertEqual(found["Customer no"][1], [220, 190, 316, 208])
        self.assertEqual((self.props["text_fields"], self.props["tick_boxes"]), (5, 1))
        with fitz.open(self.made) as doc:
            widgets = {widget.field_name: widget for widget in doc[0].widgets()}
            self.assertEqual(list(widgets), list(found))            # the Tab key goes from top to bottom
            self.assertEqual(widgets["Customer no"].text_maxlen, 6)
            self.assertTrue(widgets["Notes"].field_flags & fitz.PDF_TX_FIELD_IS_MULTILINE)

    def test_the_answers_land_on_turned_and_cropped_pages(self):
        plain = form(sample)
        doc = fitz.open()
        for turn in (0, 90, 180, 270):
            wide, high = (400, 300) if turn % 180 == 0 else (300, 400)
            page = doc.new_page(width=wide + 110, height=high + 90)
            place = fitz.Rect(60, 50, 60 + wide, 50 + high)
            page.show_pdf_page(place, plain, 0, rotate=turn)
            page.set_cropbox(place)
            page.set_rotation(turn)
        found = self.fields(doc)
        self.assertEqual(len(found), 24)
        for n in (2, 3, 4):
            self.assertEqual(found[f"Full name {n}"], found["Full name"])
            self.assertEqual(found[f"I agree {n}"], found["I agree"])
        answers = os.path.join(self.tmp, "answers.json")
        with open(answers, "w", encoding="utf-8") as f:
            json.dump({name: True if kind == "CheckBox" else "123456" if "Customer" in name else "Zoe" for name, (kind, _) in found.items()}, f)
        filled = self.run_tool("document.pdf.fill-form", {}, document=self.made, data=answers)
        with fitz.open(filled["path"]) as result:
            shown = [page.get_pixmap(dpi=72, colorspace=fitz.csGRAY) for page in result]
        empty = plain[0].get_pixmap(dpi=72, colorspace=fitz.csGRAY)
        ink = [sum(value < 128 for value in picture.samples) for picture in shown]
        self.assertGreater(min(ink), sum(value < 128 for value in empty.samples) + 100)
        for picture in shown[1:]:       # each looks the same as the page that is not turned
            different = sum(abs(a - b) > 128 for a, b in zip(picture.samples, shown[0].samples))
            self.assertLess(different, 150)

    def test_rows_without_a_line_at_the_edge_and_captions(self):
        def draw(page):
            for y in (40, 70, 100):
                page.draw_line((30, y), (370, y))
            page.draw_line((200, 40), (200, 100))
            for x, y, text in ((32, 49, "First name"), (202, 49, "Last name"), (32, 79, "Street"), (202, 79, "Town")):
                page.insert_text((x, y), text, fontsize=8)
        self.assertEqual(set(self.fields(form(draw))), {"First name", "Last name", "Street", "Town"})

    def test_a_signature_and_its_date_are_two_fields(self):
        def draw(page):
            page.draw_line((30, 100), (370, 100))
            page.draw_line((260, 88), (260, 100))
            page.insert_text((32, 110), "Your signature", fontsize=8)
            page.insert_text((262, 110), "Date", fontsize=8)
        self.assertEqual({name: box for name, (_, box) in self.fields(form(draw)).items()},
                         {"Your signature": [30, 82, 260, 100], "Date": [260, 82, 370, 100]})

    def test_what_is_not_there_to_fill_in_is_left_alone(self):
        def draw(page):
            page.insert_text((30, 40), "A heading on a rule", fontsize=14)
            page.draw_line((30, 44), (370, 44))
            page.insert_text((30, 70), "Chapter one .......................... 12")
            page.insert_text((30, 90), "underlined words")
            page.draw_line((30, 92), (112, 92))
            page.draw_rect((30, 120, 370, 140), fill=(0.1, 0.2, 0.5))
            for row in range(3):
                for column in range(3):
                    page.draw_rect((30 + column * 110, 160 + row * 20, 140 + column * 110, 180 + row * 20))
                    page.insert_text((34 + column * 110, 174 + row * 20), f"{row} and {column}")
        self.assertIn("found no line", self.fields(form(draw)))

    def test_squared_paper_is_not_a_form(self):
        def draw(page):
            page.insert_text((30, 20), "Squared paper")
            for n in range(60):
                page.draw_line((10 + n * 11, 30), (10 + n * 11, 679))
                page.draw_line((10, 30 + n * 11), (659, 30 + n * 11))
        self.assertIn("found no line", self.fields(form(draw, 700, 700)))

    def test_fields_that_are_there_stay(self):
        doc = form(sample)
        widget = fitz.Widget()
        widget.field_name, widget.field_type, widget.rect = "City", fitz.PDF_WIDGET_TYPE_TEXT, fitz.Rect(90, 34, 300, 52)
        doc[0].add_widget(widget)
        found = self.fields(doc)
        self.assertEqual(found["City"][1], [90, 34, 300, 52])       # no second field on that line, and no second name
        self.assertNotIn("Full name", found)
        self.assertIn("City 2", found)

    def test_a_signed_pdf_is_refused_but_rights_for_reader_are_not_a_signature(self):
        doc = form(sample)
        rights = doc.get_new_xref()
        doc.update_object(rights, "<</Type/Sig/Filter/Adobe.PPKLite>>")
        doc.xref_set_key(doc.pdf_catalog(), "Perms", f"<</UR3 {rights} 0 R>>")
        doc.xref_set_key(doc.pdf_catalog(), "AcroForm", "<</Fields[]/SigFlags 2>>")
        self.assertEqual(len(self.fields(doc)), 6)
        with fitz.open(self.made) as result:
            self.assertEqual(result.xref_get_key(result.pdf_catalog(), "Perms")[0], "null")
        doc.xref_set_key(doc.pdf_catalog(), "Perms", "null")
        field = doc.get_new_xref()
        doc.update_object(field, f"<</FT/Sig/T(Signature)/V {rights} 0 R>>")
        doc.xref_set_key(doc.pdf_catalog(), "AcroForm", f"<</Fields[{field} 0 R]/SigFlags 3>>")
        self.assertIn("signed", self.fields(doc))

    def test_pages_and_letter_size(self):
        doc = form(sample)
        doc.insert_pdf(form(sample))
        self.assertEqual(len(self.fields(doc, pages="2", font_size=9)), 6)
        with fitz.open(self.made) as result:
            self.assertEqual([len(list(page.widgets())) for page in result], [0, 6])
            self.assertEqual(next(result[1].widgets()).text_fontsize, 9)
        self.assertIn("not a list", self.fields(doc, pages="3"))

    def test_a_scan_is_refused_or_named(self):
        picture = form(sample)[0].get_pixmap(dpi=72)
        scan = form(lambda page: page.insert_image(page.rect, pixmap=picture))
        self.assertIn("scans", self.fields(scan))
        doc = form(sample)
        doc.insert_pdf(scan)
        self.fields(doc)
        self.assertIn("pages 2", self.props["warnings"][0])

    def test_the_same_form_gives_the_same_file(self):
        self.fields(form(sample))
        made = []
        for _ in range(2):
            again = self.run_tool("document.pdf.make-fillable", {}, document=os.path.join(self.tmp, "form.pdf"))
            with open(again["path"], "rb") as f:
                made.append(f.read())
        self.assertEqual(*made)


if __name__ == "__main__":
    unittest.main()
