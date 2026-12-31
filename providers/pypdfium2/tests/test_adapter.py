"""Provider tests for pypdfium2 adapter."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")
SAMPLE_PDF = os.path.join(ROOT, "conformance", "fixtures", "document", "sample.pdf")

LOCK = b"/ID[<00><00>]/Encrypt<</Filter/Standard/V 1/R 2/P -4/O<" + b"00" * 32 + b">/U<" + b"00" * 32 + b">>>"


class Pypdfium2Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def call(self, *requests):
        lines = "".join(json.dumps({"jsonrpc": "2.0", "id": i, **r}) + "\n" for i, r in enumerate(requests))
        env = {**os.environ, "PYTHONUTF8": "1"}
        out = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=lines, capture_output=True, text=True,
                             encoding="utf-8", env=env).stdout
        return [json.loads(line) for line in out.splitlines()]

    def test_invalid_page_selection_never_extracts_the_entire_document(self):
        for pages in ("3", "2-1", "0", "1,3", "1-3", ",", "-"):
            with self.subTest(pages=pages):
                response = self.call({"method": "invoke", "params": {
                    "capability": "document.extract.text@1", "settings": {"pages": pages},
                    "inputs": {"document": {"path": SAMPLE_PDF, "format": "pdf"}}, "output_dir": self.tmp,
                }})[0]
                self.assertEqual(response["error"]["data"]["code"], "provider.failed")

    def test_pages_are_chosen_as_in_other_pdf_utilities(self):
        source, total = os.path.join(self.tmp, "five.pdf"), 5
        kids = b" ".join(b"%d 0 R" % (4 + 2 * n) for n in range(total))
        objects = [b"<</Type/Catalog/Pages 2 0 R>>", b"<</Type/Pages/Count %d/Kids[%s]>>" % (total, kids),
                   b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>"]
        for n in range(total):
            text = b"BT /F 10 Tf 20 100 Td (%d) Tj ET" % (n + 1)
            objects += [b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 200 200]/Contents %d 0 R/Resources<</Font<</F 3 0 R>>>>>>" % (5 + 2 * n),
                        b"<</Length %d>>stream\n%s\nendstream" % (len(text), text)]
        with open(source, "wb") as f:
            f.write(b"%PDF-1.7\n" + b"".join(b"%d 0 obj\n%s\nendobj\n" % item for item in enumerate(objects, 1))
                    + b"trailer<</Root 1 0 R/Size %d>>\n%%%%EOF" % (len(objects) + 1))
        chosen = {"١\u00a0-\u00a0۳": "123", "odd": "135", "even": "24", "l": "5", "4-l": "45", "2\u20133": "23", " 1 , 3 - 4 ": "134", "-2": "12", "4-": "45",
                  "Odd,2": "1352", "": "12345", "3,1": "31"}
        wrong = {"all": "cannot read", "1;2": "cannot read", "1 2": "cannot read", "one": "cannot read", "1,,2": "empty page",
                 "-": "cannot read", "9": "has 5 pages", "4-9": "has 5 pages", "3-2": "has 5 pages", "0": "has 5 pages"}
        replies = self.call(*({"method": "invoke", "params": {
            "capability": "document.extract.text@1", "settings": {"pages": pages},
            "inputs": {"document": {"path": source}}, "output_dir": tempfile.mkdtemp(dir=self.tmp)}} for pages in (*chosen, *wrong)))
        for (pages, expected), reply in zip({**chosen, **wrong}.items(), replies):
            with self.subTest(pages=pages):
                if pages in wrong:
                    self.assertIn(expected, reply["error"]["message"])
                    self.assertNotIn("int()", reply["error"]["message"])
                    continue
                with open(reply["result"]["outputs"]["text"]["path"], encoding="utf-8") as f:
                    self.assertEqual("".join(f.read().split()), expected)

    def text_of(self, page, crop=b""):
        source = os.path.join(self.tmp, "page.pdf")
        objects = [
            b"<</Type/Catalog/Pages 2 0 R>>", b"<</Type/Pages/Count 1/Kids[3 0 R]>>",
            b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 400 200]" + crop + b"/Contents 4 0 R/Resources<</Font<</F 5 0 R>>>>>>",
            b"<</Length %d>>stream\n%s\nendstream" % (len(page), page),
            b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>"]
        with open(source, "wb") as f:
            f.write(b"%PDF-1.7\n" + b"".join(b"%d 0 obj\n%s\nendobj\n" % item for item in enumerate(objects, 1))
                    + b"trailer<</Root 1 0 R/Size 6>>\n%%EOF")
        out = self.call({"method": "invoke", "params": {
            "capability": "document.extract.text@1", "settings": {},
            "inputs": {"document": {"path": source, "format": "pdf"}}, "output_dir": self.tmp}})[0]
        with open(out["result"]["outputs"]["text"]["path"], encoding="utf-8") as f:
            return f.read().strip()

    def test_table_cells_do_not_run_together(self):
        def row(y, first, second, third):       # as other tools write a table: one text block for each cell
            return b"".join(b"BT /F 10 Tf %d %d Td (%s) Tj ET\n" % (x, y, cell) for x, cell in ((20, first), (150, second), (250, third)))

        text = self.text_of(row(150, b"Name", b"Qty", b"Price") + row(121, b"Tea & milk", b"2", b"3.50")
                            + row(125, b"Long cell with", b"", b"").replace(b"125 Td", b"98 Td") + row(80, b"A", b"B", b"C"))
        for cells in ("Name Qty Price", "Tea & milk 2 3.50", "A B C"):
            self.assertIn(cells, " ".join(text.split()))

    def test_a_lowered_letter_does_not_split_its_word(self):
        self.assertEqual(self.text_of(b"BT /F 12 Tf 20 100 Td (a T) Tj -2.6 Ts (E) Tj 0 Ts (X b) Tj ET"), "a TEX b")

    def test_clipped_text_does_not_stop_table_cell_repair(self):
        rows = b"".join(b"BT /F 10 Tf %d %d Td (%s) Tj ET\n" % block for block in (
            (-200, 180, b"Outside"), (20, 150, b"Name"), (150, 150, b"Qty"), (250, 150, b"Price"),
            (20, 121, b"Tea & milk"), (150, 121, b"2"), (250, 121, b"3.50"), (20, 98, b"Long cell with"),
            (20, 80, b"A"), (150, 80, b"B"), (250, 80, b"C"),
        ))
        for crop, title, price in ((b"", "Name Qty Price", "3.50"), (b"/CropBox[0 0 253 200]", "Name Qty P", "3")):
            with self.subTest(crop=crop):
                text = " ".join(self.text_of(rows, crop).split())
                self.assertIn(title, text)
                self.assertIn(f"Tea & milk 2 {price} Long cell", text)
                self.assertTrue(text.endswith("A B C"))
                self.assertNotIn("Outside", text)

    def test_sideways_text_reads_like_upright_text(self):
        rows = b"".join(b"BT /F 10 Tf %d %d Td (%s) Tj ET\n" % block for block in (
            (20, 300, b"Item"), (80, 300, b"Price"), (140, 300, b"Stock"), (20, 280, b"Paint"), (80, 280, b"12.50"), (140, 280, b"40"),
            (20, 260, b"Brush"), (80, 260, b"3.20"), (140, 260, b"115"), (20, 240, b"Canvas"), (80, 240, b"18.00"), (140, 240, b"7"),
            (-100, 220, b"Outside")))
        up, down = b"0 1 -1 0 400 0 cm\n", b"0 -1 1 0 0 200 cm\n"        # which way the text runs on the stored page
        for turn, page in ((up, b"/Rotate 90"), (down, b"/Rotate 270"), (up, b""), (down, b""),
                           (up, b"/Rotate 90/CropBox[20 5 395 195]"), (down, b"/Rotate 270/CropBox[20 5 395 195]")):
            with self.subTest(turn=turn, page=page):
                self.assertEqual(self.text_of(turn + rows, page), "Item Price Stock\nPaint 12.50 40\nBrush 3.20 115\nCanvas 18.00 7")

    def test_the_rotation_of_the_page_does_not_mix_up_lines(self):
        lines = b"BT /F 10 Tf 12 TL 20 150 Td (One) Tj T* (Two) Tj T* (Three) Tj T* (Four) Tj ET\n"
        margin = b"BT /F 6 Tf 0 1 -1 0 390 20 Tm (note) Tj ET"
        for turn in (b"", b"-1 0 0 -1 400 200 cm\n"):
            for page in (b"", b"/Rotate 90", b"/Rotate 180", b"/Rotate 270"):
                with self.subTest(turn=turn, page=page):
                    self.assertEqual(self.text_of(turn + lines + margin, page), "One\nTwo\nThree\nFour\nnote")

    def test_render_shows_filled_form_values(self):
        # A one-page form whose only visible content is the field's appearance: a black box.
        source = os.path.join(self.tmp, "form.pdf")
        ink = b"0 g 0 0 80 80 re f"
        objects = [
            b"<</Type/Catalog/Pages 2 0 R/AcroForm<</Fields[4 0 R]>>>>",
            b"<</Type/Pages/Count 1/Kids[3 0 R]>>",
            b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 100 100]/Annots[4 0 R]>>",
            b"<</Type/Annot/Subtype/Widget/FT/Tx/T(name)/V(Ada)/F 4/Rect[10 10 90 90]/AP<</N 5 0 R>>>>",
            b"<</Type/XObject/Subtype/Form/BBox[0 0 80 80]/Length %d>>stream\n%s\nendstream" % (len(ink), ink),
        ]
        with open(source, "wb") as f:
            f.write(b"%PDF-1.7\n")
            offsets = []
            for number, body in enumerate(objects, 1):
                offsets.append(f.tell())
                f.write(b"%d 0 obj\n%s\nendobj\n" % (number, body))
            xref = f.tell()
            f.write(b"xref\n0 6\n0000000000 65535 f \n" + b"".join(b"%010d 00000 n \n" % o for o in offsets))
            f.write(b"trailer\n<</Size 6/Root 1 0 R>>\nstartxref\n%d\n%%%%EOF\n" % xref)
        img = self.call({"method": "invoke", "params": {
            "capability": "document.render.pages@1", "settings": {"dpi": 72},
            "inputs": {"document": {"path": source}}, "output_dir": self.tmp,
        }})[0]["result"]["outputs"]["image"]
        with Image.open(img["path"]) as rendered:
            self.assertEqual(rendered.getpixel((50, 50)), (0, 0, 0))

    def write_pdf(self, content, page=b"", trailer=b"", letters=b""):
        """A one-page PDF with the given drawing commands. letters says what the codes in the text stand for."""
        path = os.path.join(self.tmp, "drawn.pdf")
        objects = [
            b"<</Type/Catalog/Pages 2 0 R>>",
            b"<</Type/Pages/Kids[3 0 R]/Count 1>>",
            b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 400 400]%s/Contents 4 0 R/Resources<</Font<</F1 5 0 R>>>>>>" % page,
            b"<</Length %d>>stream\n%s\nendstream" % (len(content), content),
            b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica%s>>" % (
                b"/FirstChar 0/LastChar 255/Widths[%s]/ToUnicode 6 0 R" % (b"600 " * 256) if letters else b""),
        ]
        if letters:
            objects.append(b"<</Length %d>>stream\n%s\nendstream" % (len(letters), letters))
        with open(path, "wb") as f:
            f.write(b"%PDF-1.7\n" + b"".join(b"%d 0 obj\n%s\nendobj\n" % (n, body) for n, body in enumerate(objects, 1))
                    + b"trailer\n<</Root 1 0 R/Size 6%s>>\n%%%%EOF" % trailer)
        return path

    def read_line(self, line, notes=True, turned=False):
        """What is read from a page with this line, given from left to right. As in Chrome, letters have a note with their text."""
        codes = {}
        shapes = [codes.setdefault(letter, len(codes) + 65) for letter in line]
        draw = ["-1 0 0 -1 400 400 cm" if turned else "", "BT /F1 20 Tf 30 200 Td"]
        for letter, shape in zip(line, shapes):
            show = f"<{shape:02x}> Tj"
            draw.append(f"/Span<</ActualText<FEFF{ord(letter):04X}>>>BDC {show} EMC" if notes and letter.isalpha() else show)
        draw.append("ET")
        names = "\n".join(f"<{code:02x}> <{ord(letter):04x}>" for letter, code in codes.items())
        letters = ("/CIDInit /ProcSet findresource begin 12 dict begin begincmap\n"
                   "1 begincodespacerange <00> <ff> endcodespacerange\n"
                   f"{len(codes)} beginbfchar\n{names}\nendbfchar\nendcmap end end")
        source = self.write_pdf("\n".join(draw).encode(), page=b"/Rotate 180" if turned else b"", letters=letters.encode())
        out = self.call({"method": "invoke", "params": {
            "capability": "document.extract.text@1", "settings": {},
            "inputs": {"document": {"path": source}}, "output_dir": self.tmp}})[0]["result"]["outputs"]["text"]
        with open(out["path"], encoding="utf-8") as f:
            return f.read().strip()

    def test_reads_arabic_urdu_and_hebrew_words_from_the_right(self):
        for shown, read in (
            ("یلع دمحم", "محمد علی"),
            ("2024 رہش", "شہر 2024"),
            ("םולש", "שלום"),
            ("םוֹלשָ", "שָלוֹם"),
            ("Ali Khan", "Ali Khan"),
            ("ناخ 5, دمحم", "محمد 5, خان"),
        ):
            with self.subTest(read=read):
                self.assertEqual(self.read_line(shown), read)
                self.assertEqual(self.read_line(shown, turned=True), read)
                self.assertEqual(self.read_line(shown, notes=False), read)
                self.assertEqual(self.read_line(shown, notes=False, turned=True), read)

    def test_words_split_by_a_hyphen_stay_readable(self):
        source = self.write_pdf(b"BT /F1 12 Tf 72 300 Td (An exam-) Tj 0 -14 Td (ple, well-) Tj 0 -14 Td (known) Tj ET")
        out = self.call({"method": "invoke", "params": {
            "capability": "document.extract.text@1", "settings": {},
            "inputs": {"document": {"path": source}}, "output_dir": self.tmp,
        }})[0]["result"]["outputs"]["text"]
        with open(out["path"], "rb") as f:
            self.assertEqual(f.read(), b"An exam-\nple, well-\nknown\n")

    def test_locked_pdf_says_what_to_do(self):
        source = self.write_pdf(b"", trailer=LOCK)
        for cap in ("document.extract.text@1", "document.render.pages@1"):
            res = self.call({"method": "invoke", "params": {
                "capability": cap, "settings": {}, "inputs": {"document": {"path": source}}, "output_dir": self.tmp,
            }})[0]
            self.assertIn("document.pdf.decrypt", res.get("error", {}).get("message", ""), cap)

    def test_rendered_pages_keep_their_print_size(self):
        for fmt in ("png", "jpeg"):
            img = self.call({"method": "invoke", "params": {
                "capability": "document.render.pages@1", "settings": {"dpi": 300, "format": fmt},
                "inputs": {"document": {"path": SAMPLE_PDF}}, "output_dir": self.tmp,
            }})[0]["result"]["outputs"]["image"]
            with Image.open(img["path"]) as rendered:
                self.assertEqual([round(n) for n in rendered.info["dpi"]], [300, 300], fmt)

    def test_extracted_lines_end_with_a_single_newline(self):
        source = self.write_pdf(b"BT /F1 12 Tf 72 300 Td (Line one) Tj 0 -20 Td (Line two) Tj ET")
        out = self.call({"method": "invoke", "params": {
            "capability": "document.extract.text@1", "settings": {},
            "inputs": {"document": {"path": source, "format": "pdf"}}, "output_dir": self.tmp,
        }})[0]["result"]["outputs"]["text"]
        with open(out["path"], "rb") as f:
            self.assertEqual(f.read(), b"Line one\nLine two\n")

    def test_extract_text_and_render_pages(self):
        txt = self.call({"method": "invoke", "params": {
            "capability": "document.extract.text@1", "settings": {"pages": ""},
            "inputs": {"document": {"path": SAMPLE_PDF, "format": "pdf"}}, "output_dir": self.tmp,
        }})[0]["result"]["outputs"]["text"]
        with open(txt["path"], encoding="utf-8") as f:
            content = f.read()
        self.assertIn("CreativeWorkshop", content)

        img = self.call({"method": "invoke", "params": {
            "capability": "document.render.pages@1", "settings": {"page": 1, "dpi": 100, "format": "png"},
            "inputs": {"document": {"path": SAMPLE_PDF, "format": "pdf"}}, "output_dir": self.tmp,
        }})[0]["result"]["outputs"]["image"]
        self.assertGreater(img["props"]["width"], 100)
        self.assertGreater(img["props"]["height"], 100)

    def test_stacked_jpeg_over_the_size_limit_says_what_to_do(self):
        source = os.path.join(self.tmp, "long.pdf")
        pages = [Image.new("RGB", (10, 1000)) for _ in range(66)]
        pages[0].save(source, save_all=True, append_images=pages[1:], resolution=72)
        res = self.call({"method": "invoke", "params": {
            "capability": "document.render.pages@1", "settings": {"page": 0, "dpi": 72, "format": "jpeg"},
            "inputs": {"document": {"path": source}}, "output_dir": self.tmp,
        }})[0]
        self.assertIn("use format png", res["error"]["message"])


if __name__ == "__main__":
    unittest.main()
