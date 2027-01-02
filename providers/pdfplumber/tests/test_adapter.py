"""Provider tests for pdfplumber adapter."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")
TABLE_PDF = os.path.join(ROOT, "conformance", "fixtures", "document", "table.pdf")

sys.path.insert(0, os.path.dirname(ADAPTER))
import adapter  # noqa: E402

LOCK = b"/ID[<00><00>]/Encrypt<</Filter/Standard/V 1/R 2/P -4/O<" + b"00" * 32 + b">/U<" + b"00" * 32 + b">>>"


def write_pdf(path, cells):
    """One page of bordered cells: (x, y, width, height, text, quarter turns counterclockwise)."""
    draw = []
    for x, y, w, h, text, turns in cells:
        matrix, dx, dy = [("1 0 0 1", 5, 8), ("0 1 -1 0", 15, 5), ("-1 0 0 -1", w - 5, h - 8), ("0 -1 1 0", 22, h - 5)][turns]
        draw.append(f"{x} {y} {w} {h} re S")
        for i, line in enumerate(text.split("\n")):
            step = [(0, -11), (11, 0), (0, 11), (-11, 0)][turns]
            draw.append(f"BT /F 9 Tf {matrix} {x + dx + i * step[0]} {y + dy + i * step[1]} Tm ({line}) Tj ET")
    stream = "\n".join(draw)
    objects = ["<</Type/Catalog/Pages 2 0 R>>", "<</Type/Pages/Kids[3 0 R]/Count 1>>",
               "<</Type/Page/Parent 2 0 R/MediaBox[0 0 400 400]/Contents 4 0 R/Resources<</Font<</F 5 0 R>>>>>>",
               f"<</Length {len(stream)}>>stream\n{stream}\nendstream",
               "<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>"]
    data, offsets = "%PDF-1.4\n", []
    for number, body in enumerate(objects, 1):
        offsets.append(len(data))
        data += f"{number} 0 obj\n{body}\nendobj\n"
    table = "".join(f"{offset:010} 00000 n \n" for offset in offsets)
    data += f"xref\n0 6\n0000000000 65535 f \n{table}trailer<</Size 6/Root 1 0 R>>\nstartxref\n{len(data)}\n%%EOF"
    with open(path, "w", encoding="latin-1", newline="") as f:
        f.write(data)


class PdfplumberTests(unittest.TestCase):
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

    def write_pdf(self, content, page=b"", trailer=b"", letters=b""):
        """A one-page PDF with the given drawing commands. letters says what the codes in the text stand for."""
        path = os.path.join(self.tmp, "drawn.pdf")
        font = (b"Letters/ToUnicode 6 0 R/FirstChar 0/LastChar 255/Widths[%s]/FontDescriptor<</Type/FontDescriptor"
                b"/FontName/Letters/Flags 4/FontBBox[0 -200 600 800]/Ascent 800/Descent -200>>" % (b"600 " * 256))
        objects = [
            b"<</Type/Catalog/Pages 2 0 R>>",
            b"<</Type/Pages/Kids[3 0 R]/Count 1>>",
            b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 400 400]%s/Contents 4 0 R/Resources<</Font<</F1 5 0 R>>>>>>" % page,
            b"<</Length %d>>stream\n%s\nendstream" % (len(content), content),
            b"<</Type/Font/Subtype/Type1/BaseFont/%s>>" % (font if letters else b"Helvetica"),
        ]
        if letters:
            objects.append(b"<</Length %d>>stream\n%s\nendstream" % (len(letters), letters))
        with open(path, "wb") as f:
            f.write(b"%PDF-1.7\n" + b"".join(b"%d 0 obj\n%s\nendobj\n" % (n, body) for n, body in enumerate(objects, 1))
                    + b"trailer\n<</Root 1 0 R/Size 6%s>>\n%%%%EOF" % trailer)
        return path

    def rows(self, path):
        out = adapter.extract_tables(path, {}, self.tmp)["tables"]
        with open(out["path"], encoding="utf-8") as f:
            return [table["rows"] for table in json.load(f)["tables"]]

    def regions(self, path, **settings):
        reply = self.call({"method": "invoke", "params": {
            "capability": "document.extract.regions@1", "settings": settings,
            "inputs": {"document": {"path": path}}, "output_dir": self.tmp,
        }})[0]
        if "error" in reply:
            raise ValueError(reply["error"]["message"])
        output = reply["result"]["outputs"]["report"]
        with open(output["path"], "rb") as f:
            raw = f.read()
        data = json.loads(raw)
        self.assertEqual(output["props"]["pages"], len(data["pages"]))
        return data, raw

    def test_regions_read_borderless_fields_without_unrelated_text(self):
        path = self.write_pdf(b"BT /F1 10 Tf 310 350 Td (INV-001) Tj ET "
                              b"BT /F1 10 Tf 310.2 350 Td (INV-001) Tj ET "
                              b"BT /F1 10 Tf 30 330 Td (Avery) Tj 0 -14 Td (Park Road) Tj ET "
                              b"BT /F1 10 Tf 40 200 Td (Private note) Tj ET")
        layout = "Invoice ID=65,0,100,25 | Ship to=0,0,50,25 | Total=50,80,100,100"
        with open(path, "rb") as f:
            original = f.read()
        data, raw = self.regions(path, regions=layout)
        self.assertEqual(data["pages"], [{"page": 1, "fields": {
            "Invoice ID": "INV-001", "Ship to": "Avery\nPark Road", "Total": ""}}])
        self.assertEqual(data["pages_without_text"], [])
        self.assertNotIn(b"Private note", raw)
        self.assertEqual(self.regions(path, regions=layout)[1], raw)
        with open(path, "rb") as f:
            self.assertEqual(f.read(), original)

    def test_regions_measure_from_the_visible_crop_after_rotation(self):
        # The letter lies near the top left of an asymmetric crop, away from the sheet edges.
        content = b"BT /F1 9 Tf 105 289 Td (A) Tj ET BT /F1 9 Tf 40 360 Td (Outside) Tj ET"
        layout = "TL=0,0,10,10 | TR=90,0,100,10 | BR=90,90,100,100 | BL=0,90,10,100 | all=0,0,100,100"
        for angle, corner in [(0, "TL"), (90, "TR"), (180, "BR"), (270, "BL")]:
            with self.subTest(rotation=angle):
                path = self.write_pdf(content, page=b"/CropBox[100 50 300 300]/Rotate %d" % angle)
                data, _ = self.regions(path, regions=layout)
                fields = data["pages"][0]["fields"]
                self.assertEqual({k: v for k, v in fields.items() if v}, {corner: "A", "all": "A"})

    def test_regions_keep_page_numbers_and_first_selection_order(self):
        path = os.path.join(os.path.dirname(TABLE_PDF), "sample.pdf")
        data, _ = self.regions(path, pages="l,1-2,odd")
        self.assertEqual([p["page"] for p in data["pages"]], [2, 1])
        first, second = [p["fields"] for p in data["pages"]]
        self.assertIn("Second page sample text.", first["header"])
        self.assertIn("Page one sample text.", second["header"])
        self.assertEqual(first["footer"], "")

    def test_regions_distinguish_empty_fields_from_an_image_only_page(self):
        scan = os.path.join(os.path.dirname(TABLE_PDF), "scan.pdf")
        for path, missing in [(scan, [1]), (TABLE_PDF, [])]:
            data, _ = self.regions(path, regions="signature=0,95,100,100")
            self.assertEqual(data["pages_without_text"], missing)
            self.assertEqual(data["pages"][0]["fields"], {"signature": ""})

    def test_regions_assign_adjacent_fields_by_character_centre(self):
        path = self.write_pdf(b"BT /F1 10 Tf 196 200 Td (AB) Tj ET")
        data, _ = self.regions(path, regions="left=0,0,50,100 | right=50,0,100,100")
        self.assertEqual(data["pages"][0]["fields"], {"left": "A", "right": "B"})

    def test_regions_reject_bad_layouts_before_creating_a_report(self):
        for spec in ("", "=0,0,100,50", "x=0,0,10", "x=0,0,10,5| x=10,0,20,5",
                     "x=-1,0,100,100", "x=0,0,50,101", "x=0,20,50,20", "x=80,0,60,100",
                     "x=nan,0,100,100", "x=0,0,inf,100"):
            with self.subTest(spec=spec), self.assertRaises(ValueError):
                adapter.extract_regions(TABLE_PDF, {"regions": spec}, self.tmp)
        with self.assertRaisesRegex(ValueError, "out of range"):
            self.regions(TABLE_PDF, pages="3")
        with self.assertRaisesRegex(ValueError, "decrypt"):
            self.regions(self.write_pdf(b"", trailer=LOCK))
        self.assertFalse(os.path.exists(os.path.join(self.tmp, "regions.json")))

    def test_bold_text_drawn_twice_is_read_once(self):
        grid = b"".join(b"%d 100 m %d 160 l S " % (x, x) for x in (50, 150, 250))
        grid += b"".join(b"50 %d m 250 %d l S " % (y, y) for y in (100, 130, 160))
        words = ((60, 140, b"Till"), (160, 140, b"Total"), (60, 110, b"Allie"), (160, 110, b"1100"))
        text = b"".join(b"BT /F1 9 Tf %.2f %d Td (%s) Tj ET " % (x + shift, y, word)
                        for x, y, word in words for shift in ((0, .4) if y == 140 else (0,)))
        narrow = text.replace(b"9 Tf 60.00 110", b"9 Tf 40 Tz 60.00 110")
        self.assertEqual(self.rows(self.write_pdf(grid + narrow)), [[["Till", "Total"], ["Allie", "1100"]]])
        upright = self.write_pdf(grid + text)
        self.assertEqual(self.rows(upright), [[["Till", "Total"], ["Allie", "1100"]]])
        sideways = self.write_pdf(b"0 1 -1 0 400 0 cm " + grid + text, b"/Rotate 90")
        self.assertEqual(self.rows(sideways), [[["Till", "Total"], ["Allie", "1100"]]])

    def test_locked_pdf_says_what_to_do(self):
        with self.assertRaisesRegex(ValueError, "document.pdf.decrypt"):
            adapter.extract_tables(self.write_pdf(b"", trailer=LOCK), {}, self.tmp)

    def test_rejects_empty_page_in_nonempty_selection(self):
        response = self.call({"method": "invoke", "params": {
            "capability": "document.extract.tables@1", "settings": {"pages": "1,,1"},
            "inputs": {"document": {"path": TABLE_PDF}}, "output_dir": self.tmp,
        }})[0]
        self.assertIn("empty page", response["error"]["message"])

    def test_extracts_tables_as_json_and_csv(self):
        res_json = self.call({"method": "invoke", "params": {
            "capability": "document.extract.tables@1", "settings": {"format": "json", "pages": ""},
            "inputs": {"document": {"path": TABLE_PDF, "format": "pdf"}}, "output_dir": tempfile.mkdtemp(dir=self.tmp),
        }})[0]["result"]["outputs"]["tables"]
        self.assertGreaterEqual(res_json["props"]["table_count"], 1)
        with open(res_json["path"], encoding="utf-8") as f:
            data = json.load(f)
        self.assertIn("Blur", json.dumps(data))

        res_csv = self.call({"method": "invoke", "params": {
            "capability": "document.extract.tables@1", "settings": {"format": "csv", "pages": "1"},
            "inputs": {"document": {"path": TABLE_PDF, "format": "pdf"}}, "output_dir": tempfile.mkdtemp(dir=self.tmp),
        }})[0]["result"]["outputs"]["tables"]
        self.assertEqual(res_csv["format"], "csv")
        with open(res_csv["path"], encoding="utf-8") as f:
            self.assertIn("Blur", f.read())

    def test_accepts_open_ended_page_ranges(self):
        for pages in ("1-", "-1"):
            response = self.call({"method": "invoke", "params": {
                "capability": "document.extract.tables@1", "settings": {"pages": pages},
                "inputs": {"document": {"path": TABLE_PDF}}, "output_dir": tempfile.mkdtemp(dir=self.tmp),
            }})[0]
            self.assertGreaterEqual(response["result"]["outputs"]["tables"]["props"]["table_count"], 1, pages)

    def test_pages_are_chosen_as_in_other_pdf_utilities(self):
        for pages, expected in (("١\u00a0-\u00a0۳", [1, 2, 3]), ("odd", [1, 3, 5]), ("even", [2, 4]), ("l", [5]), ("4-l", [4, 5]), ("2\u20133", [2, 3]),
                                (" 1 , 3 - 4 ", [1, 3, 4]), ("Odd,2", [1, 3, 5, 2]), ("", [1, 2, 3, 4, 5]), (None, [1, 2, 3, 4, 5])):
            with self.subTest(pages=pages):
                self.assertEqual(adapter._parse_pages(pages, 5), expected)
        for pages in ("all", "1;2", "1 2", "one", "1,,2", "-"):
            with self.subTest(pages=pages), self.assertRaisesRegex(ValueError, "(cannot read|empty page) .* such as 1,3-5"):
                adapter._parse_pages(pages, 5)
        for pages in ("9", "4-9", "3-2", "0"):
            with self.subTest(pages=pages), self.assertRaisesRegex(ValueError, "this PDF has 5 pages"):
                adapter._parse_pages(pages, 5)
        with self.assertRaisesRegex(ValueError, "matches no page: this PDF has 1 page$"):
            adapter._parse_pages("even", 1)

    def test_open_ended_ranges_select_only_requested_pages(self):
        self.assertEqual(adapter._parse_pages("-2", 5), [1, 2])
        self.assertEqual(adapter._parse_pages("3-", 5), [3, 4, 5])
        self.assertEqual(adapter._parse_pages("4-, -2", 5), [4, 5, 1, 2])
        for pages in ("0-", "-0", "6-", "-6"):
            with self.subTest(pages=pages), self.assertRaises(ValueError):
                adapter._parse_pages(pages, 5)

    def tables(self, cells):
        path = os.path.join(self.tmp, "in.pdf")
        write_pdf(path, cells)
        out = adapter.extract_tables(path, {"format": "json"}, self.tmp)["tables"]
        with open(out["path"], encoding="utf-8") as f:
            return [table["rows"] for table in json.load(f)["tables"]]

    def test_reads_sideways_headings(self):
        for turns in (1, 3):
            with self.subTest(turns=turns):
                cells = [(40 + 100 * c, 200, 100, 80, text, turns) for c, text in enumerate(("Product", "Unit price\nper box"))]
                cells += [(40 + 100 * c, 170 - 30 * r, 100, 30, f"r{r}c{c}", 0) for r in range(2) for c in range(2)]
                self.assertEqual(self.tables(cells), [[["Product", "Unit price\nper box"], ["r0c0", "r0c1"], ["r1c0", "r1c1"]]])

    def test_reads_whole_table_turned_sideways(self):
        expected = [[f"Row {r}", f"Qty {r}", "" if r == 1 else f"Cost {r}"] for r in range(4)]
        place = {1: lambda r, c: (40 + 40 * r, 40 + 100 * c, 40, 100),
                 2: lambda r, c: (240 - 100 * c, 40 + 40 * r, 100, 40),
                 3: lambda r, c: (160 - 40 * r, 240 - 100 * c, 40, 100)}
        for turns, box in place.items():
            with self.subTest(turns=turns):
                cells = [(*box(r, c), expected[r][c], turns) for r in range(4) for c in range(3)]
                self.assertEqual(self.tables(cells), [expected])

    def test_upright_table_is_read_as_the_library_reads_it(self):
        with adapter.pdfplumber.open(TABLE_PDF) as pdf:
            for page in pdf.pages:
                self.assertEqual([adapter._table_rows(t) for t in page.find_tables()], page.extract_tables())

    def multilingual_pdf(self, *rows, from_the_right=True):
        """Build a PDF whose cells show this text, given from left to right."""
        codes = {}
        draw = []
        for r, row in enumerate(rows):
            for c, cell in enumerate(row):
                x, y = 20 + 180 * c, 300 - 60 * r
                draw.append(f"{x} {y} 180 60 re S")
                for i, line in enumerate(cell.split("\n")):
                    # Numbers often come from another font, and are not as high as the letters.
                    sizes = [14 if letter.isdigit() else 9 for letter in line]
                    left = x + 175 - 0.6 * sum(sizes) if from_the_right else x + 5
                    draw.append(f"BT 1 0 0 1 {left:.2f} {y + 40 - 14 * i} Tm")
                    for letter, size in zip(line, sizes):
                        code = codes.setdefault(letter, len(codes) + 65)
                        draw.append(f"/F1 {size} Tf <{code:02x}> Tj")
                    draw.append("ET")
        names = "\n".join(f"<{code:02x}> <{letter.encode('utf-16-be').hex()}>" for letter, code in codes.items())
        letters = ("/CIDInit /ProcSet findresource begin 12 dict begin begincmap\n1 begincodespacerange <00> <ff> endcodespacerange\n"
                   f"{len(codes)} beginbfchar\n{names}\nendbfchar\nendcmap end end")
        return self.write_pdf("\n".join(draw).encode(), letters=letters.encode())

    def seen(self, *rows, from_the_right=True):
        return self.rows(self.multilingual_pdf(*rows, from_the_right=from_the_right))[0]

    def test_regions_keep_urdu_names_and_numbers_in_reading_order(self):
        path = self.multilingual_pdf(["یلع دمحم", "2024 روہال"], ["1250", "x"])
        data, _ = self.regions(path, regions="نام=0,10,50,25 | City=50,10,100,25")
        self.assertEqual(data["pages"][0]["fields"], {"نام": "محمد علی", "City": "لاہور 2024"})

    def test_regions_ignore_text_outside_crop_and_reject_disjoint_crop(self):
        content = b"BT /F1 10 Tf 15 375 Td (Outside) Tj ET"
        path = self.write_pdf(content, page=b"/CropBox[50 50 350 350]")
        data, _ = self.regions(path)
        self.assertEqual(data["pages_without_text"], [1])
        self.assertEqual(data["pages"][0]["fields"], {"header": "", "footer": ""})
        with self.assertRaisesRegex(ValueError, "page 1.*visible area"):
            self.regions(self.write_pdf(content, page=b"/CropBox[500 500 600 600]"))

    def test_reads_arabic_urdu_and_hebrew_from_the_right(self):
        for typed, shown in (
            ("محمد علی", "یلع دمحم"),
            ("שלום עולם", "םלוע םולש"),
            ("لاہور 2024", "2024 روہال"),
            ("قیمت 1,500 روپے", "ےپور 1,500 تمیق"),
            ("تاریخ 01/02/2024 ہے", "ےہ 01/02/2024 خیرات"),
            ("محمد Ali Khan خان", "ناخ Ali Khan دمحم"),
            ("(رقم)", "(مقر)"),
            ("فون 0300-1234567", "1234567-0300 نوف"),
            ("מחיר 12.5%", "12.5% ריחמ"),
            ("کل 3x", "3x لک"),
            ("ماڈل iPhone 15", "iPhone 15 لڈام"),
        ):
            with self.subTest(typed=typed):
                self.assertEqual(self.seen([shown, "ریدم"], ["1250", "x"]), [[typed, "مدیر"], ["1250", "x"]])

    def test_uses_the_notes_about_letters_that_a_font_puts_together(self):
        grid = "50 100 m 50 160 l S 150 100 m 150 160 l S 250 100 m 250 160 l S 50 100 m 250 100 l S 50 130 m 250 130 l S 50 160 m 250 160 l S"
        # Noto Nastaliq draws a letter from dots and a body. The font names neither, but a note tells the letter.
        shapes = " ".join(f"/Span<</ActualText<FEFF{ord(letter):04X}>>>BDC <41> Tj 0 {rise} Td <42> Tj EMC 5.4 0 Td"
                          for letter, rise in (("ی", 0), ("ل", 0), ("ع", 1)))
        text = f"BT /F1 9 Tf 60 140 Td {shapes} ET BT /F1 9 Tf 160 140 Td <43> Tj ET BT /F1 9 Tf 60 110 Td <43> Tj ET"
        names = ("/CIDInit /ProcSet findresource begin 12 dict begin begincmap\n1 begincodespacerange <00> <ff> endcodespacerange\n"
                 "3 beginbfchar\n<41> <0000>\n<42> <0000>\n<43> <0035>\nendbfchar\nendcmap end end")
        self.assertEqual(self.rows(self.write_pdf(f"{grid} {text}".encode(), letters=names.encode())),
                         [[["علی", "5"], ["5", ""]]])

    def test_a_note_about_letters_in_two_cells_does_not_join_them(self):
        grid = "50 100 m 50 160 l S 150 100 m 150 160 l S 250 100 m 250 160 l S 50 100 m 250 100 l S 50 130 m 250 130 l S 50 160 m 250 160 l S"
        text = "BT /F1 9 Tf /Span<</ActualText<FEFF0628>>>BDC 60 140 Td <41> Tj 100 0 Td <42> Tj EMC ET"
        names = ("/CIDInit /ProcSet findresource begin 12 dict begin begincmap\n1 begincodespacerange <00> <ff> endcodespacerange\n"
                 "2 beginbfchar\n<41> <0627>\n<42> <062c>\nendbfchar\nendcmap end end")
        self.assertEqual(self.rows(self.write_pdf(f"{grid} {text}".encode(), letters=names.encode())), [[["ا", "ج"], ["", ""]]])

        # Two ordinary glyphs can be closer than their height on opposite sides of the rule at x=150.
        for note in ("0628", "0627062C"):
            nearby = f"BT /F1 9 Tf /Span<</ActualText<FEFF{note}>>>BDC 143 140 Td <41> Tj 9 0 Td <42> Tj EMC ET"
            self.assertEqual(self.rows(self.write_pdf(f"{grid} {nearby}".encode(), letters=names.encode())), [[["ا", "ج"], ["", ""]]])

    def test_english_words_in_brackets_stay_together(self):
        self.assertEqual(self.seen(["Word (2019) ریدم", "5"]), [["مدیر Word (2019)", "5"]])

    def test_reads_the_shapes_of_arabic_letters_as_letters(self):
        self.assertEqual(self.seen(["ﻢﻗر", "ﻻ"], ["ﯽﻠﻋ\nمﺎﻧ", "ﬁ"]), [["رقم", "لا"], ["علی\nنام", "fi"]])

    def test_reads_brackets_that_are_stored_as_typed(self):
        self.assertEqual(self.seen([")مقر(", "5"]), [["(رقم)", "5"]])

    def test_reads_arabic_words_in_a_left_to_right_table(self):
        self.assertEqual(self.seen(["Name is دمحم here (5)", "Area دمحم"], ["Total: دمحم.", "1. دمحم"], ["12.5% دمحم", "10 - 20 دمحم"],
                                   from_the_right=False),
                         [["Name is محمد here (5)", "Area محمد"], ["Total: محمد.", "1. محمد"], ["12.5% محمد", "10 - 20 محمد"]])

    def test_leaves_lines_without_arabic_letters_as_they_are(self):
        self.assertEqual(self.seen(["دمحم\n+92 300 1234567", "تمیق\n-5.00"], ["دمحم\nOffice Ltd.", "لک\n10 - 20"]),
                         [["محمد\n+92 300 1234567", "قیمت\n-5.00"], ["محمد\nOffice Ltd.", "کل\n10 - 20"]])

    def test_reads_arabic_digits_with_their_signs(self):
        self.assertEqual(self.seen(["\u066a\u0665\u0660 \u0645\u0635\u062e", "x"], ["1", "2"])[0][0],
                         "\u062e\u0635\u0645 \u0665\u0660\u066a")
        self.assertEqual("".join(adapter._from_the_right("\u0665\u0660\u066a")), "\u066a\u0665\u0660")

    def letter(self, text, x0, x1, y=0, size=10):
        return {"text": text, "x0": x0, "x1": x1, "top": -y - 0.8 * size, "bottom": -y + 0.2 * size, "matrix": (1, 0, 0, 1, x0, y)}

    def test_small_raised_numbers_stay_in_their_line(self):
        chars = [self.letter("2", 0, 3, 4, 6), self.letter("m", 3, 9), self.letter("ه", 14, 20)]
        self.assertEqual(adapter._right_to_left_text(chars, True), "ه 2m")
        lines = [self.letter("س", 0, 20, 0, 20), self.letter("ع", 0, 6, -8, 6), self.letter("خ", 0, 6, -15, 6)]
        self.assertEqual(adapter._right_to_left_text(lines, True), "س\nع\nخ")

    def test_gaps_and_signs_between_letters(self):
        blank = [self.letter("ب", 0, 5), self.letter("", 5, 10), self.letter("ا", 10, 15)]
        self.assertEqual(adapter._right_to_left_text(blank, True), "ا ب")
        wide = [self.letter("ب", 0, 5), self.letter("\u064e", 5, 9), self.letter("ا", 9, 15)]
        self.assertEqual(adapter._right_to_left_text(wide, True).replace("\u064e", ""), "اب")
        self.assertEqual(adapter._right_to_left_text([self.letter("ب", 0, 5), self.letter("\ufe7c", 2, 3)], True), "ب\u0651")

    def test_vowel_signs_follow_their_letter(self):
        chars = [self.letter(*char) for char in (("ل", 0, 5), ("ك", 5, 10), ("\u064f", 7, 7), ("ك\u064f", 8, 8), ("\u064e", 2, 2))]
        self.assertEqual(adapter._right_to_left_text(chars, True), "ك\u064fك\u064fل\u064e")
        chars = [{**char, "text": "ك\u064f"} if char["x0"] == 5 else char for char in chars if len(char["text"]) == 2 or char["x1"] > char["x0"]]
        self.assertEqual(adapter._right_to_left_text(chars, True), "ك\u064fل")

    def test_rejects_range_with_no_numbers(self):
        response = self.call({"method": "invoke", "params": {
            "capability": "document.extract.tables@1", "settings": {"pages": "-"},
            "inputs": {"document": {"path": TABLE_PDF}}, "output_dir": self.tmp,
        }})[0]
        self.assertIn("page range '-'", response["error"]["message"])


if __name__ == "__main__":
    unittest.main()
