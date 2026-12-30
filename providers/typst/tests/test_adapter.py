"""Provider tests for Typst adapter."""
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
import zipfile
import zlib
from unittest import mock

import typst

ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")
sys.path.insert(0, os.path.dirname(ADAPTER))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_crossword import CrosswordTests  # noqa: E402,F401


class TypstTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.txt = os.path.join(self.tmp, "note.txt")
        with open(self.txt, "w", encoding="utf-8") as f:
            f.write("= Hello\n\nTypeset cleanly into PDF.\n")
        self.data = os.path.join(self.tmp, "data.json")
        with open(self.data, "w", encoding="utf-8") as f:
            json.dump({"title": "Invoice #42", "client": "Studio ] @name", "total": "$500"}, f)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def call(self, *requests):
        lines = "".join(json.dumps({"jsonrpc": "2.0", "id": i, **r}) + "\n" for i, r in enumerate(requests))
        env = {**os.environ, "PYTHONUTF8": "1"}
        out = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=lines, capture_output=True, text=True,
                             encoding="utf-8", env=env).stdout
        return [json.loads(line) for line in out.splitlines()]

    def test_typeset_and_from_template(self):
        pdf1 = self.call({"method": "invoke", "params": {
            "capability": "document.generate.typeset@1", "settings": {"margin_mm": 20, "paper": "a4"},
            "inputs": {"text": {"path": self.txt, "format": "txt"}}, "output_dir": self.tmp,
        }})[0]["result"]["outputs"]["document"]
        with open(pdf1["path"], "rb") as f:
            self.assertTrue(f.read(5).startswith(b"%PDF-"))

        pdf2 = self.call({"method": "invoke", "params": {
            "capability": "document.generate.from-template@1", "settings": {"layout": "report", "title": "Report"},
            "inputs": {"data": {"path": self.data, "format": "json"}}, "output_dir": self.tmp,
        }})[0]["result"]["outputs"]["document"]
        with open(pdf2["path"], "rb") as f:
            self.assertTrue(f.read(5).startswith(b"%PDF-"))

    def test_right_to_left_text_starts_on_the_right(self):
        mark = "#box[#context [#metadata(here().position().x.pt()) <at>]]"
        hebrew, urdu, arabic = "שלום עולם " * 3, "یہ اردو ہے " * 3, "مرحبا بالعالم " * 3
        for text, side in ((hebrew, "right"), (urdu + " PDF", "right"), (arabic, "right"), ("Hello, a word of Hebrew: " + hebrew[:4], "left"),
                           ('#set par(justify: true) // a remark in English\n#link("https://example.com")[' + urdu + "]\n\n" + urdu, "right"),
                           ("2026", "left"), (hebrew + "`src/*.py` " + "Plain English words. " * 9, "left"),
                           (hebrew[:4] + '#text("Plain English words in a string")', "left"), (f'#text("{urdu}")', "right"),
                           (urdu + "\n```py\nfor name in names: print(name)\n```\n$ sum x_i dot alpha $\n", "right"), (f'{urdu} {urdu}\n\n#set text(lang: "en")\nHi', "left")):
            with self.subTest(text=text):
                with open(self.txt, "w", encoding="utf-8") as f:
                    f.write(text.rpartition("\n")[0] + "\n" + mark + text.rpartition("\n")[2])
                res = self.call({"method": "invoke", "params": {
                    "capability": "document.generate.typeset@1", "settings": {},
                    "inputs": {"text": {"path": self.txt, "format": "txt"}}, "output_dir": self.tmp}})[0]
                self.assertIn("result", res)
                at = json.loads(typst.query(os.path.join(self.tmp, "source.typ"), "<at>", field="value", one=True))
                self.assertAlmostEqual(at, 595.28 - 56.69 if side == "right" else 56.69, delta=1)

    def test_right_to_left_data_mirrors_the_template(self):
        for data, lang in (({"title": "رپورٹ", "نام": "چائے"}, "ur"), ({"title": "דוח", "שם": "תה"}, "he"),
                           ({"title": "گزارش", "نام": "علی"}, "fa"), ({"title": "تقرير", "rows": "علي وأحمد"}, "ar"),
                           ({"title": "Report", "subtitle": "تقرير كامل باللغة العربية عن الورشة الأسبوعية"}, "ar"),
                           ({"title": "דוח קיץ", "subtitle": "Detailed report and summary for the project"}, None),
                           ({"title": "Report", "name": "שלום"}, None)):
            with self.subTest(lang=lang):
                with open(self.data, "w", encoding="utf-8") as f:
                    json.dump(data, f)
                res = self.call({"method": "invoke", "params": {
                    "capability": "document.generate.from-template@1", "settings": {},
                    "inputs": {"data": {"path": self.data, "format": "json"}}, "output_dir": self.tmp}})[0]
                self.assertIn("result", res)
                with open(os.path.join(self.tmp, "template.typ"), encoding="utf-8") as f:
                    found = f.read()
                self.assertEqual("lang:" in found, bool(lang))
                self.assertIn(f'lang: "{lang}"' if lang else "size: 11pt", found)

    def test_numbers_in_right_to_left_data_are_not_turned_around(self):
        with open(self.data, "w", encoding="utf-8") as f:
            json.dump({"title": "رسید", "subtitle": "0300 1234567", "فون": "092 12345", "نام": "علی 2", "رقم": -5}, f)
        self.call({"method": "invoke", "params": {
            "capability": "document.generate.from-template@1", "settings": {},
            "inputs": {"data": {"path": self.data, "format": "json"}}, "output_dir": self.tmp}})
        with mock.patch.object(sys, "path", [os.path.dirname(ADAPTER), *sys.path]):
            import adapter
        with mock.patch.object(adapter.typst, "compile", return_value=b"") as compiled:
            adapter.from_template(self.data, {}, self.tmp)
        values = compiled.call_args.kwargs["sys_inputs"].values()
        self.assertEqual(compiled.call_args.kwargs["sys_inputs"]["1"], "\u20660300 1234567\u2069")
        self.assertIn("\u2066092 12345\u2069", values)
        self.assertIn("\u2066-5\u2069", values)
        self.assertIn("علی 2", values)

    def test_template_values_keep_their_json_spelling(self):
        with open(self.data, "w", encoding="utf-8") as f:
            json.dump({"paid": True, "void": False, "notes": None, "qty": 0, "who": "Ann"}, f)
        sys.path.insert(0, os.path.dirname(ADAPTER))
        import adapter
        with mock.patch.object(adapter.typst, "compile", return_value=b"%PDF-") as compile_pdf:
            adapter.from_template(self.data, {}, self.tmp)
        values = list(compile_pdf.call_args.kwargs["sys_inputs"].values())[1:]
        self.assertEqual(values, ["paid", "true", "void", "false", "notes", "", "qty", "0", "who", "Ann"])

    def markup(self, data):
        with open(self.data, "w", encoding="utf-8") as f:
            json.dump(data, f)
        sys.path.insert(0, os.path.dirname(ADAPTER))
        import adapter
        adapter.from_template(self.data, {}, self.tmp)      # a real run, so the markup has to be valid
        with mock.patch.object(adapter.typst, "compile", return_value=b"%PDF-") as compile_pdf:
            adapter.from_template(self.data, {}, self.tmp)
        with open(os.path.join(self.tmp, "template.typ"), encoding="utf-8") as f:
            return f.read(), list(compile_pdf.call_args.kwargs["sys_inputs"].values())[1:]

    def test_rows_become_a_table_with_one_column_per_name(self):
        rows = [{"item": "Logo", "price": 300}, {"item": "Icons", "note": "x ] #"}]
        cells = ["item", "price", "note", "Logo", "300", "", "Icons", "", "x ] #"]
        markup, values = self.markup(rows)
        self.assertEqual(values, cells)
        self.assertIn("#table(columns: 3,", markup)
        markup, values = self.markup({"title": "Invoice", "client": {"name": "Ann"}, "work": rows, "tags": ["a", "b"]})
        self.assertEqual(values, ["client", "name", "Ann", "work", *cells, "tags", '["a", "b"]'])
        self.assertEqual(markup.count("#table("), 3)

    def test_nothing_is_made_up_for_missing_data(self):
        for data in ({}, [], None):
            with self.assertRaisesRegex(ValueError, "empty"):
                self.markup(data)
        markup, values = self.markup({"title": "Only a title"})
        self.assertEqual((markup.count("#table("), values), (0, []))

    def test_byte_order_mark_is_ignored(self):
        for path, capability, port in ((self.txt, "typeset", "text"), (self.data, "from-template", "data")):
            with open(path, encoding="utf-8") as f:
                body = f.read()
            with open(path, "w", encoding="utf-8-sig") as f:
                f.write(body)
            res = self.call({"method": "invoke", "params": {
                "capability": f"document.generate.{capability}@1", "settings": {},
                "inputs": {port: {"path": path}}, "output_dir": self.tmp,
            }})[0]
            self.assertIn("result", res, res)
        with open(os.path.join(self.tmp, "source.typ"), encoding="utf-8") as f:
            self.assertNotIn("\ufeff", f.read())

    def test_files_saved_by_windows_programs(self):
        for encoding in ("utf-16", "cp1252"):
            with self.subTest(encoding=encoding):
                with open(self.txt, "w", encoding=encoding) as f:
                    f.write("= Café\n\nMünchen\n")
                with open(self.data, "w", encoding=encoding) as f:
                    f.write('{"title": "Café", "city": "München"}')
                typeset, filled = self.call(
                    {"method": "invoke", "params": {"capability": "document.generate.typeset@1", "settings": {},
                                                    "inputs": {"text": {"path": self.txt}}, "output_dir": self.tmp}},
                    {"method": "invoke", "params": {"capability": "document.generate.from-template@1", "settings": {},
                                                    "inputs": {"data": {"path": self.data}}, "output_dir": tempfile.mkdtemp(dir=self.tmp)}})
                self.assertIn("result", typeset, typeset)
                self.assertIn("result", filled, filled)
                with open(os.path.join(self.tmp, "source.typ"), encoding="utf-8") as f:
                    self.assertTrue(f.read().endswith("= Café\n\nMünchen\n"))


    def test_the_same_input_gives_the_same_pdf(self):
        for cap, port, path, fmt in (("document.generate.typeset@1", "text", self.txt, "txt"),
                                     ("document.generate.from-template@1", "data", self.data, "json")):
            with self.subTest(cap=cap):
                pdfs = []
                for _ in range(2):
                    reply = self.call({"method": "invoke", "params": {
                        "capability": cap, "settings": {}, "inputs": {port: {"path": path, "format": fmt}},
                        "output_dir": tempfile.mkdtemp(dir=self.tmp)}})[0]
                    with open(reply["result"]["outputs"]["document"]["path"], "rb") as f:
                        pdfs.append(f.read())
                self.assertEqual(pdfs[0], pdfs[1])
                self.assertNotIn(b"/CreationDate", pdfs[0])  # the time it was made, different every second


class CalendarTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.photos = os.path.join(self.tmp, "photos.zip")
        with zipfile.ZipFile(self.photos, "w") as archive:
            for name in ("10.png", "2.png", "1.png"):
                archive.writestr(name, self.dot(int(name.split(".")[0])))

    @staticmethod
    def dot(shade):
        """A picture of one pixel."""
        def chunk(kind, body):
            return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))
        return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
                + chunk(b"IDAT", zlib.compress(b"\0" + bytes([shade] * 3))) + chunk(b"IEND", b""))

    def calendar(self, events=None, **settings):
        inputs = {"photos": {"path": self.photos}}
        if events:
            inputs["events"] = {"path": os.path.join(self.tmp, "events.csv")}
            with open(inputs["events"]["path"], "w", encoding="utf-8") as f:
                f.write(events)
        line = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "document.generate.photo-calendar@1", "settings": settings, "inputs": inputs, "output_dir": tempfile.mkdtemp(dir=self.tmp)}}) + "\n"
        done = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=line, capture_output=True, text=True, encoding="utf-8")
        reply = json.loads(done.stdout)
        if "error" in reply:
            return reply["error"]["message"], None
        out = reply["result"]["outputs"]["document"]
        return out["path"], out["props"]

    def test_a_year_a_school_year_and_a_cover(self):
        path, props = self.calendar(year=2027)
        self.assertEqual((props["pages"], props["first"], props["last"], props["photos"]), (12, "2027-01", "2027-12", 3))
        with open(path, "rb") as f:
            body = f.read()
        self.assertTrue(body.startswith(b"%PDF"))
        self.assertEqual(len(re.findall(rb"/Type\s*/Page\b", body)) or 12, 12)
        with open(self.calendar(year=2027)[0], "rb") as f:
            self.assertEqual(f.read(), body)
        school = self.calendar(year=2027, first_month=9, months=10, cover=True, orientation="landscape", week_numbers=True)[1]
        self.assertEqual((school["pages"], school["first"], school["last"]), (11, "2027-09", "2028-06"))
        for language in ("de", "tr", "pl"):
            self.assertEqual(self.calendar(year=2028, months=2, language=language, paper="square")[1]["pages"], 2)

    def test_days_stand_under_the_right_weekday(self):
        import photo_calendar
        written = []
        with mock.patch.object(photo_calendar.typst, "compile", lambda path: written.append(open(path, encoding="utf-8").read()) or b"%PDF"):
            def page(**settings):
                photo_calendar.write(self.photos, "", {"year": 2027, "months": 1, **settings}, self.tmp, "")
                return re.findall(r'\[\]|(?<=, )"([^"]+)"\)', written[-1].split("#grid(")[-1])
            # The first of January 2027 is a Friday.
            sunday = page(first_month=1)
            self.assertEqual(sunday[:7], ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"])
            self.assertEqual(sunday[7:15], ["", "", "", "", "", "1", "2", "3"])
            monday = page(first_month=1, week_starts="monday")
            self.assertEqual(monday[7:14], ["", "", "", "", "1", "2", "3"])
            self.assertEqual([day for day in monday[7:] if day], [str(n) for n in range(1, 32)])
            numbered = page(first_month=1, week_starts="monday", week_numbers=True)
            self.assertEqual((numbered[8], numbered[16]), ("53", "1"))

    def test_events_birthdays_and_leap_days(self):
        import photo_calendar as p
        months = [(2027, m) for m in range(1, 13)]
        found = p._events("date,name,kind\n1990-05-12,Ada,birthday\n12-31,Party\n2027-08-20,Holidays\n2026-08-20,Old\n2000-02-29,Leo,birthday\n", 2027, months)
        self.assertEqual(found, {(2027, 5, 12): ["Ada (37)"], (2027, 12, 31): ["Party"], (2027, 8, 20): ["Holidays"], (2027, 2, 28): ["Leo (27)"]})
        self.assertEqual(self.calendar('date;name\n03-04;A "quoted" #name [x] \\\\ $1\n', year=2027, months=4)[1]["events"], 1)
        self.assertIn("row 2 of the events", self.calendar("date,name\n12.5.,x\n")[0])
        for end in ("\r\n", "\r"):          # as Excel saves a CSV, and a CSV for old Macs
            saved = f"date,name{end}2027-03-05,Mia{end}12-31,Party{end},{end}"
            self.assertEqual(p._events(saved, 2027, months), {(2027, 3, 5): ["Mia"], (2027, 12, 31): ["Party"]})
        self.assertIn("does not exist", self.calendar("04-31,x\n", year=2027)[0])
        leap = p._events("2000-02-29,Ada,birthday", 2027, [(2027, 2), (2028, 2)])
        self.assertEqual(leap, {(2027, 2, 28): ["Ada (27)"], (2028, 2, 29): ["Ada (28)"]})
        self.assertIn("does not exist", self.calendar("2027-02-29,x", year=2027)[0])
        self.assertIn("earlier start", self.calendar(year=9998, months=36)[0])

    def test_photos_are_taken_in_the_order_of_their_numbers(self):
        import photo_calendar
        folder = tempfile.mkdtemp(dir=self.tmp)
        shades = []
        for name in photo_calendar._photos(self.photos, folder):
            with open(os.path.join(folder, name), "rb") as f:
                shades.append(f.read())
        self.assertEqual(shades, [self.dot(n) for n in (1, 2, 10)])
        with zipfile.ZipFile(self.photos, "w") as archive:
            archive.writestr("a.txt", "x")
        self.assertIn("no photos", self.calendar()[0])
        with zipfile.ZipFile(self.photos, "w") as archive:
            archive.writestr("a.jpg", "not a picture")
        self.assertIn("a.jpg is not a JPEG", self.calendar()[0])


class FlipbookTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.frames = os.path.join(self.tmp, "frames.zip")
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def png(self, shade, wide=4, high=3):
        def chunk(kind, data):
            return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
        rows = b"".join(b"\0" + bytes([shade]) * wide for _ in range(high))
        return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", wide, high, 8, 0, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")

    def make(self, count, **settings):
        with zipfile.ZipFile(self.frames, "w") as archive:
            for n in range(count):
                archive.writestr(f"frame{n + 1}.png", self.png(n % 256))
        return self.run_it(settings)

    def run_it(self, settings):
        line = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {"capability": "document.generate.flipbook@1",
                           "settings": settings, "inputs": {"frames": {"path": self.frames}}, "output_dir": tempfile.mkdtemp(dir=self.tmp)}}) + "\n"
        done = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=line, capture_output=True, text=True, encoding="utf-8")
        reply = json.loads(done.stdout)
        return reply["error"]["message"] if "error" in reply else reply["result"]["outputs"]["document"]

    def test_leaves_fill_the_sheets(self):
        made = self.make(25)
        # 75 mm of picture in 4:3 is 56.25 mm high: 2 by 4 on upright A4, 2 by 3 on lying A4.
        self.assertEqual({key: made["props"][key] for key in ("pages", "leaves", "leaves_on_a_sheet", "leaf_mm")},
                         {"pages": 4, "leaves": 25, "leaves_on_a_sheet": 8, "leaf_mm": [95, 56.2]})
        with open(made["path"], "rb") as f:
            body = f.read()
        self.assertTrue(body.startswith(b"%PDF"))
        with open(self.make(25)["path"], "rb") as f:
            self.assertEqual(f.read(), body)
        self.assertEqual(self.make(25, title="A \"quoted\" #name [x]")["props"]["leaves"], 26)
        self.assertEqual(self.make(30, most_leaves=10)["props"]["leaves"], 10)

    def test_piles_are_in_order_after_cutting_all_sheets_together(self):
        import flipbook
        for leaves in (1, 7, 8, 9, 25, 48):
            sheets = flipbook._placed(leaves, 2, 4, "stack")
            piled = [sheet[place] for place in range(8) for sheet in sheets]
            self.assertEqual([leaf for leaf in piled if leaf is not None], list(range(leaves)))
            in_rows = [leaf for sheet in flipbook._placed(leaves, 2, 4, "rows") for leaf in sheet]
            self.assertEqual([leaf for leaf in in_rows if leaf is not None], list(range(leaves)))
            self.assertEqual(len(sheets), -(-leaves // 8))

    def test_pictures_at_even_distances_keep_both_ends(self):
        import flipbook
        self.assertEqual(flipbook._chosen(list(range(11)), 3), [0, 5, 10])
        self.assertEqual(flipbook._chosen([1, 2], 5), [1, 2])

    def test_shape_of_photos(self):
        import flipbook
        size = b"\xff\xc0\x00\x0b\x08" + struct.pack(">HH", 30, 40) + b"\x01\x01\x11\x00"
        exif = b"Exif\0\0MM\0*" + struct.pack(">IHHHIHHI", 8, 1, 0x0112, 3, 1, 6, 0, 0)
        for data, shape in ((b"\xff\xd8" + size, (40, 30)), (b"\xff\xd8\xff\xe1" + struct.pack(">H", len(exif) + 2) + exif + size, (30, 40))):
            path = os.path.join(self.tmp, "photo.jpg")
            with open(path, "wb") as f:
                f.write(data)
            self.assertEqual(flipbook._shape(path), shape)
        with open(path, "wb") as f:
            f.write(b"\xff\xd8\xff")
        with self.assertRaisesRegex(ValueError, "damaged"):
            flipbook._shape(path)

    def test_what_cannot_be_printed_is_explained(self):
        self.assertIn("at least two pictures", self.make(1))
        self.assertIn("does not fit on this paper", self.tall())
        self.assertIn("less than 20 mm", self.make(3, leaf_width=40, binding=30))

    def test_a_long_title_is_made_smaller_to_fit(self):
        import flipbook
        import typst
        source = os.path.join(self.tmp, "title.typ")
        heights = []
        for words in ("The jump", "A long title about a summer holiday in the mountains with everybody we know", "Donaudampfschifffahrtsgesellschaft"):
            with open(source, "w", encoding="utf-8") as f:
                f.write(f'{flipbook.FITTED}\n#context [#metadata(measure(block(width: 30mm, fitted("{words}", 30mm, 16mm, 13pt)))) <size>]')
            found = json.loads(typst.query(source, "<size>", field="value", one=True))
            heights.append(float(found["height"].removesuffix("pt")) * 25.4 / 72)
        self.assertLess(heights[0], 5)
        self.assertTrue(5 < heights[1] <= 16, heights)
        self.assertLess(heights[2], heights[0])
        self.assertEqual(self.make(5, title="word " * 60)["props"]["leaves"], 6)

    def tall(self):
        with zipfile.ZipFile(self.frames, "w") as archive:
            for n in range(3):
                archive.writestr(f"{n}.png", self.png(n, 2, 12))
        return self.run_it({})


if __name__ == "__main__":
    unittest.main()
