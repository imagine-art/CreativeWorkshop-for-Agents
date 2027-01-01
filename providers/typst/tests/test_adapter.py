"""Provider tests for Typst adapter."""
import base64
import io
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
from PIL import Image, ImageCms, ImageStat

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

    def test_events_that_do_not_fit_into_a_day_are_refused(self):
        long = "".join(f"08-31,{name} Ann arrived for a surprise birthday party\n" for name in ("Alpha", "Bravo", "Delta"))
        august = {"year": 2027, "first_month": 8, "months": 1}
        for events, settings in ((long, {"week_starts": "monday"}),                     # three names, but six lines
                                 ("2027-08-31,Ann\n08-31,Bob\n1990-08-31,Cleo,birthday\n08-31,Dan\n", {}),
                                 ("08-31,Ann\n" * 2, {"paper": "square"}),              # its boxes are lower
                                 ("08-31,Peggy\n" * 8, {"paper": "a5", "orientation": "landscape"}),     # would touch the line below
                                 ("08-31,Weihnachtsfeierlichkeiten\n", {"orientation": "landscape"})):     # wider than its box
            with self.subTest(events=events, **settings):
                self.assertIn("the events on 2027-08-31 do not fit", self.calendar(events, **august, **settings)[0])
        self.assertEqual(self.calendar("08-31,Ann\n", **august, paper="square")[1]["events"], 1)
        self.assertEqual(self.calendar("08-31,Weihnachtsfeier\n", **august, orientation="landscape")[1]["events"], 1)
        self.assertEqual(self.calendar(long, year=2027, months=7)[1]["events"], 0)      # a month that is not printed

    def test_every_event_is_printed_completely(self):
        import photo_calendar
        light = []

        def draw(path, compile_=typst.compile):
            light.append(ImageStat.Stat(Image.open(io.BytesIO(compile_(path, format="png", ppi=200))).convert("L")).sum[0])
            return b"%PDF"

        with mock.patch.object(photo_calendar.typst, "compile", draw):
            for most, settings in ((3, {}), (8, {"orientation": "landscape"})):
                light.clear()
                for count in range(most + 1):
                    photo_calendar.write(self.photos, "08-31,Peggy\n" * count, {"year": 2027, "first_month": 8, "months": 1, **settings}, self.tmp, "")
                ink = [less - more for less, more in zip(light, light[1:])]
                for name in ink:            # every name darkens the page as much as the first
                    self.assertAlmostEqual(name / ink[0], 1, delta=0.02)

    def test_letters_that_reach_below_their_box_are_not_cut_off(self):
        import photo_calendar
        source, light = os.path.join(self.tmp, "day.typ"), []
        for height in (26, 60):         # Some alphabets go deeper than Latin letters. Here a large g does.
            with open(source, "w", encoding="utf-8") as f:
                f.write(f'#set page(width: 60pt, height: 80pt, margin: 5pt)\n{photo_calendar.DAY}\n#box(height: {height}pt, day("")[#text(size: 30pt, "g")])')
            light.append(ImageStat.Stat(Image.open(io.BytesIO(typst.compile(source, format="png"))).convert("L")).sum[0])
        self.assertEqual(*light)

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
        with zipfile.ZipFile(self.photos, "w") as archive:
            archive.writestr("a.png", self.dot(1)[:40])
        self.assertIn("failed to decode image", self.calendar()[0])


def gray(png):
    """The brightness of every pixel of a PNG typst made, row by row, 0 for black and 255 for white."""
    width, height, _depth, kind = struct.unpack(">IIBB", png[16:26])
    step, data, at = {0: 1, 2: 3, 4: 2, 6: 4}[kind], b"", 8
    while at < len(png):
        size, name = struct.unpack(">I4s", png[at:at + 8])
        data += png[at + 8:at + 8 + size] if name == b"IDAT" else b""
        at += 12 + size
    data, stride, rows, above = zlib.decompress(data), width * step, [], bytearray(width * step)
    for y in range(height):
        method, line = data[y * (stride + 1)], bytearray(data[y * (stride + 1) + 1:(y + 1) * (stride + 1)])
        for x in range(stride):
            a, b, c = (line[x - step] if x >= step else 0), above[x], (above[x - step] if x >= step else 0)
            guess = (0, a, b, (a + b) // 2, min((a, b, c), key=lambda v: (abs(a + b - c - v), (a, b, c).index(v))))
            line[x] = (line[x] + guess[method]) & 255
        rows.append(line[0::step])
        above = line
    return rows


FONTS = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(ADAPTER)))),
                     "conformance", "fixtures", "font")


class LabelTests(unittest.TestCase):
    MM = 5      # pixels in a millimetre when a sheet is drawn at 127 pixels an inch

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        import labels
        self.plan = labels.plan

    def labels(self, listing, font=None, **settings):
        """The PDF, what is known about it and the folder it is in, or the message when there are none."""
        inputs = {"list": {"path": os.path.join(self.tmp, "list.csv")}}
        with open(inputs["list"]["path"], "w", encoding="utf-8", newline="") as f:
            f.write(listing)
        if font:
            inputs["font"] = {"path": font}
        out = tempfile.mkdtemp(dir=self.tmp)
        line = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "document.generate.labels@1", "settings": settings, "inputs": inputs, "output_dir": out}})
        done = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=line + "\n", capture_output=True,
                              text=True, encoding="utf-8")
        reply = json.loads(done.stdout)
        if "error" in reply:
            return reply["error"]["message"], None, out
        document = reply["result"]["outputs"]["document"]
        with open(document["path"], "rb") as f:
            return f.read(), document["props"], out

    def sheets(self, out):
        """Every sheet as it is printed, from the same source as the PDF."""
        pages = typst.compile(os.path.join(out, "labels.typ"), format="png", ppi=127)
        return [gray(page) for page in ([pages] if isinstance(pages, bytes) else pages)]

    def test_labels_sit_where_the_sheet_has_them(self):
        names = "name\n" + "".join(f"Guest {n}\n" for n in range(21))
        sheet, placed, _ = self.plan(names, {"sheet": "a4-21"})
        self.assertEqual((placed[0]["x"], placed[0]["y"]), (sheet["left"], sheet["top"]))
        self.assertAlmostEqual(placed[0]["x"], 7.21, places=2)      # L7160: 7.21 mm from the side, 15.15 from the top
        self.assertAlmostEqual(placed[0]["y"], 15.15, places=2)
        self.assertAlmostEqual(placed[20]["x"] + sheet["width"], 202.79, places=2)
        self.assertAlmostEqual(placed[20]["y"] + sheet["height"], 281.85, places=2)
        for name, x, y in (("letter-30", 4.7625, 12.7), ("letter-80", 7.14375, 12.7), ("a4-65", 4.67, 10.7)):
            first = self.plan(names, {"sheet": name})[1][0]
            self.assertAlmostEqual(first["x"], x, places=2, msg=name)
            self.assertAlmostEqual(first["y"], y, places=2, msg=name)
        moved = self.plan(names, {"sheet": "a4-21", "shift_x_mm": 1.5, "shift_y_mm": -1})[1][0]
        self.assertAlmostEqual(moved["x"], 8.71, places=2)
        self.assertAlmostEqual(moved["y"], 14.15, places=2)

        pdf, props, out = self.labels(names, outlines=True)
        self.assertEqual((props["labels"], props["sheets"]), (21, 1))
        width, height = map(float, re.search(rb"/MediaBox\s*\[0 0 ([\d.]+) ([\d.]+)\]", pdf).groups())
        self.assertAlmostEqual(width / 72 * 25.4, 210, places=2)
        self.assertAlmostEqual(height / 72 * 25.4, 297, places=2)
        page = self.sheets(out)[0]

        def edge(line, at):
            """The darkest pixel near a millimetre on a line across the sheet, in millimetres."""
            near = range(round(at * self.MM) - 3, round(at * self.MM) + 4)
            darkest = min(near, key=line.__getitem__)
            self.assertLess(line[darkest], 240, f"no edge drawn near {at} mm")
            return darkest / self.MM

        across = page[round((15.15 + 38.1 / 2) * self.MM)]
        for left in (7.21, 73.25, 139.29):
            self.assertAlmostEqual(edge(across, left), left, delta=0.25)
            self.assertAlmostEqual(edge(across, left + 63.5), left + 63.5, delta=0.25)
        down = [row[round((7.21 + 63.5 / 2) * self.MM)] for row in page]
        for top in (15.15 + n * 38.1 for n in range(8)):
            self.assertAlmostEqual(edge(down, top), top, delta=0.25)

    def test_a_line_with_empty_columns_is_left_out_and_a_cell_keeps_its_lines(self):
        text = ('name,company,street,city,postcode\nAda,,12 Square,London,SW1\n'
                'Charles,Engines Ltd,"1 Dorset St\nMarylebone",London,W1U\n')
        placed = self.plan(text, {"text": "{name}\\n{company}\\n{street}\\n{city} {postcode}"})[1]
        self.assertEqual(placed[0]["lines"], ["Ada", "12 Square", "London SW1"])
        self.assertEqual(placed[1]["lines"], ["Charles", "Engines Ltd", "1 Dorset St", "Marylebone", "London W1U"])
        self.assertEqual(self.plan(text, {})[1][0]["lines"], ["Ada", "12 Square", "London", "SW1"])
        placed = self.plan("Ada;London\nCharles;Paris\n", {"headings": False, "text": "{2}: {1} ({row})"})[1]
        self.assertEqual([label["lines"] for label in placed], [["London: Ada (1)"], ["Paris: Charles (2)"]])
        _, placed, empty = self.plan("name;city\nAda;Paris\n;Rome\n", {"text": "{name}"})
        self.assertEqual(([label["row"] for label in placed], empty), ([2], 1))
        # words are printed as they are, never read as commands
        pdf = self.labels("name\n#set page(width: 30mm)\n")[0]
        self.assertAlmostEqual(float(re.search(rb"/MediaBox\s*\[0 0 ([\d.]+)", pdf)[1]) / 72 * 25.4, 210, places=2)

    def test_start_and_copies_carry_on_to_the_next_sheet(self):
        placed = self.plan("name\nAda\nBob\n", {"start": 20, "copies": 2})[1]
        seen = [(label["page"], round(label["x"], 2), round(label["y"], 2), label["lines"]) for label in placed]
        self.assertEqual(seen, [(0, 73.25, 243.75, ["Ada"]), (0, 139.29, 243.75, ["Ada"]),
                                (1, 7.21, 15.15, ["Bob"]), (1, 73.25, 15.15, ["Bob"])])
        pdf, props, _ = self.labels("name\nAda\nBob\n", start=20, copies=2)
        self.assertEqual((props["labels"], props["sheets"]), (4, 2))
        self.assertEqual(len(re.findall(rb"/Type\s*/Page\b", pdf)), 2)

    def test_more_words_are_set_smaller_and_stay_inside_their_label(self):
        text = "name\nEngines\n" + "Engines " * 5 + "\n"
        sheet, placed, _ = self.plan(text, {"sheet": "letter-80"})
        _, _, out = self.labels(text, sheet="letter-80")
        page, inks = self.sheets(out)[0], []
        for label in placed:
            left, top = (label["x"] + 2) * self.MM - 1, (label["y"] + 2) * self.MM - 1
            right, bottom = left + (sheet["width"] - 4) * self.MM + 2, top + (sheet["height"] - 4) * self.MM + 2
            inks.append([(x, y) for y, row in enumerate(page) for x, shade in enumerate(row) if shade < 128
                         and left <= x <= right and top <= y <= bottom])
        everywhere = sum(shade < 128 for row in page for shade in row)
        self.assertEqual(everywhere, sum(map(len, inks)), "words outside the inner edge of their label")
        tallest = [max(y for _, y in ink) - min(y for _, y in ink) for ink in inks]
        self.assertGreater(tallest[0], tallest[1] * 1.5)        # one word keeps 12 points, five are set smaller
        widest = max(x for x, _ in inks[1]) - min(x for x, _ in inks[1])
        self.assertGreater(widest, (sheet["width"] - 4) * self.MM * 0.9)     # and fill the label from side to side
        self.assertIn("row 3 does not fit", self.labels("name\nAda\n" + "x" * 150 + "\n", sheet="letter-80")[0])

    def test_right_to_left_labels_start_on_the_right_and_keep_their_postcode_in_order(self):
        import adapter
        placed = self.plan("name,code\nیہ اردو ہے,54000\nAda,54000\n", {}, adapter._language)[1]
        self.assertEqual((placed[0]["lang"], placed[0]["lines"]), ("ur", ["یہ اردو ہے", "\u206654000\u2069"]))
        self.assertEqual((placed[1]["lang"], placed[1]["lines"]), ("", ["Ada", "54000"]))
        text = "name,code\nשלום עולם,12345\nAda,12345\n"        # the built-in font has Hebrew on every computer
        sheet, placed, _ = self.plan(text, {})
        page = self.sheets(self.labels(text)[2])[0]
        for label, side in zip(placed, ("right", "left")):
            band = range(round(label["y"] * self.MM), round((label["y"] + sheet["height"]) * self.MM))
            columns = range(round(label["x"] * self.MM), round((label["x"] + sheet["width"]) * self.MM))
            ink = [x for y in band for x in columns if page[y][x] < 128]
            if side == "right":
                self.assertAlmostEqual(max(ink) / self.MM, label["x"] + sheet["width"] - 2, delta=0.6)
            else:
                self.assertAlmostEqual(min(ink) / self.MM, label["x"] + 2, delta=0.6)

    def test_letters_no_font_has_are_named_instead_of_printed_as_boxes(self):
        message = self.labels("name\nAda \U0002FFFD\nBob \U0003FFFD and \U0002FFFD\n")[0]
        self.assertIn("\U0002FFFD \U0003FFFD", message)
        self.assertIn("--font", message)
        with open(os.path.join(self.tmp, "font.ttf"), "w") as f:
            f.write("not a font")
        mac_only = os.path.join(FONTS, "sample.ttf")      # its names are stored for old Macs only
        for font in (os.path.join(self.tmp, "font.ttf"), mac_only):
            self.assertIn("font cannot be read", self.labels("name\nAda\n", font=font)[0])

    def test_a_font_of_your_own_writes_the_labels(self):
        pdf, props, _ = self.labels("name\nBatch\nThe cab\n", font=os.path.join(FONTS, "windows-names.ttf"))
        self.assertEqual(set(re.findall(rb"/BaseFont\s*/[A-Z]{6}\+([^/\s]+)", pdf)), {b"WorkshopSample-Regular"})

    def test_the_same_list_gives_the_same_pdf(self):
        text = "name,city\nAda,London\nשלום,ירושלים\n"
        self.assertEqual(self.labels(text, outlines=True)[0], self.labels(text, outlines=True)[0])

    def test_refuses_what_cannot_be_printed(self):
        for text, settings, words in (
                ("name\n" + "Ada\n" * 21, {"start": 22}, "start can be 1 to 21"),
                ("name\nAda\n", {"sheet": "custom", "columns": 4}, "more than the 210 by 297 mm paper"),
                ("name\nAda\n", {"sheet": "letter-80", "padding_mm": 7}, "leaves no room"),
                ("", {}, "the list is empty"),
                ("name\n", {}, "headings but no rows"),
                ("name,Name\nAda,Bob\n", {}, "a heading of its own"),
                ("name\nAda,Bob\n", {}, "row 2 has 2 cells"),
                ("name\nAda\n", {"text": "{nme}"}, "no column named nme. The list has: name"),
                ("name\n" + "Ada\n" * 21, {"copies": 1000}, "more than the 20000"),
                ('name\n"Ada\n', {}, "cannot be read near line")):
            with self.subTest(words=words):
                self.assertIn(words, self.labels(text, **settings)[0])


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


class WordSearchTests(unittest.TestCase):
    AROUND = [(r, c) for r in (-1, 0, 1) for c in (-1, 0, 1) if r or c]

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def make(self, text, **settings):
        path = os.path.join(self.tmp, "words.txt")
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        line = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {"capability": "document.generate.word-search@1",
                           "settings": settings, "inputs": {"words": {"path": path}}, "output_dir": tempfile.mkdtemp(dir=self.tmp)}}) + "\n"
        done = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=line, capture_output=True, text=True, encoding="utf-8")
        reply = json.loads(done.stdout)
        return reply["error"]["message"] if "error" in reply else reply["result"]["outputs"]["document"]

    def solve(self, square, word):
        """Every way to read a word, found without the code that hid it: start and direction of each."""
        size, found = len(square), []
        for r in range(size):
            for c in range(size):
                for way in self.AROUND:
                    cells = [(r + way[0] * n, c + way[1] * n) for n in range(len(word))]
                    if all(0 <= y < size and 0 <= x < size and square[y][x] == letter for (y, x), letter in zip(cells, word)):
                        found.append((way, cells))
        return found

    def test_every_word_is_hidden_once_in_the_directions_of_its_level(self):
        import random
        import word_search as w
        words = [tuple(word) for word in "SHARK WHALE OCTOPUS CORAL SQUID ANCHOR LEVEL CRAB TIDE SEAL".split()]
        allowed = {"easy": {(0, 1), (1, 0)}, "medium": {(0, 1), (1, 0), (1, 1), (-1, 1)}, "hard": set(self.AROUND)}
        for level, ways in allowed.items():
            used = set()
            for seed in range(12):
                square, places = w._made("Sea", words, 0, w.WAYS[level], random.Random(seed))
                self.assertTrue(all(letter for row in square for letter in row))
                for word in words:
                    right = [(way, cells) for way, cells in self.solve(square, word) if way in ways]
                    # LEVEL reads the same backwards, over the same letters.
                    self.assertEqual({frozenset(cells) for _, cells in right}, {frozenset(cells) for cells in places[word]}, (level, seed, word))
                    used.update(way for way, _ in right)
            self.assertEqual(used, ways)

    def test_a_word_inside_another_is_not_hidden_a_second_time(self):
        import random
        import word_search as w
        words = [tuple("SUN"), tuple("SUNFLOWER"), tuple("WOLF")]
        for seed in range(8):
            square, places = w._made("Garden", words, 0, w.WAYS["hard"], random.Random(seed))
            for word in (words[0], words[2]):       # WOLF stands backwards in SUNFLOWER
                self.assertEqual(len(self.solve(square, word)), 1)
                self.assertLess(set(places[word][0]), set(places[words[1]][0]))
        square, places = w._made("Garden", words, 0, w.WAYS["easy"], random.Random(1))
        self.assertFalse(set(places[words[2]][0]) <= set(places[words[1]][0]))

    def test_the_answers_show_every_place_inside_a_longer_word(self):
        import random
        import word_search as w
        words = [tuple("BANANA"), tuple("AN"), tuple("CHERRY")]
        square, places = w._made("Fruit", words, 0, w.WAYS["easy"], random.Random(1))
        self.assertEqual(len(places[words[1]]), 2)
        self.assertTrue(all(set(cells) < set(places[words[0]][0]) for cells in places[words[1]]))

    def test_words_of_very_few_letters(self):
        for text in ("11\n111", "اا\nااا", "ΑΑ\nΑΒ", "ТТ\nТО", "אא", "ÉTÉ"):
            with self.subTest(text=text):
                self.assertEqual(self.make(text)["props"]["puzzles"], 1)
        self.assertIn("too few different letters", self.make("ああ"))

    def test_words_as_people_write_them(self):
        import word_search as w
        self.assertEqual("".join(w._letters("Crème brûlée")), "CRÈMEBRÛLÉE")
        self.assertEqual("".join(w._letters("Rock 'n' roll-Straße")), "ROCKNROLLSTRASSE")
        self.assertEqual(len(w._letters("हिंदी")), 2)
        puzzles, again = w._puzzles("cat, dog\r\nCAT\n\n# Sea  life\nice cream;crab\n# Empty\n", "Pets")
        self.assertEqual([(name, list(words.values())) for name, words in puzzles], [("Pets", ["cat", "dog"]), ("Sea life", ["ice cream", "crab"])])
        self.assertEqual(again, 1)

    def test_pages_answers_and_the_same_file_each_time(self):
        text = "".join(f"# Puzzle {n}\nshark\nwhale\noctopus\n" for n in range(5))
        made = self.make(text)
        self.assertEqual({key: made["props"][key] for key in ("puzzles", "words", "pages")}, {"puzzles": 5, "words": 15, "pages": 7})
        bodies = []
        for document in (made, self.make(text), self.make(text, arrangement=2)):
            with open(document["path"], "rb") as f:
                bodies.append(f.read())
        self.assertTrue(bodies[0].startswith(b"%PDF"))
        self.assertEqual(bodies[0], bodies[1])
        self.assertNotEqual(bodies[0], bodies[2])
        self.assertEqual(self.make(text, answers=False)["props"]["pages"], 5)

    def test_a_full_page_on_every_paper(self):
        words = [a + b + c for a in "bcdfg" for b in "aeio" for c in ("rnel", "stom")]
        for paper in ("a4", "a5", "letter", "6x9"):
            self.assertEqual(self.make("\n".join(words), paper=paper, level="hard")["props"]["words"], 40)
        self.assertEqual(self.make("shark\nwhale", size=20)["props"]["sizes"], [20])

    def test_right_to_left_words_run_from_the_right(self):
        import adapter
        import word_search as w
        written = []

        def keep(path):
            with open(path, encoding="utf-8") as f:
                written.append(f.read())
            return b"%PDF"

        with mock.patch.object(w.typst, "compile", keep):
            for word, mirrored in (("ٹوپی", True), ("BOOK", False)):
                across = 0
                for arrangement in range(1, 13):
                    w.write(word, {"level": "easy", "arrangement": arrangement}, self.tmp, "", adapter._language)
                    x1, y1, x2, y2 = map(float, re.search(r"line\(start: \(([\d.]+)mm, ([\d.]+)mm\), end: \(([\d.]+)mm, ([\d.]+)mm\)", written[-1]).groups())
                    if y1 == y2:
                        across += 1
                        self.assertEqual(x2 < x1, mirrored)
                    else:
                        self.assertGreater(y2, y1)
                self.assertGreater(across, 0)
        self.assertIn('text(lang: "ur", "ٹوپی")', written[0])

    def test_each_word_of_a_mixed_puzzle_runs_its_own_way(self):
        import adapter
        import word_search as w
        made, hide = [], w._made

        def keep(*args):
            made.append(hide(*args))
            return made[-1]

        right = {(0, 1), (1, 0), (1, 1), (-1, 1)}
        allowed = {"easy": {(0, 1), (1, 0)}, "medium": right, "hard": set(self.AROUND)}
        for level, ways in allowed.items():
            used = {True: set(), False: set()}
            for arrangement in range(1, 25):
                with mock.patch.object(w, "_made", keep), mock.patch.object(w.typst, "compile", lambda path: b"%PDF"):
                    w.write("cat\nقط\nbook\nكتاب\nשלום", {"level": level, "arrangement": arrangement}, self.tmp, "", adapter._language)
                square, places = made[-1]
                for word, leftward in (("CAT", False), ("BOOK", False), ("قط", True), ("كتاب", True), ("שלום", True)):
                    own = {(row, -column) for row, column in ways} if leftward else ways
                    found = [(way, cells) for way, cells in self.solve(square, word) if way in own]
                    self.assertEqual([cells for _, cells in found], places[tuple(word)], (level, arrangement, word))
                    self.assertEqual(len(found), 1)
                    used[leftward].add(found[0][0])
            self.assertEqual(used, {True: {(row, -column) for row, column in ways}, False: ways})

    def test_a_number_inside_a_word_that_runs_the_other_way(self):
        import random
        import word_search as w
        longer, number = tuple("كتاب123"), tuple("123")
        for level in w.WAYS:
            for seed in range(12):
                square, places = w._made("Mixed", [longer, number], 0, w.WAYS[level], random.Random(seed), {longer})
                self.assertEqual(len(places[number]), 1)
                self.assertEqual(len([way for way, _ in self.solve(square, number) if way in w.WAYS[level]]), 1)

    def test_what_cannot_be_made_is_explained(self):
        self.assertIn("no words", self.make("\n# Only a title\n"))
        self.assertIn("fewer than two letters", self.make("a\n"))
        self.assertIn("31 letters", self.make("x" * 31))
        self.assertIn("does not fit a size of 5", self.make("octopus", size=5))
        self.assertIn("Choose a larger size", self.make("\n".join(a + b + "xyz" for a in "abcde" for b in "fghi"), size=6))
        self.assertIn("41 words", self.make("\n".join(f"word{n}" for n in range(41))))


class FillDesignTests(unittest.TestCase):
    """The pages are drawn and looked at. They are 200 x 100 pixels."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def fill(self, inside, rows, photos=None, head='width="200" height="100"', save=str.encode, **settings):
        """({name: picture or bytes}, props), or the error message. `rows` is a CSV, as text or bytes."""
        inputs = {}
        design = f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" {head}>{inside}</svg>'
        for port, name, data in (("template", "design.svg", save(design)), ("list", "list.csv", rows)):
            path = os.path.join(self.tmp, name)
            with open(path, "wb") as f:
                f.write(data if isinstance(data, bytes) else data.encode())
            inputs[port] = {"path": path}
        if photos is not None:
            inputs["photos"] = {"path": os.path.join(self.tmp, "photos.zip")}
            with zipfile.ZipFile(inputs["photos"]["path"], "w") as archive:
                for name, picture in photos.items():
                    archive.writestr(name, picture if isinstance(picture, bytes) else self.saved(picture))
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "design.template.render@1", "settings": settings, "inputs": inputs, "output_dir": self.tmp}}
        reply = json.loads(subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=json.dumps(request) + "\n",
                                          capture_output=True, text=True, encoding="utf-8").stdout)
        if "error" in reply:
            return reply["error"]["message"]
        made = reply["result"]["outputs"]["archive"]
        with zipfile.ZipFile(made["path"]) as archive:
            files = {name: archive.read(name) for name in archive.namelist()}
        return {name: Image.open(io.BytesIO(data)).convert("RGB") if name.endswith("png") else data
                for name, data in files.items()}, made["props"]

    @staticmethod
    def saved(picture, kind="PNG", **options):
        data = io.BytesIO()
        picture.save(data, kind, **options)
        return data.getvalue()

    @staticmethod
    def ink(picture):
        """The box around everything that is not white."""
        return picture.convert("L").point(lambda value: 255 * (value < 200)).getbbox()

    def near(self, found, wanted, delta=12):
        self.assertLessEqual(max(abs(a - b) for a, b in zip(found, wanted)), delta, (found, wanted))

    def test_every_row_makes_a_picture_and_a_page(self):
        text = '<text x="10" y="50" font-size="20">Hello {First Name}!</text>'
        files, props = self.fill(text, "first name;town\nMia;Rome\nZoë & <b>;\n\n;;\n")
        self.assertEqual(list(files), ["Mia.png", "Zoë-b.png", "all.pdf"])
        self.assertEqual((props["cards"], props["width"], props["height"], props["texts_made_smaller"]), (2, 200, 100, 0))
        self.assertEqual(files["Mia.png"].size, (200, 100))
        self.assertNotEqual(files["Mia.png"].tobytes(), files["Zoë-b.png"].tobytes())
        self.assertEqual(len(re.findall(rb"/Type\s*/Page\b", files["all.pdf"])), 2)
        # the same words set directly give the same picture
        same, _ = self.fill(text.replace("{First Name}", "Mia") + '<text x="-99">{first name}</text>', "first name\nMia")
        self.assertEqual(same["Mia.png"].tobytes(), files["Mia.png"].tobytes())

    def test_designs_saved_in_utf_16(self):
        text = '<text x="10" y="50" font-size="20">{name} 45\u00b0</text>'
        plain = self.fill(text, "name\nMia")[0]["Mia.png"].tobytes()
        # PowerShell makes the first one: UTF-16 under a line that says UTF-8. An editor that saves UTF-16 again as UTF-8 makes the third.
        for said, encoding, mark in (("UTF-8", "utf-16-le", "\ufeff"), ("UTF-8", "utf-16-be", "\ufeff"), ("UTF-16", "utf-8", "\ufeff"),
                                    ("ISO-8859-1", "latin-1", "")):
            with self.subTest(said=said, encoding=encoding):
                made = self.fill(text, "name\nMia", save=lambda svg: f'{mark}<?xml version="1.0" encoding="{said}"?>{svg}'.encode(encoding))
                self.assertEqual(made if isinstance(made, str) else made[0]["Mia.png"].tobytes(), plain)

    def test_lists_from_different_spreadsheets(self):
        text = '<rect width="{size}" height="100" fill="{colour}"/><text y="-50">{name}</text>'
        for rows in ("\ufeffname,size,colour\r\na,50,red\r\n",
                     "name\tsize\tcolour\na\t50\tred".encode("utf-16"), 'name,size,colour,,\na,50,"red",,'):
            with self.subTest(rows=rows):
                picture = self.fill(text, rows)[0]["a.png"]
                self.near(picture.getpixel((40, 50)), (255, 0, 0))
                self.assertEqual(picture.getpixel((60, 50)), (255, 255, 255))

    def test_a_field_cut_into_pieces_by_a_design_program(self):
        whole, _ = self.fill('<text x="10" y="50" font-size="20">Hi Mia Li!</text><text x="-99">{n}</text>', "n\nMia Li")
        for text in ('<text x="10" y="50" font-size="20">Hi {<tspan>n</tspan>}!</text>',
                     '<text font-size="20"><tspan x="10 20 30 40 50" y="50">Hi {n}!</tspan></text>',
                     '<text x="10" y="50" font-size="20" textLength="40">Hi <tspan dx="0 1 2">{n</tspan>}!</text>',
                     '<text x="10" y="50" font-size="20"><title>{other}</title>Hi {n}!</text>'):
            with self.subTest(text=text):
                self.assertEqual(self.fill(text, "n\nMia Li")[0]["Mia-Li.png"].tobytes(), whole["Mia-Li.png"].tobytes())

    def test_long_words_stay_on_the_page(self):
        rows = "n\nA\n" + "long words " * 3
        for anchor, x in (("start", 100), ("middle", 100), ("end", 100), ("middle", 40)):
            for turn in ("", 'transform="translate(20 0) scale(.9)"'):
                with self.subTest(anchor=anchor, x=x, turn=turn):
                    text = (f'<g {turn}><text x="{x}" y="50" style="text-anchor:{anchor};font-size:20px" fill="url(#none) red">'
                            "{n}</text></g>")
                    files, props = self.fill(text, rows)
                    short, long = (self.ink(files[name]) for name in list(files)[:2])
                    self.assertEqual(props["texts_made_smaller"], 1)
                    self.assertGreaterEqual(long[0], 2)
                    self.assertLessEqual(long[2], 198)
                    self.assertAlmostEqual(short[3], long[3], delta=3)          # still on its line
                    self.assertTrue(long[0] <= 6 or long[2] >= 194, long)       # and no smaller than it has to be
        for count in (5, 8, 11):            # up to several pages wide
            files, props = self.fill('<text x="5" y="50" font-size="16">{n}</text>', "n\n" + "long words " * count)
            self.assertNotIn("warnings", props, count)
            self.assertTrue(180 <= self.ink(next(iter(files.values())))[2] <= 198, count)
        free, props = self.fill('<text x="100" y="50" font-size="20">{n}</text>', rows, fit_text=False)
        self.assertGreaterEqual(self.ink(list(free.values())[1])[2], 195)
        self.assertEqual(props["texts_made_smaller"], 0)

    def test_words_stay_in_their_box(self):
        text = ('<rect id="{n} box" x="60" y="20" width="80" height="60" opacity="0"/>'
                '<text x="60" y="60" font-size="30">{n}</text>')
        for box in (text, text.replace("{n} box", "_x7B_n_x7D__box")):
            files, props = self.fill(box, "n\nHi\nA rather long name")
            self.assertEqual(props["texts_made_smaller"], 1)
            left, _, right, _ = self.ink(files["A-rather-long-name.png"])
            self.assertGreaterEqual(left, 59)
            self.assertTrue(130 <= right <= 142, right)
        _, props = self.fill(text, "n\n" + "no room for all of this " * 9)
        self.assertIn("no room", props["warnings"][0])

    def test_words_that_run_off_the_page_by_design_are_left_alone(self):
        text = '<text x="-8" y="104" font-size="40">{n}</text>'
        self.assertEqual(self.fill(text, "n\nAg")[1]["texts_made_smaller"], 0)
        files, props = self.fill(text, "n\na longer word")
        self.assertEqual(props["texts_made_smaller"], 1)
        self.assertGreater(self.ink(files["a-longer-word.png"])[2], 190)

    def test_a_box_is_for_the_text_in_it(self):
        text = ('<rect id="{n} box" x="10" y="5" width="90" height="40" {}/><text x="10" y="35" font-size="24">{n}</text>')
        for hidden in ('opacity="0"', 'fill="none"', 'display="none"', 'style="visibility:hidden"'):
            for around in ("{}", '<g style="display:none">{}</g>'):
                with self.subTest(hidden=hidden, around=around):
                    box, words = text.replace("{}", hidden).split("<text")
                    _, props = self.fill(around.replace("{}", box) + "<text" + words, "n\nMia\nMaximiliane")
                    self.assertEqual(props["texts_made_smaller"], 1)
        # the same heading once more, outside of the box
        files, props = self.fill(text.replace("{}", 'opacity="0"') + '<text x="10" y="90" font-size="24">{n}</text>', "n\nMia\nMaximiliane")
        self.assertEqual(props["texts_made_smaller"], 1)
        self.assertNotIn("warnings", props)
        self.assertGreater(self.ink(files["Maximiliane.png"].crop((0, 60, 200, 100)))[2], 120)
        # a second line below the box
        two = text.replace("{}", 'opacity="0"').replace("{n}</text>", '{n}<tspan x="10" y="70">{r}</tspan></text>')
        self.assertEqual(self.fill(two, "n,r\nMia,Guest")[1]["texts_made_smaller"], 0)

    def test_thin_and_very_long_words(self):
        thin = 'font-family="Montserrat, DejaVu Sans" font-weight="100"'
        files, props = self.fill(f'<text x="20" y="60" font-size="8" {thin}>{{n}}</text>', "n\n" + "il " * 22, width=1000)
        self.assertNotIn("no room", str(props.get("warnings")))     # that the font is missing may be said
        self.assertLessEqual(self.ink(next(iter(files.values())))[2], 985)
        files, props = self.fill('<text x="10" y="60" font-size="60">{n}</text>', "n\n" + "x" * 150)
        self.assertIn("no room", props["warnings"][0])
        top, bottom = (self.ink(next(iter(files.values())))[side] for side in (1, 3))
        self.assertLess(bottom - top, 12)                   # as small as allowed

    def test_two_boxes_of_one_name(self):
        text = "".join(f'<rect id="{{n}} box{more}" x="10" y="{y}" width="{wide}" height="40" opacity="0"/>'
                       f'<text x="10" y="{y + 30}" font-size="24">{{n}}</text>' for more, y, wide in (("", 5, 60), ("_2", 55, 100)))
        files, props = self.fill(text, "n\nMaximiliane")
        self.assertEqual(props["texts_made_smaller"], 2)
        for y, wide in ((0, 70), (50, 110)):
            self.assertAlmostEqual(self.ink(files["Maximiliane.png"].crop((0, y, 200, y + 50)))[2], wide, delta=3)

    def test_words_that_look_like_a_picture_and_damaged_pictures(self):
        good = "data:image/png;base64," + base64.b64encode(self.saved(Image.new("RGB", (4, 4), "red"))).decode()
        for link, colour in ((good, (255, 0, 0)), ("data:image/png;base64,iVBOR", (255, 255, 255)), ("data:image/png;base64,*", (255, 255, 255))):
            files, _ = self.fill(f'<image href="{link}" width="200" height="100"/><text y="-9">{{n}}</text>', "n\npicture-9.png")
            self.assertEqual(files["picture-9.png.png"].getpixel((100, 50)), colour)

    def test_equal_texts_in_different_places_are_measured_apart(self):
        text = '<text x="10" y="40" font-size="16">{n}</text>'
        files, props = self.fill(f'<g>{text}</g><g transform="translate(90 40)">{text}</g>', "n\nMaria Magdalena")
        self.assertEqual(props["texts_made_smaller"], 1)
        self.assertLessEqual(self.ink(files["Maria-Magdalena.png"])[2], 198)

    def test_texts_placed_in_percent_and_with_effects(self):
        for text in ('<text x="50%" y="50%" text-anchor="middle" font-size="20">{n}</text>',
                     '<style>.a{filter:url(#f)}</style><defs><filter id="f"><feOffset dx="0" dy="1"/></filter></defs>'
                     '<text class="a" x="100" y="50" text-anchor="middle" font-size="20">{n}</text>'):
            files, props = self.fill(text, "n\nMia\n" + "long words " * 3)
            self.assertEqual(props["texts_made_smaller"], 1)
            left, _, right, _ = self.ink(files["Mia.png"])
            self.assertAlmostEqual((left + right) / 2, 100, delta=3)
        self.assertIn("not checked", self.fill('<text x="1em" y="50">{n}</text>', "n\nMia")[1]["warnings"][0])

    def test_layers_as_different_programs_name_them(self):
        photos, rows = {"m.png": Image.new("RGB", (40, 40), "red")}, "n,p\nmia,m"
        shape, text = '<circle {} cx="{}" cy="50" r="30" fill="lime"/>', '<text x="-99">{n}</text>'
        for names in (['id="{p}"', 'id="{p}_2"'], ['id="_x7B_p_x7D_"', 'id="_x7B_p_x7D__1_"'], ['id="_p_" data-name="{p}"'] * 2,
                      ['xmlns:i="http://www.inkscape.org/namespaces/inkscape" i:label="{p}" id="path1"'] * 2):
            with self.subTest(names=names):
                files, _ = self.fill(text + "".join(shape.format(name, x) for name, x in zip(names, (50, 150))), rows, photos)
                for x in (50, 150):
                    self.near(files["mia.png"].getpixel((x, 50)), (255, 0, 0))
        files, _ = self.fill(text + f'<g id="{{p}}" opacity=".5">{shape.format("", 50)}</g>', rows, photos)
        self.near(files["mia.png"].getpixel((50, 50)), (255, 128, 128))
        files, props = self.fill(text + '<path id="{p}" d="M0 0H100V100Z"/>', rows, photos)
        self.assertIn("{p} is not one circle", props["warnings"][0])
        # Figma names a text after its words, and a group can have the name of a text in it
        files, props = self.fill('<g id="{n}"><rect width="9" height="9"/><text id="{n}" y="50">{n}</text></g>', rows)
        self.assertNotIn("warnings", props)

    def test_effects_on_a_photo_shape(self):
        photos = {"m.png": Image.new("RGB", (40, 40), "red")}
        for name, value in (("opacity", ".5"), ("clip-path", "url(#c)")):
            for form in (f'{name}="{value}"', f'style="fill:lime;{name}:{value}"'):
                with self.subTest(form=form):
                    files, _ = self.fill('<clipPath id="c"><rect width="100" height="100"/></clipPath><text x="-99">{p}</text>'
                                         f'<rect id="{{p}}" x="50" width="100" height="100" fill="lime" {form}/>', "p\nm", photos)
                    left, right = (files["m.png"].getpixel((x, 50)) for x in (75, 125))
                    self.near(left, (255, 128, 128) if name == "opacity" else (255, 0, 0))
                    self.near(right, (255, 128, 128) if name == "opacity" else (255, 255, 255))

    def test_names_in_other_scripts_and_other_archives(self):
        names = ["\u0938\u0940\u0924\u093e", "Zo\u00eb", "e\u0301"]
        files, _ = self.fill("<text>{n}</text>", "n\n" + "\n".join(names))
        self.assertEqual(list(files), [names[0] + ".png", names[1] + ".png", "\u00e9.png", "all.pdf"])
        # a Mac writes such names without saying how, and with the accent as a letter of its own
        data = io.BytesIO()
        with zipfile.ZipFile(data, "w") as archive:
            archive.writestr("Zoe\u0308.png", self.saved(Image.new("RGB", (9, 9), "red")))
            archive.writestr("__MACOSX/Zoe\u0308.png", b"no picture")
        raw = data.getvalue()
        for mark, at in ((b"PK\x03\x04", 6), (b"PK\x01\x02", 8)):
            for match in list(re.finditer(re.escape(mark), raw)):
                raw = raw[:match.start() + at] + b"\0\0" + raw[match.start() + at + 2:]
        import fill_design
        path = os.path.join(self.tmp, "mac.zip")
        with open(path, "wb") as f:
            f.write(raw)
        self.assertTrue(fill_design.Photos(path).link("Zo\u00eb", 1).startswith("data:image/jpeg"))

    def test_no_file_is_there_twice(self):
        files, _ = self.fill("<text>{n}</text>", "n\nall\nall-2\nALL", format="pdf")
        self.assertEqual(list(files), ["all.pdf", "all-2.pdf", "ALL-3.pdf", "all-4.pdf"])

    def test_commas_in_the_first_heading(self):
        files, _ = self.fill("<text>{Last, First}{n}</text>", 'sep=;\n"Last, First";n\nLi;1\n')
        self.assertEqual(list(files), ["Li.png", "all.pdf"])

    def test_colour_profiles_of_photos(self):
        swapped = bytearray(ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes())
        red, green = swapped.index(b"rXYZ"), swapped.index(b"gXYZ")
        swapped[red:red + 4], swapped[green:green + 4] = b"gXYZ", b"rXYZ"
        photo = self.saved(Image.new("RGB", (40, 40), (255, 0, 0)), icc_profile=bytes(swapped))
        files, _ = self.fill('<image href="{p}" width="100" height="100"/>', "p\nm", {"m.png": photo})
        self.near(files["m.png"].getpixel((50, 50)), (0, 255, 0), 30)

    def test_names_of_single_fonts(self):
        text = '<style>.a{{font-family:{0}}}</style><text x="10" y="50" font-size="30" {1}>{{n}} iii WWW</text>'
        plain, _ = self.fill(text.format("serif", 'font-family="DejaVu Sans Mono"'), "n\na")
        bold, _ = self.fill(text.format("serif", 'font-family="DejaVu Sans Mono" font-weight="700"'), "n\na")
        self.assertNotEqual(plain["a.png"].tobytes(), bold["a.png"].tobytes())
        for named in (text.format("serif", 'font-family="DejaVuSansMono-Bold"'), text.format("'DejaVuSansMono-Bold'", 'class="a"')):
            files, props = self.fill(named, "n\na")
            self.assertNotIn("warnings", props)
            self.assertEqual(files["a.png"].tobytes(), bold["a.png"].tobytes())
        kept, _ = self.fill(text.format("serif", 'style="font-weight:700;font-family:DejaVuSansMono"'), "n\na")
        self.assertEqual(kept["a.png"].tobytes(), bold["a.png"].tobytes())
        if "Liberation Sans" in typst.Fonts().families():
            for name in ("ArialMT", "Arial-BoldMT", "Arial-BoldItalicMT", "TimesNewRomanPS-BoldMT"):
                self.assertNotIn("warnings", self.fill(text.format(name, 'class="a"'), "n\na")[1], name)

    def test_large_pictures_are_kept_once_and_limited(self):
        import fill_design
        noise = Image.effect_noise((300, 300), 90)
        link = fill_design._data_link(noise.convert("RGB"))
        design = f'<image href="{link}" width="200" height="100"/><text x="-99">{{n}}</text>'
        files, _ = self.fill(design, "n\na\nb")
        self.assertGreater(len(self.ink(files["b.png"])), 0)
        with mock.patch.object(fill_design, "MOST_BYTES", len(link)), self.assertRaisesRegex(ValueError, "all pages together"):
            fill_design.write(os.path.join(self.tmp, "design.svg"), "n\na\nb", None, {}, self.tmp)
        with mock.patch.object(fill_design, "MOST_ROWS", 2), self.assertRaisesRegex(ValueError, "2 is the most"):
            fill_design.read_rows("n\na\nb\nc")

    def test_a_misspelt_heading_in_the_drawing_is_reported(self):
        _, props = self.fill('<rect width="9" height="9" fill="{color}"/><text>{n}</text>', "n,colour\na,red")
        self.assertIn("{color}", props["warnings"][0])

    def test_photos_fill_their_shape(self):
        photo = Image.new("RGB", (80, 40), "blue")
        photo.paste("red", (20, 0, 60, 40))                             # the middle, which a square place shows
        turned = Image.Exif()
        turned[274] = 6
        lying = Image.new("RGB", (40, 80), "blue")
        lying.paste("red", (0, 0, 40, 40))                              # on the right once it is turned
        photos = {"faces/Mia.png": photo, "leo.jpg": self.saved(lying, "JPEG", exif=turned, quality=95), "notes.txt": b"-"}
        rows = "n,p\nmia,mia\nleo,faces/../leo.jpg\nnobody,\n".replace("faces/../", "")
        for shape in ('<circle id="{p}" cx="100" cy="50" r="40" fill="lime" stroke="black" stroke-width="4"/>',
                      '<ellipse id="{p}" cx="50" cy="25" rx="20" ry="20" fill="lime" transform="scale(2)"/>',
                      '<rect id="_x7B_p_x7D_" x="60" y="10" width="80" height="80" rx="40" style="fill:lime"/>'):
            with self.subTest(shape=shape):
                files, _ = self.fill(shape + '<text x="-99">{n}</text>', rows, photos)
                for x in (70, 100, 130):
                    self.near(files["mia.png"].getpixel((x, 50)), (255, 0, 0))
                self.near(files["leo.png"].getpixel((130, 50)), (255, 0, 0))
                self.near(files["leo.png"].getpixel((70, 50)), (0, 0, 255))
                self.assertEqual(files["nobody.png"].getpixel((100, 50)), (0, 255, 0))       # the shape as it was drawn
                for picture in files["mia.png"], files["leo.png"]:
                    self.assertEqual(picture.getpixel((62, 12)), (255, 255, 255))            # cut to the outline
        for link in ("href", "xlink:href"):
            image = f'<text x="-99">{{n}}</text><image {link}="{{p}}" x="60" y="10" width="80" height="80"/>'
            files, _ = self.fill(image, rows, photos)
            self.near(files["mia.png"].getpixel((62, 12)), (255, 0, 0))
            self.assertIsNone(self.ink(files["nobody.png"]))

    def test_the_colours_and_the_transparency_of_photos(self):
        clear = Image.new("RGBA", (40, 40), (255, 0, 0, 0))
        clear.paste((0, 0, 255, 255), (0, 0, 20, 40))
        key = self.saved(Image.new("L", (40, 40), 9), transparency=9)
        photos = {"clear.png": clear, "gray.png": Image.new("I;16", (40, 40), 32896), "ink.jpg": self.saved(
            Image.new("CMYK", (40, 40), (0, 255, 255, 0)), "JPEG", quality=95), "key.png": key}
        files, _ = self.fill('<image href="{p}" width="100" height="100"/>', "p\nclear\ngray\nink\nkey", photos)
        for name, place, colour in (("clear", (20, 50), (0, 0, 255)), ("clear", (80, 50), (255, 255, 255)),
                                    ("gray", (50, 50), (128, 128, 128)), ("ink", (50, 50), (255, 0, 0)),
                                    ("key", (50, 50), (255, 255, 255))):
            with self.subTest(name, place=place):
                self.near(files[name + ".png"].getpixel(place), colour, 30)

    def test_sizes(self):
        text = '<rect width="1000" height="500" fill="red"/><text x="-99">{n}</text>'
        for head, size, page in (('width="100mm" height="50mm" viewBox="0 0 1000 500"', (378, 189), (283.46, 141.73)),
                                 ('viewBox="0 0 1000 500"', (1000, 500), (750, 375)),
                                 ('width="100%" height="100%" viewBox="0,0,1000,500"', (1000, 500), (750, 375)),
                                 ('width="4in" height="2in"', (384, 192), (288, 144))):
            with self.subTest(head=head):
                files, _ = self.fill(text, "n\na", head=head)
                self.assertEqual(files["a.png"].size, size)
                self.assertEqual({files["a.png"].getpixel(place) for place in ((0, 0), (size[0] - 1, size[1] - 1))}, {(255, 0, 0)})
                box = re.search(rb"/MediaBox\s*\[\s*0\s+0\s+([\d.]+)\s+([\d.]+)", files["all.pdf"])
                self.near([float(side) for side in box.groups()], page, 0.1)
        for width in (333, 1081):
            files, props = self.fill(text, "n\na", head='viewBox="0 0 1000 567"', width=width)
            self.assertEqual(files["a.png"].size, (width, round(width * 0.567)))
            self.assertEqual((props["width"], props["height"]), files["a.png"].size)

    def test_single_pdfs_and_file_names(self):
        rows = "class,name\n1/a,Mia\n1/a,mia\n2,CON\n,??\n" + "x" * 200 + ",y"
        files, _ = self.fill("<text>{name}</text>", rows, format="pdf", name="{name}")
        self.assertEqual(list(files), ["Mia.pdf", "mia-2.pdf", "card-CON.pdf", "0004.pdf", "y.pdf", "all.pdf"])
        self.assertTrue(all(data.startswith(b"%PDF") for data in files.values()))
        self.assertEqual(len({bytes(data) for data in files.values()}), len(files))     # each has its own row
        files, _ = self.fill("<text>{name}</text>", rows, name="{row}-{class}")
        self.assertEqual(list(files)[:3], ["1-1-a.png", "2-1-a.png", "3-2.png"])
        self.assertLess(max(map(len, files)), 90)

    def test_fonts(self):
        text = '<text x="10" y="50" font-size="30" {}>{{n}} iii WWW</text>'
        fonts = typst.Fonts().families()
        files, props = self.fill(text.format('font-family="No Such Font"'), "n\na")
        self.assertEqual(props["warnings"], ["Font not installed, another one is used: No Such Font"])
        self.assertIsNotNone(self.ink(files["a.png"]))
        for how in ('font-family="No Such Font, {}"', "font-family=\"'{}', serif\"", 'style="font-size:30px;font-family:{}"'):
            made, props = self.fill(text.format(how.format("DejaVu Sans Mono")), "n\na")
            self.assertIn("DejaVu Sans Mono", fonts)            # it comes with the tool
            self.assertNotIn("warnings", props)
            left, _, right, _ = self.ink(made["a.png"])
            self.near((right - left,), (164,), 5)               # nine letters of one width

    def test_a_long_list_is_made_in_parts(self):
        files, _ = self.fill('<rect width="{row}" height="100"/><text x="-99">{n}</text>',
                             "n\n" + "\n".join(f"card {n}" for n in range(1, 61)))
        self.assertEqual(len(files), 61)
        for n in (1, 25, 26, 60):
            self.assertAlmostEqual(self.ink(files[f"card-{n}.png"])[2], n, delta=1)

    def test_the_same_input_gives_the_same_file(self):
        made = []
        for _ in range(2):
            self.fill("<text y='50'>{n}</text>", "n\nMia\nLeo")
            with open(os.path.join(self.tmp, "cards.zip"), "rb") as f:
                made.append(f.read())
        self.assertEqual(*made)

    def test_what_is_wrong_is_said_plainly(self):
        text, photo = "<text>{name}</text>", '<circle id="{p}" r="9"/>'
        for inside, rows, photos, words in (
                (text, "town\nRome", None, "no column {name}. It has: town"),
                (text, "name", None, "no rows"), (text, "", None, "empty"),
                (text, "name,name\na,b", None, "heading of its own"), (text, "name\na, b", None, "row 1 has more cells"),
                ("<text>Hello</text>", "name\na", None, "no field to fill"),
                (photo, "p\na.png", None, "ZIP with the pictures"),
                (photo, "p\n\"\"\na.png", {"b.png": Image.new("L", (9, 9))}, "asks for the picture a.png"),
                (photo, "p\na", {"a.png": Image.new("L", (9, 9)), "x/a.jpg": b""}, "has 2 of that name"),
                (photo, "p\na", {"a.png": b"no picture"}, "a.png cannot be read"),
                ("<text>", "name\na", None, "not a readable SVG")):
            with self.subTest(words):
                self.assertIn(words, self.fill(inside, rows, photos))
        self.assertIn("how large", self.fill(text, "name\na", head=""))
        self.assertIn("too large", self.fill(text, "name\na", width=20000, head='width="9" height="9"'))

    def test_nothing_outside_the_design_is_read(self):
        secret = os.path.join(self.tmp, "secret.png")
        Image.new("RGB", (9, 9), "red").save(secret)
        for link in ("secret.png", secret, "file://" + secret, "../secret.png"):
            files, props = self.fill(f'<image href="{link}" width="200" height="100"/><text y="-9">{{n}}</text>', "n\na")
            self.assertIsNone(self.ink(files["a.png"]))
            self.assertIn("missing", props["warnings"][0])
        files, _ = self.fill('<image xlink:href="data:,{n}" width="200" height="100"/><text y="-9">{n}</text>', f'n\n"{secret}"')
        self.assertIsNone(self.ink(next(iter(files.values()))))


if __name__ == "__main__":
    unittest.main()
