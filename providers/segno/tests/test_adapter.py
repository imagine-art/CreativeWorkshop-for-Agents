"""Provider tests for segno QR code adapter."""
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile

import segno

ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")


class SegnoTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.txt = os.path.join(self.tmp, "url.txt")
        with open(self.txt, "w", encoding="utf-8") as f:
            f.write("https://imagine-art.github.io/CreativeWorkshop-for-Agents/\n")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def call(self, *requests):
        lines = "".join(json.dumps({"jsonrpc": "2.0", "id": i, **r}) + "\n" for i, r in enumerate(requests))
        env = {**os.environ, "PYTHONUTF8": "1"}
        out = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=lines, capture_output=True,
                             text=True, encoding="utf-8", env=env).stdout
        return [json.loads(line) for line in out.splitlines()]

    def test_generates_svg_qr(self):
        vec = self.call({"method": "invoke", "params": {
            "capability": "design.code.qr@1",
            "settings": {"error_correction": "M", "scale": 6, "border": 2, "dark": "#111111", "light": "#ffffff"},
            "inputs": {"text": {"path": self.txt, "format": "txt"}}, "output_dir": self.tmp,
        }})[0]["result"]["outputs"]["vector"]
        with open(vec["path"], encoding="utf-8") as f:
            self.assertIn("<svg", f.read())
        self.assertGreater(vec["props"]["width"], 50)

    def test_short_text_is_not_a_micro_qr(self):
        with open(self.txt, "w", encoding="utf-8") as f:
            f.write("12345")
        vec = self.call({"method": "invoke", "params": {
            "capability": "design.code.qr@1", "settings": {},
            "inputs": {"text": {"path": self.txt, "format": "txt"}}, "output_dir": self.tmp,
        }})[0]["result"]["outputs"]["vector"]
        self.assertEqual(vec["props"]["version"], "1")

    def test_byte_order_mark_is_not_encoded(self):
        def svg(encoding):
            with open(self.txt, "w", encoding=encoding) as f:
                f.write("https://example.com\n")
            path = self.call({"method": "invoke", "params": {
                "capability": "design.code.qr@1", "settings": {},
                "inputs": {"text": {"path": self.txt, "format": "txt"}}, "output_dir": self.tmp,
            }})[0]["result"]["outputs"]["vector"]["path"]
            with open(path, encoding="utf-8") as f:
                return f.read()

        self.assertEqual(svg("utf-8-sig"), svg("utf-8"))

    def make(self, text=None, encoding="utf-8", **settings):
        if text is not None:
            with open(self.txt, "w", encoding=encoding) as f:
                f.write(text)
        reply = self.call({"method": "invoke", "params": {
            "capability": "design.code.qr@1", "settings": settings,
            "inputs": {"text": {"path": self.txt}}, "output_dir": self.tmp}})[0]
        if "error" in reply:
            return reply["error"]["message"]
        with open(reply["result"]["outputs"]["vector"]["path"], encoding="utf-8") as f:
            return f.read()

    def test_text_written_by_powershell(self):
        self.assertEqual(self.make("Caf\u00e9 \u0633\u0644\u0627\u0645\n", "utf-16"), self.make("Caf\u00e9 \u0633\u0644\u0627\u0645\n"))
        self.assertIn("Save the file as UTF-8", self.make("Caf\u00e9", "cp1252"))

    def test_a_code_nobody_could_see_is_refused(self):
        for dark, light in (("#ffffff", "#ffffff"), ("white", "#FFF"), ("#224488", "224488")):
            with self.subTest(dark=dark, light=light):
                self.assertIn("blank square", self.make(dark=dark, light=light))
        self.assertIn('class="qrline"', self.make(dark="#ffffff", light="#224488"))
        self.assertIn('class="qrline"', self.make(dark="#ffffff", light="transparent"))

    def test_alpha_is_part_of_the_code_colour(self):
        self.assertIn('class="qrline"', self.make(dark="#000", light="#0000"))
        self.assertIn("blank square", self.make(dark="#00000000", light="#ffffff00"))
        self.assertIn("blank square", self.make(dark="#0008", light="#000"))

    def test_text_that_is_too_long_says_what_to_do(self):
        text = "a" * 2000
        self.assertIn("(2000 characters). Shorten it, choose L", self.make(text, error_correction="H"))
        self.assertIn("<svg", self.make(text, error_correction="L"))

    def test_transparent_background(self):
        def svg(light):
            path = self.call({"method": "invoke", "params": {
                "capability": "design.code.qr@1", "settings": {"light": light, "dark": "#224488"},
                "inputs": {"text": {"path": self.txt}}, "output_dir": self.tmp}})[0]["result"]["outputs"]["vector"]["path"]
            with open(path, encoding="utf-8") as f:
                return f.read()

        solid, clear = svg("#ffffff"), svg("transparent")
        self.assertIn("#fff", solid)
        self.assertNotIn("#fff", clear)
        self.assertEqual((solid.count("<path"), clear.count("<path")), (2, 1))
        self.assertIn("#248", clear)
        self.assertEqual(svg("none"), clear)


class BatchTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def codes(self, text, encoding="utf-8", **settings):
        path = os.path.join(self.tmp, "list.csv")
        with open(path, "w", encoding=encoding, newline="") as f:
            f.write(text)
        line = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "design.code.qr-batch@1", "settings": settings, "inputs": {"list": {"path": path}}, "output_dir": tempfile.mkdtemp(dir=self.tmp)}}) + "\n"
        done = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=line, capture_output=True, text=True, encoding="utf-8")
        reply = json.loads(done.stdout)
        if "error" in reply:
            return reply["error"]["message"], None
        out = reply["result"]["outputs"]["archive"]
        with zipfile.ZipFile(out["path"]) as archive:
            self.files = {name: archive.read(name) for name in archive.namelist()}
        return json.loads(self.files["codes.json"]), out["props"]

    def test_every_row_gets_a_code_with_its_own_content(self):
        text = "table,room\n1,Garden\n2,Garden\n3,Hall & Bar\n"
        listed, props = self.codes(text, content="https://menu.example/?t={Table}", label="{room} {table}", format="both")
        self.assertEqual([row["content"] for row in listed], [f"https://menu.example/?t={n}" for n in (1, 2, 3)])
        self.assertEqual([row["file"] for row in listed], ["Garden-1.svg", "Garden-2.svg", "Hall-Bar-3.svg"])
        self.assertEqual((props["codes"], props["different"]), (3, 3))
        self.assertEqual(sum(name.endswith(".png") for name in self.files), 3)
        # The file holds exactly the squares of this content.
        body = io.BytesIO()
        segno.make_qr("https://menu.example/?t=2", error="M").save(body, kind="png", scale=16, border=4, dark="#000000", light="#ffffff")
        self.assertEqual(self.files["Garden-2.png"], body.getvalue())
        sheet = self.files["sheet.html"].decode()
        self.assertEqual((sheet.count("<figure>"), sheet.count("<svg")), (3, 3))
        self.assertIn("Hall &amp; Bar 3", sheet)

    def test_lists_as_people_save_them(self):
        for text, wanted in (("https://a.example/?x=1,2\nhttps://b.example\n", ["https://a.example/?x=1,2", "https://b.example"]),
                             ("name;url\r\nOne;https://a.example\r\n\r\nTwo;https://b.example\r\n", ["https://a.example", "https://b.example"]),
                             ("url\nhttps://a.example\n", ["https://a.example"]),
                             ('id\ttext\n7\t"Hello, ""you"""\n', ['Hello, "you"'])):
            for encoding in ("utf-8-sig", "utf-16"):
                with self.subTest(text=text, encoding=encoding):
                    self.assertEqual([row["content"] for row in self.codes(text, encoding)[0]], wanted)

    def test_single_column_template_and_quoted_link(self):
        listed, _ = self.codes("table\n1\n2\n", content="table-{Table}")
        self.assertEqual([row["content"] for row in listed], ["table-1", "table-2"])
        listed, _ = self.codes('url\n"https://menu.example/?a=1,2"\n')
        self.assertEqual(listed[0]["content"], "https://menu.example/?a=1,2")

    def test_names_that_repeat_or_are_not_allowed(self):
        listed, props = self.codes("name,url\nA/B,x\na b,y\na-b,y\ncon,z\nMüller,q\n,r\n")
        self.assertEqual([row["file"] for row in listed],
                         ["A-B.svg", "a-b-2.svg", "a-b-3.svg", "code-con.svg", "Müller.svg", "0006.svg"])
        self.assertEqual((props["different"], props["same_as_an_earlier_entry"]), (5, [3]))
        first = dict(self.files)
        self.codes("name,url\nA/B,x\na b,y\na-b,y\ncon,z\nMüller,q\n,r\n")
        self.assertEqual(first, self.files)

    def test_file_names_keep_vowel_signs(self):
        listed, _ = self.codes("name,url\nहिन्दी की किताब,x\nหนังสือ,x\nශ්\u200dරී ලංකා,x\n\u2764\ufe0f,x\n")
        self.assertEqual([row["file"] for row in listed], ["हिन्दी-की-किताब.svg", "หนังสือ.svg", "ශ්\u200dරී-ලංකා.svg", "0004.svg"])

    def test_codes_nobody_could_see_are_refused(self):
        for dark, light in (("white", "#ffffff"), ("#fff", "white"), ("#224488", "224488")):
            with self.subTest(dark=dark, light=light):
                self.assertIn("blank square", self.codes("https://a.example\n", dark=dark, light=light)[0])
        for light in ("#224488", "transparent"):
            with self.subTest(light=light):
                self.assertEqual(self.codes("https://a.example\n", dark="white", light=light)[1]["codes"], 1)

    def test_batch_preserves_black_on_transparent_and_refuses_invisible_ink(self):
        for fmt in ("svg", "png"):
            with self.subTest(format=fmt):
                self.assertEqual(self.codes("text\nhello", dark="#000000", light="#00000000", format=fmt)[1]["codes"], 1)
                self.assertIn("blank square", self.codes("text\nhello", dark="#0000", light="#fff0", format=fmt)[0])

    def test_rows_that_a_spreadsheet_leaves_empty_are_skipped(self):
        for text in ("name,url\na,x\n,\n,,\nb,y\n,\n", "name;url\r\na;x\r\n ; \r\nb;y\r\n;\r\n", "name,url\ra,x\r,\rb,y\r,,,\r"):
            with self.subTest(text=text):
                listed, props = self.codes(text, label="{row} {name}")
                self.assertEqual([row["file"] for row in listed], ["1-a.svg", "2-b.svg"])
        self.assertIn("entry 2 is empty", self.codes("name,url\na,x\nb,\n,\n")[0])        # half a row is a mistake
        self.assertIn("no rows", self.codes("name,url\n,\n,\n")[0])

    def test_first_record_is_not_a_heading_when_its_first_line_looks_like_one(self):
        text = '"Link\nhttps://a.example"\nhttps://b.example\n'
        rows, _ = self.codes(text)
        self.assertEqual([row["content"] for row in rows], ["Link\nhttps://a.example", "https://b.example"])

    def test_a_missing_first_value_is_not_a_blank_row(self):
        self.assertIn("entry 1 is empty", self.codes("\thttps://a.example\nhttps://b.example\n")[0])

    def test_extra_cells_in_a_plain_list_are_not_silently_lost(self):
        self.assertIn("row 2 has several cells", self.codes("text\na\tb\n")[0])

    def test_a_quoted_comma_in_the_first_value_is_not_a_heading(self):
        rows, _ = self.codes('"Hello, Ana\nBye"\nhttps://b.example\n')
        self.assertEqual([row["content"] for row in rows], ["Hello, Ana\nBye", "https://b.example"])

    def test_line_breaks_inside_a_cell_are_kept(self):
        card = "BEGIN:VCARD\nVERSION:3.0\nFN:Ana\n\nEND:VCARD"
        for text, wanted in ((f'text\n"{card}"\n\nhttps://a.example\n', [card, "https://a.example"]),
                             (f'"{card}"\n  \nhttps://a.example\n', [card, "https://a.example"]),
                             (f'\nname,text\nAna,"{card}"\n\nBob,x\n', [card, "x"])):
            for ending in ("\n", "\r\n", "\r"):
                with self.subTest(text=text, ending=ending):
                    self.assertEqual([row["content"] for row in self.codes(text.replace("\n", ending))[0]], wanted)

    def test_mistakes_in_the_list_are_named(self):
        for text, settings, words in (("a,b\n1,2\n", {"content": "{c}"}, "no column named c. The list has: a, b"),
                                      ("name,url\nx,\n", {}, "entry 1 is empty"), ("name,url\n", {}, "no rows"), ("\n", {}, "empty"),
                                      ("a,a\n1,2\n", {}, "heading of its own"), ("a,b\n1,2,3\n", {}, "row 2 has 3 cells"),
                                      ("url\n" + "x" * 3000 + "\n", {}, "entry 1 is too long"),
                                      ("url\nx\n", {"size_mm": 200}, "does not fit")):
            with self.subTest(words=words):
                self.assertIn(words, self.codes(text, **settings)[0])


if __name__ == "__main__":
    unittest.main()
