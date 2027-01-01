"""Provider tests for segno QR code adapter."""
import base64
import gzip
import io
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile
from unittest import mock

import resvg_py
import segno
import zxingcpp
from PIL import Image, ImageChops, ImageCms, ImageDraw

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
ADAPTER = os.path.join(SRC, "adapter.py")
sys.path.insert(0, SRC)
import branded  # noqa: E402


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


LINK = "https://imagine.art/oss"
LONG = LINK + "/campaigns/winter-2027/poster?utm_source=poster&utm_medium=print&utm_campaign=winter-2027&city=lahore"
DISC = '''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 80 80"><style>path{fill:#ffff00}.a{fill:#ff0000}</style>
<script>alert(1)</script><circle class="a" cx="40" cy="40" r="30" onclick="alert(2)"/><path d="M35 35h10v10H35z"/></svg>'''
PIXELS = 10         # per small square, when a finished code is looked at


class BrandedTests(unittest.TestCase):
    """What the finished file promises, checked in the finished file."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def file(self, name, content):
        path = os.path.join(self.tmp, name)
        if isinstance(content, Image.Image):
            content.save(path)
        else:
            with open(path, "wb") as f:
                f.write(content.encode() if isinstance(content, str) else content)
        return path

    def make(self, text=LINK, logo=None, **settings):
        """The finished drawing. Its facts are kept in self.props."""
        out = tempfile.mkdtemp(dir=self.tmp)
        made = branded.write(text, logo, settings, out)["vector"]
        self.assertEqual(os.listdir(out), [os.path.basename(made["path"])])
        self.props = made["props"]
        self.size = 17 + 4 * int(self.props["version"])
        with open(made["path"], encoding="utf-8") as f:
            return f.read()

    def refusal(self, *args, **settings):
        with self.assertRaises(ValueError) as caught:
            self.make(*args, **settings)
        return str(caught.exception)

    def look(self, drawing, squares=None, background="#ffffff"):
        """The drawing as pixels."""
        drawn = resvg_py.svg_to_bytes(svg_string=drawing, width=(squares or self.size + 8) * PIXELS, background=background)
        return Image.open(io.BytesIO(bytes(drawn))).convert("RGBA")

    def read(self, picture):
        return [code.text for code in zxingcpp.read_barcodes(picture.convert("RGB"), formats=zxingcpp.BarcodeFormat.QRCode)]

    def middle(self, picture, row, column, border=4):
        """The colour in the middle of a small square."""
        return picture.getpixel(((column + border) * PIXELS + PIXELS // 2, (row + border) * PIXELS + PIXELS // 2))[:3]

    def test_every_look_reads_back(self):
        looks = set()
        for dots in ("square", "rounded", "round"):
            for corners in ("square", "rounded", "round"):
                with self.subTest(dots=dots, corners=corners):
                    drawing = self.make(dots=dots, corners=corners)
                    self.assertEqual(self.read(self.look(drawing)), [LINK])
                    looks.add(drawing)
        self.assertEqual(len(looks), 9)

    def test_every_square_is_where_a_plain_code_has_it(self):
        plain = segno.make_qr(LONG, error="H")
        size = len(plain.matrix)
        for dots in ("square", "rounded", "round"):
            with self.subTest(dots=dots):
                picture = self.look(self.make(LONG, dots=dots, corners="square"))
                self.assertEqual(self.size, size)
                wrong = [(r, c) for r in range(size) for c in range(size)
                         if self.middle(picture, r, c) != ((0, 0, 0) if plain.matrix[r][c] else (255, 255, 255))]
                self.assertEqual(wrong, [])
        # With square dots and corners it is the plain code to the pixel, without hairlines between the squares.
        body = io.BytesIO()
        plain.save(body, kind="png", scale=PIXELS, border=4)
        same = self.look(self.make(LONG, dots="square", corners="square")).convert("RGB")
        self.assertIsNone(ImageChops.difference(same, Image.open(body).convert("RGB")).getbbox())
        # OpenCV's scanner misses many rounded marks, so nobody gets them without asking.
        self.assertEqual(self.make(LONG), self.make(LONG, dots="rounded", corners="square"))
        # Rounded marks still pass from dark to light at the right places on the lines that a scanner follows.
        at = segno.consts.ALIGNMENT_POS[int(self.props["version"]) - 2]
        small = [(r, c, 2) for r in at for c in at if (r, c) not in ((at[0], at[0]), (at[0], at[-1]), (at[-1], at[0]))]
        self.assertGreater(len(small), 5)
        for corners in ("rounded", "round"):
            picture = self.look(self.make(LONG, corners=corners, dots="square"))
            for r, c, reach in [(3, 3, 3), (3, size - 4, 3), (size - 4, 3, 3)] + small:
                self.assertEqual(self.middle(picture, r - reach, c - reach), (0, 0, 0) if corners == "rounded" else (255, 255, 255))
                self.assertEqual(picture.getpixel(((c - reach + 4) * PIXELS, (r - reach + 4) * PIXELS))[:3], (255, 255, 255))
                for step in range(-reach, reach + 1):
                    dark = abs(step) != reach - 1
                    for square in ((r, c + step), (r + step, c)):
                        self.assertEqual(self.middle(picture, *square), (0, 0, 0) if dark else (255, 255, 255), (corners, *square))

    def test_rounded_dots_join_only_where_they_share_a_side(self):
        dark = segno.make_qr(LONG, error="H").matrix
        picture = self.look(self.make(LONG, dots="rounded"))
        at = segno.consts.ALIGNMENT_POS[int(self.props["version"]) - 2]
        near = {(r + down, c + across) for r in at for c in at for down in range(-3, 4) for across in range(-3, 4)}
        seen = set()
        for r in range(9, self.size - 8):
            for c in range(9, self.size - 8):
                if not dark[r][c] or (r, c) in near:
                    continue
                for down, across in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
                    joined = bool(dark[r + down][c] or dark[r][c + across])
                    x, y = ((c + 4) * PIXELS + (0 if across < 0 else PIXELS - 1), (r + 4) * PIXELS + (0 if down < 0 else PIXELS - 1))
                    self.assertEqual(picture.getpixel((x, y))[0] < 60, joined, (r, c, down, across))
                    seen.add((joined, bool(dark[r + down][c + across])))
        self.assertEqual(len(seen), 4)

    def test_a_logo_leaves_the_marks_and_the_lines_alone(self):
        wide = self.file("wide.svg", '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 90 30"><path fill="red" d="M0 0h90v30H0z"/></svg>')
        for level, percent in (("Q", 16), ("H", 30), ("M", 20)):
            with self.subTest(level=level, percent=percent):
                picture = self.look(self.make("a", wide, error_correction=level, logo_size=percent, dots="square", corners="square"))
                plain = segno.make_qr("a", error=level, version=int(self.props["version"])).matrix
                for r in range(self.size):
                    for c in range(self.size):
                        if not (8 < r < self.size - 8 and 8 < c < self.size - 8):
                            self.assertEqual(self.middle(picture, r, c)[0] < 60, bool(plain[r][c]), (r, c))

    def test_the_logo_has_an_even_empty_space_and_the_size_that_was_asked(self):
        shapes = {"disc": DISC, "wide": '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 90 30"><path fill="red" d="M0 0h90v30H0z"/></svg>',
                  "tall": '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 30 90"><path fill="red" d="M5 5h20v80H5z"/></svg>'}
        for name, drawing in shapes.items():
            for text, percent in ((LINK, 22), (LONG, 14), (LONG, 26), ("x" * 170, 30)):
                with self.subTest(logo=name, percent=percent, text=len(text)):
                    picture = self.look(self.make(text, self.file("logo.svg", drawing), logo_size=percent, dots="square")).convert("RGB")
                    red, green, _ = picture.split()
                    logo = ImageChops.multiply(red.point(lambda v: 255 * (v > 200)), green.point(lambda v: 255 * (v < 60)))
                    ink = red.point(lambda v: 255 * (v < 60))
                    left, top, right, bottom = logo.getbbox()
                    self.assertAlmostEqual((left + right) / 2, picture.width / 2, delta=1)
                    self.assertAlmostEqual((top + bottom) / 2, picture.height / 2, delta=1)
                    self.assertLessEqual(abs(max(right - left, bottom - top) / PIXELS - self.size * percent / 100), 1)
                    self.assertAlmostEqual((right - left) / (bottom - top), {"disc": 1, "wide": 3, "tall": 0.25}[name], delta=0.05)
                    near = logo.copy()          # everything within half a square of the logo
                    for across in range(-5, 6):
                        for down in range(-5, 6):
                            if across ** 2 + down ** 2 <= 25:
                                near = ImageChops.lighter(near, ImageChops.offset(logo, across, down))
                    self.assertIsNone(ImageChops.multiply(near, ink).getbbox())

    def test_a_code_with_a_logo_reads_when_as_much_again_is_dirty(self):
        logo, dice = self.file("logo.svg", DISC), random.Random(7)
        for text, settings in ((LINK, {}), (LONG, {"logo_size": 25}), (LINK, {"error_correction": "M", "logo_size": 18}), ("a", {"logo_size": 30, "dots": "round"})):
            with self.subTest(text=len(text), **settings):
                picture = self.look(self.make(text, logo, **settings)).convert("RGB")
                order, repairs = branded._blocks(int(self.props["version"]), self.props["error"])
                words = {}
                for square, word in branded._codewords(int(self.props["version"])).items():
                    words.setdefault(word, []).append(square)
                spare = repairs * self.props["repairs_left_percent"] // 100
                self.assertGreaterEqual(spare, repairs // 2)
                around = [(r, c) for r in range(self.size) for c in range(self.size)
                          if max(abs(r - self.size // 2), abs(c - self.size // 2)) > self.size * 0.25]
                pen = ImageDraw.Draw(picture)
                for block in range(max(order) + 1):
                    mine = [word for word, of in enumerate(order) if of == block and set(words[word]) <= set(around)]
                    for word in dice.sample(mine, spare):
                        r, c = dice.choice(words[word])
                        colour = tuple(255 - v for v in self.middle(picture, r, c))
                        pen.rectangle([((c + 4) * PIXELS, (r + 4) * PIXELS), ((c + 5) * PIXELS - 1, (r + 5) * PIXELS - 1)], fill=colour)
                self.assertEqual(self.read(picture), [text])

    def test_a_logo_that_hides_too_much_is_refused_with_a_size_that_works(self):
        logo = self.file("logo.svg", DISC)
        for level, text in (("L", LINK), ("M", LINK), ("H", LONG)):
            with self.subTest(level=level):
                message = self.refusal(text, logo, error_correction=level, logo_size=50)
                largest = int(re.search(r"Make logo_size (\d+) or smaller", message)[1])
                self.assertEqual("choose error correction H" in message, level != "H")
                self.assertEqual(self.read(self.look(self.make(text, logo, error_correction=level, logo_size=largest))), [text])
                self.refusal(text, logo, error_correction=level, logo_size=largest + 1)

    def test_colours_that_scan_badly_are_refused_with_one_that_works(self):
        for name in ("dark", "dark_end", "corner_color"):
            with self.subTest(setting=name):
                message = self.refusal(**{name: "#25d366"})
                self.assertTrue(message.startswith(f"{name} #25d366 is too close to the background"), message)
                better = re.search(r"Use (#[0-9a-f]{6}) or darker", message)[1]
                self.assertEqual(self.read(self.look(self.make(**{name: better}))), [LINK])
                self.assertGreaterEqual(self.props["contrast"], 2.5)
        orange, black = "#f97316", "#000000"        # strong enough on its own, and lost next to black
        for name, beside, parts in (("corner_color", "dark", "dots"), ("dark", "corner_color", "corner marks")):
            with self.subTest(setting=name, beside=beside):
                message = self.refusal(**{name: orange, beside: black})
                self.assertTrue(message.startswith(f"{name} {orange} is much paler than the {parts}"), message)
                better = re.search(r"Use (#[0-9a-f]{6}) or darker", message)[1]
                self.assertEqual(self.read(self.look(self.make(**{name: better, beside: black}))), [LINK])
                self.assertEqual(self.read(self.look(self.make(**{name: orange, beside: orange}))), [LINK])
        for fade in ((orange, black), (black, orange)):         # its neighbours are always nearly as dark
            self.assertEqual(self.read(self.look(self.make(dark=fade[0], dark_end=fade[1]))), [LINK])
        self.assertIn("not darker than the background", self.refusal(dark="#ffffff", light="#112244"))
        self.assertIn("Choose a lighter background", self.refusal(dark="#222222", light="#333333"))
        self.assertIn("dark '#11224480' is see-through", self.refusal(dark="#11224480"))
        self.assertIn("light 'mauve-ish' is not a colour", self.refusal(light="mauve-ish"))

    def test_fade_corners_and_background_take_their_colours(self):
        drawing = self.make(dark="#aa0000", dark_end="#0000aa", light="#eeffee", border=2, scale=7, dots="square", corners="square")
        picture = self.look(drawing, self.size + 4)
        first, last = self.middle(picture, 0, 0, 2), self.middle(picture, *next(
            (n, n) for n in range(self.size - 1, 0, -1) if self.middle(picture, n, n, 2) != (238, 255, 238)), 2)
        self.assertGreater(first[0], 150)
        self.assertGreater(last[2], 150)
        self.assertEqual(picture.convert("RGB").getpixel((2, 2)), (238, 255, 238))
        self.assertIn(f'width="{7 * (self.size + 4)}" height="{7 * (self.size + 4)}"', drawing)
        self.assertEqual((self.props["width"], self.props["height"]), (7 * (self.size + 4), 7 * (self.size + 4)))
        picture = self.look(self.make(dark="#003300", corner_color="#990000", light="transparent"), background=None)
        self.assertEqual([self.middle(picture, 0, c) for c in (3, self.size - 4)], [(153, 0, 0)] * 2)
        self.assertEqual(self.middle(picture, self.size - 4, 3), (153, 0, 0))
        self.assertEqual(self.middle(picture, 6, 8), (0, 51, 0))
        self.assertEqual(picture.getchannel("A").getpixel((2, 2)), 0)

    def test_an_svg_logo_stays_a_drawing_and_keeps_to_itself(self):
        stops = '<stop offset="0.8" stop-color="#ff0000"/><stop offset="1" stop-color="#990000"/>'
        fade = DISC.replace("<style>", f'<linearGradient id="fade">{stops}</linearGradient><style>').replace("fill:#ff0000", "fill:url(#fade)")
        names = []
        for logo in (DISC, fade, fade.replace("35h10", "35h9")):
            drawing = self.make(LINK, self.file("logo.svg", logo), dark="#004400", dark_end="#000044")
            for word in ("<image", "script", "alert", "onclick", "<style"):
                self.assertNotIn(word, drawing)
            names.append(re.findall(r'\bid="([^"]+)"', drawing))
            picture, half = self.look(drawing), self.size // 2
            self.assertEqual(self.middle(picture, half, half), (255, 255, 0))
            self.assertEqual(self.middle(picture, half, half - 2), (255, 0, 0))
            red, green, blue = self.middle(picture, 0, 3)
            self.assertTrue(red == 0 and green > 40 and blue < 28, "the logo changed the colour of the code")
        self.assertEqual([len(found) for found in names], [1, 2, 2])
        # On a page with several codes, a name that is used twice would give the second code the colours of the first.
        self.assertEqual(set(names[1]) & set(names[2]), set(names[0]))
        self.assertNotIn(names[0][0], self.make(dark="#004400", dark_end="#440000"))
        plain = self.make(LINK, self.file("logo.svg", DISC))
        design_app = ('<?xml version="1.0" encoding="iso-8859-1"?><!DOCTYPE svg [<!ENTITY ns_svg "http://www.w3.org/2000/svg">]>'
                      + DISC.replace("http://www.w3.org/2000/svg", "&ns_svg;").replace("<style>", "<style><![CDATA[").replace("</style>", "]]></style>"))
        self.assertEqual(design_app.count("ns_svg") + design_app.count("CDATA"), 3)
        for saved in (gzip.compress(DISC.encode()), DISC.encode("utf-16"), DISC.encode("utf-8-sig"), design_app):
            self.assertEqual(self.make(LINK, self.file("logo.svg", saved)), plain)

    def test_an_svg_logo_that_would_lose_a_part_is_refused(self):
        start = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 80 80"><circle cx="40" cy="40" r="30"/>'
        lettering = start + '<text x="9" y="50" font-family="A Font Nobody Has">ACME</text></svg>'
        self.assertIn("font is not on this computer", self.refusal(LINK, self.file("logo.svg", lettering)))
        inside = io.BytesIO()
        Image.new("RGB", (8, 8), "#ff0000").save(inside, "PNG")
        inline = "data:image/png;base64," + base64.b64encode(inside.getvalue()).decode()
        for kind in ("avif", "bmp", "svg+xml"):         # browsers show these as well
            self.assertIn("format that cannot be used", self.refusal(LINK, self.file(
                "logo.svg", start + f'<image href="{inline.replace("png", kind, 1)}" width="80" height="80"/></svg>')))
        for link, colour in ((" " + inline, (255, 0, 0)), ("", (0, 0, 0))):     # an empty link draws nothing, so nothing is lost
            drawing = self.make(LINK, self.file("logo.svg", start + f'<image href="{link}" width="80" height="80"/></svg>'))
            self.assertEqual(self.middle(self.look(drawing), self.size // 2, self.size // 2), colour)

    def test_an_svg_logo_cannot_bring_in_a_picture_from_this_computer(self):
        secret = self.file("secret.png", Image.new("RGB", (8, 8), "#ff0000")).replace("\\", "/")
        os.mkdir(os.path.join(self.tmp, "logos"))
        start = '<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" viewBox="0 0 80 80"><circle cx="40" cy="40" r="30"/>'
        picture = start + '<image {}="{}" width="80" height="80"/></svg>'
        direct = picture.format("href", secret)
        ways = {"direct": direct, "from the folder": picture.format("xlink:href", "../secret.png"), "web": picture.format("href", "https://example.com/a.png"),
                "letter by letter": picture.format("href", "&#47;" + secret[1:]), "file": picture.format("href", "file://" + secret),
                "entity": f'<!DOCTYPE svg [<!ENTITY where "{secret}">]>' + picture.format("href", "&where;"), "packed": gzip.compress(direct.encode()),
                "other letters": direct.encode("utf-16"), "nested": picture.format("href", "data:image/svg+xml;base64," + base64.b64encode(direct.encode()).decode()),
                "filter": start + f'<filter id="f"><feImage href="{secret}"/></filter><path d="M9 9h60v60H9z" filter="url(#f)"/></svg>'}
        for way, content in ways.items():
            with self.subTest(way=way):
                self.assertIn("needs a picture from another file", self.refusal(LINK, self.file(os.path.join("logos", "logo.svg"), content)))

    def test_picture_logos_of_every_kind(self):
        art = Image.new("RGBA", (120, 120))
        ImageDraw.Draw(art).rectangle((20, 40, 99, 79), fill="#ff0000")
        ImageDraw.Draw(art).rectangle((20, 40, 39, 79), fill="#0000ff")          # blue on the left, then red
        flat = Image.alpha_composite(Image.new("RGBA", art.size, "white"), art).convert("RGB")
        turned, exif = flat.transpose(Image.Transpose.ROTATE_90), Image.Exif()
        exif[0x112] = 6
        turned.save(os.path.join(self.tmp, "turned.jpg"), exif=exif, quality=95, subsampling=0)
        logos = {"clear": self.file("clear.png", art), "few colours": self.file("few.png", art.quantize(8)), "flat": self.file("flat.png", flat),
                 "webp": self.file("small.webp", art), "print": self.file("print.tif", flat.convert("CMYK")), "turned": os.path.join(self.tmp, "turned.jpg")}
        for name, logo in logos.items():
            with self.subTest(logo=name):
                picture, half = self.look(self.make(LINK, logo)), self.size // 2
                for column, wanted in ((half - 3, (0, 0, 255)), (half, (255, 0, 0)), (half + 3, (255, 0, 0))):
                    self.assertLess(max(abs(a - b) for a, b in zip(self.middle(picture, half, column), wanted)), 40, (name, column))
                self.assertEqual(self.middle(picture, half - 3, half), (255, 255, 255))      # 2:1, so there is nothing above
        swapped = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()        # a profile in which red means green
        swapped = swapped.replace(b"rXYZ", b"-XYZ", 1).replace(b"gXYZ", b"rXYZ", 1).replace(b"-XYZ", b"gXYZ", 1)
        Image.new("RGB", (60, 60), "#ff0000").save(os.path.join(self.tmp, "profile.png"), icc_profile=swapped)
        red, green, _ = self.middle(self.look(self.make(LINK, os.path.join(self.tmp, "profile.png"))), self.size // 2, self.size // 2)
        self.assertGreater(green, red + 100)
        deep = Image.new("I", (60, 60), 65535)
        deep.paste(20000, (10, 10, 50, 50))
        grey = self.middle(self.look(self.make(LINK, self.file("deep.png", deep.convert("I;16")))), self.size // 2, self.size // 2)
        self.assertLess(abs(grey[0] - 78), 3)

    def test_a_photo_takes_little_room_and_flat_art_stays_exact(self):
        photo = self.make(LINK, self.file("photo.png", Image.effect_noise((1500, 1500), 40).convert("RGB")))
        self.assertIn("data:image/jpeg;base64", photo)
        stored = Image.open(io.BytesIO(base64.b64decode(re.search(r'base64,([^"]+)"', photo)[1])))
        self.assertEqual(stored.size, (1024, 1024))
        self.assertIn("data:image/png;base64", self.make(LINK, self.file("flat.png", Image.new("RGB", (300, 300), "#ff0000"))))

    def test_logo_files_that_cannot_be_used_say_why(self):
        art = io.BytesIO()
        Image.effect_noise((300, 300), 60).save(art, "PNG")
        for name, content, words in (("cut.png", art.getvalue()[:2000], "the logo cannot be read"), ("notes.txt", "hello", "must be a picture or an SVG"),
                                     ("packed.svg", gzip.compress(DISC.encode())[:-20], "must be a picture or an SVG"), ("page.html", "<html><body/></html>", "must be a picture or an SVG"),
                                     ("empty.svg", '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 9 9"/>', "cannot be seen on this background"),
                                     ("white.svg", DISC.replace("#ff0000", "#fff").replace("#ffff00", "#fff"), "cannot be seen on this background")):
            with self.subTest(file=name):
                self.assertIn(words, self.refusal(LINK, self.file(name, content)))
        self.make(LINK, self.file("white.svg", DISC.replace("#ff0000", "#fff")), light="#ffe8c0")

    def test_a_code_that_does_not_read_back_is_not_handed_over(self):
        drawing = self.make()
        self.assertTrue(branded.reads(drawing, self.size + 8, LINK))
        self.assertFalse(branded.reads(drawing, self.size + 8, LINK + "/"))
        wide = self.size + 8
        dirty = drawing.replace("</svg>", f'<path fill="#fff" d="M0 {wide * 0.55}h{wide}v{wide * 0.2}H0z"/></svg>')
        self.assertFalse(branded.reads(dirty, wide, LINK))
        with mock.patch.object(branded, "reads", return_value=False):
            self.assertIn("could not be read back", self.refusal())

    def test_text_of_every_kind(self):
        # Western letters, Japanese and all others are each written into a code in a way of their own.
        for text in ("\u00a35 off", "caf\u00e9", "\u6771\u4eac", "\u0645\u0631\u062d\u0628\u0627",
                     "Caf\u00e9 \u0633\u0644\u0627\u0645 \U0001f600", "WIFI:T:WPA;S:Caf\u00e9;P:pass word;;", "BEGIN:VCARD\nFN:Ada\nEND:VCARD", "12345"):
            with self.subTest(text=text):
                self.assertEqual(self.read(self.look(self.make(text))), [text])
        self.assertIn("(2000 characters). Shorten it", self.refusal("a" * 2000))

    def test_the_utility_with_and_without_a_logo(self):
        text, logo = self.file("url.txt", LINK + "\n"), self.file("logo.svg", DISC)

        def ask(inputs, **settings):
            line = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
                "capability": "design.code.qr-branded@1", "settings": settings, "inputs": inputs, "output_dir": tempfile.mkdtemp(dir=self.tmp)}}) + "\n"
            return json.loads(subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=line, capture_output=True, text=True, encoding="utf-8").stdout)

        files = []
        for inputs in ({"text": {"path": text}}, {"text": {"path": text}, "logo": {"path": logo}}, {"text": {"path": text}, "logo": {"path": logo}}):
            made = ask(inputs)["result"]["outputs"]["vector"]
            self.size = 17 + 4 * int(made["props"]["version"])
            with open(made["path"], encoding="utf-8") as f:
                files.append(f.read())
            self.assertEqual(self.read(self.look(files[-1])), [LINK])
        self.assertNotEqual(files[0], files[1])
        self.assertEqual(files[1], files[2])            # the same request gives the same file
        self.assertIn("is empty", ask({"text": {"path": self.file("blank.txt", " \n")}})["error"]["message"])


if __name__ == "__main__":
    unittest.main()
