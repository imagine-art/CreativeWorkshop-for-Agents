"""Tests for instant prints. They measure the printed PDF in millimetres and read the pixels of the sheets."""
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile
import zlib

from PIL import Image, ImageCms, ImageDraw

ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")
sys.path.insert(0, os.path.dirname(ADAPTER))
import instant_prints  # noqa: E402
import labels  # noqa: E402

RED, GREEN, BLUE, YELLOW = (220, 30, 30), (30, 170, 60), (30, 60, 220), (240, 200, 20)
MM = 72 / 25.4
DEFAULTS = {"film": "classic", "paper": "a4", "orientation": "auto", "frame_color": "white", "tone": "none",
            "caption_text": "", "bleed_mm": 2, "cut_marks": True}
PT = 25.4 / 72


def pdf_objects(path):
    """The objects of a PDF by number, each as its dictionary and its decoded stream (or None)."""
    with open(path, "rb") as f:
        data = f.read()
    found = {}
    for m in re.finditer(rb"(?m)^(\d+) 0 obj\n", data):
        start = m.end()
        end = data.find(b"endobj", start)
        stream = data.find(b"\nstream\n", start, end)
        if stream < 0:
            found[int(m.group(1))] = (data[start:end], None)
            continue
        head = data[start:stream]
        length = int(re.search(rb"/Length (\d+)", head).group(1))
        body = data[stream + 8:stream + 8 + length]
        if b"/FlateDecode" in head:
            body = zlib.decompress(body)
        found[int(m.group(1))] = (head, body)
    return found


def pdf_pages(path):
    """Each page of the PDF: its size in mm, the frame rectangles (x, y, w, h) in mm from the top left, the picture
    rectangles, the cut marks as lines, and whether the pictures are in sRGB."""
    objects = pdf_objects(path)
    srgb = any(body and b"s\x00R\x00G\x00B" in body and b"acsp" in body for _, body in objects.values())
    pages = []
    for number in sorted(objects):
        head = objects[number][0]
        if not re.search(rb"/Type\s*/Page\b", head):
            continue
        box = [float(v) for v in re.search(rb"/MediaBox\s*\[([^\]]*)\]", head).group(1).split()]
        width, height = (box[2] - box[0]) * PT, (box[3] - box[1]) * PT
        content = objects[int(re.search(rb"/Contents (\d+) 0 R", head).group(1))][1].decode("latin1")
        frames = []
        for m in re.finditer(r"q 1 0 0 -1 ([\d.]+) ([\d.]+) cm/c\d+ cs [\d.]+ [\d.]+ [\d.]+ scn 0 0 m ([\d.]+) 0 l [\d.]+ ([\d.]+) l",
                             content):
            x, y, w, h = (float(v) for v in m.groups())
            frames.append((x * PT, height - y * PT, w * PT, h * PT))   # the cm puts the top edge at y
        pictures = []
        for m in re.finditer(r"q ([\d.]+) 0 0 ([\d.]+) ([\d.]+) ([\d.]+) cm/x\d+ Do", content):
            w, h, x, y = (float(v) for v in m.groups())
            pictures.append((x * PT, height - (y + h) * PT, w * PT, h * PT))
        marks = []
        for m in re.finditer(r"q 1 0 0 -1 ([\d.]+) ([\d.]+) cm/c\d+ CS [^\n]*? 0 0 m ([\d.]+) ([\d.]+) l\nS", content):
            x, y, dx, dy = (float(v) * PT for v in m.groups())
            y = height - y              # the PDF measures up from the bottom of the sheet
            marks.append((x, y, x + dx, y + dy))
        order = lambda r: (round(r[1], 1), round(r[0], 1))
        frames.sort(key=order)
        pictures.sort(key=order)
        pages.append({"size": (width, height), "frames": frames, "pictures": pictures, "marks": marks,
                      "srgb": srgb})
    return pages


def pdf_caption_runs(path):
    """Caption text drawn on the first page, read from the PDF itself without an outside program: (x, y, text, rtl),
    with x and y in mm from the top left. Typst writes each run at its own place and maps its glyphs to Unicode."""
    objects = pdf_objects(path)
    page = next(objects[n][0] for n in sorted(objects) if re.search(rb"/Type\s*/Page\b", objects[n][0]))
    height = float(re.search(rb"/MediaBox\s*\[([^\]]*)\]", page).group(1).split()[3])
    content = objects[int(re.search(rb"/Contents (\d+) 0 R", page).group(1))][1]
    resources = objects[int(re.search(rb"/Resources (\d+) 0 R", page).group(1))][0]
    fonts = {}
    listed = re.search(rb"/Font\s*<<(.*?)>>", resources, re.S)
    for name, number in re.findall(rb"/(\w+)\s+(\d+) 0 R", listed.group(1) if listed else b""):
        font = objects[int(number)][0]
        mapping = {}
        unicode = re.search(rb"/ToUnicode (\d+) 0 R", font)
        if unicode:
            cmap = objects[int(unicode.group(1))][1]
            for chars in re.findall(rb"beginbfchar(.*?)endbfchar", cmap, re.S):
                for code, value in re.findall(rb"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]*)>", chars):
                    mapping[int(code, 16)] = bytes.fromhex(value.decode()).decode("utf-16-be")
            for ranges in re.findall(rb"beginbfrange(.*?)endbfrange", cmap, re.S):
                for low, high, value in re.findall(rb"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>", ranges):
                    for offset in range(int(high, 16) - int(low, 16) + 1):
                        start = int(value, 16) + offset
                        mapping[int(low, 16) + offset] = start.to_bytes(len(value) // 2, "big").decode("utf-16-be")
        fonts[name] = mapping

    token = re.compile(
        rb"/\w+\s*<<.*?>>\s*BDC|/\w+\s+BMC|EMC|"
        rb"/\w+\s+[-\d.]+\s+Tf|"
        rb"\((?:\\[\s\S]|[^()\\]|\((?:\\[\s\S]|[^()\\])*\))*\)|"
        rb"<[0-9A-Fa-f\s]*>", re.S)
    runs = []
    for run in re.finditer(rb"q 1 0 0 -1 ([-\d.]+) ([-\d.]+) cm[^\n]*\n(BT[\s\S]*?\nET)", content):
        body = run.group(3)
        if b"BT" not in body:
            continue
        x, y = float(run.group(1)) * PT, (height - float(run.group(2))) * PT
        current, output, marked = {}, [], []

        def emit(value):
            if not any(entry["actual"] is not None for entry in marked):
                output.append(value)

        for match in token.finditer(body[body.index(b"BT"):]):
            part = match.group(0)
            if part.endswith(b"BDC") or part.endswith(b"BMC"):
                actual = re.search(rb"/ActualText\s*<([0-9A-Fa-f]*)>", part)
                if actual:
                    value = bytes.fromhex(actual.group(1).decode())
                    decoded = value[2:].decode("utf-16-be") if value.startswith(b"\xfe\xff") else value.decode("latin1")
                    emit(decoded)
                marked.append({"actual": actual.group(1) if actual else None,
                               "reversed": b"/ReversedChars" in part, "start": len(output)})
            elif part == b"EMC":
                if marked:
                    entry = marked.pop()
                    if entry["reversed"]:
                        output[entry["start"]:] = reversed(output[entry["start"]:])
            elif part.endswith(b"Tf"):
                current = fonts[part[1:].split()[0]]
            else:
                data = b"".join(labels._strings(part)) if part.startswith(b"(") else bytes.fromhex(part[1:-1].decode())
                for at in range(0, len(data), 2):
                    emit(current.get(int.from_bytes(data[at:at + 2], "big"), ""))
        text = "".join(output)
        runs.append((x, y, text, b"/ReversedChars" in body))
    return runs


def pdf_caption_text(runs, rtl=False):
    """Join the runs of one caption in reading order, line by line."""
    if rtl:
        return " ".join("".join(run[2] for run in sorted(runs, key=lambda r: -r[0])).split())
    lines = []
    for run in sorted(runs, key=lambda r: r[1]):
        if lines and abs(run[1] - lines[-1][0][1]) < 0.5:
            lines[-1].append(run)
        else:
            lines.append([run])
    return " ".join(" ".join("".join(run[2] for run in sorted(line, key=lambda r: r[0])) for line in lines).split())


def quarters(width, height):
    """A picture whose top left, top right, bottom left and bottom right quarters are red, green, blue and yellow."""
    picture = Image.new("RGB", (max(width, 2), max(height, 2)))
    draw = ImageDraw.Draw(picture)
    w, h = picture.size
    for (x, y), colour in zip(((0, 0), (1, 0), (0, 1), (1, 1)), (RED, GREEN, BLUE, YELLOW)):
        draw.rectangle([x * w // 2, y * h // 2, (x + 1) * w // 2 - 1, (y + 1) * h // 2 - 1], fill=colour)
    return picture.crop((0, 0, width, height)) if (width, height) != picture.size else picture


def near(pixel, colour, slack=40):
    return all(abs(a - b) <= slack for a, b in zip(pixel[:3], colour))


class InstantPrintTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.photos = self.zip([("01.png", quarters(600, 600), {})])

    def save(self, picture, name, **options):
        path = os.path.join(self.tmp, name)
        picture.save(path, **options)
        return path

    def zip(self, items, name=None):
        path = os.path.join(tempfile.mkdtemp(dir=self.tmp), name or "photos.zip")
        with zipfile.ZipFile(path, "w") as archive:
            for filename, picture, options in items:
                data = io.BytesIO()
                picture.save(data, format=options.pop("format", "PNG"), **options)
                archive.writestr(filename, data.getvalue())
        return path

    def run_tool(self, photos=None, captions=None, font=None, **settings):
        """Both outputs through the protocol, as bin/cw calls it, or the error."""
        inputs = {"photos": {"path": photos or self.photos}}
        if captions:
            inputs["captions"] = {"path": captions}
        if font:
            inputs["font"] = {"path": font}
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "document.generate.instant-prints@1", "settings": settings, "inputs": inputs,
            "output_dir": tempfile.mkdtemp(dir=self.tmp)}}
        done = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=json.dumps(request) + "\n",
                              capture_output=True, text=True, encoding="utf-8")
        reply = json.loads(done.stdout)
        if "error" in reply:
            return reply["error"]
        return reply["result"]["outputs"]

    def props(self, *args, **settings):
        done = self.run_tool(*args, **settings)
        self.assertIn("document", done, done)
        return done["document"]["props"]

    def drawn(self, done, dpi=144):
        """The PDF pages as pictures, drawn by pdftoppm."""
        if not shutil.which("pdftoppm"):
            self.skipTest("pdftoppm is not installed")
        folder = tempfile.mkdtemp(dir=self.tmp)
        subprocess.run(["pdftoppm", "-r", str(dpi), "-png", done["document"]["path"], os.path.join(folder, "page")],
                       check=True, capture_output=True)
        return [Image.open(os.path.join(folder, name)).convert("RGB") for name in sorted(os.listdir(folder))]

    def picture_pixels(self, done, dpi=144):
        page = self.drawn(done, dpi)[0]
        x, y, w, h = pdf_pages(done["document"]["path"])[0]["pictures"][0]
        scale = dpi / 25.4
        return page, [x * scale, y * scale, (x + w) * scale, (y + h) * scale]

    # ---------------------------------------------------------------- sizes

    def test_film_sizes_are_the_published_ones(self):
        expected = {"classic": ((88.0, 107.0), (79.0, 79.0), 4.5, 23.5),
                    "mini": ((54.0, 86.0), (46.0, 62.0), 4.0, 20.0),
                    "wide": ((108.0, 86.0), (99.0, 62.0), 4.5, 19.5)}
        for film, (outer, picture, side, bottom) in expected.items():
            found = instant_prints.FILMS[film]
            self.assertEqual((found["print"], found["picture"]), (outer, picture))
            self.assertAlmostEqual(found["side"], side)
            self.assertAlmostEqual(found["top"], side)
            self.assertAlmostEqual(found["bottom"], bottom)
            self.assertGreater(found["bottom"], found["top"] * 3)

    def test_prints_and_pictures_have_their_exact_size_in_the_pdf(self):
        for film, paper in (("classic", "a4"), ("mini", "a4"), ("wide", "letter"), ("classic", "letter")):
            with self.subTest(film=film, paper=paper):
                done = self.run_tool(film=film, paper=paper, frame_color="black")
                self.assertIn("document", done, done)
                page = pdf_pages(done["document"]["path"])[0]
                props = done["document"]["props"]
                self.assertAlmostEqual(page["size"][0], props["sheet_mm"][0], places=1)
                self.assertAlmostEqual(page["size"][1], props["sheet_mm"][1], places=1)
                bleed = props["bleed_mm"]
                self.assertEqual(len(page["frames"]), 1)
                fx, fy, fw, fh = page["frames"][0]
                outer = instant_prints.FILMS[film]["print"]
                self.assertAlmostEqual(fw, outer[0] + 2 * bleed, places=1)
                self.assertAlmostEqual(fh, outer[1] + 2 * bleed, places=1)
                px, py, pw, ph = page["pictures"][0]
                window = instant_prints.FILMS[film]["picture"]
                self.assertAlmostEqual(pw, window[0], places=1)
                self.assertAlmostEqual(ph, window[1], places=1)
                side = instant_prints.FILMS[film]["side"]
                self.assertAlmostEqual(px - fx, side + bleed, places=1)
                self.assertAlmostEqual(py - fy, side + bleed, places=1)
                self.assertAlmostEqual((fy + fh) - (py + ph), instant_prints.FILMS[film]["bottom"] + bleed, places=1)

    def test_sheets_are_a4_or_letter_and_turned_only_when_more_fit(self):
        counts = {}
        for film in ("classic", "mini", "wide"):
            for paper in ("a4", "letter"):
                props = self.props(film=film, paper=paper)
                counts[film, paper] = (props["prints_per_page"], props["orientation"], props["sheet_mm"])
        self.assertEqual(counts["classic", "a4"][:2], (4, "portrait"))
        self.assertEqual(counts["classic", "letter"][:2], (4, "portrait"))
        self.assertEqual(counts["mini", "a4"], (9, "portrait", [210.0, 297.0]))
        self.assertEqual(counts["mini", "letter"], (8, "landscape", [279.4, 215.9]))
        self.assertEqual(counts["wide", "a4"][:2], (4, "landscape"))
        self.assertEqual(counts["wide", "a4"][2], [297.0, 210.0])
        self.assertEqual(counts["wide", "letter"][2], [279.4, 215.9])
        upright = self.props(film="wide", paper="a4", orientation="portrait")
        self.assertEqual((upright["orientation"], upright["prints_per_page"]), ("portrait", 3))
        mini_letter = self.props(film="mini", paper="letter", orientation="portrait")
        self.assertEqual(mini_letter["prints_per_page"], 6)

    def test_nine_mini_prints_fit_on_one_a4_sheet(self):
        photos = self.zip([(f"{n:02d}.png", Image.new("RGB", (300, 400), (n * 25, 80, 200 - n * 15)), {})
                           for n in range(1, 10)])
        done = self.run_tool(photos, film="mini", paper="a4", bleed_mm=2)
        self.assertIn("document", done, done)
        props = done["document"]["props"]
        self.assertEqual((props["photos"], props["pages"], props["prints_per_page"], props["grid"], props["orientation"]),
                         (9, 1, 9, [3, 3], "portrait"))
        self.assertEqual(sorted(done), ["document", "preview"])
        self.assertEqual(set(props), {"format", "pages", "paper", "sheet_mm", "orientation", "film", "print_mm",
                                      "picture_mm", "prints_per_page", "grid", "photos", "bleed_mm", "frame_color",
                                      "tone", "photo_dpi", "warnings", "bytes"})
        self.assertEqual(set(done["preview"]["props"]), {"width", "height", "pages"})
        self.assertEqual(done["preview"]["props"]["pages"], 1)
        pages = pdf_pages(done["document"]["path"])
        self.assertEqual(len(pages), 1)
        page = pages[0]
        width, height = page["size"]
        self.assertAlmostEqual(width, 210, places=1)
        self.assertAlmostEqual(height, 297, places=1)
        frames = page["frames"]
        self.assertEqual(len(frames), 9)
        self.assertEqual(len(page["pictures"]), 9)
        for n, (x, y, w, h) in enumerate(frames):
            with self.subTest(print=n + 1):
                self.assertAlmostEqual(w, 54 + 4, places=1)
                self.assertAlmostEqual(h, 86 + 4, places=1)
                # the grid with its bleed is 182 by 278 mm, centred on the sheet
                self.assertAlmostEqual(x, 14 + (n % 3) * 62, places=1)
                self.assertAlmostEqual(y, 9.5 + (n // 3) * 94, places=1)
                if n % 3 < 2:
                    self.assertAlmostEqual(frames[n + 1][0] - (x + w), 4, places=1)
                if n < 6:
                    self.assertAlmostEqual(frames[n + 3][1] - (y + h), 4, places=1)
        marks = page["marks"]
        self.assertEqual(len(marks), 24)
        distances = []
        for x0, y0, x1, y1 in marks:
            for x, y in ((x0, y0), (x1, y1)):
                distances.append(min(x, y, width - x, height - y))
            # every mark is wholly outside the bleed of every print
            for x, y, w, h in frames:
                self.assertTrue(max(x0, x1) <= x + 0.01 or min(x0, x1) >= x + w - 0.01
                                or max(y0, y1) <= y + 0.01 or min(y0, y1) >= y + h - 0.01)
        self.assertAlmostEqual(min(distances), 5.5, places=1)
        # the four outer corners of the grid each have cut marks on both of their axes
        for x, y, w, h in (frames[0], frames[2], frames[6], frames[8]):
            corner_x = x + 2 if x < 100 else x + w - 2
            corner_y = y + 2 if y < 100 else y + h - 2
            self.assertTrue(any(abs(a - corner_x) < 0.05 and abs(c - corner_x) < 0.05 for a, _, c, _ in marks))
            self.assertTrue(any(abs(b - corner_y) < 0.05 and abs(d - corner_y) < 0.05 for _, b, _, d in marks))

    def test_nine_mini_prints_go_on_two_letter_sheets(self):
        def many(count):
            return self.zip([(f"{n:02d}.png", Image.new("RGB", (100, 140), (n * 20, 80, 160)), {})
                             for n in range(1, count + 1)])
        letter = self.run_tool(many(9), film="mini", paper="letter")
        self.assertIn("document", letter, letter)
        props = letter["document"]["props"]
        self.assertEqual((props["pages"], props["prints_per_page"], props["grid"], props["orientation"]),
                         (2, 8, [4, 2], "landscape"))
        pages = pdf_pages(letter["document"]["path"])
        self.assertEqual([len(p["frames"]) for p in pages], [8, 1])
        self.assertEqual([len(p["marks"]) for p in pages], [24, 8])
        for page in pages:
            width, height = page["size"]
            for x0, y0, x1, y1 in page["marks"]:
                self.assertGreaterEqual(min(x0, x1), 3.99)
                self.assertGreaterEqual(min(y0, y1), 3.99)
                self.assertLessEqual(max(x0, x1), width - 3.99)
                self.assertLessEqual(max(y0, y1), height - 3.99)
        ten = self.run_tool(many(10), film="mini", paper="a4")
        pages = pdf_pages(ten["document"]["path"])
        self.assertEqual([len(p["frames"]) for p in pages], [9, 1])
        self.assertEqual([len(p["marks"]) for p in pages], [24, 8])

    def test_every_bleed_keeps_prints_and_cut_marks_inside_the_printable_area(self):
        for name, film in instant_prints.FILMS.items():
            for paper in ("a4", "letter"):
                for orientation in ("portrait", "landscape"):
                    for bleed in (0, 1, 2, 3, 4, 5):
                        with self.subTest(film=name, paper=paper, orientation=orientation, bleed=bleed):
                            lay = instant_prints.layout(film, paper, orientation, bleed)
                            width, height = lay["page"]
                            pw, ph = film["print"]
                            for x, y in lay["places"]:
                                self.assertGreaterEqual(x - bleed, 8 - 0.001)
                                self.assertGreaterEqual(y - bleed, 8 - 0.001)
                                self.assertLessEqual(x + pw + bleed, width - 8 + 0.001)
                                self.assertLessEqual(y + ph + bleed, height - 8 + 0.001)
                            marks = instant_prints.cut_marks(lay["places"], film, lay["page"], bleed)
                            # none is dropped: every column and every row has two cut edges marked on two sides
                            self.assertEqual(len(marks), 4 * (lay["across"] + lay["down"]))
                            # one more column or row would not fit outside the printer margin
                            across = (lay["across"] + 1) * (pw + 2 * bleed) + lay["across"] * 4
                            down = (lay["down"] + 1) * (ph + 2 * bleed) + lay["down"] * 4
                            self.assertGreater(across + 16, width)
                            self.assertGreater(down + 16, height)

    def test_more_photos_than_fit_go_on_more_pages(self):
        photos = self.zip([(f"{n:02d}.png", Image.new("RGB", (300, 300), (n * 20, 80, 160)), {}) for n in range(1, 10)])
        done = self.run_tool(photos)
        props = done["document"]["props"]
        self.assertEqual((props["photos"], props["prints_per_page"], props["pages"]), (9, 4, 3))
        self.assertEqual(done["preview"]["props"]["pages"], 3)
        preview = Image.open(done["preview"]["path"])
        self.assertGreater(preview.height, preview.width * 3)
        pages = pdf_pages(done["document"]["path"])
        self.assertEqual(len(pages), 3)
        self.assertEqual([len(p["pictures"]) for p in pages], [4, 4, 1])
        # one print: four cut edges, each marked on two sides of the sheet
        self.assertEqual(len(pages[2]["marks"]), 8)

    def test_cut_marks_sit_in_the_margin_in_line_with_the_cut_edges(self):
        done = self.run_tool(frame_color="black")
        page = pdf_pages(done["document"]["path"])[0]
        fx, fy, fw, fh = page["frames"][0]
        marks = page["marks"]
        self.assertEqual(len(marks), 8)
        trim_left = fx + 2
        vertical = [m for m in marks if abs(m[0] - m[2]) < 0.01]
        self.assertEqual(len(vertical), 4)
        self.assertTrue(any(abs(m[0] - trim_left) < 0.05 for m in vertical))
        for m in marks:
            self.assertGreaterEqual(min(m[0], m[1], m[2], m[3]), 4 - 0.05)
            # marks stay outside the bleed
            self.assertTrue(max(m[0], m[2]) <= fx + 0.01 or min(m[0], m[2]) >= fx + fw - 0.01
                            or max(m[1], m[3]) <= fy + 0.01 or min(m[1], m[3]) >= fy + fh - 0.01, m)
        none = self.run_tool(frame_color="black", cut_marks=False)
        self.assertEqual(pdf_pages(none["document"]["path"])[0]["marks"], [])
        no_bleed = self.run_tool(frame_color="black", bleed_mm=0)
        frame = pdf_pages(no_bleed["document"]["path"])[0]["frames"][0]
        self.assertAlmostEqual(frame[2], 88.0, places=1)

    # ---------------------------------------------------------------- defaults and settings

    def test_no_settings_and_every_default_make_the_same_prints(self):
        first, second = self.run_tool(), self.run_tool(**DEFAULTS)
        for port in ("document", "preview"):
            with open(first[port]["path"], "rb") as a, open(second[port]["path"], "rb") as b:
                body = a.read()
                self.assertEqual(body, b.read())
            with open(self.run_tool()[port]["path"], "rb") as again:
                self.assertEqual(again.read(), body)
        self.assertEqual(first["document"]["props"], second["document"]["props"])
        self.assertTrue(first["document"]["props"]["bytes"] > 1000)
        self.assertEqual(sorted(first), ["document", "preview"])

    def test_every_choice_changes_the_prints(self):
        base = self.run_tool()["preview"]
        with open(base["path"], "rb") as f:
            seen = {f.read()}
        for change in ({"tone": "instant"}, {"tone": "warm"}, {"tone": "mono"}, {"frame_color": "cream"},
                       {"frame_color": "black"}, {"film": "mini"}, {"film": "wide"}, {"caption_text": "Hello"}):
            with open(self.run_tool(**change)["preview"]["path"], "rb") as f:
                data = f.read()
            self.assertNotIn(data, seen, change)
            seen.add(data)

    def test_wrong_inputs_and_settings_stop_with_a_message(self):
        broken = os.path.join(self.tmp, "broken.zip")
        with zipfile.ZipFile(broken, "w") as archive:
            archive.writestr("a.jpg", b"not a picture")
        empty = os.path.join(self.tmp, "empty.zip")
        with zipfile.ZipFile(empty, "w") as archive:
            archive.writestr("notes.txt", "nothing")
        text = os.path.join(self.tmp, "text.txt")
        with open(text, "w") as f:
            f.write("hello")
        for call, words in (
                (dict(film="square"), "film must be one of classic, mini, wide"),
                (dict(paper="a3"), "paper must be one of a4, letter"),
                (dict(orientation="sideways"), "orientation must be one of auto, portrait, landscape"),
                (dict(tone="sepia"), "tone must be one of none, instant, warm, mono"),
                (dict(frame_color="orange!"), "frame_color must be one of"),
                (dict(bleed_mm=6), "bleed_mm must be a number from 0 to 5"),
                (dict(bleed_mm=True), "bleed_mm must be a number"),
                (dict(cut_marks="yes"), "cut_marks must be true or false"),
                                (dict(caption_text="a|b"), "2 captions for 1 photos"),
                (dict(photos=broken), "broken.zip cannot be read".replace("broken.zip", "a.jpg")),
                (dict(photos=empty), "the ZIP holds no photos"),
                (dict(photos=text), "neither a ZIP of photos nor a picture")):
            with self.subTest(call):
                photos = call.pop("photos", None)
                error = self.run_tool(photos, **call)
                self.assertEqual(error["data"]["code"], "provider.failed")
                self.assertIn(words, error["message"])

    # ---------------------------------------------------------------- photos


    def test_photos_are_cropped_to_the_middle_and_reach_the_window_corners(self):
        wide = self.zip([("pano.png", quarters(1200, 300), {})])
        done = self.run_tool(wide, film="mini")
        page, (x0, y0, x1, y1) = self.picture_pixels(done)
        w, h = x1 - x0, y1 - y0
        # a very wide picture loses its sides: the middle keeps all four quarters? No: quarters are left/right halves,
        # so the centre crop of a wide picture keeps the inner part of each half, top and bottom.
        for (a, b), colour in (((0.02, 0.02), RED), ((0.98, 0.02), GREEN), ((0.02, 0.98), BLUE), ((0.98, 0.98), YELLOW)):
            pixel = page.getpixel((int(x0 + a * w), int(y0 + b * h)))
            self.assertTrue(near(pixel, colour), (a, b, pixel))
        tall = self.zip([("tall.png", quarters(300, 1200), {})])
        page, (x0, y0, x1, y1) = self.picture_pixels(self.run_tool(tall, film="wide"))
        w, h = x1 - x0, y1 - y0
        for (a, b), colour in (((0.02, 0.02), RED), ((0.98, 0.02), GREEN), ((0.02, 0.98), BLUE), ((0.98, 0.98), YELLOW)):
            pixel = page.getpixel((int(x0 + a * w), int(y0 + b * h)))
            self.assertTrue(near(pixel, colour), (a, b, pixel))

    def test_tiny_and_huge_photos(self):
        one = self.zip([("one.png", Image.new("RGB", (1, 1), RED), {})])
        props = self.props(one)
        self.assertEqual(props["photos"], 1)
        self.assertIn("may look soft", props["warnings"][0])
        page, (x0, y0, x1, y1) = self.picture_pixels(self.run_tool(one))
        self.assertTrue(near(page.getpixel((int((x0 + x1) / 2), int((y0 + y1) / 2))), RED))
        tiny = self.zip([("tiny.png", quarters(3, 2), {})])
        self.assertEqual(self.props(tiny)["photos"], 1)
        huge = self.zip([("huge.png", Image.new("RGB", (12000, 9000), BLUE), {})])
        props = self.props(huge)
        self.assertEqual((props["photo_dpi"], props["warnings"]), ({"huge.png": 300}, []))

    def test_transparent_parts_show_the_frame_and_translucent_parts_stay_visible(self):
        clear = Image.new("RGBA", (400, 400), (0, 0, 0, 0))
        ImageDraw.Draw(clear).rectangle([200, 0, 399, 399], fill=RED + (255,))
        done = self.run_tool(self.zip([("clear.png", clear, {})]), frame_color="blue")
        page, (x0, y0, x1, y1) = self.picture_pixels(done)
        w, h = x1 - x0, y1 - y0
        frame = instant_prints._rgb(instant_prints.FRAME_COLOURS["blue"])
        self.assertTrue(near(page.getpixel((int(x0 + 0.25 * w), int(y0 + 0.5 * h))), frame, 6))
        self.assertTrue(near(page.getpixel((int(x0 + 0.75 * w), int(y0 + 0.5 * h))), RED))
        half = Image.new("RGBA", (400, 400), RED + (102,))
        ImageDraw.Draw(half).rectangle([200, 0, 399, 399], fill=BLUE + (102,))
        done = self.run_tool(self.zip([("half.png", half, {})]), frame_color="white")
        page, (x0, y0, x1, y1) = self.picture_pixels(done)
        w, h = x1 - x0, y1 - y0
        left = page.getpixel((int(x0 + 0.25 * w), int(y0 + 0.5 * h)))
        right = page.getpixel((int(x0 + 0.75 * w), int(y0 + 0.5 * h)))
        self.assertNotEqual(left, (0, 0, 0))
        self.assertGreater(sum(abs(a - b) for a, b in zip(left, right)), 60)
        self.assertGreater(min(left), 80)            # blended with the white frame, not darkened to the colour itself

    def test_deep_grey_cmyk_and_turned_photos(self):
        deep = self.zip([("deep.png", Image.new("I;16", (300, 300), 32768), {})])
        page, (x0, y0, x1, y1) = self.picture_pixels(self.run_tool(deep))
        self.assertTrue(near(page.getpixel((int((x0 + x1) / 2), int((y0 + y1) / 2))), (128, 128, 128), 6))
        grey = self.zip([("grey.png", Image.new("L", (300, 300), 90), {})])
        page, (x0, y0, x1, y1) = self.picture_pixels(self.run_tool(grey))
        pixel = page.getpixel((int((x0 + x1) / 2), int((y0 + y1) / 2)))
        self.assertTrue(near(pixel, (90, 90, 90), 4) and pixel[0] == pixel[2], pixel)
        cmyk = self.zip([("cmyk.jpg", Image.new("CMYK", (300, 300), (0, 255, 255, 0)), {"format": "JPEG"})])
        page, (x0, y0, x1, y1) = self.picture_pixels(self.run_tool(cmyk))
        self.assertTrue(near(page.getpixel((int((x0 + x1) / 2), int((y0 + y1) / 2))), (255, 0, 0), 60))
        stored = quarters(300, 400).transpose(Image.Transpose.ROTATE_90)
        exif = Image.Exif()
        exif[0x0112] = 6
        turned = self.zip([("turned.jpg", stored, {"exif": exif.tobytes(), "quality": 95, "format": "JPEG"})])
        page, (x0, y0, x1, y1) = self.picture_pixels(self.run_tool(turned))
        w, h = x1 - x0, y1 - y0
        for (a, b), colour in zip(((0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)), (RED, GREEN, BLUE, YELLOW)):
            self.assertTrue(near(page.getpixel((int(x0 + a * w), int(y0 + b * h))), colour), (a, b))

    def test_mono_tone_uses_luma(self):
        half = Image.new("RGB", (400, 400), BLUE)
        ImageDraw.Draw(half).rectangle([200, 0, 399, 399], fill=(255, 255, 255))
        done = self.run_tool(self.zip([("half.png", half, {})]), tone="mono")
        page, (x0, y0, x1, y1) = self.picture_pixels(done)
        w, h = x1 - x0, y1 - y0
        blue = page.getpixel((int(x0 + 0.25 * w), int(y0 + 0.5 * h)))
        white = page.getpixel((int(x0 + 0.75 * w), int(y0 + 0.5 * h)))
        self.assertLessEqual(abs(blue[0] - blue[2]), 2)
        self.assertGreater(white[0] - blue[0], 100)

    def test_photos_carry_the_srgb_profile(self):
        adobe = None
        done = self.run_tool()
        with Image.open(done["preview"]["path"]) as preview:
            profile = preview.info.get("icc_profile")
        self.assertTrue(profile)
        self.assertIn("sRGB", ImageCms.getProfileDescription(ImageCms.ImageCmsProfile(io.BytesIO(profile))))
        self.assertTrue(pdf_pages(done["document"]["path"])[0]["srgb"])
        warnings = []
        folder = tempfile.mkdtemp(dir=self.tmp)
        bad = self.save(Image.new("RGB", (300, 300), RED), "bad.jpg", icc_profile=b"not a profile")
        instant_prints.prepare(bad, "bad.jpg", instant_prints.FILMS["classic"], instant_prints.settings({}), folder, 0,
                               warnings)
        self.assertEqual(sum("colour profile" in w for w in warnings), 1, warnings)
        del adobe

    def test_preview_mpo_is_printed_and_animations_and_stereo_views_are_refused(self):
        primary = quarters(300, 400)
        preview = self.zip([("phone.jpg", primary, {"format": "MPO", "save_all": True,
                                                    "append_images": [Image.new("RGB", (160, 120), BLUE)]})])
        props = self.props(preview)
        self.assertTrue(any("previews" in w for w in props["warnings"]), props["warnings"])
        page, (x0, y0, x1, y1) = self.picture_pixels(self.run_tool(preview))
        w, h = x1 - x0, y1 - y0
        self.assertTrue(near(page.getpixel((int(x0 + 0.25 * w), int(y0 + 0.25 * h))), RED))
        stereo = self.zip([("stereo.mpo", primary, {"format": "MPO", "save_all": True,
                                                    "append_images": [Image.new("RGB", (300, 400), BLUE)]})])
        error = self.run_tool(stereo)
        self.assertIn("several pictures with 2 frames", error["message"])
        for fmt, ext in (("GIF", "gif"), ("WEBP", "webp"), ("PNG", "png"), ("TIFF", "tiff")):
            with self.subTest(format=fmt):
                moving = self.zip([(f"moving.{ext}", primary, {"format": fmt, "save_all": True,
                                                               "append_images": [Image.new("RGB", primary.size, BLUE)]})])
                error = self.run_tool(moving)
                self.assertEqual(error["data"]["code"], "provider.failed")
                self.assertIn("2 frames", error["message"])
                self.assertIn(f"moving.{ext}", error["message"])

    def test_one_photo_on_its_own_and_the_order_of_names(self):
        single = self.save(quarters(300, 300), "single.png")
        self.assertEqual(self.props(single)["photos"], 1)       # the adapter called directly takes one picture
        self.assertEqual(self.props(self.zip([("single.png", quarters(300, 300), {})]))["photos"], 1)
        photos = self.zip([("10.png", Image.new("RGB", (300, 300), RED), {}),
                           ("2.png", Image.new("RGB", (300, 300), BLUE), {}),
                           ("notes.txt", Image.new("RGB", (10, 10)), {})])
        props = self.props(photos)
        self.assertEqual(list(props["photo_dpi"]), ["2.png", "10.png"])

    # ---------------------------------------------------------------- captions

    def text(self, done):
        if not shutil.which("pdftotext"):
            self.skipTest("pdftotext is not installed")
        return subprocess.run(["pdftotext", "-layout", done["document"]["path"], "-"], check=True,
                              capture_output=True, text=True, encoding="utf-8").stdout

    def test_captions_are_printed_as_written_with_their_punctuation(self):
        photos = self.zip([(f"{n}.png", quarters(300, 300), {}) for n in (1, 2, 3)])
        done = self.run_tool(photos, caption_text="A kettle.|#1 @mum|Hello, world!")
        texts = self.text(done)
        for caption in ("A kettle.", "#1 @mum", "Hello, world!"):
            self.assertIn(caption, texts)
        self.assertNotIn(".,", texts)
        file = os.path.join(self.tmp, "captions.txt")
        with open(file, "w", encoding="utf-8") as f:
            f.write("A kettle.\n\nHello, world!\n")
        texts = self.text(self.run_tool(photos, captions=file))
        self.assertIn("A kettle.", texts)
        self.assertIn("Hello, world!", texts)

    def test_captions_csv_can_name_the_photos(self):
        photos = self.zip([("b.png", quarters(300, 300), {}), ("a.png", quarters(300, 300), {})])
        file = os.path.join(self.tmp, "captions.csv")
        with open(file, "w", encoding="utf-8") as f:
            f.write("photo,caption\nb.png,Bee\na.png,Ay\n")
        done = self.run_tool(photos, captions=file)
        texts = self.text(done)
        self.assertIn("Ay", texts)
        self.assertLess(texts.index("Ay"), texts.index("Bee"))     # a.png comes before b.png, so Ay is on the left
        both = self.run_tool(photos, captions=file, caption_text="x")
        self.assertIn("both", both["message"])
        with open(file, "w", encoding="utf-8") as f:
            f.write("photo,caption\nzz.png,Bee\n")
        self.assertIn("not a photo", self.run_tool(photos, captions=file)["message"])

    def assert_caption(self, column, text, caption, missing):
        text = text.replace("\u202b", "").replace("\u202c", "")
        text = " ".join(text.split())
        if column == 0 and text != caption:
            # Some Persian fonts draw the dots of a letter as separate glyphs, which that letter's text is
            # mapped to as well. Poppler then extracts those letters again and moves them, although the
            # printed caption is correct. Still require both words, and every letter, under this picture.
            self.assertIn("ولدت", text)
            self.assertIn("مبارک", text)
            self.assertLess(text.index("ولدت"), text.index("مبارک"))
            self.assertEqual(set(text) - {" "}, set(caption) - {" "}, text)
        elif any(char in missing for char in caption):
            # A letter no font has may be left out by text extraction or appear as a box. Every other letter
            # must still be under this picture, in the same order.
            pattern = "".join(
                "(?:" + re.escape(char) + r"|\ufffd|\u25a0|\u25a1)?\s*" if char in missing
                else r"\s*" if char == " " else re.escape(char)
                for char in caption)
            self.assertIsNotNone(re.fullmatch(pattern, text), (text, caption))
        else:
            self.assertEqual(text, caption)

    def test_long_unicode_and_right_to_left_captions(self):
        photos = self.zip([(f"{n}.png", quarters(300, 300), {}) for n in (1, 2, 3, 4)])
        expected = ("تولدت مبارک", "Grüße aus Köln, 東京",
                    "A caption that is long enough to need two lines on a mini print", "ok")
        done = self.run_tool(photos, film="mini", caption_text="|".join(expected))
        self.assertIn("document", done, done)
        path = done["document"]["path"]
        probe = tempfile.mkdtemp(dir=self.tmp)
        font_paths, fonts = labels._fonts(None, probe)
        missing = labels._missing(labels._letters(expected), ["Caveat", "Patrick Hand", *fonts], font_paths, probe)
        font_warnings = [w for w in done["document"]["props"]["warnings"] if "no font on this computer" in w]
        if missing:
            self.assertEqual(len(font_warnings), 1, font_warnings)
            self.assertIn(" ".join(missing), font_warnings[0])
            self.assertIn("--font", font_warnings[0])
        else:
            self.assertEqual(font_warnings, [])

        # Read each caption below its own picture. Whole-page extraction interleaves
        # wrapped lines on adjacent prints. At 254 dpi each mm is 10 pixels.
        # The PDF itself can always be read; pdftotext is an additional check where it is installed and supports
        # cropping (some Windows builds exit with 99 for these options).
        pictures = pdf_pages(path)[0]["pictures"]
        self.assertEqual(len(pictures), 4)
        band = instant_prints.FILMS["mini"]["bottom"]
        runs = pdf_caption_runs(path)
        placed = 0
        for column, caption in enumerate(expected):
            x, y, width, height = pictures[column]
            chosen = [run for run in runs
                      if x <= run[0] <= x + width and y + height <= run[1] <= y + height + band]
            placed += len(chosen)
            with self.subTest(column=column, extraction="PDF"):
                self.assertTrue(chosen, caption)
                self.assert_caption(column, pdf_caption_text(chosen, rtl=column == 0), caption, missing)
            if not shutil.which("pdftotext"):
                continue
            with self.subTest(column=column, extraction="pdftotext"):
                left, top = int(x * 10), int((y + height) * 10)
                right, bottom = int((x + width) * 10) + 1, int((y + height + band) * 10) + 1
                try:
                    result = subprocess.run(
                        ["pdftotext", "-layout", "-r", "254", "-x", str(left), "-y", str(top),
                         "-W", str(right - left), "-H", str(bottom - top), path, "-"],
                        check=True, capture_output=True, text=True, encoding="utf-8",
                    )
                except (subprocess.CalledProcessError, OSError):
                    continue            # the portable check above has already read this caption
                self.assert_caption(column, result.stdout, caption, missing)
        self.assertEqual(placed, len(runs), "every caption is below its own picture")
        too_long = self.run_tool(photos, film="mini", caption_text="|".join(["word " * 80] * 1))
        self.assertIn("does not fit", too_long["message"])
        self.assertIn("1.png", too_long["message"])

    def test_letters_no_font_has_give_a_warning_and_the_prints_are_made(self):
        photos = self.zip([(f"{n}.png", quarters(600, 600), {}) for n in (1, 2)])
        done = self.run_tool(photos, caption_text="Hello \U0002FFFD\U0003FFFD|Paris")
        self.assertIn("document", done, done)
        warnings = [w for w in done["document"]["props"]["warnings"] if "no font on this computer" in w]
        self.assertEqual(len(warnings), 1, done["document"]["props"]["warnings"])
        for char in ("\U0002FFFD", "\U0003FFFD", "--font"):
            self.assertIn(char, warnings[0])
        with open(done["preview"]["path"], "rb") as f, Image.open(f) as preview:
            self.assertEqual(preview.format, "PNG")
            preview.load()
        runs = pdf_caption_runs(done["document"]["path"])
        texts = [run[2] for run in runs]
        self.assertIn("Paris", texts)
        self.assertTrue(any(text.startswith("Hello") for text in texts), texts)

        # Letters that an available font has are still printed without such a warning.
        custom_file = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(ADAPTER)))),
                                   "conformance", "fixtures", "font", "windows-names.ttf")
        custom = self.props(photos, font=custom_file, caption_text="Paris|Rome")
        self.assertFalse(any("no font on this computer" in w for w in custom["warnings"]), custom["warnings"])

    def test_nothing_is_left_behind_but_the_two_outputs(self):
        done = self.run_tool(caption_text="Hi")
        self.assertEqual(sorted(os.listdir(os.path.dirname(done["document"]["path"]))),
                         ["instant-prints-preview.png", "instant-prints.pdf"])


if __name__ == "__main__":
    unittest.main()
