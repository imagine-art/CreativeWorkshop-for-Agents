"""Provider tests for sheet music, run inside the tool's own environment.

    .cw/envs/verovio/bin/python -I providers/verovio/tests/test_adapter.py
"""
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
ADAPTER = os.path.join(os.path.dirname(HERE), "src", "adapter.py")
sys.path.insert(0, os.path.dirname(ADAPTER))
import adapter  # noqa: E402
import verovio  # noqa: E402

SONG = os.path.join(ROOT, "conformance", "fixtures", "text", "song.txt")
SVG = adapter.SVG
XML = """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 3.1 Partwise//EN" "http://www.musicxml.org/dtds/partwise.dtd">
<score-partwise version="3.1"><part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
<part id="P1"><measure number="1"><attributes><divisions>1</divisions><key><fifths>0</fifths></key>
<time><beats>4</beats><beat-type>4</beat-type></time><staves>2</staves>
<clef number="1"><sign>G</sign><line>2</line></clef><clef number="2"><sign>F</sign><line>4</line></clef></attributes>
<note><pitch><step>C</step><octave>5</octave></pitch><duration>4</duration><type>whole</type><staff>1</staff></note>
<backup><duration>4</duration></backup>
<note><pitch><step>C</step><octave>3</octave></pitch><duration>4</duration><voice>5</voice><type>whole</type><staff>2</staff></note>
</measure></part></score-partwise>"""


def tune(notes, head=""):
    return f"X:1\n{head}M:4/4\nL:1/4\nK:C\n{notes}\n"


def mxl(score, container=True):
    packed = io.BytesIO()
    with zipfile.ZipFile(packed, "w") as archive:
        if container:
            archive.writestr("META-INF/container.xml", '<container><rootfiles><rootfile full-path="the score.xml"/></rootfiles></container>')
        archive.writestr("the score.xml", score)
    return packed.getvalue()


class Files(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name

    def file(self, content):
        path = os.path.join(self.folder, "music")
        with open(path, "wb") as f:
            f.write(content if isinstance(content, bytes) else content.encode())
        return path

    def draw(self, music, font=None, **settings):
        result = adapter.engrave(self.file(music), font, settings, self.folder)["vector"]
        with open(result["path"], encoding="utf-8") as f:
            source = f.read()
        return ET.fromstring(source), source, result["props"]

    def stops(self, code, music, *args, **settings):
        with self.assertRaises(adapter.Stop) as caught:
            self.draw(music, *args, **settings)
        self.assertEqual(caught.exception.code, code)
        self.assertTrue(caught.exception.fix)
        return str(caught.exception)


def heights(root):
    """How high each note head lies, in drawing order."""
    out = []
    for group in root.iter(SVG + "g"):
        if (group.get("class") or "").split()[:1] == ["notehead"]:
            place = next(use for use in group.iter(SVG + "use")).get("transform")
            out.append(-float(re.search(r"translate\([-\d.]+,\s*([-\d.]+)\)", place)[1]))
    return out


def count(root, name):
    return sum((group.get("class") or "").split()[:1] == [name] for group in root.iter(SVG + "g"))


class MusicTests(Files):
    def test_higher_notes_lie_higher(self):
        found = heights(self.draw(tune("CDEF|GABc|"))[0])
        self.assertEqual(len(found), 8)
        steps = [b - a for a, b in zip(found, found[1:])]
        self.assertGreater(min(steps), 0)
        self.assertAlmostEqual(min(steps), max(steps), delta=1)         # one step of the staff each

    def test_the_last_bar_needs_no_bar_line(self):
        for notes, wanted in (("CDEF|GA", 6), ("CD\nw:a b", 2), ("CDEF|]", 4), ("|:CDEF:|", 4), ("CD % the end", 2), ("CD [CEG]", 5)):
            with self.subTest(notes):
                self.assertEqual(self.draw(tune(notes))[2]["notes"], wanted)

    def test_transposes_notes_and_key(self):
        plain, up = self.draw(tune("CEG2|"))[0], self.draw(tune("CEG2|"), transpose=2)[0]
        self.assertEqual((count(plain, "keyAccid"), count(up, "keyAccid")), (0, 2))      # C major, D major
        self.assertTrue(all(b > a for a, b in zip(heights(plain), heights(up))))
        self.assertEqual(count(self.draw(tune("CEG2|"), transpose=12)[0], "keyAccid"), 0)

    def test_words_and_chords_need_no_font(self):
        root, source, props = self.draw(tune('"C"CDEF|\nw:one two three four', "T:Song\n"))
        self.assertFalse(list(root.iter(SVG + "text")))
        self.assertNotIn("@font-face", source)
        self.assertEqual((count(root, "syl"), count(root, "harm"), props["notes"]), (4, 1, 4))
        bare = self.draw(tune('"C"CDEF|\nw:one two three four', "T:Song\n"), title=False)[2]
        self.assertLess(bare["height"], props["height"])

    def test_paper_and_pages(self):
        long = tune("CDEF|" * 200)
        root, _, props = self.draw(long, paper="a4")
        self.assertEqual([round(float(root.get(side)) / 96 * 25.4, 2) for side in ("width", "height")], [210, 297])
        for side in ("width", "height"):
            self.assertEqual(props[side], round(float(root.get(side))))
        self.assertGreater(props["pages"], 1)
        pages = [heights(self.draw(long, paper="a4", page=n + 1)[0]) for n in range(props["pages"])]
        self.assertEqual(sum(map(len, pages)), 800)                     # every note is on one page
        self.assertIn(str(props["pages"]), self.stops("setting.invalid", long, paper="a4", page=99))
        self.assertEqual(self.draw(long)[2]["pages"], 1)

    def test_unpaged_output_never_loses_the_last_bars(self):
        self.stops("music.too-large", tune("CDEF|" * 300), paper="none", width=200, size=300)

    def test_width_and_size(self):
        self.assertEqual(self.draw(tune("CDEF|" * 8), width=1500)[2]["width"], 1500)
        small, large = self.draw(tune("CDEF|" * 8), size=50)[2], self.draw(tune("CDEF|" * 8), size=200)[2]
        self.assertAlmostEqual(small["width"], large["width"], delta=20)
        self.assertGreater(large["height"], small["height"] * 3)

    def test_written_line_breaks(self):
        text = tune("CDEF|\nGABc|\nCDEF|")
        self.assertEqual(count(self.draw(text)[0], "system"), 1)
        self.assertEqual(count(self.draw(XML.replace('<measure number="1">', '<measure number="1"><print new-system="yes"/>'), breaks="written")[0], "system"), 1)

    def test_formats(self):
        for name, music, notes in (("musicxml", XML, 2), ("utf-16", XML.replace("UTF-8", "UTF-16").encode("utf-16"), 2), ("mxl", mxl(XML), 2),
                                   ("mxl without a list", mxl(XML, False), 2), ("humdrum", "**kern\n4c\n4d\n*-\n", 2),
                                   ("abc without a number", "K:C\nCD\n", 2), ("windows lines", tune("CD").replace("\n", "\r\n"), 2)):
            with self.subTest(name):
                self.assertEqual(self.draw(music)[2]["notes"], notes)
        self.assertEqual(count(self.draw(XML)[0], "staff"), 2)

    def test_background(self):
        self.assertIsNotNone(self.draw(tune("C"))[0].find(SVG + "rect"))
        self.assertIsNone(self.draw(tune("C"), background="transparent")[0].find(SVG + "rect"))

    def test_the_same_music_gives_the_same_file(self):
        self.assertEqual(self.draw(tune("CDEF|"))[1], self.draw(tune("CDEF|"))[1])

    def test_says_what_was_left_out(self):
        self.assertEqual(self.draw(tune("CDEF|"))[2]["left_out"], [])
        self.assertIn("Tempo", self.draw(tune("CDEF|", "Q:1/4=100\n"))[2]["left_out"][0])


class RefusalTests(Files):
    def test_files_that_are_not_music(self):
        for code, music in (("music.unknown-format", "hello"), ("music.unknown-format", ""), ("music.unknown-format", b"MThd\0\0"),
                            ("music.unknown-format", "<html/>"), ("music.unknown-format", b"\x89PNG\xff"), ("music.damaged", "<score-partwise><part"),
                            ("music.damaged", b"PK\x03\x04junk"), ("music.damaged", mxl(XML)[:-60]), ("music.empty", "X:1\nK:C\n"),
                            ("music.empty", "<score-partwise/>"), ("music.several-tunes", tune("C") + "\n" + tune("D")),
                            ("music.several-voices", tune("V:1\nCD|\nV:2\nEF|"))):
            with self.subTest(music[:20]):
                self.stops(code, music)

    def test_letters_that_cannot_be_drawn(self):
        self.stops("font.missing-letter", tune("CD", "T:東京\n"))
        self.stops("music.right-to-left", tune("CD", "T:گیت\n"))

    def test_own_font(self):
        font = os.path.join(ROOT, "conformance", "fixtures", "font", "sample.ttf")
        self.assertNotEqual(self.draw(tune("CD\nw:a b"), font)[1], self.draw(tune("CD\nw:a b"))[1])
        self.stops("font.unusable", tune("CD"), self.file("no font"))

    def test_draws_from_a_folder_with_another_alphabet_in_its_name(self):
        site = os.path.join(self.folder, "José 日本")
        shutil.copytree(os.path.dirname(os.path.dirname(verovio.__file__)), site)
        font = shutil.copy(os.path.join(ROOT, "conformance", "fixtures", "font", "sample.ttf"), site)
        script = ("import sys; sys.path[:0] = sys.argv[1:3]; import adapter; "
                  "assert adapter.verovio.__file__.startswith(sys.argv[1]); "
                  "print([adapter.engrave(sys.argv[3], font, {}, sys.argv[1])['vector']['props']['notes'] for font in (None, sys.argv[4])])")
        done = subprocess.run([sys.executable, "-I", "-B", "-X", "utf8", "-c", script, site, os.path.dirname(ADAPTER),
                               self.file(tune("CD\nw:a b")), font], capture_output=True, text=True, encoding="utf-8")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(done.stdout.strip(), "[2, 2]")


class ProtocolTests(Files):
    def test_speaks_the_protocol(self):
        call = {"capability": "design.typeset.sheet-music@1", "settings": {}, "output_dir": self.folder}
        requests = [{"id": 1, "method": "describe"}, {"id": 2, "method": "sing"},
                    {"id": 3, "method": "invoke", "params": {**call, "inputs": {"music": {"path": SONG}}}},
                    {"id": 4, "method": "invoke", "params": {**call, "inputs": {"music": {"path": self.file("")}}}}]
        done = subprocess.run([sys.executable, "-I", ADAPTER], input="\n".join(map(json.dumps, requests)), capture_output=True, text=True, encoding="utf-8")
        answers = [json.loads(line) for line in done.stdout.splitlines()]
        self.assertEqual(answers[0]["result"]["bindings"], ["design.typeset.sheet-music@1"])
        self.assertEqual(answers[1]["error"]["data"]["code"], "protocol.unknown-method")
        self.assertEqual(answers[2]["result"]["outputs"]["vector"]["props"]["notes"], 30)
        self.assertEqual(answers[3]["error"]["data"]["code"], "music.unknown-format")


if __name__ == "__main__":
    unittest.main()
