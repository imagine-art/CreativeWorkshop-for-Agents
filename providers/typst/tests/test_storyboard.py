"""Tests for storyboards: which note goes to which picture, and that nothing of a list gets lost."""
import json
import os
import re
import struct
import sys
import tempfile
import unittest
import zipfile
import zlib
from unittest import mock

import typst

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import adapter  # noqa: E402
import storyboard as boards  # noqa: E402


def png(width=32, height=18, shade=120):
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    rows = b"".join(b"\0" + bytes([shade]) * width for _ in range(height))
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")


class StoryboardTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = temp.name

    def make(self, files, table=None, encoding="utf-8", **settings):
        """Returns the result and the board as it was given to Typst."""
        pictures, seen, real = os.path.join(self.folder, "pictures.zip"), {}, typst.compile
        with zipfile.ZipFile(pictures, "w") as z:
            for name, data in (files.items() if isinstance(files, dict) else [(name, png()) for name in files]):
                z.writestr(name, data)
        inputs = {"pictures": {"path": pictures}}
        if table is not None:
            inputs["shots"] = {"path": os.path.join(self.folder, "shots.csv")}
            with open(inputs["shots"]["path"], "w", encoding=encoding, newline="") as f:
                f.write(table)

        def compile_and_look(source, **more):
            with open(os.path.join(os.path.dirname(source), "board.json"), encoding="utf-8") as f:
                seen.update(json.load(f))
            return real(source, **more)
        with mock.patch.object(typst, "compile", compile_and_look):
            made = adapter.invoke({"capability": "document.generate.storyboard@1", "inputs": inputs, "settings": settings, "output_dir": self.folder})["outputs"]["document"]
        with open(made["path"], "rb") as f:
            seen["pdf"] = f.read()
        self.assertTrue(seen["pdf"].startswith(b"%PDF"))
        return made, seen

    def refused(self, said, *args, **settings):
        with self.assertRaises(boards.Stop) as caught:
            self.make(*args, **settings)
        self.assertRegex(str(caught.exception), said)
        self.assertTrue(caught.exception.fix)

    def test_pictures_alone_are_in_the_order_of_their_numbers(self):
        shades = {"p10.png": png(shade=10), "p2.png": png(shade=2), "p1.png": png(shade=1), "__MACOSX/._p1.png": b"x"}
        made, board = self.make(shades)
        self.assertEqual([shot["name"] for shot in board["shots"]], ["Shot 1", "Shot 2", "Shot 3"])
        found, _ = boards.read_pictures(os.path.join(self.folder, "pictures.zip"), self.folder)
        self.assertEqual([name for name, _ in found], ["p1.png", "p2.png", "p10.png"])
        self.assertEqual((made["props"]["shots"], made["props"]["seconds"]), (3, None))

    def test_a_list_names_its_pictures_and_adds_up_the_time(self):
        made, board = self.make(["a.png", "art/b.png"], "Scene;Shot;Image;Description;Lens;Duration (s)\r\n4;4A;B.PNG;She waits;35 mm;2,5\r\n4;4B;;Title;;1:05\r\n5;1;a;Rain;;3s\r\n")
        first, second, third = board["shots"]
        self.assertEqual((first["name"], first["time"], first["notes"]), ("Scene 4, Shot 4A", "0:00 to 0:02.5", [{"name": "", "text": "She waits"}, {"name": "Lens", "text": "35 mm"}]))
        self.assertIsNone(second["picture"])
        self.assertEqual(third["time"], "1:07.5 to 1:10.5")
        self.assertEqual([first["picture"], third["picture"]], ["picture0001.png", "picture0000.png"])
        self.assertEqual((board["running"], made["props"]["seconds"]), ("Running time 1:10.5", 70.5))

    def test_a_start_time_is_not_taken_for_the_length(self):
        for text in ("shot,time,duration\n1,0:00,4\n2,0:04,3", "shot,duration,time\n1,4,0:00\n2,3,0:04"):
            shots, columns = boards.read_shots(text)
            self.assertEqual([shot["length"] for shot in shots], [4, 3])
            self.assertEqual(([shot["time"] for shot in shots], sorted(columns)), (["0:00", "0:04"], ["seconds", "shot", "time"]))
        self.assertEqual([shot["length"] for shot in boards.read_shots("shot,time\n1,4")[0]], [4])

    def test_a_missing_length_gives_no_wrong_times(self):
        made, board = self.make(["1.png", "2.png"], "shot,seconds\n1,3\n2,\n")
        self.assertEqual([shot["time"] for shot in board["shots"]], ["3 s", ""])
        self.assertEqual((board["running"], made["props"]["seconds"]), ("", None))
        self.assertIn("1 of 2 shots have no length", made["props"]["notes"][0])

    def test_unclear_lists_are_refused(self):
        two = ["1.png", "2.png"]
        for said, table in (("2 pictures and 1 shots", "shot,action\n1,a\n"), ("no such file", "shot,picture\n1,3.png\n"), ("row 3.*'soon'", "shot,seconds\n1,2\n2,soon\n"),
                            ("without a heading", "shot,action\n1,She waits, then runs\n2,b\n"), ("no heading that is known", "1,She waits\n2,b\n"),
                            ("two columns", "shot,lens,Lens\n1,a,b\n2,a,b\n"), ("no shots", "shot,action\n"), ("empty", " \n")):
            with self.subTest(said=said):
                self.refused(said, two, table)
        self.refused("several of that name", ["x/1.png", "y/1.png"], "shot,picture\n1,1.png\n")
        self.make(["x/1.png", "y/1.png"], "shot,picture\n1,y/1.png\n2,x\\1.png\n")

    def test_what_is_left_out_is_said(self):
        made, _ = self.make({"1.png": png(), "2.png": png(), "read me.txt": b"hello"}, "shot,picture\n1,2.png\n")
        self.assertEqual(made["props"]["notes"], ["read me.txt in the ZIP is not a picture and was left out", "1.png is in no row of the shot list and was left out"])

    def test_bad_pictures_are_named(self):
        self.refused("two.heic is not a JPEG", {"1.png": png(), "two.heic": b"\0\0\0\x18ftypheic"})
        self.refused("broken.png is damaged", {"1.png": png(), "broken.png": png()[:40]})
        self.refused("no pictures", {"a.txt": b"x"})

    def test_words_are_printed_and_not_run(self):
        words = '#panic("no") *a* $x$ @b \\ <c>'
        table = "shot,action\n1,\"" + words.replace('"', '""') + "\nsecond line\"\n"
        _, board = self.make(["1.png"], table, title=words)
        self.assertEqual(board["shots"][0]["notes"][0]["text"], words + "\nsecond line")

    def test_tables_from_excel(self):
        for encoding in ("utf-8-sig", "utf-16", "cp1252"):
            _, board = self.make(["1.png"], "shot\taction\n1\tCafé\n", encoding=encoding)
            self.assertEqual(board["shots"][0]["notes"][0]["text"], "Café")

    def test_long_notes_go_on_on_the_next_page(self):
        def pages(pdf):
            return int(re.search(rb"/Type\s*/Pages\b.*?/Count (\d+)", pdf, re.S)[1])
        for layout in ("grid", "list"):
            short = self.make(["1.png"], "shot,action\n1,word\n", layout=layout)[1]["pdf"]
            long = self.make(["1.png"], "shot,action\n1," + "word " * 6000 + "\n", layout=layout)[1]["pdf"]
            self.assertEqual(pages(short), 1)
            self.assertGreater(pages(long), 2, layout)

    def test_every_setting_makes_a_page_and_the_same_one_again(self):
        first = self.make(["1.png", "2.png", "3.png", "4.png"])[1]["pdf"]
        self.assertEqual(first, self.make(["1.png", "2.png", "3.png", "4.png"])[1]["pdf"])
        for paper in ("a4", "a3", "letter"):
            for frame in ("auto", *boards.SHAPES):
                self.make(["1.png"], paper=paper, frame=frame, orientation="portrait", columns=6, picture_fit="fill")
        self.refused("not a colour", ["1.png"], accent="red")

    def test_long_scene_names_are_kept(self):
        _, board = self.make(["1.png"], "scene,shot\nINT. HARBOUR,Wide shot\n")
        self.assertEqual(board["shots"][0]["name"], "INT. HARBOUR, Wide shot")


if __name__ == "__main__":
    unittest.main()
