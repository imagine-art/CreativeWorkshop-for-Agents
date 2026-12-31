"""Offline tests for animated titles: the file format, the times, and what is really drawn."""
import os
import subprocess
import sys
import tempfile
import unittest

import imageio_ffmpeg

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import adapter  # noqa: E402
import title_cards as cards  # noqa: E402

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()


class FileTests(unittest.TestCase):
    def test_reads_kinds_times_and_lines(self):
        found = cards.read_titles("# my film\n\n0:05-0:10 name\r\nSara Khan\r\nBoat builder\r\n\r\n1:02:03,5 --> 1:02:08 Title:\nEnd\n\n0:00 PLACE\n10:30 in the morning\n")
        self.assertEqual([(t["kind"], t["start"], t["end"], t["lines"]) for t in found], [
            ("place", 0, None, ["10:30 in the morning"]), ("name", 5, 10, ["Sara Khan", "Boat builder"]), ("title", 3723.5, 3728, ["End"])])

    def test_a_mistyped_start_is_refused_and_not_shown_as_words(self):
        for text, said in (("0:05 naem\nSara", "line 1"), ("0:05\nSara", "kind of title is missing"), ("Sara", "has to start"),
                           ("0:01 name\nSara\n\n0:05-0:1o name\nAli", "line 4"), ("0:75 name\nSara", "0:75"),
                           ("0:05-0:04 name\nSara", "at least 1 second"), ("0:05 name\n\n0:09 name\nAli", "no words"),
                           ("0:05 name\na\nb\nc\nd", "at most 3"), ("", "no titles")):
            with self.subTest(text=text), self.assertRaisesRegex(cards.TitleError, said):
                cards.read_titles(text)

    def test_times_that_are_left_out(self):
        titles = cards.read_titles("0:00 name\nSara\n\n0:03 name\nAli\n\n0:10-0:30 place\nLahore\n\n0:12 credits\nEnd")
        notes = cards.set_times(titles, 20)
        self.assertEqual([t["end"] for t in titles], [3, 8, 20, 20])
        self.assertEqual(notes, ["the place at 0:10 ends with the video at 0:20, not at 0:30"])
        with self.assertRaisesRegex(cards.TitleError, "after the end"):
            cards.set_times(cards.read_titles("0:25 name\nSara"), 20)

    def test_credits_keep_gaps_and_addresses(self):
        self.assertEqual(cards.credit_rows(["Music: Ali", "", "https://example.org", "Thanks:"]),
                         [("pair", "Music", "Ali"), ("gap",), ("heading", "https://example.org"), ("heading", "Thanks")])


class PictureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.video = cls.make("base.mp4", "color=0x204060:s=640x360:r=25:d=6", "-f", "lavfi", "-i", "sine=d=6", "-c:a", "aac")

    @classmethod
    def make(cls, name, source, *more):
        path = os.path.join(cls.temp.name, name)
        subprocess.run([FFMPEG, "-v", "error", "-y", "-f", "lavfi", "-i", source, *more, "-c:v", "libx264", "-pix_fmt", "yuv420p", path], check=True)
        return path

    def run_titles(self, text, video=None, font=None, **settings):
        folder = tempfile.mkdtemp(dir=self.temp.name)
        listed = os.path.join(folder, "titles.txt")
        with open(listed, "w", encoding="utf-8") as f:
            f.write(text)
        inputs = {"video": {"path": video or self.video}, "titles": {"path": listed}, **({"font": {"path": font}} if font else {})}
        return adapter.invoke({"capability": "video.composite.titles@1", "inputs": inputs, "settings": settings, "output_dir": folder})["outputs"]["video"]

    def frame(self, path, at, size=(640, 360)):
        raw = subprocess.run([FFMPEG, "-v", "error", "-ss", str(at), "-i", path, "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                             capture_output=True, check=True).stdout
        self.assertEqual(len(raw), size[0] * size[1] * 3)
        return raw

    def changed(self, path, at, size=(640, 360)):
        """The box of all pixels that differ from the plain video."""
        raw, width = self.frame(path, at, size), size[0]
        base = raw[-3:]
        spots = [n // 3 for n in range(0, len(raw), 3) if max(abs(raw[n + c] - base[c]) for c in range(3)) > 40]
        if not spots:
            return None
        return min(n % width for n in spots), spots[0] // width, max(n % width for n in spots), spots[-1] // width

    def test_a_name_comes_and_goes_at_its_time_and_place(self):
        made = self.run_titles("0:01-0:04 name\nSara Khan\nBoat builder")
        self.assertEqual((made["props"]["width"], made["props"]["height"], made["props"]["has_audio"]), (640, 360, True))
        self.assertAlmostEqual(made["props"]["duration"], 6, delta=0.1)
        self.assertIsNone(self.changed(made["path"], 0.9))
        self.assertIsNone(self.changed(made["path"], 4.04))
        left, top, right, bottom = self.changed(made["path"], 2.5)
        self.assertAlmostEqual(left, 38, delta=2)
        self.assertAlmostEqual(bottom, 331, delta=3)
        self.assertGreater(top, 240)
        self.assertLess(right, 320)

    def test_the_right_side_mirrors_the_left(self):
        left = self.changed(self.run_titles("0:00-0:04 name\nSara Khan", style="box", panel_color="#FFFFFF", panel_opacity=1)["path"], 2)
        right = self.changed(self.run_titles("0:00-0:04 name\nSara Khan", style="box", panel_color="#FFFFFF", panel_opacity=1, side="right")["path"], 2)
        self.assertAlmostEqual(left[0], 639 - right[2], delta=2)
        self.assertEqual((left[1], left[3]), (right[1], right[3]))

    def test_colours_are_the_ones_asked_for(self):
        raw = self.frame(self.run_titles("0:00-0:04 name\nSara", style="box", accent_color="#D02040", panel_color="#208040", panel_opacity=1)["path"], 2)
        for wanted in ((0xD0, 0x20, 0x40), (0x20, 0x80, 0x40)):
            near = sum(all(abs(raw[n + c] - wanted[c]) < 14 for c in range(3)) for n in range(0, len(raw), 3))
            self.assertGreater(near, 30, wanted)

    def test_a_title_is_in_the_middle_and_long_words_stay_on_the_picture(self):
        for text in ("A Day on the River\nFilmed in Lahore", "An extraordinarily complicated and lengthy heading about responsibilities", "Donaudampfschifffahrtsgesellschaftskapitaen"):
            left, top, right, bottom = self.changed(self.run_titles(f"0:00-0:04 title\n{text}")["path"], 2)
            self.assertGreater(left, 20)
            self.assertAlmostEqual((left + right) / 2, 320, delta=4)
            self.assertAlmostEqual((top + bottom) / 2, 180, delta=14)

    def test_signs_that_libass_would_obey_are_drawn(self):
        plain = self.changed(self.run_titles("0:00-0:04 title\nab")["path"], 2)
        marked = self.changed(self.run_titles("0:00-0:04 title\n{\\fs5}a\\Nb")["path"], 2)
        self.assertGreater(marked[2] - marked[0], 2 * (plain[2] - plain[0]))
        self.assertLess(marked[3] - marked[1], 2 * (plain[3] - plain[1]))

    def test_credits_roll_up_and_leave(self):
        path = self.run_titles("0:00 credits\nThe End\n\nMusic: Ali Raza", panel_opacity=0)["path"]
        tops = [self.changed(path, at)[1] for at in (2.4, 3.0, 3.6)]
        self.assertGreater(tops[0], tops[1])
        self.assertAlmostEqual(tops[0] - tops[1], tops[1] - tops[2], delta=3)
        with self.assertRaisesRegex(adapter.Stop, "need at least"):
            self.run_titles("0:00 credits\n" + "Someone\n" * 60)

    def test_titles_that_would_cover_each_other_are_refused(self):
        with self.assertRaisesRegex(adapter.Stop, "still on screen"):
            self.run_titles("0:00-0:04 name\nSara\n\n0:03-0:06 name\nAli")
        self.run_titles("0:00-0:03 name\nSara\n\n0:03-0:06 name\nAli\n\n0:00-0:05 place\nLahore")

    def test_letters_no_font_has_are_refused(self):
        with self.assertRaises(adapter.Stop) as caught:
            self.run_titles("0:00-0:04 name\n\U000F5A5A\U000F5A5B")
        self.assertEqual(caught.exception.code, "video.missing-letters")

    def test_own_font_changes_the_letters_and_a_bad_one_is_refused(self):
        medium = os.path.join(adapter.FILES, "Poppins-Medium.ttf")
        strong = self.frame(self.run_titles("0:00-0:04 title\nRiver")["path"], 2)
        light = self.frame(self.run_titles("0:00-0:04 title\nRiver", font=medium)["path"], 2)
        self.assertGreater(sum(strong[n] > 200 for n in range(0, len(strong), 3)), 1.15 * sum(light[n] > 200 for n in range(0, len(light), 3)))
        with self.assertRaises(adapter.Stop) as caught:
            self.run_titles("0:00-0:04 title\nRiver", font=self.video)
        self.assertEqual(caught.exception.code, "video.bad-font")

    def test_upright_phone_video_and_odd_sizes(self):
        flat = self.make("flat.mp4", "color=0x204060:s=640x360:r=25:d=3")
        turned = os.path.join(self.temp.name, "turned.mp4")
        subprocess.run([FFMPEG, "-v", "error", "-y", "-display_rotation", "90", "-i", flat, "-c", "copy", turned], check=True)
        made = self.run_titles("0:00-0:03 name\nSara Khan", turned)
        self.assertEqual((made["props"]["width"], made["props"]["height"]), (360, 640))
        self.assertGreater(self.changed(made["path"], 1.5, (360, 640))[1], 500)
        odd = os.path.join(self.temp.name, "odd.mkv")
        subprocess.run([FFMPEG, "-v", "error", "-y", "-f", "lavfi", "-i", "color=0x204060:s=321x241:r=25:d=3,format=yuv444p", "-c:v", "ffv1", odd], check=True)
        self.assertEqual(self.run_titles("0:00-0:03 title\nRiver", odd)["props"]["width"], 320)

    def test_every_look_draws_words(self):
        for style in ("bar", "box", "plain"):
            for animation in ("smooth", "fade", "none"):
                with self.subTest(style=style, animation=animation):
                    path = self.run_titles("0:00-0:03 name\nSara\nBuilder\n\n0:03-0:06 title\nRiver\nLahore", style=style, animation=animation)["path"]
                    self.assertIsNotNone(self.changed(path, 1.5))
                    self.assertIsNotNone(self.changed(path, 4.5))
                    self.assertEqual(self.changed(path, 0.0) is not None, animation == "none")


if __name__ == "__main__":
    unittest.main()
