import json
import os
import re
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ADAPTER = os.path.join(os.path.dirname(HERE), "src", "adapter.py")
sys.path.insert(0, os.path.dirname(ADAPTER))
import slides  # noqa: E402
import surface  # noqa: E402

FPS = 8


def card(title, *lines, size=(640, 360), paper=255):
    picture = np.full((size[1], size[0], 3), paper, np.uint8)
    for n, line in enumerate((title, *lines)):
        cv2.putText(picture, line, (30, 60 + 50 * n), cv2.FONT_HERSHEY_SIMPLEX, 1 if n else 1.4, (40, 40, 40), 2, cv2.LINE_AA)
    return picture


RIVER, SEA, DELTA = card("Rivers", "shape the land"), card("The sea", "has its tides"), card("Deltas", "grow slowly")


def footed(slide):
    return cv2.putText(slide, "A talk on water", (250, 350), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (90, 90, 90), 1, cv2.LINE_AA)


def barred(slide, number, moved=0):
    """The bar of a presentation program over the foot of a slide. Some of its buttons can be a little further to the right."""
    picture = cv2.rectangle(slide.copy(), (20, 318), (340, 356), (30, 30, 30), -1)
    for n, x in enumerate(range(40, 320, 40)):
        cv2.circle(picture, (x + 6 * (n < moved), 337), 7, (230, 230, 230), 2, cv2.LINE_AA)
    return cv2.putText(picture, str(number), (325, 342), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (230, 230, 230), 1, cv2.LINE_AA)


def film(folder, parts, *options, name="talk.mp4"):
    """A video of (picture, seconds), or of (function of the number of the frame, seconds)."""
    path, frames = os.path.join(folder, name), []
    for picture, seconds in parts:
        for _ in range(round(seconds * FPS)):
            frames.append(picture(len(frames)) if callable(picture) else picture)
    height, width = frames[0].shape[:2]
    subprocess.run([surface.ffmpeg(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}",
                    "-r", str(FPS), "-i", "-", *options, "-pix_fmt", "yuv420p", path], input=b"".join(f.tobytes() for f in frames), check=True)
    return path


def ask(path, out, **settings):
    request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
        "capability": "video.frames.slides@1", "inputs": {"video": {"path": path}}, "settings": settings, "output_dir": out}}
    return json.loads(subprocess.run([sys.executable, "-I", ADAPTER], input=json.dumps(request) + "\n",
                                     capture_output=True, text=True, check=True).stdout)


def read(path):
    """The pictures of a PDF, after checking that its table of contents points at its objects."""
    with open(path, "rb") as f:
        data = f.read()
    table = int(re.search(rb"startxref\n(\d+)\n%%EOF\n$", data)[1])
    for number, at in enumerate(re.findall(rb"(\d{10}) 00000 n ", data[table:]), 1):
        assert data[int(at):].startswith(b"%d 0 obj\n" % number), number
    pages = [cv2.imdecode(np.frombuffer(data[m.end():m.end() + int(m[1])], np.uint8), cv2.IMREAD_COLOR)
             for m in re.finditer(rb"/DCTDecode /Length (\d+) >>\nstream\n", data)]
    assert len(pages) == int(re.search(rb"/Count (\d+)", data)[1])
    return pages


class Slides(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name

    def take(self, path, **settings):
        """(pages, times on screen)."""
        reply = ask(path, self.folder, **settings)
        self.assertNotIn("error", reply)
        outputs = reply["result"]["outputs"]
        with open(outputs["times"]["path"], encoding="utf-8") as f:
            times = json.load(f)
        pages = read(outputs["document"]["path"])
        self.assertEqual((len(pages), len(pages)), (outputs["document"]["props"]["pages"], times["count"]))
        self.assertEqual([slide["page"] for slide in times["slides"]], list(range(1, len(pages) + 1)))
        return pages, [slide["shown"] for slide in times["slides"]]

    def same(self, page, picture, delta=4):
        self.assertEqual(page.shape, picture.shape)
        self.assertLess(np.abs(page.astype(int) - picture).mean(), delta)

    def test_a_slide_shown_for_exactly_the_minimum_is_included(self):
        middle = card("Outline", "Schedule", "Budget")
        for seconds, expected in ((1.5, 2), (2, 3), (2.5, 3)):
            with self.subTest(seconds=seconds):
                path = film(self.folder, [(RIVER, 3), (middle, seconds), (SEA, 3)])
                pages, _ = self.take(path, min_seconds=2)
                self.assertEqual(len(pages), expected)
                if expected == 3:
                    self.same(pages[1], middle)

    def test_a_slide_that_comes_back_or_fills_up_has_one_page(self):
        steps = [card("Plan", *("read", "write", "rest")[:n]) for n in (1, 2, 3)]
        path = film(self.folder, [(RIVER, 4), *((step, 3) for step in steps), (RIVER, 3), (SEA, 4)])
        pages, shown = self.take(path)
        for page, picture in zip(pages, (RIVER, steps[2], SEA), strict=True):
            self.same(page, picture)
        self.assertEqual(shown, [[[0, 3.5], [13, 15.5]], [[4, 12.5]], [[16, 19.5]]])
        pages, _ = self.take(path, steps="all")
        for page, picture in zip(pages, (RIVER, *steps, SEA), strict=True):
            self.same(page, picture)

    def test_what_moves_all_the_time_makes_no_slides(self):
        """The speaker in a corner, and a film on a slide. The next slide has its words only where the film was."""
        noise = np.random.default_rng(1).integers(0, 255, (40, 9, 16, 3), np.uint8)
        words = np.full_like(RIVER, 255)
        cv2.putText(words, "Part 2", (200, 220), cv2.FONT_HERSHEY_SIMPLEX, 2, (40, 40, 40), 4, cv2.LINE_AA)

        def talk(slide, playing=False):
            def frame(n):
                picture = slide.copy()
                if playing:
                    picture[130:290, 130:450] = cv2.resize(noise[(n * 7) % 40], (320, 160))
                picture[270:, 520:] = cv2.resize(noise[n % 40], (120, 90))
                return picture
            return frame

        pages, shown = self.take(film(self.folder, [(talk(RIVER), 12), (talk(SEA, True), 14), (talk(words), 8), (talk(DELTA), 8)]))
        for page, picture in zip(pages, (RIVER, SEA, words, DELTA), strict=True):
            self.same(page[:120, :510], picture[:120, :510])
        self.same(pages[2][130:260, :510], words[130:260, :510])
        self.assertEqual([times[0][0] for times in shown], [0, 12, 26, 34])

    def test_a_speaker_who_pauses(self):
        """Eight seconds of moving, eight of sitting still in another place each time, beside three slides."""
        noise = np.random.default_rng(4).integers(0, 255, (400, 9, 16, 3), np.uint8)

        def talk(slide):
            def frame(n):
                picture = slide.copy()
                picture[270:, 520:] = cv2.resize(noise[n if n // 64 % 2 == 0 else n // 64 * 64], (120, 90))
                return picture
            return frame

        _, shown = self.take(film(self.folder, [(talk(RIVER), 20), (talk(SEA), 16), (talk(DELTA), 14)]))
        self.assertEqual([times[0][0] for times in shown], [0, 20, 36])

    def test_a_fade_a_pointer_and_slides_flicked_past_are_left_out(self):
        def fade(n):
            share = (n - 32) / 8
            return cv2.addWeighted(RIVER, 1 - share, SEA, share, 0)

        def pointed(n):
            picture = SEA.copy()
            cv2.circle(picture, (300 + 5 * (n % 40), 250), 5, (0, 0, 0), -1)
            return picture

        path = film(self.folder, [(RIVER, 4), (fade, 1), (pointed, 6), (DELTA, 1), (card("Skipped", "too"), 1), (card("End"), 4)])
        pages, shown = self.take(path)
        self.assertEqual([times[0][0] for times in shown], [0, 5, 13])
        self.same(pages[1], SEA)
        self.assertEqual(len(self.take(path, min_seconds=5)[0]), 1)

    def test_buttons_that_pop_up_make_no_slides(self):
        """The bar of a presentation program over the foot of the slides, whenever the mouse moves."""
        plain = [footed(card(*lines)) for lines in (("Rivers", "shape the land"), ("The sea", "has its tides"), ("Deltas", "grow slowly"),
                                                    ("Lakes", "are still", "and deep", "and cold", "and old", "and blue"))]
        bars = [barred(picture, number) for number, picture in enumerate(plain, 1)]
        parts = [(plain[0], 6), (bars[0], 3), (bars[1], 3), (plain[1], 6), (bars[1], 3), (plain[2], 6), (bars[2], 3), (bars[3], 3), (plain[3], 6)]
        noise = np.random.default_rng(5).integers(0, 255, (40, 9, 16, 3), np.uint8)

        def beside(slide):
            def frame(n):
                picture = slide.copy()
                picture[:90, 520:] = cv2.resize(noise[n % 40], (120, 90))
                return picture
            return frame

        speaker = [(beside(picture), seconds) for picture, seconds in parts]
        for parts, steps in ((parts, "last"), (parts, "all"), (speaker, "last")):
            pages, shown = self.take(film(self.folder, parts), steps=steps)
            for page, picture in zip(pages, plain, strict=True):
                self.same(page[90:], picture[90:])
            self.assertEqual(shown, [[[0, 8.5]], [[9, 20.5]], [[21, 29.5]], [[30, 38.5]]])

    def test_buttons_that_move_a_little_from_slide_to_slide(self):
        """The number of the slide gets wider, for example. The first and the last bar are not alike, but both are like the ones between."""
        plain = [footed(card(*lines)) for lines in (("Rivers", "shape the land"), ("The sea", "has its tides"), ("Deltas", "grow slowly"),
                                                    ("Lakes", "are still"), ("Rain", "falls down"))]
        parts = [(plain[0], 6)]
        for number, (picture, moved) in enumerate(zip(plain, (0, 0, 3, 3, 6))):
            parts += [(barred(picture, number, moved), 3), (picture, 6)]
        pages, _ = self.take(film(self.folder, parts))
        for page, picture in zip(pages, plain, strict=True):
            self.same(page, picture)

    def test_what_comes_and_goes_on_one_slide_is_kept(self):
        """It could be an answer that is shown twice. A page too many is better than one that is missing."""
        asked = footed(card("Rivers", "How long is the Nile?"))
        answer = cv2.rectangle(asked.copy(), (200, 290), (460, 356), (60, 160, 60), -1)
        cv2.putText(answer, "6650 km", (230, 340), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3, cv2.LINE_AA)
        pages, _ = self.take(film(self.folder, [(asked, 6), (answer, 3), (asked, 6), (answer, 3), (asked, 6), (SEA, 4)]))
        for page, picture in zip(pages, (asked, answer, SEA), strict=True):
            self.same(page, picture)

    def test_the_foot_of_the_slides_is_not_what_pops_up(self):
        """A browser shows another address there each time, so the foot below it is what looks the same on all slides."""
        plain = [card(title, line) for title, line in (("Rivers", "shape the land"), ("The sea", "has its tides"), ("Deltas", "grow slowly"), ("Lakes", "are still"))]
        parts = []
        for picture, address in zip(plain, ("example.org/rivers", "water.example/tides/2", "delta.example/slow", "lakes.example/of/the/north")):
            cv2.putText(picture, "A talk on water, page by page", (30, 345), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (90, 90, 90), 1, cv2.LINE_AA)
            linked = picture.copy()
            cv2.rectangle(linked, (0, 325), (330, 359), (225, 225, 225), -1)
            cv2.putText(linked, address, (10, 347), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (60, 60, 60), 1, cv2.LINE_AA)
            parts += [(picture, 5), (linked, 3), (picture, 3)]
        pages, _ = self.take(film(self.folder, parts))
        for picture in plain:
            self.assertLess(min(np.abs(page[320:].astype(int) - picture[320:]).mean() + np.abs(page[:320].astype(int) - picture[:320]).mean() for page in pages), 4)

    def test_what_stays_on_a_slide_belongs_to_it(self):
        """The same stamp comes on every slide, and a last line at the same place. Neither goes away before the slide does."""
        plain = [card(*lines) for lines in (("Rivers", "shape the land"), ("The sea", "has its tides"), ("Deltas", "grow slowly"), ("Lakes", "are still"))]
        full = [picture.copy() for picture in plain]
        for picture in full:
            cv2.rectangle(picture, (380, 280), (620, 340), (60, 160, 60), -1)
            cv2.putText(picture, "Correct!", (400, 322), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3, cv2.LINE_AA)
        pages, _ = self.take(film(self.folder, [part for pair in zip(plain, full) for part in ((pair[0], 4), (pair[1], 4))]))
        for page, picture in zip(pages, full, strict=True):
            self.same(page, picture)

    def test_a_change_of_colour_alone_can_be_a_new_slide(self):
        red, green = card("Status"), card("Status")
        red[130:230, 220:420] = (54, 67, 244)
        green[130:230, 220:420] = (80, 175, 76)
        pages, shown = self.take(film(self.folder, [(red, 4), (green, 4)]))
        self.assertEqual(len(pages), 2)
        self.same(pages[0], red)
        self.same(pages[1], green)

    def test_slides_that_differ_in_one_line(self):
        titles = ("Continuity", "Avoid a power vacuum", "Talent development", "Too busy", "Attitude of leaders", "Look for a mentor")
        cards = [cv2.putText(card(title), "a talk, page by page", (30, 345), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (90, 90, 90), 1, cv2.LINE_AA) for title in titles]
        pages, _ = self.take(film(self.folder, [(cards[n], 3) for n in (0, 1, 2, 1, 2, 3, 4, 3, 5)]))
        for page, picture in zip(pages, cards, strict=True):
            self.same(page, picture)

    def test_one_small_word_is_a_new_slide_and_a_pointer_is_not(self):
        cards = [card("") for _ in range(4)]
        for picture, title in zip(cards, ("Credentials", "Project history", "Budget 2026", "Newcomers")):
            cv2.putText(picture, title, (30, 57), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (90, 90, 90), 1, cv2.LINE_AA)
            cv2.putText(picture, "a talk about all of these things, page by page", (30, 340), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (90, 90, 90), 1, cv2.LINE_AA)

        def pointed(slide):
            def frame(n):
                picture = slide.copy()
                x, y = 200 + (n // 12 * 97) % 300, 100 + (n // 12 * 61) % 200
                cv2.fillPoly(picture, [np.array([(x, y), (x, y + 10), (x + 7, y + 7)])], (0, 0, 0))
                return picture
            return frame

        path = film(self.folder, [(pointed(picture), 7) for picture in cards])
        self.assertEqual(len(self.take(path, change=3)[0]), 1)
        pages, shown = self.take(path)
        self.assertEqual([times[0][0] // 7 for times in shown], [0, 1, 2, 3])
        for page, picture in zip(pages, cards, strict=True):
            self.same(page[45:62, 30:140], picture[45:62, 30:140])

    def test_a_recording_that_stores_only_changes(self):
        """The picture at second 5 is the frame stored at second 0; the next one is stored at second 6."""
        for n, picture in enumerate((RIVER, SEA, DELTA, DELTA)):
            cv2.imwrite(os.path.join(self.folder, f"{n}.png"), picture)
        plan = os.path.join(self.folder, "plan.txt")
        with open(plan, "w", encoding="ascii") as f:
            f.write("".join(f"file {n}.png\nduration {seconds}\n" for n, seconds in enumerate((6, 9, 5, 1))))
        path = os.path.join(self.folder, "changes.mp4")
        subprocess.run([surface.ffmpeg(), "-v", "error", "-f", "concat", "-i", plan, "-fps_mode", "vfr", "-pix_fmt", "yuv420p", path], check=True)
        pages, shown = self.take(path)
        for page, picture in zip(pages, (RIVER, SEA, DELTA), strict=True):
            self.same(page, picture)
        self.assertEqual([times[0][0] for times in shown], [0, 6, 15])

    def test_a_long_talk(self):
        """FFmpeg takes at most 100 terms in a row."""
        cards = [card(f"Slide {n}", f"it is number {n}", size=(320, 180)) for n in range(130)]
        pages, _ = self.take(film(self.folder, [(picture, 2.5) for picture in cards], "-preset", "ultrafast"))
        self.assertEqual(len(pages), 130)
        self.same(pages[129], cards[129])

    def test_empty_screens_are_not_slides(self):
        white, black = np.full_like(RIVER, 255), np.zeros_like(RIVER)
        path = film(self.folder, [(white, 3), (RIVER, 4), (black, 3), (RIVER, 4), (white, 3)])
        self.assertEqual(self.take(path)[1], [[[3, 6.5], [10, 13.5]]])
        self.assertEqual(ask(film(self.folder, [(white, 4)]), self.folder)["error"]["data"]["code"], "input.unsuitable")

    def test_a_part_of_the_picture_and_pixels_that_are_not_square(self):
        beside = np.random.default_rng(2).integers(0, 255, (100, 360, 160, 3), np.uint8)

        def talk(slide):
            return lambda n: np.hstack([slide, beside[n % 100]])

        path = film(self.folder, [(talk(RIVER), 4), (talk(SEA), 4)])
        pages, _ = self.take(path, box="0,0,640,360")
        self.same(pages[0], RIVER)
        self.same(pages[1], SEA)
        narrow = [cv2.resize(picture, (480, 360), interpolation=cv2.INTER_AREA) for picture in (RIVER, SEA)]
        path = film(self.folder, [(picture, 4) for picture in narrow], "-vf", "setsar=4/3")
        self.same(self.take(path)[0][1], SEA, 6)
        self.assertEqual(self.take(path, box="0,0,320,360")[0][0].shape, (360, 320, 3))

    def test_the_same_file_every_time(self):
        path, found = film(self.folder, [(RIVER, 3), (SEA, 3)]), []
        for _ in range(2):
            self.take(path)
            with open(os.path.join(self.folder, "slides.pdf"), "rb") as f:
                found.append(f.read())
        self.assertEqual(*found)

    def test_requests_that_cannot_work_are_explained(self):
        noise = np.random.default_rng(3).integers(0, 255, (40, 9, 16, 3), np.uint8)
        moving = film(self.folder, [(lambda n: cv2.resize(noise[n], (640, 360)), 5)], name="moving.mp4")
        broken = os.path.join(self.folder, "broken.mp4")
        with open(broken, "wb") as f:
            f.write(b"not a video")
        for path, code, settings in ((moving, "input.unsuitable", {}), (moving, "input.invalid", {"box": "1,2,3"}),
                                     (moving, "input.invalid", {"box": "900,0,10,10"}), (broken, "input.unreadable", {})):
            with self.subTest(code=code, **settings):
                error = ask(path, self.folder, **settings)["error"]["data"]
                self.assertEqual(error["code"], code)
                self.assertTrue(error["fix"])
        self.assertFalse(os.path.exists(os.path.join(self.folder, "slides.pdf")))


if __name__ == "__main__":
    unittest.main()
