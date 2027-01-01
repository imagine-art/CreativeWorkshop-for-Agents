"""Retiming animations made here, with known colours and times.

    .cw/envs/pillow/bin/python -I providers/pillow/tests/test_retime.py
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest

from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ADAPTER = os.path.join(os.path.dirname(HERE), "src", "adapter.py")
sys.path.insert(0, os.path.dirname(ADAPTER))
import retime  # noqa: E402

RED, GREEN, BLUE, WHITE = (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 255)


class RetimeTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name

    def animation(self, fmt="gif", colours=(RED, GREEN, BLUE, WHITE), times=(100, 200, 300, 400), **options):
        path = os.path.join(self.folder, f"in.{fmt}")
        frames = [Image.new("RGB", (8, 8), colour) for colour in colours]
        if fmt == "webp":
            options["lossless"] = True
        frames[0].save(path, save_all=True, append_images=frames[1:], duration=list(times), **options)
        return path

    def call(self, path, **settings):
        request = {"jsonrpc": "2.0", "id": 0, "method": "invoke", "params": {
            "capability": "image.animated.retime@1", "settings": settings,
            "inputs": {"image": {"path": path}}, "output_dir": self.folder}}
        done = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=json.dumps(request) + "\n",
                              capture_output=True, text=True, encoding="utf-8")
        return json.loads(done.stdout)

    def run_retime(self, path, **settings):
        output = self.call(path, **settings)["result"]["outputs"]["image"]
        colours, times = [], []
        with Image.open(output["path"]) as image:
            loop = image.info.get("loop")
            for number in range(getattr(image, "n_frames", 1)):
                image.seek(number)
                colours.append(image.convert("RGB").getpixel((0, 0)))
                times.append(int(image.info.get("duration", 0)))
        return output, colours, times, loop

    def test_faster_and_slower_in_every_format(self):
        for fmt in ("gif", "webp", "png"):
            with self.subTest(fmt=fmt):
                output, colours, times, _ = self.run_retime(self.animation(fmt), speed=2)
                self.assertEqual(output["format"], fmt)
                self.assertEqual(colours, [RED, GREEN, BLUE, WHITE])
                self.assertEqual(times, [50, 100, 150, 200])
                self.assertEqual(self.run_retime(self.animation(fmt), speed=0.5)[2], [200, 400, 600, 800])

    def test_backwards_and_there_and_back(self):
        _, colours, times, _ = self.run_retime(self.animation(), direction="reverse")
        self.assertEqual((colours, times), ([WHITE, BLUE, GREEN, RED], [400, 300, 200, 100]))
        _, colours, times, _ = self.run_retime(self.animation(), direction="boomerang")
        self.assertEqual(colours, [RED, GREEN, BLUE, WHITE, BLUE, GREEN])
        self.assertEqual(times, [100, 200, 300, 400, 300, 200])

    def test_a_part_shortens_the_frames_at_its_ends(self):
        _, colours, times, _ = self.run_retime(self.animation(), start_seconds=0.2, end_seconds=0.8)
        self.assertEqual((colours, times), ([GREEN, BLUE, WHITE], [100, 300, 200]))

    def test_frames_too_short_to_show_are_left_out_and_the_length_stays(self):
        path = self.animation(colours=[RED, GREEN, BLUE, WHITE] * 5, times=[30] * 20)
        output, _, times, _ = self.run_retime(path, speed=3)
        self.assertEqual(sum(times), 200)
        self.assertTrue(all(time >= 20 for time in times), times)
        self.assertIn("left out", output["props"]["warnings"][0])

    def test_rounding_does_not_add_up(self):
        frames = retime.retimed([(n, 100) for n in range(30)], 3, 10)
        self.assertEqual(sum(time for _, time in frames), 1000)

    def test_repeat_keeps_short_frames_and_delays(self):
        colours = [(i * 4, 90, 170) for i in range(60)]
        times = [17, 16, 17] * 20
        for fmt in ("webp", "png"):
            with self.subTest(fmt=fmt):
                path = self.animation(fmt, colours=colours, times=times, loop=1)
                _, shown, delays, loop = self.run_retime(path, repeat="forever")
                self.assertEqual(loop, 0)
                self.assertEqual(len(shown), 60)
                self.assertEqual(shown, colours)
                self.assertEqual(delays, times)

    def test_repeat(self):
        once = self.animation()                          # no loop count: a GIF plays once
        self.assertIsNone(self.run_retime(once)[3])
        self.assertEqual(self.run_retime(once, repeat="forever")[3], 0)
        forever = self.animation(loop=0)
        self.assertIsNone(self.run_retime(forever, repeat="once")[3])
        self.assertEqual(self.run_retime(forever)[3], 0)
        self.assertEqual(self.run_retime(self.animation("webp", loop=0), repeat="once")[3], 1)

    def test_see_through_parts_stay(self):
        path = os.path.join(self.folder, "clear.gif")
        frames = [Image.new("RGBA", (8, 8), (0, 0, 0, 0)) for _ in range(2)]
        for x, frame in enumerate(frames):
            frame.putpixel((x, 0), (255, 0, 0, 255))
        frames[0].save(path, save_all=True, append_images=frames[1:], duration=100, disposal=2)
        output = self.call(path, direction="reverse")["result"]["outputs"]["image"]
        with Image.open(output["path"]) as image:
            first = image.convert("RGBA")
        self.assertEqual((first.getpixel((1, 0)), first.getpixel((0, 0))[3]), ((255, 0, 0, 255), 0))

    def test_a_still_picture_stays_as_it_is(self):
        still = os.path.join(self.folder, "still.jpg")
        Image.new("RGB", (8, 8), RED).save(still)
        output, colours, _, _ = self.run_retime(still, speed=2)
        self.assertEqual((output["format"], len(colours)), ("png", 1))
        self.assertIn("does not move", output["props"]["warnings"][0])

    def test_pages_are_not_an_animation(self):
        path = os.path.join(self.folder, "pages.tiff")
        page = Image.new("RGB", (8, 8))
        page.save(path, save_all=True, append_images=[page.copy()])
        self.assertIn("not an animation", self.call(path)["error"]["message"])

    def test_what_cannot_be_done_is_said(self):
        for path, settings, words in ((self.animation(), {"start_seconds": 5}, "past the end"),
                                      (self.animation(), {"start_seconds": 1, "end_seconds": 0.5}, "later than")):
            with self.subTest(words=words):
                self.assertIn(words, self.call(path, **settings)["error"]["message"])


if __name__ == "__main__":
    unittest.main()
