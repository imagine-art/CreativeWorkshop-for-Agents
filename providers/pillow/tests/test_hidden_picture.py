"""The hidden-picture utility, run inside the Pillow environment."""
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib

from PIL import Image, ImageChops, ImageDraw, ImageStat

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, SRC)
import hidden_picture  # noqa: E402


def square(size=(300, 200), box=(100, 50, 200, 150), mode="RGB", back="white", ink="black"):
    image = Image.new(mode, size, back)
    ImageDraw.Draw(image).rectangle(box, fill=ink)
    return image


def differs(picture, shift, box):
    """How different the picture is from itself, moved by one repeat, around the middle of the box."""
    left, top, right, bottom = box
    one = picture.crop((left - shift // 2, top, right - shift // 2, bottom))
    two = picture.crop((left - shift // 2 + shift, top, right - shift // 2 + shift, bottom))
    return sum(ImageStat.Stat(ImageChops.difference(one, two)).mean) / 3


class HiddenPicture(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name

    def ask(self, image, pattern=None, **settings):
        inputs = {}
        for name, picture in (("image", image), ("pattern", pattern)):
            if picture is not None:
                inputs[name] = {"path": os.path.join(self.dir, name + ".png")}
                picture.save(inputs[name]["path"])
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "image.convert.hidden-picture@1", "inputs": inputs, "settings": settings, "output_dir": self.dir}}
        reply = json.loads(subprocess.run([sys.executable, "-I", os.path.join(SRC, "adapter.py")], input=json.dumps(request) + "\n",
                                          capture_output=True, text=True, check=True).stdout)
        if "error" in reply:
            return reply["error"]["message"]
        pictures = []
        for name in ("image", "answer"):
            out = reply["result"]["outputs"][name]
            with Image.open(out["path"]) as picture:
                picture.load()
                self.assertEqual(picture.size, (out["props"]["width"], out["props"]["height"]))
            pictures.append(picture)
        return pictures

    def assert_hidden(self, result, near, far, inside, outside):
        self.assertLess(differs(result, near, inside), 3)
        self.assertGreater(differs(result, far, inside), 25)
        self.assertLess(differs(result, far, outside), 3)
        self.assertGreater(differs(result, near, outside), 25)

    def test_repeats_are_closer_together_where_the_shape_is(self):
        result, answer = self.ask(square(), width=900, strips=9, depth=30)
        self.assertEqual(result.size, (900, 600))
        self.assertEqual([answer.getpixel(at) for at in ((450, 300), (100, 300))], [255, 0])
        self.assert_hidden(result, 70, 100, (420, 260, 480, 340), (300, 480, 700, 580))

    def test_cross_eyed_swaps_near_and_far(self):
        result, _ = self.ask(square(), width=900, strips=9, depth=30, look="cross-eyed")
        self.assert_hidden(result, 100, 70, (420, 260, 480, 340), (300, 480, 700, 580))

    def test_a_see_through_logo_is_raised_whatever_its_color(self):
        logo = square(mode="RGBA", back=(0, 0, 0, 0), ink=(255, 255, 255, 255))
        _, answer = self.ask(logo, width=600)
        self.assertEqual([answer.getpixel(at) for at in ((300, 200), (30, 30))], [255, 0])

    def test_a_depth_map_keeps_its_steps(self):
        steps = Image.new("L", (300, 200))
        for n, shade in enumerate((0, 128, 255)):
            steps.paste(shade, (n * 100, 0, n * 100 + 100, 200))
        result, answer = self.ask(steps, width=900, strips=9, depth=40, read_as="depth", dots=False)
        self.assertEqual([answer.getpixel((x, 300)) for x in (150, 450, 750)], [0, 128, 255])
        for apart, middle in ((100, 150), (80, 450), (60, 750)):
            self.assertLess(differs(result, apart, (middle - 40, 100, middle + 40, 500)), 3)
        deep = steps.convert("I").point(lambda value: value * 257).convert("I;16")
        self.assertEqual(self.ask(deep, width=900, read_as="depth")[1].getpixel((450, 300)), 128)

    def test_your_own_pattern_and_the_dots(self):
        pattern = hidden_picture.confetti(80, 60, ("#ff0000", "#0000ff", "#ff00ff"), 5)
        result, _ = self.ask(square(), pattern, width=900, strips=9)
        self.assertEqual(ImageStat.Stat(result.crop((0, 100, 900, 600))).extrema[1], (0, 0))      # no green in it
        self.assertEqual([result.getpixel((x, 14)) for x in (400, 500)], [(0, 0, 0)] * 2)
        bare, _ = self.ask(square(), pattern, width=900, strips=9, dots=False)
        self.assertNotEqual([bare.getpixel((x, 14)) for x in (400, 500)], [(0, 0, 0)] * 2)

    def test_the_seed_draws_the_pattern(self):
        one, again, other = (self.ask(square(), width=600, seed=seed)[0].tobytes() for seed in (1, 1, 2))
        self.assertEqual(one, again)
        self.assertNotEqual(one, other)

    def test_the_drawn_pattern_joins_its_own_side(self):
        tile = hidden_picture.confetti(120, 120, hidden_picture.PALETTES["bright"], 1)
        def step(a, b):
            one, two = (tile.crop((x, 0, x + 1, 120)) for x in (a, b))
            return sum(ImageStat.Stat(ImageChops.difference(one, two)).mean)
        inside = [step(x, x + 1) for x in range(119)]
        self.assertLess(step(119, 0), max(inside))

    def test_the_drawn_pattern_joins_top_to_bottom(self):
        tile = hidden_picture.confetti(178, 890, hidden_picture.PALETTES["bright"], 1)
        def change(y):
            return sum(tile.getpixel((x, y - 1)) != tile.getpixel((x, y)) for x in range(tile.width))
        self.assertLessEqual(change(0), max(change(y) for y in range(1, tile.height)))

    def test_pictures_that_hide_nothing(self):
        self.assertIn("nothing to hide", self.ask(Image.new("RGB", (100, 100), "white")))
        self.assertIn("almost one colour", self.ask(square(), Image.new("RGB", (50, 50), "red")))

    def test_deep_colour_key_does_not_hide_its_neighbour(self):
        def chunk(name, data):
            return struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data))

        key = (51400, 3084, 1285)
        row = struct.pack(">B9H", 0, *key, key[0] + 1, *key[1:], 0, 0, 0)
        path = os.path.join(self.dir, "key.png")
        with open(path, "wb") as out:
            out.write(b"\x89PNG\r\n\x1a\n")
            out.write(chunk(b"IHDR", struct.pack(">IIBBBBB", 3, 1, 16, 2, 0, 0, 0)))
            out.write(chunk(b"tRNS", struct.pack(">3H", *key)))
            out.write(chunk(b"IDAT", zlib.compress(row)))
            out.write(chunk(b"IEND", b""))
        from image_inputs import _open
        keyed = _open({"path": path})
        for source, pattern in ((keyed, None), (square(), keyed)):
            with self.assertRaisesRegex(ValueError, "16-bit RGB"):
                hidden_picture.make(source, {"width": 600}, self.dir, pattern)


if __name__ == "__main__":
    unittest.main()
