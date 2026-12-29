"""The dot-to-dot page: run by test_adapter.py inside the tool's own environment."""
import io
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
import zipfile

from PIL import Image, ImageChops, ImageDraw

ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")


def invoke(image, **settings):
    """The ZIP's files by name, or the error."""
    with tempfile.TemporaryDirectory() as work:
        path = os.path.join(work, "in.png")
        image.save(path)
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "image.convert.connect-the-dots@1", "inputs": {"image": {"path": path}},
            "settings": settings, "output_dir": work}}
        reply = json.loads(subprocess.run([sys.executable, "-I", ADAPTER], input=json.dumps(request) + "\n",
                                          capture_output=True, text=True, check=True).stdout)
        if "error" in reply:
            return reply["error"]["data"]
        with zipfile.ZipFile(reply["result"]["outputs"]["archive"]["path"]) as archive:
            return {name: archive.read(name) for name in archive.namelist()}


def drawing(*boxes, shape="rectangle", background="white", ink="black", size=(600, 400)):
    image = Image.new("RGB", size, background)
    draw = ImageDraw.Draw(image)
    for box in boxes:
        getattr(draw, shape)(box, fill=ink)
    return image


def dots_of(files):
    return json.loads(files["dots.json"])["dots"]


def closest(dots):
    points = [(d["x_mm"], d["y_mm"]) for d in dots]
    return min(math.dist(a, b) for i, a in enumerate(points) for b in points[i + 1:])


class ConnectDotsTests(unittest.TestCase):
    def setUp(self):
        self.square = drawing((150, 100, 449, 399 - 100))

    def test_archive_holds_the_page_the_answer_and_the_positions(self):
        files = invoke(self.square)
        self.assertEqual(sorted(files), ["answer.png", "dots.json", "puzzle.pdf", "puzzle.png"])
        self.assertTrue(files["puzzle.pdf"].startswith(b"%PDF"))
        with Image.open(io.BytesIO(files["puzzle.png"])) as page:
            self.assertEqual(page.size, (1654, 2339))              # A4 at 200 dpi
            self.assertAlmostEqual(page.info["dpi"][0], 200, places=1)

    def test_letter_paper(self):
        with Image.open(io.BytesIO(invoke(self.square, paper="letter")["puzzle.png"])) as page:
            self.assertEqual(page.size, (1700, 2200))

    def test_dots_are_numbered_in_order_and_keep_the_corners(self):
        dots = dots_of(invoke(self.square, dots=20))
        self.assertEqual([d["number"] for d in dots], list(range(1, 21)))
        xs, ys = [d["x_mm"] for d in dots], [d["y_mm"] for d in dots]
        for corner in ((min(xs), min(ys)), (max(xs), min(ys)), (max(xs), max(ys)), (min(xs), max(ys))):
            self.assertLess(min(math.dist(corner, (d["x_mm"], d["y_mm"])) for d in dots), 2)
        self.assertAlmostEqual((max(xs) - min(xs)) / (max(ys) - min(ys)), 1.5, delta=0.05)

    def test_dots_stay_apart_and_inside_the_page(self):
        dots = dots_of(invoke(drawing((100, 50, 500, 350), shape="ellipse"), dots=200))
        points = [(d["x_mm"], d["y_mm"]) for d in dots]
        self.assertTrue(all(5 < x < 205 and 5 < y < 292 for x, y in points))
        self.assertGreater(min(math.dist(a, b) for i, a in enumerate(points) for b in points[i + 1:]), 3.9)

    def test_the_answer_shows_lines_that_the_puzzle_does_not(self):
        files = invoke(self.square)
        pages = [Image.open(io.BytesIO(files[name])).convert("L") for name in ("puzzle.png", "answer.png")]
        difference = ImageChops.difference(*pages)
        self.assertGreater(sum(difference.histogram()[100:]), 3000)

    def test_several_shapes_share_the_numbering(self):
        dots = dots_of(invoke(drawing((40, 100, 240, 300), (360, 150, 460, 250)), shapes=2, dots=30))
        self.assertEqual({d["shape"] for d in dots}, {1, 2})
        self.assertEqual([d["number"] for d in dots], list(range(1, len(dots) + 1)))
        self.assertGreater(sum(d["shape"] == 1 for d in dots), sum(d["shape"] == 2 for d in dots))

    def test_light_on_dark_and_transparent_pictures_give_the_same_shape(self):
        expected = dots_of(invoke(self.square))
        light = drawing((150, 100, 449, 299), background="black", ink="white")
        clear = Image.new("RGBA", (600, 400), (0, 0, 0, 0))
        ImageDraw.Draw(clear).rectangle((150, 100, 449, 299), fill=(0, 0, 0, 255))
        for image in (light, clear):
            self.assertEqual(dots_of(invoke(image)), expected)

    def test_a_line_drawing_is_traced_around_its_outside(self):
        image = Image.new("RGB", (600, 400), "white")
        ImageDraw.Draw(image).ellipse((150, 50, 450, 350), outline="black", width=5)
        dots = dots_of(invoke(image))
        self.assertEqual({d["shape"] for d in dots}, {1})

    def test_dots_stay_apart_across_thin_parts_points_and_neighbouring_shapes(self):
        bar = drawing((50, 196, 550, 203))
        star = Image.new("RGB", (600, 600), "white")
        ImageDraw.Draw(star).polygon([
            (300 + (280 if i % 2 == 0 else 60) * math.sin(i * math.pi / 12),
             300 - (280 if i % 2 == 0 else 60) * math.cos(i * math.pi / 12)) for i in range(24)], fill="black")
        near = drawing((50, 100, 290, 300), (299, 100, 540, 300))
        for image, settings in ((bar, {"dots": 100}), (star, {"dots": 200}), (near, {"shapes": 2, "dots": 200})):
            self.assertGreater(closest(dots_of(invoke(image, **settings))), 3.9)

    def test_16_bit_pictures_are_read(self):
        image = Image.new("I;16", (600, 400), 60000)
        ImageDraw.Draw(image).rectangle((150, 100, 449, 299), fill=2000)
        self.assertEqual(len(dots_of(invoke(image))), len(dots_of(invoke(self.square))))

    def test_a_single_clear_pixel_does_not_turn_the_page_into_the_shape(self):
        image = drawing((150, 50, 450, 350), shape="ellipse").convert("RGBA")
        image.putpixel((0, 0), (0, 0, 0, 0))
        self.assertEqual(dots_of(invoke(image)), dots_of(invoke(drawing((150, 50, 450, 350), shape="ellipse"))))

    def test_a_faint_shape_on_a_clear_background_is_traced(self):
        image = Image.new("RGBA", (600, 400), (0, 0, 0, 0))
        ImageDraw.Draw(image).rectangle((150, 100, 449, 299), fill=(0, 0, 0, 100))
        self.assertEqual(dots_of(invoke(image)), dots_of(invoke(self.square)))

    def test_noise_and_shading_alone_are_not_a_shape(self):
        noisy = Image.effect_noise((600, 400), 20)
        shaded = Image.linear_gradient("L").point(lambda v: 150 + v * 105 // 255).resize((600, 400))
        for image in (noisy, shaded):
            self.assertEqual(invoke(image)["code"], "input.unsuitable")

    def test_a_shape_that_differs_only_in_colour_is_found(self):
        image = drawing((150, 100, 449, 299), background=(0, 128, 0), ink=(220, 30, 30))
        self.assertEqual(dots_of(invoke(image)), dots_of(invoke(self.square)))

    def test_shapes_a_few_pixels_apart_stay_separate(self):
        image = drawing((50, 100, 298, 300), (302, 100, 540, 300))
        self.assertEqual({d["shape"] for d in dots_of(invoke(image, shapes=2))}, {1, 2})

    def test_the_print_file_keeps_sharp_edges(self):
        self.assertNotIn(b"DCTDecode", invoke(self.square)["puzzle.pdf"])

    def test_a_blank_picture_is_refused(self):
        self.assertEqual(invoke(Image.new("RGB", (200, 200), "white"))["code"], "input.unsuitable")


if __name__ == "__main__":
    unittest.main()
