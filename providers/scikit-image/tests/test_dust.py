"""A clean picture gets known dust and scratches, and has to come back."""
import json
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image, ImageDraw
from skimage import data

CAP = "image.restore.dust-scratches@1"
ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")


def scene():
    """Soft shading, a few solid shapes and a little grain, as a scanned print has."""
    y, x = np.mgrid[0:240, 0:320]
    rgb = np.dstack([0.25 + 0.4 * x / 320, 0.3 + 0.3 * y / 240, np.full(x.shape, 0.45)])
    rgb[60:160, 50:140] = (0.6, 0.35, 0.3)
    rgb[120:200, 200:290] = (0.2, 0.45, 0.6)
    rgb += np.random.default_rng(3).normal(0, 0.006, rgb.shape[:2])[..., None]
    return np.rint(np.clip(rgb, 0, 1) * 255).astype(np.uint8)


def dirty(colour):
    picture = Image.fromarray(scene())
    draw = ImageDraw.Draw(picture)
    for x, y in ((30, 30), (170, 40), (280, 60), (100, 210), (240, 220), (90, 100)):
        draw.ellipse((x, y, x + 3, y + 3), fill=colour)
    draw.line((150, 20, 185, 200), fill=colour, width=2)
    added = np.any(np.asarray(picture) != scene(), axis=2)
    return picture, added


class DustTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = tmp.name

    def invoke(self, cap, settings, path):
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": cap, "settings": settings, "inputs": {"image": {"path": path, "format": "png"}},
            "output_dir": tempfile.mkdtemp(dir=self.tmp)}}
        out = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=json.dumps(request) + "\n",
                             capture_output=True, text=True, encoding="utf-8").stdout
        return json.loads(out.splitlines()[0])

    def save(self, picture, name="scan.png", **options):
        path = os.path.join(self.tmp, name)
        picture.save(path, **options)
        return path

    def cleaned(self, path, **settings):
        reply = self.invoke(CAP, settings, path)
        self.assertIn("result", reply, reply)
        outputs = reply["result"]["outputs"]
        return outputs, np.asarray(Image.open(outputs["image"]["path"])), np.asarray(Image.open(outputs["mask"]["path"])) > 0

    def test_light_and_dark_defects_are_removed(self):
        for colour in ((250, 250, 250), (10, 10, 10)):
            picture, added = dirty(colour)
            outputs, result, marks = self.cleaned(self.save(picture))
            clean = scene().astype(float)
            self.assertGreater((marks & added).sum() / added.sum(), 0.97)
            before = np.abs(np.asarray(picture).astype(float) - clean)[added].mean()
            after = np.abs(result.astype(float) - clean)[added].mean()
            self.assertLess(after, before / 10)
            self.assertGreaterEqual(outputs["image"]["props"]["defects"], 6)

    def test_only_the_marked_pixels_change(self):
        picture, _ = dirty((250, 250, 250))
        _, result, marks = self.cleaned(self.save(picture))
        np.testing.assert_array_equal(result[~marks], np.asarray(picture)[~marks])
        self.assertLess(marks.mean(), 0.04)

    def test_a_clean_picture_is_left_alone(self):
        _, result, marks = self.cleaned(self.save(Image.fromarray(scene())))
        self.assertFalse(marks.any())
        np.testing.assert_array_equal(result, scene())

    def test_defects_chooses_light_or_dark(self):
        picture, _ = dirty((250, 250, 250))
        _, _, marks = self.cleaned(self.save(picture), defects="dark")
        self.assertFalse(marks.any())

    def test_a_scratch_across_the_whole_picture(self):
        picture = Image.fromarray(scene())
        ImageDraw.Draw(picture).line((0, 0, 319, 239), fill=(250, 250, 250), width=2)
        added = np.any(np.asarray(picture) != scene(), axis=2)
        _, result, _ = self.cleaned(self.save(picture))
        self.assertLess(np.abs(result.astype(float) - scene())[added].mean(), 20)

    def test_a_wide_straight_mark_needs_a_size_of_half_its_length(self):
        for length, size in ((30, 15), (48, 25)):
            picture = np.full((128, 128, 3), 128, np.uint8)
            picture[40:40 + length, 60:66] = 0
            path = self.save(Image.fromarray(picture), f"wide{length}.png")
            self.assertFalse(self.cleaned(path)[2].any())
            self.assertTrue(self.cleaned(path, size=size)[2][40:40 + length, 60:66].all())

    def test_a_large_picture_has_no_seams(self):
        wide = np.tile(scene(), (4, 4, 1))
        for x in range(500, 530):
            wide[510:514, x] = 250
        _, result, marks = self.cleaned(self.save(Image.fromarray(wide)))
        self.assertTrue(marks[511:513, 500:530].all())
        self.assertLess(int(result[511:513, 500:530].max()), 230)

    def test_gray_and_transparency_keep_their_meaning(self):
        picture, _ = dirty((250, 250, 250))
        cut = picture.convert("RGBA")
        alpha = np.full((240, 320), 255, np.uint8)
        alpha[:, :20] = 0
        cut.putalpha(Image.fromarray(alpha))
        _, result, marks = self.cleaned(self.save(cut))
        np.testing.assert_array_equal(result[..., 3], alpha)
        np.testing.assert_array_equal(result[~marks], np.asarray(cut)[~marks])
        _, result, marks = self.cleaned(self.save(picture.convert("L")))
        self.assertTrue(marks.any())

    def test_sideways_rgb16_scan_turns_the_picture_and_mask(self):
        import tifffile

        path = os.path.join(self.tmp, "scan.tif")
        pixels = np.full((40, 60, 3), 160 * 257, dtype=np.uint16)
        pixels[6:8, 10:12] = 0
        pixels[:, -15:, 0] = 220 * 257
        tifffile.imwrite(path, pixels, photometric="rgb")
        _, image, marks = self.cleaned(path)
        self.assertTrue(marks.any())
        tifffile.imwrite(path, pixels, photometric="rgb", extratags=[(274, "H", 1, 6, False)])
        _, rotated, rotated_marks = self.cleaned(path)
        np.testing.assert_array_equal(rotated, np.rot90(image, 3))
        np.testing.assert_array_equal(rotated_marks, np.rot90(marks, 3))

    def test_sideways_photo_is_turned_and_keeps_its_print_size(self):
        picture, _ = dirty((250, 250, 250))
        exif = Image.Exif()
        exif[274] = 6
        _, result, _ = self.cleaned(self.save(picture, "turned.jpg", exif=exif, dpi=(300, 300), quality=95))
        self.assertEqual(result.shape[:2], (320, 240))

    def test_the_eyes_of_a_portrait_stay(self):
        photo = Image.fromarray(data.astronaut())
        for size in (512, 256):
            picture = photo.resize((size, size), Image.LANCZOS)
            _, _, marks = self.cleaned(self.save(picture, f"face{size}.png"))
            eyes = marks[85 * size // 512:120 * size // 512, 175 * size // 512:285 * size // 512]
            self.assertFalse(eyes.any())

    def test_grain_all_over_is_not_dust(self):
        noise = np.random.default_rng(1).integers(0, 256, (200, 200), np.uint8)
        _, result, marks = self.cleaned(self.save(Image.fromarray(noise)), sensitivity=1, size=3)
        self.assertLess(marks.mean(), 0.01)
        np.testing.assert_array_equal(result[~marks], noise[~marks])

    def test_a_phone_photo_with_a_second_picture(self):
        picture, _ = dirty((250, 250, 250))
        small = picture.resize((80, 60))
        path = self.save(picture, "phone.jpg", format="MPO", save_all=True, append_images=[small], quality=95)
        _, result, marks = self.cleaned(path)
        self.assertEqual(result.shape[:2], (240, 320))
        self.assertTrue(marks.any())

    def test_refusals(self):
        frames = [Image.fromarray(scene()), Image.fromarray(255 - scene())]
        animated = os.path.join(self.tmp, "two.gif")
        frames[0].save(animated, save_all=True, append_images=frames[1:])
        for path, settings in ((animated, {}), (self.save(Image.new("RGB", (20, 20)), "tiny.png"), {"size": 25})):
            reply = self.invoke(CAP, settings, path)
            self.assertIn("error", reply, reply)
