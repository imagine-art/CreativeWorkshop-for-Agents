"""The mirror-drawing utility, run inside the scikit-image environment."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
import unittest.mock

import numpy as np
from PIL import Image

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, SRC)
import mirror_drawing as mirror  # noqa: E402

COLORS = np.array([[(1, 0, 0), (0, 0.6, 0)], [(0, 0, 1), (1, 0.8, 0)]], np.float32)


def quarters(size=200):
    """Red, green, blue and yellow quarters: any turn or flip shows."""
    return COLORS.repeat(size // 2, 0).repeat(size // 2, 1)


class MirrorDrawing(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name

    def ask(self, image, **settings):
        path = os.path.join(self.dir, "in.png")
        image.save(path)
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "image.convert.mirror-drawing@1", "inputs": {"image": {"path": path}},
            "settings": settings, "output_dir": self.dir}}
        reply = json.loads(subprocess.run([sys.executable, "-I", os.path.join(SRC, "adapter.py")], input=json.dumps(request) + "\n",
                                          capture_output=True, text=True, check=True).stdout)
        return reply["result"]["outputs"] if "result" in reply else reply["error"]["message"]

    def test_the_light_follows_the_law_of_reflection(self):
        scene = mirror.Scene(70, 400, 300)
        right, up = np.meshgrid(np.linspace(-0.05, 0.05, 7), np.linspace(-0.02, 0.06, 5))
        x, y, z = scene.reflect(right, up)
        angle, _, _ = scene.touch(right, up)
        touch = np.stack([35 * np.sin(angle), -35 * np.cos(angle), z], -1)
        normal = np.stack([np.sin(angle), -np.cos(angle), np.zeros_like(angle)], -1)
        to_eye = np.array([0, -400, 300]) - touch
        to_paper = np.stack([x, y, np.zeros_like(x)], -1) - touch
        to_eye /= np.linalg.norm(to_eye, axis=-1, keepdims=True)
        to_paper /= np.linalg.norm(to_paper, axis=-1, keepdims=True)
        middle = to_eye + to_paper                     # halfway between both rays stands the normal of the mirror
        middle /= np.linalg.norm(middle, axis=-1, keepdims=True)
        np.testing.assert_allclose(middle, normal, atol=1e-9)

    def test_drawing_and_looking_undo_each_other(self):
        scene = mirror.Scene(60, 500, 350)
        right, up = np.meshgrid(np.linspace(-0.035, 0.035, 9), np.linspace(-0.01, 0.05, 9))
        x, y, _ = scene.reflect(right, up)
        again = scene.behind(x, y)
        np.testing.assert_allclose(again[0], right, atol=1e-6)
        np.testing.assert_allclose(again[1], up, atol=1e-6)

    @unittest.mock.patch.object(mirror, "DPI", 100)
    def test_the_mirror_shows_the_picture_the_right_way_round(self):
        for diameter, page in ((70, (210, 297)), (25, (210, 297)), (120, (297, 420))):
            scene = mirror.Scene(diameter, 400, 400)
            half, foot, page, spot, tall = mirror.place(scene, (200, 200), page)
            sheet = mirror.bend(quarters(), scene, half, foot, page, spot)
            for row in (0, 1):
                for column in (0, 1):
                    right, up = np.array((column - 0.5) * half), np.array(foot + 2 * half * (0.75 - row * 0.5))
                    x, y, z = scene.reflect(right, up)
                    self.assertTrue(0 < z < tall)
                    pixel = sheet[int((spot[1] - y) / page[1] * sheet.shape[0]), int((x + spot[0]) / page[0] * sheet.shape[1])]
                    np.testing.assert_allclose(pixel, COLORS[row, column], atol=0.01)

    @unittest.mock.patch.object(mirror, "DPI", 100)
    def test_everything_stays_on_the_page(self):
        for name in ("a4", "letter"):
            scene = mirror.Scene(80, 400, 300)
            half, foot, page, spot, _ = mirror.place(scene, (400, 200), mirror.PAPERS[name])
            sheet = mirror.bend(np.zeros((400, 200, 3), np.float32), scene, half, foot, page, spot)
            rows, columns = np.where(sheet[..., 0] < 0.5)
            edge = (mirror.MARGIN - 0.5) / 25.4 * mirror.DPI
            self.assertGreater(min(rows.min(), columns.min()), edge)
            self.assertLess(rows.max(), sheet.shape[0] - edge)
            self.assertLess(columns.max(), sheet.shape[1] - edge)

    def test_files_have_the_real_size_and_repeat(self):
        image = Image.fromarray((quarters() * 255).astype(np.uint8))
        out = self.ask(image, mirror_diameter=60)
        with open(out["document"]["path"], "rb") as f:
            first = f.read()
        box = first.split(b"/MediaBox [")[1].split(b"]")[0].split()
        self.assertEqual([round(float(n) / 72 * 25.4) for n in box], [0, 0, *map(round, out["document"]["props"]["page_mm"])])
        with Image.open(out["preview"]["path"]) as preview:
            self.assertEqual(preview.size, (out["preview"]["props"]["width"], out["preview"]["props"]["height"]))
        self.ask(image, mirror_diameter=60)
        with open(out["document"]["path"], "rb") as f:
            self.assertEqual(f.read(), first)

    @unittest.mock.patch.object(mirror, "DPI", 100)
    def test_a_see_through_picture_gets_its_background(self):
        clear = np.zeros((50, 50))
        with unittest.mock.patch.object(mirror, "bend", wraps=mirror.bend) as bend:
            mirror.make(np.zeros((50, 50, 3)), clear, {"background": "#ff0000"}, self.dir)
        np.testing.assert_allclose(bend.call_args[0][0][0, 0], (1, 0, 0))

    def test_settings_that_cannot_work(self):
        image = Image.new("RGB", (100, 100))
        self.assertIn("does not fit", self.ask(image, mirror_diameter=200, eye_height=100))
        self.assertIn("hex colour", self.ask(image, background="red"))


if __name__ == "__main__":
    unittest.main()
