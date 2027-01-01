"""Provider tests for moving backgrounds, run inside the tool's own environment.

    .cw/envs/fastnoiselite/bin/python -I providers/fastnoiselite/tests/test_adapter.py
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest

import imageio_ffmpeg
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ADAPTER = os.path.join(os.path.dirname(HERE), "src", "adapter.py")
sys.path.insert(0, os.path.dirname(ADAPTER))
import film  # noqa: E402
import paint  # noqa: E402
from scenes import SCENES  # noqa: E402
from stop import Stop  # noqa: E402

COLOURS = ["#0b1026", "#5b2a86", "#f26b8a", "#ffc271"]
SMALL = {"width": 192, "height": 108, "seconds": 4, "fps": 10}


class Files(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name

    def palette(self, data):
        path = os.path.join(self.folder, "colours.palette")
        with open(path, "w", encoding="utf-8") as f:
            f.write(data if isinstance(data, str) else json.dumps(data))
        return path

    def film(self, colours=COLOURS, **settings):
        return film.Film(self.palette({"colors": colours}), {**SMALL, **settings})

    def stops(self, code, call, *args, **kwargs):
        with self.assertRaises(Stop) as caught:
            call(*args, **kwargs)
        self.assertEqual(caught.exception.code, code)
        return str(caught.exception)


def change(one, two):
    return float(np.abs(one.astype(float) - two.astype(float)).mean())


class Pictures(Files):
    def test_the_end_meets_the_start(self):
        for style in SCENES:
            for movement in (0, 0.5, 1):
                scene = self.film(style=style, movement=movement).scene
                np.testing.assert_allclose(scene.picture(1.0), scene.picture(0.0), atol=2e-3, err_msg=style)
                steps = [change(scene.picture(n / 200), scene.picture((n + 1) / 200)) for n in (0, 50, 100, 150, 198, 199)]
                self.assertLess(steps[-1], 1.8 * max(steps[:-1]), style)        # no jump at the seam
                self.assertLess(abs(steps[-1] - steps[0]), 0.35 * max(steps), style)    # and no sudden change of speed

    def test_it_moves(self):
        for style in SCENES:
            scene = self.film(style=style).scene
            self.assertGreater(change(scene.picture(0.0), scene.picture(0.5)) * 255, 1, style)

    def test_more_movement_moves_more(self):
        for style in ("flow", "contours", "network"):
            calm, wild = (self.film(style=style, movement=movement).scene for movement in (0, 1))
            self.assertGreater(change(wild.picture(0.0), wild.picture(0.02)), 1.3 * change(calm.picture(0.0), calm.picture(0.02)), style)

    def test_seeds(self):
        for style in SCENES:
            one, same, other = (self.film(style=style, seed=seed).frame(3) for seed in (1, 1, 2))
            np.testing.assert_array_equal(one, same)
            self.assertGreater(change(one, other), 1, style)

    def test_colours_come_from_the_palette(self):
        wanted = paint.read(self.palette({"colors": COLOURS})) * 255
        for style in SCENES:
            scene = self.film(style=style).scene
            near = np.min([np.abs(scene.picture(time)[:, :, None] * 255 - wanted).max(-1).min((0, 1)) for time in (0, 0.2, 0.4, 0.6, 0.8)], 0)
            for n in range(4) if style in ("flow", "waves") else [0]:
                self.assertLess(near[n], 25 if style == "flow" else 3, (style, n))
        image = self.film(style="network", width=480, height=270).scene.picture(0.2) * 255
        self.assertLess(np.abs(image - wanted[2]).max(-1).min(), 30)

    def test_one_colour_and_many(self):
        for style in SCENES:
            for colours in (["#ffffff"], ["#000000"], ["#204060"], COLOURS * 3):
                scene = self.film(colours, style=style).scene
                image = scene.picture(0.3)
                self.assertTrue(np.isfinite(image).all(), style)
                self.assertGreater(change(scene.picture(0.0) * 255, scene.picture(0.45) * 255), 0.5, (style, colours))
                if style in ("lights", "network", "contours") and colours == ["#000000"]:
                    self.assertGreater(image.max(), 0.1, style)

    def test_shapes_of_the_picture(self):
        for style in SCENES:
            for size in ((108, 192), (400, 64), (65, 65)):
                self.assertEqual(self.film(style=style, width=size[0], height=size[1]).frame(1).shape, (size[1] // 2 * 2, size[0] // 2 * 2, 3))

    def test_round_things_stay_round(self):
        wide, tall = (self.film(style="contours", width=w, height=h, movement=0).scene for w, h in ((300, 150), (150, 300)))
        np.testing.assert_allclose(wide.places(60)[0][0][1] - wide.places(60)[0][0][0], tall.places(60)[1][1][0] - tall.places(60)[1][0][0], rtol=1e-3)

    def test_lines_do_not_bend_at_the_edge(self):
        for style in ("flow", "contours"):
            scene = self.film(style=style).scene
            x, _ = scene.places(60)
            step = x[0, 1] - x[0, 0]
            self.assertAlmostEqual(float(x[0, 2]), float(step / 2), places=4)
            self.assertGreater(x[0, -1], scene.wide / scene.unit)

    def test_dim_and_grain(self):
        bright, dark = (self.film(style="waves", dim=dim, grain=0).frame(0).astype(float).mean() for dim in (0, 0.5))
        self.assertAlmostEqual(dark, bright / 2, delta=1)
        fine, rough = (self.film(["#808080"] * 2, style="flow", grain=grain).frame(0).astype(float).std() for grain in (0, 1))
        self.assertLess(fine, 0.6)
        self.assertGreater(rough, 2)

    def test_soft_blends_have_no_stripes(self):
        image = self.film(["#101018", "#14141e"], style="flow", width=640, height=360).frame(0)[:, :, 2].astype(int)
        runs = np.diff(np.flatnonzero(np.diff(image, axis=1).ravel()))
        self.assertLess(np.percentile(runs, 99), 40)

    def test_all_pictures_in_order(self):
        made = self.film(style="waves", seconds=2)
        self.assertEqual([picture == made.frame(n).tobytes() for n, picture in enumerate(made.frames())], [True] * 20)


class Palettes(Files):
    def read(self, data):
        return paint.read(self.palette(data))

    def test_forms(self):
        wanted = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
        np.testing.assert_allclose(self.read({"colors": ["#f00", {"hex": "00ff00"}, {"rgb": [0, 0, 255]}]}), wanted)
        np.testing.assert_allclose(self.read(["#FF0000", "#00ff00ff", [0, 0, 255]]), wanted)

    def test_mistakes(self):
        self.assertIn("colour 2", self.stops("palette.colour", self.read, {"colors": ["#fff", "blue"]}))
        for wrong in ([1, 2], {"rgb": [0, 0, 300]}, None, 5, {"name": "x"}):
            self.stops("palette.colour", self.read, {"colors": [wrong]})
        self.stops("palette.unreadable", self.read, "GIMP Palette\n255 0 0\n")
        self.stops("palette.empty", self.read, {"colors": []})
        self.stops("palette.empty", self.read, '"red"')
        self.stops("palette.too-many", self.read, {"colors": ["#fff"] * 13})

    def test_mixing(self):
        colours = np.array([[1, 1, 0], [0, 0, 1], [0.2, 0.5, 0.7], [0, 0, 0], [1, 1, 1]])
        np.testing.assert_allclose(paint.from_lab(paint.to_lab(colours)), colours, atol=1e-3)
        ramp = paint.from_lab(paint.ramp(paint.to_lab(colours[:2])))
        np.testing.assert_allclose(ramp[[0, -1]], colours[:2], atol=1e-3)


class Videos(Files):
    def test_the_protocol_and_the_seam_in_the_video(self):
        params = {"capability": "video.generate.background@1", "inputs": {"palette": {"path": self.palette({"colors": COLOURS})}}, "settings": {**SMALL, "width": 193}, "output_dir": self.folder}
        asked = "".join(json.dumps({"jsonrpc": "2.0", "id": n, "method": method, "params": given}) + "\n" for n, (method, given) in enumerate((("describe", {}), ("invoke", params)), 1))
        done = subprocess.run([sys.executable, "-I", ADAPTER], input=asked, capture_output=True, text=True, encoding="utf-8", timeout=300)
        answers = {answer["id"]: answer for answer in map(json.loads, done.stdout.splitlines())}
        self.assertEqual(answers[1]["result"]["bindings"], ["video.generate.background@1"])
        out = answers[2]["result"]["outputs"]["video"]
        self.assertEqual({name: out["props"][name] for name in ("width", "height", "frames", "duration_s")}, {"width": 192, "height": 108, "frames": 40, "duration_s": 4.0})
        raw = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-i", out["path"], "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
        frames = np.frombuffer(raw, np.uint8).reshape(-1, 108, 192, 3)
        self.assertEqual(len(frames), 40)
        steps = [change(one, two) for one, two in zip(frames, frames[1:])]
        self.assertLess(change(frames[-1], frames[0]), 1.3 * max(steps))
        self.assertLess(change(frames[7], self.film().frame(7)), 4)      # the colours survive


if __name__ == "__main__":
    unittest.main()
