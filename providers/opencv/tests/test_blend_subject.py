"""A drawn person with known colors and edges is placed on plain scenes, so every pixel can be worked out by hand."""
import json
import os
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.join(ROOT, "providers", "opencv", "src"))
import adapter  # noqa: E402
import blend_subject  # noqa: E402
import surface  # noqa: E402
from lens_look import LIGHT  # noqa: E402

WIDTH, HEIGHT, COUNT, FPS = 160, 120, 12, 12
PLAIN = {"match_color": 0, "light_wrap": 0, "shadow": 0, "match_grain": 0}
COAT, SKIN = (150, 90, 60), (140, 175, 225)
LOSSLESS = ["-c:v", "qtrle", "-pix_fmt", "argb"]
VP9 = ["-c:v", "libvpx-vp9", "-crf", "12", "-b:v", "0", "-auto-alt-ref", "0", "-pix_fmt", "yuva420p"]


def write(path, frames, codec, sound=False):
    height, width, layers = frames[0].shape
    args = [surface.ffmpeg(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgra" if layers == 4 else "bgr24",
            "-s", f"{width}x{height}", "-r", str(FPS), "-i", "-"]
    if sound:
        args += ["-f", "lavfi", "-i", f"sine=frequency=300:duration={len(frames) / FPS}", "-c:a", "libopus"]
    subprocess.run([*args, *codec, path], input=b"".join(frame.tobytes() for frame in frames), check=True)
    return path


def person(x=80, feet=110, soft=1.0):
    """A head and a body with soft edges. The color under the clear part is a loud green that must never show."""
    shape, color = np.zeros((HEIGHT, WIDTH), np.float32), np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    color[:] = COAT
    color[:48] = SKIN
    cv2.ellipse(shape, (x, feet - 34), (16, 34), 0, 0, 360, 1, -1, cv2.LINE_AA)
    cv2.circle(shape, (x, feet - 78), 13, 1, -1, cv2.LINE_AA)
    shape = cv2.GaussianBlur(shape, (0, 0), soft)
    alpha = np.rint(shape * 255).astype(np.uint8)
    color[alpha == 0] = (0, 255, 0)
    return np.dstack([color, alpha])


def plain(color, size=(WIDTH, HEIGHT), noise=0.0, count=COUNT):
    rng = np.random.default_rng(3)
    picture = np.full((size[1], size[0], 3), color, np.float32)
    return [np.clip(np.rint(picture + rng.normal(0, noise, (*size[::-1], 1))), 0, 255).astype(np.uint8) for _ in range(count)]


class BlendSubject(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = folder.name
        self.exact = []
        keep = blend_subject.encode

        def watch(clip, path, pictures, count, tmp, out_dir):
            """Keep the pictures from before they are compressed."""
            def through():
                for picture in pictures:
                    self.exact.append(picture)
                    yield picture
            return keep(clip, path, through(), count, tmp, out_dir)
        blend_subject.encode = watch
        self.addCleanup(setattr, blend_subject, "encode", keep)

    def at(self, name):
        return os.path.join(self.dir, name)

    def cutout(self, frames=None, name="person.mov", codec=LOSSLESS, **more):
        return write(self.at(name), frames or [person() for _ in range(COUNT)], codec, **more)

    def scene(self, color, name="scene.png"):
        cv2.imwrite(self.at(name), np.full((HEIGHT, WIDTH, 3), color, np.uint8))
        return self.at(name)

    def blend(self, cutout, background, **settings):
        self.exact.clear()
        return blend_subject.blend(cutout, background, settings, self.dir)

    def test_zero_strengths_equal_a_plain_composite_in_light(self):
        self.blend(self.cutout(), self.scene((40, 60, 200)), **PLAIN)
        source = person()
        cover = source[..., 3:] / 255
        light = LIGHT[source[..., :3]] * cover + LIGHT[np.uint8((40, 60, 200))] * (1 - cover)
        wanted = 255 * np.where(light <= .0031308, light * 12.92, 1.055 * light ** (1 / 2.4) - .055)
        self.assertLessEqual(np.abs(self.exact[0] - wanted).max(), 1)

    def test_edges_have_no_dark_or_bright_line(self):
        for color in ((20, 20, 20), (128, 128, 128), (235, 235, 235)):
            self.blend(self.cutout(), self.scene(color), **PLAIN, scale=.8, ground=.9)
            picture = self.exact[0].astype(int)
            low, high = np.minimum(np.minimum(COAT, SKIN), color), np.maximum(np.maximum(COAT, SKIN), color)
            self.assertTrue((picture >= low - 2).all() and (picture <= high + 2).all(), color)

    def test_color_moves_towards_the_scene_within_limits(self):
        scene, far = self.scene((40, 90, 170)), []
        for amount in (0, .5, 1):
            self.blend(self.cutout(), scene, **{**PLAIN, "match_color": amount})
            inside = person()[..., 3] == 255
            far.append(np.linalg.norm(LIGHT[self.exact[0][inside]].mean(0) - LIGHT[np.uint8((40, 90, 170))]))
        self.assertGreater(far[0], far[1])
        self.assertGreater(far[1], far[2])
        self.blend(self.cutout(), self.scene((90, 10, 10)), **{**PLAIN, "match_color": 1})
        face = self.exact[0][32, 80].astype(int)
        self.assertGreater(face[2], face[1])
        self.assertGreater(face[1], face[0])                    # skin is still skin in deep blue light
        self.assertGreater(face.max(), 120)

    def test_light_of_the_scene_reaches_only_the_edge(self):
        scene = self.scene((240, 240, 240))
        self.blend(self.cutout(), scene, **PLAIN)
        before = self.exact[0].astype(int)
        self.blend(self.cutout(), scene, **{**PLAIN, "light_wrap": 1})
        change = (self.exact[0].astype(int) - before).sum(2)
        self.assertGreater(change[76, 65:68].max(), 30)
        self.assertEqual(change[76, 80], 0)
        self.assertEqual(np.abs(change[person()[..., 3] == 0]).max(), 0)

    def test_shadow_falls_away_from_the_light(self):
        scene, sums = self.scene((150, 150, 150)), {}
        for side in ("left", "right", "above", "behind"):
            self.blend(self.cutout(), scene, **{**PLAIN, "shadow": 1}, light_from=side, scale=.7, ground=.8)
            dark = 150 - self.exact[0][..., 0].astype(int)
            dark[person_area(self.exact[0])] = 0
            sums[side] = dark
        self.assertGreater(sums["left"][:, 100:].sum(), 5 * sums["left"][:, :60].sum() + 100)
        self.assertGreater(sums["right"][:, :60].sum(), 5 * sums["right"][:, 100:].sum() + 100)
        self.assertGreater(sums["behind"][98:].sum(), sums["above"][98:].sum())
        self.assertGreater(sums["above"][92:98, 60:100].max(), 30)
        self.assertEqual(sums["above"][:60].max(), 0)

    def test_floor_is_darkest_where_the_feet_touch_it(self):
        self.blend(self.cutout(), self.scene((150, 150, 150)), **{**PLAIN, "shadow": 1, "shadow_softness": 1}, scale=.7, ground=.8)
        ground = round(.8 * HEIGHT)
        dark = 150 - self.exact[0][..., 0].astype(int)
        below = dark[ground - 1:, 60:100].max(1)
        self.assertGreater(below[0], 45)
        self.assertLess(below[4], below[0] / 4)

    def test_feet_stand_on_the_ground_line(self):
        self.blend(self.cutout(), self.scene((250, 250, 250)), **PLAIN, scale=.5, ground=.75, position=.25)
        rows, columns = np.nonzero(self.exact[0][..., 2] < 240)
        self.assertAlmostEqual(rows.max(), .75 * HEIGHT, delta=2)
        self.assertAlmostEqual((columns.min() + columns.max()) / 2, .25 * WIDTH, delta=2)

    def test_grain_is_matched_on_the_subject_only_and_repeats(self):
        background = write(self.at("grain.mkv"), plain((90, 110, 130), noise=6), ["-c:v", "ffv1"])
        cutout = self.cutout()
        self.blend(cutout, background, **{**PLAIN, "match_grain": 1})
        first = [picture.copy() for picture in self.exact]
        self.assertAlmostEqual(first[0][60:90, 74:86, 0].std(), 6, delta=2)
        self.assertGreater(np.abs(first[0].astype(int) - first[1])[60:90, 74:86].max(), 3)
        self.blend(cutout, background, **{**PLAIN, "match_grain": 1})
        self.assertTrue(all(np.array_equal(a, b) for a, b in zip(first, self.exact)))

    def test_webm_from_the_background_tools_keeps_length_and_sound(self):
        cutout = self.cutout([person(70 + i) for i in range(COUNT)], "person.webm", VP9, sound=True)
        background = write(self.at("scene.mp4"), plain((60, 120, 60), (320, 180)), ["-c:v", "libx264", "-pix_fmt", "yuv420p"])
        made = self.blend(cutout, background)
        self.assertEqual((made["props"]["width"], made["props"]["height"]), (320, 180))
        self.assertTrue(made["props"]["has_audio"])
        self.assertAlmostEqual(made["props"]["duration"], COUNT / FPS, delta=.02)
        self.assertEqual(len(self.exact), COUNT)
        self.assertLess(np.abs(self.exact[0][20, 20].astype(int) - (60, 120, 60)).max(), 6)     # no green or black box

    def test_short_background_needs_loop(self):
        scene = write(self.at("short.mkv"), plain((90, 110, 130), count=4), ["-c:v", "ffv1"])
        with self.assertRaises(blend_subject.Unsuitable):
            self.blend(self.cutout(), scene)
        self.blend(self.cutout(), scene, loop=True)
        self.assertEqual(len(self.exact), COUNT)

    def test_refusals_say_what_to_do(self):
        solid = write(self.at("solid.mkv"), plain((90, 110, 130)), ["-c:v", "ffv1"])
        full = self.cutout([np.dstack([f, np.full(f.shape[:2], 255, np.uint8)]) for f in plain((90, 110, 130))], "full.mov")
        empty = self.cutout([np.zeros((HEIGHT, WIDTH, 4), np.uint8)] * COUNT, "empty.mov")
        scene, good = self.scene((90, 110, 130)), self.cutout()
        for cutout, settings, word in ((solid, {}, "transparent"), (full, {}, "transparent"), (empty, {}, "solid"),
                                       (good, {"scale": .05}, "small"), (good, {"ground": 1.5, "scale": .3}, "outside")):
            with self.assertRaises(adapter.ProviderError) as caught:
                adapter.invoke({"capability": "video.composite.blend-subject@1", "output_dir": self.dir, "settings": settings,
                                "inputs": {"video": {"path": cutout}, "background": {"path": scene}}})
            self.assertIn(word, json.dumps([str(caught.exception), vars(caught.exception)], default=str))


def person_area(picture):
    """Where the drawn person covers the picture, found by color, with the soft edge."""
    spread = picture.max(2).astype(int) - picture.min(2)
    return cv2.dilate((spread > 4).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0


if __name__ == "__main__":
    unittest.main()
