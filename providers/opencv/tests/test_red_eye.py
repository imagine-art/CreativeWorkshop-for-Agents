"""Tests for image.restore.red-eye. The faces are drawn here, so the place and the colour of every pupil are known."""
import json
import os
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE = os.path.join(os.path.dirname(HERE), "src")
FIXTURE = os.path.join(HERE, "..", "..", "..", "conformance", "fixtures", "image", "red-eyes.jpg")
sys.path.insert(0, SOURCE)
import adapter  # noqa: E402
import photos  # noqa: E402
import portrait  # noqa: E402
import red_eye  # noqa: E402

RED, DARK = (50, 35, 205), (28, 24, 26)
EYES = (165, 212), (275, 212)       # of a drawn face, in its own 440 by 480 pixels
PUPIL = 9


def face(pupils=(RED, RED), skin=(150, 178, 224), iris=(120, 105, 70), glint=True):
    """A drawn face, four times as large while drawing so that its edges are smooth."""
    n = 4
    picture = np.full((480 * n, 440 * n, 3), (92, 84, 74), np.uint8)

    def oval(middle, axes, colour, start=0, end=360, angle=0, thick=-1):
        cv2.ellipse(picture, (int(middle[0] * n), int(middle[1] * n)), (int(axes[0] * n), int(axes[1] * n)),
                    angle, start, end, colour, thick if thick < 0 else thick * n, cv2.LINE_AA)

    shade = tuple(int(c * 0.82) for c in skin)
    oval((220, 205), (138, 165), (38, 52, 74))
    oval((220, 470), (150, 90), (130, 96, 60))
    oval((220, 380), (48, 70), shade)
    oval((220, 235), (112, 150), skin)
    oval((220, 112), (112, 52), (38, 52, 74), 180, 360)
    for (x, y), pupil in zip(EYES, pupils):
        oval((x, y), (30, 19), shade)
        oval((x, y), (25, 14), (236, 236, 240))
        oval((x, y), (14, 14), iris)
        oval((x, y), (PUPIL, PUPIL), pupil)
        if glint:
            oval((x + 3, y - 3), (2, 2), (255, 255, 255))
        oval((x, y), (26, 15), (45, 50, 70), 180, 360, 0, 3)
        oval((x, y - 24), (32, 10), (42, 56, 80), 200, 340, 0, 6)
    oval((220, 262), (20, 12), shade, 0, 180)
    oval((220, 240), (9, 30), tuple(min(255, int(c * 1.05)) for c in skin))
    oval((220, 312), (38, 14), (98, 92, 186), 0, 180)
    oval((220, 312), (38, 5), (80, 70, 150))
    picture = cv2.resize(picture, (440, 480), interpolation=cv2.INTER_AREA)
    grain = np.random.default_rng(4).normal(0, 2, picture.shape)
    return np.clip(cv2.GaussianBlur(picture, (0, 0), 0.8) + grain, 0, 255).astype(np.uint8)


def spot(picture, middle, scale=1.0):
    """Mean B, G, R in the lower part of a pupil, away from its glint."""
    x, y = round((middle[0] - 2) * scale), round((middle[1] + 3) * scale)
    reach = max(1, round(2 * scale))
    return picture[y - reach:y + reach + 1, x - reach:x + reach + 1, :3].reshape(-1, 3).astype(float).mean(axis=0)


class RedEye(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.red = face()

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = folder.name

    def fix(self, picture, name="photo.png", **settings):
        """(answer, picture after) through the module."""
        path = os.path.join(self.dir, name)
        cv2.imwrite(path, picture)
        out = red_eye.correct(path, settings, self.dir, adapter._detector)
        return out, cv2.imread(out["path"], cv2.IMREAD_UNCHANGED)

    def ask(self, path, **settings):
        """The reply of the adapter itself."""
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "image.restore.red-eye@1", "inputs": {"image": {"path": path}},
            "settings": settings, "output_dir": self.dir}}
        reply = json.loads(subprocess.run([sys.executable, "-I", "-X", "utf8", os.path.join(SOURCE, "adapter.py")],
                                          input=json.dumps(request) + "\n", capture_output=True, text=True,
                                          encoding="utf-8", check=True).stdout)
        return reply["result"]["outputs"]["image"] if "result" in reply else reply["error"]["data"]

    def assertDark(self, colour):
        self.assertLess(max(colour), 70)
        self.assertLess(max(colour) - min(colour), 25)

    def test_the_drawn_face_is_seen_as_one(self):
        self.assertEqual(len(portrait._detect_faces(self.red, 0.6, adapter._detector)), 1)

    def test_red_pupils_turn_dark_and_nothing_else_changes(self):
        answer, after = self.fix(self.red)
        self.assertEqual(len(answer["props"]["eyes"]), 2)
        self.assertNotIn("warnings", answer["props"])
        for eye, seen in zip(EYES, answer["props"]["eyes"]):
            self.assertLess(np.hypot(seen["x"] - eye[0], seen["y"] - eye[1]), 2)
            self.assertGreater(spot(self.red, eye)[2], 150)
            self.assertDark(spot(after, eye))
        y, x = np.mgrid[:480, :440]
        away = np.min([np.hypot(x - ex, y - ey) for ex, ey in EYES], axis=0) > 1.6 * PUPIL
        np.testing.assert_array_equal(after[away], self.red[away])

    def test_glint_and_iris_stay(self):
        _, after = self.fix(self.red)
        for x, y in EYES:
            self.assertGreater(after[y - 3, x + 3].min(), self.red[y - 3, x + 3].min() - 35)
            ring = (slice(y - 1, y + 2), x - 12)
            self.assertLess(np.abs(after[ring].astype(int) - self.red[ring]).max(), 25)

    def test_dark_eyes_are_left_alone_and_said_so(self):
        for iris in ((120, 105, 70), (28, 52, 98), (70, 120, 90)):
            plain = face((DARK, DARK), iris=iris)
            answer, after = self.fix(plain)
            np.testing.assert_array_equal(after, plain)
            self.assertEqual(answer["props"]["eyes"], [])
            self.assertIn("unchanged", answer["props"]["warnings"][0])

    def test_one_red_eye_only(self):
        answer, after = self.fix(face((RED, DARK)))
        self.assertEqual(len(answer["props"]["eyes"]), 1)
        self.assertDark(spot(after, EYES[0]))

    def test_large_and_small_photos(self):
        for scale in (0.35, 4.0):
            how = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
            answer, after = self.fix(cv2.resize(self.red, None, fx=scale, fy=scale, interpolation=how))
            self.assertEqual(len(answer["props"]["eyes"]), 2, scale)
            for eye, seen in zip(EYES, answer["props"]["eyes"]):
                self.assertLess(np.hypot(seen["x"] / scale - eye[0], seen["y"] / scale - eye[1]), 3)
                self.assertLess(spot(after, eye, scale)[2], 90)

    def test_dark_and_light_skin(self):
        for skin in ((58, 78, 118), (205, 215, 245)):
            answer, _ = self.fix(face(skin=skin))
            self.assertEqual(len(answer["props"]["eyes"]), 2, skin)

    def test_a_group(self):
        both = np.hstack([self.red, face((DARK, DARK)), self.red])
        answer, after = self.fix(both)
        self.assertEqual(answer["props"]["faces"], 3)
        self.assertEqual(len(answer["props"]["eyes"]), 4)
        np.testing.assert_array_equal(after[:, 440:880], both[:, 440:880])

    def test_strength(self):
        _, none = self.fix(self.red, strength=0)
        np.testing.assert_array_equal(none, self.red)
        _, half = self.fix(self.red, strength=0.5)
        _, full = self.fix(self.red)
        self.assertGreater(spot(self.red, EYES[0])[2], spot(half, EYES[0])[2] + 20)
        self.assertGreater(spot(half, EYES[0])[2], spot(full, EYES[0])[2] + 20)
        middle = (spot(self.red, EYES[0])[2] + spot(full, EYES[0])[2]) / 2
        self.assertAlmostEqual(spot(half, EYES[0])[2], middle, delta=4)

    def test_eyes_by_hand(self):
        wall = np.full((300, 400, 3), (180, 190, 200), np.uint8)
        cv2.circle(wall, (120, 90), 12, RED, -1, cv2.LINE_AA)
        answer, after = self.fix(wall)
        np.testing.assert_array_equal(after, wall)
        self.assertIn("No face", answer["props"]["warnings"][0])
        for place in ("120,90", "0.3,0.3", " 124 , 86 ; "):
            answer, after = self.fix(wall, eyes=place)
            self.assertEqual(len(answer["props"]["eyes"]), 1, place)
            self.assertAlmostEqual(answer["props"]["eyes"][0]["radius"], 12, delta=2)
            self.assertDark(after[90, 120])
            self.assertDark(after[90, 111])
        self.assertEqual(self.fix(wall, eyes="0.225,0.4", size=0.05)[0]["props"]["eyes"], [])     # 90,120: across, then down
        cv2.circle(wall, (200, 285), 10, RED, -1, cv2.LINE_AA)
        self.assertEqual(len(self.fix(wall, eyes="0.5,1", size=0.1)[0]["props"]["eyes"]), 1)
        answer, _ = self.fix(wall, eyes="120,90;300,200")
        self.assertEqual(len(answer["props"]["eyes"]), 1)
        self.assertIn("300,200", answer["props"]["warnings"][0])

    def test_an_eyelid_over_the_pupil_keeps_its_colour(self):
        for skin in ((160, 183, 210), (120, 160, 215), (58, 78, 118)):
            for pupil in (RED, (112, 104, 245)):
                wall = np.full((300, 400, 3), skin, np.uint8)
                cv2.circle(wall, (120, 90), 12, pupil, -1, cv2.LINE_AA)
                wall[:84] = skin
                answer, after = self.fix(wall, eyes="120,92")
                self.assertEqual(len(answer["props"]["eyes"]), 1, (skin, pupil))
                np.testing.assert_array_equal(after[:84], wall[:84], str((skin, pupil)))
                self.assertDark(after[95, 120])

    def test_every_place_without_a_red_pupil_is_named(self):
        wall = np.full((300, 400, 3), (180, 190, 200), np.uint8)
        cv2.circle(wall, (120, 90), 12, RED, -1, cv2.LINE_AA)
        for places in ("120,90;172,90", "172,90;120,90", "120,90;140,90", "140,90;120,90"):
            answer, _ = self.fix(wall, eyes=places)
            self.assertEqual(len(answer["props"]["eyes"]), 1, places)
            self.assertIn(places.replace("120,90", "").strip(";"), answer["props"].get("warnings", [""])[0], places)
        answer, after = self.fix(wall, eyes="172,90")
        np.testing.assert_array_equal(after, wall)
        self.assertIn("172,90", answer["props"]["warnings"][0])

    def test_red_marks_near_dark_eyes_stay(self):
        def marked(draw):
            picture = face((DARK, DARK))
            draw(picture)
            return cv2.GaussianBlur(picture, (0, 0), 0.8)

        def lid(colour, axes, away):
            return lambda picture: cv2.ellipse(picture, (EYES[0][0] + away[0], EYES[0][1] + away[1]), axes, 0, 0, 360, colour, -1, cv2.LINE_AA)

        marks = {"a smudge on the lid": lid((98, 110, 205), (8, 6), (4, 21)),
                 "a sore corner of the eye": lid((90, 90, 215), (5, 3), (22, 2)),
                 "a long red line under the eye": lid((60, 50, 200), (24, 4), (0, 19)),
                 "a red ring around the eye": lambda picture: cv2.circle(picture, EYES[0], 17, RED, 4, cv2.LINE_AA),
                 "a dot between the brows": lambda picture: cv2.circle(picture, (220, 185), 8, RED, -1, cv2.LINE_AA),
                 "one red cheek": lambda picture: cv2.ellipse(picture, (150, 270), (45, 45), 0, 0, 360, (110, 110, 235), -1)}
        for name, draw in marks.items():
            picture = marked(draw)
            answer, after = self.fix(picture)
            self.assertEqual(answer["props"]["faces"], 1, name)
            np.testing.assert_array_equal(after, picture, name)

    def test_eyes_that_are_only_reddish_stay(self):
        for name, picture in {"pink pupils": face(((112, 118, 202), (112, 118, 202))),
                              "faint red pupils": face(((30, 28, 58), (30, 28, 58))),
                              "red all over": face((DARK, DARK), skin=(70, 60, 200))}.items():
            answer, after = self.fix(picture)
            self.assertEqual(answer["props"]["faces"], 1, name)
            np.testing.assert_array_equal(after, picture, name)

    def test_a_faint_spot_needs_the_other_eye(self):
        faint = (12, 12, 42)
        both, _ = self.fix(face((faint, RED)))
        self.assertEqual(len(both["props"]["eyes"]), 2)
        alone, _ = self.fix(face((faint, DARK)))
        self.assertEqual(alone["props"]["eyes"], [])

    def test_only_a_red_disc_is_a_pupil(self):
        """By hand, with nothing else in the picture: what shape and surroundings a pupil may have."""
        def shape(draw, back=(180, 190, 200)):
            picture = np.full((300, 300, 3), back, np.uint8)
            draw(picture)
            return len(self.fix(picture, eyes="150,150", size=0.1)[0]["props"]["eyes"])

        self.assertEqual(shape(lambda p: cv2.circle(p, (150, 150), 11, RED, -1)), 1)
        self.assertEqual(shape(lambda p: cv2.ellipse(p, (150, 150), (22, 5), 0, 0, 360, RED, -1)), 0)       # a line
        self.assertEqual(shape(lambda p: cv2.circle(p, (150, 150), 13, RED, 3)), 0)                         # a ring
        self.assertEqual(shape(lambda p: cv2.circle(p, (150, 150), 1, RED, -1)), 0)                         # a speck

        def in_a_red_ring(picture):
            cv2.circle(picture, (150, 150), 24, (62, 55, 185), -1)
            cv2.circle(picture, (150, 150), 10, RED, -1)
        self.assertEqual(shape(in_a_red_ring), 0)

    def test_faces_cut_by_the_edge(self):
        for cut in (np.s_[:, 160:], np.s_[:, :280], np.s_[205:], np.s_[:, 268:], np.s_[:, :170]):
            picture = self.red[cut]
            answer, after = self.fix(picture)
            self.assertEqual(after.shape, picture.shape)
            for eye in answer["props"]["eyes"]:
                self.assertTrue(0 <= eye["x"] < picture.shape[1] and 0 <= eye["y"] < picture.shape[0])

    def test_tilted_heads(self):
        for angle in (-25, 25):
            turn = cv2.getRotationMatrix2D((220, 240), angle, 0.8)
            answer, _ = self.fix(cv2.warpAffine(self.red, turn, (440, 480), borderMode=cv2.BORDER_REPLICATE))
            self.assertEqual(len(answer["props"]["eyes"]), 2, angle)
            for eye, seen in zip(EYES, answer["props"]["eyes"]):
                self.assertLess(np.hypot(*(turn @ (*eye, 1) - (seen["x"], seen["y"]))), 2)

    def test_a_pale_glow_turns_dark_too(self):
        _, after = self.fix(face(((112, 104, 245), (112, 104, 245))))
        self.assertLess(spot(after, EYES[0]).max(), 65)

    def test_size_and_a_pupil_named_twice(self):
        wall = np.full((600, 600, 3), (180, 190, 200), np.uint8)
        cv2.circle(wall, (300, 300), 40, RED, -1, cv2.LINE_AA)
        self.assertEqual(self.fix(wall, eyes="300,300", size=0.01)[0]["props"]["eyes"], [])
        self.assertAlmostEqual(self.fix(wall, eyes="300,300", size=0.2)[0]["props"]["eyes"][0]["radius"], 40, delta=2)
        self.assertAlmostEqual(self.fix(wall, eyes="300,300")[0]["props"]["eyes"][0]["radius"], 40, delta=3)
        self.assertEqual(len(self.fix(wall, eyes="290,300;0.51,0.5;")[0]["props"]["eyes"]), 1)
        self.assertEqual(self.fix(wall, eyes="1,1")[0]["props"]["eyes"], [])

    def test_the_colour_profile_is_kept(self):
        with open(os.path.join(os.path.dirname(FIXTURE), "..", "color", "sample.icc"), "rb") as handle:
            profile = handle.read()
        chunk = b"ICC_PROFILE\0\1\1" + profile
        plain = cv2.imencode(".jpg", self.red)[1].tobytes()
        path = os.path.join(self.dir, "profile.jpg")
        with open(path, "wb") as handle:
            handle.write(plain[:2] + b"\xff\xe2" + (len(chunk) + 2).to_bytes(2, "big") + chunk + plain[2:])
        out = red_eye.correct(path, {}, self.dir, adapter._detector)
        with open(out["path"], "rb") as handle:
            self.assertEqual(photos.profile(handle.read()), profile)

    def test_bad_settings(self):
        path = os.path.join(self.dir, "photo.png")
        cv2.imwrite(path, self.red)
        for settings in ({"eyes": "left"}, {"eyes": "1,2,3"}, {"eyes": "900,10"}, {"eyes": "nan,1"}, {"eyes": "-5,10"}, {"strength": 2}, {"strength": "much"}, {"size": -0.1}, {"size": 0.6}):
            self.assertEqual(self.ask(path, **settings)["code"], "input.invalid", settings)

    def test_unreadable(self):
        path = os.path.join(self.dir, "words.jpg")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write("not a photo")
        self.assertEqual(self.ask(path)["code"], "input.unreadable")

    def test_transparency_and_sixteen_bits_are_kept(self):
        alpha = np.full(self.red.shape[:2], 255, np.uint8)
        alpha[:40] = 90
        _, after = self.fix(np.dstack([self.red, alpha]))
        np.testing.assert_array_equal(after[..., 3], alpha)
        self.assertDark(spot(after, EYES[0]))
        deep = self.red.astype(np.uint16) * 257
        answer, after = self.fix(deep)
        self.assertEqual(after.dtype, np.uint16)
        self.assertEqual(len(answer["props"]["eyes"]), 2)
        np.testing.assert_array_equal(after[:100], deep[:100])

    def test_grey_photo(self):
        answer, _ = self.fix(cv2.cvtColor(self.red, cv2.COLOR_BGR2GRAY))
        self.assertEqual(answer["props"]["eyes"], [])

    def test_the_sample_photo_comes_out_the_same_twice(self):
        first = self.ask(FIXTURE)
        self.assertEqual(len(first["props"]["eyes"]), 2)
        with open(first["path"], "rb") as handle:
            once = handle.read()
        with open(self.ask(FIXTURE)["path"], "rb") as handle:
            self.assertEqual(once, handle.read())


if __name__ == "__main__":
    unittest.main()
