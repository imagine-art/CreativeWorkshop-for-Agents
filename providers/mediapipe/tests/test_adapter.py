"""Provider tests, run inside the tool's own isolated environment.

    .cw/envs/mediapipe/bin/python -I providers/mediapipe/tests/test_adapter.py
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ADAPTER = os.path.join(os.path.dirname(HERE), "src", "adapter.py")
sys.path.insert(0, os.path.dirname(ADAPTER))
import adapter  # noqa: E402
FIXTURES = os.path.join(HERE, "..", "..", "..", "conformance", "fixtures")
PORTRAIT = os.path.join(FIXTURES, "image", "astronaut.jpg")         # one woman, seen from the front, to the waist
LANDSCAPE = os.path.join(FIXTURES, "image", "landscape.png")


class Provider(unittest.TestCase):
    """One running provider for each test class, as the workshop keeps it."""

    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.dir = tmp.name
        cls.process = subprocess.Popen([sys.executable, "-I", "-X", "utf8", ADAPTER], stdin=subprocess.PIPE,
                                       stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, encoding="utf-8")
        cls.addClassCleanup(cls.process.wait)
        cls.addClassCleanup(cls.process.stdout.close)
        cls.addClassCleanup(cls.process.stdin.close)
        with Image.open(PORTRAIT) as image:
            cls.portrait = image.convert("RGB")

    def ask(self, utility, path, **settings):
        out = tempfile.mkdtemp(dir=self.dir)
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": f"{utility}@1", "inputs": {"image": {"path": path}}, "settings": settings, "output_dir": out}}
        self.process.stdin.write(json.dumps(request) + "\n")
        self.process.stdin.flush()
        reply = json.loads(self.process.stdout.readline())
        if "error" in reply:
            return reply["error"]["data"]
        (name, result), = reply["result"]["outputs"].items()
        with open(result["path"], encoding="utf-8") as f:
            report = json.load(f)
        self.assertEqual((result["props"]["count"], len(report[name])), (report["count"], report["count"]))
        return report

    def save(self, name, image, **options):
        path = os.path.join(self.dir, name)
        image.save(path, **options)
        return path

    def pair(self):
        """The portrait twice, side by side: the second one mirrored and at half size."""
        both = Image.new("RGB", (700, 400), (70, 80, 90))
        both.paste(self.portrait, (0, 0))
        both.paste(self.portrait.transpose(Image.Transpose.FLIP_LEFT_RIGHT).resize((200, 200)), (460, 100))
        return self.save("pair.png", both)

    def phone_photo(self):
        """Stored on its side with a note to turn it, as phones do."""
        exif = Image.Exif()
        exif[0x0112] = 6
        return self.save("phone.jpg", self.portrait.transpose(Image.Transpose.ROTATE_90), quality=98, exif=exif)


class Reading(unittest.TestCase):
    def test_only_the_see_through_shade_of_a_16_bit_picture_turns_black(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "scan.png")
            for clear in (0, 32768, 32896):
                with self.subTest(clear=clear):
                    shades = np.array([[clear, clear + 1, 65535]], np.uint16)
                    Image.fromarray(shades).save(path, transparency=clear)
                    self.assertEqual(adapter.read(path)[0].tolist(), [[0] * 3, [(clear + 1) // 257] * 3, [255] * 3])


class FaceLandmarks(Provider):
    def faces(self, path, **settings):
        return self.ask("image.analyze.face-landmarks", path, **settings)

    @staticmethod
    def middle(report, part, face=0):
        points = np.array(report["faces"][face]["landmarks"])[report["parts"][part]]
        return points[:, :2].mean(axis=0)

    def test_the_parts_of_a_face_are_where_they_belong(self):
        report = self.faces(PORTRAIT)
        self.assertEqual((report["width"], report["height"], report["count"]), (400, 400, 1))
        face = report["faces"][0]
        self.assertEqual(len(face["landmarks"]), 478)
        x, y, width, height = face["box"]
        right, left, lips = (self.middle(report, part) for part in ("right_eye", "left_eye", "lips"))
        self.assertTrue(x < right[0] < left[0] < x + width)              # the person's own right is on our left
        self.assertTrue(right[0] < lips[0] < left[0])
        self.assertTrue(y < right[1] < lips[1] < y + height)
        self.assertLess(self.middle(report, "right_brow")[1], right[1])
        self.assertLess(np.linalg.norm(self.middle(report, "left_iris") - left), 4)

    def test_a_smile_is_read_as_a_smile(self):
        expression = self.faces(PORTRAIT)["faces"][0]["expression"]
        self.assertEqual(len(expression), 51)
        self.assertGreater(expression["mouthSmileLeft"], 0.5)
        self.assertGreater(expression["mouthSmileRight"], 0.5)
        self.assertLess(expression["mouthFrownLeft"], 0.1)

    def test_every_face_is_mapped_where_it_is(self):
        report = self.faces(self.pair())
        self.assertEqual([face["id"] for face in report["faces"]], [1, 2])
        alone = self.faces(PORTRAIT)
        np.testing.assert_allclose(self.middle(report, "lips", 0), self.middle(alone, "lips"), atol=3)
        x, y = self.middle(alone, "lips")
        np.testing.assert_allclose(self.middle(report, "lips", 1), (460 + (400 - x) / 2, 100 + y / 2), atol=3)

    def test_small_faces_in_a_large_picture_are_mapped(self):
        wall = Image.new("RGB", (1600, 1000), (70, 80, 90))
        for column in range(8):
            for row in range(5):
                wall.paste(self.portrait.resize((180, 180)), (column * 200 + 10, row * 200 + 10))
        self.assertEqual(self.faces(self.save("wall.png", wall))["count"], 40)

    def test_a_phone_photo_is_measured_the_way_it_is_seen(self):
        report = self.faces(self.phone_photo())
        self.assertEqual((report["width"], report["height"], report["count"]), (400, 400, 1))
        np.testing.assert_allclose(self.middle(report, "lips"), self.middle(self.faces(PORTRAIT), "lips"), atol=3)

    def test_people_cut_out_of_a_picture_are_not_reported(self):
        cutout = self.portrait.copy()
        cutout.putalpha(0)
        self.assertEqual(self.faces(self.save("cutout.png", cutout))["count"], 0)

    def test_no_faces_is_an_answer_and_a_damaged_file_is_not(self):
        report = self.faces(LANDSCAPE)
        self.assertEqual((report["count"], report["faces"]), (0, []))
        broken = os.path.join(self.dir, "broken.png")
        with open(broken, "wb") as f:
            f.write(b"not a picture")
        self.assertEqual(self.faces(broken)["code"], "input.unreadable")

    def test_the_same_photo_gives_the_same_answer(self):
        self.assertEqual(self.faces(PORTRAIT), self.faces(PORTRAIT))


class Pose(Provider):
    def people(self, path, **settings):
        return self.ask("image.analyze.pose", path, **settings)

    def test_the_points_of_a_body_are_where_they_belong(self):
        report = self.people(PORTRAIT)
        self.assertEqual(report["count"], 1)
        points = report["people"][0]["points"]
        self.assertEqual(len(points), 33)
        self.assertTrue(all(start in points and end in points for start, end in report["bones"]))
        nose, right, left = points["nose"], points["right_shoulder"], points["left_shoulder"]
        self.assertTrue(right[0] < nose[0] < left[0])                    # the person's own right is on our left
        self.assertTrue(nose[1] < right[1] and nose[1] < left[1])
        self.assertTrue(all(point[2] > 0.9 for point in (nose, right, left)))
        self.assertLess(points["left_ankle"][2], 0.1)                    # the picture ends at the waist

    def test_every_person_is_read_once_from_left_to_right(self):
        report = self.people(self.pair())
        self.assertEqual([person["id"] for person in report["people"]], [1, 2])
        first, second = (person["points"]["nose"] for person in report["people"])
        x, y = self.people(PORTRAIT)["people"][0]["points"]["nose"][:2]
        np.testing.assert_allclose(first[:2], (x, y), atol=6)
        np.testing.assert_allclose(second[:2], (460 + (400 - x) / 2, 100 + y / 2), atol=6)

    def test_a_phone_photo_is_measured_the_way_it_is_seen(self):
        nose = self.people(self.phone_photo())["people"][0]["points"]["nose"]
        np.testing.assert_allclose(nose[:2], self.people(PORTRAIT)["people"][0]["points"]["nose"][:2], atol=6)

    def test_nobody_is_an_answer(self):
        report = self.people(LANDSCAPE)
        self.assertEqual((report["count"], report["people"]), (0, []))

    def test_the_same_photo_gives_the_same_answer(self):
        self.assertEqual(self.people(PORTRAIT), self.people(PORTRAIT))


if __name__ == "__main__":
    unittest.main()
