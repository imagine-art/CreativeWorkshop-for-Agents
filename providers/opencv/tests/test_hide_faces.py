"""Hiding faces in photos, with pictures built from the public-domain face fixture. Run through test_adapter.py."""
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ADAPTER = os.path.join(os.path.dirname(HERE), "src", "adapter.py")
IMAGES = os.path.join(HERE, "..", "..", "..", "conformance", "fixtures", "image")
sys.path.insert(0, os.path.dirname(ADAPTER))
import adapter  # noqa: E402
import hide_faces  # noqa: E402

PLACES = ((40, 60, 180), (270, 40, 110), (410, 170, 80))       # left, top and size of the face crops in faces.png
GREY = (90, 80, 70)
SURE = 0.7      # a skin-coloured patch on a neck still looks a little like a face to the detector, whoever it was


def chunks(path):
    with open(path, "rb") as f:
        data = f.read()
    at, kinds = 8, []
    while at < len(data):
        size, kind = struct.unpack(">I4s", data[at:at + 8])
        kinds.append(kind)
        at += 12 + size
    return kinds


class HideFaces(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.dir = tmp.name
        cls.group = os.path.join(IMAGES, "faces.png")
        left, top, size = PLACES[0]
        cls.face = cv2.imread(cls.group)[top:top + size, left:left + size]
        cls.single = np.full((400, 600, 3), GREY, np.uint8)
        cls.single[110:290, 210:390] = cls.face

    def save(self, name, picture, *options):
        path = os.path.join(self.dir, name)
        self.assertTrue(cv2.imwrite(path, picture, *options))
        return path

    def hide(self, path, **settings):
        out = tempfile.mkdtemp(dir=self.dir)
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "image.privacy.hide-faces@1", "inputs": {"image": {"path": path}},
            "settings": settings, "output_dir": out}}
        reply = json.loads(subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=json.dumps(request) + "\n",
                                          capture_output=True, text=True, encoding="utf-8", check=True).stdout)
        if "error" in reply:
            self.assertEqual(os.listdir(out), [])       # never a file that looks safe
            return reply["error"]["data"]
        return reply["result"]["outputs"]["image"]

    @staticmethod
    def faces(picture, confidence=0.4):
        return hide_faces.find(picture, confidence, adapter._detector)

    @staticmethod
    def detail(picture):
        return cv2.Laplacian(cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY), cv2.CV_64F).std()

    def test_one_face_is_gone_and_the_rest_of_the_photo_is_untouched(self):
        path = self.save("single.png", self.single)
        x, y, width, height = self.faces(self.single)[0]
        for style in ("blur", "pixelate"):
            with self.subTest(style=style):
                done = self.hide(path, style=style)
                after = cv2.imread(done["path"])
                self.assertEqual((done["props"]["faces"], after.shape), (1, self.single.shape))
                self.assertEqual(self.faces(after, SURE), [])
                box = (slice(round(y), round(y + height)), slice(round(x), round(x + width)))
                if style == "blur":
                    self.assertLess(self.detail(after[box]), self.detail(self.single[box]) / 5)
                else:
                    self.assertLessEqual(len(np.unique(after[box].reshape(-1, 3), axis=0)), 16)
                far = np.ones(self.single.shape[:2], bool)
                far[int(y - 0.3 * height) - 2:int(y + 1.3 * height) + 3, int(x - 0.3 * width) - 2:int(x + 1.3 * width) + 3] = False
                np.testing.assert_array_equal(after[far], self.single[far])
                self.assertIn("missed", done["props"]["warnings"][0])

    def test_every_face_in_a_group_is_hidden(self):
        done = self.hide(self.group)
        self.assertEqual(done["props"]["faces"], len(PLACES))
        before, after = cv2.imread(self.group), cv2.imread(done["path"])
        self.assertEqual(self.faces(after, SURE), [])
        for left, top, size in PLACES:
            middle = (slice(top + size // 3, top + size * 2 // 3), slice(left + size // 3, left + size * 2 // 3))
            self.assertGreater(np.abs(before[middle].astype(int) - after[middle]).mean(), 5)

    def test_nobody_in_a_crowd_is_left_out(self):
        crowd = np.tile(cv2.resize(self.face, (120, 120), interpolation=cv2.INTER_AREA), (12, 16, 1))
        done = self.hide(self.save("crowd.png", crowd))
        self.assertGreaterEqual(done["props"]["faces"], 192)
        x, y, width, height = self.faces(crowd[:120, :120])[0]
        after = cv2.imread(done["path"])
        for row in range(12):
            for column in range(16):
                face = (slice(round(row * 120 + y), round(row * 120 + y + height)),
                        slice(round(column * 120 + x), round(column * 120 + x + width)))
                self.assertLess(self.detail(after[face]), self.detail(crowd[face]) / 5, (row, column))

    def test_a_close_up_and_a_face_far_away_are_both_found(self):
        close = cv2.resize(self.face, (2400, 2400), interpolation=cv2.INTER_CUBIC)[500:2100, 500:2000]
        self.assertGreaterEqual(self.hide(self.save("close.jpg", close))["props"]["faces"], 1)
        far = np.full((1400, 1900, 3), GREY, np.uint8)
        far[600:640, 1500:1540] = cv2.resize(self.face, (40, 40), interpolation=cv2.INTER_AREA)
        self.assertEqual(self.hide(self.save("far.png", far))["props"]["faces"], 1)

    def test_a_face_cut_off_by_the_edge_is_hidden_up_to_the_edge(self):
        cut = self.single[:, 260:]
        done = self.hide(self.save("edge.png", cut))
        after = cv2.imread(done["path"])
        self.assertEqual(done["props"]["faces"], 1)
        self.assertGreater(np.abs(after[180:220, 0].astype(int) - cut[180:220, 0]).mean(), 2)

    def test_more_grow_hides_more(self):
        path = self.save("grow.png", self.single)
        changed = [int((cv2.imread(self.hide(path, grow=grow)["path"]) != self.single).any(2).sum()) for grow in (0, 0.3, 1)]
        self.assertLess(changed[0], changed[1])
        self.assertLess(changed[1], changed[2])

    def test_no_face_stops_instead_of_handing_back_the_photo(self):
        reply = self.hide(os.path.join(IMAGES, "landscape.png"))
        self.assertEqual(reply["code"], "image.nothing-to-hide")
        self.assertIn("lower confidence", reply["fix"])

    def test_a_phone_photo_comes_back_upright_without_its_hidden_data(self):
        turned = cv2.rotate(self.single, cv2.ROTATE_90_COUNTERCLOCKWISE)
        data = cv2.imencode(".jpg", turned, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()
        small = cv2.imencode(".jpg", cv2.resize(turned, (80, 120)))[1].tobytes()       # the small copy a camera adds
        exif = b"Exif\0\0MM\0*\0\0\0\x08\0\x01\x01\x12\0\x03\0\0\0\x01\0\x06\0\0\0\0\0\0GPS 33.6844" + small
        path = os.path.join(self.dir, "phone.jpg")
        with open(path, "wb") as f:
            f.write(data[:2] + b"\xff\xe1" + (len(exif) + 2).to_bytes(2, "big") + exif + data[2:])
        done = self.hide(path)
        self.assertEqual((done["props"]["width"], done["props"]["height"], done["props"]["faces"]), (600, 400, 1))
        self.assertLessEqual(set(chunks(done["path"])), {b"IHDR", b"iCCP", b"IDAT", b"IEND"})
        with open(done["path"], "rb") as f:
            written = f.read()
        self.assertNotIn(b"GPS", written)
        self.assertNotIn(small[:40], written)

    def test_people_cut_out_of_a_picture_do_not_stay_in_the_file(self):
        both = np.hstack([self.single, self.single])
        alpha = np.full(both.shape[:2], 255, np.uint8)
        alpha[:, 600:] = 0
        done = self.hide(self.save("cutout.png", np.dstack([both, alpha])))
        after = cv2.imread(done["path"], cv2.IMREAD_UNCHANGED)
        self.assertEqual(done["props"]["faces"], 1)
        np.testing.assert_array_equal(after[..., 3], alpha)
        self.assertEqual(int(after[:, 600:, :3].max()), 0)
        gone = self.hide(self.save("gone.png", np.dstack([self.single, np.zeros((400, 600), np.uint8)])))
        self.assertEqual(gone["code"], "image.nothing-to-hide")

    def test_a_16_bit_photo_keeps_its_depth(self):
        done = self.hide(self.save("deep.png", self.single.astype(np.uint16) * 257))
        self.assertEqual(cv2.imread(done["path"], cv2.IMREAD_UNCHANGED).dtype, np.uint16)
        self.assertEqual(done["props"]["faces"], 1)

    def test_the_same_photo_gives_the_same_file(self):
        first, second = (self.hide(self.group)["path"] for _ in range(2))
        with open(first, "rb") as one, open(second, "rb") as two:
            self.assertEqual(one.read(), two.read())

    def test_a_file_that_is_not_a_photo_says_so(self):
        path = os.path.join(self.dir, "notes.jpg")
        with open(path, "w") as f:
            f.write("not a photo")
        self.assertEqual(self.hide(path)["code"], "input.unreadable")
