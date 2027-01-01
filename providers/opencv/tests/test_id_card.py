"""Tests for document.scan.id-card. The cards and tables are drawn here, so the true corners are known."""
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE = os.path.join(os.path.dirname(HERE), "src")
FIXTURES = os.path.join(HERE, "..", "..", "..", "conformance", "fixtures")
sys.path.insert(0, SOURCE)
import id_card  # noqa: E402

RATIO = 85.6 / 53.98
WIDE, HIGH = 856, 540
RED, GREEN, BLUE = (40, 40, 200), (60, 160, 60), (190, 90, 40)


def card():
    """A light card with a red bar at the top, a green one at the left and a portrait of 35 by 45, which is not the card."""
    picture = np.full((HIGH, WIDE, 3), (225, 230, 235), np.uint8)
    picture[:80] = RED
    picture[80:, :60] = GREEN
    cv2.rectangle(picture, (110, 140), (330, 423), BLUE, -1)
    for line in range(5):
        cv2.putText(picture, "SAMPLE 0123456", (370, 180 + line * 70), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (40, 40, 40), 3)
    return picture


def photo(size=(1200, 900), tilt=(0, 0), turn=0, width=700, table=(70, 95, 120), draw=None, shift=(0, 0)):
    """(photo, corners of the card from its own top left, clockwise)"""
    wide, high = size
    focus = 0.8 * max(size)
    spin = cv2.Rodrigues(np.array([0, 0, math.radians(turn)]))[0]
    lean = cv2.Rodrigues(np.array([math.radians(tilt[0]), math.radians(tilt[1]), 0.0]))[0]
    flat = np.array([(-42.8, -26.99, 0), (42.8, -26.99, 0), (42.8, 26.99, 0), (-42.8, 26.99, 0)])
    placed = flat @ (lean @ spin).T + (0, 0, focus * 85.6 / width)
    corners = placed[:, :2] / placed[:, 2:] * focus + (wide / 2 + shift[0], high / 2 + shift[1])
    view = cv2.getPerspectiveTransform(np.array([(0, 0), (WIDE, 0), (WIDE, HIGH), (0, HIGH)], np.float32), corners.astype(np.float32))
    picture = np.full((high, wide, 3), table, np.uint8)
    if draw:
        draw(picture)
    mask = np.zeros((HIGH, WIDE), np.uint8)
    cv2.rectangle(mask, (32, 0), (WIDE - 33, HIGH - 1), 255, -1)
    cv2.rectangle(mask, (0, 32), (WIDE - 1, HIGH - 33), 255, -1)
    for x in (32, WIDE - 33):
        for y in (32, HIGH - 33):
            cv2.circle(mask, (x, y), 32, 255, -1)
    cover = cv2.warpPerspective(mask, view, size)[..., None] / 255.0
    picture = picture * (1 - cover) + cv2.warpPerspective(card(), view, size) * cover
    noise = np.random.default_rng(1).normal(0, 2, (high, wide, 1))
    return np.clip(cv2.GaussianBlur(picture, (0, 0), 0.8) + noise, 0, 255).astype(np.uint8), corners


def off(found, corners):
    """The largest distance of a corner in millimetres."""
    scale = np.linalg.norm(corners[1] - corners[0]) / 85.6
    return min(np.linalg.norm(np.roll(found, n, axis=0) - corners, axis=1).max() for n in range(4)) / scale


def ask(settings, out, **inputs):
    request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
        "capability": "document.scan.id-card@1", "inputs": {name: {"path": path} for name, path in inputs.items()},
        "settings": settings, "output_dir": out}}
    return json.loads(subprocess.run([sys.executable, "-I", os.path.join(SOURCE, "adapter.py")], text=True, check=True,
                                     input=json.dumps(request) + "\n", capture_output=True).stdout)


def pictures(path):
    """[(picture, (width, height, left, bottom) in millimetres, colour space)] and the page size, from a PDF."""
    with open(path, "rb") as f:
        data = f.read()
    page = [float(n) / 72 * 25.4 for n in re.search(rb"/MediaBox \[0 0 ([\d.]+) ([\d.]+)\]", data).groups()]
    places = [tuple(float(n) / 72 * 25.4 for n in (w, h, x, y))
              for w, h, x, y in re.findall(rb"q ([\d.]+) 0 0 ([\d.]+) ([\d.]+) ([\d.]+) cm", data)]
    found = []
    for item in re.finditer(rb"/Subtype /Image .*?/ColorSpace (.*?) /Bits.*?/Length (\d+) >>\nstream\n", data):
        body = data[item.end():item.end() + int(item[2])]
        found.append((cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_UNCHANGED), item[1].decode()))
    return [(picture, place, space) for (picture, space), place in zip(found, places)], page


def side_of(picture, color):
    """On which side of the card a colour is: top, right, bottom or left."""
    near = (np.abs(picture.astype(int) - color).max(axis=2) < 60)
    high, wide = near.shape
    parts = {"top": near[:high // 9], "bottom": near[-high // 9:], "left": near[:, :wide // 18], "right": near[:, -wide // 18:]}
    return max(parts, key=lambda name: parts[name].mean())


class Finds(unittest.TestCase):
    def check(self, picture, corners, most=1.0):
        found = id_card.find(picture, RATIO)[0]
        self.assertIsNotNone(found)
        self.assertLess(off(found, corners), most)

    def test_from_above_and_from_a_slant(self):
        for tilt, turn in (((0, 0), 0), ((25, 0), 4), ((-15, 22), -8), ((10, -25), 90), ((-20, -10), 185), ((0, 0), 30)):
            with self.subTest(tilt=tilt, turn=turn):
                self.check(*photo(tilt=tilt, turn=turn, width=600))

    def test_a_card_on_tiles_is_not_mistaken_for_a_tile(self):
        def tiles(picture):
            picture[::190] = picture[1::190] = picture[2::190] = (30, 45, 60)
            picture[:, ::300] = picture[:, 1::300] = picture[:, 2::300] = (30, 45, 60)
        self.check(*photo(tilt=(10, 8), turn=7, width=520, draw=tiles))
        empty = np.full((900, 1200, 3), (70, 95, 120), np.uint8)
        tiles(empty)
        self.assertIsNone(id_card.find(empty, RATIO)[0])

    def test_a_finger_on_the_edge(self):
        picture, corners = photo(tilt=(12, -10), turn=3)
        middle = (corners[2] + corners[3]) / 2
        cv2.line(picture, tuple(int(n) for n in middle), (int(middle[0]) + 60, 899), (120, 150, 210), 80)
        self.check(picture, corners)

    def test_nothing_of_the_right_shape(self):
        page = np.full((900, 1200, 3), (70, 95, 120), np.uint8)
        cv2.rectangle(page, (250, 100), (750, 807), (240, 240, 240), -1)          # A4 paper
        noise = np.random.default_rng(2).integers(0, 255, (900, 1200, 3), np.uint8)
        for name, picture in (("paper", page), ("noise", noise), ("plain", np.full((900, 1200, 3), 128, np.uint8)),
                              ("tiny", np.zeros((3, 2, 3), np.uint8))):
            with self.subTest(name):
                self.assertIsNone(id_card.find(picture, RATIO)[0])

    def test_a_sheet_of_paper_is_not_a_card_from_a_slant_either(self):
        square = np.array([(-148.5, -105, 0), (148.5, -105, 0), (148.5, 105, 0), (-148.5, 105, 0)])
        for tilt in ((15, 0), (0, 15), (12, -12)):
            lean = cv2.Rodrigues(np.array([math.radians(tilt[0]), math.radians(tilt[1]), 0.0]))[0]
            placed = square @ lean.T + (0, 0, 480)
            picture = np.full((900, 1200, 3), (70, 95, 120), np.uint8)
            cv2.fillConvexPoly(picture, np.int32(placed[:, :2] / placed[:, 2:] * 960 + (600, 450)), (245, 245, 245), cv2.LINE_AA)
            with self.subTest(tilt=tilt):
                self.assertIsNone(id_card.find(picture, RATIO)[0])

    def test_a_card_that_hardly_differs_from_the_table_is_never_cut(self):
        for level in range(180, 256, 5):
            with self.subTest(level=level):
                picture, corners = photo(tilt=(6, -8), turn=3, table=(level, level, level))
                found = id_card.find(picture, RATIO)[0]
                if found is not None:
                    self.assertLess(off(found, corners), 1.5)

    def test_a_light_border_belongs_to_the_card(self):
        def border(picture):
            _, corners = photo(tilt=(5, 5), width=660)
            middle = corners.mean(axis=0)
            grown = middle + (corners - middle) * (1 + 5 / np.array([85.6, 53.98]))
            cv2.fillConvexPoly(picture, np.int32(np.rint(grown)), (250, 250, 250))
            border.corners = grown
        picture, _ = photo(tilt=(5, 5), width=660, table=(170, 170, 170), draw=border)
        found = id_card.find(picture, 90.6 / 58.98)[0]
        self.assertLess(off(found, border.corners), 1.0)

    def test_a_second_card_is_noticed(self):
        one, _ = photo(size=(1200, 700), width=480)
        self.assertFalse(id_card.find(one, RATIO)[2])
        self.assertTrue(id_card.find(np.concatenate([one, one]), RATIO)[2])

    def test_a_face_shows_which_way_is_up(self):
        import adapter
        video = cv2.VideoCapture(os.path.join(FIXTURES, "video", "face.mp4"))
        picture = video.read()[1]
        video.release()
        for turns in range(4):
            self.assertEqual(id_card._face(np.ascontiguousarray(np.rot90(picture, turns)), adapter._detector), turns)
        self.assertIsNone(id_card._face(card(), adapter._detector))


class Corners(unittest.TestCase):
    def test_pixels_parts_and_whole(self):
        wanted = [[10, 20], [90, 20], [90, 70], [10, 70]]
        self.assertEqual(id_card.corners("10,20;90,20;90,70;10,70", 100, 100, "front_corners").tolist(), wanted)
        np.testing.assert_allclose(id_card.corners("0.1,0.2; 0.9,0.2; 0.9,0.7; 0.1,0.7;", 100, 100, "front_corners"), wanted)
        self.assertEqual(id_card.corners("whole", 40, 30, "front_corners").tolist(), [[0, 0], [40, 0], [40, 30], [0, 30]])
        self.assertEqual(id_card.corners("-0.001,0;1.001,0;1,1;0,1.002", 40, 30, "front_corners").tolist(), [[0, 0], [40, 0], [40, 30], [0, 30]])
        self.assertIsNone(id_card.corners("", 40, 30, "front_corners"))

    def test_mistakes_are_named(self):
        for value in ("1,2;3,4", "a,b;c,d;e,f;g,h", "10,20;10,70;90,70;90,20", "10,20;90,70;90,20;10,70", "0,0;500,0;500,50;0,50",
                      "nan,0;50,0;50,50;0,50", "5,5;5,5;5,5;5,5"):
            with self.subTest(value), self.assertRaisesRegex(ValueError, "back_corners"):
                id_card.corners(value, 100, 100, "back_corners")


class IdCard(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name

    def save(self, name, picture):
        path = os.path.join(self.folder, name)
        cv2.imencode(os.path.splitext(name)[1], picture)[1].tofile(path)
        return path

    def run_on(self, settings, **inputs):
        answer = ask(settings, self.folder, **inputs)
        self.assertNotIn("error", answer)
        return answer["result"]["outputs"]["document"]

    def test_both_sides_at_real_size(self):
        front, back = self.save("front é.jpg", photo(tilt=(15, 10), turn=5)[0]), self.save("back.png", photo(tilt=(-10, 5), turn=-6)[0])
        for paper, size in (("a4", (210, 297)), ("us-letter", (215.9, 279.4))):
            with self.subTest(paper):
                result = self.run_on({"paper": paper}, front=front, back=back)
                self.assertEqual(result["format"], "pdf")
                self.assertNotIn("warnings", result["props"])
                found, page = pictures(result["path"])
                np.testing.assert_allclose(page, size, atol=0.01)
                self.assertEqual(len(found), 2)
                for picture, (wide, high, left, _), space in found:
                    np.testing.assert_allclose((wide, high, left), (85.6, 53.98, (size[0] - 85.6) / 2), atol=0.01)
                    self.assertAlmostEqual(picture.shape[1] / picture.shape[0], RATIO, delta=0.01)
                    self.assertEqual((side_of(picture, RED), side_of(picture, GREEN), space), ("top", "left", "/DeviceRGB"))
                    self.assertTrue((picture[:3, :3] > 240).all())                                  # no table in the round corners
                self.assertGreater(found[0][1][3], found[1][1][3] + 53.98)                          # the front is above the back
        with open(result["path"], "rb") as f:
            self.assertIn(b"/PrintScaling /None", f.read())

    def test_what_is_on_the_card_stays_in_place(self):
        picture = pictures(self.run_on({}, front=self.save("front.png", photo(tilt=(20, -18), turn=8, width=800)[0]))["path"])[0][0][0]
        frame = np.abs(picture.astype(int) - BLUE).max(axis=2) < 40
        rows, columns = np.where(cv2.erode(frame.astype(np.uint8), np.ones((5, 5), np.uint8)))
        scale = picture.shape[1] / WIDE
        np.testing.assert_allclose([columns.min() / scale, rows.min() / scale, columns.max() / scale, rows.max() / scale], (110, 140, 330, 423), atol=8)

    def test_gray_and_turned(self):
        front = self.save("front.jpg", photo(turn=180)[0])
        picture, _, space = pictures(self.run_on({"look": "gray"}, front=front)["path"])[0][0]
        self.assertEqual((picture.ndim, space), (2, "/DeviceGray"))
        for turn, top, size in ((0, "bottom", (85.6, 53.98)), (90, "left", (53.98, 85.6)), (180, "top", (85.6, 53.98)), (270, "right", (53.98, 85.6))):
            with self.subTest(turn=turn):
                picture, place, _ = pictures(self.run_on({"turn_front": turn}, front=front)["path"])[0][0]
                self.assertEqual(side_of(picture, RED), top)
                np.testing.assert_allclose(place[:2], size, atol=0.01)

    def test_a_card_photographed_upright_stays_upright_and_says_so(self):
        result = self.run_on({}, front=self.save("front.jpg", photo(size=(900, 1200), turn=90)[0]))
        self.assertIn("turn_front", " ".join(result["props"]["warnings"]))
        picture, place, _ = pictures(result["path"])[0][0]
        self.assertEqual(side_of(picture, RED), "right")
        np.testing.assert_allclose(place[:2], (53.98, 85.6), atol=0.01)

    def test_corners_by_hand(self):
        picture, corners = photo(tilt=(15, 10), turn=90, size=(900, 1200))
        text = ";".join(f"{x:.1f},{y:.1f}" for x, y in corners)              # from the top left of the card itself
        found = pictures(self.run_on({"front_corners": text}, front=self.save("front.png", picture))["path"])[0][0]
        self.assertEqual((side_of(found[0], RED), side_of(found[0], GREEN)), ("top", "left"))
        np.testing.assert_allclose(found[1][:2], (85.6, 53.98), atol=0.01)
        found = pictures(self.run_on({"front_corners": "whole"}, front=self.save("scan.png", card()))["path"])[0][0]
        self.assertEqual(side_of(found[0], RED), "top")

    def test_the_back_follows_a_front_whose_corners_were_given(self):
        for turn in (0, 90, 180, 270):
            for size in ((1200, 900), (900, 1200)):
                with self.subTest(turn=turn, size=size):
                    picture, corners = photo(size=size, turn=turn, width=600)
                    text = ";".join(f"{x:.1f},{y:.1f}" for x, y in corners)
                    path = self.save("side.png", picture)
                    result = self.run_on({"front_corners": text}, front=path, back=path)
                    for found, _, _ in pictures(result["path"])[0]:
                        self.assertEqual((side_of(found, RED), side_of(found, GREEN)), ("top", "left"))
                    self.assertEqual("turn_back" in " ".join(result["props"].get("warnings", [])), turn != 0)

    def test_a_back_photographed_another_way_than_the_front_is_pointed_out(self):
        lying, standing = (self.save(f"{turn}.png", photo(turn=turn, size=(1000, 1000))[0]) for turn in (0, 90))
        for front, back in ((lying, standing), (standing, lying)):
            self.assertIn("turn_back", " ".join(self.run_on({}, front=front, back=back)["props"]["warnings"]))

    def test_corners_of_another_shape_are_pointed_out(self):
        result = self.run_on({"front_corners": "whole"}, front=self.save("front.png", photo()[0]))
        self.assertIn("stretched", " ".join(result["props"]["warnings"]))

    def test_a_damaged_colour_profile_is_left_out(self):
        import photos
        path = os.path.join(self.folder, "front.png")
        photos.write(path, photo()[0], (900).to_bytes(4, "big") + bytes(12) + b"RGB " + bytes(200))
        self.assertEqual(pictures(self.run_on({}, front=path)["path"])[0][0][2], "/DeviceRGB")

    def test_another_size_side_by_side_or_too_large(self):
        front = self.save("front.png", card())
        settings = {"front_corners": "whole", "back_corners": "whole"}
        found, _ = pictures(self.run_on({**settings, "width_mm": 125, "height_mm": 88}, front=front, back=front)["path"])
        np.testing.assert_allclose([place[:2] for _, place, _ in found], [(125, 88)] * 2, atol=0.01)
        found, _ = pictures(self.run_on({**settings, "width_mm": 170, "height_mm": 80, "turn_front": 90, "turn_back": 90}, front=front, back=front)["path"])
        self.assertAlmostEqual(found[0][1][3] + found[0][1][1], found[1][1][3] + found[1][1][1], places=2)       # level
        self.assertAlmostEqual(found[1][1][2] - found[0][1][2], 90, places=2)
        front = self.save("large.png", cv2.resize(card(), None, fx=2, fy=2))
        answer = ask({**settings, "width_mm": 180, "height_mm": 150}, self.folder, front=front, back=front)
        self.assertEqual(answer["error"]["data"]["code"], "input.invalid")

    def test_the_colour_profile_stays(self):
        import photos
        profile = (220).to_bytes(4, "big") + bytes(12) + b"RGB " + bytes(200)
        path = os.path.join(self.folder, "front.png")
        photos.write(path, photo()[0], profile)
        result = self.run_on({}, front=path)
        with open(result["path"], "rb") as f:
            self.assertIn(__import__("zlib").compress(profile), f.read())
        self.assertRegex(pictures(result["path"])[0][0][2], r"^\[/ICCBased \d+ 0 R\]$")

    def test_photos_that_cannot_work_are_refused(self):
        plain = self.save("plain.png", np.full((900, 1200, 3), 128, np.uint8))
        good = self.save("good.png", photo()[0])
        small = self.save("small.png", photo(size=(400, 300), width=240)[0])
        out = self.save("out.png", photo(shift=(330, 0))[0])
        thin = self.save("thin.png", np.full((2, 3000, 3), 128, np.uint8))
        broken = os.path.join(self.folder, "broken.jpg")
        with open(broken, "wb") as f:
            f.write(b"not a picture")
        for name, inputs, code, words in (("no card", {"front": plain}, "input.unsuitable", "front"),
                                          ("no card on the back", {"front": good, "back": plain}, "input.unsuitable", "back"),
                                          ("too small", {"front": small}, "input.unsuitable", "too small"),
                                          ("a thin strip", {"front": thin}, "input.unsuitable", "3000 by 2"),
                                          ("half outside", {"front": out}, "input.unsuitable", "front"),
                                          ("damaged", {"front": broken}, "input.unreadable", "not a picture")):
            with self.subTest(name):
                error = ask({}, self.folder, **inputs)["error"]["data"]
                self.assertEqual(error["code"], code)
                self.assertIn(words, error["message"])
        self.assertEqual(ask({"front_corners": "1,2"}, self.folder, front=good)["error"]["data"]["code"], "input.invalid")

    def test_the_same_photo_twice_is_pointed_out(self):
        good = self.save("good.png", photo()[0])
        self.assertIn("same photo", " ".join(self.run_on({}, front=good, back=good)["props"]["warnings"]))


if __name__ == "__main__":
    unittest.main()
