"""Tests for document.scan.from-photo, on photos drawn here: a page of writing laid on a table and seen through a lens.

    .cw/envs/opencv/bin/python -I providers/opencv/tests/test_page_scan.py
"""
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ADAPTER = os.path.join(os.path.dirname(HERE), "src", "adapter.py")
FIXTURES = os.path.join(HERE, "..", "..", "..", "conformance", "fixtures")
sys.path.insert(0, os.path.dirname(ADAPTER))
import page_scan  # noqa: E402
import photos  # noqa: E402

A4, LETTER = 2 ** 0.5, 11 / 8.5
INK = (40, 30, 30)
RED, GREY = (40, 40, 200), (170, 170, 170)


def written(shape=A4, wide=600, blocks=False, paper=(250, 250, 250)):
    """A flat page: a heading and lines of writing, and with `blocks` a red box and a grey band as well."""
    high = round(wide * shape)
    page = np.full((high, wide, 3), paper, np.uint8)
    left, right = wide // 10, wide - wide // 10
    cv2.putText(page, "Minutes of the meeting", (left, high // 12), cv2.FONT_HERSHEY_SIMPLEX, wide / 700, INK, 2, cv2.LINE_AA)
    top = high // 7
    if blocks:
        page[top:top + 110, left:left + 160] = RED
        page[top:top + 110, left + 220:right] = GREY
        top += 150
    rng = np.random.default_rng(5)
    for row, y in enumerate(range(top, high - high // 12, 22)):
        x = left
        while x < (right if row % 6 != 5 else wide // 2) - 20:
            long = int(rng.integers(16, 70))
            cv2.rectangle(page, (x, y), (min(x + long, right), y + 6), INK, -1)
            x += long + 11
    return page


def blank(page, blocks=False):
    """Where a page from `written` is bare paper, with room to spare around the ink."""
    ink = (page.astype(int) - page[2, 2].astype(int)).__abs__().max(2) > 20
    return ~cv2.dilate(ink.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)


def laid(page, size=(900, 1200), tilt=0.3, turn=12, fill=0.5, move=(0.0, 0.0), table=(70, 100, 140), light=None):
    """A photo of the page on a table, taken with a real lens from a slant: (photo, corners from the top left clockwise).
    `tilt` leans the camera, `turn` spins the page in degrees, `fill` is the share of the photo it covers and `move`
    shifts it by parts of the photo. `light(photo)` may darken the finished photo."""
    wide, high = size
    ph, pw = page.shape[:2]
    focal = 1.1 * max(wide, high)
    flat = np.array([[-pw / 2, -ph / 2, 0], [pw / 2, -ph / 2, 0], [pw / 2, ph / 2, 0], [-pw / 2, ph / 2, 0]], np.float64)
    a = math.radians(turn)
    spin = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    lean = np.array([[1, 0, 0], [0, math.cos(tilt), -math.sin(tilt)], [0, math.sin(tilt), math.cos(tilt)]])
    points = flat @ spin.T @ lean.T
    far = focal * math.sqrt(pw * ph / (fill * wide * high))
    points += [move[0] * wide * far / focal, move[1] * high * far / focal, far]
    corners = points[:, :2] * focal / points[:, 2:3] + [wide / 2, high / 2]
    rng = np.random.default_rng(11)
    photo = np.full((high, wide, 3), table, np.float32) + rng.normal(0, 3, (high, wide, 1)).astype(np.float32)
    source = np.array([[0, 0], [pw, 0], [pw, ph], [0, ph]], np.float32)
    matrix = cv2.getPerspectiveTransform(source, corners.astype(np.float32))
    seen = cv2.warpPerspective(page.astype(np.float32), matrix, size, flags=cv2.INTER_AREA)
    cover = cv2.warpPerspective(np.ones((ph, pw), np.float32), matrix, size, flags=cv2.INTER_AREA)[..., None]
    photo = photo * (1 - cover) + seen * cover
    if light is not None:
        photo = light(photo)
    return np.clip(photo, 0, 255).astype(np.uint8), corners


def dim_side_and_shadow(photo):
    """A lamp on the left, so the right side is darker, and the soft shadow of a hand over the middle."""
    high, wide = photo.shape[:2]
    ys, xs = np.mgrid[0:high, 0:wide].astype(np.float32)
    lamp = 1.0 - 0.35 * xs / wide
    hand = 1.0 - 0.3 * np.exp(-(((xs - wide * 0.45) / (wide * 0.12)) ** 2 + ((ys - high * 0.6) / (high * 0.1)) ** 2))
    return photo * (lamp * hand)[..., None]


class ScanFromPhoto(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.dir = tmp.name
        cls.page = written()
        photo, cls.corners = laid(cls.page)
        cls.photo = cls.save("page.png", photo)

    @classmethod
    def save(cls, name, picture):
        path = os.path.join(cls.dir, name)
        assert cv2.imwrite(path, picture)
        return path

    def scan(self, path, **settings):
        out = tempfile.mkdtemp(dir=self.dir)
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "document.scan.from-photo@1", "inputs": {"image": {"path": path}},
            "settings": settings, "output_dir": out}}
        reply = json.loads(subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=json.dumps(request) + "\n",
                                          capture_output=True, text=True, encoding="utf-8", check=True).stdout)
        return reply["result"]["outputs"]["image"] if "result" in reply else reply["error"]["data"]

    def picture(self, path, **settings):
        out = self.scan(path, **settings)
        self.assertIn("path", out, out)
        return cv2.imread(out["path"], cv2.IMREAD_UNCHANGED), out["props"]

    def off(self, found, truth):
        """How far the corners found are from the true ones, in parts of the diagonal of the page."""
        return float(np.abs(np.array(found) - truth).max() / np.linalg.norm(truth[2] - truth[0]))

    def same_page(self, scan, page):
        """How alike a scan and the flat page are, from -1 to 1, after bringing the scan to the size of the page."""
        scan = cv2.resize(scan, (page.shape[1], page.shape[0]), interpolation=cv2.INTER_AREA)
        one = cv2.cvtColor(scan, cv2.COLOR_BGR2GRAY).astype(np.float64) if scan.ndim == 3 else scan.astype(np.float64)
        two = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY).astype(np.float64)
        one, two = cv2.GaussianBlur(one, (0, 0), 1.5), cv2.GaussianBlur(two, (0, 0), 1.5)
        return float(np.corrcoef(one.ravel(), two.ravel())[0, 1])

    def test_the_page_is_found_and_pulled_flat(self):
        scan, props = self.picture(self.photo)
        self.assertTrue(props["page_found"])
        self.assertNotIn("warnings", props)
        self.assertLess(self.off(props["corners"], self.corners), 0.004)
        self.assertEqual(props["paper"], "a4")
        self.assertAlmostEqual(scan.shape[0] / scan.shape[1], A4, delta=0.005)
        self.assertEqual((props["width"], props["height"]), (scan.shape[1], scan.shape[0]))
        # Every line of writing is where it is on the page itself, which no crop or turn of the photo gives.
        self.assertGreater(self.same_page(scan, self.page), 0.9)
        crooked = cv2.resize(cv2.imread(self.photo), (self.page.shape[1], self.page.shape[0]))
        self.assertLess(self.same_page(crooked, self.page), 0.3)

    def test_pages_on_other_tables_at_other_slants(self):
        cases = [dict(table=(200, 205, 210), tilt=0.1, turn=-30), dict(table=(30, 30, 35), tilt=0.5, turn=50, fill=0.35),
                 dict(table=(60, 140, 90), tilt=-0.35, turn=95, fill=0.3), dict(table=(120, 90, 70), tilt=0.2, turn=3, fill=0.75),
                 dict(table=(80, 80, 160), size=(1600, 1200), turn=80, fill=0.4, move=(0.15, -0.05))]
        for number, case in enumerate(cases):
            with self.subTest(**case):
                photo, corners = laid(self.page, **case)
                found = page_scan.find(photo)
                self.assertIsNotNone(found)
                self.assertLess(min(self.off(np.roll(found, by, 0), corners) for by in range(4)), 0.005)

    def test_the_shape_of_the_paper_is_worked_out_from_the_slant(self):
        for shape, name in ((LETTER, "letter"), (14 / 8.5, "legal"), (A4, "a4")):
            for tilt, turn in ((0.45, 20), (-0.3, -35), (0.0, 10)):
                with self.subTest(paper=name, tilt=tilt, turn=turn):
                    photo, corners = laid(written(shape), tilt=tilt, turn=turn)
                    scan, props = self.picture(self.save(f"{name}.png", photo))
                    self.assertEqual(props["paper"], name)
                    self.assertAlmostEqual(scan.shape[0] / scan.shape[1], shape, delta=0.005)
        # A page of no standard size keeps its own shape, and one lying on its side stays wide.
        photo, _ = laid(written(1.15), tilt=0.4)
        scan, props = self.picture(self.save("odd.png", photo))
        self.assertEqual(props["paper"], "other")
        self.assertAlmostEqual(scan.shape[0] / scan.shape[1], 1.15, delta=0.03)
        photo, _ = laid(self.page, size=(1200, 900), turn=90, tilt=0.3)
        scan, props = self.picture(self.save("wide.png", photo))
        self.assertEqual(props["paper"], "a4")
        self.assertAlmostEqual(scan.shape[1] / scan.shape[0], A4, delta=0.005)

    def test_a_steep_slant_that_hides_the_shape_says_so(self):
        # Leaning back with the page square to the camera, its long sides run together and its short sides stay
        # level. Nothing in such a photo says how long the page is: a short page seen less steeply looks the same.
        for turn in (0, 1, 180):
            with self.subTest(turn=turn):
                path = self.save(f"steep-{turn}.png", laid(self.page, tilt=math.radians(45), turn=turn)[0])
                scan, props = self.picture(path)
                self.assertEqual(len(props["warnings"]), 1)
                self.assertIn("steep slant", props["warnings"][0])
                self.assertIn("Name the paper (a4, letter, legal, square)", props["warnings"][0])
                scan, props = self.picture(path, paper="a4")
                self.assertNotIn("warnings", props)
                self.assertAlmostEqual(scan.shape[0] / scan.shape[1], A4, delta=0.005)
        # Seen from above nothing is hidden, and with the page turned a little both pairs of sides tell.
        for tilt, turn in ((0, 0), (8, 0), (45, 4), (45, 20), (-30, -35)):
            with self.subTest(tilt=tilt, turn=turn):
                scan, props = self.picture(self.save(f"told-{tilt}-{turn}.png", laid(self.page, tilt=math.radians(tilt), turn=turn, fill=0.35)[0]))
                self.assertNotIn("warnings", props)
                self.assertEqual(props["paper"], "a4")
        # Shapes are told apart, and the sides that run level are found whichever way the page lies.
        corners = np.array([[300, 200], [900, 200], [1000, 800], [200, 800]], np.float64)
        self.assertTrue(page_scan.level(corners) and page_scan.level(np.roll(corners, 1, 0)))
        self.assertAlmostEqual(page_scan.slant(corners), 1 / 3, delta=0.001)
        self.assertEqual(page_scan.shape_of(corners, 1200, 1000)[1], False)
        corners[1] += (30, 40)
        self.assertFalse(page_scan.level(corners))

    def test_the_paper_can_be_named(self):
        scan, props = self.picture(self.photo, paper="letter")
        self.assertEqual(props["paper"], "letter")
        self.assertAlmostEqual(scan.shape[0] / scan.shape[1], LETTER, delta=0.005)
        scan, props = self.picture(self.photo, paper="square")
        self.assertEqual(scan.shape[0], scan.shape[1])

    def test_uneven_light_and_a_shadow_come_off_and_ink_stays(self):
        photo, _ = laid(self.page, light=dim_side_and_shadow)
        path = self.save("shaded.png", photo)
        bare = blank(self.page)

        def paper_and_ink(look):
            scan, props = self.picture(path, look=look)
            self.assertTrue(props["page_found"])
            scan = cv2.resize(scan, (self.page.shape[1], self.page.shape[0]), interpolation=cv2.INTER_AREA)
            gray = scan if scan.ndim == 2 else cv2.cvtColor(scan, cv2.COLOR_BGR2GRAY)
            edge = np.zeros_like(bare)
            edge[8:-8, 8:-8] = True
            ink = cv2.erode((cv2.cvtColor(self.page, cv2.COLOR_BGR2GRAY) < 100).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            return gray[bare & edge], gray[ink & edge], scan

        paper, ink, _ = paper_and_ink("original")
        self.assertGreater(int(np.percentile(paper, 99)) - int(np.percentile(paper, 1)), 70)     # as photographed
        for look in ("clean", "gray", "black-and-white"):
            with self.subTest(look=look):
                paper, ink, scan = paper_and_ink(look)
                self.assertGreater(int(np.percentile(paper, 1)), 244)
                self.assertLess(int(np.percentile(ink, 90)), 90)
        self.assertEqual(scan.ndim, 2)
        self.assertLess(float(((scan > 64) & (scan < 192)).mean()), 0.03)                          # ink and paper only

    def test_a_printed_box_and_a_grey_band_are_not_taken_for_shadows(self):
        page = written(blocks=True)
        photo, _ = laid(page, light=dim_side_and_shadow)
        scan, props = self.picture(self.save("blocks.png", photo))
        scan = cv2.resize(scan, (page.shape[1], page.shape[0]), interpolation=cv2.INTER_AREA).astype(int)
        top, left, right = page.shape[0] // 7, page.shape[1] // 10, page.shape[1] - page.shape[1] // 10
        red = scan[top + 20:top + 90, left + 20:left + 140].reshape(-1, 3).mean(0)
        grey = scan[top + 20:top + 90, left + 240:right - 20].reshape(-1, 3)
        self.assertGreater(red[2] - red[1], 120)
        self.assertLess(red[1], 80)
        self.assertLess(float(grey.mean()), 205)                    # still a grey band, not white paper
        self.assertGreater(float(grey.mean()), 140)
        self.assertLess(float(grey.mean(1).std()), 6)               # and one grey from the light end to the dark end
        self.assertLess(float(np.abs(grey - grey.mean(1, keepdims=True)).max()), 12)     # without a colour of its own

    def test_coloured_paper_keeps_its_colour_and_lamp_light_does_not(self):
        yellow = written(paper=(120, 225, 240))
        photo, _ = laid(yellow, table=(50, 50, 55))
        scan, _ = self.picture(self.save("yellow.png", photo))
        paper = scan[blank(cv2.resize(yellow, (scan.shape[1], scan.shape[0])))].mean(0)
        self.assertGreater(paper[2] - paper[0], 90)
        # Under a warm lamp white paper is a little yellow in the photo: that is the lamp.
        photo, _ = laid(self.page, table=(50, 50, 55), light=lambda seen: seen * np.array([0.82, 0.93, 1.0], np.float32))
        scan, _ = self.picture(self.save("lamp.png", photo))
        paper = scan[blank(cv2.resize(self.page, (scan.shape[1], scan.shape[0])))].astype(int)
        self.assertGreater(int(np.percentile(paper.min(1), 2)), 244)

    def test_original_only_flattens(self):
        scan, props = self.picture(self.photo, look="original")
        self.assertEqual(scan.ndim, 3)
        self.assertGreater(self.same_page(scan, self.page), 0.9)
        resized = cv2.resize(scan, (self.page.shape[1], self.page.shape[0]), interpolation=cv2.INTER_AREA)
        inner = (slice(10, -10), slice(10, -10))
        self.assertLess(float(np.abs(resized[inner].astype(int) - self.page[inner]).mean()), 9)

    def test_corners_can_be_given(self):
        text = ";".join(f"{x:.2f},{y:.2f}" for x, y in self.corners)
        parts = ";".join(f"{x / 900:.5f},{y / 1200:.5f}" for x, y in self.corners)
        in_dots, props = self.picture(self.photo, corners=text)
        in_parts, _ = self.picture(self.photo, corners=parts)
        self.assertTrue(props["page_found"])
        self.assertLess(self.off(props["corners"], self.corners), 0.0005)
        self.assertEqual(in_dots.shape, in_parts.shape)
        self.assertLess(float(np.abs(in_dots.astype(int) - in_parts).mean()), 1.0)
        self.assertGreater(self.same_page(in_dots, self.page), 0.9)
        # Starting at another corner turns the scan, which is how a page photographed upside down is put right.
        turned = ";".join(f"{x:.2f},{y:.2f}" for x, y in np.roll(self.corners, 2, 0))
        upside_down, _ = self.picture(self.photo, corners=turned)
        self.assertLess(float(np.abs(cv2.rotate(upside_down, cv2.ROTATE_180).astype(int) - in_dots).mean()), 1.0)

    def test_full_frame_corners_keep_the_last_row_and_column(self):
        photo = np.full((100, 100, 3), 51, np.uint8)
        path = self.save("square.png", photo)
        scan, _ = self.picture(path, corners="0,0;1,0;1,1;0,1", look="original")
        np.testing.assert_array_equal(scan, photo)

    def test_a_single_row_without_a_page_is_returned_whole(self):
        strip = np.full((1, 80, 3), 70, np.uint8)
        scan, props = self.picture(self.save("strip.png", strip), look="original")
        self.assertFalse(props["page_found"])
        np.testing.assert_array_equal(scan, strip)

    def test_corners_that_are_not_a_page_are_refused_with_advice(self):
        for text in ("10,10;200,10;200,300", "10,10;200,10;abc,300;10,300", "10,10;200,300;200,10;10,300",
                     "10,10;10,10;10,10;10,10", "nan,0;1,0;1,1;0,1"):
            with self.subTest(corners=text):
                error = self.scan(self.photo, corners=text)
                self.assertEqual(error["code"], "input.invalid")
                self.assertIn("corners", error["message"])
                self.assertIn("clockwise from the top left", error["fix"])
        self.assertEqual(self.scan(self.photo, look="sepia")["code"], "input.invalid")
        self.assertEqual(self.scan(self.photo, paper="a5")["code"], "input.invalid")

    def test_a_photo_without_a_page_comes_back_whole_with_a_note(self):
        landscape = os.path.join(FIXTURES, "image", "landscape.png")
        before = cv2.imread(landscape)
        scan, props = self.picture(landscape, look="original")
        self.assertFalse(props["page_found"])
        self.assertIn("No page was found", props["warnings"][0])
        np.testing.assert_array_equal(scan, before)
        # A plain table, and a page that already fills the photo, as a flatbed scanner gives it.
        table, _ = laid(self.page, fill=1e-6)
        self.assertFalse(self.picture(self.save("table.png", table))[1]["page_found"])
        scan, props = self.picture(self.save("flatbed.png", self.page), look="original")
        self.assertFalse(props["page_found"])
        np.testing.assert_array_equal(scan, self.page)

    def test_a_page_that_runs_out_of_the_photo_is_scanned_as_far_as_it_shows(self):
        photo, corners = laid(self.page, fill=0.55, move=(0.0, 0.3), tilt=0.1, turn=4)
        self.assertGreater(float(corners[:, 1].max()), 1200 + 100)          # the bottom of the page is out of sight
        scan, props = self.picture(self.save("cut.png", photo))
        self.assertTrue(props["page_found"])
        self.assertIn("runs out of the photo", props["warnings"][0])
        found = np.array(props["corners"])
        self.assertLess(float(np.abs(found[:2] - corners[:2]).max()), 6)    # the top corners are those of the page
        self.assertGreater(float(found[2:, 1].min()), 1190)                 # and it ends where the photo ends
        table = scan[..., 2].astype(int) - scan[..., 0] > 40
        self.assertLess(float(table.mean()), 0.002)                         # nothing of the brown table is in the scan

    def test_a_corner_outside_the_photo_is_worked_out_from_the_sides(self):
        spots = (lambda scan: scan[2, 2], lambda scan: scan[2, -3], lambda scan: scan[-3, -3], lambda scan: scan[-3, 2])
        for number, case in enumerate((dict(turn=35, move=(0.2, 0.0), fill=0.45), dict(turn=-35, move=(-0.15, 0.1), fill=0.45))):
            with self.subTest(**case):
                photo, corners = laid(self.page, **case)
                gone = (corners[:, 0] < 0) | (corners[:, 0] > 900)
                self.assertEqual(int(gone.sum()), 1)
                self.assertGreater(float(np.abs(corners[gone][0, 0] - 450)), 450 + 150)      # far out of sight
                scan, props = self.picture(self.save(f"corner{number}.png", photo), look="original")
                found = np.array(props["corners"])
                by = min(range(4), key=lambda by: self.off(np.roll(found, by, 0), corners))
                self.assertLess(self.off(np.roll(found, by, 0), corners), 0.004)
                self.assertEqual(props["paper"], "a4")
                self.assertIn("outside the photo", props["warnings"][0])
                # What was not in the photo is white, and the paper that was keeps the tone it has in the photo.
                at = (int(np.flatnonzero(gone)[0]) - by) % 4
                self.assertEqual(spots[at](scan).tolist(), [255, 255, 255])
                self.assertLess(int(spots[(at + 2) % 4](scan).max()), 254)

    def test_a_page_ends_at_the_rim_only_where_paper_reaches_it(self):
        gray = np.full((300, 200), 90, np.float32)
        gray[25:, 30:170] = 235
        corners = np.array([[30, 0], [170, 0], [170, 299], [30, 299]], np.float64)
        rims = [True, False, True, False]
        self.assertFalse(page_scan._runs_out(gray, corners, rims, 1, 100.0))        # the table shows above the page
        gray[:25, 30:170] = 235
        self.assertTrue(page_scan._runs_out(gray, corners, rims, 1, 100.0))

    def test_a_small_table_keeps_a_page_at_the_rim_from_being_guessed(self):
        # The table shows on three sides only, and nothing says where the page ends on the fourth: it is the rim.
        photo, corners = laid(self.page, fill=0.6, move=(0.0, 0.22), tilt=0.0, turn=0)
        scan, props = self.picture(self.save("rim.png", photo))
        self.assertTrue(props["page_found"])
        self.assertLess(float(np.abs(np.array(props["corners"])[:2] - corners[:2]).max()), 6)

    def test_sixteen_bits_a_colour_profile_and_see_through_parts(self):
        photo = cv2.imread(self.photo)
        deep = self.save("deep.png", photo.astype(np.uint16) * 257)
        scan, props = self.picture(deep)
        self.assertEqual(scan.dtype, np.uint16)
        eight, _ = self.picture(self.photo)
        self.assertLess(float(np.abs(scan.astype(int) // 257 - eight).mean()), 1.0)
        icc = b"\0" * 16 + b"RGB " + b"\0" * 108
        tagged = os.path.join(self.dir, "tagged.png")
        photos.write(tagged, photo, icc)
        with open(self.scan(tagged)["path"], "rb") as f:
            self.assertEqual(photos.profile(f.read()), icc)
        clear = np.dstack([photo, np.full(photo.shape[:2], 255, np.uint8)])
        clear[:40, :, 3] = 0
        scan, props = self.picture(self.save("clear.png", clear))
        self.assertEqual(scan.shape[2], 3)
        self.assertTrue(any("see-through" in warning for warning in props["warnings"]))

    def test_a_photo_turned_by_the_phone_is_read_upright(self):
        # Phones store a photo taken upright as a wide picture with a note to turn it.
        photo = cv2.imread(self.photo)
        sideways = cv2.rotate(photo, cv2.ROTATE_90_COUNTERCLOCKWISE)
        done, data = cv2.imencode(".jpg", sideways, [cv2.IMWRITE_JPEG_QUALITY, 95])
        self.assertTrue(done)
        exif = (b"Exif\0\0MM\0*\0\0\0\x08\0\x01\x01\x12\0\x03\0\0\0\x01\0\x06\0\0\0\0\0\0")
        data = data.tobytes()
        path = os.path.join(self.dir, "phone.jpg")
        with open(path, "wb") as f:
            f.write(data[:2] + b"\xff\xe1" + (len(exif) + 2).to_bytes(2, "big") + exif + data[2:])
        scan, props = self.picture(path)
        self.assertEqual(props["paper"], "a4")
        self.assertGreater(scan.shape[0], scan.shape[1])
        self.assertGreater(self.same_page(scan, self.page), 0.9)

    def test_the_same_photo_gives_the_same_scan(self):
        first, second = self.scan(self.photo), self.scan(self.photo)
        with open(first["path"], "rb") as one, open(second["path"], "rb") as two:
            self.assertEqual(one.read(), two.read())
        self.assertEqual(first["props"], second["props"])

    def test_files_that_are_not_photos_are_reported(self):
        self.assertEqual(self.scan(os.path.join(self.dir, "gone.png"))["code"], "input.unreadable")
        self.assertEqual(self.scan(os.path.join(FIXTURES, "text", "sample.txt"))["code"], "input.unreadable")
        hdr = self.save("float.tiff", np.full((64, 64, 3), 0.5, np.float32))
        self.assertEqual(self.scan(hdr)["code"], "input.unsuitable")

    def test_the_fixture_is_a_page_that_is_found(self):
        scan, props = self.picture(os.path.join(FIXTURES, "image", "page-photo.jpg"))
        self.assertTrue(props["page_found"])
        self.assertEqual(props["paper"], "a4")
        self.assertNotIn("warnings", props)


if __name__ == "__main__":
    unittest.main()
