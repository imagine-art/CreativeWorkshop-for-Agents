"""Tests for image.geometry.separate-photos. The scans are drawn here, so where every photo lies is known."""
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import unittest
import unittest.mock
import zipfile
import zlib

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE = os.path.join(os.path.dirname(HERE), "src")
FIXTURE = os.path.join(HERE, "..", "..", "..", "conformance", "fixtures", "image", "flatbed-scan.jpg")
sys.path.insert(0, SOURCE)
import separate  # noqa: E402

WHITE, GRAY, BLACK, BLUE = (246, 246, 244), (190, 190, 188), (24, 24, 26), (160, 110, 60)
SIZE = (900, 1200)


def scene(kind, wide, high, seed=0):
    """A picture to be the photo."""
    rng = np.random.default_rng(seed)
    y = np.mgrid[0:high, 0:wide][0].astype(np.float32)
    if kind == "day":                           # a coloured sky, hills and a house
        picture = np.stack([200 - 90 * y / high, 150 + 40 * y / high, 90 + 120 * y / high], axis=2).astype(np.uint8)
        cv2.circle(picture, (int(wide * 0.72), int(high * 0.28)), max(4, high // 7), (90, 220, 255), -1, cv2.LINE_AA)
        hills = np.array([[0, high * 0.7], [wide * 0.3, high * 0.5], [wide * 0.6, high * 0.72], [wide * 0.85, high * 0.55],
                          [wide, high * 0.68], [wide, high], [0, high]], np.int32)
        cv2.fillPoly(picture, [hills], (60, 110, 50), cv2.LINE_AA)
        cv2.rectangle(picture, (wide // 8, int(high * 0.62)), (wide // 3, int(high * 0.9)), (40, 60, 150), -1, cv2.LINE_AA)
    elif kind == "night":                       # nearly as dark as a black lid
        picture = np.full((high, wide, 3), (28, 18, 12), np.uint8)
        for _ in range(40):
            cv2.circle(picture, (int(rng.integers(0, wide)), int(rng.integers(0, high // 2))), 1, (230, 230, 230), -1)
        cv2.rectangle(picture, (wide // 5, high // 2), (wide // 2, high), (18, 14, 10), -1)
        cv2.circle(picture, (int(wide * 0.75), int(high * 0.3)), max(3, high // 10), (200, 220, 235), -1, cv2.LINE_AA)
    elif kind == "snow":                        # nearly as light as a white lid
        picture = np.full((high, wide, 3), 244, np.uint8)
        far = np.array([[0, high * 0.55], [wide * 0.4, high * 0.35], [wide * 0.7, high * 0.5], [wide, high * 0.4],
                        [wide, high * 0.62], [0, high * 0.66]], np.int32)
        cv2.fillPoly(picture, [far], (225, 215, 205), cv2.LINE_AA)
        cv2.circle(picture, (int(wide * 0.45), int(high * 0.7)), max(4, high // 9), (60, 60, 190), -1, cv2.LINE_AA)
    elif kind == "stripes":                     # a hard straight line from edge to edge, like a horizon
        picture = np.zeros((high, wide, 3), np.uint8)
        picture[:high // 2] = (190, 120, 60)
        picture[high // 2:] = (60, 90, 40)
        cv2.circle(picture, (wide // 3, high // 3), max(3, high // 8), (240, 240, 250), -1, cv2.LINE_AA)
    else:                                       # one flat colour
        picture = np.full((high, wide, 3), kind, np.uint8)
    return np.clip(picture.astype(np.float32) + rng.normal(0, 2.0, picture.shape), 0, 255).astype(np.uint8)


def lid(size=SIZE, colour=WHITE, seed=0, shade=4.0, dust=20):
    """The inside of a scanner lid: nearly even, a little darker towards one side, with grain and specks of dust."""
    rng = np.random.default_rng(seed)
    wide, high = size
    y, x = np.mgrid[0:high, 0:wide].astype(np.float32)
    sheet = np.ones((high, wide, 3), np.float32) * np.array(colour, np.float32)
    sheet -= shade * (x / wide + 0.5 * y / high)[..., None]
    sheet = np.clip(sheet + rng.normal(0, 1.5, sheet.shape), 0, 255).astype(np.uint8)
    for _ in range(dust):
        tone = int(rng.integers(60, 200)) if sum(colour) > 380 else int(rng.integers(90, 230))
        cv2.circle(sheet, (int(rng.integers(0, wide)), int(rng.integers(0, high))), int(rng.integers(1, 3)),
                   (tone, tone, tone), -1, cv2.LINE_AA)
    return sheet


def corners_of(centre, size, turn):
    """The four corners of a photo, clockwise from its top left as it lies turned by `turn` degrees."""
    across = np.array([math.cos(math.radians(turn)), math.sin(math.radians(turn))])
    down = np.array([-across[1], across[0]])
    half, c = np.array(size, np.float64) / 2, np.array(centre, np.float64)
    return np.array([c - across * half[0] - down * half[1], c + across * half[0] - down * half[1],
                     c + across * half[0] + down * half[1], c - across * half[0] + down * half[1]])


def lay(sheet, picture, centre, turn=0.0, rim=0, shadow=0.35):
    """Put a photo on the glass and give its corners. rim: pixels of white paper around the picture.

    It is drawn twice as large and made smaller, so that its edges fall between pixels as they do in a scan.
    Places are counted from the corner of the first pixel, and OpenCV counts from its middle."""
    if rim:
        picture = cv2.copyMakeBorder(picture, rim, rim, rim, rim, cv2.BORDER_CONSTANT, value=(251, 251, 250))
    high, wide = picture.shape[:2]
    where = corners_of(centre, (wide, high), turn)
    big, small = (sheet.shape[1] * 2, sheet.shape[0] * 2), (sheet.shape[1], sheet.shape[0])
    matrix = cv2.getAffineTransform(np.float32([[0, 0], [wide, 0], [wide, high]]) - 0.5,
                                    (where[:3] * 2 - 0.5).astype(np.float32))
    laid = cv2.resize(cv2.warpAffine(picture, matrix, big, flags=cv2.INTER_CUBIC), small,
                      interpolation=cv2.INTER_AREA).astype(np.float32)
    cover = cv2.resize(cv2.warpAffine(np.full((high, wide), 255, np.uint8), matrix, big), small,
                       interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    if shadow:                                  # the lamp lights from one side: a thin shadow lies along two edges
        shifted = cv2.warpAffine(cover, np.float32([[1, 0, 2.0], [0, 1, 2.5]]), small)
        dark = cv2.GaussianBlur(np.clip(shifted - cover, 0, 1), (0, 0), 1.2)
        sheet[:] = np.clip(sheet.astype(np.float32) * (1 - shadow * dark[..., None] * 1.8), 0, 255).astype(np.uint8)
    sheet[:] = np.clip(sheet.astype(np.float32) * (1 - cover[..., None]) + laid, 0, 255).astype(np.uint8)
    return where


def scan(photos, size=SIZE, colour=WHITE, seed=0, **more):
    """(the scan, the corners of each photo). photos: dicts of kind, size, centre, and turn, rim, shadow if wanted."""
    sheet = lid(size, colour, seed, **more)
    truth = []
    for number, photo in enumerate(photos):
        picture = scene(photo["kind"], *photo["size"], seed=seed * 100 + number)
        truth.append(lay(sheet, picture, photo["centre"], photo.get("turn", 0.0), photo.get("rim", 0),
                         photo.get("shadow", 0.35)))
    return cv2.GaussianBlur(sheet, (0, 0), 0.6), truth


def four(colour=WHITE, turns=(-4.0, 1.5, 7.0, -0.8), kinds=("day", "stripes", "night", "snow"), rim=0, shadow=0.35,
         gap=60, seed=0, size=(330, 450), **more):
    """Four photos in two rows, `gap` pixels of lid between their frames when they lie straight."""
    wide, high = size[0] + 2 * rim, size[1] + 2 * rim
    left, top = (SIZE[0] - 2 * wide - gap) / 2, (SIZE[1] - 2 * high - gap) / 2
    photos = [dict(kind=kinds[number], size=size, turn=turns[number], rim=rim, shadow=shadow,
                   centre=(left + wide / 2 + (number % 2) * (wide + gap), top + high / 2 + (number // 2) * (high + gap)))
              for number in range(4)]
    return scan(photos, colour=colour, seed=seed, **more)


def off(found, truth):
    """For each true photo, how far the worst corner of the photo found there lies from it. None if none was found."""
    errors = []
    for real in truth:
        best = None
        for guess in found:
            guess = np.asarray(guess, np.float64)
            if np.linalg.norm(guess.mean(axis=0) - real.mean(axis=0)) > 0.25 * np.linalg.norm(real[0] - real[2]):
                continue
            worst = min(max(np.linalg.norm(np.roll(guess, turn, axis=0) - real, axis=1)) for turn in range(4))
            best = worst if best is None else min(best, worst)
        errors.append(best)
    return errors


def chunk(kind, body):
    return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))


def profile():
    """A small colour profile for red, green and blue. Only its size and its name for the colours are read."""
    body = bytearray(132)
    body[0:4] = struct.pack(">I", 132)
    body[12:20] = b"mntrRGB "
    body[36:40] = b"acsp"
    return bytes(body)


class SeparatePhotos(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.dir = cls.folder.name
        cls.sheet, cls.truth = four()
        cls.path = cls.save("four.png", cls.sheet)

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    @classmethod
    def save(cls, name, picture, *settings):
        path = os.path.join(cls.dir, name)
        assert cv2.imwrite(path, picture, list(settings))
        return path

    def run_it(self, path, **settings):
        """The result of the utility as the adapter gives it, with the photos read from the archive."""
        out = tempfile.mkdtemp(dir=self.dir)
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "image.geometry.separate-photos@1", "inputs": {"image": {"path": path}},
            "settings": settings, "output_dir": out}}
        reply = json.loads(subprocess.run([sys.executable, "-I", os.path.join(SOURCE, "adapter.py")], text=True,
                                          input=json.dumps(request) + "\n", capture_output=True, check=True).stdout)
        if "error" in reply:
            return reply["error"]["data"]
        archive = reply["result"]["outputs"]["archive"]
        with zipfile.ZipFile(archive["path"]) as z:
            archive["names"] = z.namelist()
            archive["files"] = {name: z.read(name) for name in archive["names"]}
        archive["pixels"] = {name: cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
                             for name, data in archive["files"].items()}
        return archive

    def found(self, sheet, **settings):
        return separate.find(sheet, **settings)[0]

    def assertFound(self, sheet, truth, within=2.0, **settings):
        found = self.found(sheet, **settings)
        errors = off([photo["corners"] for photo in found], truth)
        self.assertEqual(len(found), len(truth), f"{len(found)} photos found, {len(truth)} lie there")
        self.assertTrue(all(error is not None and error <= within for error in errors), errors)
        return found

    # Where the photos are

    def test_every_photo_is_found_where_it_lies_and_by_how_much_it_is_turned(self):
        found = self.assertFound(self.sheet, self.truth, within=2.0)
        for photo, turn in zip(found, (-4.0, 1.5, 7.0, -0.8)):
            self.assertAlmostEqual(photo["turn"], turn, delta=0.1)
            self.assertEqual(photo["edges"], 4)

    def test_on_a_lid_of_any_tone(self):
        for name, colour in (("white", WHITE), ("gray", GRAY), ("black", BLACK), ("blue", BLUE)):
            with self.subTest(lid=name):
                self.assertFound(*four(colour))

    def test_however_far_a_photo_is_turned(self):
        for turn in (-44, -30, -12, -3, -0.4, 0, 0.4, 3, 12, 30, 44):
            with self.subTest(turn=turn):
                sheet, truth = scan([dict(kind="day", size=(360, 500), centre=(450, 600), turn=turn)])
                found = self.assertFound(sheet, truth)
                self.assertAlmostEqual(found[0]["turn"], turn, delta=0.1)

    def test_photos_come_in_reading_order(self):
        """Rows from the top, each from the left, also when the photos of a row do not lie level."""
        tones = [(40, 40, 200), (40, 200, 40), (200, 40, 40), (40, 200, 200), (200, 40, 200)]
        places = [(620, 240), (200, 200), (450, 900), (160, 640), (720, 660)]         # not in reading order
        sheet, _ = scan([dict(kind=tone, size=(220, 300), centre=place, turn=3.0) for tone, place in zip(tones, places)])
        found = self.found(sheet)
        seen = [tuple(int(v) for v in np.round(sheet[int(photo["centre"][1]), int(photo["centre"][0])] / 40) * 40)
                for photo in found]
        self.assertEqual(seen, [tones[1], tones[0], tones[3], tones[4], tones[2]])

    def test_the_white_rim_of_a_print_on_a_white_lid_belongs_to_it(self):
        """The paper is a shade lighter than the lid, far less than the picture differs from both."""
        sheet, truth = four(rim=18)
        self.assertFound(sheet, truth)
        # also where no shadow helps: the top and left of every photo here show by the paper alone
        sheet, truth = four(rim=18, shadow=0.0)
        self.assertFound(sheet, truth)

    def test_the_shadow_beside_a_photo_is_not_a_part_of_it(self):
        """The shadow is darker than the lid and begins before the paper does. The paper begins where the tone steps
        a second time."""
        kinds = ((200, 210, 220), (120, 130, 150), "day", "snow")
        for colour in (WHITE, GRAY):
            for shadow in (0.35, 0.7):
                with self.subTest(lid=colour[0], shadow=shadow):
                    sheet, truth = four(colour, shadow=shadow, turns=(0.0, 0.0, 2.0, -2.0), kinds=kinds)
                    self.assertFound(sheet, truth, within=1.5)

    def test_a_photo_as_dark_as_its_shadow_is_cut_where_the_shadow_begins(self):
        """Nothing tells the two apart there, so the cut may hold the shadow: three pixels here. The trim is for that."""
        dark = (70, 80, 60)
        sheet, truth = scan([dict(kind=dark, size=(400, 300), centre=(450, 400), shadow=0.7),
                             dict(kind=dark, size=(300, 400), centre=(450, 900), shadow=0.7, turn=3.0)])
        found = self.assertFound(sheet, truth, within=4.5)
        for photo, real in zip(found, truth):
            self.assertLessEqual(np.abs(np.array(photo["corners"])[0] - real[0]).max(), 0.5)       # no shadow there
            self.assertGreater(photo["size"][0], np.linalg.norm(real[1] - real[0]) + 1.5)       # the shadow is in it

    def test_photos_that_lie_close_together_come_apart(self):
        """The edge of one photo is looked for in the strip of lid before the next one, however narrow it is."""
        for colour in (WHITE, BLACK):
            for rim in (0, 18):
                for gap in (20, 30, 60):
                    with self.subTest(lid=colour[0], rim=rim, gap=gap):
                        sheet, truth = four(colour, rim=rim, gap=gap, turns=(0.0, 0.0, 0.0, 0.0))
                        self.assertFound(sheet, truth)

    def test_dust_in_the_strip_of_lid_between_two_photos(self):
        """A speck beside an edge makes the rough frame of a photo reach as far as the next photo. The edge is still
        looked for from a little outside that frame, and the tone of the lid there is the one most of it has."""
        for colour, seed in ((WHITE, 1), (WHITE, 4), (BLACK, 5)):
            with self.subTest(lid=colour[0], seed=seed):
                self.assertFound(*four(colour, gap=20, turns=(0.0, 0.0, 0.0, 0.0), dust=200, seed=seed))

    def test_a_dark_photo_on_a_dark_lid_with_dust_on_its_edge_stays_one_photo(self):
        """It shows by its outline alone, and the dust breaks the outline in two. The two pieces lie in each other's
        frames with no edge between them, so they are one photo."""
        found = self.assertFound(*four(BLACK, gap=20, turns=(0.0, 0.0, 0.0, 0.0), seed=1))
        self.assertEqual([photo["edges"] for photo in found], [4, 4, 4, 4])

    def test_a_small_photo_beside_a_large_one(self):
        sheet, truth = scan([dict(kind="day", size=(400, 560), centre=(260, 600)),
                             dict(kind="night", size=(240, 330), centre=(260 + 200 + 30 + 120, 485))], colour=BLACK)
        self.assertFound(sheet, truth)

    def test_a_photo_as_pale_as_the_lid_is_found_by_its_edges(self):
        """Snow on a white lid and a night sky on a black one: nothing of the picture stands out, only its outline."""
        for colour, kind in ((WHITE, "snow"), (BLACK, "night")):
            with self.subTest(lid=colour[0]):
                sheet, truth = scan([dict(kind=kind, size=(340, 460), centre=(250, 350), turn=2.0),
                                     dict(kind=kind, size=(340, 460), centre=(640, 380), turn=-3.0),
                                     dict(kind="day", size=(340, 460), centre=(450, 900), turn=1.0)], colour=colour)
                self.assertFound(sheet, truth, within=2.5)

    def test_the_lid_may_be_lit_unevenly(self):
        """Sixty shades darker towards one corner, as under a lid that a thick album holds up."""
        for colour in (WHITE, GRAY):
            with self.subTest(lid=colour[0]):
                sheet, truth = four(colour, shade=40.0)
                self.assertGreater(int(sheet[5, 5, 1]) - int(sheet[-5, -5, 1]), 50)
                self.assertFound(sheet, truth)

    def test_the_strip_of_the_scanner_where_the_glass_ends_is_not_a_photo(self):
        sheet = self.sheet.copy()
        sheet[:, :22] = (30, 30, 30)
        sheet[:14] = (205, 205, 205)
        self.assertFound(sheet, self.truth)
        # also with a photo pushed into that corner, which then hangs together with both strips
        sheet, truth = scan([dict(kind="day", size=(330, 450), centre=(22 + 165, 14 + 225)),
                             dict(kind="stripes", size=(330, 450), centre=(640, 800), turn=4.0)])
        sheet[:, :22] = (30, 30, 30)
        sheet[:14] = (205, 205, 205)
        found = self.found(sheet)
        self.assertEqual(len(found), 2)
        corner = np.array(found[0]["corners"])
        self.assertAlmostEqual(corner[:, 0].min(), 22, delta=3)
        self.assertAlmostEqual(corner[:, 1].min(), 14, delta=3)
        self.assertAlmostEqual(corner[:, 0].max(), 22 + 330, delta=3)

    def test_dust_and_small_scraps_are_left_out_and_smallest_says_how_small(self):
        sheet, truth = scan([dict(kind="day", size=(360, 500), centre=(300, 500), turn=3.0),
                             dict(kind="stripes", size=(50, 70), centre=(700, 300), turn=-5.0)], dust=60)
        self.assertEqual(len(self.found(sheet)), 1)                    # 70 pixels is under a tenth of the 900 across
        self.assertEqual(len(self.found(sheet, smallest=15)), 1)
        found = self.found(sheet, smallest=5)
        self.assertEqual(len(found), 2)
        self.assertTrue(all(error <= 2 for error in off([photo["corners"] for photo in found], truth)))

    def test_a_jpeg_scan(self):
        """A JPEG file stores each block of the lid to the nearest step, and an edge rings into the blocks it crosses."""
        for quality in (90, 75, 50):
            for colour in (WHITE, GRAY, BLACK):
                with self.subTest(quality=quality, lid=colour[0]):
                    sheet, truth = four(colour, rim=18 if colour == WHITE else 0)
                    data = cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, quality])[1]
                    steps = separate.blocks(data.tobytes())
                    self.assertGreater(steps[0], 0)
                    self.assertFound(cv2.imdecode(data, cv2.IMREAD_COLOR), truth, within=3.0, steps=steps)

    def test_a_jpeg_scan_of_photos_that_lie_close_together(self):
        """The breaks that the blocks leave in an outline are closed, but not through a speck of dust in the strip
        of lid between two photos: that would make one thing of the two."""
        sheet, truth = four(WHITE, rim=18, gap=20, turns=(0.0, 0.0, 0.0, 0.0))
        data = cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 80])[1]
        self.assertFound(cv2.imdecode(data, cv2.IMREAD_COLOR), truth, steps=separate.blocks(data.tobytes()))

    def test_the_steps_of_a_jpeg_file_are_read_from_its_tables(self):
        fine = separate.blocks(cv2.imencode(".jpg", self.sheet, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes())
        rough = separate.blocks(cv2.imencode(".jpg", self.sheet, [cv2.IMWRITE_JPEG_QUALITY, 40])[1].tobytes())
        self.assertLess(fine[0], rough[0])
        self.assertAlmostEqual(rough[0] * 255, 20 / 8, delta=0.01)      # the first number of the standard table at 40
        self.assertGreaterEqual(rough[1], rough[0])
        self.assertEqual(separate.blocks(cv2.imencode(".png", self.sheet)[1].tobytes()), (0.0, 0.0))
        self.assertEqual(separate.blocks(b"\xff\xd8\xff\xdb\x00\x05\x00"), (0.0, 0.0))          # cut short

    # What comes back

    def test_the_photos_come_back_straight_in_one_archive(self):
        result = self.run_it(self.path)
        props = result["props"]
        self.assertEqual(result["format"], "zip")
        self.assertEqual(props["count"], 4)
        self.assertEqual(result["names"], ["photo-01.png", "photo-02.png", "photo-03.png", "photo-04.png"])
        self.assertEqual(props["bytes"], os.path.getsize(result["path"]))
        self.assertNotIn("warnings", props)
        self.assertRegex(props["background"], r"^#f[0-9a-f]f[0-9a-f]f[0-9a-f]$")
        kinds = ("day", "stripes", "night", "snow")
        for number, (entry, turn) in enumerate(zip(props["photos"], (-4.0, 1.5, 7.0, -0.8))):
            with self.subTest(photo=entry["file"]):
                pixels = result["pixels"][entry["file"]]
                self.assertEqual((entry["width"], entry["height"]), (pixels.shape[1], pixels.shape[0]))
                self.assertAlmostEqual(entry["turned"], turn, delta=0.1)
                self.assertEqual(entry["edges_found"], 4)
                self.assertLessEqual(off([entry["corners"]], [self.truth[number]])[0], 2.0)
                # half a percent is trimmed from every edge by default
                self.assertAlmostEqual(entry["width"], 330 * 0.99, delta=2)
                self.assertAlmostEqual(entry["height"], 450 * 0.99, delta=2)
                # and it is the picture that was laid on the glass, upright again
                picture = scene(kinds[number], 330, 450, seed=number)
                inner = cv2.resize(picture[2:-2, 2:-2], (entry["width"], entry["height"]), interpolation=cv2.INTER_AREA)
                apart = np.abs(pixels.astype(np.float32) - cv2.GaussianBlur(inner, (0, 0), 0.8))
                self.assertLess(float(np.median(apart)), 3.0)
                self.assertLess(float(np.percentile(apart, 95)), 14.0)

    def test_no_lid_and_no_shadow_is_left_on_a_photo(self):
        """The rim of each cut is as the picture is there, not as the lid is."""
        result = self.run_it(self.save("flat.png", scan([dict(kind=(60, 90, 160), size=(400, 300), centre=(450, 400), turn=5.0),
                                                           dict(kind=(150, 60, 70), size=(300, 400), centre=(450, 900), turn=-9.0)])[0]))
        for name, tone in zip(result["names"], ((60, 90, 160), (150, 60, 70))):
            pixels = result["pixels"][name].astype(np.float32)
            edge = np.concatenate([pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]])
            self.assertLess(float(np.abs(edge - tone).max()), 14.0, name)

    def test_with_no_trim_a_photo_has_the_size_it_has_on_the_glass(self):
        result = self.run_it(self.path, trim=0)
        for entry in result["props"]["photos"]:
            self.assertAlmostEqual(entry["width"], 330, delta=1.5)
            self.assertAlmostEqual(entry["height"], 450, delta=1.5)
        more = self.run_it(self.path, trim=5)
        for entry in more["props"]["photos"]:
            self.assertAlmostEqual(entry["width"], 330 - 2 * 0.05 * 330, delta=2)
            self.assertAlmostEqual(entry["height"], 450 - 2 * 0.05 * 330, delta=2)

    def test_a_photo_that_lies_straight_is_cut_without_being_redrawn(self):
        """Its pixels are those of the scan, every one of them."""
        sheet, truth = scan([dict(kind="day", size=(360, 500), centre=(300, 400)),
                             dict(kind="stripes", size=(300, 420), centre=(660, 800))])
        result = self.run_it(self.save("straight.png", sheet), trim=0)
        for entry in result["props"]["photos"]:
            self.assertEqual(entry["turned"], 0.0)
            pixels = result["pixels"][entry["file"]]
            (left, top), _, (right, bottom), _ = [[int(math.floor(v + 0.5)) for v in corner] for corner in entry["corners"]]
            np.testing.assert_array_equal(pixels, sheet[top:bottom, left:right])

    def test_without_straightening_each_photo_is_cut_upright_as_it_lay(self):
        result = self.run_it(self.path, straighten=False, trim=0)
        for entry, real in zip(result["props"]["photos"], self.truth):
            self.assertEqual(entry["turned"], 0.0)
            wide, high = real[:, 0].max() - real[:, 0].min(), real[:, 1].max() - real[:, 1].min()
            self.assertAlmostEqual(entry["width"], wide, delta=2.5)
            self.assertAlmostEqual(entry["height"], high, delta=2.5)
            left, top = int(math.floor(real[:, 0].min() + 0.5)), int(math.floor(real[:, 1].min() + 0.5))
            pixels = result["pixels"][entry["file"]]
            held = self.sheet[top:top + pixels.shape[0], left:left + pixels.shape[1]]
            if held.shape == pixels.shape:                 # cut on the very same pixel: then it is the scan itself
                np.testing.assert_array_equal(pixels, held)

    def test_jpeg_gives_smaller_files(self):
        png, jpeg = self.run_it(self.path), self.run_it(self.path, format="jpeg")
        self.assertEqual(jpeg["names"], ["photo-01.jpg", "photo-02.jpg", "photo-03.jpg", "photo-04.jpg"])
        self.assertLess(jpeg["props"]["bytes"], png["props"]["bytes"] / 2)
        for name in jpeg["names"]:
            self.assertEqual(jpeg["files"][name][:2], b"\xff\xd8")
            apart = np.abs(jpeg["pixels"][name].astype(np.float32) - png["pixels"][name.replace(".jpg", ".png")])
            self.assertLess(float(apart.mean()), 2.5)

    def test_sixteen_bits_stay_sixteen_bits(self):
        deep = self.sheet.astype(np.uint16) * 257
        result = self.run_it(self.save("deep.png", deep))
        self.assertEqual(result["props"]["count"], 4)
        for pixels in result["pixels"].values():
            self.assertEqual(pixels.dtype, np.uint16)
        self.assertNotIn("warnings", result["props"])
        lower = self.run_it(self.save("deep.png", deep), format="jpeg")
        self.assertTrue(any("16 bits" in note for note in lower["props"]["warnings"]))

    def test_a_gray_scan_and_one_with_see_through_pixels(self):
        gray = self.run_it(self.save("gray.png", cv2.cvtColor(self.sheet, cv2.COLOR_BGR2GRAY)))
        self.assertEqual(gray["props"]["count"], 4)
        alpha = np.full(self.sheet.shape[:2], 255, np.uint8)
        alpha[:300] = 128
        clear = self.run_it(self.save("clear.png", np.dstack([self.sheet, alpha])))
        self.assertEqual(clear["props"]["count"], 4)
        self.assertEqual(clear["pixels"]["photo-01.png"].shape[2], 4)
        self.assertEqual(int(clear["pixels"]["photo-04.png"][..., 3].min()), 255)
        self.assertLess(int(clear["pixels"]["photo-01.png"][..., 3].min()), 255)

    def test_the_colour_profile_and_the_dots_per_inch_go_with_every_photo(self):
        data = cv2.imencode(".png", self.sheet)[1].tobytes()
        extra = chunk(b"iCCP", b"scan\0\0" + zlib.compress(profile())) + chunk(b"pHYs", struct.pack(">IIB", 5906, 5906, 1))
        path = os.path.join(self.dir, "tagged.png")
        with open(path, "wb") as f:
            f.write(data[:33] + extra + data[33:])
        for kind in ("png", "jpeg"):
            with self.subTest(format=kind):
                result = self.run_it(path, format=kind, trim=0)
                self.assertEqual(result["props"]["dpi"], [150.0, 150.0])
                for entry in result["props"]["photos"]:
                    self.assertAlmostEqual(entry["size_mm"][0], 330 / 150 * 25.4, delta=0.4)
                    self.assertAlmostEqual(entry["size_mm"][1], 450 / 150 * 25.4, delta=0.4)
                    data = result["files"][entry["file"]]
                    self.assertEqual(separate.resolution(data), (150.0, 150.0) if kind == "jpeg" else
                                     (5906 * 0.0254, 5906 * 0.0254))
                    sys.path.insert(0, SOURCE)
                    import photos
                    self.assertEqual(photos.profile(data), profile())
        plain = self.run_it(self.path)
        self.assertNotIn("dpi", plain["props"])
        self.assertNotIn("size_mm", plain["props"]["photos"][0])

    def test_the_dots_per_inch_of_a_jpeg_and_a_tiff_scan_are_read(self):
        jpeg = bytearray(cv2.imencode(".jpg", self.sheet[:64, :64])[1].tobytes())
        self.assertEqual(bytes(jpeg[6:11]), b"JFIF\0")
        jpeg[13:18] = struct.pack(">BHH", 1, 300, 300)
        self.assertEqual(separate.resolution(bytes(jpeg)), (300.0, 300.0))
        jpeg[13:18] = struct.pack(">BHH", 2, 118, 118)                  # dots per centimetre
        self.assertAlmostEqual(separate.resolution(bytes(jpeg))[0], 299.72, places=2)
        jpeg[13:18] = struct.pack(">BHH", 0, 1, 1)                      # no unit: only the shape of a pixel
        self.assertIsNone(separate.resolution(bytes(jpeg)))
        tiff = cv2.imencode(".tiff", self.sheet[:64, :64], [cv2.IMWRITE_TIFF_RESUNIT, 2, cv2.IMWRITE_TIFF_XDPI, 600,
                                                            cv2.IMWRITE_TIFF_YDPI, 600])[1].tobytes()
        self.assertEqual(separate.resolution(tiff), (600.0, 600.0))
        self.assertIsNone(separate.resolution(b"II*\0\xff\xff\xff\x7f"))
        self.assertIsNone(separate.resolution(b"not a picture"))

    def test_the_same_scan_gives_the_same_archive(self):
        first, second = self.run_it(self.path), self.run_it(self.path)
        with open(first["path"], "rb") as a, open(second["path"], "rb") as b:
            self.assertEqual(a.read(), b.read())
        with zipfile.ZipFile(first["path"]) as z:
            self.assertEqual({item.date_time for item in z.infolist()}, {(1980, 1, 1, 0, 0, 0)})

    # What is not a scan of separate photos

    def test_a_photo_that_fills_the_scan_comes_back_whole_with_a_note(self):
        picture = scene("day", *SIZE)
        result = self.run_it(self.save("full.png", picture))
        self.assertEqual(result["props"]["count"], 0)
        self.assertEqual(result["names"], ["photo-01.png"])
        np.testing.assert_array_equal(result["pixels"]["photo-01.png"], picture)
        self.assertIn("kept whole", result["props"]["warnings"][0])

    def test_an_empty_lid_comes_back_whole_with_a_note(self):
        empty = lid()
        result = self.run_it(self.save("empty.png", empty))
        self.assertEqual(result["props"]["count"], 0)
        np.testing.assert_array_equal(result["pixels"]["photo-01.png"], empty)
        self.assertIn("kept whole", result["props"]["warnings"][0])

    def test_two_photos_that_touch_are_said_to(self):
        sheet, _ = scan([dict(kind="day", size=(330, 450), centre=(300, 500)),
                         dict(kind="stripes", size=(240, 320), centre=(300 + 165 + 120, 440))])
        result = self.run_it(self.save("touch.png", sheet))
        self.assertEqual(result["props"]["count"], 1)
        self.assertTrue(any("touch" in note and "photo-01.png" in note for note in result["props"]["warnings"]))

    def test_a_photo_half_off_the_glass_is_cut_where_the_scan_ends(self):
        sheet, truth = scan([dict(kind="day", size=(400, 560), centre=(150, 500), turn=0.0),
                             dict(kind="stripes", size=(300, 400), centre=(650, 700), turn=5.0)])
        result = self.run_it(self.save("off.png", sheet), trim=0)
        self.assertEqual(result["props"]["count"], 2)
        first = result["props"]["photos"][0]
        self.assertAlmostEqual(first["width"], 350, delta=3)           # what shows of its 400 pixels
        self.assertAlmostEqual(first["height"], 560, delta=3)
        self.assertLessEqual(off([result["props"]["photos"][1]["corners"]], [truth[1]])[0], 2.0)

    def test_a_thing_without_straight_edges_is_cut_by_its_frame_and_said_to(self):
        """A round print has no edge that a line could follow."""
        sheet = lid()
        cv2.circle(sheet, (450, 500), 200, (60, 110, 170), -1, cv2.LINE_AA)
        result = self.run_it(self.save("round.png", cv2.GaussianBlur(sheet, (0, 0), 0.6)), trim=0)
        self.assertEqual(result["props"]["count"], 1)
        entry = result["props"]["photos"][0]
        self.assertLess(entry["edges_found"], 2)
        self.assertAlmostEqual(entry["width"], 400, delta=6)
        self.assertAlmostEqual(entry["height"], 400, delta=6)
        self.assertTrue(any("Check for a missing rim" in note for note in result["props"]["warnings"]))

    def test_background_says_which_tone_is_the_lid_when_photos_cover_the_sides(self):
        """Dark prints pushed against every side of the glass: most of what shows along the sides is photo, not lid."""
        sheet = lid()
        for centre, size in (((450, 90), (900, 180)), ((450, 1110), (900, 180)), ((90, 600), (180, 760)),
                             ((810, 600), (180, 760))):
            lay(sheet, scene((45, 40, 38), *size), centre, shadow=0.0)
        middle = lay(sheet, scene("day", 300, 400), (450, 600), 3.0)
        sheet = cv2.GaussianBlur(sheet, (0, 0), 0.6)
        wrong = off([photo["corners"] for photo in self.found(sheet)], [middle])[0]
        self.assertTrue(wrong is None or wrong > 20, wrong)            # the dark tone is taken for the lid
        found = self.found(sheet, want="light")
        self.assertEqual(len(found), 5)
        self.assertLessEqual(off([photo["corners"] for photo in found], [middle])[0], 1.0)

    def test_what_is_wrong_is_said(self):
        missing = self.run_it(os.path.join(self.dir, "nowhere.png"))
        self.assertEqual(missing["code"], "input.unreadable")
        text = os.path.join(self.dir, "text.png")
        with open(text, "w", encoding="utf-8") as f:
            f.write("not a picture")
        self.assertEqual(self.run_it(text)["code"], "input.unreadable")
        small = self.run_it(self.save("small.png", self.sheet[:40, :40]))
        self.assertEqual(small["code"], "input.unsuitable")
        self.assertIn("40 by 40", small["message"])
        for settings in ({"background": "green"}, {"format": "webp"}, {"straighten": "yes"}, {"trim": -1}, {"trim": 11},
                         {"smallest": 1}, {"smallest": 95}, {"trim": "a lot"}):
            with self.subTest(settings=settings):
                reply = self.run_it(self.path, **settings)
                self.assertEqual(reply["code"], "input.invalid")
                self.assertIn(next(iter(settings)), reply["message"])

    def test_a_scan_with_too_many_pixels_is_refused_before_it_is_searched(self):
        with unittest.mock.patch.object(separate, "SIZES", (64, 500_000)):
            with self.assertRaises(separate.Unsuitable) as caught:
                separate.separate(self.path, {}, self.dir)
        self.assertIn("lower resolution", str(caught.exception))

    def test_a_scan_with_more_photos_than_one_archive_holds_is_refused(self):
        """Cutting the first sixty and leaving the rest would give an archive with photos missing and no word of it."""
        photos = [dict(kind="day", size=(56, 70), centre=(70 + 84 * (number % 10), 80 + 104 * (number // 10)))
                  for number in range(separate.MOST + 2)]
        sheet, truth = scan(photos[:separate.MOST], dust=0)
        self.assertEqual(len(self.found(sheet, smallest=4)), separate.MOST)          # as many as it holds: all of them
        many = self.run_it(self.save("many.png", scan(photos, dust=0)[0]), smallest=4)
        self.assertEqual(many["code"], "input.unsuitable")
        self.assertIn(f"{separate.MOST + 2} photos", many["message"])
        self.assertIn("fewer photos", many["fix"])
        with unittest.mock.patch.object(separate, "MOST", 3):                       # the same on the example scan
            with self.assertRaises(separate.Unsuitable) as caught:
                separate.separate(FIXTURE, {}, self.dir)
        self.assertIn("4 photos", str(caught.exception))
        with unittest.mock.patch.object(separate, "MOST", 4):
            self.assertEqual(separate.separate(FIXTURE, {}, tempfile.mkdtemp(dir=self.dir))["props"]["count"], 4)

    def test_the_example_scan(self):
        result = self.run_it(FIXTURE)
        self.assertEqual(result["props"]["count"], 4)
        self.assertNotIn("warnings", result["props"])
        self.assertTrue(all(entry["edges_found"] == 4 for entry in result["props"]["photos"]))
        self.assertEqual(result["props"]["dpi"], [150.0, 150.0])


if __name__ == "__main__":
    unittest.main()
