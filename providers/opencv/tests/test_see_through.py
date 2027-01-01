"""See-through pictures: nothing that is hidden under transparency may show up in a result."""
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ADAPTER = os.path.join(os.path.dirname(HERE), "src", "adapter.py")
sys.path.insert(0, os.path.dirname(ADAPTER))
import photos  # noqa: E402

COLOUR = (200, 20, 10)          # blue, green, red
WHITE = (255, 255, 255)


def png(rows, depth, kind, *notes):
    """A PNG from the bytes of its rows, with notes such as (b"tRNS", ...) before the pixels."""
    wide = len(rows[0]) * 8 // (depth * {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}[kind])
    parts = [(b"IHDR", struct.pack(">IIBBBBB", wide, len(rows), depth, kind, 0, 0, 0)), *notes,
             (b"IDAT", zlib.compress(b"".join(b"\0" + row for row in rows))), (b"IEND", b"")]
    return b"\x89PNG\r\n\x1a\n" + b"".join(
        struct.pack(">I", len(body)) + name + body + struct.pack(">I", zlib.crc32(name + body)) for name, body in parts)


def exif(turn, order=">"):
    return ({">": b"MM\0*", "<": b"II*\0"}[order] + struct.pack(order + "IHHHI", 8, 1, 0x0112, 3, 1)
            + struct.pack(order + "HH", turn, 0) + b"\0" * 4)


def tiff(pixels, kind, deep=False):
    """One row of RGBA. The kind of its fourth channel: 0 unknown, 1 colours darkened by it already, 2 colours as they are."""
    size, count = (2, 11) if deep else (1, 11)
    raw = b"".join(struct.pack("<4H" if deep else "<4B", *pixel) for pixel in pixels)
    depths = 8 + 2 + count * 12 + 4
    tags = ((256, 3, 1, len(pixels)), (257, 3, 1, 1), (258, 3, 4, depths), (259, 3, 1, 1), (262, 3, 1, 2),
            (273, 4, 1, depths + 8), (274, 3, 1, 1), (277, 3, 1, 4), (278, 3, 1, 1), (279, 4, 1, len(raw)), (338, 3, 1, kind))
    return (b"II*\0" + struct.pack("<IH", 8, count) + b"".join(struct.pack("<HHII", *tag) for tag in tags) + b"\0" * 4
            + struct.pack("<4H", *[8 * size] * 4) + raw)


def bmp(pixels):
    """One row of BGRA with a header that promises transparency."""
    raw = b"".join(bytes(pixel) for pixel in pixels)
    header = struct.pack("<IiiHHIIiiII", 108, len(pixels), 1, 1, 32, 3, len(raw), 0, 0, 0, 0)
    header += struct.pack("<4I", 0xFF0000, 0xFF00, 0xFF, 0xFF000000) + b"BGRs" + b"\0" * 48
    return b"BM" + struct.pack("<IHHI", 14 + len(header) + len(raw), 0, 0, 14 + len(header)) + header + raw


def rounded(picture, radius):
    """A window with round corners, black where nothing is, as a capture has them."""
    high, wide = picture.shape[:2]
    cover, r = np.zeros((high, wide), np.uint8), radius
    cv2.rectangle(cover, (r, 0), (wide - r - 1, high - 1), 255, -1)
    cv2.rectangle(cover, (0, r), (wide - 1, high - r - 1), 255, -1)
    for centre in ((r, r), (wide - r - 1, r), (r, high - r - 1), (wide - r - 1, high - r - 1)):
        cv2.circle(cover, centre, r, 255, -1, cv2.LINE_AA)
    return np.dstack([np.where(cover[..., None] > 0, picture, 0).astype(np.uint8), cover])


class SeeThrough(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = folder.name

    def save(self, name, picture):
        path = os.path.join(self.dir, name)
        data = picture if isinstance(picture, bytes) else cv2.imencode(os.path.splitext(name)[1], picture)[1].tobytes()
        with open(path, "wb") as file:
            file.write(data)
        return path

    def run_on(self, capability, first, following=None, **settings):
        inputs = {"image": {"path": first}, **({"following": {"path": following}} if following else {})}
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": capability + "@1", "inputs": inputs, "settings": settings,
            "output_dir": tempfile.mkdtemp(dir=self.dir)}}
        reply = json.loads(subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=json.dumps(request) + "\n",
                                          capture_output=True, text=True, encoding="utf-8", check=True).stdout)
        self.assertIn("result", reply, reply)
        return cv2.imread(reply["result"]["outputs"]["image"]["path"], cv2.IMREAD_UNCHANGED)

    @staticmethod
    def scene(wide, high, seed=3):
        random = np.random.default_rng(seed)
        picture = cv2.resize(random.integers(60, 200, (12, 24, 3), np.uint8), (wide, high), interpolation=cv2.INTER_CUBIC)
        for x, y, size, *color in random.integers(0, (wide, high, 30, 255, 255, 255), (700, 6)).tolist():
            cv2.rectangle(picture, (x, y), (x + size + 4, y + size // 2 + 4), color, -1)
        return picture

    def test_every_way_a_file_can_be_see_through(self):
        red_first = bytes(COLOUR[::-1])
        three = 3
        files = {
            "colour.png": png([b"\0\0\0\0" * three + (red_first + b"\xff") * three] * 4, 8, 6),
            "deep.png": png([b"\0" * 8 * three + b"".join(struct.pack(">H", v * 257) for v in (*red_first, 255)) * three]
                            * 4, 16, 6),
            "palette.png": png([bytes([0] * three + [1] * three)] * 4, 8, 3, (b"PLTE", b"\0\0\0" + red_first),
                               (b"tRNS", b"\0\xff")),
            "one-colour.png": png([b"\0\0\0" * three + red_first * three] * 4, 8, 2, (b"tRNS", b"\0" * 6)),
        }
        flat = np.zeros((4, 6, 4), np.uint8)
        flat[:, 3:] = (*COLOUR, 255)
        files["picture.tiff"] = cv2.imencode(".tiff", flat)[1].tobytes()
        files["picture.webp"] = cv2.imencode(".webp", flat, [cv2.IMWRITE_WEBP_QUALITY, 101])[1].tobytes()
        for name, data in files.items():
            with self.subTest(name):
                picture = photos.read(self.save(name, data))[0]
                self.assertEqual(picture.shape, (4, 6, 3))
                self.assertTrue((picture[:, :3] == WHITE).all() and (picture[:, 3:] == COLOUR).all(), picture[0])

    def test_grey_files_can_be_see_through_too(self):
        two = png([b"\0\0" * 3 + b"\x5a\xff" * 3] * 4, 8, 4)
        one = png([b"\0" * 3 + b"\x5a" * 3] * 4, 8, 0, (b"tRNS", b"\0\0"))
        bits = png([b"\x0f"] * 4, 1, 0, (b"tRNS", b"\0\1"))                 # black, then see-through white
        for name, data, left, right in (("two", two, 255, 90), ("one", one, 255, 90), ("bits", bits, 0, 255)):
            with self.subTest(name):
                path = self.save(name + ".png", data)
                picture = photos.read(path)[0]
                middle = picture.shape[1] // 2
                self.assertTrue((picture[:, :middle] == left).all() and (picture[:, middle:] == right).all(), picture[0])
        self.assertEqual(photos.read(os.path.join(self.dir, "bits.png"), see_through=True)[0][0, :, 3].tolist(),
                         [255] * 4 + [0] * 4)

    def test_half_see_through_is_half_white(self):
        path = self.save("half.png", png([bytes([*COLOUR[::-1], 128])] * 2, 8, 6))
        self.assertEqual(photos.read(path)[0][0, 0].tolist(), [round(c * 128 / 255 + 127) for c in COLOUR])

    def test_unused_transparency_is_not_a_blank_page(self):
        """Some programs write a fourth channel that means nothing and is all 0."""
        for name, data in (("unused.tiff", tiff([(*COLOUR[::-1], 0)] * 3, 0)), ("unused.bmp", bmp([(*COLOUR, 0)] * 3))):
            with self.subTest(name):
                self.assertEqual(photos.read(self.save(name, data))[0][0].tolist(), [list(COLOUR)] * 3)

    def test_soft_edges_of_a_tiff(self):
        """White that fades out is white on white, however the file and OpenCV store it."""
        for deep in (False, True):
            most = 65535 if deep else 255
            for kind, pixels in ((2, [(most,) * 3 + (a,) for a in (most, most // 2, 0)]),
                                 (1, [(a,) * 4 for a in (most, most // 2, 0)])):
                with self.subTest(deep=deep, kind=kind):
                    picture = photos.read(self.save("soft.tiff", tiff(pixels, kind, deep)))[0]
                    self.assertGreaterEqual(int(picture.min()), 254)

    def test_colour_and_transparency_turn_together(self):
        colours = [[(40 * y, 30 * x, 200, 255 if (x + 2 * y) % 3 else 90) for x in range(6)] for y in range(4)]
        upright, rows = np.uint8(colours), [bytes(v for pixel in row for v in pixel) for row in colours]
        broken = bytearray(exif(6))
        broken[8:10] = b"\0\2"                   # a tag before the turn points outside the note
        broken = bytes(broken[:10]) + struct.pack(">HHII", 0x010F, 2, 40, 9999) + bytes(broken[10:])
        for note in [exif(turn) for turn in range(1, 9)] + [broken]:
            with self.subTest(note):
                picture = photos.read(self.save("both.png", png(rows, 8, 6, (b"eXIf", note))), see_through=True)[0]
                places = set()
                for blue, green, red, alpha in picture.reshape(-1, 4).tolist():
                    y, x = red // 40, green // 30
                    self.assertEqual([red, green, blue, alpha], upright[y, x].tolist())
                    places.add((y, x))
                self.assertEqual(len(places), 24)
        late = png(rows, 8, 6) + png(rows, 8, 6, (b"eXIf", exif(6)))[33:]       # whatever follows the end is no part of it
        self.assertEqual(photos.read(self.save("late.png", late), see_through=True)[0].shape, (4, 6, 4))

    def test_the_see_through_part_turns_with_the_photo(self):
        """All of it is one colour, as a black signature is, so only the note in the file tells which way is up."""
        cover = np.zeros((4, 6), np.uint8)
        cover[0, 0], cover[0, 1:4] = 255, 128
        rows = [b"".join(b"\0\0\0" + bytes([v]) for v in row) for row in cover.tolist()]
        # what a viewer shows, from the meaning of each number in the Exif standard
        shown = {1: cover, 2: cover[:, ::-1], 3: cover[::-1, ::-1], 4: cover[::-1], 5: cover.T,
                 6: cover[::-1].T, 7: cover[::-1, ::-1].T, 8: cover[:, ::-1].T}
        for turn, wanted in shown.items():
            for order in "<>":
                with self.subTest(turn=turn, order=order):
                    path = self.save("turned.png", png(rows, 8, 6, (b"eXIf", exif(turn, order))))
                    picture = photos.read(path, see_through=True)[0]
                    self.assertEqual(picture[..., 3].tolist(), wanted.tolist())

    def test_a_damaged_note_does_not_stop_the_picture(self):
        row = [b"\0\0\0\0" + bytes([*COLOUR[::-1], 255])] * 2
        for note in (b"", b"MM", b"MM\0*", b"MM\0*\xff\xff\xff\xff", b"II*\0" + struct.pack("<IH", 8, 9), exif(0), exif(99)):
            with self.subTest(note):
                self.assertEqual(photos.read(self.save("note.png", png(row, 8, 6, (b"eXIf", note))))[0][0].tolist(),
                                 [list(WHITE), list(COLOUR)])

    def test_solid_pictures_are_read_as_before(self):
        picture = self.scene(60, 40)
        solid = np.dstack([picture, np.full((40, 60), 255, np.uint8)])
        for name, data in (("plain.png", picture), ("solid.png", solid), ("plain.jpg", picture)):
            path = self.save(name, data)
            for see_through in (False, True):
                with self.subTest(name, see_through=see_through):
                    self.assertTrue(np.array_equal(photos.read(path, see_through)[0], cv2.imread(path)))

    def test_a_signature_that_is_see_through_already(self):
        cover = np.zeros((300, 700), np.uint8)
        curve = [[60 + 6 * t, 150 + 70 * np.sin(t / 5) * np.cos(t / 17)] for t in range(95)]
        cv2.polylines(cover, [np.int32(curve)], False, 255, 6, cv2.LINE_AA)
        ink = np.dstack([np.zeros((300, 700, 3), np.uint8), cover])
        lifted = self.run_on("image.background.signature", self.save("ink.png", ink))
        paper = self.run_on("image.background.signature", self.save("paper.png", 255 - cv2.merge([cover] * 3)))
        self.assertTrue(np.array_equal(lifted, paper))

    @staticmethod
    def page(ground, ink, wide=400, high=1300, seed=8):
        page, random = np.full((high, wide, 3), ground, np.uint8), np.random.default_rng(seed)
        for y in range(24, high - 10, 26):
            words = "".join(chr(97 + n) for n in random.integers(0, 26, int(random.integers(6, 20))))
            cv2.putText(page, words, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (ink,) * 3, 1, cv2.LINE_AA)
        return page

    def test_no_corner_is_left_in_the_middle_of_the_page(self):
        import long_screenshot
        for ground, ink in ((255, 20), (245, 30), (128, 10), (30, 225)):
            page = self.page(ground, ink)
            for radius in (8, 24):
                parts = [self.save(f"part{top}.png", rounded(page[top:top + 600], radius)) for top in (0, 350, 700)]
                for bars in ("keep", "remove"):
                    with self.subTest(ground=ground, radius=radius, bars=bars):
                        made = cv2.imread(long_screenshot.join(parts, {"bars": bars}, self.dir)["path"], cv2.IMREAD_UNCHANGED)
                        # only empty rows at the top may go with the bars, as with solid screenshots
                        above = 1300 - made.shape[0]
                        self.assertTrue(above == 0 or bars == "remove" and (page[:above] == ground).all(), above)
                        made = np.concatenate([np.zeros((above, *made.shape[1:]), np.uint8), made])
                        inside = np.s_[radius + 1:-radius - 1]
                        self.assertEqual(int(made[inside][..., 3].min()), 255)
                        self.assertTrue(np.array_equal(made[inside][..., :3], page[inside]))
                        self.assertEqual((int(made[0, 0, 3]), int(made[-1, -1, 3])), (0, 0))

    def test_lettering_of_any_colour_without_a_page_behind_it(self):
        import long_screenshot
        cover = 255 - self.page(255, 0)[..., 0]
        for ink in (255, 225, 128, 0):
            with self.subTest(ink=ink):
                whole = np.dstack([np.where(cover[..., None] > 0, ink, 0).astype(np.uint8).repeat(3, 2), cover])
                parts = [self.save(f"ink{top}.png", whole[top:top + 800]) for top in (0, 500)]
                made = cv2.imread(long_screenshot.join(parts, {}, self.dir)["path"], cv2.IMREAD_UNCHANGED)
                self.assertTrue(np.array_equal(made, whole))

    def test_windows_in_a_clear_margin_stay_see_through(self):
        page, random = np.full((900, 400, 3), 245, np.uint8), np.random.default_rng(8)
        for y in range(24, 890, 26):
            words = "".join(chr(97 + n) for n in random.integers(0, 26, int(random.integers(6, 20))))
            cv2.putText(page, words, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (30, 30, 30), 1, cv2.LINE_AA)
        windows = []
        for number, top in enumerate((0, 350)):
            view = np.zeros((590, 480, 4), np.uint8)
            view[20:570, 40:440] = np.dstack([page[top:top + 550], np.full((550, 400), 255, np.uint8)])
            windows.append(self.save(f"window{number}.png", view))
        made = self.run_on("image.composite.long-screenshot", *windows)
        self.assertEqual(made.shape, (940, 480, 4))
        self.assertTrue((made[:, :40, 3] == 0).all() and (made[:20, :, 3] == 0).all())
        self.assertTrue((made[20:-20, 40:440, 3] == 255).all())
        self.assertTrue(np.array_equal(made[20:-20, 40:440, :3], page))
        # a solid screenshot between see-through ones is solid all over
        solid = self.save("solid.png", photos.read(windows[1])[0])
        mixed = self.run_on("image.composite.long-screenshot", windows[0], solid)
        self.assertEqual((mixed.shape[2], int(mixed[0, 0, 3]), int(mixed[-1, 0, 3])), (4, 0, 255))

    def test_photos_of_a_cutout_get_white_around_them(self):
        scene, cover = self.scene(900, 420), np.zeros((420, 900), np.uint8)
        cover[50:-50, 50:-50] = 255
        cut = np.dstack([np.where(cover[..., None] > 0, scene, 0), cover]).astype(np.uint8)
        dark, soft = cut.copy(), cut.copy()
        dark[..., :3] //= 2
        soft[..., :3] = np.where(cover[..., None] > 0, cv2.GaussianBlur(scene, (0, 0), 3), 0)
        cases = (("image.composite.merge-exposures", dark, cut, {}), ("image.composite.focus-stack", soft, cut, {}),
                 ("image.composite.panorama", cut[:, :600], cut[:, 300:], {"kind": "flat"}))
        for capability, first, following, settings in cases:
            with self.subTest(capability):
                made = self.run_on(capability, self.save("first.png", first), self.save("following.png", following), **settings)
                self.assertEqual(made.shape[2], 3)
                self.assertGreater(int(made[5:25, 5:-5].min()), 245)
                self.assertGreater(float(made[80:-80, 80:-80].std()), 25)


if __name__ == "__main__":
    unittest.main()
