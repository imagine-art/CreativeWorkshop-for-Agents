"""Tests for image.background.color-to-transparent. The pictures are drawn here, so the right answer is known."""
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
SOURCE = os.path.join(os.path.dirname(HERE), "src")
sys.path.insert(0, SOURCE)
import color_key  # noqa: E402
import photos  # noqa: E402


def chunk(kind, body):
    return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))


def grey_png(values, trns):
    """A one-row 8-bit grey PNG that names one grey as see-through."""
    head = struct.pack(">IIBBBBB", len(values), 1, 8, 0, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", head) + chunk(b"tRNS", struct.pack(">H", trns))
            + chunk(b"IDAT", zlib.compress(b"\0" + bytes(values))) + chunk(b"IEND", b""))


def gif(frames):
    """A GIF of one white pixel, shown the given number of times."""
    one = b"\x2c\0\0\0\0\x01\0\x01\0\0\x02\x02\x44\x01\0"
    return b"GIF89a\x01\0\x01\0\x80\0\0\xff\xff\xff\0\0\0" + one * frames + b";"


def disc(colour, ground=(255, 255, 255), size=200, radius=60, hole=0):
    """A soft-edged disc on a plain ground, and how much of each pixel it covers, from 0 to 1."""
    big = np.zeros((size * 4, size * 4), np.uint8)
    cv2.circle(big, (size * 2, size * 2), radius * 4, 255, -1, cv2.LINE_AA)
    if hole:
        cv2.circle(big, (size * 2, size * 2), hole * 4, 0, -1, cv2.LINE_AA)
    cover = cv2.resize(big, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    mixed = np.array(ground, np.float32) + cover[..., None] * (np.array(colour, np.float32) - ground)
    return np.rint(mixed).astype(np.uint8), cover


def over(keyed, ground):
    """A keyed picture laid on a plain ground."""
    most = np.iinfo(keyed.dtype).max
    alpha = keyed[..., 3:].astype(np.float64) / most
    return keyed[..., :3] * alpha + np.array(ground, np.float64) * (1 - alpha)


class ColorToTransparent(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = folder.name

    def save(self, name, picture):
        path = os.path.join(self.dir, name)
        data = picture if isinstance(picture, bytes) else cv2.imencode(os.path.splitext(name)[1], picture)[1].tobytes()
        with open(path, "wb") as f:
            f.write(data)
        return path

    def run_on(self, path, **settings):
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "image.background.color-to-transparent@1", "inputs": {"image": {"path": path}},
            "settings": settings, "output_dir": os.path.join(tempfile.mkdtemp(dir=self.dir), "nested", "out")}}
        reply = json.loads(subprocess.run([sys.executable, "-I", os.path.join(SOURCE, "adapter.py")], text=True,
                                          input=json.dumps(request) + "\n", capture_output=True, check=True).stdout)
        if "error" in reply:
            return reply["error"]["data"]
        image = reply["result"]["outputs"]["image"]
        with open(image["path"], "rb") as f:
            image["data"] = f.read()
        image["pixels"] = cv2.imdecode(np.frombuffer(image["data"], np.uint8), cv2.IMREAD_UNCHANGED)
        return image

    def test_a_soft_edge_on_white_becomes_partly_clear_with_no_white_left_in_it(self):
        picture, cover = disc((0, 0, 0))
        result = self.run_on(self.save("disc.png", picture))
        keyed = result["pixels"]
        self.assertEqual(keyed.shape, (200, 200, 4))
        self.assertEqual(int(keyed[0, 0, 3]), 0)
        self.assertEqual(keyed[100, 100].tolist(), [0, 0, 0, 255])
        self.assertLessEqual(np.abs(keyed[..., 3] / 255 - cover).max(), 0.03)
        self.assertEqual(int(keyed[..., :3][keyed[..., 3] > 0].max()), 0, "a pale rim would show on a dark page")
        self.assertAlmostEqual(result["props"]["clear"], float((keyed[..., 3] == 0).mean()), places=3)

    def test_on_the_old_colour_the_result_looks_as_before(self):
        noise = np.random.default_rng(3).integers(0, 256, (64, 80, 3), np.uint8)
        path = self.save("noise.png", noise)
        for name, ground in (("white", (255, 255, 255)), ("black", (0, 0, 0)), ("#20a060", (96, 160, 32))):
            keyed = self.run_on(path, color=name, tolerance=0)["pixels"]
            self.assertLessEqual(np.abs(over(keyed, ground) - noise).max(), 1.01, name)

    def test_another_colour_can_be_removed(self):
        picture, _ = disc((0, 0, 255), ground=(0, 255, 0))
        keyed = self.run_on(self.save("green.png", picture), color="#00FF00")["pixels"]
        self.assertEqual(int(keyed[0, 0, 3]), 0)
        self.assertEqual(keyed[100, 100].tolist(), [0, 0, 255, 255])

    def test_tolerance_and_solid_at_move_the_two_ends(self):
        picture = np.full((1, 3, 3), 255, np.uint8)
        picture[0, 1], picture[0, 2] = 250, 128
        path = self.save("greys.png", picture)
        self.assertGreater(int(self.run_on(path, tolerance=0)["pixels"][0, 1, 3]), 0)
        self.assertEqual(int(self.run_on(path, tolerance=0.05)["pixels"][0, 1, 3]), 0)
        self.assertLess(int(self.run_on(path)["pixels"][0, 2, 3]), 160)
        self.assertEqual(self.run_on(path, solid_at=0.4)["pixels"][0, 2].tolist(), [128, 128, 128, 255])

    def test_outside_keeps_the_colour_inside_the_subject_and_the_edge_solid_in_its_own_colour(self):
        picture, cover = disc((90, 160, 200))
        cv2.circle(picture, (100, 100), 20, (255, 255, 255), -1)          # white inside, such as the white of an eye
        path = self.save("eye.png", picture)
        everywhere = self.run_on(path)["pixels"]
        self.assertEqual(int(everywhere[100, 100, 3]), 0)
        keyed = self.run_on(path, area="outside")["pixels"]
        self.assertEqual(keyed[100, 100].tolist(), [255, 255, 255, 255])
        self.assertEqual(keyed[100, 65].tolist(), [90, 160, 200, 255], "the subject itself is not see-through")
        self.assertEqual(int(keyed[0, 0, 3]), 0)
        inside = np.ones(cover.shape, np.uint8)
        cv2.circle(inside, (100, 100), 24, 0, -1)
        self.assertLessEqual(np.abs(keyed[..., 3] / 255 - cover)[inside == 1].max(), 0.035)
        edge = (keyed[..., 3] > 60) & (cover < 0.99) & (inside == 1)
        self.assertLessEqual(np.abs(keyed[..., :3][edge].astype(int) - (90, 160, 200)).max(), 4)

    def test_outside_leaves_noise_in_the_background_faint(self):
        picture, _ = disc((0, 0, 0), size=240, radius=65)
        picture[20, 20] = 245
        rows, columns = np.ogrid[:240, :240]
        far = (rows - 120) ** 2 + (columns - 120) ** 2 > 70 ** 2
        keyed = self.run_on(self.save("speck.png", picture), area="outside")["pixels"]
        self.assertLess(int(keyed[20, 20, 3]), 12)
        self.assertEqual(keyed[120, 120].tolist(), [0, 0, 0, 255])
        picture[20, 20] = 255
        keyed = self.run_on(self.save("disc.jpg", picture), area="outside")["pixels"]
        self.assertLess(int(keyed[..., 3][far].max()), 60)

    def test_outside_keeps_a_large_pale_subject_solid(self):
        picture, _ = disc((235, 235, 235))
        keyed = self.run_on(self.save("pale.png", picture), area="outside")["pixels"]
        self.assertEqual(keyed[100, 100].tolist(), [235, 235, 235, 255])
        self.assertEqual(keyed[100, 45].tolist(), [235, 235, 235, 255])

    def test_clear_pixels_beside_the_subject_carry_its_colour_and_far_ones_are_empty(self):
        picture, _ = disc((0, 0, 255))
        keyed = self.run_on(self.save("red.png", picture))["pixels"]
        clear = keyed[..., 3] == 0
        beside = clear & (cv2.dilate((~clear).astype(np.uint8), np.ones((3, 3), np.uint8)) == 1)
        self.assertEqual(keyed[..., :3][beside].tolist(), [[0, 0, 255]] * int(beside.sum()))
        self.assertEqual(keyed[0, 0].tolist(), [0, 0, 0, 0])

    def test_strips_give_the_same_picture_as_one_piece(self):
        picture, _ = disc((40, 90, 200), hole=20)
        whole = cv2.cvtColor(picture, cv2.COLOR_BGR2BGRA)
        colour = color_key.colour("white")
        for keyer in (color_key.key_everywhere, color_key.key_outside):
            expected, sliced, size = whole.copy(), whole.copy(), color_key.STRIP
            keyer(expected, colour, 0.02, 1.0)
            color_key.bleed(expected)
            color_key.STRIP = 200 * 7
            try:
                keyer(sliced, colour, 0.02, 1.0)
                color_key.bleed(sliced)
            finally:
                color_key.STRIP = size
            self.assertTrue(np.array_equal(expected, sliced), keyer.__name__)

    def test_sixteen_bits_stay_sixteen_bits(self):
        picture = np.full((8, 8, 3), 65535, np.uint16)
        picture[2:6, 2:6] = (1000, 30000, 65535)
        result = self.run_on(self.save("deep.png", picture), tolerance=0)
        self.assertEqual(result["pixels"].dtype, np.uint16)
        self.assertEqual(result["props"]["bits"], 16)
        self.assertLessEqual(np.abs(over(result["pixels"], (65535,) * 3) - picture).max(), 1.01)

    def test_transparency_the_picture_had_stays(self):
        picture = np.zeros((1, 4, 4), np.uint8)
        picture[0] = [(0, 0, 0, 100), (0, 0, 0, 0), (255, 255, 255, 200), (0, 0, 255, 255)]
        keyed = self.run_on(self.save("half.png", picture))["pixels"]
        self.assertEqual(keyed[0, :, 3].tolist(), [100, 0, 0, 255])

    def test_a_grey_named_see_through_and_a_grey_picture_are_read(self):
        keyed = self.run_on(self.save("grey.png", grey_png([255, 0, 40], trns=40)))["pixels"]
        self.assertEqual(keyed[0, :, 3].tolist(), [0, 255, 0])

    def test_a_phone_photo_with_a_second_picture_inside_is_turned_upright(self):
        ok, data = cv2.imencode(".jpg", np.full((20, 30, 3), 0, np.uint8))
        turned = b"Exif\0\0MM\0*\0\0\0\x08\0\x01\x01\x12\0\x03\0\0\0\x01\0\x06\0\0\0\0\0\0"
        jpeg = data.tobytes()
        jpeg = jpeg[:2] + b"\xff\xe1" + struct.pack(">H", len(turned) + 2) + turned + jpeg[2:]
        keyed = self.run_on(self.save("phone.jpg", jpeg + data.tobytes()))["pixels"]
        self.assertEqual(keyed.shape, (30, 20, 4))

    def test_the_colour_profile_stays(self):
        icc = bytes(16) + b"RGB " + bytes(180)
        path = os.path.join(self.dir, "wide.png")
        photos.write(path, disc((0, 0, 0))[0], icc)
        self.assertEqual(photos.profile(self.run_on(path)["data"]), icc)

    def test_moving_pictures_and_several_pages_are_refused(self):
        frames = [np.zeros((4, 4, 4), np.uint8), np.full((4, 4, 4), 255, np.uint8)]
        moving = cv2.Animation()
        moving.frames, moving.durations = frames, np.array([10, 10], np.int32)
        for name in ("moving.png", "moving.webp"):
            path = os.path.join(self.dir, name)
            self.assertTrue(cv2.imwriteanimation(path, moving))
            self.assertEqual(self.run_on(path)["code"], "input.unsuitable", name)
        self.assertEqual(self.run_on(self.save("moving.gif", gif(2)))["code"], "input.unsuitable")
        self.assertEqual(color_key.look(gif(1))[0], 1)
        pages = os.path.join(self.dir, "pages.tif")
        cv2.imwritemulti(pages, [frame[..., :3] for frame in frames])
        failed = self.run_on(pages)
        self.assertEqual(failed["code"], "input.unsuitable")
        self.assertIn("2 frames or pages", failed["message"])

    def test_a_grey_tiff_with_transparency_is_refused_rather_than_losing_it(self):
        tags = [(256, 2), (257, 1), (258, 8 | 8 << 16), (259, 1), (262, 1), (273, 0), (277, 2), (278, 1), (279, 4)]
        start = 8 + 2 + 12 * len(tags) + 4
        entries = b"".join(struct.pack("<HHII", tag, 4 if tag == 273 else 3, 2 if tag == 258 else 1,
                                       start if tag == 273 else value) for tag, value in tags)
        data = b"II*\0" + struct.pack("<IH", 8, len(tags)) + entries + bytes(4) + bytes([255, 100, 0, 200])
        failed = self.run_on(self.save("grey.tif", data))
        self.assertEqual(failed["code"], "input.unsuitable")
        self.assertIn("grey TIFF", failed["message"])

    def test_a_picture_too_large_is_refused_before_it_is_unpacked(self):
        head = struct.pack(">IIBBBBB", 20000, 20000, 8, 2, 0, 0, 0)
        failed = self.run_on(self.save("huge.png", b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", head)))
        self.assertEqual(failed["code"], "input.invalid")
        self.assertIn("100 million", failed["message"])

    def test_wrong_settings_and_hopeless_pictures_say_why(self):
        white = self.save("white.png", np.full((8, 8, 3), 255, np.uint8))
        self.assertEqual(self.run_on(white)["code"], "input.unsuitable")
        black = self.save("black.png", np.zeros((8, 8, 3), np.uint8))
        self.assertEqual(self.run_on(black, area="outside")["code"], "input.unsuitable")
        for settings in ({"color": "teal"}, {"area": "inside"}, {"tolerance": 0.5, "solid_at": 0.4}):
            self.assertEqual(self.run_on(black, **settings)["code"], "input.invalid", settings)
        self.assertEqual(self.run_on(self.save("text.png", b"not a picture"))["code"], "input.unreadable")
        self.assertEqual(self.run_on(os.path.join(self.dir, "absent.png"))["code"], "input.unreadable")


if __name__ == "__main__":
    unittest.main()
