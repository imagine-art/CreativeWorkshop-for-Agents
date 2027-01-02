"""Runs inside the colmap environment: python -I providers/colmap/tests/test_adapter.py"""
import io
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
import warnings
import zipfile

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")      # as in the adapter

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ADAPTER = os.path.join(HERE, "..", "src", "adapter.py")
sys.path[:0] = [os.path.join(HERE, "..", "src"), HERE]

import cameras  # noqa: E402
import depth  # noqa: E402
import photos  # noqa: E402
import skin  # noqa: E402
import studio  # noqa: E402
import surface  # noqa: E402

SETTINGS = {"keep": "object", "detail": "low", "height": 1}


def call(*requests):
    lines = "".join(json.dumps({"jsonrpc": "2.0", "id": number, **request}) + "\n" for number, request in enumerate(requests))
    done = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=lines, capture_output=True, text=True, encoding="utf-8")
    return [json.loads(line) for line in done.stdout.splitlines()]


def build(path, folder, **settings):
    reply = call({"method": "invoke", "params": {"capability": "3d.generate.from-photos@1", "settings": {**SETTINGS, **settings},
                                                 "inputs": {"photos": {"path": path}}, "output_dir": folder}})[0]
    return reply["result"]["outputs"] if "result" in reply else reply["error"]["data"]


class Model:
    """A GLB file, read again by other means than it was written."""

    def __init__(self, path):
        with open(path, "rb") as file:
            data = file.read()
        kind, version, length = struct.unpack_from("<4sII", data)
        assert (kind, version, length) == (b"glTF", 2, len(data)), "the head of the GLB is wrong"
        size, word = struct.unpack_from("<I4s", data, 12)
        assert word == b"JSON" and size % 4 == 0
        self.text = json.loads(data[20:20 + size])
        rest, word = struct.unpack_from("<I4s", data, 20 + size)
        assert word == b"BIN\0" and rest % 4 == 0 and 28 + size + rest == len(data)
        self.data = data[28 + size:]
        part = self.text["meshes"][0]["primitives"][0]
        self.points, self.facing, self.places = (self.list(part["attributes"][name]) for name in ("POSITION", "NORMAL", "TEXCOORD_0"))
        self.corners = self.list(part["indices"]).reshape(-1, 3)
        where = self.text["bufferViews"][self.text["images"][0]["bufferView"]]
        self.picture = Image.open(io.BytesIO(self.data[where["byteOffset"]:where["byteOffset"] + where["byteLength"]])).convert("RGB")

    def list(self, number):
        entry = self.text["accessors"][number]
        where = self.text["bufferViews"][entry["bufferView"]]
        wide = {"SCALAR": 1, "VEC2": 2, "VEC3": 3}[entry["type"]]
        kind = {5125: "<u4", 5126: "<f4"}[entry["componentType"]]
        return np.frombuffer(self.data, kind, entry["count"] * wide, where["byteOffset"]).reshape(-1, wide)

    def colours(self):
        """The middle of every triangle, which way it looks, its size and its colour."""
        corner = self.points[self.corners].astype(float)
        flat = np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0])
        size = np.linalg.norm(flat, axis=1)
        at = (self.places[self.corners].mean(1) * self.picture.size).astype(int).clip(0, np.array(self.picture.size) - 1)
        return corner.mean(1), flat / size[:, None].clip(1e-12), size, np.asarray(self.picture)[at[:, 1], at[:, 0]].astype(float)


class WholeTests(unittest.TestCase):
    """One walk around the made-up thing, looked at from many sides."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        path = studio.pack(os.path.join(cls.tmp, "photos.zip"), studio.walk(20))
        cls.folder = os.path.join(cls.tmp, "Größe 3")       # a name with an accent and a space, as people have them
        cls.out = build(path, cls.folder, height=studio.TALL)
        cls.model = Model(cls.out["mesh"]["path"]) if "mesh" in cls.out else None

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_uses_all_photos_and_says_so(self):
        props = self.out["mesh"]["props"]
        self.assertEqual((props["photos"], props["photos_used"], props.get("warnings")), (20, 20, None))
        with open(self.out["report"]["path"], encoding="utf-8") as file:
            report = json.load(file)
        self.assertEqual(report["used"], [f"{number}.jpg" for number in range(1, 21)])
        self.assertEqual(report["not_used"], [])

    def test_has_the_true_shape_and_size(self):
        middles, _, size, _ = self.model.colours()
        high = np.ptp(self.model.points, 0)
        for side, true in enumerate((0.6, 0.75, 0.4)):
            self.assertAlmostEqual(high[side], true, delta=0.05)
        # The model is centred; the made-up thing is, too, apart from the bumps at its edges.
        off = studio.distance(middles)
        share = size[off < 0.015].sum() / size.sum()
        self.assertGreater(share, 0.85)
        self.assertLess(np.percentile(off, 50), 0.006)

    def test_stands_on_the_ground_as_tall_as_asked(self):
        self.assertAlmostEqual(self.model.points[:, 1].min(), 0, delta=1e-5)
        self.assertAlmostEqual(self.model.points[:, 1].max(), studio.TALL, delta=1e-5)
        self.assertEqual(self.out["mesh"]["props"]["size_m"][1], studio.TALL)

    def test_the_first_photo_shows_the_front_and_every_side_has_its_colours(self):
        middles, ways, size, colours = self.model.colours()
        for name, way in ((studio.FRONT, (0, 0, 1)), (studio.RIGHT, (1, 0, 0)), (studio.BACK, (0, 0, -1)), (studio.LEFT, (-1, 0, 0))):
            here = (ways @ way > 0.9) & (middles[:, 1] > 0.05) & (middles[:, 1] < 0.35)
            self.assertGreater(here.sum(), 100)
            seen = np.average(colours[here], axis=0, weights=size[here])
            likest = np.argmin(np.linalg.norm(studio.COLOURS * 0.85 - seen, axis=1))
            self.assertEqual(likest, name, seen)

    def test_leaves_the_table_out_and_closes_the_underside(self):
        middles, ways, size, _ = self.model.colours()
        self.assertLess(np.abs(middles[:, [0, 2]]).max(), 0.36)
        under = (ways[:, 1] < -0.9) & (middles[:, 1] < 0.02)
        self.assertAlmostEqual(size[under].sum() / 2, 0.24, delta=0.05)

    def test_the_file_is_sound(self):
        model = self.model
        self.assertLess(model.corners.max(), len(model.points))
        self.assertLessEqual(len(model.corners), 30_000)
        self.assertEqual(len(model.corners), self.out["mesh"]["props"]["faces"])
        self.assertTrue(((model.places >= 0) & (model.places <= 1)).all())
        np.testing.assert_allclose(np.linalg.norm(model.facing, axis=1), 1, atol=1e-3)
        entry = model.text["accessors"][0]
        np.testing.assert_allclose([entry["min"], entry["max"]], [model.points.min(0), model.points.max(0)], atol=1e-6)
        self.assertEqual(list(model.picture.size), self.out["mesh"]["props"]["texture"])
        for part in model.text["bufferViews"]:
            self.assertEqual(part["byteOffset"] % 4, 0)

    def test_leaves_nothing_else_behind(self):
        self.assertEqual(sorted(os.listdir(self.folder)), ["model.glb", "report.json"])


class HalfTests(unittest.TestCase):
    """Photos from the front only, two files that are no photos, and everything around the thing is wanted."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        path = os.path.join(cls.tmp, "photos.zip")
        studio.pack(path, studio.walk(9, -75, 75))
        other = io.BytesIO()
        Image.fromarray(np.random.RandomState(1).randint(0, 255, (480, 640, 3), np.uint8)).save(other, "PNG")
        with zipfile.ZipFile(path, "a") as archive:
            archive.writestr("10.jpg", b"not a photo")
            archive.writestr("noise.png", other.getvalue())
        cls.half = build(path, os.path.join(cls.tmp, "half"))
        cls.all = build(path, os.path.join(cls.tmp, "all"), keep="everything")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_leaves_the_back_open_and_says_so(self):
        props = self.half["mesh"]["props"]
        self.assertEqual((props["photos"], props["photos_used"]), (10, 9))
        told = " ".join(props["warnings"])
        for part in ("could not be read as photos: 10.jpg", "were not used: noise.png", "of 360 degrees are missing"):
            self.assertIn(part, told)
        middles, ways, size, _ = Model(self.half["mesh"]["path"]).colours()
        back, front = (size[(ways[:, 2] * sign > 0.9)].sum() for sign in (-1, 1))
        self.assertLess(back, 0.15 * front)

    def test_keeps_the_table_if_asked(self):
        middles, ways, size, colours = Model(self.all["mesh"]["path"]).colours()
        top = (ways[:, 1] > 0.9)
        self.assertGreater(size[top].sum(), 0.5 * size.sum())
        wide = np.ptp(middles, 0)
        self.assertGreater(min(wide[0], wide[2]), 1.5 * wide[1])


class RefusalTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.path = os.path.join(self.tmp, "photos.zip")

    def read(self, size=640):
        folder = tempfile.mkdtemp(dir=self.tmp)
        return photos.read(self.path, folder, size), folder

    def refused(self, code):
        with self.assertRaises(photos.Stop) as caught:
            self.read()
        self.assertEqual(caught.exception.code, code)
        self.assertTrue(caught.exception.fix)
        return str(caught.exception)

    def pack(self, count, size=(160, 120), **options):
        picture = Image.fromarray(np.random.RandomState(0).randint(0, 255, (*size[::-1], 3), np.uint8))
        return studio.pack(self.path, [picture] * count, **options)

    def test_photos_that_do_not_fit_together(self):
        chance = np.random.RandomState(0)
        studio.pack(self.path, [Image.fromarray(chance.randint(0, 255, (240, 320, 3), np.uint8)) for _ in range(6)])
        answer = build(self.path, os.path.join(self.tmp, "out"))
        self.assertEqual(answer["code"], "photos.no-overlap")
        self.assertIn("20 to 40 photos", answer["fix"])
        self.assertEqual(os.listdir(os.path.join(self.tmp, "out")), [])

    def test_plain_photos(self):
        studio.pack(self.path, [Image.new("RGB", (320, 240), (200, 200, 200))] * 6)
        self.assertEqual(build(self.path, os.path.join(self.tmp, "out"))["code"], "photos.no-overlap")

    def test_a_file_that_is_no_zip(self):
        with open(self.path, "wb") as file:
            file.write(b"hello")
        self.refused("photos.not-a-zip")

    def test_too_few(self):
        self.pack(4)
        self.assertIn("only 4 photos", self.refused("photos.too-few"))

    def test_a_zip_without_photos(self):
        with zipfile.ZipFile(self.path, "w") as archive:
            archive.writestr("letter.txt", "hello")
        self.assertIn("only 0 photos", self.refused("photos.too-few"))

    def test_iphone_photos_get_their_own_answer(self):
        with zipfile.ZipFile(self.path, "w") as archive:
            for number in range(20):
                archive.writestr(f"IMG_{number}.HEIC", b"\0\0\0\x18ftypheic" + bytes(100))
        self.assertIn("20 photos are HEIC", self.refused("photos.heic"))
        self.pack(6)
        with zipfile.ZipFile(self.path, "a") as archive:
            archive.writestr("IMG_1.HEIC", b"\0\0\0\x18ftypheic" + bytes(100))
        (names, _, told), _ = self.read()
        self.assertEqual(len(names), 6)
        self.assertIn("1 HEIC", told[0])

    def test_a_password(self):
        self.pack(6)
        with open(self.path, "rb") as file:
            data = bytearray(file.read())
        for mark, place in ((b"PK\3\4", 6), (b"PK\1\2", 8)):
            at = data.find(mark)
            while at >= 0:
                data[at + place] |= 1
                at = data.find(mark, at + 4)
        with open(self.path, "wb") as file:
            file.write(data)
        self.refused("photos.locked")

    def test_a_picture_that_claims_to_be_huge(self):
        self.pack(6)
        header = struct.pack(">IIBBBBB", 60000, 60000, 8, 2, 0, 0, 0)
        import zlib
        head = b"IHDR" + header
        with zipfile.ZipFile(self.path, "a") as archive:
            archive.writestr("huge.png", b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + head + struct.pack(">I", zlib.crc32(head)))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            (names, _, told), _ = self.read()
        self.assertEqual(len(names), 6)
        self.assertIn("huge.png", told[0])


class ReadingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.path = os.path.join(self.tmp, "photos.zip")

    def test_sorts_like_people_do_and_skips_what_computers_add(self):
        data = io.BytesIO()
        Image.new("RGB", (200, 150)).save(data, "JPEG")
        with zipfile.ZipFile(self.path, "w") as archive:
            for name in ("walk/10.jpg", "walk/9.jpg", "walk/1.jpg", "walk/2.jpg", "walk/11.JPG", "__MACOSX/walk/._1.jpg", "walk/.hidden.jpg"):
                archive.writestr(name, data.getvalue())
            archive.writestr("notes.txt", "twice around the thing")
        names, _, told = photos.read(self.path, self.tmp, 640)
        self.assertEqual(list(names.values()), ["walk/1.jpg", "walk/2.jpg", "walk/9.jpg", "walk/10.jpg", "walk/11.JPG"])
        self.assertEqual(told, [])

    def test_turns_photos_upright_and_knows_the_lens(self):
        picture = Image.new("RGB", (400, 300), (255, 0, 0))
        picture.paste((0, 0, 255), (0, 0, 200, 300))
        data = picture.getexif()
        data[0x0112] = 6                    # the phone was held upright
        data.get_ifd(0x8769)[0xA405] = 26
        studio.pack(self.path, [picture] * 5, exif=data)
        names, groups, _ = photos.read(self.path, self.tmp, 200)
        with Image.open(os.path.join(self.tmp, next(iter(names)))) as upright:
            self.assertEqual(upright.size, (150, 200))
            self.assertGreater(upright.getpixel((75, 20))[2], 200)
        (members, zoom), = groups
        self.assertEqual(len(members), 5)
        self.assertAlmostEqual(zoom, 26 * 250 / 43.27, delta=0.01)

    def test_photos_of_different_lenses_are_kept_apart(self):
        pictures = [Image.new("RGB", size) for size in ((400, 300), (400, 300), (300, 400), (300, 400), (400, 300))]
        studio.pack(self.path, pictures)
        _, groups, _ = photos.read(self.path, self.tmp, 640)
        self.assertEqual(sorted((len(members), zoom) for members, zoom in groups), [(2, None), (3, None)])

    def test_too_many_photos_are_thinned_out_evenly(self):
        studio.pack(self.path, [Image.new("RGB", (120, 100))] * 250)
        names, _, told = photos.read(self.path, self.tmp, 640)
        self.assertEqual(len(names), photos.MOST)
        self.assertEqual((list(names.values())[0], list(names.values())[-1]), ("1.jpg", "250.jpg"))
        self.assertIn("Only 100 of the 250", told[0])

    def test_see_through_deep_and_gray_pictures(self):
        data = {}
        for name, picture in (("a.png", Image.new("RGBA", (200, 150), (255, 0, 0, 0))), ("b.png", Image.new("L", (200, 150), 77)),
                              ("c.png", Image.fromarray(np.full((150, 200), 77 * 257, np.uint16))), ("d.webp", Image.new("RGB", (200, 150), (1, 2, 3))),
                              ("e.png", Image.new("P", (200, 150)))):
            data[name] = io.BytesIO()
            picture.save(data[name], lossless=True, format=name.split(".")[1].upper())
        with zipfile.ZipFile(self.path, "w") as archive:
            for name, stream in data.items():
                archive.writestr(name, stream.getvalue())
        names, _, told = photos.read(self.path, self.tmp, 640)
        self.assertEqual((len(names), told), (5, []))
        for name, colour in zip(names, ((128,) * 3, (77,) * 3, (77,) * 3)):
            with Image.open(os.path.join(self.tmp, name)) as picture:
                np.testing.assert_allclose(picture.getpixel((100, 75)), colour, atol=2)


class PartTests(unittest.TestCase):
    """The pieces that are ours, each on its own."""

    def test_describes_its_one_utility(self):
        good, unknown, other = call({"method": "describe"}, {"method": "sing"}, {"method": "invoke", "params": {"capability": "3d.other@1", "inputs": {}}})
        self.assertEqual(good["result"]["bindings"], ["3d.generate.from-photos@1"])
        self.assertEqual(unknown["error"]["data"]["code"], "protocol.unknown-method")
        self.assertEqual(other["error"]["data"]["code"], "provider.unsupported")

    def test_depths_need_two_that_agree(self):
        none = np.nan
        one, two, three = np.array([[1, 2, none, 4, none]]), np.array([[1.005, 3, none, 4.01, none]]), np.array([[5, 3.01, 3, 4.02, none]])
        np.testing.assert_allclose(depth.agree([part.astype(np.float32) for part in (one, two, three)]), [[1.0025, 3.005, 0, 4.01, 0]], atol=1e-5)

    def test_plain_areas_are_not_compared(self):
        picture = np.full((100, 200, 3), 120, np.uint8)
        picture[:, 100:] = np.random.RandomState(0).randint(90, 150, (100, 100, 3))
        found = depth.patterned(picture)
        self.assertFalse(found[:, :85].any())
        self.assertTrue(found[:, 115:].all())

    def test_groups_hang_together(self):
        pairs = np.array([[5, 4], [4, 3], [0, 1], [7, 6], [6, 5]])
        self.assertEqual(surface.together(pairs, 9).tolist(), [0, 0, 2, 3, 3, 3, 3, 3, 8])
        self.assertEqual(surface.together(np.zeros((0, 2), int), 3).tolist(), [0, 1, 2])

    def test_finds_the_table_under_a_thing(self):
        chance = np.random.RandomState(0)
        table = np.column_stack([chance.uniform(-2, 2, 4000), chance.normal(0, 0.003, 4000), chance.uniform(-2, 2, 4000)])
        thing = chance.normal(0, 0.2, (1000, 3)) + [0, 0.8, 0]
        places = np.concatenate([table, thing])
        facing = np.concatenate([np.tile([0, 1, 0], (4000, 1)), chance.normal(0, 1, (1000, 3))])
        way, height = surface._ground(places, facing, np.array([0.1, 0.995, 0]), 3)
        self.assertGreater(way[1], 0.9999)
        self.assertAlmostEqual(height, 0, delta=0.002)

    def test_says_how_much_is_only_guessed(self):
        out = os.dup(1)
        import adapter
        os.dup2(out, 1)         # the adapter keeps it for its replies
        os.close(out)
        views = []
        for turn in np.radians(range(0, 360, 20)):
            view = cameras.View.__new__(cameras.View)
            view.place = np.array([np.cos(turn), 0.3, np.sin(turn)])
            views.append(view)
        names = {"1.jpg": "a/one.jpg", "2.jpg": "two.jpg"}
        for measured, used, told in ((0.96, {"1.jpg", "2.jpg"}, []), (None, {"1.jpg", "2.jpg"}, []), (0.6, {"1.jpg", "2.jpg"}, ["Only 60 percent"]),
                                     (0.6, {"2.jpg"}, ["1 of the 2 photos could not be fitted in and were not used: one.jpg", "Only 60 percent"])):
            doubts = adapter._doubts(names, used, views, np.array([0, 1.0, 0]), np.zeros(3), False, measured)
            self.assertEqual(len(doubts), len(told))
            for doubt, part in zip(doubts, told):
                self.assertTrue(doubt.startswith(part), doubt)

    def test_faint_patterns_are_compared_in_smaller_copies(self):
        chance = np.random.RandomState(0)
        picture = cv2.resize(chance.randint(100, 156, (30, 40, 3), np.uint8), (400, 300), interpolation=cv2.INTER_CUBIC)
        picture[:, 200:] = chance.randint(0, 255, (300, 200, 3))            # a strong, fine pattern on the right
        self.assertGreater(depth.patterned(picture, 2)[:, :190].mean(), depth.patterned(picture)[:, :190].mean() + 0.1)
        view, real = cameras.View.__new__(cameras.View), depth._compare
        view.picture = picture
        try:
            depth._compare = lambda view, other, less: np.full((300, 400), less, np.float32)
            far = depth.compare(view, None, (1, 2))
            self.assertTrue((far[:, 210:] == 1).all())
            self.assertGreater((far[:, :190] == 2).mean(), 0.1)
            self.assertTrue((depth.compare(view, None) == 1).all())
            depth._compare = lambda view, other, less: None
            self.assertIsNone(depth.compare(view, None, (1, 2)))
        finally:
            depth._compare = real

    def test_parts_that_almost_touch_are_one_thing(self):
        chance = np.random.RandomState(0)
        box = chance.uniform(-0.3, 0.3, (20_000, 3))
        ball = chance.uniform(-0.1, 0.1, (5000, 3)) + [0, 0.45, 0]          # 5 cm above the box
        other = chance.uniform(-0.1, 0.1, (5000, 3)) + [0.9, 0, 0]          # something else next to it
        speck = chance.uniform(-0.01, 0.01, (50, 3)) + [0.4, 0, 0]          # a few mistakes
        places = np.concatenate([box, ball, other, speck])
        chosen = surface._main(places, 2.0, np.exp(-(np.linalg.norm(places, axis=1) / 0.7) ** 2))
        self.assertEqual([chosen[:20_000].all(), chosen[20_000:25_000].all(), chosen[25_000:30_000].any(), chosen[30_000:].any()], [True, True, False, False])

    def test_the_floor_may_have_waves(self):
        def wave(across):
            return 0.03 * np.sin(across * 4)

        chance = np.random.RandomState(0)
        flat = chance.uniform(-2, 2, (20_000, 2))
        flat = flat[np.abs(flat).max(1) > 0.3]              # something stands in the middle
        places = np.column_stack([flat[:, 0], 1 + wave(flat[:, 0]), flat[:, 1]])
        up = np.array([0.0, 1, 0])
        floor = surface.Floor(places, np.tile(up, (len(places), 1)), up, 1.0, 5)
        for across in (-1.5, -0.7, 0.45, 1.3):
            self.assertAlmostEqual(floor.below(np.array([[across, 9.0, 0.5]]))[0], 1 + wave(across), delta=0.01)
        self.assertAlmostEqual(floor.below(np.array([[0, 1, 0]]))[0], 1, delta=0.02)
        self.assertEqual(floor.below(np.array([[50, 1, -50]])).shape, (1,))

    def test_colours_tell_the_thing_from_what_is_around_it(self):
        view = cameras.View.__new__(cameras.View)
        view.width, view.height, view.turn, view.shift = 400, 300, np.eye(3), np.zeros(3)
        view.lens = np.array([[400, 0, 200], [0, 400, 150], [0, 0, 1]], float)
        across, down = np.meshgrid(np.arange(400), np.arange(300))
        thing = np.hypot(across - 200, down - 150) < 80
        far = np.where(thing, 1, 3).astype(np.float32)
        far[:, 200:] = 0                                    # no depth is known in the right half
        start, solid = np.array([-0.5, -0.5, 0.5]), np.zeros((20, 20, 20), bool)
        solid[5:15, 5:15, 8:12] = True                      # 50 cm wide, one metre away
        grain = np.random.RandomState(0).randint(-12, 12, (300, 400, 3))
        view.picture = (np.where(thing[..., None], (40, 30, 160), (150, 160, 170)) + grain).astype(np.uint8)
        around, less = surface._outside(view, far, np.eye(3), start, 0.05, solid, 0.5, None)
        self.assertEqual(less, 1)
        self.assertFalse(around[far > 0].any())             # what is measured needs no guess
        right = across >= 200
        self.assertGreater(around[right & ~thing].mean(), 0.93)      # the rarest colours are left out
        self.assertLess(around[right & thing].mean(), 0.02)
        view.picture = (np.full((300, 400, 3), 150) + grain).astype(np.uint8)
        self.assertIsNone(surface._outside(view, far, np.eye(3), start, 0.05, solid, 0.5, None))      # a white cup in front of a white wall

    def test_photos_that_contradict_most_others_do_not_count(self):
        places = np.column_stack([np.repeat(np.linspace(-0.2, 0.2, 21), 21), np.tile(np.linspace(-0.2, 0.2, 21), 21), np.full(441, 2.0)])
        views, outside = [], []
        for number in range(12):
            view = cameras.View.__new__(cameras.View)
            view.turn, view.shift, view.lens = np.eye(3), np.zeros(3), np.array([[400, 0, 200], [0, 400, 150], [0, 0, 1]], float)
            views.append(view)
            mask = np.zeros((150, 200), bool)
            mask[:, :5] = True
            if number in (3, 7):
                mask[60:90, 80:120] = True              # the middle of the thing is said to be empty
            outside.append((mask, 2) if number != 5 else None)
        kept = surface._agreeing(views, outside, places)
        self.assertEqual([number for number, around in enumerate(kept) if around is None], [3, 5, 7])
        self.assertEqual(surface._agreeing(views, [None] * 12, places), [None] * 12)

    def test_small_holes_are_closed_and_large_ones_are_not(self):
        turn = np.arange(20_000) * 2.399963
        high = np.linspace(-1, 1, 20_000)
        ball = np.column_stack([np.cos(turn) * np.sqrt(1 - high ** 2), high, np.sin(turn) * np.sqrt(1 - high ** 2)])
        for left, open_ in ((0.985, False), (0.3, True)):
            some = ball[ball[:, 1] < left].astype(np.float64)
            with tempfile.TemporaryDirectory() as tmp:
                points, corners = surface.cover((some, some.astype(np.float32), np.full((len(some), 3), 90, np.uint8)), tmp, 7, 20_000)
            edges = np.sort(np.concatenate([corners[:, :2], corners[:, 1:], corners[:, ::2]]), axis=1)
            self.assertEqual((np.unique(edges, axis=0, return_counts=True)[1] == 1).any(), open_)
            self.assertLess(points[:, 1].max(), 1.03 if not open_ else 0.55)

    def test_a_guess_has_no_thin_sheets(self):
        solid = np.zeros((60, 60, 40), bool)
        solid[20:40, 20:40, :30] = True
        solid[5:55, 5:55, :2] = True                        # the table around it
        calm = surface._calm(np.pad(solid, ((0, 0), (0, 0), (0, 1)))[:, :, :40])
        self.assertTrue(calm[30, 30, :28].all())
        self.assertFalse(calm[30, 30, 32:].any())
        self.assertFalse(calm[8, 30].any())
        sheet = np.zeros((60, 60, 40), bool)
        sheet[20:40, 20:40, :30] = sheet[5:55, 5:55, 20:22] = True
        self.assertFalse(surface._calm(sheet)[8, 30].any())

    def test_no_guess_in_front_of_points(self):
        flat = np.stack(np.meshgrid(range(10, 30), range(10, 30), [10]), -1).reshape(-1, 3)
        up = np.tile([0.0, 0, 1], (len(flat), 1))
        places = np.array([[20, 20, 15], [20, 20, 30], [20, 20, 4], [20, 20, 11]])
        ways = np.array([[0.0, 0, 1], [0, 0, 1], [0, 0, -1], [0, 0, -1]])
        found = surface._behind(flat, up, np.array([40, 40, 40]), places, ways)
        self.assertEqual(found.tolist(), [True, False, False, True])        # in front, far away, the other side, right there

    def test_pieces_of_the_picture_do_not_overlap(self):
        sizes = np.random.RandomState(0).randint(7, 90, (300, 2))
        places, height = skin._arrange(sizes, 512)
        used = np.zeros((height, 512), int)
        for (left, top), (wide, high) in zip(places, sizes):
            used[top:top + high, left:left + wide] += 1
        self.assertEqual(used.max(), 1)
        self.assertEqual(used.sum(), sizes.prod(1).sum())

    def test_up_is_where_the_photos_say(self):
        class View:
            def __init__(self, turn, tilt):
                flat = np.array([[np.cos(turn), 0, np.sin(turn)], [0, -1, 0], [np.sin(turn), 0, -np.cos(turn)]])
                lean = np.array([[1, 0, 0], [0, np.cos(tilt), -np.sin(tilt)], [0, np.sin(tilt), np.cos(tilt)]])
                self.turn = lean @ flat
                self.place = -self.turn[2] * 2

        views = [View(turn, tilt) for turn, tilt in zip(np.radians(range(0, 360, 30)), np.radians([20, 50] * 6))]
        np.testing.assert_allclose(cameras.upwards(views), [0, 1, 0], atol=1e-6)
        np.testing.assert_allclose(cameras.target(views), [0, 0, 0], atol=1e-6)
        self.assertAlmostEqual(cameras.gap(views, np.array([0, 1, 0]), np.zeros(3)), 30, delta=1e-6)
        self.assertAlmostEqual(cameras.gap(views[:5], np.array([0, 1, 0]), np.zeros(3)), 240, delta=1e-6)

    def test_every_corner_looks_somewhere(self):
        points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 5]], float)
        for size in (1, 1e-6):
            smooth, _ = skin._facing(points * size, np.array([[0, 1, 2], [0, 2, 1], [0, 1, 3]]))
            np.testing.assert_allclose(np.linalg.norm(smooth, axis=1), 1)
            np.testing.assert_allclose(smooth[3], [0, -1, 0], atol=1e-9)

    def test_a_long_list_of_spots_keeps_its_colours(self):
        picture = np.zeros((50, 80, 3), np.uint8)
        picture[..., 0] = np.arange(80)
        spots = np.column_stack([np.linspace(0, 79, 40_001), np.full(40_001, 20)])
        np.testing.assert_allclose(skin._colour(picture, spots)[:, 0], spots[:, 0], atol=0.6)


if __name__ == "__main__":
    cv2.setNumThreads(2)
    unittest.main()
