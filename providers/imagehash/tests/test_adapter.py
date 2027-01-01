"""Provider tests for ImageHash adapter."""
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile
from random import Random

from PIL import ExifTags, Image, ImageChops, ImageCms, ImageDraw, ImageOps

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")
IMG = os.path.join(ROOT, "conformance", "fixtures", "image", "landscape.png")


class ImageHashTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def call(self, *requests):
        lines = "".join(json.dumps({"jsonrpc": "2.0", "id": i, **r}) + "\n" for i, r in enumerate(requests))
        env = {**os.environ, "PYTHONUTF8": "1"}
        out = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=lines, capture_output=True, text=True,
                             encoding="utf-8", env=env).stdout
        return [json.loads(line) for line in out.splitlines()]

    def find_duplicates(self, entries, **settings):
        source = os.path.join(self.tmp, "photos.zip")
        with zipfile.ZipFile(source, "w") as archive:
            for name, data in entries:
                archive.writestr(name, data)
        reply = self.call({"method": "invoke", "params": {
            "capability": "image.analyze.duplicates@1", "settings": settings,
            "inputs": {"archive": {"path": source}}, "output_dir": self.tmp}})[0]
        self.assertNotIn("error", reply)
        with open(reply["result"]["outputs"]["report"]["path"], encoding="utf-8") as f:
            return json.load(f)

    def test_phone_photos_with_a_second_picture_are_compared(self):
        with Image.open(IMG) as picture:
            picture = picture.convert("RGB")
        double = self.photo(picture, "MPO", save_all=True, append_images=[Image.new("RGB", (20, 20), "red")])
        report = self.find_duplicates([("phone.jpg", double), ("saved.jpg", self.photo(picture, "JPEG", quality=90))])
        self.assertEqual((report["images"], len(report["groups"]), report["skipped"]), (2, 1, []))

    def test_the_two_views_of_a_stereo_photo_are_not_compared(self):
        with Image.open(IMG) as picture:
            picture = picture.convert("RGB")
        stereo = self.photo(picture, "MPO", save_all=True, append_images=[ImageOps.mirror(picture)])
        report = self.find_duplicates([("stereo.jpg", stereo), ("saved.jpg", self.photo(picture, "JPEG", quality=90))])
        self.assertEqual((report["images"], report["groups"], report["skipped"]), (1, [], ["stereo.jpg"]))
        with Image.open(io.BytesIO(stereo)) as image:       # some programs cut the second picture off and leave its note
            image.seek(1)
            cut = stereo[:image.offset]
        report = self.find_duplicates([("cut.jpg", cut), ("saved.jpg", self.photo(picture, "JPEG", quality=90))])
        self.assertEqual((report["images"], len(report["groups"]), report["skipped"]), (2, 1, []))

    def photo(self, image, fmt="PNG", **options):
        data = io.BytesIO()
        image.save(data, format=fmt, **options)
        return data.getvalue()

    def test_duplicates_distinguish_exact_copies_from_smaller_exports(self):
        with Image.open(IMG) as source:
            im = source.convert("RGB")
        original = self.photo(im)
        small = self.photo(im.resize((im.width // 2, im.height // 2)), "JPEG", quality=90)
        entries = [("web.jpg", small), ("a/original.png", original), ("b/copy.png", original),
                   ("broken.jpg", b"broken"), ("notes.txt", b"hello")]
        report = self.find_duplicates(entries)
        self.assertEqual(report, self.find_duplicates(list(reversed(entries))))
        group, = report["groups"]
        self.assertEqual(group["reference"], "a/original.png")
        self.assertEqual([(m["file"], m["match"]) for m in group["matches"]],
                         [("b/copy.png", "identical"), ("web.jpg", "similar")])
        self.assertEqual(report["skipped"], ["broken.jpg", "notes.txt"])
        self.assertEqual(report["images"], 3)

    def test_skips_animations_and_documents_in_a_photo_collection(self):
        still = Image.new("RGB", (16, 16), "red")
        moving = self.photo(still, "GIF", save_all=True, append_images=[Image.new("RGB", still.size, "blue")])
        report = self.find_duplicates([("still.png", self.photo(still)), ("animation.gif", moving),
                                       ("drawing.eps", self.photo(still, "EPS"))])
        self.assertEqual(report["skipped"], ["animation.gif", "drawing.eps"])
        self.assertEqual(report["unique"], ["still.png"])

    def test_duplicates_use_visible_color_and_orientation(self):
        red = self.photo(Image.new("RGB", (64, 64), "red"))
        blue = self.photo(Image.new("RGB", (64, 64), "blue"))
        with Image.open(IMG) as im:
            exif = Image.Exif()
            exif[ExifTags.Base.Orientation] = 6
            tagged = self.photo(im, exif=exif)
            upright = self.photo(im.transpose(Image.Transpose.ROTATE_270))
        report = self.find_duplicates([("red.png", red), ("blue.png", blue),
                                       ("a.png", tagged), ("b.png", upright)])
        group, = report["groups"]
        self.assertEqual(group["reference"], "a.png")
        self.assertEqual([m["file"] for m in group["matches"]], ["b.png"])
        self.assertEqual(report["unique"], ["blue.png", "red.png"])

    def test_perceptual_hashes(self):
        res = self.call({"method": "invoke", "params": {
            "capability": "image.analyze.perceptual-hash@1", "settings": {"hash_size": 8},
            "inputs": {"image": {"path": IMG, "format": "png"}}, "output_dir": self.tmp,
        }})[0]["result"]["outputs"]["hashes"]
        for key in ("phash", "dhash", "ahash", "whash"):
            self.assertEqual(len(res["props"][key]), 16)

    def hashes_of(self, image, name):
        path = os.path.join(self.tmp, name)
        image.save(path)
        return self.call({"method": "invoke", "params": {
            "capability": "image.analyze.perceptual-hash@1", "settings": {},
            "inputs": {"image": {"path": path}}, "output_dir": self.tmp,
        }})[0]

    def test_32_bit_grays_hash_like_their_8_bit_copy(self):
        with Image.open(IMG) as source:
            gray = source.convert("L")
        wanted = self.hashes_of(gray, "g8.png")["result"]["outputs"]["hashes"]["props"]
        whole = gray.convert("I").point(lambda value: value * 257)
        decimal = gray.convert("F").point(lambda value: value * (1 / 255))
        for name, image in (("whole.tif", whole), ("float.tif", decimal)):
            with self.subTest(name):
                got = self.hashes_of(image, name)["result"]["outputs"]["hashes"]["props"]
                for key in ("phash", "dhash", "ahash", "whash"):
                    differing = (int(got[key], 16) ^ int(wanted[key], 16)).bit_count()
                    self.assertLessEqual(differing, 2, key)        # rounding can tip a bit

    def test_32_bit_values_without_a_known_brightness_are_refused(self):
        for mode, value, note in (("I", 70000, "0 to 65535"), ("I", -1, "0 to 65535"),
                                  ("F", 255.0, "0 is black"), ("F", float("nan"), "0 is black")):
            with self.subTest(mode=mode, value=value):
                reply = self.hashes_of(Image.new(mode, (40, 30), value), "odd.tif")
                self.assertIn(note, reply.get("error", {}).get("message", ""))

    def test_transparent_images_hash_their_visible_shape(self):
        hashes = []
        for name, box in (("left", (4, 4, 28, 28)), ("right", (36, 36, 60, 60))):
            path = os.path.join(self.tmp, f"{name}.png")
            im = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
            ImageDraw.Draw(im).ellipse(box, fill=(0, 0, 0, 255))
            im.save(path)
            res = self.call({"method": "invoke", "params": {
                "capability": "image.analyze.perceptual-hash@1", "settings": {},
                "inputs": {"image": {"path": path, "format": "png"}}, "output_dir": self.tmp,
            }})[0]["result"]["outputs"]["hashes"]["props"]
            hashes.append(res["phash"])
        self.assertNotEqual(hashes[0], hashes[1])

    def test_tagged_photo_hashes_like_its_upright_copy(self):
        tagged, upright = os.path.join(self.tmp, "tagged.png"), os.path.join(self.tmp, "upright.png")
        exif = Image.Exif()
        exif[ExifTags.Base.Orientation] = 6
        with Image.open(IMG) as im:
            im.save(tagged, exif=exif)
        with Image.open(tagged) as im:
            ImageOps.exif_transpose(im).save(upright)
        first, second = (res["result"]["outputs"]["hashes"]["props"] for res in self.call(*({
            "method": "invoke", "params": {
                "capability": "image.analyze.perceptual-hash@1", "settings": {},
                "inputs": {"image": {"path": path, "format": "png"}}, "output_dir": self.tmp,
            }} for path in (tagged, upright))))
        self.assertEqual(first, second)

    def test_16_bit_grayscale_hashes_like_its_8_bit_copy(self):
        def hashes(image, **save):
            path = os.path.join(self.tmp, "gray.png")
            image.save(path, **save)
            return self.call({"method": "invoke", "params": {
                "capability": "image.analyze.perceptual-hash@1", "settings": {},
                "inputs": {"image": {"path": path, "format": "png"}}, "output_dir": self.tmp,
            }})[0]["result"]["outputs"]["hashes"]["props"]

        gray = Image.linear_gradient("L").rotate(90)
        deep = gray.convert("I").point(lambda value: value * 257).convert("I;16")
        self.assertEqual(hashes(deep), hashes(gray))

        # one 16-bit value marked transparent, against the same hole in 8-bit
        keyed, holed = deep.copy(), gray.convert("LA")
        keyed.paste(Image.new("I;16", (128, 256), 1), (0, 0))
        holed.paste((0, 0), (0, 0, 128, 256))
        self.assertEqual(hashes(keyed, transparency=1), hashes(holed))

    def hash_reply(self, path):
        return self.call({"method": "invoke", "params": {
            "capability": "image.analyze.perceptual-hash@1", "settings": {},
            "inputs": {"image": {"path": path}}, "output_dir": self.tmp,
        }})[0]

    def test_sequences_are_not_hashed_as_their_first_frame(self):
        first = Image.new("RGB", (20, 20), "white")
        second = Image.new("RGB", (20, 20), "black")
        still = os.path.join(self.tmp, "still.gif")
        first.save(still)
        self.assertNotIn("error", self.hash_reply(still))
        for name, fmt, kind in (("sequence.gif", "GIF", "frames"), ("sequence.webp", "WEBP", "frames"),
                                ("anim.png", "PNG", "frames"), ("pages.tiff", "TIFF", "pages")):
            with self.subTest(name=name):
                path = os.path.join(self.tmp, name)
                first.save(path, fmt, save_all=True, append_images=[second])
                reply = self.hash_reply(path)
                self.assertIn("error", reply)
                self.assertIn(f"2 {kind}", reply["error"]["message"])
                self.assertIn("single frame or page", reply["error"]["message"])

    def test_phone_photo_with_a_second_picture_hashes_like_the_photo(self):
        photo = Image.linear_gradient("L").convert("RGB").rotate(90)
        plain, phone = os.path.join(self.tmp, "plain.jpg"), os.path.join(self.tmp, "phone.jpg")
        photo.save(phone, "MPO", save_all=True, append_images=[Image.new("RGB", (10, 10), "black")])
        with Image.open(phone) as im:
            self.assertEqual((im.format, im.n_frames), ("MPO", 2))
            im.seek(0)
            im.save(plain, "JPEG", quality=95)       # the picture viewers show, saved on its own
        replies = [self.hash_reply(path) for path in (plain, phone)]
        for reply in replies:
            self.assertNotIn("error", reply)
        first, second = (reply["result"]["outputs"]["hashes"]["props"] for reply in replies)
        self.assertEqual(first, second)

    def test_invalid_wavelet_grid_lists_supported_sizes(self):
        res = self.call({"method": "invoke", "params": {
            "capability": "image.analyze.perceptual-hash@1", "settings": {"hash_size": 12},
            "inputs": {"image": {"path": IMG, "format": "png"}}, "output_dir": self.tmp,
        }})[0]
        self.assertIn("4, 8, 16", res["error"]["message"])


class FindDuplicatesTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    @staticmethod
    def scene(seed, tint=(0, 0, 0)):
        """A picture of soft shapes that is different for every seed."""
        random, image = Random(seed), Image.new("RGB", (480, 360), (120, 150, 180))
        draw = ImageDraw.Draw(image)
        for _ in range(14):
            x, y, size = random.randrange(420), random.randrange(300), random.randrange(50, 200)
            draw.ellipse((x, y, x + size, y + size), fill=tuple(min(255, random.randrange(200) + t) for t in tint))
        return image

    @staticmethod
    def saved(image, kind="PNG", **options):
        data = io.BytesIO()
        image.save(data, kind, **options)
        return data.getvalue()

    def find(self, files, **settings):
        path = os.path.join(self.tmp, "photos.zip")
        with zipfile.ZipFile(path, "w") as archive:
            for name, data in files.items():
                archive.writestr(name, data)
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "image.organize.deduplicate@1", "inputs": {"photos": {"path": path}}, "settings": settings,
            "output_dir": tempfile.mkdtemp(dir=self.tmp)}}
        reply = json.loads(subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=json.dumps(request) + "\n",
                                          capture_output=True, text=True, encoding="utf-8").stdout)
        if "error" in reply:
            return reply["error"]["message"], None
        outputs = reply["result"]["outputs"]
        with open(outputs["report"]["path"], encoding="utf-8") as f:
            report = json.load(f)
        with zipfile.ZipFile(outputs["unique"]["path"]) as archive:
            return report, {name: archive.read(name) for name in archive.namelist()}

    def test_copies_in_other_sizes_formats_and_folders_are_one_photo(self):
        photo = self.scene(1)
        best = self.saved(photo)
        report, unique = self.find({
            "trip/IMG_1.png": best, "trip/IMG_1 (1).png": best, "chat/small.jpg": self.saved(photo.resize((240, 180)), "JPEG"),
            "web/photo.webp": self.saved(photo, "WEBP", quality=60), "squeezed.jpg": self.saved(photo, "JPEG", quality=15),
            "other.png": self.saved(self.scene(2))})
        self.assertEqual((report["photos"], report["unique"], report["copies"]), (6, 2, 4))
        group, = report["groups"]
        self.assertIn(group["keep"], ("trip/IMG_1.png", "trip/IMG_1 (1).png"))
        self.assertEqual([copy["file"] for copy in group["copies"] if copy["exact"]],
                         [name for name in ("trip/IMG_1.png", "trip/IMG_1 (1).png") if name != group["keep"]])
        self.assertEqual(set(unique), {group["keep"], "other.png"})
        self.assertEqual(unique[group["keep"]], best)       # the kept file is untouched
        self.assertEqual(report["bytes_saved"], sum(copy["bytes"] for copy in group["copies"]))

    def test_different_photos_stay_apart(self):
        report, unique = self.find({f"{seed}.png": self.saved(self.scene(seed)) for seed in range(25)})
        self.assertEqual((report["unique"], report["groups"], len(unique)), (25, [], 25))

    def test_one_product_in_two_colours_is_two_photos(self):
        shirt = Image.new("L", (300, 300), 0)
        ImageDraw.Draw(shirt).polygon([(60, 60), (240, 60), (210, 260), (90, 260)], fill=255)
        photos = {}
        for name, color in (("red", (170, 20, 20)), ("blue", (20, 60, 170))):
            image = Image.new("RGB", (300, 300), "white")
            image.paste(color, (0, 0), shirt)
            photos[f"{name}.png"] = self.saved(image)
        self.assertEqual(self.find(photos)[0]["unique"], 2)

    def test_a_photo_turned_by_its_camera_note_is_the_same_photo(self):
        photo, exif = self.scene(3), Image.Exif()
        exif[ExifTags.Base.Orientation] = 6
        report, _ = self.find({"computer.png": self.saved(photo),
                               "phone.jpg": self.saved(photo.rotate(90, expand=True), "JPEG", exif=exif, quality=90)})
        self.assertEqual(report["unique"], 1)

    def test_other_files_are_listed_and_hidden_ones_ignored(self):
        report, unique = self.find({"a.png": self.saved(self.scene(4)), "notes.txt": b"hello", "broken.jpg": b"not a photo",
                                    "__MACOSX/._a.png": b"x", ".hidden.png": b"x"})
        self.assertEqual(report["skipped"], [{"file": "notes.txt", "reason": "not a picture"},
                                             {"file": "broken.jpg", "reason": "cannot be read"}])
        self.assertEqual(list(unique), ["a.png"])
        self.assertIn("no pictures", self.find({"notes.txt": b"hello"})[0])

    def test_unsafe_and_colliding_paths_never_reach_the_output(self):
        data = self.saved(self.scene(1))
        for path in ("../outside.png", "/root.png", "C:/outside.png", "A.png"):
            with self.subTest(path=path):
                message, output = self.find({"a.png": data, path: data})
                self.assertIsNone(output)
                self.assertIn("path", message)

    def test_animated_images_are_never_reduced_to_the_first_frame(self):
        first = self.scene(1)
        gif = self.saved(first, "GIF", save_all=True, append_images=[self.scene(2)])
        report, unique = self.find({"still.png": self.saved(first), "motion.gif": gif})
        self.assertEqual(list(unique), ["still.png"])
        self.assertEqual(report["skipped"][0]["file"], "motion.gif")

    def test_the_same_zip_gives_the_same_files(self):
        photos = {f"{seed}.png": self.saved(self.scene(seed)) for seed in (5, 6)}
        self.assertEqual(self.find(photos), self.find(photos))


class PhotoMosaic(unittest.TestCase):
    """Photos are recognised in the mosaic by a colour of their own, as tint 0 and PNG keep every pixel."""
    TILE = 20

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = tmp.name

    def build(self, picture, photos, save=None, **settings):
        """The mosaic and what is told about it. Photos are pictures, or bytes to put into the ZIP as they are."""
        source, album = os.path.join(self.tmp, "picture.png"), os.path.join(self.tmp, "album.zip")
        picture.save(source, **(save or {}))
        with zipfile.ZipFile(album, "w") as archive:
            for name, photo in photos.items():
                if not isinstance(photo, bytes):
                    data = io.BytesIO()
                    photo.save(data, "PNG")
                    photo = data.getvalue()
                archive.writestr(name, photo)
        settings = {"tint": 0, "format": "png", "photos_across": 10, "size": 10 * self.TILE, **settings}
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "image.composite.photo-mosaic@1", "settings": settings, "output_dir": self.tmp,
            "inputs": {"image": {"path": source}, "photos": {"path": album}}}}
        done = subprocess.run([sys.executable, "-I", ADAPTER], input=json.dumps(request) + "\n", capture_output=True,
                              text=True, encoding="utf-8", check=True)
        reply = json.loads(done.stdout)
        if "error" in reply:
            return None, reply["error"]["data"]
        made = reply["result"]["outputs"]["image"]
        with Image.open(made["path"]) as image:
            image.load()
        return image, made["props"]

    def grid(self, mosaic, wide=TILE, tall=TILE):
        """The colour in the middle of each place."""
        return [[mosaic.convert("RGB").getpixel((x * wide + wide // 2, y * tall + tall // 2))
                 for x in range(mosaic.width // wide)] for y in range(mosaic.height // tall)]

    @staticmethod
    def plain(*colours):
        return {f"{n}.png": Image.new("RGB", (64, 64), colour) for n, colour in enumerate(colours)}

    def test_every_place_gets_the_photo_that_fits_it(self):
        picture = Image.new("RGB", (400, 200), (190, 40, 30))
        picture.paste((30, 60, 170), (200, 0, 400, 200))
        photos = self.plain((200, 30, 30), (20, 60, 180), (30, 160, 60), (240, 240, 240))
        mosaic, props = self.build(picture, photos, apart=0)
        self.assertEqual(mosaic.size, (200, 100))
        for row in self.grid(mosaic):
            self.assertEqual(row, [(200, 30, 30)] * 5 + [(20, 60, 180)] * 5)
        self.assertEqual((props["places"], props["photos"], props["photos_used"]), (50, 4, 2))

    def test_edges_meet_edges(self):
        """Two photos with one average colour: only their halves tell which one fits an edge in the picture."""
        dark_left = Image.new("RGB", (64, 64), "black")
        dark_left.paste("white", (32, 0, 64, 64))
        picture = Image.new("RGB", (400, 400), "black")
        for x in range(0, 400, 40):
            picture.paste("white", (x + 20, 0, x + 40, 400))
        mosaic, props = self.build(picture, {"a.png": ImageOps.mirror(dark_left), "b.png": dark_left}, apart=0)
        self.assertEqual(props["photos_used"], 1)
        self.assertEqual(mosaic.getpixel((2, 10))[0], 0)
        self.assertEqual(mosaic.getpixel((17, 10))[0], 255)
        # and the same lying down
        photos = {"a.png": ImageOps.flip(dark_left.rotate(-90)), "b.png": dark_left.rotate(-90)}
        mosaic, props = self.build(picture.rotate(-90), photos, apart=0)
        self.assertEqual(props["photos_used"], 1)
        self.assertEqual((mosaic.getpixel((10, 2))[0], mosaic.getpixel((10, 17))[0]), (0, 255))

    def test_a_photo_and_its_copies_keep_their_distance(self):
        shades = [(100 + 12 * (n % 4), 60 + 12 * (n // 4 % 4), 60 + 30 * (n // 16)) for n in range(40)]
        photos = self.plain(*shades)
        copy = Image.new("RGB", (90, 90), (101, 60, 61))       # the first photo again, saved a little differently
        mosaic, props = self.build(Image.new("RGB", (400, 400), (115, 75, 80)), {**photos, "copy.png": copy}, apart=2)
        self.assertEqual(props["photos"], 41)
        rows = [[(100, 60, 60) if colour == (101, 60, 61) else colour for colour in row] for row in self.grid(mosaic)]
        for y, row in enumerate(rows):
            for x, colour in enumerate(row):
                near = [rows[b][a] for b in range(max(0, y - 2), min(10, y + 3))
                        for a in range(max(0, x - 2), min(10, x + 3)) if (a, b) != (x, y)]
                self.assertNotIn(colour, near, (x, y))
        self.assertGreater(props["photos_used"], 12)            # nine would do to keep them apart

    def test_many_copies_of_the_best_photo_do_not_crowd_out_the_others(self):
        photos = {f"copy{n}.png": Image.new("RGB", (20, 20), (90, 120, 60)) for n in range(120)}
        photos |= self.plain(*[(100 + 12 * (n % 5), 60 + 12 * (n // 5), 60) for n in range(30)])
        mosaic, _ = self.build(Image.new("RGB", (200, 200), (90, 120, 60)), photos, apart=2)
        rows = self.grid(mosaic)
        self.assertIn((90, 120, 60), [colour for row in rows for colour in row])
        for y, row in enumerate(rows):
            for x, colour in enumerate(row):
                near = [rows[b][a] for b in range(max(0, y - 2), min(10, y + 3))
                        for a in range(max(0, x - 2), min(10, x + 3)) if (a, b) != (x, y)]
                self.assertNotIn(colour, near, (x, y))

    def test_all_photos_have_a_chance(self):
        """The first fits best, but not so much better that it may be used everywhere."""
        photos = self.plain((120, 120, 120), (125, 120, 120), (120, 120, 126), (114, 120, 120))
        _, props = self.build(Image.new("RGB", (200, 200), (120, 120, 120)), photos, apart=0)
        self.assertEqual(props["photos_used"], 4)

    def too_close(self, mosaic, apart):
        """The places with the same photo within this distance, counted by eye."""
        rows = self.grid(mosaic)
        return [(x, y) for y, row in enumerate(rows) for x, colour in enumerate(row)
                if any(rows[b][a] == colour for b in range(max(0, y - apart), min(len(rows), y + apart + 1))
                       for a in range(max(0, x - apart), min(len(row), x + apart + 1)) if (a, b) != (x, y))]

    def test_photos_keep_their_distance_when_there_are_just_enough(self):
        grey = Image.new("RGB", (200, 200), (148, 148, 148))
        photos = self.plain(*[(n, n, n) for n in (0, 156, 213, 255)])
        mosaic, props = self.build(grey, photos, photos_across=5, size=200, apart=1)
        self.assertEqual(self.too_close(self.shrink(mosaic, 40), 1), [])
        self.assertEqual((props["photos_too_close"], props["photos_used"]), (0, 4))
        # from the fewest that can do it up to more than can be around one place
        busy = Image.radial_gradient("L").convert("RGB")
        for apart in (1, 2, 3):
            side = apart + 1
            for count in (side ** 2, side ** 2 + 1, 2 * apart * side, 2 * apart * side + 1, (2 * apart + 1) ** 2):
                with self.subTest(apart=apart, photos=count):
                    photos = self.plain(*[(n * 5, n * 5, 40 * (n % 5)) for n in range(count)])
                    mosaic, props = self.build(busy, photos, photos_across=17, size=17 * self.TILE, apart=apart)
                    self.assertEqual((props["photos_too_close"], self.too_close(mosaic, apart)), (0, []))

    def test_a_narrow_mosaic_needs_fewer_photos(self):
        photos = self.plain(*[(n, n, n) for n in (0, 60, 120, 180, 240)])
        for size, wide in (((1000, 40), 25), ((40, 1000), 25)):
            with self.subTest(size=size):
                mosaic, props = self.build(Image.linear_gradient("L").convert("RGB").resize(size), photos, apart=4,
                                           photos_across=wide, size=wide * self.TILE)
                self.assertEqual((props["places"], props["photos_too_close"], self.too_close(mosaic, 4)), (25, 0, []))

    def test_tells_how_often_photos_come_too_close(self):
        photos = self.plain(*[(n, n, n) for n in (0, 156, 255)])        # two by two places need four
        mosaic, props = self.build(Image.new("RGB", (200, 200), (148, 148, 148)), photos, apart=1)
        close = self.too_close(mosaic, 1)
        self.assertTrue(close)
        self.assertEqual(props["photos_too_close"], len(close))

    def shrink(self, mosaic, tile):
        """The mosaic as if its photos had the usual size."""
        return mosaic.resize([side * self.TILE // tile for side in mosaic.size], Image.Resampling.NEAREST)

    def test_two_photos_are_enough(self):
        mosaic, props = self.build(Image.new("RGB", (300, 300), "gray"), self.plain("black", "white"), apart=20)
        self.assertEqual(props["photos_used"], 2)
        self.assertEqual({colour for row in self.grid(mosaic) for colour in row}, {(0, 0, 0), (255, 255, 255)})

    def test_tint_moves_the_photos_towards_the_picture(self):
        photo = Image.new("RGB", (64, 64), (100, 100, 100))
        ImageDraw.Draw(photo).line((0, 32, 64, 32), fill=(140, 140, 140), width=2)
        picture = Image.new("RGB", (200, 200), (180, 60, 100))
        for tint, wanted in ((0, (100, 100, 100)), (0.5, (140, 80, 100)), (1, (180, 60, 100))):
            with self.subTest(tint=tint):
                mosaic, _ = self.build(picture, {"a.png": photo}, tint=tint)
                found = mosaic.convert("RGB").getpixel((10, 2))
                self.assertLess(max(abs(a - b) for a, b in zip(found, wanted)), 5, found)
        line = mosaic.convert("RGB").getpixel((10, 10))
        self.assertGreater(line[1], found[1] + 15)              # the photo itself can still be seen

    def test_a_full_tint_shows_the_picture_smoothly(self):
        """A slope from corner to corner: every pixel has to come near it, without steps from photo to photo."""
        slope = Image.linear_gradient("L").resize((200, 200))
        picture = Image.merge("RGB", (slope, slope.rotate(90), ImageOps.invert(slope)))
        mosaic, _ = self.build(picture, self.plain((128, 128, 128)), tint=1)
        apart = ImageChops.difference(mosaic.convert("RGB"), picture)
        self.assertLess(max(high for _, high in apart.getextrema()), 7)
        mosaic, _ = self.build(picture, self.plain((128, 128, 128)), tint=1, photos_across=5, size=200)
        inside = [mosaic.getpixel((60, y))[0] for y in range(80, 120)]          # down through one photo of 40 pixels
        self.assertLess(max(abs(a - b) for a, b in zip(inside, inside[1:])), 4)

    def test_the_large_picture_keeps_its_shape(self):
        """A circle in it stays a circle with photos of any shape, also when it is a cut-out."""
        for see_through in (False, True):
            picture = Image.new("RGBA", (800, 400), (0, 0, 0, 0) if see_through else "white")
            ImageDraw.Draw(picture).ellipse((250, 50, 550, 350), fill="blue")
            for shape in ("square", "landscape", "portrait"):
                with self.subTest(shape, see_through=see_through):
                    mosaic, _ = self.build(picture, self.plain((128, 128, 128)), tint=1, photo_shape=shape,
                                           photos_across=60, size=1200)
                    seen = mosaic.getchannel("A") if see_through else ImageOps.invert(mosaic.convert("RGB").getchannel("R"))
                    left, top, right, bottom = seen.point(lambda v: 255 * (v > 127)).getbbox()
                    self.assertAlmostEqual(right - left, 450, delta=32)
                    self.assertAlmostEqual(bottom - top, 450, delta=32)

    def test_hidden_colours_of_a_cutout_do_not_show(self):
        picture = Image.new("RGBA", (400, 400), (0, 0, 0, 0))
        ImageDraw.Draw(picture).ellipse((33, 33, 367, 367), fill=(250, 220, 0, 255))
        photos = self.plain((250, 220, 0), (120, 100, 0), (20, 20, 20))
        mosaic, props = self.build(picture, photos, apart=0)
        self.assertEqual(props["photos_used"], 1)
        mosaic, _ = self.build(picture, photos, apart=0, tint=1)
        shown = [pixel for pixel in mosaic.get_flattened_data() if pixel[3]]
        self.assertGreater(min(pixel[0] for pixel in shown), 235)

    def test_places_at_the_rim_of_a_cutout(self):
        """A place is filled when half of it or more is covered."""
        for covered, places in ((52, 30), (48, 20)):        # 60% and 40% of the third place, as each is 20 wide
            picture = Image.new("RGBA", (200, 200), (0, 0, 0, 0))
            picture.paste((0, 0, 200, 255), (0, 0, covered, 200))
            with self.subTest(covered):
                _, props = self.build(picture, self.plain("blue"))
                self.assertEqual(props["places"], places)

    def test_photos_are_judged_by_the_part_that_is_shown(self):
        """The red sides of the first photo are cut off in a portrait, and then it fits better than the other one."""
        sides = Image.new("RGB", (90, 60), "red")
        sides.paste((0, 160, 0), (25, 0, 65, 60))
        photos = {"sides.png": sides, "other.png": Image.new("RGB", (60, 90), (60, 160, 60))}
        mosaic, _ = self.build(Image.new("RGB", (200, 200), (0, 160, 0)), photos, photo_shape="portrait", apart=0)
        shown = [colour for row in self.grid(mosaic, 20, 30) for colour in row]
        self.assertGreater(shown.count((0, 160, 0)), len(shown) / 2)

    def test_transparent_places_stay_empty(self):
        picture = Image.new("RGBA", (200, 200), (0, 0, 0, 0))
        ImageDraw.Draw(picture).rectangle((0, 0, 99, 199), fill=(200, 30, 30, 255))
        for kind, empty in (("png", (255, 255, 255, 0)), ("jpg", (255, 255, 255, 255))):
            with self.subTest(kind):
                mosaic, props = self.build(picture, self.plain((200, 30, 30)), format=kind)
                self.assertEqual(props["places"], 50)
                self.assertEqual(mosaic.convert("RGBA").getpixel((150, 100)), empty)
                self.assertGreater(mosaic.convert("RGBA").getpixel((50, 100))[0], 190)
                self.assertLess(mosaic.convert("RGBA").getpixel((50, 100))[1], 40)
        clear = Image.new("RGBA", (50, 50), (0, 0, 0, 0))
        self.assertIn("transparent", self.build(clear, self.plain("red"))[1]["message"])

    def test_shapes_and_sizes(self):
        """The photos are cut to their shape, not stretched: the ring in the middle stays round."""
        ring = Image.new("RGB", (600, 300), "white")
        ImageDraw.Draw(ring).ellipse((250, 100, 350, 200), fill="black")
        for shape, size, photo in (("square", (400, 200), (40, 40)), ("landscape", (400, 189), (40, 27)),
                                   ("portrait", (400, 180), (40, 60))):
            with self.subTest(shape):
                mosaic, _ = self.build(Image.new("RGB", (800, 400), "gray"), {"a.png": ring}, photo_shape=shape, size=400)
                self.assertEqual(mosaic.size, size)
                one = ImageOps.invert(mosaic.convert("L").crop((0, 0, *photo))).point(lambda v: 255 * (v > 127))
                left, top, right, bottom = one.getbbox()
                self.assertLessEqual(abs((right - left) - (bottom - top)), 1)
                self.assertGreater(right - left, 5)
        self.assertIn("at least 40 pixels", self.build(ring, {"a.png": ring}, size=39)[1]["message"])
        self.assertIn("size up to 17300", self.build(ring.crop((0, 0, 300, 300)), {"a.png": ring}, size=20000)[1]["message"])
        tall, _ = self.build(Image.new("RGB", (200, 400), "gray"), {"a.png": ring}, size=400)
        self.assertEqual(tall.size, (200, 400))

    def test_any_size_of_picture(self):
        sizes = [(1, 1), (1, 300), (3000, 8), *((n, n) for n in range(490, 511)), *((n, 333) for n in range(330, 340))]
        for size in sizes:
            with self.subTest(size):
                mosaic, _ = self.build(Image.new("RGB", size, "gray"), self.plain("gray"), size=70, photos_across=7)
                self.assertEqual(max(mosaic.size), 70)

    def test_photos_as_phones_save_them(self):
        """Lying on its side with a note to turn it, and with a second picture inside."""
        photo = Image.new("RGB", (80, 80), "white")
        photo.paste("black", (0, 0, 80, 40))
        turned = Image.Exif()
        turned[ExifTags.Base.Orientation] = 3
        sideways, double = io.BytesIO(), io.BytesIO()
        photo.rotate(180).save(sideways, "JPEG", exif=turned)
        photo.save(double, "MPO", save_all=True, append_images=[Image.new("RGB", (20, 20), "red")])
        for name, data in (("sideways", sideways), ("double", double)):
            with self.subTest(name):
                mosaic, props = self.build(Image.new("RGB", (200, 200), "gray"), {"a.jpg": data.getvalue()})
                self.assertEqual((props["photos"], props["photos_skipped"]), (1, 0))
                self.assertLess(mosaic.getpixel((10, 4))[0], 20)
                self.assertGreater(mosaic.getpixel((10, 16))[0], 235)

    def test_what_is_not_a_photo_is_counted_and_left_out(self):
        moving = io.BytesIO()
        Image.new("RGB", (9, 9), "red").save(moving, "GIF", save_all=True, append_images=[Image.new("RGB", (9, 9), "blue")])
        photos = {**self.plain("green"), "notes.txt": b"hello", "broken.jpg": b"\xff\xd8\xff", "moving.gif": moving.getvalue(),
                  "__MACOSX/._0.png": b"hidden"}
        _, props = self.build(Image.new("RGB", (50, 50), "red"), photos)
        self.assertEqual((props["photos"], props["photos_skipped"]), (1, 3))
        self.assertIn("no photos", self.build(Image.new("RGB", (50, 50)), {"notes.txt": b"hello"})[1]["message"])

    def test_an_animated_picture_is_refused_and_not_reduced_to_its_first_frame(self):
        first, second = Image.new("RGB", (20, 20), "red"), Image.new("RGB", (20, 20), "blue")
        mosaic, told = self.build(first, self.plain("red", "blue"),
                                  save={"format": "GIF", "save_all": True, "append_images": [second]})
        self.assertIsNone(mosaic, "a mosaic was made from the first frame only")
        self.assertEqual(told["code"], "provider.failed")
        self.assertIn("2 frames", told["message"])
        self.assertIn("single frame", told["message"])
        self.assertNotIn("hash", told["message"])
        self.assertEqual(sorted(os.listdir(self.tmp)), ["album.zip", "picture.png"])

    def assert_refused(self, fmt, kind):
        """A picture with a second one of the same size is refused, and nothing is written."""
        first, second = Image.new("RGB", (20, 20), "red"), Image.new("RGB", (20, 20), "blue")
        mosaic, told = self.build(first, self.plain("red", "blue"),
                                  save={"format": fmt, "save_all": True, "append_images": [second]})
        with Image.open(os.path.join(self.tmp, "picture.png")) as image:
            self.assertEqual((image.format, image.n_frames), (fmt, 2))
        self.assertIsNone(mosaic, "a mosaic was made from the first picture only")
        self.assertEqual(told["code"], "provider.failed")
        self.assertIn(f"2 {kind}", told["message"])
        self.assertEqual(sorted(os.listdir(self.tmp)), ["album.zip", "picture.png"])

    def test_an_animated_png_is_refused(self):
        self.assert_refused("PNG", "frames")

    def test_an_animated_webp_is_refused(self):
        self.assert_refused("WEBP", "frames")

    def test_a_tiff_with_several_pages_is_refused(self):
        self.assert_refused("TIFF", "pages")

    def test_the_two_views_of_a_stereo_photo_are_refused(self):
        self.assert_refused("MPO", "pictures")

    def assert_accepted(self, fmt, frames, **save):
        """The mosaic is made from the red main picture."""
        mosaic, props = self.build(Image.new("RGB", (64, 64), "red"), self.plain("red", "blue"),
                                   save={"format": fmt, **save}, apart=0)
        with Image.open(os.path.join(self.tmp, "picture.png")) as image:
            self.assertEqual((image.format, image.n_frames), (fmt, frames))
        self.assertIsNotNone(mosaic, props)
        self.assertEqual({colour for row in self.grid(mosaic) for colour in row}, {(255, 0, 0)})
        self.assertEqual((props["places"], props["photos_used"]), (100, 1))

    def test_a_gif_with_one_frame_is_accepted(self):
        self.assert_accepted("GIF", 1)

    def test_a_phone_photo_with_a_small_preview_is_accepted(self):
        self.assert_accepted("MPO", 2, save_all=True, append_images=[Image.new("RGB", (20, 20), "blue")])

    def test_a_damaged_file_does_not_stop_the_rest(self):
        """Each way to compress fails in its own way."""
        for method in (zipfile.ZIP_DEFLATED, zipfile.ZIP_BZIP2, zipfile.ZIP_LZMA):
            with self.subTest(method):
                source = os.path.join(self.tmp, "picture.png")
                Image.new("RGB", (60, 60), "red").save(source)
                noise = io.BytesIO()
                Image.effect_noise((60, 60), 90).save(noise, "BMP")
                album = io.BytesIO()
                with zipfile.ZipFile(album, "w", method) as archive:
                    archive.writestr("a.bmp", noise.getvalue())
                    archive.write(source, "b.png")
                    where = archive.getinfo("a.bmp")
                data = bytearray(album.getvalue())
                middle = where.header_offset + 35 + where.compress_size // 2
                data[middle:middle + 200] = b"\xff" * 200
                path = os.path.join(self.tmp, "album.zip")
                with open(path, "wb") as f:
                    f.write(data)
                for capability, inputs, count in (
                        ("image.composite.photo-mosaic@1", {"image": {"path": source}, "photos": {"path": path}}, "photos"),
                        ("image.organize.deduplicate@1", {"photos": {"path": path}}, "photos"),
                        ("image.analyze.duplicates@1", {"archive": {"path": path}}, "images")):
                    request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
                        "capability": capability, "settings": {}, "output_dir": self.tmp, "inputs": inputs}}
                    done = subprocess.run([sys.executable, "-I", ADAPTER], input=json.dumps(request) + "\n",
                                          capture_output=True, text=True, encoding="utf-8", check=True)
                    reply = json.loads(done.stdout)
                    self.assertNotIn("error", reply)
                    outputs = reply["result"]["outputs"]
                    self.assertEqual(next(iter(outputs.values()))["props"][count], 1, capability)

    def test_colour_profiles(self):
        """The same bytes mean another colour in another profile: here red and green have changed places."""
        icc = bytearray(ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes())
        for n in range(int.from_bytes(icc[128:132], "big")):
            at = 132 + 12 * n
            swap = {b"rXYZ": b"gXYZ", b"gXYZ": b"rXYZ"}.get(bytes(icc[at:at + 4]))
            if swap:
                icc[at:at + 4] = swap
        red = Image.new("RGB", (60, 60), (255, 0, 0))
        data = io.BytesIO()
        red.save(data, "PNG", icc_profile=bytes(icc))
        mosaic, _ = self.build(red, {"a.png": data.getvalue()})
        self.assertGreater(mosaic.getpixel((5, 5))[1], 200)
        mosaic, props = self.build(red, self.plain("red", "lime"), save={"icc_profile": bytes(icc)}, apart=0)
        self.assertEqual((mosaic.getpixel((5, 5))[:3], props["photos_used"]), ((0, 255, 0), 1))

    def test_the_same_photos_give_the_same_mosaic(self):
        photos = self.plain(*[(n * 6, 255 - n * 6, n * 3) for n in range(40)])
        with Image.open(IMG) as picture:
            first, second = (self.build(picture, photos, tint=0.3)[0].tobytes() for _ in range(2))
        self.assertEqual(first, second)


class LargePhotoTests(unittest.TestCase):
    def test_a_200_megapixel_phone_photo_is_not_taken_for_a_bomb(self):
        # 16320 x 12240 is what 200 MP phone cameras save; Pillow alone refuses it as a possible decompression bomb
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "phone.png")
            Image.new("1", (16320, 12240)).save(path)
            src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")
            script = ("import sys; sys.path.insert(0, sys.argv[1]); import adapter; from PIL import Image; "
                      "print(*Image.open(sys.argv[2]).size)")
            done = subprocess.run([sys.executable, "-I", "-c", script, src, path], capture_output=True, text=True)
            self.assertEqual(done.stdout.split(), ["16320", "12240"], done.stderr[-2000:])


if __name__ == "__main__":
    unittest.main()
