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

from PIL import ExifTags, Image, ImageDraw, ImageOps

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


if __name__ == "__main__":
    unittest.main()
