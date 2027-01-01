"""Provider tests for colour-science LUT adapter."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

from PIL import Image, ImageCms

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")
IMG = os.path.join(ROOT, "conformance", "fixtures", "image", "landscape.png")
SPEC = os.path.join(ROOT, "conformance", "fixtures", "data", "sample.json")

def _swapped_profile():
    """An RGB profile whose red and green are swapped, so ignoring it is obvious."""
    icc = bytearray(ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes())
    tags = {bytes(icc[132 + 12 * i:136 + 12 * i]): 132 + 12 * i for i in range(int.from_bytes(icc[128:132], "big"))}
    red, green = tags[b"rXYZ"], tags[b"gXYZ"]
    icc[red + 4:red + 12], icc[green + 4:green + 12] = icc[green + 4:green + 12], icc[red + 4:red + 12]
    return bytes(icc)


class ColourScienceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def call(self, *requests):
        lines = "".join(json.dumps({"jsonrpc": "2.0", "id": i, **r}) + "\n" for i, r in enumerate(requests))
        env = {**os.environ, "PYTHONUTF8": "1"}
        out = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=lines, capture_output=True,
                             text=True, encoding="utf-8", env=env).stdout
        return [json.loads(line) for line in out.splitlines()]

    def test_create_convert_and_apply_lut(self):
        lut = self.call({"method": "invoke", "params": {
            "capability": "color.lut.create@1", "settings": {"preset": "warm", "size": 9, "strength": 1.0},
            "inputs": {"spec": {"path": SPEC, "format": "json"}}, "output_dir": tempfile.mkdtemp(dir=self.tmp),
        }})[0]["result"]["outputs"]["lut"]
        self.assertEqual(lut["format"], "cube")
        self.assertEqual(lut["props"]["size"], 9)

        conv = self.call({"method": "invoke", "params": {
            "capability": "color.lut.convert@1", "settings": {"format": "spi3d", "size": 5},
            "inputs": {"lut": {"path": lut["path"], "format": "cube"}}, "output_dir": tempfile.mkdtemp(dir=self.tmp),
        }})[0]["result"]["outputs"]["lut"]
        self.assertEqual(conv["format"], "spi3d")
        self.assertEqual(conv["props"]["size"], 5)

        img = self.call({"method": "invoke", "params": {
            "capability": "image.adjust.apply-lut@1",
            "settings": {"lut_path": lut["path"], "preset": "warm", "strength": 0.8},
            "inputs": {"image": {"path": IMG, "format": "png"}}, "output_dir": tempfile.mkdtemp(dir=self.tmp),
        }})[0]["result"]["outputs"]["image"]
        self.assertEqual((img["props"]["width"], img["props"]["height"]), (480, 320))

    def test_apply_lut_scales_16_bit_grays(self):
        photo = os.path.join(self.tmp, "deep.png")
        Image.new("I;16", (8, 8), 20000).save(photo)  # 78 in 8-bit
        out = self.call({"method": "invoke", "params": {
            "capability": "image.adjust.apply-lut@1", "settings": {"preset": "identity"},
            "inputs": {"image": {"path": photo, "format": "png"}}, "output_dir": self.tmp,
        }})[0]["result"]["outputs"]["image"]
        with Image.open(out["path"]) as result:
            self.assertEqual(result.getpixel((4, 4)), (78, 78, 78))

    def test_apply_lut_reads_32_bit_grays(self):
        for mode, value in (("I", 32768), ("F", 0.5)):
            with self.subTest(mode=mode):
                photo = os.path.join(self.tmp, "deep.tif")
                Image.new(mode, (8, 8), value).save(photo)
                out = self.call({"method": "invoke", "params": {
                    "capability": "image.adjust.apply-lut@1", "settings": {"preset": "identity"},
                    "inputs": {"image": {"path": photo, "format": "tiff"}}, "output_dir": self.tmp,
                }})[0]["result"]["outputs"]["image"]
                with Image.open(out["path"]) as result:
                    self.assertEqual(result.getpixel((4, 4)), (128, 128, 128))

    def test_apply_lut_refuses_32_bit_values_without_a_known_brightness(self):
        for mode, value, note in (("I", 70000, "0 to 65535"), ("I", -1, "0 to 65535"),
                                  ("F", 255.0, "0 is black"), ("F", float("nan"), "0 is black")):
            with self.subTest(mode=mode, value=value):
                photo = os.path.join(self.tmp, "deep.tif")
                Image.new(mode, (8, 8), value).save(photo)
                reply = self.call({"method": "invoke", "params": {
                    "capability": "image.adjust.apply-lut@1", "settings": {"preset": "identity"},
                    "inputs": {"image": {"path": photo, "format": "tiff"}}, "output_dir": self.tmp,
                }})[0]
                self.assertIn(note, reply.get("error", {}).get("message", ""))

    def test_apply_lut_refuses_animations_and_pages_before_writing(self):
        frames = [Image.new("RGB", (8, 8), c) for c in ("red", "blue", "green")]
        for ext in ("gif", "webp", "png", "tiff", "mpo"):
            with self.subTest(ext=ext):
                photo = os.path.join(self.tmp, f"moving.{ext}")
                frames[0].save(photo, save_all=True, append_images=frames[1:], duration=100)
                out_dir = os.path.join(self.tmp, f"out-{ext}")
                os.makedirs(out_dir)
                reply = self.call({"method": "invoke", "params": {
                    "capability": "image.adjust.apply-lut@1", "settings": {"preset": "identity"},
                    "inputs": {"image": {"path": photo, "format": ext}}, "output_dir": out_dir,
                }})[0]
                self.assertIn("single-frame", reply.get("error", {}).get("message", ""))
                self.assertEqual(os.listdir(out_dir), [])

    def test_apply_lut_reads_a_phone_photo_with_a_small_preview(self):
        photo = os.path.join(self.tmp, "phone.jpg")
        Image.new("RGB", (32, 16), (128, 128, 128)).save(photo, "MPO", save_all=True,
                                                         append_images=[Image.new("RGB", (8, 4), "red")])
        out = self.call({"method": "invoke", "params": {
            "capability": "image.adjust.apply-lut@1", "settings": {"preset": "identity"},
            "inputs": {"image": {"path": photo, "format": "jpg"}}, "output_dir": self.tmp,
        }})[0]["result"]["outputs"]["image"]
        with Image.open(out["path"]) as result:
            self.assertEqual(result.size, (32, 16))

    def test_json_with_a_byte_order_mark_is_read(self):
        spec = os.path.join(self.tmp, "marked.json")
        with open(spec, "w", encoding="utf-8-sig") as f:
            json.dump({"preset": "cool"}, f)
        res = self.call({"method": "invoke", "params": {
            "capability": "color.lut.create@1", "inputs": {"spec": {"path": spec, "format": "json"}},
            "output_dir": self.tmp,
        }})[0]
        self.assertEqual(res["result"]["outputs"]["lut"]["props"]["preset"], "cool")

    def test_invalid_spec_cannot_silently_produce_a_lut(self):
        requests = []
        for i, sample in enumerate(("{", "[]", '{"preset":"wram"}', '{"size":66}', '{"strength":-1}')):
            spec = os.path.join(self.tmp, f"look-{i}.json")
            with open(spec, "w", encoding="utf-8") as f:
                f.write(sample)
            requests.append({"method": "invoke", "params": {
                "capability": "color.lut.create@1", "inputs": {"spec": {"path": spec, "format": "json"}},
                "output_dir": self.tmp,
            }})
        responses = self.call(*requests)
        self.assertEqual(len(responses), len(requests))
        for response in responses:
            self.assertIn("error", response)
        self.assertFalse(any(name.endswith(".cube") for name in os.listdir(self.tmp)))

    def test_apply_lut_keeps_exif_orientation(self):
        photo = os.path.join(self.tmp, "sideways.jpg")
        source = Image.new("RGB", (40, 20), (200, 100, 50))
        exif = source.getexif()
        exif[274] = 6  # rotate 90 degrees to display
        source.save(photo, exif=exif)
        out = self.call({"method": "invoke", "params": {
            "capability": "image.adjust.apply-lut@1", "settings": {"preset": "identity"},
            "inputs": {"image": {"path": photo, "format": "jpeg"}}, "output_dir": self.tmp,
        }})[0]["result"]["outputs"]["image"]
        self.assertEqual((out["props"]["width"], out["props"]["height"]), (20, 40))

    def test_apply_lut_reads_colours_through_the_embedded_profile(self):
        for mode, color, expected in (("RGB", (200, 30, 40), (30, 200, 40, 255)), ("RGBA", (200, 30, 40, 90), (30, 200, 40, 90)),
                                      ("L", 90, (90, 90, 90, 255))):          # an RGB profile cannot describe gray pixels
            with self.subTest(mode=mode):
                photo = os.path.join(self.tmp, "wide.png")
                Image.new(mode, (8, 8), color).save(photo, icc_profile=_swapped_profile())
                out = self.call({"method": "invoke", "params": {
                    "capability": "image.adjust.apply-lut@1", "settings": {"preset": "warm", "strength": 0.0},
                    "inputs": {"image": {"path": photo}}, "output_dir": self.tmp,
                }})[0]["result"]["outputs"]["image"]
                with Image.open(out["path"]) as im:
                    for got, want in zip(im.convert("RGBA").getpixel((4, 4)), expected):
                        self.assertAlmostEqual(got, want, delta=2)

    def test_resampling_keeps_the_input_domain(self):
        source = os.path.join(self.tmp, "wide.cube")
        rows = "".join(f"{r} {g} {b}\n" for b in (0, 1) for g in (0, 1) for r in (0, 1))
        with open(source, "w", encoding="utf-8") as f:
            f.write("LUT_3D_SIZE 2\nDOMAIN_MIN 0 0 0\nDOMAIN_MAX 4 4 4\n" + rows)
        out = self.call({"method": "invoke", "params": {
            "capability": "color.lut.convert@1", "settings": {"format": "cube", "size": 3},
            "inputs": {"lut": {"path": source, "format": "cube"}}, "output_dir": self.tmp,
        }})[0]["result"]["outputs"]["lut"]
        with open(out["path"], encoding="utf-8") as f:
            lines = [line.split() for line in f if line.strip()]
        domain_max = next(line for line in lines if line[0] == "DOMAIN_MAX")
        self.assertEqual([float(v) for v in domain_max[1:]], [4.0, 4.0, 4.0])
        middle = [line for line in lines if line[0][0].isdigit()][13]
        self.assertEqual([float(v) for v in middle], [0.5, 0.5, 0.5])

    def test_names_formats_that_can_hold_the_lut(self):
        for size_line, fmt in (("LUT_1D_SIZE 2\n0 0 0\n1 1 1\n", "spi3d"),
                               ("LUT_3D_SIZE 2\n" + "0 0 0\n" * 8, "spi1d")):
            path = os.path.join(self.tmp, "in.cube")
            with open(path, "w", encoding="utf-8") as f:
                f.write(size_line)
            response = self.call({"method": "invoke", "params": {
                "capability": "color.lut.convert@1", "settings": {"format": fmt},
                "inputs": {"lut": {"path": path, "format": "cube"}}, "output_dir": self.tmp,
            }})[0]
            self.assertIn("choose cube or csp", response["error"]["message"])


    def grade(self, image, settings, name="photo.png", **options):
        path = os.path.join(self.tmp, name)
        image.save(path, **options)
        response = self.call({"method": "invoke", "params": {
            "capability": "image.adjust.apply-lut@1", "settings": settings,
            "inputs": {"image": {"path": path}}, "output_dir": tempfile.mkdtemp(dir=self.tmp)}})[0]
        self.assertNotIn("error", response, response.get("error"))
        with Image.open(response["result"]["outputs"]["image"]["path"]) as result:
            result.load()
            return result

    def test_reads_a_lut_that_starts_with_a_byte_order_mark(self):
        lut = os.path.join(self.tmp, "swap.cube")
        rows = [f"{b} {g} {r}" for b in (0, 1) for g in (0, 1) for r in (0, 1)]     # swaps red and blue
        with open(lut, "w", encoding="utf-8-sig") as f:
            f.write("LUT_3D_SIZE 2\n" + "\n".join(rows) + "\n")
        result = self.grade(Image.new("RGB", (8, 8), (255, 0, 0)), {"lut_path": lut}, dpi=(300, 300))
        self.assertEqual(result.getpixel((4, 4)), (0, 0, 255))
        self.assertEqual(round(result.info["dpi"][0]), 300)

    INVERT = "".join(f"{1 - r}.0 {1 - g}.0 {1 - b}.0\n" for b in (0, 1) for g in (0, 1) for r in (0, 1))

    def lut(self, text, name="look.cube", encoding="utf-8"):
        path = os.path.join(self.tmp, name)
        with open(path, "w", encoding=encoding) as f:
            f.write(text)
        return path

    def refusals(self, path):
        """What applying and converting a LUT say about it."""
        photo = os.path.join(self.tmp, "photo.png")
        Image.new("RGB", (4, 4), "red").save(photo)
        replies = self.call(
            {"method": "invoke", "params": {"capability": "image.adjust.apply-lut@1", "settings": {"lut_path": path},
                                            "inputs": {"image": {"path": photo}}, "output_dir": self.tmp}},
            {"method": "invoke", "params": {"capability": "color.lut.convert@1", "settings": {"format": "csp"},
                                            "inputs": {"lut": {"path": path}}, "output_dir": self.tmp}})
        return [reply["error"]["message"] for reply in replies]

    def test_reads_titles_in_any_encoding(self):
        for encoding in ("utf-8", "cp1252", "utf-16"):
            for name in ("look.cube", "LOOK.CUBE", "caf\u00e9.cube"):
                with self.subTest(encoding=encoding, name=name):
                    path = self.lut('TITLE "\u00c9t\u00e9"\nLUT_3D_SIZE 2\n' + self.INVERT, name, encoding)
                    result = self.grade(Image.new("RGB", (4, 4), (255, 0, 0)), {"lut_path": path})
                    self.assertEqual(result.getpixel((1, 1)), (0, 255, 255))

    def test_damaged_luts_are_refused(self):
        whole = "LUT_3D_SIZE 2\n" + self.INVERT
        for text, message in ((whole.replace("1.0", "nan", 1), "not numbers"), (whole.replace("1.0", "inf", 1), "not numbers"),
                              (whole[:-20], "damaged or incomplete"), ("<html>Not found</html>", "damaged or incomplete"), ("", "damaged or incomplete")):
            with self.subTest(text=text[:40]):
                for refusal in self.refusals(self.lut(text)):
                    self.assertIn(message, refusal)
                    self.assertIn("'look.cube'", refusal)

    def test_names_the_formats_it_reads(self):
        for refusal in self.refusals(self.lut("0 512 1023\n0 0 0\n", "look.3dl")):
            self.assertIn("Export the look as one of: .cube", refusal)

    def test_spi3d_refuses_a_wider_range(self):
        path = self.lut("LUT_3D_SIZE 2\nDOMAIN_MIN 0 0 0\nDOMAIN_MAX 4 4 4\n" + self.INVERT)
        reply = self.call({"method": "invoke", "params": {
            "capability": "color.lut.convert@1", "settings": {"format": "spi3d"},
            "inputs": {"lut": {"path": path}}, "output_dir": self.tmp}})[0]
        self.assertIn("covers 0 to 4: choose cube or csp", reply["error"]["message"])

    def test_a_spec_written_by_powershell_is_read(self):
        path = self.lut('{"preset": "cool"}', "look.json", "utf-16")
        reply = self.call({"method": "invoke", "params": {
            "capability": "color.lut.create@1", "inputs": {"spec": {"path": path}}, "output_dir": self.tmp}})[0]
        self.assertEqual(reply["result"]["outputs"]["lut"]["props"]["preset"], "cool")

    def test_every_part_of_a_large_photo_is_graded_alike(self):
        # Large photos are graded in blocks: the same column has to look the same from top to bottom.
        column = Image.linear_gradient("L").rotate(90).resize((700, 1)).convert("RGB")
        small = self.grade(column, {"preset": "warm"})
        large = self.grade(column.resize((700, 900)), {"preset": "warm"})
        self.assertEqual(large.tobytes(), small.tobytes() * 900)

    def test_a_damaged_colour_profile_does_not_stop_the_photo(self):
        icc = bytearray(ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes())
        icc[128:] = bytes(len(icc) - 128)
        result = self.grade(Image.new("RGB", (8, 8), "white"), {"preset": "warm"}, icc_profile=bytes(icc))
        self.assertEqual(result.size, (8, 8))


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
