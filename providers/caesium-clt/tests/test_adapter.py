"""Provider tests for caesium-clt adapter."""
import base64
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")
IMG = os.path.join(ROOT, "conformance", "fixtures", "image", "landscape.png")
PHOTO = os.path.join(ROOT, "conformance", "fixtures", "image", "panorama-left.jpg")
GIF = os.path.join(ROOT, "conformance", "fixtures", "image", "anim.gif")
ROTATED_JPEG = (
    "/9j/4AAQSkZJRgABAQAAAQABAAD/4QAiRXhpZgAATU0AKgAAAAgAAQESAAMAAAABAAYAAAAAAAD/2wBDAAgGBgcGBQgHBwcJCQgK"
    "DBQNDAsLDBkSEw8UHRofHh0aHBwgJC4nICIsIxwcKDcpLDAxNDQ0Hyc5PTgyPC4zNDL/2wBDAQkJCQwLDBgNDRgyIRwhMjIyMjIy"
    "MjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjL/wAARCAABAAEDASIAAhEBAxEB/8QAHwAAAQUBAQEB"
    "AQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAk"
    "M2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKj"
    "pKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/8QAHwEAAwEBAQEBAQEBAQAAAAAA"
    "AAECAwQFBgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3AAECAxEEBSExBhJBUQdhcRMiMoEIFEKRobHBCSMzUvAVYnLRChYkNOEl"
    "8RcYGRomJygpKjU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVmZ2hpanN0dXZ3eHl6goOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmq"
    "srO0tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4uPk5ebn6Onq8vP09fb3+Pn6/9oADAMBAAIRAxEAPwD5/ooooA//2Q=="
)
ALPHA_WEBP = (      # 8x8, transparent, with a colour profile and an orientation tag
    "UklGRiwBAABXRUJQVlA4WAoAAAA4AAAABwAABwAASUNDUIQAAAAAAAAAAAAAAAAAAAAAAAAAUkdCIFhZWiAAAAAAAAAAAAAAAABhY3Nw"
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
    "AAAAAAAAAAAAAAAAAABBTFBIDQAAAAEP8K3/iIgw/xH9jwcAVlA4IEoAAADwAgCdASoIAAgAAMASJagCdLoB+AH4gTAC3/wQ7Co00ABh"
    "e3pH/++D6Udwj8ft/vi//HF/98Av/xnOy7/fAL/8Z1/lSH/ykQAAAEVYSUYaAAAATU0AKgAAAAgAAQESAAMAAAABAAYAAAAAAAA="
)

sys.path.insert(0, os.path.dirname(ADAPTER))
import adapter  # noqa: E402
MOVING_WEBP = (      # 16x16, four frames shown for 100, 200, 300 and 400 ms
    "UklGRuYAAABXRUJQVlA4WAoAAAACAAAADwAADwAAQU5JTQYAAAAAAAAAAABBTk1GKAAAAAAAAAAAAA8AAA8AAGQAAAJWUDhMDwAAAC8PwAMABxD9"
    "j/4HIqL/AQBBTk1GKAAAAAAAAAAAAA8AAA8AAMgAAABWUDhMDwAAAC8PwAMAB9D/iP4HIqL/AQBBTk1GKAAAAAAAAAAAAA8AAA8AACwBAABWUDhM"
    "DwAAAC8PwAMABxDR//4HIqL/AQBBTk1GKgAAAAAAAAAAAA8AAA8AAJABAABWUDhMEQAAAC8PwAMAB9D//ve//4GI6H8AAA=="
)
MOVING_PNG = (      # 16x16, the same four frames
    "iVBORw0KGgoAAAANSUhEUgAAABAAAAAQCAYAAAAf8/9hAAAACGFjVEwAAAAEAAAAAHzNZtAAAAAaZmNUTAAAAAAAAAAQAAAAEAAAAAAAAAAAAAEA"
    "BQAAaBqIGAAAACVJREFUeJxj/M/A8J+BAsBEieZRAyCAiYFCwDRqAMNoGDBQHgYAWG0CHuZTvPwAAAAaZmNUTAAAAAEAAAAQAAAAEAAAAAAAAAAA"
    "AAEABQAA82lizAAAAClmZEFUAAAAAnicY2T4z/CfgQLARInmUQMggImBQsA0agDDaBgwUB4GAFduAh4/QZG3AAAAGmZjVEwAAAADAAAAEAAAABAA"
    "AAAAAAAAAAABAAUAAB7/sSUAAAApZmRBVAAAAAR4nGNkYPj/n4ECwESJ5lEDIICJgULANGoAw2gYMFAeBgBWbwIeENphhAAAABpmY1RMAAAABQAA"
    "ABAAAAAQAAAAAAAAAAAAAQAFAADzNcNfAAAAKmZkQVQAAAAGeJxj/P///38GCgATJZpHDYAAJgYKAdOoAQyjYcBAeRgAAGvKBBzATaYHAAAAAElF"
    "TkSuQmCC"
)


PAUSING_GIF = (     # 80x60, a moving square held 500, 100, 100, 100 and 700 ms
    "R0lGODlhUAA8AIEAAAAAAP8AAAAAAAAAACH/C05FVFNDQVBFMi4wAwEDAAAh+QQJMgAAACwAAAAAUAA8AAAIuAABCBxIsKDBgwgTKlzIsKHDhx"
    "AjSpxIsaLFixgzatzIsaPHjyBDihxJsqTJkxQDqFzJsqVLlBNdypwJU+LMmyxrRsTJUydEnjh9PgR6U6hDojSNMkQqU+lSpi2dLoQaVWpCqjmt"
    "IsS6UutWrgG8HgQbVmxBsmbPgk1LEC1bgW7fxmU7N21ds3fF5vW6V2tfq3+lBnY6WGlho4eFJn7LuLHjx5AjS55MubLly5gza97MubPnz6BDBw"
    "QAIfkECQoAAAAsAAAAAFAAPACBAAAA/wAAAAAAAAAACLgAAQgcSLCgwYMIEypcyLChw4cQI0qcSLGixYsYM2rcyLGjx48gQ4ocSbKkyZMgA6hc"
    "ybKlS5QTXcqcCVPizJssa0bEyVMnRJ44fT4EelOoQ6I0jTJEKlPpUqYtnS6EGlVqQqo5rSLEulLrVq4BvB4EG1ZsQbJmz4JNSxAtW4Fu38ZlOz"
    "dtXbN3xeb1uldrX6t/pQZ2OlhpYaOHhSZ+y7ix48eQI0ueTLmy5cuYM2vezLmz58+gKwcEACH5BAkKAAAALAAAAABQADwAgQAAAP8AAAAAAAAA"
    "AAi5AAEIHEiwoMGDCBMqXMiwocOHECNKnEixosWLGDNq3Mixo8ePIEOKHEmypMmTKAkGWMmypcuXKSW+nEkzZkSaOFvahJiz586HPXP+dBgU59"
    "CGRWseXZh05lKmTV0+VRhV6lSEVXVePZiV5VauXQN8NRhW7FiVYc+i7ap2YNm2At/ClduWrlq7Z/GO1fuV71a/VwFPFfyU8FLDRxEPVQy3sePH"
    "kCNLnky5suXLmDNr3sy5s+fPoEOLDAgAIfkECQoAAAAsAAAAAFAAPACBAAAA/wAAAAAAAAAACLkAAQgcSLCgwYMIEypcyLChw4cQI0qcSLGixY"
    "sYM2rcyLGjx48gQ4ocSbKkyZMoIQZYybKly5cpJb6cSTNmRJo4W9pUmTPnzoc9ff5sGBTnUKJFZx5lmFTpUoVNYT5NGNXlVKpVWV5FmFXrVoNd"
    "V34FG3ZswbABzBJEq3Yg27YA3raVq5auWbtj8X7Vu5XvVb9TAT8VvJTwUcNDEf9UDLex48eQI0ueTLmy5cuYM2vezLmz58+gQ1cMCAAh+QQJRg"
    "AAACwAAAAAUAA8AIEAAAD/AAAAAAAAAAAIuQABCBxIsKDBgwgTKlzIsKHDhxAjSpxIsaLFixgzatzIsaPHjyBDihxJsqTJkyg5BljJsqXLlykl"
    "vpxJM2ZEmjhb2oSYs+fOhz1z/nQYFOfQhkVrHl2YdOZSpk1dPlUYVepUhFV1Xj2YleVWrl0DfDUYVuxYgmXPog2rdmDatgDetpWrlu5Zu2Pxft"
    "W7le9Vv1MBPxW8lPBRw0MR/1QMt7Hjx5AjS55MubLly5gza97MubPnz6BDJwwIADs="
)


class CaesiumTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def call(self, *requests):
        bin_dir = os.path.join(os.path.dirname(os.path.dirname(sys.executable)), "bin")
        env = {**os.environ, "CW_BIN_DIR": bin_dir, "PYTHONUTF8": "1"}
        lines = "".join(json.dumps({"jsonrpc": "2.0", "id": i, **r}) + "\n" for i, r in enumerate(requests))
        out = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=lines, capture_output=True,
                             text=True, encoding="utf-8", env=env).stdout
        return [json.loads(line) for line in out.splitlines()]

    def test_lossy_lossless_and_gif(self):
        lossy = self.call({"method": "invoke", "params": {
            "capability": "image.compress.lossy@1", "settings": {"quality": 70, "max_size": 0, "keep_metadata": False},
            "inputs": {"image": {"path": IMG, "format": "png"}}, "output_dir": tempfile.mkdtemp(dir=self.tmp),
        }})[0]["result"]["outputs"]["image"]
        self.assertTrue(os.path.isfile(lossy["path"]))
        self.assertGreater(lossy["props"]["bytes_after"], 0)

        opt = self.call({"method": "invoke", "params": {
            "capability": "image.compress.optimize@1", "settings": {"keep_metadata": False},
            "inputs": {"image": {"path": IMG, "format": "png"}}, "output_dir": tempfile.mkdtemp(dir=self.tmp),
        }})[0]["result"]["outputs"]["image"]
        self.assertTrue(os.path.isfile(opt["path"]))

        gif = self.call({"method": "invoke", "params": {
            "capability": "image.animated.optimize@1", "settings": {"quality": 80, "lossless": False},
            "inputs": {"image": {"path": GIF, "format": "gif"}}, "output_dir": tempfile.mkdtemp(dir=self.tmp),
        }})[0]["result"]["outputs"]["image"]
        self.assertEqual(gif["format"], "gif")
        self.assertTrue(os.path.isfile(gif["path"]))

    def compress(self, path, capability, settings):
        out = self.call({"method": "invoke", "params": {
            "capability": capability, "settings": settings, "inputs": {"image": {"path": path}},
            "output_dir": tempfile.mkdtemp(dir=self.tmp)}})[0]["result"]["outputs"]["image"]["path"]
        with open(out, "rb") as f:
            return f.read()

    def test_gif_frames_stay_as_long_as_they_did(self):
        # the pause on the last frame of an animation was replaced by the time of the frame before it
        path = os.path.join(self.tmp, "held.gif")
        with open(path, "wb") as f:
            f.write(base64.b64decode(PAUSING_GIF))
        for capability, settings in (("image.compress.lossy@1", {"quality": 60}), ("image.compress.optimize@1", {}),
                                     ("image.animated.optimize@1", {"quality": 60})):
            made = self.compress(path, capability, settings)
            held = [struct.unpack("<H", made[at + 4:at + 6])[0]
                    for at in range(len(made)) if made[at:at + 3] == b"!\xf9\x04"]
            self.assertEqual(held, [50, 10, 10, 10, 70], capability)

    def test_an_untimed_frame_does_not_shorten_the_last_pause(self):
        data = base64.b64decode(PAUSING_GIF)
        marker = b"!\xf9\x04"
        second = data.index(marker, data.index(marker) + 8)
        path = os.path.join(self.tmp, "untimed.gif")
        with open(path, "wb") as f:
            f.write(data[:second] + data[second + 8:])  # the second frame has no graphic control extension
        made = self.compress(path, "image.animated.optimize@1", {"quality": 60})
        last = made.rindex(marker)
        self.assertEqual(struct.unpack_from("<H", made, last + 4)[0], 70)

    RUNS = (("image.compress.lossy@1", {"quality": 60}), ("image.compress.lossy@1", {"max_size": 3000}),
            ("image.compress.lossy@1", {"quality": 60, "keep_metadata": True}), ("image.compress.optimize@1", {}))

    def test_png_keeps_its_colour_profile(self):
        def chunk(name, data):
            return struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data))

        icc = (bytes(16) + b"RGB XYZ " + bytes(12) + b"acsp").ljust(132, b"\0")
        rows = b"".join(b"\0" + bytes(v for x in range(32) for v in (x * 8, y * 8, 60)) for y in range(32))
        path = os.path.join(self.tmp, "wide.png")
        with open(path, "wb") as f:
            f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 32, 32, 8, 2, 0, 0, 0))
                    + chunk(b"iCCP", b"icc\0\0" + zlib.compress(icc)) + chunk(b"IDAT", zlib.compress(rows))
                    + chunk(b"IEND", b""))
        for capability, settings in self.RUNS:
            with self.subTest(capability=capability, settings=settings):
                chunks = adapter._chunks(self.compress(path, capability, settings))
                names = [name for name, _ in chunks]
                self.assertEqual(names.count(b"iCCP"), 1)
                self.assertLess(names.index(b"iCCP"), min(names.index(n) for n in names if n in (b"PLTE", b"IDAT")))
                profile = dict(chunks)[b"iCCP"]
                self.assertEqual(zlib.decompress(profile[profile.index(b"\0", 8) + 2:-4]), icc)

    def test_transparent_webp_stays_readable_with_its_profile(self):
        path = os.path.join(self.tmp, "wide.webp")
        with open(path, "wb") as f:
            f.write(base64.b64decode(ALPHA_WEBP))
        for capability, settings in self.RUNS:
            with self.subTest(capability=capability, settings=settings):
                data = self.compress(path, capability, settings)
                self.assertEqual(struct.unpack_from("<I", data, 4)[0], len(data) - 8)
                (first, header), (second, _), *rest = adapter._chunks(data)
                self.assertEqual((first, second), (b"VP8X", b"ICCP"))      # the only order decoders accept
                self.assertEqual(header[12:18], b"\7\0\0\7\0\0")           # 8x8, stored minus one
                has_exif = any(name == b"EXIF" for name, _ in rest)
                self.assertEqual(header[8], 0x20 | 0x10 | 0x08 * has_exif)  # profile, transparency, metadata
                self.assertEqual(has_exif or not settings.get("keep_metadata"), True)

    def test_size_limit_applies_to_the_final_webp(self):
        path = os.path.join(self.tmp, "wide.webp")
        with open(path, "wb") as f:
            f.write(base64.b64decode(ALPHA_WEBP))
        self.assertLessEqual(len(self.compress(path, "image.compress.lossy@1", {"max_size": 300})), 300)
        dest = tempfile.mkdtemp(dir=self.tmp)
        with self.assertRaisesRegex(ValueError, "200 bytes"):
            adapter.compress_lossy(path, {"max_size": 200}, dest)
        self.assertFalse(os.path.exists(os.path.join(dest, "compressed.webp")))

    def test_invalid_profile_does_not_get_copied(self):
        profile = b"\0\0\0\x08iCCPicc\0\0bad" + bytes(4)
        target = os.path.join(self.tmp, "test.png")
        shutil.copyfile(IMG, target)
        with self.assertRaisesRegex(ValueError, "colour profile"):
            adapter._restore_profile(target, profile)

    def test_a_tiff_is_sent_to_a_tool_that_reads_it(self):
        for name, header in (("a.tif", b"II*\0"), ("b.tiff", b"MM\0*"), ("no-extension", b"II*\0")):
            path = os.path.join(self.tmp, name)
            with open(path, "wb") as f:
                f.write(header + bytes(64))
            for op in ("lossy", "optimize"):
                with self.subTest(name=name, op=op):
                    error = self.call({"method": "invoke", "params": {
                        "capability": f"image.compress.{op}@1", "settings": {},
                        "inputs": {"image": {"path": path, "format": "tiff"}}, "output_dir": self.tmp}})[0]["error"]
                    self.assertIn("TIFF", error["message"])
                    self.assertIn("image.compress.web-budget", error["data"]["fix"])

    def test_unreadable_input_is_named(self):
        with open(IMG, "rb") as f:
            truncated_png = f.read(100)
        for name, data, expected in (("empty.png", b"", "input file is empty"),
                                     ("photo.bmp", b"BM" + bytes(56), "could not read the input image"),
                                     ("truncated.png", truncated_png, "Error compressing file")):
            with self.subTest(name=name):
                src = os.path.join(self.tmp, name)
                with open(src, "wb") as f:
                    f.write(data)
                response = self.call({"method": "invoke", "params": {
                    "capability": "image.compress.lossy@1", "inputs": {"image": {"path": src}},
                    "output_dir": tempfile.mkdtemp(dir=self.tmp),
                }})[0]
                self.assertIn(expected, response["error"]["message"])

    def test_skipped_compression_keeps_the_original_image(self):
        # Require more savings than the input size so the CLI explicitly skips this image.
        out = adapter._run_compress(IMG, ["-q", "78", "--min-savings", "1MB"], self.tmp)["image"]
        with open(IMG, "rb") as src, open(out["path"], "rb") as saved:
            self.assertEqual(src.read(), saved.read())

    def test_bad_quality_is_not_reported_as_an_input_error(self):
        src = os.path.join(self.tmp, "empty.png")
        with open(src, "wb"):
            pass
        response = self.call({"method": "invoke", "params": {
            "capability": "image.compress.lossy@1", "settings": {"quality": 101},
            "inputs": {"image": {"path": src}}, "output_dir": self.tmp,
        }})[0]
        self.assertIn("--quality", response["error"]["message"])

    def test_stripped_output_keeps_exif_orientation(self):
        # 1x1 JPEG tagged "rotate 90" (EXIF orientation 6), the way phones save portraits.
        src = os.path.join(self.tmp, "portrait.jpg")
        with open(src, "wb") as f:
            f.write(base64.b64decode(ROTATED_JPEG))
        for cap, settings in (("image.compress.lossy@1", {}), ("image.compress.optimize@1", {}),
                              ("image.animated.optimize@1", {}), ("image.animated.optimize@1", {"lossless": True}),
                              ("image.animated.optimize@1", {"max_size_kb": 100})):
            out = self.call({"method": "invoke", "params": {
                "capability": cap, "settings": settings, "inputs": {"image": {"path": src, "format": "jpeg"}},
                "output_dir": tempfile.mkdtemp(dir=self.tmp),
            }})[0]["result"]["outputs"]["image"]
            with open(out["path"], "rb") as f:
                data = f.read()
            # Orientation entry (tag 0x0112, SHORT, count 1, value 6) in either byte order.
            self.assertTrue(b"\x01\x12\x00\x03\x00\x00\x00\x01\x00\x06" in data
                            or b"\x12\x01\x03\x00\x01\x00\x00\x00\x06\x00" in data, (cap, settings))


    def save(self, name, data):
        path = os.path.join(self.tmp, name)
        with open(path, "wb") as f:
            f.write(data)
        return path

    def test_animations_keep_their_frames_and_timing(self):
        webp = self.save("moving.webp", base64.b64decode(MOVING_WEBP))
        png = self.save("moving.png", base64.b64decode(MOVING_PNG))
        for capability in ("image.compress.lossy@1", "image.compress.optimize@1", "image.animated.optimize@1"):
            with self.subTest(capability=capability):
                data, at, times = self.compress(webp, capability, {}), 12, []
                while at < len(data):
                    size = int.from_bytes(data[at + 4:at + 8], "little")
                    if data[at:at + 4] == b"ANMF":
                        times.append(int.from_bytes(data[at + 20:at + 23], "little"))
                    at += 8 + size + size % 2
                self.assertEqual(times, [100, 200, 300, 400])
                self.assertEqual(self.compress(png, capability, {}).count(b"fcTL"), 4)

    def test_animation_after_a_long_png_comment(self):
        png = base64.b64decode(MOVING_PNG)
        text = b"tEXtComment\0" + b"a" * 5000
        chunk = struct.pack(">I", len(text) - 4) + text + struct.pack(">I", zlib.crc32(text))
        path = self.save("commented.png", png[:33] + chunk + png[33:])
        self.assertEqual(self.compress(path, "image.compress.lossy@1", {}).count(b"fcTL"), 4)

    def test_print_size_survives(self):
        def chunk(name, data):
            return struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data))
        rows = b"".join(b"\0" + bytes((x * y) % 256 for x in range(192)) for y in range(64))
        density = chunk(b"pHYs", struct.pack(">IIB", 11811, 11811, 1))
        png = self.save("print.png", b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 64, 64, 8, 2, 0, 0, 0))
                        + density + chunk(b"IDAT", zlib.compress(rows, 1)) + chunk(b"IEND", b""))
        jpeg = base64.b64decode(ROTATED_JPEG)
        jpeg = self.save("print.jpg", jpeg[:13] + b"\x01\x01\x2c\x01\x2c" + jpeg[18:])
        for capability in ("image.compress.lossy@1", "image.compress.optimize@1"):
            with self.subTest(capability=capability):
                data = self.compress(png, capability, {})
                self.assertEqual(data.count(density), 1)
                self.assertLess(data.index(density), data.index(b"IDAT"))
                self.assertEqual(self.compress(jpeg, capability, {})[13:18], b"\x01\x01\x2c\x01\x2c")

    def test_compression_never_makes_a_picture_larger(self):
        def chunk(name, data):
            return struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data))
        rows = b"".join(b"\0" + b"".join(struct.pack(">H", x * 256) for x in range(256)) for _ in range(64))
        loose = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 256, 64, 16, 0, 0, 0, 0))
                 + chunk(b"IDAT", zlib.compress(rows, 9)) + chunk(b"IEND", b""))
        # Fewer colours would make this one larger, so it is packed tighter with every value as it was.
        plain = self.compress(self.save("loose.png", loose), "image.compress.lossy@1", {})
        self.assertLess(len(plain), len(loose))
        self.assertEqual(plain[8:33], loose[8:33])                  # still 16 bits deep
        self.assertEqual(self.compress(self.save("plain.png", plain), "image.compress.lossy@1", {}), plain)
        # The original must not come back when that would pass on a private note.
        noted = self.save("noted.png", plain[:33] + chunk(b"tEXt", b"Comment\0home address") + plain[33:])
        for capability in ("image.compress.lossy@1", "image.compress.optimize@1"):
            with self.subTest(capability=capability):
                self.assertEqual(self.compress(noted, capability, {}), plain)
                self.assertEqual(len(self.compress(noted, capability, {"keep_metadata": True})), os.path.getsize(noted))

    def test_metadata_between_jpeg_scans_is_removed_on_a_size_fallback(self):
        # Exercise the segment parser without depending on how the encoder partitions scans.
        scan = b"\xff\xda\x00\x08\x01\x01\x00\x00\x00\x00\x21\xff\x00\x42"
        clean = b"\xff\xd8" + scan * 2 + b"\xff\xd9"
        for marker in (b"\xff\xfe", b"\xff\xe1"):
            with self.subTest(marker=marker):
                source = b"\xff\xd8" + scan + marker + b"\x00\x09private" + scan + b"\xff\xd9"
                self.assertFalse(adapter._nothing_private(source))
                self.assertEqual(adapter._bare(source, clean), clean)

    def test_a_jpeg_saved_at_a_low_quality_does_not_grow(self):
        low = self.compress(PHOTO, "image.compress.lossy@1", {"quality": 5})
        path = self.save("low.jpg", low)
        for settings in ({}, {"quality": 95}, {"max_size": len(low) + 5000}, {"keep_metadata": True}):
            with self.subTest(settings=settings):
                self.assertLessEqual(len(self.compress(path, "image.compress.lossy@1", settings)), len(low))
        # A damaged table that only the tighter packing refuses does not stop the picture from coming out.
        at = low.index(b"\xff\xc4", low.index(b"\xff\xda")) + 21
        odd = low[:at] + b"\xff" + low[at + 1:]
        self.assertEqual(self.compress(self.save("odd.jpg", odd), "image.compress.lossy@1", {"quality": 95}), odd)
        # A comment and a second file after the picture are notes: they stay only when asked for.
        noted = low[:2] + b"\xff\xfe\0\x0ehome address" + low[2:] + b"street"
        path = self.save("noted.jpg", noted)
        for capability in ("image.compress.lossy@1", "image.compress.optimize@1"):
            with self.subTest(capability=capability):
                data = self.compress(path, capability, {"quality": 95})
                self.assertLessEqual(len(data), len(low))
                self.assertEqual((data[:3], data[-2:], data.count(b"home address")), (b"\xff\xd8\xff", b"\xff\xd9", 0))
                self.assertEqual(self.compress(path, capability, {"quality": 95, "keep_metadata": True}), noted)

    def test_a_webp_with_notes_does_not_grow(self):
        def chunk(name, data):
            return name + struct.pack("<I", len(data)) + data + b"\0" * (len(data) % 2)
        with open(adapter._run_compress(IMG, ["-q", "5", "--format", "webp"], self.tmp)["image"]["path"], "rb") as f:
            picture = f.read()[12:]
        size = b"".join(((side & 0x3FFF) - 1).to_bytes(3, "little") for side in struct.unpack_from("<HH", picture, 14))
        # Two tags: the picture is turned (0x0112 is 6), and who made it (0x0131).
        exif = (b"MM\0*\0\0\0\x08\0\x02\x01\x12\0\x03\0\0\0\x01\0\x06\0\0\x01\x31\0\x02\0\0\0\x0d\0\0\0\x26"
                b"\0\0\0\0home address\0")
        body = (b"WEBP" + chunk(b"VP8X", b"\x0c\0\0\0" + size) + picture + chunk(b"EXIF", exif)
                + chunk(b"XMP ", b"<x:xmpmeta>home address</x:xmpmeta>"))
        noted = b"RIFF" + struct.pack("<I", len(body)) + body
        bare = adapter._bare(noted, b"")
        self.assertEqual((bare[:4], struct.unpack_from("<I", bare, 4)[0], bare[8:12]), (b"RIFF", len(bare) - 8, b"WEBP"))
        self.assertEqual([name for name, _ in adapter._chunks(bare)], [b"VP8X", b"VP8 "])
        path = self.save("noted.webp", noted)
        for capability in ("image.compress.lossy@1", "image.compress.optimize@1"):
            with self.subTest(capability=capability):
                data = self.compress(path, capability, {"quality": 90})
                self.assertLess(len(data), len(noted))
                self.assertNotIn(b"home address", data)
                self.assertEqual(struct.unpack_from("<I", data, 4)[0], len(data) - 8)
                (first, header), (second, shown), (third, kept) = adapter._chunks(data)
                self.assertEqual((first, second, third), (b"VP8X", b"VP8 ", b"EXIF"))
                self.assertEqual((header[8], header[12:18]), (0x08, size))
                self.assertEqual(shown, picture)                    # not a dot of it was encoded again
                self.assertIn(b"\x12\x01\x03\0\x01\0\0\0\x06\0", kept)  # still turned the same way
                self.assertEqual(self.compress(path, capability, {"quality": 90, "keep_metadata": True}), noted)

    def test_a_gif_that_is_already_small_does_not_grow(self):
        once = self.compress(GIF, "image.compress.optimize@1", {})
        small = once.replace(b"!\xfe\x07gif.ski\0", b"")           # without the name the encoder signs with
        self.assertLess(len(small), len(once))
        noted = small[:-1] + b"!\xfe\x04home\0" + small[-1:]
        for capability in ("image.compress.optimize@1", "image.animated.optimize@1"):
            with self.subTest(capability=capability):
                self.assertEqual(self.compress(self.save("small.gif", small), capability, {"lossless": True}), small)
                self.assertEqual(self.compress(self.save("noted.gif", noted), capability, {"lossless": True}), small)
        self.assertEqual(self.compress(self.save("noted.gif", noted), "image.compress.optimize@1",
                                       {"keep_metadata": True}), noted)

    def test_only_the_notes_the_result_kept_go_back_into_the_original(self):
        turned = base64.b64decode(ROTATED_JPEG)
        source = turned[:20] + b"\xff\xfe\0\x0ehome address" + turned[20:] + b"a second picture"
        result = self.compress(self.save("turned.jpg", source), "image.compress.optimize@1", {})
        bare = adapter._bare(source, result)
        self.assertEqual(bare[:20], turned[:20])                    # the JFIF header stays first
        names = [name for name, _ in adapter._parts(bare)]
        self.assertEqual((names.count(b"note"), names[2], names[-1]), (1, b"note", b"picture"))
        self.assertEqual((bare.count(b"home address"), bare.count(b"a second picture")), (0, 0))
        self.assertTrue(b"\x01\x12\0\x03\0\0\0\x01\0\x06" in bare or b"\x12\x01\x03\0\x01\0\0\0\x06\0" in bare)
        self.assertEqual(dict(adapter._parts(bare))[b"picture"], dict(adapter._parts(turned))[b"picture"])
        self.assertFalse(adapter._nothing_private(turned))          # it says which way up the photo goes
        self.assertTrue(adapter._nothing_private(turned[:20] + turned[56:]))
        self.assertFalse(adapter._nothing_private(turned[:20] + turned[56:] + b"a second picture"))
        # A file that cannot be read this way is never taken for one that is safe to hand back.
        # Restart marks and doubled 0xff bytes inside the picture are not where it ends.
        fake = b"\xff\xd8\xff\xda\0\x02ab\xff\xd0\x7f\x7fcd\xff\0e\xff\xd9"
        self.assertEqual(adapter._parts(fake + b"more")[1:], [(b"picture", fake[2:]), (b"note", b"more")])
        for damaged in (turned[:300], turned[:20] + b"\0" + turned[21:], b"GIF89a" + bytes(7) + b"?",
                        b"RIFF\x04\0\0\0WEBPVP8 \xff\0\0\0"):
            self.assertEqual((adapter._parts(damaged), adapter._nothing_private(damaged), adapter._bare(damaged, result)),
                             ([], False, b""))

    def test_animated_optimize_respects_max_size_kb_budget(self):
        # Generous budget should return the lossless result directly.
        out_dir = tempfile.mkdtemp(dir=self.tmp)
        res = self.call({"method": "invoke", "params": {
            "capability": "image.animated.optimize@1",
            "settings": {"quality": 80, "lossless": False, "max_size_kb": 500},
            "inputs": {"image": {"path": GIF, "format": "gif"}},
            "output_dir": out_dir,
        }})[0]["result"]["outputs"]["image"]
        self.assertTrue(os.path.isfile(res["path"]))
        self.assertLessEqual(res["props"]["bytes_after"], 500 * 1024)
        self.assertTrue(res["props"]["lossless"])

        # Verify binary-search path and error reporting on an unreachable budget.
        orig_run = adapter._run_compress
        sizes = {"--lossless": 50000, "99": 45000, "75": 25000, "50": 15000, "25": 8000, "12": 4000}

        def fake_run(inp, args, d, max_size=0):
            key = "--lossless" if "--lossless" in args else args[-1]
            q = 100 if key == "--lossless" else int(key)
            sz = sizes.get(key, max(2000, q * 450))
            p = os.path.join(d, "compressed.gif")
            with open(p, "wb") as f:
                f.write(b"GIF89a" + b"\0" * (sz - 6))
            return {"image": {"path": p, "format": "gif", "props": {"format": "gif", "bytes_before": 60000, "bytes_after": sz, "saved_percent": 0.0}}}

        adapter._run_compress = fake_run
        try:
            chosen = adapter.animated_optimize(GIF, {"max_size_kb": 10}, tempfile.mkdtemp(dir=self.tmp))["image"]
            self.assertLessEqual(chosen["props"]["bytes_after"], 10 * 1024)
            self.assertFalse(chosen["props"]["lossless"])
            self.assertGreaterEqual(chosen["props"]["selected_quality"], 20)
            self.assertLessEqual(chosen["props"]["selected_quality"], 25)
            with self.assertRaisesRegex(ValueError, "1 KB"):
                adapter.animated_optimize(GIF, {"max_size_kb": 1}, tempfile.mkdtemp(dir=self.tmp))
        finally:
            adapter._run_compress = orig_run


if __name__ == "__main__":
    unittest.main()
