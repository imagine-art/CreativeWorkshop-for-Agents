"""Tests for image.adjust.split-tone inside the Pillow provider environment."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

from PIL import ExifTags, Image, ImageCms

ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")


def _luma(px):
    return 0.2126 * px[0] + 0.7152 * px[1] + 0.0722 * px[2]


class SplitToneTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.proc = subprocess.Popen(
            [sys.executable, "-I", "-X", "utf8", ADAPTER],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            encoding="utf-8",
        )
        cls._id = 0

    @classmethod
    def tearDownClass(cls):
        cls.proc.communicate()

    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def run_split_tone(self, path, settings=None):
        self.__class__._id += 1
        out_dir = tempfile.mkdtemp(dir=self.tmp)
        req = {
            "jsonrpc": "2.0",
            "id": self.__class__._id,
            "method": "invoke",
            "params": {
                "capability": "image.adjust.split-tone@1",
                "settings": settings or {},
                "inputs": {"image": {"path": path, "format": "png"}},
                "output_dir": out_dir,
            },
        }
        self.proc.stdin.write(json.dumps(req) + "\n")
        self.proc.stdin.flush()
        return json.loads(self.proc.stdout.readline())

    def _gray_ramp(self, size=(64, 32)):
        w, h = size
        im = Image.new("RGB", (w, h))
        data = []
        for _ in range(h):
            for x in range(w):
                v = int(round(x * 255 / max(1, w - 1)))
                data.append((v, v, v))
        im.putdata(data)
        p = os.path.join(self.tmp, "ramp.png")
        im.save(p)
        return p

    def test_tints_shadows_and_highlights_independently_and_preserves_luminance(self):
        ramp = self._gray_ramp()
        res = self.run_split_tone(ramp, {
            "preset": "custom",
            "shadow_color": "#0044ff",
            "highlight_color": "#ff8800",
            "shadow_strength": 0.8,
            "highlight_strength": 0.8,
            "balance": 0.0,
            "preserve_luminance": True,
        })
        self.assertIn("result", res, res)
        with Image.open(res["result"]["outputs"]["image"]["path"]) as im:
            shadow_px = im.getpixel((10, 16))
            highlight_px = im.getpixel((52, 16))
        # Shadows should lean strongly blue; highlights should lean warm orange.
        self.assertGreater(shadow_px[2], shadow_px[0] + 15)
        self.assertGreater(highlight_px[0], highlight_px[2] + 15)
        # Luminance stays close to the original gray ramp values.
        orig_shadow = round(10 * 255 / 63)
        orig_hi = round(52 * 255 / 63)
        self.assertLess(abs(_luma(shadow_px) - orig_shadow), 4.0)
        self.assertLess(abs(_luma(highlight_px) - orig_hi), 4.0)

    def test_balance_shifts_midtone_tint_and_zero_strength_is_noop(self):
        ramp = self._gray_ramp()
        neg = self.run_split_tone(ramp, {
            "preset": "custom", "shadow_color": "#0033ff", "highlight_color": "#ff6600",
            "shadow_strength": 0.9, "highlight_strength": 0.9, "balance": -0.8,
        })
        pos = self.run_split_tone(ramp, {
            "preset": "custom", "shadow_color": "#0033ff", "highlight_color": "#ff6600",
            "shadow_strength": 0.9, "highlight_strength": 0.9, "balance": 0.8,
        })
        with Image.open(neg["result"]["outputs"]["image"]["path"]) as im_n, \
             Image.open(pos["result"]["outputs"]["image"]["path"]) as im_p:
            mid_neg = im_n.getpixel((32, 16))
            mid_pos = im_p.getpixel((32, 16))
        # Negative balance pulls pivot darker so midtone gets warm highlight tint; positive gives cool shadow tint.
        self.assertGreater(mid_neg[0], mid_neg[2] + 10)
        self.assertGreater(mid_pos[2], mid_pos[0] + 10)

        noop = self.run_split_tone(ramp, {"shadow_strength": 0.0, "highlight_strength": 0.0})
        with Image.open(ramp) as orig, Image.open(noop["result"]["outputs"]["image"]["path"]) as out:
            self.assertEqual(orig.tobytes(), out.tobytes())

    def test_all_presets_validation_alpha_and_metadata(self):
        ramp = self._gray_ramp((48, 32))
        for preset in ("teal-orange", "warm-cool", "golden-hour", "moonlight", "vintage-fade", "noir-cyan"):
            with self.subTest(preset=preset):
                self.assertIn("result", self.run_split_tone(ramp, {"preset": preset}))

        bad = self.run_split_tone(ramp, {"preset": "custom", "shadow_color": "nope"})
        self.assertIn("error", bad)

        # Alpha and hidden RGB invariance + EXIF + ICC preservation.
        icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        exif = Image.Exif()
        exif[ExifTags.Base.Orientation] = 6
        outputs = {}
        for label, hidden in (("black", (0, 0, 0, 0)), ("white", (255, 255, 255, 0))):
            im = Image.new("RGBA", (40, 24), hidden)
            for y in range(24):
                for x in range(10, 40):
                    im.putpixel((x, y), (80, 80, 80, 200))
            p = os.path.join(self.tmp, f"alpha_{label}.png")
            im.save(p, icc_profile=icc, exif=exif)
            res = self.run_split_tone(p, {"preset": "teal-orange"})
            self.assertIn("result", res, res)
            with Image.open(res["result"]["outputs"]["image"]["path"]) as out:
                self.assertEqual(out.size, (24, 40))
                self.assertEqual(out.info.get("icc_profile"), icc)
                outputs[label] = out.convert("RGBA").tobytes()
        self.assertEqual(outputs["black"], outputs["white"])


if __name__ == "__main__":
    unittest.main()
