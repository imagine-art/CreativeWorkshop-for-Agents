"""Tests for image.composite.place-product. Scenes and cut-outs are drawn here."""
import json
import os
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE = os.path.join(os.path.dirname(HERE), "src")
sys.path.insert(0, SOURCE)
import place_product as place  # noqa: E402


def product(size=(80, 50), colour=(40, 80, 200)):
    picture = np.zeros((size[0], size[1], 4), np.uint8)
    picture[8:-6, 10:-10] = (*colour, 255)
    return picture


def scene(size=(180, 240), colour=(90, 110, 130)):
    picture = np.zeros((size[0], size[1], 3), np.uint8)
    picture[:] = colour
    picture[int(size[0] * 0.72) :] = (70, 78, 86)
    return picture


def write_png(path, picture):
    # cv2.imwrite cannot open a path with other letters on Windows.
    with open(path, "wb") as handle:
        handle.write(cv2.imencode(".png", picture)[1].tobytes())


def ask(product_path, background, out, **settings):
    request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
        "capability": "image.composite.place-product@1",
        "inputs": {"image": {"path": product_path}, "background": {"path": background}},
        "settings": settings, "output_dir": out}}
    return json.loads(subprocess.run(
        [sys.executable, "-I", os.path.join(SOURCE, "adapter.py")],
        text=True, check=True, input=json.dumps(request) + "\n", capture_output=True).stdout)


def shadow_centroid(result, background, product_box):
    delta = background.astype(np.int16) - result.astype(np.int16)
    dark = delta.mean(axis=2) > 8
    x0, y0, x1, y1 = product_box
    dark[y0:y1, x0:x1] = False
    ys, xs = np.where(dark)
    if len(xs) == 0:
        return None
    return float(xs.mean()), float(ys.mean())


class PlaceProduct(unittest.TestCase):
    def test_shadow_falls_opposite_eight_light_angles(self):
        bg = scene()
        prod = product()
        settings = {"position": "0.5,0.78", "height": 0.35, "ground": "line,0.78",
                    "shadow": 0.9, "reflection": 0, "match_color": 0, "keep_brand_colors": True}
        for angle in (0, 45, 90, 135, 180, 225, 270, 315):
            with self.subTest(angle=angle):
                result, info = place.composite(bg, prod, {**settings, "light": str(angle)})
                box = (info["left"], info["top"], info["left"] + info["width"], info["top"] + info["height"])
                centre = shadow_centroid(result, bg, box)
                self.assertIsNotNone(centre, angle)
                dx, dy = place._shadow_offset(angle, 20)
                product_cx = info["left"] + info["width"] / 2
                product_cy = info["top"] + info["height"] / 2
                if abs(dx) >= abs(dy):
                    if dx > 0:
                        self.assertGreater(centre[0], product_cx)
                    else:
                        self.assertLess(centre[0], product_cx)
                else:
                    if dy > 0:
                        self.assertGreater(centre[1], product_cy - 4)
                    else:
                        self.assertLess(centre[1], product_cy + info["height"])

    def test_match_color_zero_keeps_product_pixels(self):
        bg = scene(colour=(20, 180, 20))
        prod = product(colour=(30, 40, 210))
        result, info = place.composite(bg, prod, {
            "light": "180", "shadow": 0, "reflection": 0, "match_color": 0, "height": 0.4})
        y = info["top"] + info["height"] // 2
        x = info["left"] + info["width"] // 2
        np.testing.assert_allclose(result[y, x], (30, 40, 210), atol=2)

    def test_keep_brand_colors_limits_hue_shift(self):
        bg = scene(colour=(20, 200, 20))
        prod = product(colour=(20, 30, 200))
        kept, info = place.composite(bg, prod, {
            "light": "180", "shadow": 0, "reflection": 0, "match_color": 1, "keep_brand_colors": True, "height": 0.4})
        free, _ = place.composite(bg, prod, {
            "light": "180", "shadow": 0, "reflection": 0, "match_color": 1, "keep_brand_colors": False, "height": 0.4})
        y = info["top"] + info["height"] // 2
        x = info["left"] + info["width"] // 2
        kept_px = kept[y, x].astype(int)
        free_px = free[y, x].astype(int)
        self.assertGreater(kept_px[2], kept_px[1] + 40)
        self.assertLess(abs(int(free_px[1]) - int(free_px[2])), abs(int(kept_px[1]) - int(kept_px[2])))

    def test_a_dark_scene_keeps_the_products_dark_detail(self):
        product = np.zeros((40, 40, 3), np.uint8)
        product[:, :20] = 30
        product[:, 20:] = 200
        alpha = np.full((40, 40), 255, np.uint8)
        night = np.full((60, 60, 3), 12, np.uint8)
        out = place.match_product(product, alpha, night, 1.0, True)
        self.assertGreater(int(out[0, 0, 0]), 10)
        self.assertLess(int(out[0, 30, 0]), 200)

    def test_shadow_lies_on_the_floor_and_fades_away_from_the_foot(self):
        alpha = np.zeros((200, 300), np.uint8)
        alpha[60:120, 140:160] = 255
        # Light from the upper left, so the shadow runs down and to the right.
        cast = place.cast_shadow(alpha, 215, 1.0, 120)
        self.assertLess(float(cast[:110].max()), 0.05)
        near, far = cast[123:126], cast[130:133]
        self.assertGreater(float(near.max()), float(far.max()))
        self.assertGreater(float((cast.sum(0) * np.arange(300)).sum() / cast.sum()), 155)

    def test_zero_shadow_and_reflection_is_plain_composite(self):
        bg = scene()
        prod = product()
        plain, info = place.composite(bg, prod, {
            "light": "200", "shadow": 0, "reflection": 0, "match_color": 0, "height": 0.4})
        # Outside the product box the scene stays.
        mask = np.ones(bg.shape[:2], bool)
        mask[info["top"]:info["top"] + info["height"], info["left"]:info["left"] + info["width"]] = False
        np.testing.assert_array_equal(plain[mask], bg[mask])

    def test_algorithm_is_not_identity(self):
        bg = scene()
        prod = product()
        result, _ = place.composite(bg, prod, {"light": "180", "shadow": 0.8, "reflection": 0.3, "match_color": 0.2})
        self.assertGreater(np.mean(np.abs(result.astype(int) - bg.astype(int))), 2)

    def test_no_transparency_low_resolution_and_bad_ground_are_refused(self):
        with self.assertRaisesRegex(place.Unsuitable, "no transparency"):
            opaque = np.zeros((40, 40, 3), np.uint8)
            path = tempfile.mktemp(suffix=".png")
            cv2.imwrite(path, opaque)
            try:
                place.read_picture(path, with_alpha=True)
            finally:
                os.remove(path)
        tiny = np.zeros((20, 20, 4), np.uint8)
        tiny[9:12, 9:12] = (10, 10, 10, 255)
        with self.assertRaisesRegex(place.Unsuitable, "too low"):
            place.composite(scene(), tiny, {"height": 0.2})
        with self.assertRaises(place.Unsuitable):
            place.parse_ground("0.1,0.1 0.1,0.1 0.1,0.1 0.1,0.1", (100, 100))

    def test_file_round_trip_exif_paths_portrait_and_refusals(self):
        with tempfile.TemporaryDirectory() as folder:
            prod = os.path.join(folder, "cut out.png")
            write_png(prod, product())
            bg = os.path.join(folder, "room.png")
            write_png(bg, scene())
            out = os.path.join(folder, "out")
            os.mkdir(out)
            reply = ask(prod, bg, out, light="180", shadow=0.8, reflection=0.2, match_color=0)
            self.assertIn("result", reply, reply)
            image = cv2.imread(reply["result"]["outputs"]["image"]["path"])
            self.assertEqual(image.shape[1], 240)
            self.assertEqual(image.shape[0], 180)

            # Same settings twice.
            out2 = os.path.join(folder, "out2")
            os.mkdir(out2)
            reply2 = ask(prod, bg, out2, light="180", shadow=0.8, reflection=0.2, match_color=0)
            again = cv2.imread(reply2["result"]["outputs"]["image"]["path"])
            np.testing.assert_array_equal(image, again)

            # Portrait scene.
            tall = os.path.join(folder, "tall.png")
            write_png(tall, scene((260, 140)))
            tall_out = os.path.join(folder, "tall")
            os.mkdir(tall_out)
            tall_reply = ask(prod, tall, tall_out, light="90")
            tall_img = cv2.imread(tall_reply["result"]["outputs"]["image"]["path"])
            self.assertEqual(tall_img.shape[:2], (260, 140))

            # Unicode path.
            odd = os.path.join(folder, "сцена.png")
            write_png(odd, scene())
            odd_out = os.path.join(folder, "odd")
            os.mkdir(odd_out)
            odd_reply = ask(prod, odd, odd_out, light="0")
            self.assertIn("result", odd_reply, odd_reply)

            # Opaque product refused.
            opaque = os.path.join(folder, "opaque.png")
            write_png(opaque, scene((40, 40)))
            bad = os.path.join(folder, "bad")
            os.mkdir(bad)
            refused = ask(opaque, bg, bad)
            self.assertEqual(refused["error"]["data"]["code"], "input.unsuitable")

            # JPEG background with EXIF orientation 6: stored 240x180, shown 180x240.
            turned = os.path.join(folder, "turned.jpg")
            raw = scene((180, 240))
            cv2.imwrite(turned, raw)
            # OpenCV does not write orientation; stamp a minimal EXIF APP1.
            with open(turned, "rb") as handle:
                jpeg = handle.read()
            # Use a JPEG saved by Pillow-less path: encode then insert orientation via numpy rotate check
            # after writing orientation with a tiny APP1 is hard; instead rotate with our reader after
            # writing orientation 6 using a known header from a generated JPEG.
            # Build EXIF with orientation 6.
            exif = (
                b"Exif\x00\x00II*\x00\x08\x00\x00\x00\x01\x00\x12\x01\x03\x00\x01\x00\x00\x00\x06\x00\x00\x00\x00\x00\x00\x00"
            )
            app1 = b"\xff\xe1" + (len(exif) + 2).to_bytes(2, "big") + exif
            stamped = jpeg[:2] + app1 + jpeg[2:]
            with open(turned, "wb") as handle:
                handle.write(stamped)
            shown = place.read_picture(turned, with_alpha=False)
            self.assertEqual(shown.shape[0], 240)
            self.assertEqual(shown.shape[1], 180)

            # Transparent pixels on the product stay unused: scene shows around the bottle.
            self.assertGreater(int(image[10, 10].mean()), 50)


if __name__ == "__main__":
    unittest.main()
