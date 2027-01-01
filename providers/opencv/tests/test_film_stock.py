"""Tests for video.color.film-stock."""
import json
import os
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
import film_stock  # noqa: E402
import surface  # noqa: E402

NONE = {"stock": "warm-daylight", "strength": 0, "grain": 0, "grain_size": 1, "glow": 0, "gate_movement": 0, "dust": 0, "seed": 1}


def film(size=(320, 180), **settings):
    return film_stock.Film(size, 24, {**NONE, **settings})


def flat(level, size=(320, 180)):
    return np.full((size[1], size[0], 3), level, np.uint8)


class FilmStock(unittest.TestCase):
    def test_with_everything_off_the_picture_stays_the_same(self):
        picture = np.random.default_rng(3).integers(0, 256, (180, 320, 3), dtype=np.uint8)
        np.testing.assert_array_equal(film().develop(picture, 5), picture)

    def test_every_stock_keeps_the_order_of_brightness(self):
        ramp = np.repeat(np.repeat(np.arange(256, dtype=np.uint8)[None, :, None], 32, 0), 3, 2)
        for stock in film_stock.STOCKS:
            with self.subTest(stock):
                out = film((256, 32), stock=stock, strength=1).develop(ramp, 0)[0].astype(int)
                self.assertTrue((np.diff(out, axis=0) >= 0).all())
                self.assertGreater((out[255] - out[0]).min(), 150)
                if stock == "black-and-white":
                    self.assertTrue((out == out[:, :1]).all())

    def test_vivid_adds_colour_and_faded_takes_it_away(self):
        picture = flat(0) + np.uint8([90, 110, 170])
        spread = {stock: int(np.ptp(film(stock=stock, strength=1).develop(picture, 0)[0, 0])) for stock in film_stock.STOCKS}
        self.assertGreater(spread["vivid-slide"], spread["warm-daylight"])
        self.assertLess(spread["black-and-white"], 1)
        self.assertLess(spread["faded-print"], spread["vivid-slide"])

    def test_grain_follows_brightness_and_keeps_the_mean(self):
        strength = {}
        for level in (0, 20, 90, 200, 255):
            out = film(grain=1).develop(flat(level), 0).astype(float)
            strength[level] = out.std()
            self.assertLess(abs(out.mean() - level), 0.5)
            expected = 255 * film_stock.GRAIN * float(film_stock.grain_at(np.float64(level / 255)))
            self.assertAlmostEqual(out[..., 1].std(), expected, delta=0.6)
        self.assertEqual((strength[0], strength[255]), (0, 0))
        self.assertGreater(strength[90], max(strength[20], strength[200]))

    def test_grain_is_new_in_every_frame_and_repeats_with_the_seed(self):
        one = film(grain=1, dust=2, gate_movement=1)
        first, second = one.develop(flat(110), 0), one.develop(flat(110), 1)
        grainy = film(grain=1)
        a, b = (grainy.develop(flat(110), i)[..., 1].astype(float).ravel() for i in (0, 1))
        self.assertLess(abs(np.corrcoef(a, b)[0, 1]), 0.02)
        self.assertFalse(np.array_equal(first, second))
        again = film(grain=1, dust=2, gate_movement=1)
        np.testing.assert_array_equal(again.develop(flat(110), 1), second)          # also without making frame 0 first
        self.assertFalse(np.array_equal(film(grain=1, seed=2).develop(flat(110), 0), grainy.develop(flat(110), 0)))

    def test_grain_size_makes_coarser_grain(self):
        def neighbours(size):
            out = film((640, 1080), grain=1, grain_size=size).develop(flat(110, (640, 1080)), 0)[..., 1].astype(float)
            return np.corrcoef(out[:, 1:].ravel(), out[:, :-1].ravel())[0, 1]
        self.assertGreater(neighbours(3), neighbours(1) + 0.2)

    def test_glow_is_red_around_a_light_and_nowhere_else(self):
        picture = flat(30, (640, 360))
        cv2.circle(picture, (200, 180), 20, (255, 255, 255), -1)
        change = film((640, 360), glow=1).develop(picture, 0).astype(int) - picture
        blue, _, red = change[180, 224]
        self.assertGreater(red, 15)
        self.assertGreater(red, 3 * blue)
        self.assertFalse(change[:, 420:].any())

    def test_glow_leaves_an_even_bright_wall_alone(self):
        for level in (0, 120, 200, 231, 255):
            with self.subTest(level=level):
                np.testing.assert_array_equal(film(glow=2).develop(flat(level), 0), flat(level))

    def test_the_gate_moves_the_picture_a_little_without_bare_edges(self):
        shot = film((640, 360), gate_movement=3)
        picture = flat(120, (640, 360))
        picture[170:190, 310:330] = 250
        spots = []
        for number in range(24):
            out = shot.develop(picture, number)
            self.assertEqual(out[0].min(), 120)
            ys, xs = np.nonzero(out[..., 1] > 185)
            spots.append((xs.mean(), ys.mean()))
        moved = np.ptp(spots, axis=0)
        self.assertGreater(moved.max(), 0.5)
        self.assertLess(moved.max(), 2 * film_stock.WEAVE * 360 * 3 + 0.5)

    def test_dust_flashes_for_one_frame(self):
        dusty = film(dust=5)
        frames = [dusty.develop(flat(120), i)[..., 0] != 120 for i in range(6)]
        self.assertGreater(sum(f.any() for f in frames), 3)
        self.assertLess(np.mean(frames), 0.02)
        self.assertFalse(np.logical_and.reduce(frames).any())

    def test_the_file_keeps_its_frames_in_order_and_hdr_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            source, out = os.path.join(folder, "source.mp4"), os.path.join(folder, "out")
            os.mkdir(out)
            writer = cv2.VideoWriter(source, cv2.VideoWriter_fourcc(*"mp4v"), 12, (320, 180))
            for level in range(20, 220, 10):
                writer.write(flat(level))
            writer.release()
            video = film_stock.shoot(source, {**NONE, "stock": "vivid-slide", "strength": 1, "grain": 0.5}, out)
            clip = surface.Clip(video["path"])
            means = [frame.mean() for frame in clip]
            self.assertEqual((len(means), clip.size, video["props"]["duration"]), (20, (320, 180), 1.667))
            self.assertTrue((np.diff(means) > 0).all())
            self.assertEqual(os.listdir(out), ["video.mp4"])

            hdr = os.path.join(folder, "hdr.mp4")
            subprocess.run([surface.ffmpeg(), "-v", "error", "-i", source, "-vf", "setparams=color_trc=smpte2084", "-c:v", "libx264",
                            "-color_trc", "smpte2084", "-metadata", "title=Video: take one", hdr], check=True)
            request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
                "capability": "video.color.film-stock@1", "inputs": {"video": {"path": hdr}}, "settings": NONE, "output_dir": out}}
            adapter = os.path.join(os.path.dirname(HERE), "src", "adapter.py")
            answer = subprocess.run([sys.executable, "-I", adapter], input=json.dumps(request) + "\n", capture_output=True, text=True).stdout
            self.assertEqual(json.loads(answer)["error"]["data"]["code"], "input.unsuitable")


if __name__ == "__main__":
    unittest.main()
