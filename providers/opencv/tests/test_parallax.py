"""image.effects.parallax: what moves, what stays, and what it refuses."""
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib
from unittest.mock import patch

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ADAPTER = os.path.join(os.path.dirname(HERE), "src", "adapter.py")
sys.path.insert(0, os.path.dirname(ADAPTER))
import parallax  # noqa: E402
import surface  # noqa: E402

WIDTH, HEIGHT = 480, 270


def scene():
    """A grey noise wall with a red square standing in front of it, and the matching depth map."""
    random = np.random.default_rng(7)
    wall = cv2.resize(random.integers(60, 200, (27, 48), np.uint8), (WIDTH, HEIGHT), interpolation=cv2.INTER_CUBIC)
    picture = cv2.cvtColor(wall, cv2.COLOR_GRAY2BGR)
    picture[95:175, 200:280] = (20, 20, 230)
    depth = np.zeros((HEIGHT, WIDTH), np.uint8)
    depth[95:175, 200:280] = 255
    return picture, depth


def red(frame):
    """Middle (x, y) and area of the red square."""
    mask = (frame[..., 2].astype(int) - frame[..., 1] > 100)
    ys, xs = np.nonzero(mask)
    return xs.mean(), ys.mean(), mask.sum()


class Parallax(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name
        picture, depth = scene()
        self.photo = self.save("photo.png", picture)
        self.depth = self.save("depth.png", depth)

    def save(self, name, picture):
        path = os.path.join(self.dir, name)
        ok, data = cv2.imencode(os.path.splitext(name)[1], picture)
        self.assertTrue(ok)
        data.tofile(path)
        return path

    def run_tool(self, photo=None, depth=None, **settings):
        out = tempfile.mkdtemp(dir=self.dir)
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "image.effects.parallax@1", "settings": settings, "output_dir": out,
            "inputs": {"image": {"path": photo or self.photo}, "depth": {"path": depth or self.depth}}}}
        reply = json.loads(subprocess.run([sys.executable, "-I", ADAPTER], input=json.dumps(request) + "\n",
                                          capture_output=True, text=True, check=True).stdout)
        return reply["error"]["data"] if "error" in reply else reply["result"]["outputs"]["video"]

    def frames(self, video):
        width, height = video["props"]["width"], video["props"]["height"]
        raw = subprocess.run([surface.ffmpeg(), "-v", "error", "-i", video["path"], *surface.EXACT,
                              "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True, check=True).stdout
        return list(np.frombuffer(raw, np.uint8).reshape(-1, height, width, 3))

    def test_near_things_move_and_the_far_wall_stays(self):
        video = self.run_tool(strength=1, focus=0, duration=1, fps=20)
        shots = self.frames(video)
        self.assertEqual(len(shots), 20)
        self.assertEqual((video["props"]["width"], video["props"]["height"]), (WIDTH, HEIGHT))
        right, left = red(shots[5]), red(shots[15])          # a quarter and three quarters of the way round
        self.assertGreater(right[0] - left[0], 50)           # 2 x 28.8 pixels, enlarged by the margin
        self.assertLess(abs(right[1] - left[1]), 1.5)        # sway does not move up or down
        corner = [shot[:60, :120].astype(int) for shot in (shots[5], shots[15])]
        self.assertLess(np.abs(corner[0] - corner[1]).mean(), 3)

    def test_the_near_square_stays_whole(self):
        areas = [red(shot)[2] for shot in self.frames(self.run_tool(strength=1, focus=0, duration=1, fps=12))]
        self.assertLess(max(areas) / min(areas), 1.1)

    def test_rise_and_orbit(self):
        shots = self.frames(self.run_tool(motion="rise", strength=1, focus=0, duration=1, fps=20))
        self.assertGreater(red(shots[5])[1] - red(shots[15])[1], 40)
        self.assertLess(abs(red(shots[5])[0] - red(shots[15])[0]), 1.5)
        shots = self.frames(self.run_tool(motion="orbit", strength=1, focus=0, duration=1, fps=20))
        self.assertGreater(red(shots[5])[0] - red(shots[15])[0], 50)
        self.assertGreater(red(shots[0])[1] - red(shots[10])[1], 20)

    def test_loop_ends_where_it_began_and_push_in_does_not(self):
        shots = [shot.astype(int) for shot in self.frames(self.run_tool(duration=1, fps=30))]
        step = np.abs(shots[1] - shots[0]).mean()
        self.assertLess(np.abs(shots[-1] - shots[0]).mean(), step * 1.2)
        shots = self.frames(self.run_tool(motion="push-in", strength=1, focus=0, duration=1, fps=20))
        self.assertGreater(red(shots[-1])[2], red(shots[0])[2] * 1.4)

    def test_no_view_reaches_past_the_edge_of_the_photo(self):
        picture, depth = np.zeros((60, 500, 3), np.uint8), np.zeros((60, 500), np.float32)
        reached = []

        def look(picture, depth, place, levels):
            for level in (0.0, 0.5, 1.0):
                zoom, right, down = place(level)
                for side, shift in ((500, right), (60, down)):
                    middle = (side - 1) / 2
                    reached.append((middle - middle * zoom + shift, middle + middle * zoom + shift, side))
            return picture

        with patch.object(parallax, "_view", look):
            for motion in ("sway", "rise", "orbit", "push-in"):
                for focus in (0.0, 0.5, 1.0):
                    list(parallax.frames(picture, depth, {"motion": motion, "strength": 1, "focus": focus}, 8))
        for low, high, side in reached:
            self.assertGreaterEqual(low, -0.01)
            self.assertLessEqual(high, side - 1 + 0.01)

    def test_strength_zero_holds_still(self):
        shots = self.frames(self.run_tool(strength=0, duration=0.5, fps=10))
        self.assertTrue(all(np.array_equal(shots[0], shot) for shot in shots))

    def test_sixteen_bit_depth_transparency_odd_sides_and_size(self):
        picture, depth = scene()
        clear = cv2.cvtColor(picture, cv2.COLOR_BGR2BGRA)[:269, :479]
        clear[:40, :, 3] = 0
        photo = self.save("clear.png", clear)
        deep = self.save("deep.png", depth[:269, :479].astype(np.uint16) * 257)
        video = self.run_tool(photo, deep, size=320, duration=0.5, fps=10)
        self.assertEqual((video["props"]["width"], video["props"]["height"]), (320, 180))
        self.assertLess(self.frames(video)[0][5:20].mean(), 10)          # what was see-through is black
        self.assertFalse(video["props"]["has_audio"])

    def test_a_phone_photo_lying_on_its_side_comes_out_upright(self):
        picture, depth = scene()
        ok, data = cv2.imencode(".jpg", picture)
        # EXIF with one tag: orientation 6, turn a quarter clockwise to view.
        tiff = b"MM\x00*\x00\x00\x00\x08\x00\x01\x01\x12\x00\x03\x00\x00\x00\x01\x00\x06\x00\x00\x00\x00\x00\x00"
        app1 = b"\xff\xe1" + struct.pack(">H", len(tiff) + 8) + b"Exif\x00\x00" + tiff
        photo = os.path.join(self.dir, "phone.jpg")
        with open(photo, "wb") as f:
            f.write(data.tobytes()[:2] + app1 + data.tobytes()[2:])
        upright = self.save("upright.png", cv2.rotate(depth, cv2.ROTATE_90_CLOCKWISE))
        video = self.run_tool(photo, upright, duration=0.5, fps=10)
        self.assertEqual((video["props"]["width"], video["props"]["height"]), (HEIGHT, WIDTH))

    def test_refusals(self):
        flat = self.save("flat.png", np.full((HEIGHT, WIDTH), 90, np.uint8))
        square = self.save("square.png", scene()[1][:, :270])
        tiny = self.save("tiny.png", np.zeros((20, 20, 3), np.uint8))
        broken = os.path.join(self.dir, "broken.png")
        with open(broken, "wb") as f:
            f.write(b"not a picture")
        self.assertIn("flat", self.run_tool(depth=flat)["message"])
        self.assertIn("same shape", self.run_tool(depth=square)["message"])
        self.assertIn("32 pixels", self.run_tool(photo=tiny)["message"])
        strip = self.save("strip.png", np.zeros((40, 4000, 3), np.uint8))
        self.assertIn("too long and thin", self.run_tool(photo=strip)["message"])
        ok, still = cv2.imencode(".png", scene()[0])
        moving = os.path.join(self.dir, "moving.png")
        with open(moving, "wb") as f:          # an animation control chunk after the 33 bytes of signature and header
            chunk = b"acTL" + struct.pack(">II", 2, 0)
            f.write(still.tobytes()[:33] + struct.pack(">I", 8) + chunk + struct.pack(">I", zlib.crc32(chunk))
                    + still.tobytes()[33:])
        self.assertIn("animation", self.run_tool(photo=moving)["message"])
        self.assertEqual(self.run_tool(depth=broken)["code"], "input.unreadable")
        self.assertEqual(self.run_tool(photo=broken)["code"], "input.unreadable")


if __name__ == "__main__":
    unittest.main()
