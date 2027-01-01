"""A made-up wall is filmed with a made-up camera, so the true movement is known for every frame."""
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.join(ROOT, "providers", "opencv", "src"))
import adapter  # noqa: E402
import copy_camera  # noqa: E402
import surface  # noqa: E402

DEFAULTS = {"amount": 1, "part": "all", "fit": "hold", "edges": "zoom-in"}
WIDTH, HEIGHT, COUNT, FPS = 320, 180, 36, 12


def wall(seed=0, width=960, height=720):
    """A large wall with many patches; the camera sees only a part of it."""
    rng = np.random.default_rng(seed)
    grain = cv2.GaussianBlur(rng.normal(0, 1, (height, width, 3)).astype(np.float32), (0, 0), 1.2)
    picture = 120 + grain / grain.std() * 6
    for _ in range(width * height // 1500):
        x, y = int(rng.integers(0, width)), int(rng.integers(0, height))
        w, h = (int(side) for side in rng.integers(8, 40, 2))
        cv2.rectangle(picture, (x, y), (x + w, y + h), rng.integers(40, 220, 3).tolist(), -1, cv2.LINE_AA)
    return cv2.GaussianBlur(picture, (0, 0), 0.7)


def film(path, camera, scene=None, size=(WIDTH, HEIGHT), fps=FPS, extra=None, tone=None, args=()):
    """camera: one (x, y, zoom, clockwise degrees) for each frame; x and y in pixels of this film."""
    scene = wall() if scene is None else scene
    middle = (scene.shape[1] - 1) / 2, (scene.shape[0] - 1) / 2
    command = [surface.ffmpeg(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
               "-s", f"{size[0]}x{size[1]}", "-r", str(fps), "-i", "-"]
    if tone:
        command += ["-f", "lavfi", "-i", f"sine=frequency={tone}:duration={len(camera) / fps}", "-c:a", "pcm_s16le"]
    rng = np.random.default_rng(5)
    with subprocess.Popen([*command, "-c:v", "ffv1", *args, path], stdin=subprocess.PIPE) as writer:
        for index, (x, y, zoom, degrees) in enumerate(camera):
            turn = math.radians(degrees)
            a, b = zoom * math.cos(turn), zoom * math.sin(turn)
            look = middle[0] + x, middle[1] + y
            move = np.float64([[a, -b, (size[0] - 1) / 2 - a * look[0] + b * look[1]],
                               [b, a, (size[1] - 1) / 2 - b * look[0] - a * look[1]]])
            picture = cv2.warpAffine(scene, move, size, flags=cv2.INTER_CUBIC)
            if extra:
                picture = extra(index, picture)
            picture = picture + rng.normal(0, 1, picture.shape)
            writer.stdin.write(np.clip(np.rint(picture), 0, 255).astype(np.uint8).tobytes())
    return path


def pan_zoom_roll(count=COUNT):
    """A pan of 50 pixels with a small climb, a push in and a roll of 5 degrees."""
    steps = np.linspace(0, 1, count)
    ease = steps * steps * (3 - 2 * steps)
    return [(50 * e, -18 * e, 1 + .3 * e, 5 * e) for e in ease]


def still(count=COUNT):
    return [(0, 0, 1, 0)] * count


def measured(path):
    """[(x and y in shares of the diagonal, zoom, degrees)] for each frame."""
    places, size, _ = copy_camera.follow(path)
    values = copy_camera.Path.of(places, size).values.copy()
    values[:, 2], values[:, 3] = np.exp(values[:, 2]), np.degrees(values[:, 3])
    return values


def truth(camera, size=(WIDTH, HEIGHT)):
    values = np.float64(camera)
    values[:, :2] /= math.hypot(*size)
    return values


def frames(path):
    return [frame.copy() for frame in surface.Clip(path)]


class CopyCamera(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name

    def film(self, name, camera, **how):
        return film(os.path.join(self.folder, name + ".mkv"), camera, **how)

    def run_tool(self, video, reference, **settings):
        out = tempfile.mkdtemp(dir=self.folder)
        result = adapter.copy_camera(video, DEFAULTS | settings, out, reference)
        with open(result["path"]["path"], encoding="utf-8") as file:
            self.assertEqual(json.load(file), result["path"]["props"])
        self.assertEqual(sorted(os.listdir(out)), ["camera-path.json", "video.mp4"])
        return result["video"], result["path"]["props"]

    def refused(self, video, reference, words, **settings):
        with self.assertRaises(adapter.ProviderError) as caught:
            self.run_tool(video, reference, **settings)
        self.assertEqual(caught.exception.code, "input.unsuitable")
        self.assertIn(words, str(caught.exception))

    def assertMoves(self, values, wanted, place=.005, zoom=.01, degrees=.2):
        """Places within a share of the diagonal, zoom within a share, roll within degrees."""
        self.assertEqual(values.shape, wanted.shape)
        self.assertLess(np.linalg.norm(values[:, :2] - wanted[:, :2], axis=1).max(), place)
        self.assertLess(np.abs(values[:, 2] / wanted[:, 2] - 1).max(), zoom)
        self.assertLess(np.abs(values[:, 3] - wanted[:, 3]).max(), degrees)

    def test_known_move_is_measured(self):
        camera = pan_zoom_roll()
        self.assertMoves(measured(self.film("reference", camera)), truth(camera), .002, .003, .1)

    def test_the_video_gets_the_same_move(self):
        camera = pan_zoom_roll()
        reference = self.film("reference", camera)
        video, report = self.run_tool(self.film("still", still(), scene=wall(9), tone=440), reference)
        props = video["props"]
        self.assertEqual((props["width"], props["height"], props["fps"], props["duration"], props["has_audio"]),
                         (WIDTH, HEIGHT, FPS, 3.0, True))
        self.assertEqual(report["reference"]["frames"], COUNT)
        self.assertGreater(report["enlarged"], 1)
        wanted = truth(camera)
        wanted[:, :2] /= report["enlarged"]             # the same way on the screen, over an enlarged picture
        values = measured(video["path"])
        values[:, :2] /= report["enlarged"]
        self.assertMoves(values, wanted)

    def test_no_empty_edge_shows(self):
        """A bright frame is drawn around the video; it must stay out of view, but only just."""
        def framed(_, picture):
            cv2.rectangle(picture, (0, 0), (WIDTH - 1, HEIGHT - 1), (0, 0, 255), 1)
            return picture
        flat = np.full((720, 960, 3), 90, np.float32)
        wide = self.film("framed", still(), scene=flat, extra=framed)
        _, report = self.run_tool(wide, self.film("reference", pan_zoom_roll()))
        clip, looks, _ = copy_camera.plan(wide, self.film("reference2", pan_zoom_roll()), DEFAULTS)
        corners = np.float64([[0, 0, 1], [WIDTH - 1, 0, 1], [0, HEIGHT - 1, 1], [WIDTH - 1, HEIGHT - 1, 1]]).T
        seen = (looks @ corners)[:, :2]
        self.assertGreaterEqual(seen.min(), -1e-6)
        self.assertLessEqual(seen[:, 0].max(), WIDTH - 1 + 1e-6)
        self.assertLessEqual(seen[:, 1].max(), HEIGHT - 1 + 1e-6)
        room = min(seen[:, 0].min() + WIDTH - 1 - seen[:, 0].max(), seen[:, 1].min() + HEIGHT - 1 - seen[:, 1].max())
        self.assertLess(room, .01)                      # not enlarged more than needed
        self.assertLess(report["enlarged"], 1.6)

    def test_keyframes_describe_the_drawn_move(self):
        """Each keyframe names the place in the source that is in the middle of the result."""
        camera = pan_zoom_roll()
        scene = self.film("still", still(), scene=wall(9))
        reference = self.film("reference", camera)
        _, report = self.run_tool(scene, reference)
        _, looks, _ = copy_camera.plan(scene, reference, DEFAULTS)
        keys = report["keyframes"]
        self.assertEqual(len(keys), COUNT)
        middle = np.float64([(WIDTH - 1) / 2, (HEIGHT - 1) / 2, 1])
        for index, key in enumerate(keys):
            place = (looks[index] @ middle)[:2]
            self.assertAlmostEqual(key["t"], index / FPS, 3)
            self.assertAlmostEqual((key["x"] - .5) * WIDTH, place[0] - middle[0], 1)
            self.assertAlmostEqual((key["y"] - .5) * HEIGHT, place[1] - middle[1], 1)
        self.assertAlmostEqual(keys[-1]["zoom"] / keys[0]["zoom"], 1.3, 2)
        self.assertAlmostEqual(keys[-1]["rotation"], 5, 1)
        self.assertGreater(keys[-1]["x"], keys[0]["x"])

    def test_half_and_double(self):
        camera = [(20 * i / COUNT, 0, 1, 0) for i in range(COUNT)]
        reference = self.film("reference", camera)
        scene = self.film("still", still(), scene=wall(9))
        for amount in (.5, 2):
            with self.subTest(amount):
                video, _ = self.run_tool(scene, reference, amount=amount)
                self.assertMoves(measured(video["path"]), truth([(x * amount, 0, 1, 0) for x, *_ in camera]))

    def test_the_limit_is_for_hiding_edges_and_not_for_the_copied_zoom(self):
        """A centred zoom leaves no edges, so it may go past the limit that holds for the extra crop."""
        reference = self.film("reference", [(0, 0, 2 ** (i / (COUNT - 1)), 0) for i in range(COUNT)])
        scene = self.film("still", still(), scene=wall(9))
        _, looks, report = copy_camera.plan(scene, reference, DEFAULTS | {"amount": 2})
        self.assertAlmostEqual(report["enlarged"], 1, 1)
        zoom = report["keyframes"][-1]["zoom"]
        self.assertGreater(zoom, copy_camera.LARGEST)
        self.assertAlmostEqual(zoom, 4, delta=.1)
        self.assertAlmostEqual(1 / np.hypot(*looks[-1][:2, 0]), zoom, 3)

    def test_none_of_the_move_leaves_the_video_alone(self):
        scene = self.film("still", still(6), scene=wall(9))
        video, report = self.run_tool(scene, self.film("reference", pan_zoom_roll()), amount=0)
        self.assertEqual(report["enlarged"], 1)
        for before, after in zip(frames(scene), frames(video["path"]), strict=True):
            self.assertLess(np.abs(before.astype(float) - after).mean(), 4)

    def test_smooth_and_shake_are_parted(self):
        rng = np.random.default_rng(3)
        count, fps = 72, 24
        hand = rng.normal(0, 1.5, (count, 2))
        hand[0] = 0
        reference = self.film("reference", [(60 * i / count + hand[i, 0], hand[i, 1], 1, 0) for i in range(count)],
                              fps=fps)
        scene = self.film("still", still(count), scene=wall(9), fps=fps)
        diagonal = math.hypot(WIDTH, HEIGHT)
        smooth = measured(self.run_tool(scene, reference, part="smooth")[0]["path"])[:, :2] * diagonal
        shake = measured(self.run_tool(scene, reference, part="shake")[0]["path"])[:, :2] * diagonal
        self.assertAlmostEqual(smooth[-1, 0] - smooth[0, 0], 60, delta=4)
        self.assertLess(np.diff(smooth, n=2, axis=0).std(), .25)
        self.assertGreater(np.diff(shake, n=2, axis=0).std(), 2)
        self.assertLess(abs(shake[-12:, 0].mean() - shake[:12, 0].mean()), 2)
        jitter = hand - hand.mean(0)
        self.assertGreater(np.corrcoef(jitter[:, 1], shake[:, 1])[0, 1], .95)

    def test_different_lengths(self):
        reference = self.film("reference", [(i * 2, 0, 1, 0) for i in range(12)])
        scene = self.film("still", still(34), scene=wall(9))
        runs = {fit: measured(self.run_tool(scene, reference, fit=fit)[0]["path"])[:, 0] * math.hypot(WIDTH, HEIGHT)
                for fit in ("hold", "stretch", "back-and-forth")}
        self.assertAlmostEqual(runs["hold"][5], 10, delta=1)
        self.assertLess(np.ptp(runs["hold"][11:]), .7)
        self.assertAlmostEqual(runs["stretch"][33], 22, delta=1)
        self.assertAlmostEqual(runs["stretch"][16], 22 * 16 / 33, delta=1)
        self.assertAlmostEqual(runs["back-and-forth"][11], 22, delta=1)
        self.assertAlmostEqual(runs["back-and-forth"][22], 0, delta=1)
        self.assertAlmostEqual(runs["back-and-forth"][33], 22, delta=1)

    def test_other_frame_rate_and_shape(self):
        """A wide reference at 24 frames a second moves an upright video at 12."""
        camera = [(i * 1.0, 0, 1 + i / 160, 0) for i in range(48)]
        reference = self.film("reference", camera, fps=24)
        video, _ = self.run_tool(self.film("still", still(24), scene=wall(9), size=(180, 320)), reference)
        self.assertEqual((video["props"]["width"], video["props"]["height"]), (180, 320))
        self.assertMoves(measured(video["path"]), truth(camera)[::2])

    def test_wide_pixels(self):
        """A squeezed video turns without being sheared: a roll stays a roll when the pixels are not square."""
        camera = [(0, 0, 1, i / 4) for i in range(24)]
        scene = self.film("still", still(24), scene=wall(9), args=("-vf", "scale=160:180,setsar=2/1"))
        self.assertEqual(surface.Clip(scene).sar, "2/1")
        video, _ = self.run_tool(scene, self.film("reference", camera))
        self.assertEqual(surface.Clip(video["path"]).sar, "2/1")
        self.assertMoves(measured(video["path"]), truth(camera))

    def test_a_person_walking_by_is_not_copied(self):
        camera = [(i, 0, 1, 0) for i in range(COUNT)]
        coat = wall(4, 60, 150)

        def person(index, picture):
            picture[25:175, 20 + 6 * index:80 + 6 * index] = coat[:, :max(0, min(60, WIDTH - 20 - 6 * index))]
            return picture
        self.assertMoves(measured(self.film("reference", camera, extra=person)), truth(camera))

    def test_black_bars_are_not_background(self):
        camera = [(i, 0, 1, 0) for i in range(COUNT)]

        def bars(_, picture):
            picture[:24] = picture[-24:] = 0
            return picture
        self.assertMoves(measured(self.film("reference", camera, extra=bars)), truth(camera))

    def test_long_pan_beyond_the_first_view(self):
        """The camera travels farther than its own width, so the first frame is long out of view."""
        camera = [(-280 + 8 * i, 0, 1, 0) for i in range(71)]
        wanted = truth(camera)
        wanted[:, 0] -= wanted[0, 0]
        self.assertMoves(measured(self.film("reference", camera)), wanted, .01)

    def test_a_flash_is_bridged(self):
        camera = pan_zoom_roll()
        reference = self.film("reference", camera, extra=lambda i, picture: picture * 0 + 250 if i in (15, 16) else picture)
        _, report = self.run_tool(self.film("still", still(), scene=wall(9)), reference)
        self.assertEqual(report["reference"]["bridged_frames"], 2)
        self.assertAlmostEqual(report["keyframes"][-1]["rotation"], 5, 1)

    def test_mirror_keeps_the_size(self):
        scene = self.film("still", still(), scene=wall(9))
        video, report = self.run_tool(scene, self.film("reference", pan_zoom_roll()), edges="mirror")
        self.assertEqual((report["enlarged"], report["keyframes"][0]["zoom"]), (1, 1))
        self.assertLess(np.abs(frames(scene)[0].astype(float) - frames(video["path"])[0]).mean(), 4)
        self.assertGreater(min(frame.max(2).min() for frame in frames(video["path"])), 5)

    def test_refusals(self):
        scene = self.film("still", still(), scene=wall(9))
        self.refused(scene, self.film("fixed", still()), "no camera movement")
        self.refused(scene, self.film("steady", [(i, 0, 1, 0) for i in range(COUNT)]), "no camera shake", part="shake")
        self.refused(scene, self.film("short", still(2)), "too short")
        self.refused(scene, self.film("plain", still(), scene=np.full((720, 960, 3), 90, np.float32)), "0.08 seconds")
        self.refused(scene, self.film("brief", still(4), scene=np.full((720, 960, 3), 90, np.float32)), "0.08 seconds")
        after = np.rint(wall(7)[:HEIGHT, :WIDTH])
        cut = self.film("cut", pan_zoom_roll(), extra=lambda i, picture: after if i >= 18 else picture)
        self.refused(scene, cut, "1.50 seconds")
        far = self.film("far", [(-280 + 8 * i, 0, 1, 0) for i in range(71)])
        self.refused(self.film("long", still(71), scene=wall(9)), far, "enlarged", amount=1.5)
        self.refused(self.film("long2", still(71), scene=wall(9)), far, "leaves the picture", edges="mirror")

    def test_damaged_reference(self):
        broken = os.path.join(self.folder, "broken.mp4")
        with open(broken, "wb") as file:
            file.write(b"not a video")
        with self.assertRaises(adapter.ProviderError) as caught:
            self.run_tool(self.film("still", still(6)), broken)
        self.assertEqual(caught.exception.code, "input.unreadable")

    def test_same_result_twice(self):
        scene, reference = self.film("still", still(), scene=wall(9)), self.film("reference", pan_zoom_roll())
        first, second = (self.run_tool(scene, reference) for _ in range(2))
        self.assertEqual(first[1], second[1])
        for one, two in zip(frames(first[0]["path"]), frames(second[0]["path"]), strict=True):
            self.assertTrue(np.array_equal(one, two))

    def test_through_the_adapter(self):
        out = tempfile.mkdtemp(dir=self.folder)
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "video.effects.copy-camera@1", "settings": DEFAULTS, "output_dir": out,
            "inputs": {"video": {"path": self.film("still", still(), scene=wall(9))},
                       "reference": {"path": self.film("reference", pan_zoom_roll())}}}}
        done = subprocess.run([sys.executable, "-I", os.path.join(ROOT, "providers", "opencv", "src", "adapter.py")],
                              input=json.dumps(request) + "\n", capture_output=True, text=True, timeout=120)
        answer = json.loads(done.stdout.splitlines()[-1])
        self.assertIn("result", answer, done.stdout + done.stderr)
        self.assertEqual(answer["result"]["outputs"]["path"]["format"], "json")


if __name__ == "__main__":
    unittest.main()
