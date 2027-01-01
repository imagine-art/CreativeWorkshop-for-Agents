"""A room is drawn with a ball in two windows, so it is known what has to move and what has to stand still."""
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
import cinemagraph  # noqa: E402
import surface  # noqa: E402

WIDTH, HEIGHT, FPS = 320, 180, 12
BOX = "0.1,0.2 0.4,0.8"           # x 32 to 128, y 36 to 144
INSIDE, OUTSIDE = (slice(50, 130), slice(45, 115)), (slice(50, 130), slice(205, 275))
DEFAULTS = {"box": BOX, "at": -1, "start": 0, "end": 0, "style": "blend", "overlap": 0.5, "feather": 0,
            "steady": False}


def room(width=WIDTH, height=HEIGHT):
    rng = np.random.default_rng(4)
    wall = np.full((height, width, 3), 120, np.uint8)
    for _ in range(60):
        x, y = int(rng.integers(0, width - 12)), int(rng.integers(0, height - 12))
        cv2.rectangle(wall, (x, y), (x + int(rng.integers(5, 20)), y + int(rng.integers(5, 20))),
                      rng.integers(60, 200, 3).tolist(), -1)
    return wall


def film(path, count=36, shake=0, sound=False, fps=FPS, balls=(80, 240)):
    """A white ball runs down inside the box and, at the same time, on the right where nothing should move."""
    scene = room()
    args = [surface.ffmpeg(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{WIDTH}x{HEIGHT}",
            "-r", str(fps), "-i", "-"]
    if sound:
        args += ["-f", "lavfi", "-i", f"sine=duration={count / fps}", "-c:a", "pcm_s16le"]
    with subprocess.Popen([*args, "-c:v", "ffv1", path], stdin=subprocess.PIPE) as writer:
        for i in range(count):
            picture = scene.copy()
            for x in balls:
                cv2.circle(picture, (x, 55 + 2 * i % 70), 12, (255, 255, 255), -1)
            if shake and i:
                move = np.float32([[1, 0, shake * np.sin(i)], [0, 1, shake * np.cos(i)]])
                picture = cv2.warpAffine(picture, move, (WIDTH, HEIGHT), borderMode=cv2.BORDER_REPLICATE)
            writer.stdin.write(picture.tobytes())
    return path


def frames(path):
    return np.stack([frame.astype(np.int16) for frame in surface.Clip(path)])


def apart(one, other):
    return float(np.abs(one - other).mean())


class CinemagraphTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.folder.cleanup)
        cls.video = film(os.path.join(cls.folder.name, "shot.mkv"), sound=True)

    def make(self, video=None, mask=None, **settings):
        out = tempfile.mkdtemp(dir=self.folder.name)
        return cinemagraph.make(video or self.video, {**DEFAULTS, **settings}, out, mask)

    def picture(self, name, pixels):
        path = os.path.join(self.folder.name, name)
        cv2.imencode(os.path.splitext(name)[1], pixels)[1].tofile(path)
        return path

    def test_only_the_box_moves_and_the_rest_is_the_still_picture(self):
        result = self.make()
        out, source = frames(result["path"]), frames(self.video)
        self.assertEqual(result["props"]["duration"], round(30 / FPS, 3))     # 36 frames less 6 that blend
        self.assertEqual(len(out), 30)
        self.assertFalse(result["props"]["has_audio"])
        self.assertAlmostEqual(result["props"]["moving_share"], 0.18, places=2)
        self.assertGreater(max(apart(frame[INSIDE], out[0][INSIDE]) for frame in out), 10)
        for frame in out:
            self.assertLess(apart(frame[OUTSIDE], source[0][OUTSIDE]), 3)
        # the source ball has moved on outside the box, the result has not
        self.assertGreater(apart(source[15][OUTSIDE], source[0][OUTSIDE]), 10)

    def test_blend_loop_joins_without_a_jump(self):
        out = frames(self.make(feather=0)["path"])
        steps = [apart(a[INSIDE], b[INSIDE]) for a, b in zip(out, np.roll(out, -1, 0))]
        self.assertLess(steps[-1], 1.5 * max(steps[:20]))
        source = frames(self.video)
        self.assertLess(apart(out[0][INSIDE], source[6][INSIDE]), 3)

    def test_boomerang_returns_the_way_it_came(self):
        out = frames(self.make(style="boomerang", end=1)["path"])
        self.assertEqual(len(out), 22)                         # 12 forward, 10 back
        for i in range(1, 11):
            self.assertLess(apart(out[i][INSIDE], out[-i][INSIDE]), 3)

    def test_start_end_and_at_choose_the_motion_and_the_still_picture(self):
        source = frames(self.video)
        out = frames(self.make(start=1, end=2, at=2.5)["path"])
        self.assertEqual(len(out), 8)                          # 12 frames, a third of them blend
        self.assertLess(apart(out[0][OUTSIDE], source[30][OUTSIDE]), 3)
        self.assertLess(apart(out[0][INSIDE], source[16][INSIDE]), 3)

    def test_mask_picture_replaces_the_box(self):
        mask = np.zeros((HEIGHT, WIDTH), np.uint8)
        mask[36:144, 192:288] = 255
        clear = np.dstack([np.full((HEIGHT, WIDTH, 3), 255, np.uint8), mask])
        for path in (self.picture("mask.png", mask), self.picture("painted.png", clear),
                     self.picture("deep.png", mask.astype(np.uint16) * 257)):
            out = frames(self.make(mask=path)["path"])
            self.assertGreater(max(apart(frame[OUTSIDE], out[0][OUTSIDE]) for frame in out), 10, path)
            self.assertLess(max(apart(frame[INSIDE], out[0][INSIDE]) for frame in out), 3, path)

    def test_feather_softens_the_edge(self):
        clip = surface.Clip(self.video)
        soft = cinemagraph.soft_area(clip, {**DEFAULTS, "feather": 0.03}, None)
        self.assertTrue(0.2 < soft[90, 128] < 0.8)
        self.assertAlmostEqual(float(soft[90, 80]), 1, places=5)
        self.assertEqual(soft[90, 250], 0)

    def test_masks_and_boxes_that_cannot_work_are_refused(self):
        for mask, words in ((np.zeros((HEIGHT, WIDTH), np.uint8), "nothing would move"),
                            (np.full((HEIGHT, WIDTH), 255, np.uint8), "nothing would stand still"),
                            (np.full((HEIGHT, HEIGHT), 255, np.uint8), "another shape")):
            with self.assertRaisesRegex(ValueError, words):
                self.make(mask=self.picture("bad.png", mask))
        for settings in ({"box": "400,400 500,500"}, {"box": "0,0 1,1"}, {"at": 60}, {"start": 60},
                         {"start": 2, "end": 1}, {"style": "spin"}):
            with self.assertRaises(ValueError, msg=settings):
                self.make(**settings)

    def test_long_motion_is_refused_but_a_part_of_a_long_video_works(self):
        long = film(os.path.join(self.folder.name, "long.mkv"), count=40 * FPS)
        with self.assertRaisesRegex(cinemagraph.Unsuitable, "longer than 30 seconds"):
            self.make(long)
        self.assertEqual(len(frames(self.make(long, start=35, end=37)["path"])), 18)

    def test_a_shaking_camera_is_lined_up(self):
        shaken = film(os.path.join(self.folder.name, "shaken.mkv"), shake=3, balls=(80,))
        still = frames(shaken)[0]
        edge = (slice(40, 140), slice(34, 58))             # inside the box, beside the ball
        loose = frames(self.make(shaken)["path"])
        held = self.make(shaken, steady=True)
        self.assertTrue(held["props"]["steadied"])
        worst = max(apart(frame[edge], still[edge]) for frame in frames(held["path"]))
        self.assertLess(worst, 0.4 * max(apart(frame[edge], still[edge]) for frame in loose))

    def test_turned_phone_video_is_read_upright(self):
        plain = os.path.join(self.folder.name, "plain.mp4")
        turned = os.path.join(self.folder.name, "turned.mp4")
        run = [surface.ffmpeg(), "-y", "-v", "error"]
        subprocess.run([*run, "-i", self.video, "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", plain], check=True)
        subprocess.run([*run, "-display_rotation", "90", "-i", plain, "-c", "copy", turned], check=True)
        result = self.make(turned, box="0.2,0.6 0.8,0.9")
        self.assertEqual((result["props"]["width"], result["props"]["height"]), (HEIGHT, WIDTH))
        self.assertEqual(frames(result["path"]).shape[1:3], (WIDTH, HEIGHT))

    def test_variable_frame_rate_keeps_its_length(self):
        uneven = os.path.join(self.folder.name, "uneven.mkv")
        subprocess.run([surface.ffmpeg(), "-y", "-v", "error", "-i", self.video, "-an", "-vf",
                        "setpts='if(lt(N,18),N,18+(N-18)*3)/12/TB'", "-fps_mode", "vfr", "-c:v", "ffv1", uneven],
                       check=True)
        props = self.make(uneven, style="boomerang")["props"]
        count = sum(1 for _ in surface.Clip(uneven))
        self.assertEqual(props["duration"], round((2 * count - 2) / surface.Clip(uneven).fps, 3))
        self.assertAlmostEqual(count / surface.Clip(uneven).fps, 6, delta=0.5)

    def test_adapter_writes_a_nested_folder_and_reports_clear_errors(self):
        nested = os.path.join(self.folder.name, "a", "b", "c")
        call = {"capability": "video.generate.cinemagraph@1", "settings": DEFAULTS, "output_dir": nested,
                "inputs": {"video": {"path": self.video}}}
        self.assertTrue(os.path.isfile(adapter.invoke(call)["outputs"]["video"]["path"]))
        self.assertEqual(os.listdir(nested), ["video.mp4"])
        for path, settings, code in ((self.video, {**DEFAULTS, "box": "5,5"}, "input.invalid"),
                                     (self.picture("no.png", room()[:, :, 0])[:-4], DEFAULTS, "input.unreadable")):
            with self.assertRaises(adapter.ProviderError) as caught:
                adapter.invoke({**call, "settings": settings, "inputs": {"video": {"path": path}}})
            self.assertEqual(caught.exception.code, code)


if __name__ == "__main__":
    unittest.main()
