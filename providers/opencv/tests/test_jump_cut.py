"""Tests for video.transition.hide-jump-cut. The speaker is drawn here, so where the head should be is known."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE = os.path.join(os.path.dirname(HERE), "src")
sys.path.insert(0, SOURCE)
import jump_cut as jc  # noqa: E402
import surface  # noqa: E402

WIDTH, HEIGHT = 320, 180
RED = 40, 40, 230


def cloth(seed, low, high, size=(WIDTH, HEIGHT)):
    rough = np.random.default_rng(seed).integers(low, high, (size[1] // 9, size[0] // 9, 3), np.uint8)
    return cv2.resize(rough, size, interpolation=cv2.INTER_CUBIC)


WALL, SKIN = cloth(1, 120, 190), cloth(2, 60, 110, (90, 110))


def speaker(x, mouth=4, wall=WALL):
    """A head with a red dot on the forehead, `x` pixels from the left of the picture."""
    picture, face = wall.copy(), SKIN.copy()
    cv2.circle(face, (45, 25), 6, RED, -1, cv2.LINE_AA)
    for eye in (28, 62):
        cv2.circle(face, (eye, 48), 5, (20, 20, 20), -1, cv2.LINE_AA)
    cv2.ellipse(face, (45, 80), (14, mouth), 0, 0, 360, (30, 20, 90), -1, cv2.LINE_AA)
    shape = np.zeros(face.shape[:2], np.uint8)
    cv2.ellipse(shape, (45, 55), (40, 52), 0, 0, 360, 255, -1)
    move = np.float32([[1, 0, x], [0, 1, 40]])
    cover = cv2.warpAffine(shape, move, (WIDTH, HEIGHT))[..., None] / 255.
    return np.rint(picture * (1 - cover) + cv2.warpAffine(face, move, (WIDTH, HEIGHT)) * cover).astype(np.uint8)


def piece(start, count=12):
    """The speaker sways slowly to the right and talks."""
    return [speaker(start + .5 * i, round(3 + 3 * abs(np.sin(i * .9)))) for i in range(count)]


def dot(picture):
    """Where the red dot is, from the left."""
    blue, green, red = (picture[..., i].astype(int) for i in range(3))
    weight = np.clip(red - np.maximum(blue, green) - 60, 0, None)
    return (weight.sum(0) * np.arange(picture.shape[1])).sum() / weight.sum()


def film(folder, pictures, fps=12, sound=False):
    path = os.path.join(folder, "source.mp4")
    tone = ["-f", "lavfi", "-i", f"sine=440:duration={len(pictures) / fps}"] if sound else []
    subprocess.run([surface.ffmpeg(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s",
                    "%dx%d" % pictures[0].shape[1::-1], "-r", str(fps), "-i", "-", *tone, "-c:v", "libx264", "-crf", "12",
                    "-pix_fmt", "yuv420p", path], input=b"".join(p.tobytes() for p in pictures), check=True)
    return path


def ask(path, out, **settings):
    request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
        "capability": "video.transition.hide-jump-cut@1", "inputs": {"video": {"path": path}},
        "settings": settings, "output_dir": out}}
    return json.loads(subprocess.run([sys.executable, "-I", os.path.join(SOURCE, "adapter.py")], text=True, check=True,
                                     input=json.dumps(request) + "\n", capture_output=True).stdout)


class HideJumpCut(unittest.TestCase):
    def hide(self, pictures, **settings):
        """The finished pictures, the report and the reply."""
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "out")
            os.mkdir(out)
            reply = ask(film(tmp, pictures, sound=True), out, **settings)
            self.assertNotIn("error", reply)
            with open(reply["result"]["outputs"]["report"]["path"], encoding="utf-8") as stream:
                report = json.load(stream)
            return list(surface.Clip(reply["result"]["outputs"]["video"]["path"])), report, reply["result"]["outputs"]

    def refused(self, code, pictures, **settings):
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "out")
            os.mkdir(out)
            reply = ask(film(tmp, pictures), out, **settings)
            self.assertEqual(reply["error"]["data"]["code"], code, reply)
            self.assertEqual(os.listdir(out), [])

    def test_the_head_glides_across_and_the_rest_stays(self):
        pictures = piece(70) + piece(95)
        done, report, outputs = self.hide(pictures, duration=.5)
        self.assertEqual(report, {"hidden": [{"at": 1.0, "start": .75, "end": 1.25}], "left": []})
        self.assertEqual(len(done), len(pictures))
        self.assertTrue(outputs["video"]["props"]["has_audio"])
        self.assertEqual(outputs["video"]["props"]["fps"], 12)
        places = np.diff([dot(p) for p in done])
        self.assertGreater(max(np.diff([dot(p) for p in pictures])), 18)
        self.assertLess(max(places), 8)
        self.assertGreater(min(places), -.5)
        for i in [*range(9), *range(15, 24)]:
            self.assertLess(cv2.absdiff(done[i], pictures[i]).mean(), 2.5, i)

    def test_the_wall_and_the_face_stay_sharp_halfway(self):
        done, _, _ = self.hide(piece(70) + piece(85), duration=.5)
        for i in (11, 12):
            best = min(cv2.absdiff(done[i], speaker(x, 4))[:, :, 1].mean() for x in np.arange(68, 96, .5))
            self.assertLess(best, 5, i)
            self.assertLess(cv2.absdiff(done[i], WALL)[:, 230:].mean(), 2.5)

    def test_every_jump_is_hidden_and_another_scene_is_left(self):
        other = [speaker(90 + i, 4, cloth(9, 0, 90))[:, ::-1].copy() for i in range(10)]
        pictures = piece(70) + piece(90) + other + piece(75)
        done, report, _ = self.hide(pictures)
        self.assertEqual([cut["at"] for cut in report["hidden"]], [1.0])
        self.assertEqual(report["left"], [2.0, round(34 / 12, 3)])
        for i in range(16, len(pictures)):
            self.assertLess(cv2.absdiff(done[i], pictures[i]).mean(), 4, i)

    def test_a_given_time_may_be_a_little_off(self):
        pictures = piece(70) + piece(90) + piece(70)
        _, report, _ = self.hide(pictures, cuts="2.1")
        self.assertEqual([cut["at"] for cut in report["hidden"]], [2.0])

    def test_close_cuts_never_redraw_the_same_picture(self):
        for cuts, count, half in (([5, 7], 20, 6), ([1, 19], 20, 6), ([3, 9, 12], 13, 50), ([4, 6, 8], 30, 1)):
            reach = jc.spans(cuts, count, half)
            taken = [i for cut in cuts for i in range(cut - reach[cut], cut + reach[cut])]
            self.assertEqual(len(taken), len(set(taken)))
            self.assertTrue(0 <= min(taken) and max(taken) < count)
        pictures = piece(70, 3) + piece(85, 2) + piece(70, 9)
        done, report, _ = self.hide(pictures, cuts="0.25 0.4167", duration=1)
        self.assertEqual(len(report["hidden"]), 2)
        self.assertEqual(len(done), len(pictures))

    def test_shaking_flashes_and_steps_are_no_jumps(self):
        self.assertEqual(jc.jumps([3, 5, 4, 6, 3, 5, 4]), [])
        self.assertEqual(jc.jumps([1, 1, 1, 90, 90, 1, 1]), [])
        self.assertEqual(jc.jumps([0, 6, 0, 6, 0, 6, 0]), [])
        self.assertEqual(jc.jumps([0, 0, 0, .5, 0, 0]), [])
        self.assertEqual(jc.jumps([1, 1, 1, 9, 1, 1]), [4])

    def test_the_same_video_gives_the_same_pictures(self):
        pictures = piece(70) + piece(90)
        one, two = self.hide(pictures)[0], self.hide(pictures)[0]
        self.assertTrue(all(np.array_equal(a, b) for a, b in zip(one, two)))

    def test_working_files_stay_beside_the_result(self):
        # the system's temporary folder can be on another drive, where a finished video cannot be moved from
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "out")
            os.mkdir(out)
            path = film(tmp, piece(70) + piece(90))
            with mock.patch.object(jc.tempfile, "TemporaryDirectory", wraps=tempfile.TemporaryDirectory) as folder:
                jc.hide(path, {}, out)
            self.assertEqual([call.kwargs.get("dir") for call in folder.call_args_list], [out])
            self.assertEqual(sorted(os.listdir(out)), ["cuts.json", "video.mp4"])

    def test_what_cannot_be_done_is_refused(self):
        other = [cloth(7, 0, 90) for _ in range(8)]
        self.refused("input.unsuitable", piece(70, 20))
        self.refused("input.unsuitable", piece(70) + other)
        self.refused("input.unsuitable", piece(70) + other, cuts="1")
        self.refused("input.unsuitable", [np.full((HEIGHT, WIDTH, 3), 30, np.uint8)] * 6
                     + [np.full((HEIGHT, WIDTH, 3), 200, np.uint8)] * 6)
        for cuts in ("soon", "nan", "0", "-1", "9"):
            self.refused("input.invalid", piece(70) + piece(90), cuts=cuts)
        self.refused("input.invalid", piece(70) + piece(95, 1) + piece(70), cuts="1, 1.0833")
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "broken.mp4")
            with open(path, "wb") as stream:
                stream.write(b"not a video")
            self.assertEqual(ask(path, tmp)["error"]["data"]["code"], "input.unreadable")


if __name__ == "__main__":
    unittest.main()
