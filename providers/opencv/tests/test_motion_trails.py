"""Unit tests for video.effects.motion-trails."""
import json
import os
import subprocess
import sys
import tempfile
import unittest

import cv2
import imageio_ffmpeg
import numpy as np

ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")


class MotionTrailsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.vid_path = os.path.join(self.tmp.name, "moving.mp4")
        writer = cv2.VideoWriter(self.vid_path, cv2.VideoWriter_fourcc(*"mp4v"), 12.0, (160, 120))
        for i in range(10):
            frame = np.zeros((120, 160, 3), dtype=np.uint8)
            cv2.circle(frame, (20 + i * 12, 60), 12, (255, 220, 180), -1)
            writer.write(frame)
        writer.release()

    def tearDown(self):
        self.tmp.cleanup()

    def _invoke(self, settings):
        req = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "invoke",
            "params": {
                "capability": "video.effects.motion-trails@1",
                "inputs": {"video": {"path": self.vid_path, "format": "mp4"}},
                "settings": settings,
                "output_dir": self.tmp.name,
            },
        }
        proc = subprocess.run(
            [sys.executable, "-I", ADAPTER],
            input=json.dumps(req) + "\n",
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        return json.loads(proc.stdout.splitlines()[0])

    def test_echo_and_lighten_leave_trails_behind_moving_dot(self):
        for mode in ("echo", "lighten", "rgb-split"):
            resp = self._invoke({"mode": mode, "decay": 0.8, "stride": 2, "strength": 1.0})
            out = resp["result"]["outputs"]["video"]
            self.assertEqual(out["props"]["frames"], 10)
            self.assertEqual(out["props"]["mode"], mode)
            self.assertTrue(os.path.isfile(out["path"]))

            cap = cv2.VideoCapture(out["path"])
            last = None
            while True:
                ok, fr = cap.read()
                if not ok:
                    break
                last = fr
            cap.release()
            self.assertIsNotNone(last)
            # Trailing area behind the final dot position should contain non-zero trail pixels
            self.assertGreater(int(last[55:65, 60:110].max()), 15)

    def _frames(self, path):
        cap = cv2.VideoCapture(path)
        frames = []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
        cap.release()
        return frames

    def test_short_audio_does_not_cut_the_video(self):
        with_audio = os.path.join(self.tmp.name, "short_audio.mp4")
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-y", "-i", self.vid_path,
                        "-f", "lavfi", "-i", "sine=duration=0.3", "-c:v", "copy", "-c:a", "aac", with_audio], check=True)
        self.vid_path = with_audio
        out = self._invoke({})["result"]["outputs"]["video"]
        self.assertEqual(len(self._frames(out["path"])), 10)

    def test_trails_and_stride_set_how_far_back_echoes_reach(self):
        def lit(settings):
            out = self._invoke({"mode": "lighten", "decay": 0.95, "strength": 1.0, **settings})
            row = self._frames(out["result"]["outputs"]["video"]["path"])[-1][60].max(axis=1)
            return int((row > 60).sum())
        short, more, wider = lit({"trails": 2, "stride": 1}), lit({"trails": 6, "stride": 1}), lit({"trails": 2, "stride": 3})
        self.assertGreater(more, short + 20)
        self.assertGreater(wider, short + 10)


if __name__ == "__main__":
    unittest.main()
