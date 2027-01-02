"""Tests for video.subtitle.place."""
import json
import os
import sys
import subprocess
import tempfile
import unittest

import av
import cv2
import imageio_ffmpeg
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
import place_subtitle as placer  # noqa: E402

FACE = os.path.join(HERE, "..", "..", "..", "conformance", "fixtures", "video", "face.mp4")
MODEL = os.path.join(os.environ.get("CW_FILES_DIR") or os.path.join(sys.prefix, "files"), "yunet.onnx")


def face_frame():
    video = cv2.VideoCapture(FACE)
    ok, frame = video.read()
    video.release()
    if not ok:
        raise AssertionError("face fixture did not open")
    return frame


def write_clip(path, frames, fps=10):
    height, width = frames[0].shape[:2]
    container = av.open(path, "w")
    stream = container.add_stream("libx264", rate=fps)
    stream.width = width
    stream.height = height
    stream.pix_fmt = "yuv444p"
    stream.options = {"crf": "0", "preset": "ultrafast"}
    for index, frame in enumerate(frames):
        picture = av.VideoFrame.from_ndarray(frame, format="bgr24")
        picture.pts = index
        for packet in stream.encode(picture):
            container.mux(packet)
    for packet in stream.encode():
        container.mux(packet)
    container.close()


def write_srt(path, lines):
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(lines)


def overlap(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    if x2 <= x1 or y2 <= y1:
        return 0.0
    return (x2 - x1) * (y2 - y1)


def detect_face(frame):
    finder = cv2.FaceDetectorYN.create(MODEL, "", (frame.shape[1], frame.shape[0]), 0.6, 0.3, 200)
    _ok, faces = finder.detect(frame)
    if faces is None or len(faces) == 0:
        raise AssertionError("no face found")
    x, y, w, h = [float(v) for v in faces[0][:4]]
    return (x, y, x + w, y + h)


def bottom_box(width, height, text="Hello there"):
    box_w, box_h, _font = placer.caption_size(text, width, height)
    margin = 0.04 * height
    y = height - margin - box_h
    x = (width - box_w) / 2
    return (x, y, x + box_w, y + box_h)


class PlaceSubtitle(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()

    def place(self, video, subtitle, **settings):
        out = os.path.join(self.dir, "out")
        os.makedirs(out, exist_ok=True)
        placed, report = placer.apply(video, subtitle, settings, out)
        with open(report, encoding="utf-8") as handle:
            data = json.load(handle)
        return placed, data

    def canvas_with_face(self, width=320, height=240, frames=12):
        source = face_frame()
        box = detect_face(source)
        x1, y1, x2, y2 = [int(v) for v in box]
        pad = 8
        crop = source[max(0, y1 - pad):y2 + pad, max(0, x1 - pad):x2 + pad]
        crop = cv2.resize(crop, (90, 110))
        canvas = np.zeros((height, width, 3), np.uint8)
        canvas[:] = (30, 30, 30)
        top = height - 118
        left = (width - 90) // 2
        canvas[top:top + 110, left:left + 90] = crop
        path = os.path.join(self.dir, "face-bottom.mp4")
        write_clip(path, [canvas] * frames)
        return path, canvas

    def test_caption_leaves_a_known_face(self):
        video, canvas = self.canvas_with_face()
        face = detect_face(canvas)
        self.assertGreater(overlap(bottom_box(320, 240), face), 0)
        srt = os.path.join(self.dir, "line.srt")
        write_srt(srt, "1\n00:00:00,000 --> 00:00:01,000\nHello there\n")
        _placed, data = self.place(video, srt, avoid="faces", prefer="bottom")
        box = data["captions"][0]["box"]
        self.assertEqual(overlap(box, face), 0)
        self.assertFalse(data["captions"][0]["flagged"])

    def test_caption_leaves_known_text(self):
        canvas = np.zeros((240, 320, 3), np.uint8)
        cv2.rectangle(canvas, (24, 198), (296, 228), (255, 255, 255), -1)
        cv2.putText(canvas, "SALE TODAY", (40, 220), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
        video = os.path.join(self.dir, "title.mp4")
        write_clip(video, [canvas] * 10)
        text = (24, 198, 296, 228)
        self.assertGreater(overlap(bottom_box(320, 240), text), 0)
        srt = os.path.join(self.dir, "line.srt")
        write_srt(srt, "1\n00:00:00,000 --> 00:00:00,800\nHello there\n")
        _placed, data = self.place(video, srt, avoid="text", prefer="bottom")
        self.assertEqual(overlap(data["captions"][0]["box"], text), 0)

    def test_one_caption_keeps_one_place(self):
        video, _canvas = self.canvas_with_face(frames=16)
        srt = os.path.join(self.dir, "line.srt")
        write_srt(srt, "1\n00:00:00,000 --> 00:00:01,400\nStay here\n")
        placed, data = self.place(video, srt, avoid="faces")
        self.assertEqual(len(data["captions"]), 1)
        with open(placed, encoding="utf-8") as handle:
            text = handle.read()
        self.assertEqual(text.count("\\pos("), 1)

    def test_stay_keeps_the_next_caption_near(self):
        canvas = np.full((240, 320, 3), 40, np.uint8)
        video = os.path.join(self.dir, "plain.mp4")
        write_clip(video, [canvas] * 20)
        srt = os.path.join(self.dir, "two.srt")
        write_srt(srt, "1\n00:00:00,000 --> 00:00:00,800\nFirst line\n\n2\n00:00:00,900 --> 00:00:01,800\nSecond line\n")
        _placed, data = self.place(video, srt, avoid="busy", prefer="bottom", stay=1)
        first, second = data["captions"]
        self.assertEqual(first["box"][1], second["box"][1])

    def test_no_free_place_is_flagged(self):
        source = face_frame()
        box = detect_face(source)
        x1, y1, x2, y2 = [int(v) for v in box]
        crop = source[max(0, y1 - 6):y2 + 6, max(0, x1 - 6):x2 + 6]
        filled = cv2.resize(crop, (320, 240))
        video = os.path.join(self.dir, "filled.mp4")
        write_clip(video, [filled] * 8)
        srt = os.path.join(self.dir, "line.srt")
        write_srt(srt, "1\n00:00:00,000 --> 00:00:00,600\nHello there\n")
        _placed, data = self.place(video, srt, avoid="faces", prefer="auto")
        self.assertTrue(data["flagged"])
        self.assertTrue(data["captions"][0]["flagged"])
        self.assertEqual(len(data["captions"][0]["box"]), 4)

    def test_dark_lettering_counts_and_a_bright_sky_does_not(self):
        sky = np.full((240, 320, 3), 120, np.uint8)
        sky[:90] = 235
        self.assertEqual(placer.text_boxes(sky), [])
        cv2.putText(sky, "OPEN TODAY", (60, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)
        boxes = placer.text_boxes(sky)
        left, right = min(box[0] for box in boxes), max(box[2] for box in boxes)
        self.assertLess(left, 70)
        self.assertGreater(right, 215)
        self.assertTrue(all(box[1] > 150 and box[3] < 215 for box in boxes))

    def test_a_face_is_worse_to_cover_than_a_busy_area(self):
        spot = (0.0, 0.0, 100.0, 20.0)
        face = placer.cover_share(spot, [[("faces", spot)]], weighted=True)
        busy = placer.cover_share(spot, [[("busy", spot)]], weighted=True)
        self.assertGreater(face, busy)
        self.assertEqual(placer.cover_share(spot, [[("faces", spot), ("busy", spot)]]), 1.0)

    def test_a_long_line_is_broken_to_fit(self):
        words = "this line is far too long to sit on one row of a small picture"
        shown = placer.wrap(words, 320, 240)
        self.assertEqual(shown.replace("\n", " "), words)
        font = placer.font_size(240)
        self.assertTrue(all(len(line) * font * 0.55 <= 320 * 0.9 for line in shown.split("\n")))

    def test_the_plate_is_drawn_and_plain_has_none(self):
        canvas = np.full((240, 320, 3), 200, np.uint8)
        video = os.path.join(self.dir, "grey.mp4")
        write_clip(video, [canvas] * 10)
        srt = os.path.join(self.dir, "line.srt")
        write_srt(srt, "1\n00:00:00,000 --> 00:00:01,000\nHello there\n")
        dark = {}
        for style in ("boxed", "plain"):
            placed, _data = self.place(video, srt, style=style)
            out = os.path.join(self.dir, style + ".png")
            subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-v", "error", "-i", video,
                            "-vf", "ass=" + os.path.basename(placed), "-frames:v", "1", out],
                           check=True, cwd=os.path.dirname(placed))
            dark[style] = int(np.count_nonzero(cv2.imread(out).max(axis=2) < 130))
        self.assertGreater(dark["plain"], 0)
        self.assertGreater(dark["boxed"], dark["plain"] * 1.5)

    def test_short_and_odd_clips(self):
        canvas = np.full((121, 161, 3), 50, np.uint8)
        for count in (1, 2):
            video = os.path.join(self.dir, f"short-{count}.mp4")
            write_clip(video, [canvas] * count, fps=5)
            srt = os.path.join(self.dir, f"short-{count}.srt")
            write_srt(srt, "1\n00:00:00,000 --> 00:00:00,400\nHi\n")
            _placed, data = self.place(video, srt, avoid="busy")
            self.assertEqual((data["width"], data["height"]), (161, 121))

    def test_unicode_path(self):
        folder = os.path.join(self.dir, "字幕")
        os.makedirs(folder)
        canvas = np.full((120, 160, 3), 60, np.uint8)
        video = os.path.join(folder, "clip.mp4")
        write_clip(video, [canvas] * 6)
        srt = os.path.join(folder, "字幕.srt")
        write_srt(srt, "1\n00:00:00,000 --> 00:00:00,500\nHello\n")
        placed, data = self.place(video, srt)
        self.assertTrue(os.path.isfile(placed))
        self.assertEqual(len(data["captions"]), 1)

    def test_variable_frame_rate_uses_the_caption_time(self):
        early = np.full((120, 160, 3), 20, np.uint8)
        late = early.copy()
        cv2.putText(late, "TITLE", (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        path = os.path.join(self.dir, "vfr.mp4")
        container = av.open(path, "w")
        stream = container.add_stream("libx264", rate=10)
        stream.width, stream.height, stream.pix_fmt = 160, 120, "yuv444p"
        stream.options = {"crf": "0", "preset": "ultrafast"}
        stamps = [0, 1, 2, 8, 9, 10]
        for stamp, frame in zip(stamps, [early, early, early, late, late, late]):
            picture = av.VideoFrame.from_ndarray(frame, format="bgr24")
            picture.pts = stamp
            for packet in stream.encode(picture):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
        container.close()
        srt = os.path.join(self.dir, "late.srt")
        write_srt(srt, "1\n00:00:00,700 --> 00:00:01,100\nHello there\n")
        _placed, data = self.place(path, srt, avoid="text", prefer="bottom")
        text = (20, 70, 140, 110)
        self.assertEqual(overlap(data["captions"][0]["box"], text), 0)

    def test_refusals(self):
        canvas = np.full((80, 80, 3), 10, np.uint8)
        video = os.path.join(self.dir, "tiny.mp4")
        write_clip(video, [canvas] * 4)
        srt = os.path.join(self.dir, "line.srt")
        write_srt(srt, "1\n00:00:00,000 --> 00:00:00,300\nHi\n")
        with self.assertRaises(placer.Unsuitable):
            placer.apply(video, srt, {"avoid": "people"}, self.dir)
        with self.assertRaises(placer.Unsuitable):
            placer.apply(video, None, {}, self.dir)
        empty = os.path.join(self.dir, "empty.srt")
        write_srt(empty, "not a caption\n")
        with self.assertRaises(placer.Unsuitable):
            placer.apply(video, empty, {}, self.dir)
        with self.assertRaises(placer.Unsuitable):
            placer.apply(video, srt, {"margin": 40}, self.dir)

    def test_bottom_place_would_fail_the_face_check(self):
        video, canvas = self.canvas_with_face()
        face = detect_face(canvas)
        forced = bottom_box(320, 240)
        self.assertGreater(overlap(forced, face), 0)
        srt = os.path.join(self.dir, "line.srt")
        write_srt(srt, "1\n00:00:00,000 --> 00:00:01,000\nHello there\n")
        _placed, data = self.place(video, srt, avoid="faces", prefer="bottom")
        self.assertNotEqual(data["captions"][0]["box"], [round(v, 1) for v in forced])


if __name__ == "__main__":
    unittest.main()
