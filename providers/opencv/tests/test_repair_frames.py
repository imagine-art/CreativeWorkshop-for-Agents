"""Bad frames are put into shots whose every frame is known, so what comes back can be measured."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from fractions import Fraction

import av
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ADAPTER = os.path.join(os.path.dirname(HERE), "src", "adapter.py")
sys.path.insert(0, os.path.dirname(ADAPTER))
import repair  # noqa: E402
from bad_frames import Run, Search  # noqa: E402

WIDTH, HEIGHT, FPS = 320, 192, 24


def texture(seed, height, width, cell):
    rough = np.random.default_rng(seed).integers(30, 220, (height // cell + 2, width // cell + 2, 3), np.uint8)
    return cv2.resize(rough, (width, height), interpolation=cv2.INTER_CUBIC)


def shot(count=24, seed=1, pan=3, walk=-4):
    """A wall that pans one way behind a patterned disc that goes the other way."""
    wall, coat = texture(seed, HEIGHT, WIDTH + abs(pan) * count, 12), texture(seed + 50, HEIGHT, WIDTH, 7)
    frames = []
    for i in range(count):
        picture = wall[:, pan * i:pan * i + WIDTH].copy()
        x = 220 + walk * i
        disc = cv2.circle(np.zeros((HEIGHT, WIDTH), np.uint8), (x, 100), 34, 255, -1) > 0
        picture[disc] = np.roll(coat, x, 1)[disc]
        frames.append(picture)
    return frames


def save(path, frames, times=None, codec="libx264", form="yuv420p", rate=FPS, start=0, **colours):
    with av.open(path, "w") as file:
        stream = file.add_stream(codec, rate=rate)
        stream.width, stream.height, stream.pix_fmt = frames[0].shape[1], frames[0].shape[0], form
        base = Fraction(1, 1000) if times else Fraction(1, rate)
        stream.time_base = stream.codec_context.time_base = base
        if codec.startswith("libx26"):
            stream.options = {"crf": "10", "preset": "veryfast"}
        for name, value in colours.items():
            setattr(stream.codec_context, name, value)
        for i, picture in enumerate(frames):
            frame = av.VideoFrame.from_ndarray(picture, format="bgr24").reformat(format=form)
            frame.pts, frame.time_base = (times[i] if times else i) + start, base
            file.mux(stream.encode(frame))
        file.mux(stream.encode(None))
    return path


def load(path):
    with av.open(path) as file:
        frames = list(file.decode(video=0))
        return [f.to_ndarray(format="bgr24") for f in frames], [float(f.time) for f in frames], frames[0]


def ffmpeg(*args):
    subprocess.run([repair.ffmpeg(), "-v", "error", "-y", *args], check=True, stdin=subprocess.DEVNULL)


def sound(path):
    """The compressed sound packets, exactly as they are in the file."""
    with av.open(path) as file:
        return [bytes(p) for p in file.demux(audio=0) if p.size]


def miss(a, b, edge=12):
    inner = np.s_[edge:-edge, edge:-edge]
    return float(np.abs(a[inner].astype(int) - b[inner]).mean())


def noise(picture, seed=9):
    bad = picture.copy()
    bad[50:130, 60:200] = np.random.default_rng(seed).integers(0, 255, (80, 140, 3), np.uint8)
    return bad


class RepairFrames(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = folder.name

    def path(self, name):
        return os.path.join(self.dir, name)

    def run_on(self, path, **settings):
        out = tempfile.mkdtemp(dir=self.dir)
        result = repair.repair(path, settings, out)
        self.assertEqual(sorted(os.listdir(out)), sorted(os.path.basename(p["path"]) for p in result.values()))
        with open(result["report"]["path"], encoding="utf-8") as file:
            return result["video"]["path"], json.load(file)

    def runs(self, report, part="repaired"):
        return [(r["first_frame"], r["last_frame"], r["kind"]) for r in report[part]]

    def test_every_kind_of_bad_frame_is_found_and_redrawn(self):
        truth = shot(40)
        bad = [f.copy() for f in truth]
        bad[6] = noise(truth[6])                                             # a broken area
        bad[14] = texture(77, HEIGHT, WIDTH, 9)                              # a picture from somewhere else
        blocks = cv2.resize(truth[22], (WIDTH // 24, HEIGHT // 24), interpolation=cv2.INTER_AREA)
        bad[22] = bad[23] = cv2.resize(blocks, (WIDTH, HEIGHT), interpolation=cv2.INTER_NEAREST)
        bad[32] = truth[31]                                                  # a stutter
        out, report = self.run_on(save(self.path("in.mp4"), bad))
        self.assertEqual(self.runs(report), [(6, 6, "glitch"), (14, 14, "glitch"), (22, 23, "glitch"), (32, 32, "repeat")])
        self.assertEqual((report["frames"], report["redrawn_frames"], report["left_alone"]), (40, 5, []))
        result, truth = load(out)[0], load(save(self.path("truth.mp4"), truth))[0]      # both lose colour detail alike
        self.assertEqual(len(result), 40)
        for i, before, after in ((6, 5, 7), (14, 13, 15), (22, 21, 24), (23, 21, 24), (32, 31, 33)):
            part = (i - before) / (after - before)
            blend = np.rint(truth[before] * (1 - part) + truth[after] * part)
            self.assertLess(miss(result[i], truth[i]), 0.35 * miss(blend, truth[i]), f"frame {i}")

    def test_a_bad_frame_is_never_used_to_redraw_the_next_one(self):
        bad = shot(20)
        spot = np.s_[HEIGHT // 3:HEIGHT // 3 + HEIGHT // 5, WIDTH // 3:WIDTH // 3 + WIDTH // 5]
        bad[10][spot] = np.random.default_rng(3).integers(0, 255, bad[10][spot].shape)      # too small for a glitch of two
        bad[11] = texture(77, HEIGHT, WIDTH, 9)
        _, report = self.run_on(save(self.path("in.mp4"), bad))
        self.assertNotIn((11, 11, "glitch"), self.runs(report))
        self.assertEqual(self.runs(report, "left_alone"), [(11, 11, "glitch")])

    def test_good_frames_reach_the_encoder_as_they_were_decoded(self):
        for form, codec in (("yuv420p", "libx264"), ("yuv422p10le", "ffv1"), ("gbrp", "utvideo")):
            with self.subTest(form):
                path = save(self.path(form + (".avi" if form == "gbrp" else ".mkv")), shot(8), codec=codec, form=form)
                source = repair.Source(path)
                before = [repair.planes(f) for f in source]
                after = [repair.planes(f) for f in repair.mended(source, [Run(4, 4, "listed")])]
                self.assertEqual(len(after), 8)
                for i, (one, two) in enumerate(zip(before, after)):
                    same = all(np.array_equal(a, b) for a, b in zip(one, two))
                    self.assertEqual(same, i != 4, f"frame {i}")

    def test_clean_shots_come_back_byte_for_byte(self):
        still = [texture(3, HEIGHT, WIDTH, 12)] * 20
        ball = [f.copy() for f in still]
        for i, picture in enumerate(ball):
            cv2.circle(picture, (-20 + 60 * i, 90), 18, (20, 240, 250), -1)       # crosses in six frames
        cut = shot(10, 1) + shot(10, 8)
        held = shot(10) + [shot(10)[-1]] * 10
        uneven = [shot(60)[i] for i in (0, 1, 2, 4, 9, 10, 11, 17, 18, 19, 20, 27, 28, 30)]
        for name, frames in dict(still=still, ball=ball, cut=cut, held=held, uneven=uneven, moving=shot(20)).items():
            with self.subTest(name):
                path = save(self.path(name + ".mp4"), frames)
                out, report = self.run_on(path)
                self.assertEqual(self.runs(report), [])
                with open(path, "rb") as one, open(out, "rb") as two:
                    self.assertEqual(one.read(), two.read())

    def test_a_film_made_on_twos_is_not_smoothed(self):
        frames = shot(16)
        _, report = self.run_on(save(self.path("twos.mp4"), [frames[i // 2] for i in range(32)]))
        self.assertEqual(report["repaired"], [])
        self.assertIn("fewer pictures a second", report["left_alone"][0]["reason"])

    def test_a_long_freeze_is_reported_and_left(self):
        frames = shot(30)
        frames[10:16] = [frames[9]] * 6
        path = save(self.path("freeze.mp4"), frames)
        _, report = self.run_on(path)
        self.assertEqual((report["repaired"], self.runs(report, "left_alone")), ([], [(10, 15, "repeat")]))
        _, report = self.run_on(path, max_gap=6)
        self.assertEqual(self.runs(report), [(10, 15, "repeat")])

    def test_a_strobe_is_left(self):
        frames = shot(30)
        for i in range(3, 28, 3):
            frames[i] = np.full_like(frames[i], 255)
        _, report = self.run_on(save(self.path("strobe.mp4"), frames), find="glitches")
        self.assertEqual(report["repaired"], [])
        self.assertIn("flashing", report["left_alone"][0]["reason"])

    def test_find_looks_only_for_what_was_asked(self):
        frames = shot(30)
        frames[8], frames[20] = noise(frames[8]), frames[19]
        path = save(self.path("two.mp4"), frames)
        self.assertEqual(self.runs(self.run_on(path, find="glitches")[1]), [(8, 8, "glitch")])
        self.assertEqual(self.runs(self.run_on(path, find="repeats")[1]), [(20, 20, "repeat")])

    def test_frame_times_and_sound_do_not_change(self):
        times = np.cumsum([0] + [33, 34, 50, 33, 67, 33, 40, 33, 33, 50] * 3)[:30].tolist()
        frames = shot(30)
        frames[12] = noise(frames[12])
        silent = save(self.path("silent.mkv"), frames, times=times)
        for name, start in (("even", "0"), ("late", "0.25")):
            with self.subTest(name):
                path = self.path(name + ".mp4")
                ffmpeg("-itsoffset", start, "-i", silent, "-f", "lavfi", "-i", "sine=frequency=500:duration=1.6",
                       "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", path)
                out, report = self.run_on(path)
                self.assertEqual(self.runs(report), [(12, 12, "glitch")])
                np.testing.assert_allclose(load(out)[1], load(path)[1], atol=0.002)
                self.assertEqual(sound(out), sound(path))
                with av.open(path) as one, av.open(out) as two:
                    starts = [f.streams.audio[0].start_time * f.streams.audio[0].time_base for f in (one, two)]
                    self.assertAlmostEqual(float(starts[0]), float(starts[1]), delta=0.002)

    def test_sound_that_an_mp4_cannot_hold_is_converted(self):
        frames = shot(12)
        frames[5] = noise(frames[5])
        silent, path = save(self.path("s.mkv"), frames), self.path("pcm.mkv")
        ffmpeg("-i", silent, "-f", "lavfi", "-i", "sine=duration=0.5", "-map", "0:v", "-map", "1:a", "-c:v", "copy",
               "-c:a", "wmav2", path)
        out, _ = self.run_on(path)
        with av.open(out) as file:
            self.assertGreater(float(file.streams.audio[0].duration * file.streams.audio[0].time_base), 0.4)

    def test_a_phone_video_stays_turned_the_same_way(self):
        frames = shot(12)
        frames[5] = noise(frames[5])
        flat = save(self.path("flat.mp4"), frames)
        for turn in ("90", "180", "270"):
            with self.subTest(turn):
                path = self.path(turn + ".mp4")
                ffmpeg("-display_rotation", turn, "-i", flat, "-c", "copy", path)
                out, _ = self.run_on(path)
                self.assertNotEqual(load(path)[2].rotation, 0)
                self.assertEqual(load(out)[2].rotation, load(path)[2].rotation)

    def test_deep_colour_and_its_tags_are_kept(self):
        frames = shot(12)
        frames[5] = noise(frames[5])
        path = save(self.path("hdr.mkv"), frames, codec="ffv1", form="yuv420p10le",
                    color_primaries=9, color_trc=16, colorspace=9, color_range=1)
        out, report = self.run_on(path)
        self.assertEqual(report["redrawn_frames"], 1)
        with av.open(out) as file:
            context = file.streams.video[0].codec_context
            self.assertEqual((context.pix_fmt, context.color_primaries, context.color_trc, context.colorspace),
                             ("yuv420p10le", 9, 16, 9))
        before, after = load(path)[0], load(out)[0]
        self.assertLess(miss(before[2], after[2]), 2)

    def test_listed_frames_by_number_and_time(self):
        times = [i / 10 for i in range(50)]
        self.assertEqual(repair.listed("f3, f5-f7", times), [3, 5, 6, 7])
        self.assertEqual(repair.listed("0.3 1.05 - 1.2", times), [3, 10, 11, 12])
        for text in ("", "f3-1.2", "f2.5", "soon", "9.9", "f50", "2-1"):
            with self.subTest(text), self.assertRaises(ValueError):
                repair.listed(text, times)
        path = save(self.path("list.mp4"), shot(20))
        _, report = self.run_on(path, find="listed", times="f4, 0.5")
        self.assertEqual(self.runs(report), [(4, 4, "listed"), (12, 12, "listed")])

    def test_listed_frames_that_cannot_be_drawn_are_refused(self):
        path = save(self.path("cut.mp4"), shot(10, 1) + shot(10, 8))
        for times, reason in (("f9", "cut"), ("f0", "start or end"), ("f19", "start or end"), ("f3-f7", "max_gap")):
            with self.subTest(times), self.assertRaisesRegex(repair.Unsuitable, reason):
                self.run_on(path, find="listed", times=times)
        with self.assertRaisesRegex(ValueError, "only used"):
            self.run_on(path, times="f3")

    def test_damage_reported_by_the_decoder_counts(self):
        search = Search("glitches", 3, 0.5)
        for i, picture in enumerate(shot(12)):
            search.add(picture, damaged=i in (4, 5))
        repaired, left = search.done()
        self.assertEqual([(r.first, r.last, r.kind) for r in repaired], [(4, 5, "damaged")])
        self.assertEqual(left, [])

    def test_the_same_video_gives_the_same_file(self):
        frames = shot(16)
        frames[7] = noise(frames[7])
        path = save(self.path("same.mp4"), frames)
        results = [open(self.run_on(path)[0], "rb") for _ in range(2)]
        for file in results:
            self.addCleanup(file.close)
        first = results[0].read()
        self.assertEqual(first, results[1].read())
        self.assertIn(b" mbtree=0 ", first)      # with it on, files differ too rarely for two runs to show it

    def test_a_title_in_an_old_alphabet_does_not_stop_a_video(self):
        frames = shot(16)
        frames[7] = noise(frames[7])
        plain, titled = save(self.path("plain.mp4"), frames), self.path("titled.mp4")
        ffmpeg("-i", plain, "-c", "copy", "-metadata", "title=Cafe holiday", titled)
        with open(titled, "rb") as file:
            data = file.read()
        self.assertIn(b"Cafe holiday", data)
        with open(titled, "wb") as file:
            file.write(data.replace(b"Cafe holiday", b"Caf\xe9 holiday"))
        out, report = self.run_on(titled)
        self.assertEqual(self.runs(report), [(7, 7, "glitch")])
        with open(out, "rb") as file:
            self.assertIn(b"Caf\xe9 holiday", file.read())               # and the title is still there

    def ask(self, path, **settings):
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "video.restore.repair-frames@1", "inputs": {"video": {"path": path}},
            "settings": settings, "output_dir": tempfile.mkdtemp(dir=self.dir)}}
        done = subprocess.run([sys.executable, "-I", ADAPTER], input=json.dumps(request) + "\n", capture_output=True,
                              text=True, check=True)
        return json.loads(done.stdout)

    def test_files_that_cannot_be_used_say_why(self):
        whole = save(self.path("whole.mp4"), shot(20))
        with open(whole, "rb") as file:
            data = file.read()
        with open(self.path("half.mp4"), "wb") as file:
            file.write(data[:len(data) // 2])
        with open(self.path("text.mp4"), "w") as file:
            file.write("not a video")
        ffmpeg("-f", "lavfi", "-i", "sine=duration=0.3", self.path("sound.m4a"))
        for name in ("half.mp4", "text.mp4", "sound.m4a"):
            with self.subTest(name):
                self.assertEqual(self.ask(self.path(name))["error"]["data"]["code"], "input.unreadable")
        self.assertEqual(self.ask(whole, find="listed", times="soon")["error"]["data"]["code"], "input.invalid")
        self.assertEqual(self.ask(whole, find="listed", times="f0")["error"]["data"]["code"], "input.unsuitable")
        self.assertEqual(self.ask(whole)["result"]["outputs"]["video"]["props"]["redrawn_frames"], 0)


if __name__ == "__main__":
    unittest.main()
