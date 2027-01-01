"""Animatics: the timing on its own, then finished films checked frame by frame."""
import array
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile
from fractions import Fraction

import imageio_ffmpeg

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import animatic  # noqa: E402

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()


class AnimaticPlanTests(unittest.TestCase):
    def plan(self, *shots, fps="24", **settings):
        return animatic.plan(list(shots), animatic.RATES[fps], **settings)

    def refused(self, code, words, *shots, **settings):
        with self.assertRaises(animatic.Stop) as caught:
            self.plan(*shots, **settings)
        self.assertEqual(caught.exception.code, code)
        self.assertIn(words, str(caught.exception))
        self.assertTrue(caught.exception.fix)

    def test_many_short_shots_do_not_drift_from_the_plan(self):
        for fps, rate in animatic.RATES.items():
            planned = self.plan(*[{"seconds": .37}] * 200, fps=fps)
            self.assertEqual(planned[-1]["end"], round(74 * rate))
            for number, shot in enumerate(planned):
                self.assertEqual(shot["start"], round(Fraction(37, 100) * number * rate))
                self.assertEqual(shot["end"], planned[number + 1]["start"] if number < 199 else planned[-1]["end"])

    def test_frames_are_kept_as_written(self):
        planned = self.plan({"frames": 1}, {"frames": 17}, {"frames": 100}, fps="29.97")
        self.assertEqual([(shot["start"], shot["end"]) for shot in planned], [(0, 1), (1, 18), (18, 118)])

    def test_exact_frames_after_half_frame_boundaries(self):
        for fps, rate in animatic.RATES.items():
            for seconds in (.0625, .1875):
                with self.subTest(fps=fps, seconds=seconds):
                    planned = self.plan({"seconds": seconds}, {"frames": 1}, {"frames": 3},
                                        {"seconds": seconds}, fps=fps)
                    first = round(Fraction(str(seconds)) * rate)
                    total = round(2 * Fraction(str(seconds)) * rate) + 4
                    self.assertEqual([(shot["start"], shot["end"]) for shot in planned],
                                     [(0, first), (first, first + 1), (first + 1, first + 4), (first + 4, total)])

    def test_a_wrong_shot_is_refused_by_its_name(self):
        for words, shot in (
                ("shot 7B: seconds", {"id": "7B", "seconds": -2}), ("shot 7B: seconds", {"id": "7B", "seconds": True}),
                ("shot 7B: it needs its length", {"id": "7B"}),
                ("shot 7B: it needs its length", {"id": "7B", "seconds": 1, "frames": 24}),
                ("shot 7B: frames", {"id": "7B", "frames": 2.5}), ("shorter than one frame", {"id": "7B", "seconds": .001}),
                ("no move 'spin'", {"seconds": 1, "move": "spin"}), ("amount", {"seconds": 1, "move": "push-in", "amount": 9}),
                ("past the edge", {"seconds": 1, "from": [.1, .5, 2]}), ("closeness", {"seconds": 1, "to": [.5, .5, 9]}),
                ("three numbers", {"seconds": 1, "to": [.5, "x", 1]}), ("and also", {"seconds": 1, "move": "hold", "to": [.5, .5, 1]}),
                ("dialogue_at", {"seconds": 1, "dialogue": "a", "dialogue_at": -1}),
                ("after the shot has ended", {"seconds": 1, "dialogue": "a", "dialogue_at": 1}),
                ("dialogue has to be text", {"seconds": 1, "dialogue": 5}),
                ("no transition 'wipe'", {"seconds": 1, "transition": "wipe"}),
                ("nothing to dissolve from", {"seconds": 1, "transition": "dissolve"}),
                ("longer than the shot", {"seconds": 1, "transition": "black", "transition_seconds": 2}),
                ("not an object", "a shot")):
            with self.subTest(words=words):
                self.refused("shots.invalid", words, shot)
        self.refused("shots.invalid", "two shots", {"id": "1", "seconds": 1}, {"id": 1, "seconds": 1})
        self.refused("shots.too_long", "shot 2", {"seconds": 899}, {"seconds": 2})

    def test_the_camera_starts_and_ends_where_asked(self):
        shot = self.plan({"frames": 25, "from": [.25, .3, 2], "to": [.7, .6, 3]})[0]
        self.assertEqual(animatic.camera_at(shot, 0), (.25, .3, 2))
        for found, asked in zip(animatic.camera_at(shot, 24), (.7, .6, 3)):
            self.assertAlmostEqual(found, asked)
        for found, asked in zip(animatic.camera_at(shot, 12), (.475, .45, 2.5)):
            self.assertAlmostEqual(found, asked)
        even = self.plan({"frames": 5, "to": [.5, .5, 2], "ease": "even"})[0]
        self.assertEqual([animatic.camera_at(even, n)[2] for n in range(5)], [1, 1.25, 1.5, 1.75, 2])

    def test_no_named_move_looks_past_the_picture(self):
        for move in animatic.MOVES:
            for amount in (.01, .2, 1, 3):
                shot = self.plan({"frames": 9, "move": move, "amount": amount})[0]
                for frame in range(9):
                    across, down, close = animatic.camera_at(shot, frame)
                    for value in (across, down):
                        self.assertGreaterEqual(value - .5 / close, -1e-9)
                        self.assertLessEqual(value + .5 / close, 1 + 1e-9)

    def test_dialogue_that_does_not_fit_names_the_shot(self):
        long = {"id": "4", "seconds": 1, "dialogue": "one two three four five six seven eight"}
        planned = self.plan({"seconds": 1}, long, {"seconds": 5})
        with self.assertRaisesRegex(animatic.Stop, r"shot 4 needs about 3\.0 s and has 1\.0 s"):
            animatic.check_dialogue(planned, animatic.RATES["24"])
        self.assertEqual(animatic.check_dialogue(planned, animatic.RATES["24"], allow_long=True), {"4": 24 + 72})
        # it makes room for the next line, and never runs past the film
        planned = self.plan(long, {"id": "5", "seconds": 1, "dialogue": "no", "dialogue_at": .5})
        self.assertEqual(animatic.check_dialogue(planned, animatic.RATES["24"], allow_long=True), {"4": 36, "5": 48})
        planned = self.plan(long, {"seconds": .5})
        self.assertEqual(animatic.check_dialogue(planned, animatic.RATES["24"], allow_long=True), {"4": 36})

    def test_speech_is_counted_by_word_or_by_letter(self):
        self.assertAlmostEqual(animatic.speech_seconds("We leave at dawn - all of us.", 120), 3.5)
        self.assertAlmostEqual(animatic.speech_seconds("我们黎明出发", 120), 1.5)
        self.assertEqual(animatic.speech_seconds("...", 120), 0)

    def test_subtitles_and_timecode(self):
        rate = animatic.RATES["25"]
        planned = self.plan({"seconds": 2}, {"seconds": 3, "speaker": "Mara", "dialogue": "Go -->\n now", "dialogue_at": .4}, fps="25")
        text = animatic.subtitles(planned, animatic.check_dialogue(planned, rate), rate)
        self.assertEqual(text, "1\n00:00:02,400 --> 00:00:05,000\nMara: Go -> now\n")
        self.assertEqual(animatic.timecode(25 * 3661 + 7, rate), "01:01:01:07")
        self.assertEqual(animatic.timecode(30 * 60, animatic.RATES["29.97"]), "00:01:00:00")

    def test_sizes_are_even(self):
        self.assertEqual(animatic.frame_size("16:9", 720), (1280, 720))
        self.assertEqual(animatic.frame_size("9:16", 720), (720, 1280))
        for aspect in animatic.ASPECTS:
            for side in (180, 333, 1080):
                self.assertFalse(any(length % 2 for length in animatic.frame_size(aspect, side)))


class AnimaticFilmTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.addClassCleanup(shutil.rmtree, cls.tmp, ignore_errors=True)
        for name, colour in (("red.png", "red"), ("blue.png", "blue"), ("white.png", "white")):
            cls.make(name, f"color={colour}:s=320x180", "-frames:v", "1")
        # white to the right of the middle, so that the place of the edge shows where the camera is
        cls.make("edge.png", "color=black:s=1280x720", "-vf", "drawbox=x=640:w=640:h=720:color=white:t=fill", "-frames:v", "1")
        cls.make("glass.png", "color=red@0.4:s=320x180,format=rgba", "-frames:v", "1")
        cls.make("line.wav", "sine=440:d=0.5:r=48000")
        cls.make("song.wav", "sine=220:d=9:r=48000")
        cls.archive = os.path.join(cls.tmp, "board.zip")
        with zipfile.ZipFile(cls.archive, "w") as zf:
            for name in ("red.png", "blue.png", "white.png", "edge.png", "glass.png", "line.wav"):
                zf.write(os.path.join(cls.tmp, name), "board/" + name)
            zf.writestr("a/twin.png", b"1")
            zf.writestr("b/twin.png", b"2")
            zf.writestr("board/broken.png", b"not a picture")

    @classmethod
    def make(cls, name, source, *args):
        subprocess.run([FFMPEG, "-v", "error", "-y", "-f", "lavfi", "-i", source, *args, os.path.join(cls.tmp, name)], check=True)

    def reply(self, shots, inputs=None, archive=True, **settings):
        path = os.path.join(tempfile.mkdtemp(dir=self.tmp), "shots.json")
        with open(path, "w", encoding="utf-8") as f:
            f.write(shots if isinstance(shots, str) else json.dumps({"shots": shots}))
        given = {"shots": path, **({"pictures": self.archive} if archive else {}), **(inputs or {})}
        request = {"method": "invoke", "id": 1, "params": {
            "capability": "video.generate.animatic@1", "output_dir": os.path.dirname(path),
            "settings": {"short_side": 180, "burn_in": "", **settings},
            "inputs": {name: {"path": value} for name, value in given.items()}}}
        done = subprocess.run([sys.executable, os.path.join(ROOT, "src", "adapter.py")], input=json.dumps(request) + "\n",
                              capture_output=True, text=True, encoding="utf-8")
        return json.loads(done.stdout.splitlines()[0])

    def film(self, *args, **settings):
        reply = self.reply(*args, **settings)
        self.assertIn("result", reply, reply)
        return reply["result"]["outputs"]

    def frames(self, film, crop="null", size="1:1"):
        """Every frame as RGB bytes, after a crop and a change of size."""
        width, height = map(int, size.split(":"))
        data = subprocess.check_output([FFMPEG, "-v", "error", "-i", film["video"]["path"], "-vf", f"{crop},scale={size}:flags=area",
                                        "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
        step = width * height * 3
        return [data[n:n + step] for n in range(0, len(data), step)]

    def edge(self, frame):
        """Where the white begins in a 320 pixel row, between pixels too."""
        row = frame[::3]
        first = next(n for n, value in enumerate(row) if value > 127)
        return first + 1 - (row[first - 1] + row[first]) / 255

    def test_each_shot_begins_on_its_exact_frame(self):
        film = self.film([{"seconds": .7, "picture": "red.png"}, {"frames": 5, "picture": "blue.png"},
                          {"seconds": .51, "picture": "board/WHITE.png"}], fps="23.976")
        with open(film["timing"]["path"], encoding="utf-8") as f:
            timing = json.load(f)
        seen = ["white" if min(c) > 180 else "red" if c[0] > c[2] else "blue" for c in self.frames(film)]
        self.assertEqual(len(seen), timing["frames"])
        self.assertEqual(seen, ["red"] * 17 + ["blue"] * 5 + ["white"] * 12)
        self.assertEqual([(shot["first_frame"], shot["last_frame"]) for shot in timing["shots"]], [(0, 16), (17, 21), (22, 33)])
        self.assertEqual((film["video"]["props"]["width"], film["video"]["props"]["height"]), (320, 180))
        self.assertFalse(film["video"]["props"]["has_audio"])

    def test_the_camera_is_where_the_plan_says_in_every_frame(self):
        shot = {"frames": 13, "picture": "edge.png", "from": [.4, .5, 1.5], "to": [.6, .5, 2.5]}
        planned = animatic.plan([shot], animatic.RATES["24"])[0]
        for number, frame in enumerate(self.frames(self.film([shot]), size="320:1")):
            across, _, close = animatic.camera_at(planned, number)
            self.assertAlmostEqual(self.edge(frame), 320 * (.5 + (.5 - across) * close), delta=1)

    def test_a_dissolve_goes_evenly_and_black_goes_to_black(self):
        film = self.film([{"frames": 6, "picture": "red.png"},
                          {"frames": 12, "picture": "blue.png", "transition": "dissolve", "transition_seconds": 7 / 24},
                          {"frames": 12, "picture": "white.png", "transition": "black", "transition_seconds": 4 / 24}])
        colours = self.frames(film)
        self.assertEqual(len(colours), 30)
        self.assertGreater(colours[5][0], 240)
        for step in range(1, 8):
            self.assertAlmostEqual(colours[5 + step][0], 255 * (1 - step / 8), delta=12)
            self.assertAlmostEqual(colours[5 + step][2], 255 * step / 8, delta=12)
        self.assertGreater(colours[13][2], 240)
        self.assertLess(max(colours[18]), 20)
        self.assertLess(colours[17][2], 100)
        self.assertGreater(min(colours[22]), 240)

    def test_a_see_through_drawing_lies_on_black(self):
        colour = self.frames(self.film([{"frames": 2, "picture": "glass.png"}]))[0]
        self.assertAlmostEqual(colour[0], 102, delta=5)
        self.assertLess(max(colour[1:]), 6)

    def test_marks_change_with_the_frame_and_the_shot(self):
        film = self.film([{"id": "1A", "frames": 10, "picture": "white.png"},
                          {"id": "2", "frames": 14, "picture": "white.png", "dialogue": "Go", "dialogue_at": .125}],
                         short_side=360, burn_in="shot,timecode,dialogue", fps="29.97", long_dialogue="run-on")
        corner = self.frames(film, "crop=60:36:0:0", "60:36")
        clock = self.frames(film, "crop=30:20:598:12", "30:20")
        foot = [sum(frame) for frame in self.frames(film, "crop=60:60:290:300", "60:60")]

        def apart(a, b):
            return sum(abs(x - y) for x, y in zip(a, b)) / len(a)
        self.assertLess(apart(corner[0], corner[9]), 2)
        self.assertGreater(apart(corner[9], corner[10]), 4)
        self.assertLess(apart(corner[10], corner[23]), 2)
        for number in range(23):
            self.assertGreater(apart(clock[number], clock[number + 1]), 1, number)
        dark = [total < .97 * foot[0] for total in foot]
        self.assertEqual(dark.index(True), 14)      # shot 2 begins at 10, its line 4 frames later
        self.assertTrue(all(dark[14:]))

    def test_a_voice_file_is_measured_and_starts_with_its_line(self):
        shots = [{"frames": 24, "picture": "red.png"},
                 {"frames": 24, "picture": "blue.png", "voice": "line.wav", "dialogue_at": .25}]
        film = self.film(shots)
        sound = array.array("h", subprocess.check_output([FFMPEG, "-v", "error", "-i", film["video"]["path"], "-map", "0:a",
                                                          "-ac", "1", "-ar", "48000", "-f", "s16le", "-"]))
        loud = [n for n, value in enumerate(sound) if abs(value) > 600]
        self.assertAlmostEqual(loud[0] / 48000, 1.25, delta=.03)
        self.assertAlmostEqual(loud[-1] / 48000, 1.75, delta=.03)
        with open(film["timing"]["path"], encoding="utf-8") as f:
            said = json.load(f)["shots"][1]["dialogue"]
        self.assertEqual((said["measured"], said["fits"]), (True, True))
        shots[1]["dialogue_at"] = .8
        self.assertEqual(self.reply(shots)["error"]["data"]["code"], "dialogue.too_long")

    def test_music_ends_with_the_film(self):
        film = self.film([{"seconds": 2}], {"music": os.path.join(self.tmp, "song.wav")}, archive=False)
        self.assertTrue(film["video"]["props"]["has_audio"])
        self.assertAlmostEqual(film["video"]["props"]["duration"], 2, delta=.05)
        self.assertEqual(len(self.frames(film)), 48)

    def test_a_missing_picture_stops_or_becomes_a_still_card(self):
        shots = [{"id": "9", "frames": 8, "picture": "gone.png", "move": "push-in", "amount": 1}]
        self.assertIn("shot 9: there is no picture gone.png", json.dumps(self.reply(shots)["error"]))
        film = self.film(shots, missing_picture="card", short_side=360)
        frames = self.frames(film, size="64:36")
        self.assertGreater(max(frames[0]) - min(frames[0]), 60)     # there is text on it
        self.assertLess(max(abs(a - b) for a, b in zip(frames[0], frames[-1])), 12)
        with open(film["timing"]["path"], encoding="utf-8") as f:
            self.assertEqual(json.load(f)["cards_for_missing_pictures"], ["9"])

    def test_what_cannot_be_made_is_explained(self):
        red = {"seconds": .2, "picture": "red.png"}
        for code, shots, inputs, settings in (
                ("shots.unreadable", "not json", {}, {}), ("shots.empty", "{}", {}, {}), ("shots.invalid", [{"seconds": 0}], {}, {}),
                ("pictures.ambiguous", [{"seconds": 1, "picture": "twin.png"}], {}, {}),
                ("pictures.unreadable", [{"seconds": 1, "picture": "broken.png"}], {}, {}),
                ("pictures.unreadable", [red], {"pictures": os.path.join(self.tmp, "red.png")}, {}),
                ("voice.missing", [{**red, "voice": "gone.wav"}], {}, {}),
                ("voice.unreadable", [{**red, "voice": "broken.png"}], {}, {}),
                ("music.unreadable", [red], {"music": os.path.join(self.tmp, "red.png")}, {}),
                ("setting.invalid", [red], {}, {"burn_in": "shot,clock"})):
            with self.subTest(code=code, shots=shots):
                self.assertEqual(self.reply(shots, inputs, **settings)["error"]["data"]["code"], code)


if __name__ == "__main__":
    unittest.main()
