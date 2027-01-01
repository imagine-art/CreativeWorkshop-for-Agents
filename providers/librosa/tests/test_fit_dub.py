"""Tests for audio.edit.fit-dub. The voice is made here, so where every line starts is known exactly."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
import zipfile

import numpy as np
import soundfile

HERE = os.path.dirname(os.path.abspath(__file__))
FIXTURES = os.path.join(HERE, "..", "..", "..", "conformance", "fixtures")
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
import fit_dub  # noqa: E402

RATE = 16000
TEXTS = ["Good morning.", "We have ten minutes, so let us begin.", "Yes.", "The ship left at dawn, and nobody has heard of it.",
         "Did you call the coast guard?", "Then we wait."]
PER_LETTER = 0.06


def buzz(seconds, hz=120.0, rate=RATE):
    """A steady voice: a deep tone with overtones, starting and stopping within a few milliseconds."""
    t = np.arange(round(seconds * rate)) / rate
    rise = np.clip(np.minimum(t, seconds - t) / 0.004, 0, 1)
    return (0.12 * rise * sum(np.sin(2 * np.pi * hz * n * t) / n for n in range(1, 8))).astype(np.float32)


def spoken(text):
    """One line: a stretch of voice for each part between commas, and a pause at every comma."""
    parts = []
    for part in text.split(","):
        parts += [buzz(len(part.strip()) * PER_LETTER), np.zeros(round(0.25 * RATE), np.float32)]
    return np.concatenate(parts[:-1])


def recording(texts=TEXTS, pause=0.4):
    """All lines in one recording, and where each of them starts in it."""
    sound, starts = [np.zeros(round(0.3 * RATE), np.float32)], []
    for text in texts:
        starts.append(sum(map(len, sound)) / RATE)
        sound += [spoken(text), np.zeros(round(pause * RATE), np.float32)]
    return np.concatenate(sound), starts


def stamp(t):
    ms = round(t * 1000)
    return f"{ms // 3600000:02}:{ms // 60000 % 60:02}:{ms // 1000 % 60:02},{ms % 1000:03}"


def heard(track, rate=RATE):
    """Where voice starts and stops in a finished track."""
    loud = np.abs(track) > 0.02
    near = np.convolve(loud, np.ones(round(0.02 * rate)), mode="same") > 0
    edges = np.flatnonzero(np.diff(np.concatenate([[False], near, [False]]).astype(int))) / rate
    return [(a + 0.01, b - 0.01) for a, b in edges.reshape(-1, 2)]


class FitDubTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.tmp = folder.name

    def path(self, name):
        return os.path.join(self.tmp, name)

    def sound(self, name, samples, rate=RATE):
        soundfile.write(self.path(name), samples, rate)
        return {"path": self.path(name)}

    def subtitle(self, slots, texts=TEXTS):
        with open(self.path("lines.srt"), "w", encoding="utf-8") as f:
            f.write("\n\n".join(f"{n}\n{stamp(a)} --> {stamp(b)}\n{text}" for n, ((a, b), text) in enumerate(zip(slots, texts), 1)))
        return {"path": self.path("lines.srt")}

    def slots(self, share, gap, texts=TEXTS):
        """Subtitles that show each line for this share of its natural length."""
        at, slots = 0.5, []
        for text in texts:
            seconds = len(spoken(text)) / RATE * share
            slots.append((at, at + seconds))
            at += seconds + gap
        return slots

    def fit(self, inputs, **settings):
        made = fit_dub.fit(inputs, settings, self.tmp)
        with open(made["report"]["path"], encoding="utf-8") as f:
            report = json.load(f)
        track, rate = soundfile.read(made["audio"]["path"], always_2d=True)
        return track, rate, report

    def refused(self, code, inputs, **settings):
        with self.assertRaises(fit_dub.Stop) as stopped:
            fit_dub.fit(inputs, settings, self.tmp)
        self.assertEqual(stopped.exception.code, code)
        self.assertTrue(stopped.exception.fix)
        return str(stopped.exception)

    def test_every_line_starts_on_time_and_none_overlap(self):
        voice, _ = recording()
        slots = self.slots(0.85, 0.12)
        track, rate, report = self.fit({"subtitle": self.subtitle(slots), "speech": self.sound("v.wav", voice)})
        stretches = heard(track[:, 0])
        for (start, _), line in zip(slots, report["lines"]):
            self.assertLess(min(abs(a - start) for a, _ in stretches), 0.02, line)
        for line, (start, _) in zip(report["lines"], slots[1:]):
            self.assertLessEqual(line["end"], start)
            self.assertTrue(any(start - 0.05 > b for a, b in stretches if a < start - 0.02))
            self.assertGreaterEqual(line["speed"], 1)
            self.assertLessEqual(line["speed"], 1.25)
        self.assertGreater(report["lines_faster"], 0)

    def test_the_right_part_of_the_recording_becomes_each_line(self):
        for pause in (0.2, 0.3, 0.6):
            voice, starts = recording(pause=pause)
            _, _, report = self.fit({"subtitle": self.subtitle(self.slots(1.1, 0.5)), "speech": self.sound("v.wav", voice)})
            for line, start in zip(report["lines"], starts):
                self.assertAlmostEqual(line["from"], start, delta=0.02, msg=pause)

    def test_silence_is_used_before_speed(self):
        voice, _ = recording()
        speech = self.sound("v.wav", voice)
        subtitle = self.subtitle(self.slots(0.85, 1.5))
        _, _, report = self.fit({"subtitle": subtitle, "speech": speech})
        self.assertEqual({line["speed"] for line in report["lines"]}, {1.0})
        self.assertGreater(report["lines"][1]["after_subtitle"], 0.1)
        _, _, report = self.fit({"subtitle": subtitle, "speech": speech}, borrow_pauses=False, maximum_speed=2)
        self.assertGreater(report["lines"][1]["speed"], 1.1)
        self.assertTrue(all(line["after_subtitle"] <= 0.002 for line in report["lines"]))

    def test_a_line_that_fits_is_not_hurried_by_its_neighbours(self):
        cues = [{"number": n + 1, "start": float(n), "end": n + 1.0, "text": "Some words."} for n in range(3)]
        for lengths, hurried in (((1.2, .6, .6), (True, False, False)), ((.6, 1.2, .6), (False, True, False)),
                                 ((1.2, 1.1, 1), (True, True, False))):
            clips = {n + 1: {"length": length, "lead": 0} for n, length in enumerate(lengths)}
            for borrow in (True, False):
                with self.subTest(lengths=lengths, borrow=borrow):
                    found = fit_dub.speeds(cues, clips, 1, 1.25, borrow)
                    self.assertEqual(tuple(speed > 1 for speed in found), hurried)
                    self.assertTrue(all(speed >= length for speed, length in zip(found, lengths)))
                    slow = fit_dub.speeds(cues, clips, .8, 1.25, borrow)
                    self.assertTrue(all(s <= 1 for s, fast in zip(slow, hurried) if not fast))

    def test_more_pieces_than_the_text_explains_is_refused(self):
        spans = np.array([(.4 * n, .4 * n + .2) for n in range(26)])
        self.assertEqual(fit_dub.split(spans[:25], ["Hello."])[0], [(0, 24)])
        with self.assertRaises(fit_dub.Stop) as caught:
            fit_dub.split(spans, ["Hello."])
        self.assertEqual(caught.exception.code, "audio.too-many-pauses")
        voice = np.concatenate([np.concatenate([buzz(.2), np.zeros(round(.2 * RATE), np.float32)]) for _ in spans])
        message = self.refused("audio.too-many-pauses", {"subtitle": self.subtitle([(0, 12)], ["Hello."]),
                                                         "speech": self.sound("v.wav", voice)})
        self.assertIn("26", message)

    def test_slow_lines_only_when_asked(self):
        voice, _ = recording()
        inputs = {"subtitle": self.subtitle(self.slots(1.3, 0.5)), "speech": self.sound("v.wav", voice)}
        self.assertEqual({line["speed"] for line in self.fit(inputs)[2]["lines"]}, {1.0})
        for line in self.fit(inputs, minimum_speed=0.9)[2]["lines"]:
            self.assertGreaterEqual(line["speed"], 0.9)
            if line["natural_seconds"] > 1:         # the breath left after a very short line counts for more
                self.assertLess(line["speed"], 0.92)

    def test_a_line_that_cannot_fit_is_named_with_the_text_to_cut(self):
        voice, _ = recording()
        slots = self.slots(1.1, 0.4)
        slots[3:] = [(a - 1.6, b - 1.6) if n else (a, b - 1.6) for n, (a, b) in enumerate(slots[3:])]
        message = self.refused("audio.line-too-long", {"subtitle": self.subtitle(slots), "speech": self.sound("v.wav", voice)})
        self.assertIn("line 4", message)
        self.assertNotIn("line 5", message)
        cut = int(message.split("cut about ")[1].split()[0])
        shorter = len(TEXTS[3]) - cut
        room = slots[4][0] - slots[3][0]
        self.assertAlmostEqual(shorter / len(TEXTS[3]), 1.25 * room / (len(spoken(TEXTS[3])) / RATE), delta=0.1)

    def test_speed_changes_the_length_and_not_the_pitch(self):
        for hz in (75, 120, 240):
            voice = buzz(3, hz)[:, None]
            for speed in (0.7, 0.93, 1.1, 1.25, 1.6, 2):
                out = fit_dub.stretch(voice, RATE, speed)
                self.assertEqual(len(out), round(len(voice) / speed))
                middle = out[len(out) // 4:len(out) // 4 + 8000, 0] * np.hanning(8000)
                strength = np.abs(np.fft.rfft(middle, 160000))
                self.assertAlmostEqual(strength[:hz * 15].argmax() / 10, hz, delta=hz * 0.01, msg=(hz, speed))
                level = np.sqrt((out[2000:-2000] ** 2).mean() / (voice[2000:-2000] ** 2).mean())
                self.assertAlmostEqual(level, 1, delta=0.05, msg=(hz, speed))

    def test_files_for_single_lines_replace_or_make_the_recording(self):
        subtitle = self.subtitle(self.slots(1.2, 0.5))
        with zipfile.ZipFile(self.path("some.zip"), "w") as z:
            soundfile.write(self.path("a.wav"), np.stack([buzz(0.5, 300, 44100)] * 2, axis=1), 44100)
            z.write(self.path("a.wav"), "takes/line-3.wav")
        voice, starts = recording()
        track, rate, report = self.fit({"subtitle": subtitle, "speech": self.sound("v.wav", voice), "line_files": {"path": self.path("some.zip")}})
        self.assertEqual((report["lines"][2]["from"], rate, track.shape[1]), ("line-3.wav", 44100, 2))
        self.assertAlmostEqual(report["lines"][3]["from"], starts[3], delta=0.02)
        self.assertIn("line 1", self.refused("audio.missing-line", {"subtitle": subtitle, "line_files": {"path": self.path("some.zip")}}))
        with zipfile.ZipFile(self.path("all.zip"), "w") as z:
            for n, text in enumerate(TEXTS, 1):
                self.sound(f"{n}.wav", spoken(text))
                z.write(self.path(f"{n}.wav"), f"{n:02}.wav")
        _, _, report = self.fit({"subtitle": subtitle, "line_files": {"path": self.path("all.zip")}})
        self.assertEqual([line["from"] for line in report["lines"]], [f"{n:02}.wav" for n in range(1, 7)])

    def test_a_file_is_only_matched_by_a_clear_line_number(self):
        subtitle = self.subtitle(self.slots(1.2, 0.5))
        self.sound("a.wav", buzz(0.5))
        for name in ("voice.mp3", "hello.m4a", "scene1_line2.wav", "take-9.wav"):
            with self.subTest(name), zipfile.ZipFile(self.path("odd.zip"), "w") as z:
                z.write(self.path("a.wav"), name)
                z.close()
                said = self.refused("archive.unknown-line", {"subtitle": subtitle, "line_files": {"path": self.path("odd.zip")}})
                self.assertIn(name, said)

    def test_lines_keep_the_numbers_written_in_the_subtitle_file(self):
        def numbers(*written):
            with open(self.path("n.srt"), "w", encoding="utf-8") as f:
                f.write("\n".join(f"{w}\n{stamp(2 * n)} --> {stamp(2 * n + 1)}\nHello {n}\n" for n, w in enumerate(written)))
            return [c["number"] for c in fit_dub.read_subtitle(self.path("n.srt"))]
        self.assertEqual(numbers(11, 12, 15), [11, 12, 15])
        self.assertEqual(numbers(4, 4, 5), [1, 2, 3])
        self.assertEqual(numbers(7, "intro", 9), [1, 2, 3])
        numbers(11, 12)
        with zipfile.ZipFile(self.path("two.zip"), "w") as z:
            for n in (11, 12):
                self.sound(f"{n}.wav", buzz(0.5))
                z.write(self.path(f"{n}.wav"), f"{n}.wav")
        _, _, report = self.fit({"subtitle": {"path": self.path("n.srt")}, "line_files": {"path": self.path("two.zip")}})
        self.assertEqual([line["from"] for line in report["lines"]], ["11.wav", "12.wav"])

    def test_the_background_goes_down_only_under_the_voice(self):
        hum = 0.1 * np.sin(2 * np.pi * 1000 * np.arange(12 * 48000) / 48000)
        with zipfile.ZipFile(self.path("one.zip"), "w") as z:
            self.sound("1.wav", buzz(1))
            z.write(self.path("1.wav"), "1.wav")
        track, rate, report = self.fit({"subtitle": self.subtitle([(4, 5)], ["Hello there"]), "line_files": {"path": self.path("one.zip")},
                                        "background": self.sound("b.wav", hum, 48000)}, duck=20)
        self.assertEqual((rate, len(track)), (48000, 12 * 48000))

        def level(at):
            part = track[round(at * rate):][:rate // 2, 0]
            return 2 * abs((part * np.exp(-2j * np.pi * 1000 * np.arange(len(part)) / rate)).mean())
        self.assertAlmostEqual(level(1), 0.1, delta=0.001)
        self.assertAlmostEqual(level(4.3), 0.01, delta=0.002)
        self.assertAlmostEqual(level(8), 0.1, delta=0.001)

    def test_subtitle_formats_and_what_is_not_spoken(self):
        with open(self.path("a.vtt"), "w", encoding="utf-8") as f:
            f.write("WEBVTT\n\nintro\n00:01.000 --> 00:02.500 align:start\n<v Ann>Hello <i>you</i>\n\n01:00:03.000 --> 01:00:04.000\n[door slams]\n")
        first, second = fit_dub.read_subtitle(self.path("a.vtt"))
        self.assertEqual((first["start"], first["end"], first["text"]), (1.0, 2.5, "Hello you"))
        self.assertEqual((second["start"], second["text"]), (3603.0, ""))
        with open(self.path("a.ass"), "w", encoding="utf-16") as f:
            f.write("[Events]\nDialogue: 0,0:00:01.50,0:00:02.00,Default,,0,0,0,,{\\an8}Yes, now\\Ngo\n")
        (line,) = fit_dub.read_subtitle(self.path("a.ass"))
        self.assertEqual((line["start"], line["text"]), (1.5, "Yes, now go"))

    def test_what_cannot_work_is_refused(self):
        slots = self.slots(1.2, 0.5)
        subtitle = self.subtitle(slots)
        voice, _ = recording()
        self.refused("audio.missing-line", {"subtitle": subtitle})
        self.refused("audio.silent", {"subtitle": subtitle, "speech": self.sound("s.wav", np.zeros(RATE * 5))})
        self.refused("audio.too-few-pauses", {"subtitle": subtitle, "speech": self.sound("o.wav", np.concatenate([np.zeros(4000), buzz(4), np.zeros(4000)]))})
        noise = np.random.default_rng(1).normal(0, 0.1, len(voice))
        self.refused("audio.no-pauses", {"subtitle": subtitle, "speech": self.sound("n.wav", voice + noise)})
        speech = self.sound("v.wav", voice)
        slots[1] = (slots[0][0] + 0.05, slots[1][1])
        self.refused("subtitle.two-at-once", {"subtitle": self.subtitle(slots), "speech": speech})
        self.refused("subtitle.no-speech", {"subtitle": self.subtitle([(1, 2)], ["[music]"]), "speech": speech})
        with open(self.path("empty.srt"), "w", encoding="utf-8") as f:
            f.write("nothing here")
        self.refused("subtitle.empty", {"subtitle": {"path": self.path("empty.srt")}, "speech": speech})

    def test_a_real_voice_through_the_provider(self):
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "audio.edit.fit-dub@1", "settings": {}, "output_dir": self.tmp, "inputs": {
                "subtitle": {"path": os.path.join(FIXTURES, "subtitle", "dub.srt")},
                "speech": {"path": os.path.join(FIXTURES, "audio", "speech.flac")},
                "line_files": {"path": os.path.join(FIXTURES, "archive", "dub-lines.zip")}}}}
        done = subprocess.run([sys.executable, "-I", os.path.join(HERE, "..", "src", "adapter.py")], input=json.dumps(request),
                              capture_output=True, text=True, encoding="utf-8")
        answer = json.loads(done.stdout)
        self.assertNotIn("error", answer, done.stderr)
        with open(answer["result"]["outputs"]["report"]["path"], encoding="utf-8") as f:
            lines = json.load(f)["lines"]
        self.assertEqual([line["from"] for line in lines][1], "2.flac")
        for line, start in ((lines[0], 0.32), (lines[2], 5.41), (lines[3], 8.19)):      # where the pauses of the speech end
            self.assertAlmostEqual(line["from"], start, delta=0.02)
        self.assertGreater(lines[3]["after_subtitle"], 0)


if __name__ == "__main__":
    unittest.main()
