"""Provider tests for librosa adapter."""
import json
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
import unittest
import wave

import imageio_ffmpeg
import numpy as np
import soundfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import mic_sync  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))       # tests run isolated: name our own folder
from test_declip import DeclipTests  # noqa: E402,F401
from test_fit_music import FitMusicTests  # noqa: E402,F401
from test_loop import LoopTests  # noqa: E402,F401
from test_mix_mics import MixMicsTests  # noqa: E402,F401
from test_de_ess import DeEssTests  # noqa: E402,F401
from test_match_room import MatchRoomTests  # noqa: E402,F401
from test_multicam_clock import MulticamClockTests  # noqa: E402,F401
from test_multicam_edit import MulticamEditTests  # noqa: E402,F401
from test_multicam_render import RenderTests  # noqa: E402,F401
from test_multicam_speakers import SpeakerTests  # noqa: E402,F401

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
SPEECH = os.path.join(ROOT, "conformance", "fixtures", "audio", "speech.flac")
WAV = os.path.join(ROOT, "conformance", "fixtures", "audio", "tone.wav")


class LibrosaTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def call(self, *requests):
        lines = "".join(json.dumps({"jsonrpc": "2.0", "id": i, **r}) + "\n" for i, r in enumerate(requests))
        env = {**os.environ, "PYTHONUTF8": "1"}
        proc = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=lines, capture_output=True,
                              text=True, encoding="utf-8", env=env)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return [json.loads(line) for line in proc.stdout.splitlines()]

    def invoke(self, cap, settings=None, path=WAV):
        out_dir = tempfile.mkdtemp(dir=self.tmp)
        return self.call({"method": "invoke", "params": {
            "capability": cap, "settings": settings or {},
            "inputs": {"audio": {"path": path, "format": "wav"}}, "output_dir": out_dir,
        }})[0]

    def recording(self, name, *channels, rate=22050):
        path = os.path.join(self.tmp, name)
        with wave.open(path, "wb") as dst:
            dst.setparams((len(channels), 2, rate, 0, "NONE", ""))
            dst.writeframes(b"".join(int(value).to_bytes(2, "little", signed=True)
                                     for frame in zip(*channels) for value in frame))
        return path

    @staticmethod
    def note(hz, seconds=2, rate=22050):
        return [round(16000 * math.sin(2 * math.pi * hz * i / rate)) for i in range(int(seconds * rate))]

    def report(self, cap, path, settings=None):
        (output,) = self.invoke(cap, settings, path)["result"]["outputs"].values()
        with open(output["path"], encoding="utf-8") as f:
            return json.load(f)

    def test_channels_that_cancel_each_other_are_still_heard(self):
        note = self.note(220)
        mirrored = self.recording("mirrored.wav", note, [-value for value in note])
        self.assertAlmostEqual(self.report("audio.analyze.pitch@1", mirrored)["median_hz"], 220, delta=3)

        noise = random.Random(1)
        clicks = [round(noise.uniform(-16000, 16000)) if i % 11025 < 200 else 0 for i in range(22050 * 10)]
        mono = self.report("audio.analyze.beats@1", self.recording("mono.wav", clicks))
        stereo = self.report("audio.analyze.beats@1", self.recording("clicks.wav", clicks, [-v for v in clicks]))
        self.assertAlmostEqual(stereo["tempo_bpm"], 120, delta=4)
        self.assertEqual(stereo["beats_sec"], mono["beats_sec"])

    def test_ordinary_stereo_is_still_mixed(self):
        low, high = self.note(220, 1), self.note(440, 1)
        silent = [0] * len(low)
        path = self.recording("sides.wav", low + silent, silent + high)     # first on the left, then on the right
        frames = [f for f in self.report("audio.analyze.pitch@1", path)["frames"] if f["f0_hz"]]
        self.assertTrue(any(abs(f["f0_hz"] - 220) < 5 for f in frames if f["time_sec"] < 0.9))
        self.assertTrue(any(abs(f["f0_hz"] - 440) < 8 for f in frames if f["time_sec"] > 1.1))

    def test_beats_tempo_and_pitch(self):
        beats = self.invoke("audio.analyze.beats@1")["result"]["outputs"]["beats"]
        self.assertIn("tempo_bpm", beats["props"])
        repeated = self.invoke("audio.analyze.beats@1")["result"]["outputs"]["beats"]
        self.assertEqual(repeated["props"], beats["props"])

        tempo = self.invoke("audio.analyze.tempo@1")["result"]["outputs"]["tempo"]
        self.assertIn("bpm", tempo["props"])

        pitch = self.invoke("audio.analyze.pitch@1", {"min_hz": 100, "max_hz": 1000})["result"]["outputs"]["pitch"]
        self.assertGreater(pitch["props"]["voiced_frames"], 0)
        self.assertGreater(pitch["props"]["median_hz"], 400)

    def test_silence_reports_no_tempo(self):
        path = os.path.join(self.tmp, "silence.wav")
        with wave.open(path, "wb") as dst:
            dst.setparams((1, 2, 22050, 0, "NONE", ""))
            dst.writeframes(bytes(2 * 22050 * 5))
        tempo = self.invoke("audio.analyze.tempo@1", path=path)["result"]["outputs"]["tempo"]
        self.assertEqual(tempo["props"]["bpm"], 0.0)
        beats = self.invoke("audio.analyze.beats@1", path=path)["result"]["outputs"]["beats"]
        self.assertEqual((beats["props"]["tempo_bpm"], beats["props"]["beat_count"]), (0.0, 0))

    def test_tempo_follows_a_90_bpm_click_track(self):
        path = os.path.join(self.tmp, "clicks.wav")
        sample_rate = 22050
        samples_per_beat = sample_rate * 60 // 90
        with wave.open(path, "wb") as dst:
            dst.setparams((1, 2, sample_rate, 0, "NONE", ""))
            click = b"\xff\x7f" + bytes(2 * (samples_per_beat - 1))
            dst.writeframes(click * 12)
        tempo = self.invoke("audio.analyze.tempo@1", path=path)["result"]["outputs"]["tempo"]
        self.assertAlmostEqual(tempo["props"]["bpm"], 90, delta=3)

    def test_pitch_includes_all_frames(self):
        path = os.path.join(self.tmp, "long.wav")
        with wave.open(WAV) as src, wave.open(path, "wb") as dst:
            dst.setparams(src.getparams())
            dst.writeframes(src.readframes(src.getnframes()) * 9)
        res = self.invoke("audio.analyze.pitch@1", {"min_hz": 200, "max_hz": 800}, path)
        with open(res["result"]["outputs"]["pitch"]["path"]) as f:
            report = json.load(f)
        self.assertGreater(report["total_frames"], 500)
        self.assertEqual(len(report["frames"]), report["total_frames"])

    def test_pitch_on_192_khz_audio(self):
        path = os.path.join(self.tmp, "hires.wav")
        with wave.open(path, "wb") as dst:
            dst.setparams((1, 2, 192000, 0, "NONE", ""))
            dst.writeframes(b"".join(
                int(16000 * math.sin(2 * math.pi * 220 * i / 192000)).to_bytes(2, "little", signed=True)
                for i in range(96000)))
        res = self.invoke("audio.analyze.pitch@1", path=path)
        with open(res["result"]["outputs"]["pitch"]["path"]) as f:
            report = json.load(f)
        self.assertAlmostEqual(report["median_hz"], 220, delta=5)
        self.assertAlmostEqual(report["frames"][-1]["time_sec"], 0.5, delta=0.02)


    def test_formats_libsndfile_cannot_read(self):
        import imageio_ffmpeg
        for ext, codec in (("m4a", "aac"), ("aac", "aac"), ("wma", "wmav2")):
            with self.subTest(ext=ext):
                path = os.path.join(self.tmp, f"tone.{ext}")
                subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-nostdin", "-y", "-i", WAV,
                                "-c:a", codec, path], check=True)
                tempo = self.invoke("audio.analyze.tempo@1", path=path)["result"]["outputs"]["tempo"]
                self.assertIn("bpm", tempo["props"])
                beats = self.invoke("audio.analyze.beats@1", path=path)["result"]["outputs"]["beats"]
                self.assertIn("tempo_bpm", beats["props"])
                pitch = self.invoke("audio.analyze.pitch@1", {"min_hz": 100, "max_hz": 1000},
                                    path=path)["result"]["outputs"]["pitch"]
                self.assertGreater(pitch["props"]["median_hz"], 400)
                key = self.invoke("audio.analyze.key@1", path=path)["result"]["outputs"]["key"]
                self.assertTrue(key["props"]["name"].startswith("A "))  # one note: no third tells major from minor

    def test_says_when_a_file_has_no_sound(self):
        path = os.path.join(self.tmp, "notes.m4a")
        with open(path, "w", encoding="utf-8") as f:
            f.write("not a recording")
        reply = self.invoke("audio.analyze.tempo@1", path=path)
        self.assertIn("no sound could be read", reply["error"]["message"])

    def piece(self, name, tonic, scale, sample_rate=22050, drums=False):
        """Eight bars of I IV V I (i iv V i in minor) under a scale melody, with overtones, like a short song."""
        import numpy as np
        steps = [0, 2, 4, 5, 7, 9, 11] if scale == "major" else [0, 2, 3, 5, 7, 8, 11]
        def hz(degree):
            return 440 * 2 ** ((48 + tonic + steps[degree % 7] + 12 * (degree // 7) - 69) / 12)
        melody = [0, 1, 2, 3, 4, 3, 2, 1, 0, 2, 4, 6, 7, 4, 2, 0]
        t = np.arange(sample_rate // 2) / sample_rate
        parts = []
        for bar, chord in enumerate([(0, 2, 4), (3, 5, 7), (4, 6, 8), (0, 2, 4)] * 2):
            for half in range(2):
                tones = [hz(d) for d in chord] + [hz(melody[2 * bar + half] + 7)]
                note = sum(a * np.sin(2 * np.pi * f * h * t) for f in tones
                           for h, a in ((1, 1.0), (2, 0.5), (3, 0.3)) if f * h < sample_rate / 2)
                note = note * np.exp(-2.5 * t)
                if drums:  # a noise hit on every beat
                    hit = sample_rate // 20
                    note[:hit] += np.random.default_rng(2 * bar + half).uniform(-3, 3, hit)
                parts.append(note)
        y = np.concatenate(parts)
        path = os.path.join(self.tmp, name)
        with wave.open(path, "wb") as dst:
            dst.setparams((1, 2, sample_rate, 0, "NONE", ""))
            dst.writeframes((y / np.abs(y).max() * 0.8 * 32767).astype("<i2").tobytes())
        return path

    def test_key_of_short_pieces_in_major_and_minor(self):
        for tonic, scale, name, camelot, sample_rate, drums in (
                (0, "major", "C major", "8B", 22050, False),
                (9, "minor", "A minor", "8A", 44100, True),
                (6, "major", "F\u266f major", "2B", 48000, False),
                (3, "minor", "E\u266d minor", "2A", 8000, False),
                (10, "major", "B\u266d major", "6B", 22050, True),
                (8, "minor", "G\u266f minor", "1A", 16000, False)):
            with self.subTest(name=name):
                path = self.piece(f"{tonic}-{scale}.wav", tonic, scale, sample_rate, drums)
                key = self.invoke("audio.analyze.key@1", path=path)["result"]["outputs"]["key"]
                self.assertEqual((key["props"]["name"], key["props"]["camelot"]), (name, camelot))
                self.assertGreater(key["props"]["confidence"], 0.6)

    def test_key_report_ranks_all_24_keys_the_same_way_every_time(self):
        path = self.piece("g-major.wav", 7, "major")
        first = self.invoke("audio.analyze.key@1", path=path)["result"]["outputs"]["key"]
        with open(first["path"], encoding="utf-8") as f:
            report = json.load(f)
        self.assertEqual((report["key"], report["scale"], report["name"], report["camelot"]),
                         ("G", "major", "G major", "9B"))
        scores = [entry["score"] for entry in report["scores"]]
        self.assertEqual(len({entry["name"] for entry in report["scores"]}), 24)
        self.assertEqual(len({entry["camelot"] for entry in report["scores"]}), 24)
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertEqual((report["scores"][0]["name"], report["confidence"]), (report["name"], scores[0]))
        self.assertEqual((report["sample_rate"], report["duration_sec"]), (22050, 8.0))
        again = self.invoke("audio.analyze.key@1", path=path)["result"]["outputs"]["key"]
        with open(first["path"], "rb") as a, open(again["path"], "rb") as b:
            self.assertEqual(a.read(), b.read())

    def test_key_refuses_silence_and_clips_under_a_second(self):
        silent = os.path.join(self.tmp, "silent.wav")
        with wave.open(silent, "wb") as dst:
            dst.setparams((1, 2, 22050, 0, "NONE", ""))
            dst.writeframes(bytes(2 * 22050 * 3))
        self.assertIn("the recording is silent", self.invoke("audio.analyze.key@1", path=silent)["error"]["message"])
        short = os.path.join(self.tmp, "short.wav")
        with wave.open(WAV) as src, wave.open(short, "wb") as dst:
            dst.setparams(src.getparams())
            dst.writeframes(src.readframes(src.getframerate() // 2))
        self.assertIn("at least 1 second", self.invoke("audio.analyze.key@1", path=short)["error"]["message"])

    def test_pitch_range_can_be_narrow_or_reach_past_the_recording(self):
        path = self.recording("note.wav", self.note(220))
        edge = self.report("audio.analyze.pitch@1", path, {"min_hz": 215, "max_hz": 215 * 2 ** (1 / 12)})
        self.assertAlmostEqual(edge["median_hz"], 220, delta=3)
        narrow = self.report("audio.analyze.pitch@1", path, {"min_hz": 200, "max_hz": 240})
        self.assertAlmostEqual(narrow["median_hz"], 220, delta=3)
        phone = self.recording("phone.wav", self.note(220, rate=8000), rate=8000)
        wide = self.report("audio.analyze.pitch@1", phone, {"min_hz": 65, "max_hz": 8000})
        self.assertAlmostEqual(wide["median_hz"], 220, delta=3)

    def test_impossible_pitch_range_says_what_to_change(self):
        for low, high in ((900, 200), (200, 200), (215, 220)):
            with self.subTest(low=low, high=high):
                error = self.invoke("audio.analyze.pitch@1", {"min_hz": low, "max_hz": high})["error"]
                self.assertIn(f"from {low} to {high} Hz", error["message"])
                self.assertIn("max_hz", error["data"]["fix"])

    def song(self, *played, seconds=2.0, drums=False, rate=22050, name="song.wav"):
        """Chords as a plucked instrument plays them: every note has overtones and fades."""
        time, parts = np.arange(int(seconds * rate)) / rate, []
        for notes in played:
            tone = np.zeros(len(time))
            for note in notes:
                for overtone in range(1, 6):
                    tone += np.sin(2 * np.pi * 440 * 2 ** ((note - 69) / 12) * overtone * time) / overtone ** 1.5
            parts.append(tone * np.exp(-time * 0.8))
        sound = np.concatenate(parts)
        if drums:
            noise = np.random.default_rng(4)
            for at in range(0, len(sound), rate // 2):
                hit = noise.normal(0, 3, min(rate // 20, len(sound) - at))
                sound[at:at + len(hit)] += hit * np.exp(-np.arange(len(hit)) / 200)
        path = os.path.join(self.tmp, name)
        soundfile.write(path, sound / max(np.abs(sound).max(), 1e-9) * 0.8, rate)
        return path

    C, G, AM, F = (48, 60, 64, 67), (43, 59, 62, 67), (45, 57, 60, 64), (41, 57, 60, 65)

    def chords(self, path, **settings):
        reply = self.invoke("audio.analyze.chords@1", settings, path)
        if "error" in reply:
            return reply["error"]["message"], None
        files = reply["result"]["outputs"]
        with open(files["chords"]["path"], encoding="utf-8") as f, open(files["sheet"]["path"], encoding="utf-8") as g:
            return json.load(f), g.read()

    def test_a_song_gives_its_chords_at_the_right_times(self):
        for drums in (False, True):
            with self.subTest(drums=drums):
                report, sheet = self.chords(self.song(self.C, self.G, self.AM, self.F, drums=drums))
                self.assertEqual([row["chord"] for row in report["chords"]], ["C", "G", "Am", "F"])
                for row, start in zip(report["chords"], (0, 2, 4, 6)):
                    self.assertAlmostEqual(row["start"], start, delta=0.2)
                self.assertEqual(report["chords"][-1]["end"], 8)
                self.assertEqual(report["chords"][2]["notes"], ["A", "C", "E"])
                self.assertEqual(sheet.split()[1::2], ["C", "G", "Am", "F"])

    def test_every_root_is_named(self):
        for ending, steps in (("", (0, 4, 7)), ("m", (0, 3, 7))):
            path = self.song(*([48 + root] + [60 + root + step for step in steps] for root in range(12)), seconds=1)
            wanted = [name + ending for name in ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")]
            self.assertEqual([row["chord"] for row in self.chords(path)[0]["chords"]], wanted)

    def test_sevenths_are_told_apart_only_when_asked(self):
        path = self.song((48, 60, 64, 67, 71), (45, 57, 60, 64, 67), (50, 60, 62, 65, 69), (43, 59, 62, 65, 67))
        names = [row["chord"] for row in self.chords(path, sevenths=True)[0]["chords"]]
        self.assertEqual(names, ["Cmaj7", "Am7", "Dm7", "G7"])
        plain = {row["chord"] for row in self.chords(path)[0]["chords"]}
        self.assertFalse([name for name in plain if name.endswith("7")])

    def sound(self, samples):
        path = os.path.join(self.tmp, "sound.wav")
        soundfile.write(path, samples, 22050)
        return path

    def test_one_note_or_a_voice_is_not_a_chord(self):
        rate = 22050
        time = np.arange(2 * rate) / rate
        plain = {f"{pitch} Hz": np.sin(2 * np.pi * pitch * time) for pitch in (110, 220, 440, 880)}
        for name, sound in plain.items():
            with self.subTest(sound=name):
                self.assertIn("no chords found", self.chords(self.sound(sound * 0.5))[0])
        for notes in ((57,), (48,), (48, 60), (48, 55)):              # plucked, with overtones; an octave; an open fifth
            with self.subTest(notes=notes):
                self.assertIn("no chords found", self.chords(self.song(notes))[0])
        tune = self.song(*((n,) for n in (60, 62, 64, 65, 67, 69, 71, 72)), seconds=0.5)
        self.assertIn("no chords found", self.chords(tune)[0])
        self.assertIn("no chords found", self.chords(os.path.join(ROOT, "conformance", "fixtures", "audio", "speech.flac"))[0])
        # Next to a chord, a note alone is a gap in the song.
        mixed = self.chords(self.song(self.C, (69,), self.G))[0]["chords"]
        self.assertEqual([row["chord"] for row in mixed], ["C", "none", "G"])

    def test_a_minute_begins_after_its_last_second(self):
        import chords
        self.assertEqual([chords._clock(at) for at in (0, 59.94, 59.98, 60, 119.96, 125.25)],
                         ["0:00.0", "0:59.9", "1:00.0", "1:00.0", "2:00.0", "2:05.2"])

    def test_pauses_passing_chords_and_recordings_without_chords(self):
        pause = self.song(self.C, (), self.G)
        self.assertEqual([row["chord"] for row in self.chords(pause, shortest=0.3)[0]["chords"]], ["C", "none", "G"])
        quick = self.song(self.C, self.C, self.F, self.G, self.G, seconds=0.4)
        steady = self.chords(quick, shortest=0.7)[0]["chords"]
        self.assertTrue(all(row["end"] - row["start"] >= 0.69 for row in steady), steady)
        self.assertTrue(all(a["end"] == b["start"] and a["chord"] != b["chord"] for a, b in zip(steady, steady[1:])))
        self.assertIn("silent", self.chords(self.recording("empty.wav", [0] * 44100))[0])

    def band(self, seconds=4, rate=22050, name="band.wav"):
        """A held chord on the left and drum hits on the right, and the two alone."""
        time = np.arange(int(seconds * rate)) / rate
        chord = sum(np.sin(2 * np.pi * hz * time) for hz in (220, 277.2, 329.6)) * 0.12
        hits, noise = np.zeros(len(time)), np.random.default_rng(2)
        for at in range(0, len(time), rate // 2):
            hit = noise.normal(0, 0.25, min(400, len(time) - at))
            hits[at:at + 400] += hit * np.exp(-np.arange(len(hit)) / 90)
        path = os.path.join(self.tmp, name)
        soundfile.write(path, np.column_stack([chord + hits * 0.3, chord * 0.3 + hits]), rate, subtype="FLOAT")
        return path, chord, hits

    def parts(self, path, **settings):
        reply = self.invoke("audio.separate.melody-drums@1", settings, path)
        if "error" in reply:
            return reply["error"]["message"], None
        files = reply["result"]["outputs"]
        return [soundfile.read(files[name]["path"])[0] for name in ("melody", "drums")], files

    @staticmethod
    def alike(one, two):
        return float(np.corrcoef(one, two)[0, 1])

    def test_notes_and_drums_go_to_their_own_track(self):
        path, chord, hits = self.band()
        (melody, drums), files = self.parts(path)
        self.assertGreater(self.alike(melody[:, 0], chord), 0.98)
        self.assertGreater(self.alike(drums[:, 1], hits), 0.95)
        self.assertLess(abs(self.alike(drums[:, 0], chord)), 0.2)
        for part in (melody, drums):
            self.assertEqual(part.shape, (4 * 22050, 2))
        # Each sound stays on its side of the stereo picture.
        self.assertAlmostEqual(np.std(melody[:, 1]) / np.std(melody[:, 0]), 0.3, delta=0.05)
        self.assertAlmostEqual(np.std(drums[:, 0]) / np.std(drums[:, 1]), 0.3, delta=0.1)
        self.assertEqual((files["melody"]["props"]["channels"], files["drums"]["props"]["sample_rate"]), (2, 22050))

    def test_together_they_are_the_original_unless_strict(self):
        path, _, _ = self.band()
        original = soundfile.read(path)[0]
        (melody, drums), _ = self.parts(path)
        self.assertLess(np.abs(melody + drums - original).max(), 1e-3)
        (strict_melody, strict_drums), _ = self.parts(path, strictness=4, format="flac")
        self.assertGreater(np.abs(strict_melody + strict_drums - original).max(), 1e-2)
        self.assertLess(np.std(strict_drums), np.std(drums))

    def test_a_long_song_has_no_seams(self):
        rate = 8000
        time = np.arange(300 * rate) / rate           # longer than one block, which ends after 262 seconds
        path = os.path.join(self.tmp, "long.wav")
        soundfile.write(path, 0.4 * np.sin(2 * np.pi * 440 * time), rate, subtype="FLOAT")
        (melody, drums), _ = self.parts(path)
        self.assertEqual((len(melody), melody.ndim), (300 * rate, 1))
        seam = 4096 * 512
        self.assertLess(np.abs(drums[seam - 4000:seam + 4000]).max(), 0.01)

    def test_loud_parts_are_lowered_together_and_silence_is_refused(self):
        path, _, _ = self.band(name="quiet.wav")
        sound, rate = soundfile.read(path)
        loud = os.path.join(self.tmp, "loud.wav")
        soundfile.write(loud, sound * 3, rate, subtype="FLOAT")
        (melody, drums), files = self.parts(loud)
        lowered = files["melody"]["props"]["lowered_db"]
        self.assertGreater(lowered, 0)
        self.assertEqual(lowered, files["drums"]["props"]["lowered_db"])
        self.assertLess(np.abs((melody + drums) * 10 ** (lowered / 20) - sound * 3).max(), 0.01)
        self.assertIn("silent", self.parts(self.recording("none.wav", [0] * 9000))[0])
        short, _ = self.parts(self.recording("click.wav", self.note(440, 0.03)))
        self.assertEqual(len(short[0]), 661)


RATE = 16000


def talk(seconds, seed):
    """Speech that never says the same thing twice in the same way: short cuts at changing speeds, with pauses."""
    voice, rng, parts, length = soundfile.read(SPEECH, dtype="float32")[0], np.random.default_rng(seed), [], 0
    while length < seconds * RATE:
        size = int(rng.uniform(0.3, 1.2) * RATE)
        cut = voice[(start := rng.integers(len(voice) - size)):start + size]
        cut = np.interp(np.arange(0, size - 1, rng.uniform(0.8, 1.25)), np.arange(size), cut)
        parts += [cut * np.hanning(len(cut)) ** 0.1, np.zeros(int(rng.exponential(0.2) * RATE))]
        length += len(parts[-2]) + len(parts[-1])
    return np.concatenate(parts)[:int(seconds * RATE)].astype(np.float32)


def heard(scene, start, speed, seconds, seed=1):
    """What a camera across the room records of the scene, from a moment on and by its own clock."""
    rng = np.random.default_rng(seed)
    at = (start + speed * np.arange(int(seconds * RATE)) / RATE) * RATE
    sound = np.interp(at, np.arange(len(scene)), scene, left=0, right=0)
    echo = rng.normal(size=RATE // 2) * 10 ** (-3 * np.arange(RATE // 2) / (RATE // 2))
    echo *= 1.5 / np.sqrt((echo ** 2).sum())
    echo[0] = 1
    size = len(sound) + len(echo)
    sound = np.fft.irfft(np.fft.rfft(sound, size) * np.fft.rfft(echo, size), size)[:len(sound)]
    return (0.3 * (sound + rng.normal(size=len(sound)) * sound.std() * 0.3)).astype(np.float32)


class TagTests(unittest.TestCase):
    """Title, artist and album of a recording belong to what is made from it."""
    TAGS = {"title": "\u062f\u0631\u06cc\u0627 caf\u00e9", "artist": "Sara", "album": "Live"}
    MADE = {"audio.edit.loop": {}, "audio.edit.fit-length": {"length": 16, "ending": "song", "keep_start": 0, "keep_end": 0}, "audio.restore.de-ess": {}, "audio.restore.declip": {},
            "audio.separate.melody-drums": {"format": "flac"}, "audio.mix.match-room": {}}

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.addClassCleanup(shutil.rmtree, cls.tmp, ignore_errors=True)
        at = np.arange(24 * RATE) / RATE
        beat = np.exp(-30 * (at % 0.5)) * np.sin(2 * np.pi * np.where((at // 0.5) % 4, 120, 200) * (at % 0.5))
        notes = np.sin(2 * np.pi * np.array([220, 262, 330, 294])[(at // 2).astype(int) % 4] * at)
        cls.song, cls.short = os.path.join(cls.tmp, "song.wav"), os.path.join(cls.tmp, "short.wav")
        for path, seconds in ((cls.song, 24), (cls.short, 5)):
            soundfile.write(path, (0.6 * beat + 0.1 * notes)[:seconds * RATE], RATE, subtype="PCM_24")

    def tagged(self, plain, ext, codec):
        path = f"{plain[:-4]}-tags.{ext}"
        subprocess.run([FFMPEG, "-v", "error", "-y", "-i", plain, "-c:a", codec,
                        *(arg for tag in self.TAGS.items() for arg in ("-metadata", "=".join(tag))), path], check=True)
        return path

    def sounds(self, *jobs):
        """For each utility and recording, the sound files that are made."""
        speech = os.path.join(os.path.dirname(WAV), "speech.flac")
        requests = [{"jsonrpc": "2.0", "id": n, "method": "invoke", "params": {
            "capability": f"{cap}@1", "settings": self.MADE[cap], "output_dir": tempfile.mkdtemp(dir=self.tmp),
            "inputs": {"audio": {"path": path}, "reference": {"path": speech}}}} for n, (cap, path) in enumerate(jobs)]
        done = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input="".join(json.dumps(r) + "\n" for r in requests),
                              capture_output=True, text=True, encoding="utf-8")
        found = []
        for request, line in zip(requests, done.stdout.splitlines(), strict=True):
            reply = json.loads(line)
            self.assertIn("result", reply, reply)
            outputs = reply["result"]["outputs"].values()
            self.assertEqual(sorted(os.listdir(request["params"]["output_dir"])),      # nothing is left behind
                             sorted(os.path.basename(one["path"]) for one in outputs))
            found.append([one["path"] for one in outputs if one["format"] in ("wav", "flac")])
        return found

    def read_tags(self, path):
        text = subprocess.run([FFMPEG, "-v", "error", "-i", path, "-f", "ffmetadata", "-"], capture_output=True).stdout.decode("utf-8")
        found = {key.lower(): value for key, _, value in (line.partition("=") for line in text.splitlines())}
        return {key: found.get(key) for key in self.TAGS}

    def test_stems_keep_the_title_without_the_original_loudness(self):
        import adapter

        with tempfile.TemporaryDirectory() as folder:
            source = os.path.join(folder, "song.flac")
            subprocess.run([FFMPEG, "-v", "error", "-i", self.short, "-metadata", "title=Song",
                            "-metadata", "REPLAYGAIN_TRACK_GAIN=-9.00 dB", "-metadata", "R128_TRACK_GAIN=800",
                            source], check=True)
            stem = os.path.join(folder, "drums.flac")
            soundfile.write(stem, np.zeros(RATE), RATE)
            other = os.path.join(folder, "drums-tagged.flac")
            shutil.copyfile(source, other)
            adapter._keep_tags(source, {"drums": {"path": stem, "format": "flac"}})
            self.assertEqual(self.read_tags(stem)["title"], "Song")
            with open(other, "rb") as saved, open(source, "rb") as original:
                self.assertEqual(saved.read(), original.read())
            text = subprocess.run([FFMPEG, "-v", "error", "-i", stem, "-f", "ffmetadata", "-"],
                                  capture_output=True, check=True).stdout.lower()
            self.assertNotIn(b"replaygain_track_gain=", text)
            self.assertNotIn(b"r128_track_gain=", text)

    def test_what_is_made_from_a_recording_keeps_its_tags(self):
        jobs = []
        for cap in self.MADE:
            plain = self.song if cap == "audio.edit.fit-length" else self.short     # only that one needs a whole song
            jobs += [(cap, self.tagged(plain, "wav", "pcm_s24le")), (cap, plain)]
        found = self.sounds(*jobs)
        for cap, made, plain in zip(self.MADE, found[::2], found[1::2]):
            with self.subTest(cap):
                self.assertEqual(len(made), 2 if cap == "audio.separate.melody-drums" else 1)
                for path, other in zip(made, plain):
                    self.assertEqual(self.read_tags(path), self.TAGS)
                    self.assertEqual(soundfile.info(path).subtype, "PCM_24")
                    self.assertTrue(np.array_equal(soundfile.read(path, dtype="int32")[0], soundfile.read(other, dtype="int32")[0]))

    def test_tags_are_found_in_every_kind_of_file(self):
        kinds = (("flac", "flac"), ("mp3", "libmp3lame"), ("m4a", "aac"), ("ogg", "libvorbis"), ("opus", "libopus"))
        found = self.sounds(*(("audio.restore.de-ess", self.tagged(self.short, *kind)) for kind in kinds))
        for (ext, _), (path,) in zip(kinds, found):
            with self.subTest(ext):
                self.assertEqual(self.read_tags(path), self.TAGS)


class MicSyncTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def file(self, name):
        return os.path.join(self.tmp, name)

    def sound(self, name, samples):
        soundfile.write(self.file(name), samples, RATE, subtype="FLOAT")
        return self.file(name)

    def video(self, samples, *before_sound, name="take.mp4", codec=("-c:v", "libx264", "-c:a", "aac")):
        sound = self.sound("camera.wav", samples)
        subprocess.run([FFMPEG, "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=s=64x36:r=10:d={len(samples) / RATE}",
                        *before_sound, "-i", sound, *codec, self.file(name)], check=True, capture_output=True)
        return self.file(name)

    def sync(self, video, audio, **settings):
        out = tempfile.mkdtemp(dir=self.tmp)
        settings = {"camera_volume": 0, "gaps": "camera", "nudge": 0, "bitrate": "192k", **settings}
        outputs = mic_sync.sync(video, audio, settings, out)
        with open(outputs["report"]["path"], encoding="utf-8") as f:
            return outputs["video"], json.load(f)

    def refused(self, video, audio, **settings):
        with self.assertRaises(mic_sync.Stop) as caught:
            self.sync(video, audio, **settings)
        return caught.exception.code

    def listen(self, video):
        out = self.file("listen.wav")
        subprocess.run([FFMPEG, "-v", "error", "-y", "-i", video["path"], "-ar", str(RATE), "-c:a", "pcm_f32le", out],
                       check=True, capture_output=True)
        both = soundfile.read(out, dtype="float32")[0]
        self.assertLess(np.abs(both[:, 0] - both[:, 1]).max(), 0.02)
        return both[:, 0]

    def assertPlaced(self, sound, scene, start, speed=1.0, at=(5, 15)):
        """The finished track holds the recording itself, at the right time, to a tenth of a millisecond."""
        for t in at:
            late, clear = mic_sync._peak(mic_sync._match(sound[t * RATE:(t + 4) * RATE], scene, start + speed * t, speed))
            self.assertLess(abs(late), 1e-4)
            self.assertGreater(clear, 100)

    def test_recording_is_lined_up_and_its_drift_is_taken_out(self):
        scene = talk(150, 1)
        video, report = self.sync(self.video(heard(scene, 12.345, 1.0001, 120)), self.sound("mic.wav", scene))
        self.assertAlmostEqual(report["recording_starts_at_seconds"], -12.345 / 1.0001, delta=0.001)
        self.assertAlmostEqual(report["drift_ms_per_hour"], 360, delta=15)
        self.assertEqual(report["covered_seconds"], [0, 120])
        self.assertAlmostEqual(video["props"]["duration"], 120, delta=0.05)
        self.assertPlaced(self.listen(video), scene, 12.345, 1.0001, at=(1, 60, 115))

    def test_camera_fills_what_the_recording_missed(self):
        scene = talk(60, 2)
        camera, mic = self.video(heard(scene, 0, 1, 60)), self.sound("mic.wav", scene[15 * RATE:45 * RATE])
        video, report = self.sync(camera, mic)
        self.assertAlmostEqual(report["recording_starts_at_seconds"], 15, delta=0.001)
        self.assertAlmostEqual(report["covered_seconds"][1], 45, delta=0.001)
        sound = self.listen(video)
        self.assertPlaced(sound, scene, 0, at=(18, 38))
        levels = [float(np.sqrt((sound[a * RATE:b * RATE] ** 2).mean())) for a, b in ((1, 14), (16, 44), (46, 59))]
        self.assertLess(max(levels) / min(levels), 1.6)       # no jump in loudness where one takes over from the other
        silent = self.listen(self.sync(camera, mic, gaps="silence")[0])
        self.assertLess(np.abs(silent[:14 * RATE]).max(), 1e-3)
        self.assertLess(np.abs(silent[46 * RATE:59 * RATE]).max(), 1e-3)

    def test_sound_that_starts_after_the_picture_keeps_its_place(self):
        scene = talk(40, 3)
        video, report = self.sync(self.video(heard(scene, 4, 1, 25), "-itsoffset", "1.3"), self.sound("mic.wav", scene))
        self.assertAlmostEqual(report["recording_starts_at_seconds"], -2.7, delta=0.002)

    def test_report_stops_with_the_picture_when_sound_runs_longer(self):
        scene = talk(16, 1)
        mic = self.sound("mic.wav", scene)
        video = self.file("long-sound.mp4")
        subprocess.run([FFMPEG, "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=64x36:r=10:d=10",
                        "-i", mic, "-c:v", "libx264", "-c:a", "aac", video], check=True, capture_output=True)
        _, report = self.sync(video, mic)
        self.assertAlmostEqual(report["video_seconds"], 10, delta=0.05)
        self.assertAlmostEqual(report["covered_seconds"][1], 10, delta=0.05)

    def test_nudge_and_camera_volume(self):
        scene = talk(40, 4)
        camera, mic = self.video(heard(scene, 5, 1, 25)), self.sound("mic.wav", scene)
        moved, report = self.sync(camera, mic, nudge=0.2)
        self.assertAlmostEqual(report["recording_starts_at_seconds"], -4.8, delta=0.001)
        self.assertPlaced(self.listen(moved), scene, 4.8)
        alone, both = self.listen(self.sync(camera, mic)[0]), self.listen(self.sync(camera, mic, camera_volume=0.5)[0])
        self.assertGreater(both.std(), 1.03 * alone.std())
        self.assertLessEqual(np.abs(both).max(), 1.05)

    def test_mono_recording_keeps_its_level_in_both_ears(self):
        scene = talk(30, 5)
        video, _ = self.sync(self.video(heard(scene, 3, 1, 20)), self.sound("mic.wav", scene))
        self.assertAlmostEqual(self.listen(video).std() / scene[3 * RATE:23 * RATE].std(), 1, delta=0.05)

    def test_same_files_give_the_same_video_and_other_formats_work(self):
        scene = talk(30, 6)
        camera = self.video(heard(scene, 3, 1, 20), name="take.webm", codec=("-c:v", "libvpx", "-c:a", "libopus"))
        mic = self.sound("mic.wav", scene)
        first, _ = self.sync(camera, mic)
        with open(first["path"], "rb") as a, open(self.sync(camera, mic)[0]["path"], "rb") as b:
            self.assertEqual(a.read(), b.read())
        self.assertPlaced(self.listen(first), scene, 3, at=(5, 14))

    def test_files_that_cannot_be_matched_are_refused(self):
        scene = talk(60, 7)
        camera = self.video(heard(scene, 0, 1, 50))
        paused = np.concatenate([scene[:25 * RATE], scene[33 * RATE:]])
        self.assertEqual(self.refused(camera, self.sound("a.wav", paused)), "audio.sync-broken")
        noise = np.random.default_rng(99).normal(size=40 * RATE).astype(np.float32) * 0.1
        self.assertEqual(self.refused(camera, self.sound("b.wav", noise)), "audio.sync-no-match")
        self.assertEqual(self.refused(camera, self.sound("c.wav", np.zeros(20 * RATE, np.float32))), "audio.sync-silent")
        self.assertEqual(self.refused(camera, self.sound("d.wav", scene[:RATE])), "audio.sync-too-short")
        self.assertEqual(self.refused(self.sound("e.wav", scene), self.sound("f.wav", scene)), "video.no-picture")
        mute = self.file("mute.mp4")
        subprocess.run([FFMPEG, "-v", "error", "-i", camera, "-an", "-c", "copy", mute], check=True, capture_output=True)
        self.assertEqual(self.refused(mute, self.sound("g.wav", scene)), "video.no-sound")
        self.assertEqual(self.refused(camera, mute), "audio.no-sound")

    def test_music_that_repeats_itself_is_refused(self):
        loop = talk(4, 8)
        camera = self.video(heard(np.tile(loop, 10), 9, 1, 12))
        self.assertEqual(self.refused(camera, self.sound("mic.wav", np.tile(loop, 10))), "audio.sync-repeats")

    def test_errors_and_results_reach_the_caller(self):
        scene = talk(20, 9)
        params = {"capability": "video.audio.sync@1", "output_dir": self.tmp,
                  "settings": {"camera_volume": 0, "gaps": "camera", "nudge": 0, "bitrate": "128k"},
                  "inputs": {"video": {"path": self.video(heard(scene, 2, 1, 15))},
                             "audio": {"path": self.sound("mic.wav", scene)}}}
        wrong = {**params, "inputs": {**params["inputs"], "video": params["inputs"]["audio"]}}
        lines = "".join(json.dumps({"jsonrpc": "2.0", "id": n, "method": "invoke", "params": p}) + "\n"
                        for n, p in enumerate((params, wrong)))
        done = subprocess.run([sys.executable, "-I", ADAPTER], input=lines, capture_output=True, text=True, encoding="utf-8")
        good, bad = (json.loads(line) for line in done.stdout.splitlines())
        self.assertEqual(list(good["result"]["outputs"]), ["video", "report"])
        self.assertEqual(bad["error"]["data"]["code"], "video.no-picture")


sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_segments import AudioSegmentsTests  # noqa: E402, F401



class DynamicRangeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="cw-librosa-dr-")
        self.counter = 0

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _invoke(self, path, settings=None):
        self.counter += 1
        out_dir = os.path.join(self.tmp, f"out-{self.counter}")
        os.makedirs(out_dir, exist_ok=True)
        req = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "invoke",
            "params": {
                "capability": "audio.analyze.dynamic-range@1",
                "inputs": {"audio": {"path": path}},
                "settings": settings or {},
                "output_dir": out_dir,
            },
        }
        proc = subprocess.run(
            [sys.executable, "-I", "-X", "utf8", ADAPTER],
            input=json.dumps(req) + "\n",
            text=True,
            capture_output=True,
            check=True,
        )
        return json.loads(proc.stdout.strip())

    def _report(self, path, settings=None):
        resp = self._invoke(path, settings)
        self.assertIn("result", resp, resp)
        out = resp["result"]["outputs"]["report"]
        with open(out["path"], encoding="utf-8") as f:
            return json.load(f), out["props"], out["path"]

    def _write_wav(self, name, data, rate=22050):
        path = os.path.join(self.tmp, name)
        soundfile.write(path, np.asarray(data, dtype=np.float32), rate, subtype="FLOAT")
        return path

    def test_pure_sine_wave_matches_theoretical_crest_and_dr(self):
        rate = 22050
        t = np.arange(rate * 6) / rate
        sine = 0.5 * np.sin(2 * np.pi * 440 * t)
        path = self._write_wav("sine.wav", sine, rate)
        report, props, _ = self._report(path)
        self.assertFalse(report["is_silent"])
        self.assertAlmostEqual(report["peak_dbfs"], -6.02, delta=0.1)
        self.assertAlmostEqual(report["crest_db"], 3.01, delta=0.1)
        # DR meters count the RMS of a sine as equal to its peak, so a steady tone scores 0.
        self.assertAlmostEqual(report["dr_score"], 0.0, delta=0.15)
        self.assertEqual(report["dr_rating"], "heavily_compressed")
        self.assertEqual(props["dr_score"], report["dr_score"])

    def test_short_square_wave_can_score_below_zero(self):
        # With a sine as the 0 dB reference, a square wave has 3 dB more power.
        square = np.tile([0.5] * 25 + [-0.5] * 25, 441)
        report, _, _ = self._report(self._write_wav("square.wav", square))
        self.assertAlmostEqual(report["dr_score"], -3.01, delta=0.01)
        self.assertAlmostEqual(report["crest_db"], 0.0, delta=0.01)
        self.assertEqual(report["dr_rating"], "heavily_compressed")

    def test_dynamic_recording_scores_much_higher_than_brickwall_limited(self):
        rate = 22050
        rng = np.random.default_rng(7)
        t = np.arange(rate * 9) / rate
        # Dynamic: quiet bed with short loud percussive transients
        dynamic = 0.04 * np.sin(2 * np.pi * 220 * t)
        for sec in range(0, 9):
            start = sec * rate + 2000
            burst = np.exp(-np.arange(1200) / 180) * np.sin(2 * np.pi * 880 * np.arange(1200) / rate)
            dynamic[start:start + 1200] += 0.8 * burst
        # Heavily limited / square-ish loudness
        limited = np.clip(0.95 * np.tanh(8.0 * np.sin(2 * np.pi * 220 * t) + 0.1 * rng.normal(size=len(t))), -0.95, 0.95)

        rep_dyn, _, _ = self._report(self._write_wav("dynamic.wav", dynamic, rate))
        rep_lim, _, _ = self._report(self._write_wav("limited.wav", limited, rate))

        self.assertGreater(rep_dyn["dr_score"], 12.0)
        self.assertIn(rep_dyn["dr_rating"], ("dynamic", "very_dynamic"))
        self.assertLess(rep_lim["dr_score"], 4.0)
        self.assertEqual(rep_lim["dr_rating"], "heavily_compressed")
        self.assertTrue(any("Heavily compressed" in w for w in rep_lim["warnings"]))

    def test_sound_only_in_the_last_partial_window(self):
        rate = 22050
        samples = np.zeros(3 * rate + rate // 5)
        samples[-rate // 10:] = 0.6
        path = self._write_wav("tail.wav", samples, rate)
        report, _, _ = self._report(path, {"include_timeline": True})
        self.assertFalse(report["is_silent"])
        self.assertNotEqual(report["dr_rating"], "silent")
        self.assertTrue(report["timeline"][-1]["active"])
        self.assertAlmostEqual(report["timeline"][-1]["time_sec"], 0.2)
        self.assertEqual(report["timeline"][-1]["peak_dbfs"], report["peak_dbfs"])

    def test_stereo_per_channel_imbalance_and_timeline(self):
        rate = 22050
        t = np.arange(rate * 6) / rate
        left = 0.5 * np.sin(2 * np.pi * 330 * t)
        right = 0.125 * np.sin(2 * np.pi * 330 * t)  # ~12 dB quieter
        path = self._write_wav("stereo.wav", np.column_stack([left, right]), rate)

        report, _, _ = self._report(path, {"window_sec": 2.0, "hop_sec": 1.0, "include_timeline": True})
        self.assertEqual(report["channels"], 2)
        self.assertEqual(len(report["per_channel"]), 2)
        self.assertAlmostEqual(report["channel_imbalance_db"], 12.04, delta=0.2)
        self.assertTrue(any("imbalance" in w for w in report["warnings"]))
        self.assertIn("timeline", report)
        self.assertEqual(len(report["timeline"]), report["window_count"])
        self.assertGreaterEqual(len(report["timeline"]), 5)

        report_no_ch, _, _ = self._report(path, {"per_channel": False})
        self.assertNotIn("per_channel", report_no_ch)

    def test_inter_sample_true_peak_warning(self):
        # High-frequency full-scale signal with phase offset produces inter-sample true peak > 0 dBTP
        rate = 44100
        n = rate * 2
        idx = np.arange(n)
        # Nyquist/2 cosine shifted by pi/4: samples hit +/-0.7071, scaled to +/-0.98 -> true peak ~1.38 (> +2 dBTP)
        sig = 0.98 * np.cos(0.5 * np.pi * idx + np.pi / 4.0) / math.cos(np.pi / 4.0)
        sig = np.clip(sig, -0.98, 0.98)
        path = self._write_wav("isp.wav", sig, rate)
        report, _, _ = self._report(path, {"window_sec": 1.0, "hop_sec": 0.5})
        self.assertLess(report["peak_dbfs"], 0.0)
        self.assertGreater(report["true_peak_dbtp"], 0.0)
        self.assertTrue(report["inter_sample_clipping"])
        self.assertTrue(any("True peak exceeds 0 dBFS" in w for w in report["warnings"]))

    def test_silence_short_clip_and_determinism(self):
        silent_path = self._write_wav("silent.wav", np.zeros(22050 * 2))
        rep_silent, _, _ = self._report(silent_path)
        self.assertTrue(rep_silent["is_silent"])
        self.assertIsNone(rep_silent["dr_score"])
        self.assertEqual(rep_silent["dr_rating"], "silent")
        self.assertTrue(any("silent" in w.lower() for w in rep_silent["warnings"]))

        short_path = self._write_wav("short.wav", 0.4 * np.sin(2 * np.pi * 440 * np.arange(11025) / 22050))
        rep_short, _, p1 = self._report(short_path, {"window_sec": 3.0, "hop_sec": 1.0})
        _, _, p2 = self._report(short_path, {"window_sec": 3.0, "hop_sec": 1.0})
        self.assertTrue(any("shorter than window_sec" in w for w in rep_short["warnings"]))
        with open(p1, "rb") as f1, open(p2, "rb") as f2:
            self.assertEqual(f1.read(), f2.read())

    def test_invalid_hop_greater_than_window_returns_fix(self):
        resp = self._invoke(WAV, {"window_sec": 1.0, "hop_sec": 2.0})
        self.assertIn("error", resp)
        self.assertEqual(resp["error"]["data"]["code"], "setting.invalid")
        self.assertIn("hop_sec", resp["error"]["data"]["fix"])


if __name__ == "__main__":
    unittest.main()
