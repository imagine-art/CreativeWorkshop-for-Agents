import json
from fractions import Fraction
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_multicam_render import FFMPEG, SETTINGS, make_camera
from test_multicam_clock import RATE, source
import numpy as np

from multicam import assigned_channels, invoke
from multicam_media import inspect, render_sound
from multicam_speakers import separate, speaker_error, speaker_proposals


class SpeakerTests(unittest.TestCase):
    def test_known_speaking_turns_and_recorder_channels_mix_into_both_ears(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            seconds = 24
            turns = np.repeat(np.array([0, 1, 0, 1]), 6 * RATE)
            primary = source(seconds, 14)
            floor = 0.002 * source(seconds, 82)
            tracks = np.column_stack([np.where(turns == i, primary, 0.06 * primary) + floor
                                      for i in range(2)]).astype("<f4")
            stereo, mono = root / "stereo.f32", root / "mono.f32"
            tracks.tofile(stereo)
            tracks.mean(axis=1).astype("<f4").tofile(mono)
            recording = root / "recorder.wav"
            subprocess.run([FFMPEG, "-v", "error", "-y", "-f", "f32le", "-ar", str(RATE),
                            "-ac", "2", "-i", str(stereo), "-c:a", "pcm_f32le", str(recording)],
                           check=True, capture_output=True)
            angles = ["host", "guest"]
            manifest = {"version": 1, "angles": [{"id": angle, "clips": [angle + ".mp4"]} for angle in angles],
                        "speakers": [{"id": angle, "angle": angle,
                                      "source": {"type": "external", "channel": i + 1}}
                                     for i, angle in enumerate(angles)]}
            archive = root / "cameras.zip"
            with zipfile.ZipFile(archive, "w") as zipped:
                zipped.writestr("cameras.json", json.dumps(manifest))
                for angle, color in zip(angles, ("red", "blue")):
                    camera = root / (angle + ".mp4")
                    make_camera(camera, mono, "96x64", "24", color, seconds)
                    zipped.write(camera, camera.name)
            out = root / "out"
            out.mkdir()
            answer = invoke({"cameras": {"path": archive}, "audio": {"path": recording}}, SETTINGS, out)
            report = json.loads(Path(answer["cut_list"]["path"]).read_text(encoding="utf-8"))
            self.assertEqual(report["switch"], "speaker")
            self.assertTrue(report["main_sound_channels_mixed_to_both_ears"])
            self.assertTrue(all(row["median_separation_db"] > 6 for row in report["speaker_separation"]["speakers"]))
            predicted = []
            for cut, next_at in zip(report["cuts"], [cut["frame"] for cut in report["cuts"][1:]] + [report["frames"]]):
                predicted.extend([angles.index(cut["angle"])] * (next_at - cut["frame"]))
            positions = (report["output_range_seconds"][0] + np.arange(report["frames"]) / 24) * RATE
            truth = turns[np.clip(positions.astype(int), 0, len(turns) - 1)]
            accuracy = float(np.mean(truth == predicted))
            print(f"Speaker fixture: {accuracy:.2%} ({np.count_nonzero(truth == predicted)}/{len(truth)} frames)",
                  flush=True)
            self.assertGreaterEqual(accuracy, 0.95)
            decoded = subprocess.run([FFMPEG, "-v", "error", "-i", answer["video"]["path"], "-vn",
                                      "-f", "f32le", "-"], capture_output=True, check=True)
            samples = np.frombuffer(decoded.stdout, "<f4").reshape(-1, 2)
            self.assertLess(float(np.max(np.abs(samples))), 1)
            np.testing.assert_allclose(samples[:, 0], samples[:, 1], atol=0.005)
            self.assertGreater(float(np.std(samples[:RATE])), 0.001)
            self.assertGreater(float(np.std(samples[7 * 48_000:8 * 48_000])), 0.001)

    def test_identical_sources_report_measured_separation(self):
        track = np.tile([0.02, 0.03, 0.04], 50)
        winners, report = separate(["one", "two"], np.stack([track, track]))
        self.assertIsNone(winners)
        self.assertEqual(sum(row["clear_windows"] for row in report["speakers"]), 0)
        self.assertIn("0.0 dB", str(speaker_error(report)))

    def test_loud_hard_panned_channels_do_not_clip(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            phase = np.arange(RATE) * 2 * np.pi * 440 / RATE
            stereo = np.column_stack([1.25 * np.sin(phase), 1.25 * np.sin(phase)])
            stereo[:RATE // 2, 1] = 0
            stereo[RATE // 2:, 0] = 0
            raw, wave, pcm = (root / filename for filename in ("in.f32", "in.wav", "out.f32"))
            stereo.astype("<f4").tofile(raw)
            subprocess.run([FFMPEG, "-v", "error", "-y", "-f", "f32le", "-ar", str(RATE), "-ac", "2",
                            "-i", str(raw), "-c:a", "pcm_f32le", str(wave)], check=True, capture_output=True)
            media = inspect("recorder", wave, 2, picture=False)
            render_sound(pcm, [media], Fraction(0), Fraction(1), {1, 2})
            output = np.fromfile(pcm, "<f4").reshape(-1, 2)
            self.assertEqual(output.shape, (48_000, 2))
            np.testing.assert_array_equal(output[:, 0], output[:, 1])
            for half in np.array_split(output[:, 0], 2):
                self.assertGreater(float(np.max(np.abs(half))), 0.45)
                self.assertLess(float(np.max(np.abs(half))), 1)

    def test_only_the_assigned_microphones_are_mixed(self):
        speakers = [{"id": name, "angle": name, "source": {"type": "external", "channel": channel}}
                    for name, channel in (("host", 1), ("guest", 3))]
        self.assertEqual(assigned_channels(speakers, "external"), {1, 3})
        self.assertEqual(assigned_channels(speakers, "camera"), set())
        self.assertEqual(assigned_channels(speakers[:1], "external"), set())
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            seconds = np.arange(48_000) / 48_000
            # Host, an unassigned room microphone, guest: each has its own pitch.
            tones = np.column_stack([0.2 * np.sin(2 * np.pi * pitch * seconds) for pitch in (400, 1000, 1700)])
            raw, wave, pcm = (root / filename for filename in ("in.f32", "in.wav", "out.f32"))
            tones.astype("<f4").tofile(raw)
            subprocess.run([FFMPEG, "-v", "error", "-y", "-f", "f32le", "-ar", "48000", "-ac", "3",
                            "-i", str(raw), "-c:a", "pcm_f32le", str(wave)], check=True, capture_output=True)
            media = inspect("recorder", wave, 2, picture=False)
            self.assertEqual(media.channels, 3)
            render_sound(pcm, [media], Fraction(0), Fraction(1), assigned_channels(speakers, "external"))
            output = np.fromfile(pcm, "<f4").reshape(-1, 2)
            for ear in output.T:
                level = np.abs(np.fft.rfft(ear)) / 24_000        # one bin per hertz
                self.assertGreater(min(level[400], level[1700]), 0.08)
                self.assertLess(level[1000], 0.001)

    def test_reaction_returns_to_the_speaker_and_zero_disables_it(self):
        winners = np.repeat([0, 1, 0], 120)
        no_reactions = speaker_proposals(winners, ["a", "b"], 24, 3, 0)
        self.assertEqual(no_reactions, [(0, "a"), (288, "b"), (576, "a")])
        reactions = speaker_proposals(winners, ["a", "b"], 24, 3, 1)
        self.assertEqual(reactions, [(0, "a"), (72, "b"), (144, "a"), (288, "b"),
                                     (360, "a"), (432, "b"), (576, "a")])


if __name__ == "__main__":
    unittest.main()
