"""Provider tests for FFmpeg adapter, run inside its own isolated environment.

    .cw/envs/ffmpeg/bin/python -I providers/ffmpeg/tests/test_adapter.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import wave

import imageio_ffmpeg

ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()


class FFmpegAdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.video = os.path.join(cls.tmp, "clip.mp4")
        cls.audio = os.path.join(cls.tmp, "tone.wav")
        cls.srt = os.path.join(cls.tmp, "sub.srt")
        cls.spec = os.path.join(cls.tmp, "tone.json")

        subprocess.run([
            FFMPEG, "-hide_banner", "-y", "-nostdin",
            "-f", "lavfi", "-i", "testsrc2=size=160x120:rate=15:duration=2",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000:duration=2",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-shortest", cls.video,
        ], check=True, capture_output=True)

        subprocess.run([
            FFMPEG, "-hide_banner", "-y", "-nostdin",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000:duration=0.7",
            "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono:d=0.6",
            "-f", "lavfi", "-i", "sine=frequency=660:sample_rate=16000:duration=0.7",
            "-filter_complex", "[0:a][1:a][2:a]concat=n=3:v=0:a=1[a]",
            "-map", "[a]", "-c:a", "pcm_s16le", cls.audio,
        ], check=True, capture_output=True)

        with open(cls.srt, "w", encoding="utf-8") as f:
            f.write("1\n00:00:00,100 --> 00:00:01,500\nHello world\n")
        with open(cls.spec, "w", encoding="utf-8") as f:
            json.dump({"waveform": "sine", "frequency": 523.25, "duration": 0.5}, f)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def call(self, *requests):
        lines = "".join(json.dumps({"jsonrpc": "2.0", "id": i, **r}) + "\n" for i, r in enumerate(requests))
        env = {**os.environ, "PYTHONUTF8": "1"}
        out = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=lines, capture_output=True, text=True,
                             encoding="utf-8", env=env).stdout
        return [json.loads(line) for line in out.splitlines()]

    def invoke(self, cap, port, path, settings=None):
        out_dir = tempfile.mkdtemp(dir=self.tmp)
        fmt = os.path.splitext(path)[1].lstrip(".")
        return self.call({"method": "invoke", "params": {
            "capability": cap, "settings": settings or {},
            "inputs": {port: {"path": path, "format": fmt}},
            "output_dir": out_dir,
        }})[0]

    def test_describe_reports_56_bindings(self):
        res = self.call({"method": "describe"})[0]["result"]
        self.assertEqual(res["provider"], "ffmpeg")
        self.assertEqual(len(res["bindings"]), 56)

    def test_video_to_gif_and_thumbnail_and_audio_extract(self):
        gif = self.invoke("video.format.to-animation@1", "video", self.video, {"format": "gif", "fps": 8, "width": 120})
        self.assertIn("result", gif)
        self.assertTrue(os.path.getsize(gif["result"]["outputs"]["image"]["path"]) > 100)

        thumb = self.invoke("video.frames.thumbnail@1", "video", self.video, {"time": 0.5, "width": 80})
        self.assertEqual(thumb["result"]["outputs"]["image"]["props"]["width"], 80)

        wav = self.invoke("video.audio.extract@1", "video", self.video, {"format": "mp3"})
        self.assertEqual(wav["result"]["outputs"]["audio"]["format"], "mp3")

        muted = self.invoke("video.audio.mute@1", "video", self.video)
        self.assertFalse(muted["result"]["outputs"]["video"]["props"]["has_audio"])

    def test_video_reframe_and_trim_and_rotate(self):
        reframed = self.invoke("video.transform.reframe@1", "video", self.video,
                               {"aspect": "9:16", "mode": "blur", "width": 180})
        props = reframed["result"]["outputs"]["video"]["props"]
        self.assertEqual((props["width"], props["height"]), (180, 320))

        trimmed = self.invoke("video.timeline.trim@1", "video", self.video, {"start": 0.0, "end": 0.8})
        self.assertLess(trimmed["result"]["outputs"]["video"]["props"]["duration"], 1.3)

        rot = self.invoke("video.transform.rotate@1", "video", self.video, {"mode": "cw90"})
        rprops = rot["result"]["outputs"]["video"]["props"]
        self.assertEqual((rprops["width"], rprops["height"]), (120, 160))

    def test_contact_sheet_samples_the_whole_video(self):
        video = os.path.join(self.tmp, "long.mp4")
        subprocess.run([FFMPEG, "-f", "lavfi", "-i", "color=black:s=32x32:r=1:d=60",
                        "-vf", "negate=enable='gte(t,30)'", video], check=True, capture_output=True)
        res = self.invoke("video.frames.contact-sheet@1", "video", video, {"columns": 2, "rows": 1, "tile_width": 32})
        image = res["result"]["outputs"]["image"]["path"]
        pixels = subprocess.check_output([FFMPEG, "-v", "error", "-i", image, "-f", "rawvideo", "-pix_fmt", "gray", "-"])
        self.assertLess(pixels[0], 10)
        self.assertGreater(pixels[-1], 245)

    def test_short_clip_still_produces_a_preview_frame(self):
        res = self.invoke("video.frames.extract@1", "video", self.video, {"fps": 0.1})
        self.assertEqual(res["result"]["outputs"]["archive"]["props"]["count"], 1)

    def test_image_overlay_keeps_all_video_frames(self):
        thumb = self.invoke("video.frames.thumbnail@1", "video", self.video, {"time": 0.5, "width": 80})
        still = thumb["result"]["outputs"]["image"]["path"]
        res = self.invoke("video.composite.overlay@1", "video", self.video, {"overlay_path": still})
        video = res["result"]["outputs"]["video"]["path"]
        pixels = subprocess.check_output([FFMPEG, "-v", "error", "-i", video, "-an", "-f", "rawvideo",
                                          "-pix_fmt", "gray", "-"])
        self.assertEqual(len(pixels), 160 * 120 * 30)

    def test_concat_preserves_sound_after_a_silent_clip(self):
        muted = self.invoke("video.audio.mute@1", "video", self.video)["result"]["outputs"]["video"]["path"]
        res = self.invoke("video.timeline.concat@1", "video", muted, {"extra_videos": self.video})
        video = res["result"]["outputs"]["video"]["path"]
        samples = subprocess.check_output([FFMPEG, "-v", "error", "-i", video, "-vn", "-f", "u8",
                                           "-ar", "8000", "-ac", "1", "-"])
        self.assertEqual(max(samples[:8000]), 128)
        self.assertGreater(max(samples[20000:]), 130)

    def test_crossfade_cannot_exceed_a_clip(self):
        bad = self.invoke("audio.edit.concat@1", "audio", self.audio, {"crossfade": 3})
        self.assertIn("crossfade", bad["error"]["message"])
        good = self.invoke("audio.edit.concat@1", "audio", self.audio, {"crossfade": 0.5})
        self.assertAlmostEqual(good["result"]["outputs"]["audio"]["props"]["duration"], 3.5, delta=0.02)

    def test_crossfade_uses_decoded_samples(self):
        clip = os.path.join(self.tmp, "short.wav")
        with wave.open(clip, "wb") as f:
            f.setparams((1, 2, 48000, 0, "NONE", ""))
            f.writeframes(bytes(5952 * 2))
        for seconds, overlap in ((0.122, 5856), (0.124, 5952), (0.0001, 5)):
            with self.subTest(seconds=seconds):
                result = self.invoke("audio.edit.concat@1", "audio", clip, {"crossfade": seconds})
                self.assertIn("result", result)
                with wave.open(result["result"]["outputs"]["audio"]["path"]) as f:
                    self.assertEqual(f.getnframes(), 2 * 5952 - overlap)

    def test_crossfade_rejects_a_shorter_second_clip(self):
        clip = os.path.join(self.tmp, "second.wav")
        with wave.open(clip, "wb") as f:
            f.setparams((1, 2, 48000, 0, "NONE", ""))
            f.writeframes(bytes(6192 * 2))
        bad = self.invoke("audio.edit.concat@1", "audio", self.audio, {"crossfade": 0.13, "extra_audio": clip})
        self.assertIn("error", bad)
        self.assertIn("crossfade", bad["error"]["message"])

    def test_titles_and_late_subtitle_cues_render_literal_text(self):
        blank = os.path.join(self.tmp, "black.mp4")
        subprocess.run([FFMPEG, "-f", "lavfi", "-i", "color=black:s=160x120:d=2", blank],
                       check=True, capture_output=True)
        text = "It's: 100%"
        subtitles = os.path.join(self.tmp, "late.srt")
        with open(subtitles, "w", encoding="utf-8") as f:
            for i in range(80):
                f.write(f"{i+1}\n00:00:00,000 --> 00:00:00,050\nEarly\n\n")
            f.write(f"81\n00:00:01,000 --> 00:00:01,950\n{text}\n")
        for cap, settings in (("video.composite.text-overlay@1", {"text": text}),
                              ("video.subtitle.burn-in@1", {"subtitles_path": subtitles})):
            with self.subTest(cap=cap):
                res = self.invoke(cap, "video", blank, settings)
                video = res["result"]["outputs"]["video"]["path"]
                pixels = subprocess.check_output([FFMPEG, "-v", "error", "-ss", "1.5", "-i", video,
                                                  "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "gray", "-"])
                self.assertGreater(max(pixels), 200)

    def test_audio_analysis_and_processing(self):
        loud = self.invoke("audio.analyze.loudness@1", "audio", self.audio)
        self.assertIn("integrated_lufs", loud["result"]["outputs"]["loudness"]["props"])

        sil = self.invoke("audio.analyze.silence@1", "audio", self.audio, {"threshold_db": -40, "min_duration": 0.25})
        with open(sil["result"]["outputs"]["silences"]["path"], encoding="utf-8") as f:
            sdata = json.load(f)
        self.assertGreaterEqual(sdata["count"], 1)

        wf = self.invoke("audio.analyze.waveform@1", "audio", self.audio, {"width": 320, "height": 120, "color": "#7C5CFF"})
        self.assertEqual((wf["result"]["outputs"]["image"]["props"]["width"],
                          wf["result"]["outputs"]["image"]["props"]["height"]), (320, 120))

        mp3 = self.invoke("audio.format.convert@1", "audio", self.audio, {"format": "mp3", "bitrate": "128k"})
        self.assertEqual(mp3["result"]["outputs"]["audio"]["format"], "mp3")

        tone = self.invoke("audio.synthesize.tone@1", "spec", self.spec,
                           {"waveform": "sine", "frequency": 440, "duration": 0.5, "sample_rate": 16000})
        self.assertTrue(os.path.getsize(tone["result"]["outputs"]["audio"]["path"]) > 1000)

    def test_tone_rejects_out_of_range_spec_and_repeats_noise(self):
        spec = os.path.join(self.tmp, "noise.json")
        with open(spec, "w") as f:
            json.dump({"duration": 0.01}, f)
        bad = self.invoke("audio.synthesize.tone@1", "spec", spec)
        self.assertIn("duration", bad["error"]["message"])
        with open(spec, "w") as f:
            json.dump({"waveform": "pink", "duration": 0.1}, f)
        first, second = [self.invoke("audio.synthesize.tone@1", "spec", spec)["result"]["outputs"]["audio"]["path"]
                         for _ in range(2)]
        with open(first, "rb") as a, open(second, "rb") as b:
            self.assertEqual(a.read(), b.read())

    def test_silence_removal_preserves_short_sounds(self):
        res = self.invoke("audio.edit.remove-silence@1", "audio", self.audio, {"min_duration": 1})
        self.assertAlmostEqual(res["result"]["outputs"]["audio"]["props"]["duration"], 2, delta=0.02)

    def test_spectrogram_size_includes_legend(self):
        res = self.invoke("audio.analyze.spectrogram@1", "audio", self.audio, {"width": 320, "height": 120})
        props = res["result"]["outputs"]["image"]["props"]
        self.assertEqual((props["width"], props["height"]), (320, 120))

    def test_trim_rejects_reversed_times_but_zero_keeps_remainder(self):
        for cap, port, path in (("audio.edit.trim@1", "audio", self.audio), ("video.timeline.trim@1", "video", self.video)):
            bad = self.invoke(cap, port, path, {"start": 1, "end": 0.5})
            self.assertIn("end", bad["error"]["message"])
            good = self.invoke(cap, port, path, {"start": 1, "end": 0})
            self.assertAlmostEqual(good["result"]["outputs"][port]["props"]["duration"], 1, delta=0.1)

    def test_subtitle_convert_and_unsupported_error(self):
        vtt = self.invoke("video.subtitle.convert@1", "subtitle", self.srt, {"format": "vtt"})
        with open(vtt["result"]["outputs"]["subtitle"]["path"], encoding="utf-8") as f:
            self.assertIn("WEBVTT", f.read())

        bad = self.invoke("video.nope@1", "video", self.video)
        self.assertEqual(bad["error"]["data"]["code"], "provider.unsupported")


if __name__ == "__main__":
    unittest.main()
