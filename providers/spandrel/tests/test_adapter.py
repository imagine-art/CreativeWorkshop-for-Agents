"""Runs inside the spandrel environment: python -I providers/spandrel/tests/test_adapter.py"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ADAPTER = os.path.join(HERE, "..", "src", "adapter.py")
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
TEXT = os.path.join(ROOT, "conformance", "fixtures", "image", "text-sample.png")
CLIP = os.path.join(ROOT, "conformance", "fixtures", "video", "clip.mp4")      # 160 x 120, 2 seconds, 15 fps, with sound
sys.path.insert(0, os.path.join(HERE, "..", "src"))

import adapter  # noqa: E402
import video  # noqa: E402


def psnr(a, b):
    return 10 * np.log10(1 / np.mean((np.asarray(a, dtype=np.float64) / 255 - np.asarray(b, dtype=np.float64) / 255) ** 2))


class SpandrelTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def call(self, *requests):
        lines = "".join(json.dumps({"jsonrpc": "2.0", "id": i, **r}) + "\n" for i, r in enumerate(requests))
        env = {**os.environ, "PYTHONUTF8": "1"}
        out = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=lines, capture_output=True, text=True,
                             encoding="utf-8", env=env).stdout
        return [json.loads(line) for line in out.splitlines()]

    def upscale(self, path, **settings):
        return self.call({"method": "invoke", "params": {
            "capability": "image.enhance.upscale@1", "settings": settings,
            "inputs": {"image": {"path": path}}, "output_dir": tempfile.mkdtemp(dir=self.tmp)}})[0]

    def save(self, name, image, **options):
        path = os.path.join(self.tmp, name)
        image.save(path, **options)
        return path

    def upscale_video(self, path, **settings):
        return self.call({"method": "invoke", "params": {
            "capability": "video.enhance.upscale@1", "settings": settings,
            "inputs": {"video": {"path": path}}, "output_dir": tempfile.mkdtemp(dir=self.tmp)}})[0]

    def make_video(self, name, *args):
        path = os.path.join(self.tmp, name)
        subprocess.run([video.ffmpeg(), "-y", "-v", "error", *args, path], check=True)
        return path

    def frames(self, path):
        clip = video.Clip(path)
        return clip, np.stack(list(clip))

    def test_describes_its_two_utilities(self):
        reply = self.call({"method": "describe"})[0]["result"]
        self.assertEqual(reply["bindings"], ["image.enhance.upscale@1", "video.enhance.upscale@1"])

    def test_adds_detail_an_ordinary_resize_cannot(self):
        # Shrink a piece of text to a quarter, then bring it back: the AI must land much closer to the original.
        original = Image.open(TEXT).convert("RGB").crop((0, 0, 192, 120))
        small = self.save("small.png", original.resize((48, 30), Image.Resampling.BOX))
        result = self.upscale(small)["result"]["outputs"]["image"]
        self.assertEqual((result["props"]["width"], result["props"]["height"], result["format"]), (192, 120, "png"))
        with Image.open(result["path"]) as upscaled:
            ai = psnr(upscaled.convert("RGB"), original)
        plain = psnr(Image.open(small).resize((192, 120), Image.Resampling.LANCZOS), original)
        self.assertGreater(ai, plain + 3, f"AI {ai:.1f} dB, ordinary resize {plain:.1f} dB")

    def test_scale_two_and_three_give_exact_sizes(self):
        path = self.save("photo.png", Image.open(TEXT).convert("RGB").crop((0, 0, 30, 20)))
        for scale in (2, 3):
            with self.subTest(scale=scale):
                props = self.upscale(path, scale=scale)["result"]["outputs"]["image"]["props"]
                self.assertEqual((props["width"], props["height"], props["scale"]), (30 * scale, 20 * scale, scale))

    def test_tiles_join_without_seams(self):
        rng = np.random.default_rng(7)
        picture = np.asarray(Image.open(TEXT).convert("RGB").crop((0, 0, 96, 64)), dtype=np.float32) / 255
        picture = np.clip(picture + rng.normal(0, 0.02, picture.shape).astype(np.float32), 0, 1)
        whole = adapter._upscale(picture, tile=10_000)
        tiled = adapter._upscale(picture, tile=40, pad=24)   # 3 x 2 tiles
        self.assertEqual(tiled.shape, (256, 384, 3))
        self.assertLess(float(np.abs(tiled - whole).mean()) * 255, 1.0)

    def test_transparency_keys_become_alpha(self):
        for mode, key in (("RGB", (65, 123, 200)), ("L", 57)):
            with self.subTest(mode=mode):
                original = Image.new(mode, (6, 4), key)
                original.putpixel((0, 0), 0 if mode == "L" else (0, 0, 0))
                path = self.save(mode + ".png", original, transparency=key)
                with Image.open(path) as image:
                    _, alpha, output_mode = adapter._layers(image)
                self.assertEqual(output_mode, mode + "A")
                self.assertEqual(float(alpha[0, 0]), 1)
                self.assertEqual(float(alpha[1, 1]), 0)

    def test_sixteen_bit_overshoot_is_clipped(self):
        pixels = np.array([[[-0.02] * 3, [1.02] * 3]], dtype=np.float32)
        gray = adapter._assemble(pixels, None, "I;16")
        self.assertEqual(list(gray.get_flattened_data()), [0, 65535])

    def test_keeps_transparency(self):
        image = Image.new("RGBA", (24, 16), (200, 40, 40, 255))
        image.paste((0, 0, 0, 0), (0, 0, 12, 16))
        result = self.upscale(self.save("half.png", image), scale=2)["result"]["outputs"]["image"]
        with Image.open(result["path"]) as upscaled:
            self.assertEqual(upscaled.mode, "RGBA")
            alpha = np.asarray(upscaled.getchannel("A"))
        self.assertEqual(int(alpha[:, :20].max()), 0)
        self.assertEqual(int(alpha[:, 28:].min()), 255)

    def test_keeps_gray_and_16_bit_gray(self):
        gray = self.save("gray.png", Image.open(TEXT).convert("L").crop((0, 0, 20, 12)))
        deep = self.save("deep.png", Image.fromarray(np.tile(np.linspace(0, 65535, 20), (12, 1)).astype(np.uint16)))
        for path, mode in ((gray, "L"), (deep, "I;16")):
            with self.subTest(mode=mode):
                result = self.upscale(path, scale=2)["result"]["outputs"]["image"]
                with Image.open(result["path"]) as upscaled:
                    self.assertEqual((upscaled.mode, upscaled.size), (mode, (40, 24)))
                    if mode == "I;16":
                        self.assertGreater(int(np.asarray(upscaled).max()), 60000)

    def test_keeps_the_file_type_and_turns_by_the_camera_orientation(self):
        photo = Image.open(TEXT).convert("RGB").crop((0, 0, 20, 10))
        exif = Image.Exif()
        exif[0x0112] = 6  # stored sideways; viewers turn it upright
        jpeg = self.save("photo.jpg", photo, exif=exif, quality=95)
        webp = self.save("photo.webp", photo, lossless=True)
        result = self.upscale(jpeg, scale=2)["result"]["outputs"]["image"]
        self.assertEqual((result["format"], result["props"]["width"], result["props"]["height"]), ("jpg", 20, 40))
        with Image.open(result["path"]) as upscaled:
            self.assertEqual(upscaled.format, "JPEG")
            self.assertNotEqual(upscaled.getexif().get(0x0112), 6)
        self.assertEqual(self.upscale(webp, scale=2)["result"]["outputs"]["image"]["format"], "webp")

    def test_the_same_picture_gives_the_same_file(self):
        path = self.save("photo.png", Image.open(TEXT).convert("RGB").crop((40, 20, 72, 44)))
        files = []
        for _ in range(2):
            with open(self.upscale(path)["result"]["outputs"]["image"]["path"], "rb") as f:
                files.append(f.read())
        self.assertEqual(files[0], files[1])

    def test_refuses_animations_and_pictures_too_big_to_make(self):
        frames = [Image.new("RGB", (8, 8), colour) for colour in ("red", "blue")]
        gif = os.path.join(self.tmp, "anim.gif")
        frames[0].save(gif, save_all=True, append_images=frames[1:])
        huge = self.save("huge.png", Image.new("L", (5000, 4000)))
        for path, words, hint in ((gif, "animation with 2 frames", "image.animated.extract-frames"),
                                  (huge, "20000x16000", "smaller scale")):
            with self.subTest(path=os.path.basename(path)):
                error = self.upscale(path)["error"]["data"]
                self.assertEqual(error["code"], "input.unsupported")
                self.assertIn(words, error["message"])
                self.assertIn(hint, error["fix"])


    def test_a_video_gets_detail_an_ordinary_resize_cannot(self):
        # Text sliding sideways, shrunk to a quarter and stored without loss, then brought back four times bigger.
        whole = Image.open(TEXT).convert("RGB")
        originals = [whole.crop((x, 0, x + 192, 120)) for x in range(0, 24, 4)]
        smalls = [frame.resize((48, 30), Image.Resampling.BOX) for frame in originals]
        raw = os.path.join(self.tmp, "frames.rgb")
        with open(raw, "wb") as f:
            f.write(b"".join(frame.tobytes() for frame in smalls))
        small = self.make_video("small.mp4", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "48x30", "-r", "6", "-i", raw,
                                "-c:v", "libx264", "-crf", "0", "-pix_fmt", "yuv444p")
        plain = np.mean([psnr(s.resize((192, 120), Image.Resampling.LANCZOS), o) for s, o in zip(smalls, originals)])
        scores = {}
        for quality in ("fast", "best"):
            with self.subTest(quality=quality):
                result = self.upscale_video(small, scale=4, quality=quality)["result"]["outputs"]["video"]
                self.assertEqual((result["props"]["width"], result["props"]["height"], result["format"]), (192, 120, "mp4"))
                _, frames = self.frames(result["path"])
                self.assertEqual(len(frames), 6)
                scores[quality] = np.mean([psnr(f, o) for f, o in zip(frames, originals)])
                self.assertGreater(scores[quality], plain + 2.5, f"AI {scores[quality]:.1f} dB, ordinary resize {plain:.1f} dB")
        self.assertGreater(scores["best"], scores["fast"])

    def test_a_video_keeps_its_sound_length_and_frame_rate(self):
        result = self.upscale_video(CLIP)["result"]["outputs"]["video"]
        props = result["props"]
        self.assertEqual((props["width"], props["height"], props["scale"], props["quality"]), (320, 240, 2, "fast"))
        self.assertEqual((props["frames"], props["duration"], props["fps"], props["has_audio"]), (30, 2.0, 15.0, True))
        clip, frames = self.frames(result["path"])
        self.assertEqual((clip.size, clip.rate, clip.has_audio, len(frames)), ((320, 240), "15/1", True, 30))
        self.assertAlmostEqual(clip.seconds, 2.0, delta=0.05)

    def test_phone_videos_stay_upright_and_stretched_pixels_become_square(self):
        flat = self.make_video("flat.mp4", "-f", "lavfi", "-i", "testsrc=s=32x16:d=0.3:r=10", "-c:v", "libx264",
                               "-pix_fmt", "yuv420p")
        turned = self.make_video("turned.mp4", "-display_rotation", "90", "-i", flat, "-c", "copy")
        wide = self.make_video("wide.mp4", "-f", "lavfi", "-i", "testsrc=s=32x16:d=0.3:r=10", "-vf", "setsar=2",
                               "-c:v", "libx264", "-pix_fmt", "yuv420p")
        for path, size in ((turned, (48, 96)), (wide, (192, 48))):
            with self.subTest(video=os.path.basename(path)):
                result = self.upscale_video(path, scale=3)["result"]["outputs"]["video"]
                clip, frames = self.frames(result["path"])
                self.assertEqual((clip.size, len(frames), clip.has_audio), (size, 3, False))
                self.assertFalse(result["props"]["has_audio"])

    def test_the_same_video_gives_the_same_file(self):
        files = []
        for _ in range(2):
            with open(self.upscale_video(CLIP, scale=2)["result"]["outputs"]["video"]["path"], "rb") as f:
                files.append(f.read())
        self.assertEqual(files[0], files[1])

    def flash_and_beep(self, name, rate, seconds=1.0):
        """A dark clip at `rate` frames a second whose middle frame is white, and a tone that starts at that moment."""
        middle = round(rate * seconds / 2)
        return self.make_video(
            name, "-f", "lavfi", "-i", f"color=c=black:s=64x48:r={rate}:d={seconds}",
            "-f", "lavfi", "-i", f"aevalsrc='if(gte(t,{middle / rate}),0.8*sin(2*PI*1000*t),0)':s=48000:d={seconds}",
            "-vf", f"drawbox=c=white:t=fill:enable='eq(n,{middle})'", "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-shortest"), middle

    def sound_starts(self, path):
        raw = subprocess.run([video.ffmpeg(), "-v", "error", "-i", path, "-map", "0:a:0", "-ac", "1", "-ar", "48000",
                              "-f", "f32le", "-"], capture_output=True, check=True).stdout
        return np.argmax(np.abs(np.frombuffer(raw, np.float32)) > 0.2) / 48000

    def test_a_high_frame_rate_video_keeps_every_frame_in_time_with_its_sound(self):
        # 120 frames a second, through the whole utility: every frame stays, and the white frame and the tone that
        # start together in the original still start together, at the same moment, in the result.
        path, middle = self.flash_and_beep("fast.mp4", 120)
        result = self.upscale_video(path, scale=2)["result"]["outputs"]["video"]
        props = result["props"]
        timing = (props["frames"], props["fps"], props["duration"], props["has_audio"])
        self.assertEqual(timing, (120, 120.0, 1.0, True))
        clip, frames = self.frames(result["path"])
        self.assertEqual((clip.rate, len(frames)), ("120/1", 120))
        self.assertAlmostEqual(clip.seconds, 1.0, delta=0.03)
        brightness = frames.reshape(len(frames), -1).mean(axis=1)
        self.assertEqual(int(np.argmax(brightness)), middle)
        self.assertEqual(int((brightness > 128).sum()), 1)
        self.assertAlmostEqual(self.sound_starts(path), middle / 120, delta=0.005)
        self.assertAlmostEqual(self.sound_starts(result["path"]), middle / 120, delta=0.005)   # within one frame

    def test_refuses_a_frame_rate_or_frame_count_it_cannot_keep_before_any_upscaling(self):
        def bigger(frame):
            raise AssertionError("a frame was upscaled")

        fastest, _ = self.flash_and_beep("fastest.mp4", 300, 0.2)
        error = self.upscale_video(fastest)["error"]["data"]
        self.assertEqual(error["code"], "input.unsupported")
        self.assertIn("300 frames a second", error["message"])
        self.assertIn("video.encode.change-frame-rate", error["fix"])
        fast, _ = self.flash_and_beep("fast.mp4", 120)
        for path, limits, words in ((fastest, {"FASTEST": 240}, "faster than the 240"),
                                    (fast, {"MOST_FRAMES": 100}, "1-second video at 120 frames a second has about")):
            with self.subTest(os.path.basename(path)), mock.patch.multiple(video, **limits):
                with self.assertRaises(video.Unsuitable) as caught:
                    video.upscale(path, 2, bigger, tempfile.mkdtemp(dir=self.tmp))
                self.assertIn(words, str(caught.exception))

    def test_a_changing_frame_rate_on_a_fine_clock_comes_out_steady_at_its_average_rate(self):
        # A browser recording can store a frame rate that changes with a clock of 1000 ticks a second: FFmpeg then
        # reports 1000 frames a second, which is the clock, not the video.
        path = self.make_video("steady.mp4", "-f", "lavfi", "-i", "testsrc=s=32x24:r=30:d=1", "-c:v", "libx264",
                               "-pix_fmt", "yuv420p")
        real = subprocess.run

        def fine_clock(args, **options):
            done = real(args, **options)
            if "yuv4mpegpipe" in args:
                done.stdout = done.stdout.replace(b" F30:1 ", b" F1000:1 ", 1)
            elif "-hide_banner" in args:
                done.stderr = done.stderr.replace("30 fps, 30 tbr", "29.97 fps, 1k tbr")
            return done

        with mock.patch.object(video.subprocess, "run", fine_clock):
            clip = video.Clip(path)
        self.assertEqual((clip.rate, clip.fps), ("2997/100", 29.97))

    def test_refuses_long_huge_and_unreadable_videos(self):
        long = self.make_video("long.mp4", "-f", "lavfi", "-i", "color=c=gray:s=16x16:r=1:d=301", "-c:v", "libx264",
                               "-pix_fmt", "yuv420p")
        huge = self.make_video("huge.mp4", "-f", "lavfi", "-i", "color=c=gray:s=1100x620:r=1:d=1", "-c:v", "libx264",
                               "-pix_fmt", "yuv420p")
        broken = os.path.join(self.tmp, "broken.mp4")
        with open(broken, "w") as f:
            f.write("not a video")
        for path, settings, code, words, hint in (
                (long, {}, "input.unsupported", "5:01 long", "video.timeline.trim"),
                (huge, {"scale": 4}, "input.unsupported", "4400x2480", "video.transform.scale"),
                (broken, {}, "input.unreadable", "no picture", "export it again")):
            with self.subTest(video=os.path.basename(path)):
                error = self.upscale_video(path, **settings)["error"]["data"]
                self.assertEqual(error["code"], code)
                self.assertIn(words, error["message"])
                self.assertIn(hint, error["fix"])
        self.assertIn("quality", self.upscale_video(CLIP, quality="slow")["error"]["message"])


if __name__ == "__main__":
    unittest.main()
