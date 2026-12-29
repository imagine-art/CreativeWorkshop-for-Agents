"""Video in and out for the upscaler: upright frames with square pixels in, an MP4 with the same sound out.

The frames are read and written by FFmpeg in separate processes, the way robust-video-matting does it.
"""
import os
import re
import subprocess
import tempfile
from contextlib import closing
from fractions import Fraction

import numpy as np

LONGEST = 300            # seconds
FASTEST = 240            # frames per second, kept frame for frame; a faster video is refused
MOST_FRAMES = LONGEST * 60     # the work of 5 minutes at 60 frames a second
MAX_SIDE, MAX_PIXELS = 4096, 4096 * 2160      # the result: up to 4K
UPRIGHT = "scale=ceil(iw*sar/2)*2:ceil(ih/2)*2:flags=bicubic,setsar=1"      # square pixels and even sides


class Unreadable(Exception):
    pass


class Unsuitable(Exception):
    def __init__(self, message, fix):
        super().__init__(message)
        self.fix = fix


def ffmpeg():
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def _check_mp4_length(path):
    """An MP4 cut exactly between two pictures otherwise looks like a shorter video."""
    with open(path, "rb") as stream:
        size, offset = os.fstat(stream.fileno()).st_size, 0
        while offset + 8 <= size:
            stream.seek(offset)
            head = stream.read(16)
            length = int.from_bytes(head[:4], "big")
            if length == 1:
                length = int.from_bytes(head[8:16], "big")
            if length < 8:                       # zero means that it reaches to the end
                return
            offset += length
            if head[4:8] == b"mdat" and offset > size:
                raise Unreadable("the video is damaged or incomplete")


class Clip:
    """Upright RGB frames with square pixels at a steady rate."""

    def __init__(self, path):
        self.path = path
        first = subprocess.run([ffmpeg(), "-v", "error", "-i", path, "-map", "0:v:0", "-frames:v", "1", "-vf", UPRIGHT,
                                "-pix_fmt", "yuv420p", "-f", "yuv4mpegpipe", "-"], capture_output=True).stdout
        head = re.match(rb"YUV4MPEG2 W(\d+) H(\d+) F(\d+):(\d+)", first)
        if not head:
            raise Unreadable("no picture could be read from this file")
        width, height, frames, seconds = (int(n) for n in head.groups())
        self.size = width, height
        info = subprocess.run([ffmpeg(), "-hide_banner", "-i", path], capture_output=True, text=True,
                              encoding="utf-8", errors="replace").stderr
        # The video's own rate, exactly, so that every frame keeps its time. A rate that changes during the video is
        # often stored with a fine clock (a browser recording can say 1000 frames a second): then its average rate.
        nominal = Fraction(frames, seconds) if frames > 0 and seconds > 0 else None
        found = re.search(r"Video:[^\n]*?, (\d+(?:\.\d+)?)(k?) fps,", info)
        average = Fraction(found[1]) * (1000 if found[2] else 1) if found else None
        if nominal and nominal <= FASTEST:
            rate = nominal
        elif average and 0 < average <= FASTEST:
            rate = average.limit_denominator(1001)
        else:
            fast = float(nominal or average or 0)
            raise Unsuitable(f"this video plays at {fast:g} frames a second, faster than the {FASTEST} this utility "
                             "keeps frame for frame", "lower its frame rate first with video.encode.change-frame-rate")
        self.rate, self.fps = f"{rate.numerator}/{rate.denominator}", float(rate)
        self.has_audio = "Audio:" in info
        found = re.search(r"Duration: (\d+):(\d\d):(\d\d(?:\.\d+)?)", info)
        self.seconds = int(found[1]) * 3600 + int(found[2]) * 60 + float(found[3]) if found else None
        if "Input #0, mov," in info:
            _check_mp4_length(path)

    def __iter__(self):
        width, height = self.size
        args = [ffmpeg(), "-v", "error", "-xerror", "-abort_on", "empty_output", "-i", self.path, "-map", "0:v:0",
                "-r", self.rate, "-vf", UPRIGHT, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
        with tempfile.TemporaryFile() as log, subprocess.Popen(args, stdout=subprocess.PIPE, stderr=log) as process:
            try:
                while raw := process.stdout.read(width * height * 3):
                    if len(raw) != width * height * 3:
                        raise Unreadable("the video ended in the middle of a frame")
                    yield np.frombuffer(raw, np.uint8).reshape(height, width, 3)
                failed = process.wait()
                log.seek(0)
                if failed or b"ended prematurely" in log.read():     # a cut MKV or WebM still ends with success
                    raise Unreadable("the video is damaged or incomplete")
            finally:
                if process.poll() is None:      # the consumer stopped early
                    process.kill()


def upscale(path, scale, bigger, out_dir):
    """bigger(frame) takes a height x width x 3 frame of bytes and gives one `scale` times wider and taller."""
    clip = Clip(path)
    width, height = clip.size
    if clip.seconds and clip.seconds > LONGEST + 0.5:
        minutes, seconds = divmod(round(clip.seconds), 60)
        raise Unsuitable(f"this video is {minutes}:{seconds:02d} long, longer than the {LONGEST // 60} minutes "
                         "this utility upscales", "trim it first with video.timeline.trim, or split it into parts")
    if clip.seconds and clip.seconds * clip.fps > MOST_FRAMES + 1:   # before any frame is upscaled
        raise Unsuitable(f"this {clip.seconds:g}-second video at {clip.fps:g} frames a second has about "
                         f"{round(clip.seconds * clip.fps)} frames, more than the {MOST_FRAMES} this utility upscales "
                         "(5 minutes at 60 frames a second)", "trim it first with video.timeline.trim, "
                         "or lower its frame rate with video.encode.change-frame-rate")
    size = (width * scale, height * scale)
    if max(size) > MAX_SIDE or size[0] * size[1] > MAX_PIXELS:
        raise Unsuitable(f"{width}x{height} upscaled {scale} times would be {size[0]}x{size[1]}, larger than the "
                         f"{MAX_SIDE} pixels a side (4K) this utility makes",
                         "use a smaller scale, or make the video smaller first with video.transform.scale")
    seen = {"frames": 0}

    def frames():
        with closing(iter(clip)) as pictures:
            for picture in pictures:
                seen["frames"] += 1
                if seen["frames"] > min(LONGEST * clip.fps, MOST_FRAMES) + 1:   # when the file did not say how long
                    raise Unsuitable(f"this video is longer than {LONGEST // 60} minutes or has more than "
                                     f"{MOST_FRAMES} frames",
                                     "trim it first with video.timeline.trim, or split it into parts")
                result = bigger(picture)
                if result.shape != (size[1], size[0], 3):
                    raise RuntimeError(f"a frame came back as {result.shape[1]}x{result.shape[0]}")
                yield result

    matrix = "scale=out_color_matrix=bt709:out_range=tv:flags=bicubic+accurate_rnd+full_chroma_int"
    with tempfile.TemporaryDirectory(dir=out_dir) as tmp:
        made = os.path.join(tmp, "upscaled.mp4")
        with open(os.path.join(tmp, "log"), "w+b") as log:
            args = [ffmpeg(), "-y", "-v", "error", "-xerror", "-f", "rawvideo", "-pix_fmt", "rgb24",
                    "-s", "%dx%d" % size, "-r", clip.rate, "-i", "-", "-i", path, "-map", "0:v:0", "-map", "1:a:0?",
                    "-vf", matrix, "-c:v", "libx264", "-preset", "fast", "-crf", "17", "-pix_fmt", "yuv420p",
                    "-fflags", "+bitexact", "-flags:v", "+bitexact", "-flags:a", "+bitexact",
                    "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                    "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", made]
            try:
                # Close the input pipe before waiting, even if a frame fails.
                with subprocess.Popen(args, stdin=subprocess.PIPE, stderr=log) as writer, closing(frames()) as pictures:
                    for frame in pictures:
                        writer.stdin.write(np.ascontiguousarray(frame).tobytes())
            except BrokenPipeError as exc:
                raise RuntimeError("the video encoder stopped before the last frame") from exc
            if writer.returncode:
                log.seek(0)
                raise RuntimeError(log.read().decode("utf-8", "replace")[-300:])
        out = os.path.join(out_dir, "upscaled.mp4")
        os.replace(made, out)
    return {"path": out, "format": "mp4", "props": {
        "width": size[0], "height": size[1], "scale": scale, "frames": seen["frames"],
        "duration": round(seen["frames"] / clip.fps, 3), "fps": round(clip.fps, 3), "has_audio": clip.has_audio}}
