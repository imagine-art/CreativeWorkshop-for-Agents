"""Raise the frame rate of a video: read it as a stream, draw what is missing, and keep its length and sound."""
import math
import os
import re
import subprocess
import tempfile
from contextlib import closing
from fractions import Fraction

import imageio_ffmpeg
import numpy as np
from cuts import HEIGHT, WIDTH, CutFinder
from rife import Rife

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
FASTEST = 120
LARGEST = 2048 * 1152          # pixels; a full HD picture needs about 2 GB of memory
MOST_WORK = 1000               # million pixels to draw: about half an hour on a laptop with six cores
STILL = 0.25                   # seconds; a picture that is shown for longer is meant to stand still
EVEN = "scale=ceil(iw*sar/2)*2:ceil(ih/2)*2:flags=bicubic+accurate_rnd+full_chroma_int"     # square pixels and even sides
HDR_TO_SDR = ("zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,tonemap=hable:desat=0,"
              "zscale=t=bt709:m=bt709:r=tv,format=yuv420p,")


class Refusal(Exception):
    def __init__(self, code, message, fix):
        super().__init__(message)
        self.code, self.fix = code, fix


def damaged(message="the video is damaged or incomplete"):
    return Refusal("input.unreadable", message, "check the source video or export it again")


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
                raise damaged()


def exact(rate):
    """59.94 stands for 60000/1001; other rates mean what they say."""
    if rate == int(rate):
        return Fraction(int(rate))
    near = Fraction(round(rate * 1.001) * 1000, 1001)
    return near if near and abs(rate - near) < 0.005 else Fraction(rate).limit_denominator(1000)


class Clip:
    """Upright RGB pictures with square pixels, and the moment that each is shown."""

    def __init__(self, path):
        self.path = path
        about = subprocess.run([FFMPEG, "-hide_banner", "-i", path], capture_output=True, text=True,
                               encoding="utf-8", errors="replace").stderr
        streams = re.findall(r"^\s*Stream #0:\d+.*?: (Video|Audio): (.*)$", about, re.MULTILINE)
        pictures = [text for kind, text in streams if kind == "Video" and "(attached pic)" not in text]
        self.sounds = [re.match(r"\w+", text).group() for kind, text in streams if kind == "Audio"]
        if not pictures:
            if streams:
                raise Refusal("video.no-picture", "this file has sound but no moving picture", "choose a video")
            raise damaged("no video could be read from this file")
        if "Input #0, mov," in about:
            _check_mp4_length(path)
        length = re.search(r"Duration: (\d+):(\d+):([\d.]+)", about)
        self.claimed = int(length[1]) * 3600 + int(length[2]) * 60 + float(length[3]) if length else 0
        look, hdr = pictures[0], re.search(r"arib-std-b67|smpte2084", pictures[0])
        tall = re.search(r"\b\d{2,5}x(\d{2,5})\b", look)
        named = re.search(r"bt709|smpte170m|bt470bg|bt2020", look)
        old = named[0] in ("smpte170m", "bt470bg") if named else tall and int(tall[1]) < 720
        self.matrix = "smpte170m" if old and not hdr else "bt709"
        # Some files only say that they are HDR. The conversion then needs the colours that HDR video has as a rule.
        colours = re.search(r"([\w-]+)/([\w-]+)/(?:arib-std-b67|smpte2084)", look)
        missing = "".join(f"setparams={name}," for name, value in zip(
            ("colorspace=bt2020nc", "color_primaries=bt2020"), colours.groups() if colours else ()) if value in ("unknown", "bt2020c"))
        # Files that do not name their colours are read the way players show them.
        self.look = (missing + HDR_TO_SDR if hdr else "") + EVEN + ("" if named or hdr else f":in_color_matrix={self.matrix}") + ",setsar=1"
        first = subprocess.run([FFMPEG, "-v", "error", "-i", path, "-map", "0:V:0", "-frames:v", "1", "-vf", self.look,
                                "-pix_fmt", "yuv420p", "-f", "yuv4mpegpipe", "-"], capture_output=True).stdout
        head = re.match(rb"YUV4MPEG2 W(\d+) H(\d+) F(\d+):(\d+)", first)
        if not head:
            raise damaged("no picture could be read from this file")
        width, height, frames, seconds = (int(n) for n in head.groups())
        self.size, self.named_rate = (width, height), Fraction(frames, seconds or 1)

    def read(self, look, size, extra=()):
        """Every picture that the file holds, none repeated or left out."""
        width, height = size
        args = [FFMPEG, "-y", "-v", "error", "-xerror", "-abort_on", "empty_output", "-i", self.path, "-map", "0:V:0",
                "-fps_mode", "passthrough", "-vf", look, "-f", "rawvideo", "-pix_fmt", "rgb24", "-", *extra]
        with tempfile.TemporaryFile() as log, subprocess.Popen(args, stdout=subprocess.PIPE, stderr=log) as process:
            try:
                while raw := process.stdout.read(width * height * 3):
                    if len(raw) != width * height * 3:
                        raise damaged()
                    yield np.frombuffer(raw, np.uint8).reshape(height, width, 3)
                failed = process.wait()
                log.seek(0)
                if failed or b"ended prematurely" in log.read():     # a cut MKV or WebM still ends with success
                    raise damaged()
            finally:
                if process.poll() is None:      # the consumer stopped early
                    process.kill()

    def encoder_stopped(self, message):
        """The error to raise: the encoder also stops when the sound it copies from this file is damaged."""
        if self.sounds and subprocess.run([FFMPEG, "-v", "error", "-xerror", "-i", self.path, "-map", "0:a", "-f", "null", "-"],
                                          capture_output=True).returncode:
            return damaged("the sound of this video is damaged or incomplete")
        return RuntimeError(message)

    def survey(self, out_dir):
        """Read it once at a small size, for the time of every picture and the cuts between scenes."""
        small = f"scale={WIDTH}:{HEIGHT}:flags=area,setsar=1"
        with tempfile.TemporaryDirectory(dir=out_dir) as tmp:
            table, finder = os.path.join(tmp, "times"), CutFinder()
            extra = ["-map", "0:V:0", "-fps_mode", "passthrough", "-enc_time_base", "demux", "-vf", small,
                     "-c:v", "rawvideo", "-f", "framecrc", table]
            with closing(self.read(small, (WIDTH, HEIGHT), extra)) as pictures:
                for picture in pictures:
                    finder.add(picture)
            with open(table, encoding="utf-8") as f:
                text = f.read()
        tick = Fraction(re.search(r"#tb 0: (\d+/\d+)", text)[1])
        rows = [[int(n) for n in line.split(",")[2:4]] for line in text.splitlines() if line and line[0] != "#"]
        if len(rows) < 2 or len(rows) != finder.count:
            raise Refusal("input.unsuitable", "this file holds a single picture, so there is nothing to draw in between",
                          "choose a video that moves")
        times = [time * tick for time, _ in rows]
        if any(b <= a for a, b in zip(times, times[1:])):
            raise damaged("the pictures of this video are not in order")
        return times, rows[-1][1] * tick, tick, finder.finish()


def own_rate(times, tick, named):
    """Pictures per second, and the exact times when these are evenly spaced."""
    gaps = sorted(b - a for a, b in zip(times, times[1:]))
    usual = 1 / gaps[len(gaps) // 2]
    # Some files round their times to a thousandth of a second.
    slack = max(Fraction(3, 2000), tick)
    average = (len(times) - 1) / (times[-1] - times[0])
    for rate in (named, exact(float(average))):
        if rate and all(abs(time - times[0] - n / rate) <= slack for n, time in enumerate(times)):
            return rate, [n / rate for n in range(len(times))]
    return exact(float(usual)), [time - times[0] for time in times]


def schedule(times, length, fps, cuts):
    """For each picture of the result: which one of the video comes before it, and how far on to draw (0 keeps it)."""
    gaps = sorted(b - a for a, b in zip(times, times[1:]))
    longest = max(STILL, 3 * gaps[len(gaps) // 2])
    at = 0
    for n in range(max(1, round(length * fps))):
        now = n / fps
        while at + 1 < len(times) and times[at + 1] - now <= min((times[at + 1] - times[at]) / 50, 0.0015):
            at += 1
        if at + 1 == len(times):
            yield at, 0
            continue
        gap = times[at + 1] - times[at]
        far = (now - times[at]) / gap
        if far <= 0.02 or now - times[at] <= 0.0015 or gap > longest:
            yield at, 0
        elif at in cuts:                    # never mix two scenes: show the nearest picture
            yield (at, 0) if far < 0.5 else (at + 1, 0)
        else:
            yield at, float(far)


def drawn_at_a_time(size):
    """Million pixels that the model works on for one picture."""
    return math.ceil(size[0] / 32) * math.ceil(size[1] / 32) * 1024 / 1e6


def check_work(count, size, length):
    work = count * drawn_at_a_time(size)
    if work > MOST_WORK:
        fits = max(1, math.floor(length * MOST_WORK / work))
        raise Refusal("video.too-long", f"this needs about {count} new pictures of {size[0]}x{size[1]}, which could take "
                      f"{work / MOST_WORK / 2:.1f} hours", f"trim it to {fits} seconds or less, make the picture smaller, "
                      "or ask for fewer pictures per second")


def target_rate(asked, rate):
    fps = exact(asked) if asked else min(2 * rate, Fraction(FASTEST))
    if fps <= rate * Fraction(1005, 1000):
        raise Refusal("video.already-smooth", f"this video already has {float(rate):g} pictures a second, and "
                      f"{float(fps):g} would not make it smoother", f"ask for more than {float(rate):g}"
                      if rate < FASTEST / 1.005 else "leave this video as it is")
    return fps


def _shared(a, b):
    """How many pictures a second fall on the same moment at both rates."""
    return Fraction(math.gcd(a.numerator * b.denominator, b.numerator * a.denominator), a.denominator * b.denominator)


def smooth(path, settings, out_dir):
    clip, asked = Clip(path), float(settings.get("fps") or 0)
    width, height = clip.size
    if width * height > LARGEST:
        raise Refusal("video.too-large", f"this picture is {width}x{height}, and drawing is limited to about 1920x1080",
                      "make the video smaller first")
    if 1 <= clip.named_rate <= FASTEST and clip.claimed:      # turn hours of film away before reading all of it
        fps = max(exact(asked), clip.named_rate) if asked else min(2 * clip.named_rate, Fraction(FASTEST))
        # A file can name a higher rate than it has, so only refuse here what is far too long.
        check_work(round(clip.claimed * float(fps - _shared(fps, clip.named_rate)) / 4), clip.size, clip.claimed)
    stamps, last, tick, cuts = clip.survey(out_dir)
    rate, times = own_rate(stamps, tick, clip.named_rate)
    fps = target_rate(asked, rate)
    length = times[-1] + (last if last > 0 else 1 / rate)
    plan = list(schedule(times, length, fps, cuts))
    new = sum(far > 0 for _, far in plan)
    check_work(new, clip.size, float(length))
    late = max(0, round(stamps[0] * fps))       # a picture that starts after the sound still does
    plan = [(0, 0)] * late + plan

    def finished():
        model = None
        with closing(clip.read(clip.look, clip.size)) as pictures:
            at, now, following = 0, next(pictures), next(pictures, None)
            try:
                for wanted, far in plan:
                    while at < wanted:
                        at, now, following = at + 1, following, next(pictures, None)
                        if now is None:
                            raise damaged()
                    if not far or np.array_equal(now, following):
                        yield now
                    else:
                        model = model or Rife()
                        yield model.between(now, following, far)
            finally:
                if model:
                    model.close()

    copied = all(codec in ("aac", "mp3", "ac3", "eac3", "alac") for codec in clip.sounds)
    sound = ["-c:a", "copy"] if copied else ["-c:a", "aac", "-b:a", "192k"]
    colours = f"scale=out_color_matrix={clip.matrix}:out_range=tv:flags=bicubic+accurate_rnd+full_chroma_int"
    if clip.matrix == "bt709":
        colours += ",setparams=color_primaries=bt709:color_trc=bt709"
    with tempfile.TemporaryDirectory(dir=out_dir) as tmp:
        made = os.path.join(tmp, "video.mp4")
        args = [FFMPEG, "-y", "-v", "error", "-xerror", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
                "-r", f"{fps.numerator}/{fps.denominator}", "-i", "-", "-i", path, "-map", "0:v:0", "-map", "1:a?",
                "-vf", colours, "-c:v", "libx264", "-preset", "fast", "-crf", "17", "-pix_fmt", "yuv420p", *sound,
                "-fflags", "+bitexact", "-flags:v", "+bitexact", "-flags:a", "+bitexact", "-movflags", "+faststart", made]
        with open(os.path.join(tmp, "log"), "w+b") as log:
            try:
                # Close the input pipe before waiting, even if a picture fails.
                with subprocess.Popen(args, stdin=subprocess.PIPE, stderr=log) as writer, closing(finished()) as pictures:
                    for picture in pictures:
                        writer.stdin.write(picture.tobytes())
            except BrokenPipeError as exc:
                raise clip.encoder_stopped("the video encoder stopped before the last picture") from exc
            if writer.returncode:
                log.seek(0)
                raise clip.encoder_stopped(log.read().decode("utf-8", "replace")[-300:])
        out = os.path.join(out_dir, "video.mp4")
        os.replace(made, out)
    return {"path": out, "format": "mp4", "props": {
        "width": width, "height": height, "duration": round(len(plan) / float(fps), 3), "fps": round(float(fps), 3),
        "original_fps": round(float(rate), 3), "new_pictures": new, "cuts": len(cuts), "has_audio": bool(clip.sounds)}}
