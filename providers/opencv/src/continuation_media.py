"""Decode, validate and mux a continuation without buffering whole clips."""
import re
import subprocess
import tempfile
from collections import deque
from contextlib import closing
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

from surface import EXACT, DecodeError, _check_mp4_length, ffmpeg

STANDARD = [Fraction(rate) for rate in (12, 15, 16, 24, 25, 30, 48, 50, 60, 120)] + [
    Fraction(rate * 1000, 1001) for rate in (24, 30, 48, 60, 120)]
SMALL = 192     # side of the square analysis image: small motion must survive the shrinking


class Refused(ValueError):
    def __init__(self, message, fix):
        super().__init__(message)
        self.fix = fix


def broken(reason):
    return Refused(reason, "re-export the source clip and try again")


def run(args, reason):
    try:
        result = subprocess.run([ffmpeg(), *args], capture_output=True, check=True)
    except (subprocess.CalledProcessError, OSError) as exc:
        raise broken(reason) from exc
    return result


def decode_args(path):
    return [ffmpeg(), "-nostdin", "-xerror", "-filter_threads", "1", "-copyts",
            "-threads", "4", "-i", path, "-map", "0:v:0", "-an", "-sn", "-dn"]


class Clip:
    def __init__(self, path, window, keep_tail):
        self.path = path
        self.count = 0
        self.head = []
        self.tail = deque(maxlen=window if keep_tail else 0)
        self.tags = {}
        with tempfile.TemporaryFile() as log:
            # showinfo reports integer presentation ticks and the corresponding time
            # base. Only the log is spooled to disk. No audio decoder shares this log.
            args = [*decode_args(path), "-nostats", "-vf",
                    f"showinfo=checksum=0,scale={SMALL}:{SMALL}:flags=area", "-fps_mode", "passthrough",
                    *EXACT, "-pix_fmt", "bgr24", "-threads", "1", "-f", "rawvideo", "-"]
            try:
                with subprocess.Popen(args, stdout=subprocess.PIPE, stderr=log) as proc:
                    while raw := proc.stdout.read(SMALL * SMALL * 3):
                        if len(raw) != SMALL * SMALL * 3:
                            raise broken("the clip ends in the middle of a picture")
                        if keep_tail or len(self.head) < window:
                            frame = np.frombuffer(raw, np.uint8).reshape(SMALL, SMALL, 3)
                            if keep_tail:
                                self.tail.append(frame)
                            else:
                                self.head.append(frame)
                        self.count += 1
                    if proc.wait():
                        raise broken("the clip could not be decoded")
            except OSError as exc:
                raise broken("the clip could not be opened") from exc
            log.seek(0)
            self.read_timing(log)
        if self.count < 3:
            raise Refused("fewer than three pictures in a clip", "supply clips with at least three pictures each")
        self.aspect = Fraction(self.width, self.height) * self.sar

    def read_timing(self, log):
        frames, times = 0, []
        for raw in log:
            line = raw.decode("utf-8", errors="replace")
            if "ended prematurely" in line:
                raise broken("the clip ends before all its media is present")
            if re.search(r"\balpha_mode\s*:\s*1\b", line, re.IGNORECASE):
                raise Refused("the clip contains transparency", "flatten the clip over an opaque background")
            if "DOVI configuration record" in line:
                raise Refused("the clip uses Dolby Vision HDR", "convert it to SDR with standard color primaries")
            if line.startswith("Input #0, mov,"):
                try:
                    _check_mp4_length(self.path)
                except (DecodeError, OSError) as exc:
                    raise broken("the clip ends before all its media is present") from exc
            if "[Parsed_showinfo" not in line:
                continue
            config = re.search(r"config in time_base: (\d+/\d+), frame_rate: (\d+/\d+)", line)
            if config:
                tick, self.fps = map(Fraction, config.groups())
                continue
            info = re.search(r"n:\s*\d+\s+pts:\s*(-?\d+).*fmt:(\w+).*? sar:(\d+/\d+) s:(\d+)x(\d+)", line)
            if info:
                pts, fmt, sar, width, height = info.groups()
                pts = int(pts)
                if fmt.startswith(("yuva", "gbrap", "ya")) or fmt in {"rgba", "bgra", "argb", "abgr", "pal8", "rgba64le", "rgba64be"}:
                    raise Refused("the clip contains transparency", "flatten the clip over an opaque background")
                if not frames:
                    self.start = pts * tick
                    self.width, self.height = int(width), int(height)
                    self.sar = Fraction(sar) if sar != "0/1" else Fraction(1)
                    previous = pts - 1
                if pts <= previous:
                    raise Refused("the picture times run backwards", "re-export the clip at one constant frame rate")
                times.append(pts)
                if (int(width), int(height)) != (self.width, self.height):
                    raise broken("the picture size changes during the clip")
                previous = pts
                frames += 1
            colors = re.search(r"color_range:(\S+) color_space:(\S+) color_primaries:(\S+) color_trc:(\S+)", line)
            if colors:
                values = colors.groups()
                if values[3] in {"smpte2084", "arib-std-b67"}:
                    raise Refused("the clip uses HDR", "convert it to SDR")
                if frames == 1:
                    self.tags = {key: value for key, value in zip(
                        ("color_range", "colorspace", "color_primaries", "color_trc"), values
                    ) if value not in {"unknown", "unspecified", "reserved", "pc", "tv"}}
                    if values[0] in {"pc", "tv"}:
                        self.tags["color_range"] = values[0]
        if frames != self.count:
            raise broken("the clip's picture timestamps could not be read")
        self.even_rate(times, tick)

    def even_rate(self, times, tick):
        """Use the stated rate, or the average one, when every picture is within half a frame of its place."""
        rates = [self.fps] if self.fps else []
        if len(times) > 1:
            average = (len(times) - 1) / ((times[-1] - times[0]) * tick)
            rates.append(min(STANDARD, key=lambda rate: abs(rate - average)))
            if abs(rates[-1] / average - 1) > Fraction(1, 200):
                rates[-1] = average.limit_denominator(1001)
        for rate in rates:
            stray = max(abs((pts - times[0]) * tick - index / rate) for index, pts in enumerate(times))
            if stray <= 1 / (2 * rate):
                self.fps, self.uneven = rate, stray > max(2 * tick, Fraction(2, 1000))
                return
        raise Refused("the clip uses a variable frame rate", "export both clips at one constant frame rate")

    def audio_present(self):
        # Probe the audio stream separately. No packet timestamp is inferred from
        # diagnostic output, so AAC priming cannot be misread as a silence gap.
        args = [ffmpeg(), "-nostdin", "-v", "error", "-i", self.path, "-map", "0:a:0?",
                "-vn", "-sn", "-dn", "-frames:a", "0", "-f", "null", "-"]
        proc = subprocess.run(args, capture_output=True)
        if proc.returncode and b"does not contain any stream" not in proc.stderr:
            raise broken("the clip's audio stream could not be opened")
        return proc.returncode == 0

    def pictures(self, size):
        width, height = size
        args = [*decode_args(self.path), "-v", "error", *EXACT, "-s", f"{width}x{height}",
                "-fps_mode", "passthrough", "-pix_fmt", "bgr24", "-threads", "1", "-f", "rawvideo", "-"]
        with tempfile.TemporaryFile() as log, subprocess.Popen(args, stdout=subprocess.PIPE, stderr=log) as proc:
            count = 0
            try:
                while raw := proc.stdout.read(width * height * 3):
                    if len(raw) != width * height * 3:
                        raise broken("the clip ends in the middle of a picture")
                    count += 1
                    yield np.frombuffer(raw, np.uint8).reshape(height, width, 3)
                if proc.wait() or count != self.count:
                    raise broken("the clip could not be read again")
            finally:
                if proc.poll() is None:
                    proc.kill()


def encode(clip, pictures, output):
    size = f"{clip.width}x{clip.height}"
    sar = f"setsar={clip.sar.numerator}/{clip.sar.denominator}:max=65535"
    scale = [f"out_range={clip.tags.get('color_range', 'tv')}"]
    matrix = clip.tags.get("colorspace")
    if matrix in {"bt709", "fcc", "bt470bg", "smpte170m", "smpte240m", "bt2020nc", "bt2020c"}:
        scale.append(f"out_color_matrix={matrix}")
    filters = f"scale={':'.join(scale)},{sar}"
    parameters = [f"{key}={clip.tags[key]}" for key in ("colorspace", "color_primaries", "color_trc")
                  if key in clip.tags]
    if parameters:
        filters += ",setparams=" + ":".join(parameters)
    tags = [item for key, value in clip.tags.items() for item in (f"-{key}", value)]
    if clip.width % 2 or clip.height % 2:
        raise Refused("the first clip has an odd picture dimension", "export it with even dimensions for H.264")
    args = [ffmpeg(), "-y", "-v", "error", "-xerror", "-filter_threads", "1",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-video_size", size, "-framerate", str(clip.fps),
            "-i", "-", *EXACT, "-vf", filters, "-c:v", "libx264", "-threads", "1",
            "-crf", "15", "-pix_fmt", "yuv420p", *tags, "-movflags", "+faststart", str(output)]
    with tempfile.TemporaryFile() as log, subprocess.Popen(args, stdin=subprocess.PIPE, stderr=log) as proc:
        with closing(pictures):
            try:
                for frame in pictures:
                    proc.stdin.write(frame.tobytes())
                proc.stdin.close()
                if proc.wait():
                    raise broken("the joined picture could not be encoded")
            except OSError as exc:          # a broken pipe, which Windows calls an invalid argument
                raise broken("the joined picture could not be encoded") from exc
            finally:
                if proc.poll() is None:
                    proc.kill()


def audio_segments(first, second, cut, sound, picture, output):
    inputs, filters = [], []
    sample_rate = 48000
    if sound == "none":
        Path(picture).replace(output)
        return
    present = [clip.audio_present() for clip in (first, second)]
    if not any(present):
        Path(picture).replace(output)
        return
    audio = [present[0] and sound in ("both", "first"), present[1] and sound in ("both", "second")]

    # Keep each stream tied to the first *picture* timestamp, even when sound starts
    # early or late. Padding and trimming work on samples, not AAC packet boundaries.
    frame_counts = [first.count, second.count - cut]
    for index, clip in enumerate((first, second)):
        duration = round(frame_counts[index] * sample_rate / first.fps)
        source_cut = round(cut * sample_rate / second.fps) if index else 0
        if audio[index]:
            inputs.extend(["-i", clip.path])
            tempo = float(first.fps / clip.fps)
            rate_match = f",atempo={tempo:.12f}" if tempo != 1 else ""
            source = (f"[{len(inputs) // 2}:a:0]asetpts=PTS-({float(clip.start):.12f})/TB,"
                      f"aresample={sample_rate}:async=1:first_pts=0,"
                      "aformat=sample_fmts=fltp:channel_layouts=stereo,"
                      f"atrim=start_sample={source_cut},asetpts=N/SR/TB{rate_match},apad")
        else:
            source = f"anullsrc=r={sample_rate}:cl=stereo"
        filters.append(f"{source},atrim=end_sample={duration}[a{index}]")
    if sound == "both":
        # Extend the first side by reflecting its final 40 ms. It overlaps the
        # next clip, keeping the incoming waveform at its picture timestamp.
        fade = min(1920, round(first.count * sample_rate / first.fps),
                   round((second.count - cut) * sample_rate / first.fps))
        tail = round(first.count * sample_rate / first.fps) - fade
        filters.extend(["[a0]asplit[body][tail]", f"[tail]atrim=start_sample={tail},areverse,asetpts=N/SR/TB[extra]",
                        "[body][extra]concat=n=2:v=0:a=1[extended]",
                        f"[extended][a1]acrossfade=ns={fade}:c1=qsin:c2=qsin[audio]"])
    else:
        filters.append("[a0][a1]concat=n=2:v=0:a=1[audio]")
    run(["-y", "-v", "error", "-xerror", "-copyts", "-i", str(picture), *inputs,
         "-filter_complex_threads", "1", "-filter_complex", ";".join(filters), "-map", "0:v:0",
         "-map", "[audio]", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
         "-movflags", "+faststart", str(output)], "the joined sound could not be encoded")
