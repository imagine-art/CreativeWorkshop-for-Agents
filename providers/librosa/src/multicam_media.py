"""Bounded ZIP extraction, media inspection, and streaming render for multicam."""

from bisect import bisect_left
from contextlib import ExitStack
from dataclasses import dataclass
from fractions import Fraction
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import subprocess
import tempfile
import zipfile

import numpy as np

import mic_sync
from multicam_edit import merge_ranges


FFMPEG = mic_sync.FFMPEG
SOUND = mic_sync.SOUND
VIDEO_SUFFIXES = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}
METADATA_LIMIT = 1_000_000
CUT_LIST_LIMIT = 8 * 1024 ** 2     # what is written must also be accepted again as the edit input
MEMBER_LIMIT = 128
DISK_RESERVE = 1024 ** 3


def refuse(code, message, fix):
    raise mic_sync.Stop(f"multicam.{code}", message, fix)


def json_object(path, limit=METADATA_LIMIT):
    size = f"{limit / 1e6:.0f} MB"
    try:
        with open(path, "rb") as source:
            data = source.read(limit + 1)
        if len(data) > limit:
            raise ValueError(f"JSON exceeds {size}")
        document = json.loads(data)
        if not isinstance(document, dict):
            raise ValueError("the top-level value must be an object")
        return document
    except (ValueError, OSError) as exc:
        refuse("json", f"{Path(path).name}: {exc}", f"Provide a valid JSON object under {size}.")


def json_text(document):
    return json.dumps(document, indent=2) + "\n"


def check_cut_count(cuts, groups):
    """Refuse before rendering when the finished cut list would be too long to replay."""
    longest = max((media.name for sources in groups.values() for media in sources), key=lambda name: len(json.dumps(name)))
    filled = [dict(cut, sources=[{"angle": angle, "file": longest, "frame": 10 ** 6, "time_seconds": 3599.0123456789012}
                                 for angle in (cut["angle"] if isinstance(cut["angle"], list) else [cut["angle"]])])
              for cut in cuts]
    if len(json_text({"cuts": filled})) > CUT_LIST_LIMIT - METADATA_LIMIT:     # the rest of the report is small
        refuse("cuts", f"{len(cuts)} cuts make the cut list too long to replay",
               "Use a longer minimum shot, fewer supplied cuts, or shorter takes.")


def hidden(name):
    """macOS adds resource files next to every video when it makes a ZIP."""
    return any(part.startswith((".", "__MACOSX")) for part in name.split("/"))


def extract_archive(path, folder, size_limit=None):
    files = {}
    try:
        with zipfile.ZipFile(path, allowZip64=True) as archive:
            entries = archive.infolist()
            if len(entries) > MEMBER_LIMIT:
                raise ValueError(f"the ZIP contains more than {MEMBER_LIMIT} entries")
            names = set()
            expanded = 0
            for entry in entries:
                name = entry.orig_filename.rstrip("/")
                parts = name.split("/")
                mode = stat.S_IFMT(entry.external_attr >> 16)
                if (not name or any(part in ("", ".", "..") for part in parts)
                        or any(c in name for c in ("\\", ":", "\0"))
                        or mode not in (0, stat.S_IFREG, stat.S_IFDIR)
                        or entry.flag_bits & 1):
                    raise ValueError(f"unsafe ZIP member {entry.orig_filename!r}")
                key = name.casefold()
                if key in names:
                    raise ValueError(f"duplicate ZIP member {name!r}")
                names.add(key)
                if hidden(name):
                    continue
                expanded += entry.file_size
            if size_limit is not None and expanded > size_limit:
                raise ValueError(f"ZIP expands to {expanded} bytes, above the {size_limit}-byte limit")
            capacity = max(0, shutil.disk_usage(folder).free - DISK_RESERVE)
            if expanded > capacity:
                raise ValueError(f"ZIP expands to {expanded} bytes, but only {capacity} bytes fit "
                                 "after reserving 1 GiB for temporary output")
            for index, entry in enumerate(entries):
                if entry.is_dir() or hidden(entry.filename):
                    continue
                safe_path = Path(folder, f"input-{index}{PurePosixPath(entry.filename).suffix.lower()}")
                if entry.filename == "cameras.json" and entry.file_size > METADATA_LIMIT:
                    raise ValueError("cameras.json exceeds 1 MB")
                with archive.open(entry) as source, safe_path.open("wb") as out:
                    shutil.copyfileobj(source, out, length=1024 * 1024)
                files[entry.filename] = safe_path
    except (zipfile.BadZipFile, OSError, RuntimeError, ValueError, NotImplementedError) as exc:
        refuse("archive", str(exc), "Supply a ZIP of local camera clips and check available disk space.")
    return files


@dataclass
class Media:
    name: str
    path: Path
    stamps: tuple
    end: Fraction
    fps: str
    shape: tuple
    sar: Fraction
    audio: list
    channels: int
    streams: str
    clock: object = None
    color: tuple = ()

    def mapped(self, time, picture=False):
        if self.clock is None:
            return time
        shift = self.clock.offset + (self.clock.nudge if picture else 0)
        return Fraction(str(shift)) + Fraction(str(self.clock.speed)) * time


def scan(path, filters):
    cmd = [FFMPEG, "-hide_banner", "-nostdin", "-xerror", "-i", str(path), *filters,
           "-fps_mode", "passthrough", "-f", "null", "-"]
    with subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                          text=True, encoding="utf-8", errors="replace") as process:
        for line in process.stderr:
            yield line
        if process.wait():
            refuse("decode", f"could not decode {Path(path).name}", "Check the file or export it again.")


def inspect(name, path, limit, picture=True):
    streams = mic_sync._streams(path)
    if not picture:
        return Media(name, path, (), Fraction(0), "", (), Fraction(1), *audio_ranges(path), streams)
    line = next((line for line in streams.splitlines() if "Video:" in line and "attached pic" not in line), "")
    nominal = re.search(r"([\d.]+) fps\b", line)
    if not nominal:
        refuse("picture", f"{name}: no nominal video rate", "Export the camera clip with a valid frame rate.")
    if re.search(r"smpte2084|arib-std-b67|dovi", line, re.IGNORECASE):
        refuse("picture", f"{name}: HDR requires an SDR conversion first", "Export SDR clips before editing.")
    base, last_duration, stamps, shape, sar = None, None, [], None, Fraction(1)
    fps, color = nominal[1], ()
    for row in scan(path, ["-map", "0:V:0", "-an", "-vf", "showinfo"]):
        if "config in time_base:" in row:
            base = Fraction(re.search(r"time_base: (\d+/\d+)", row)[1])
            rate = re.search(r"frame_rate: ([1-9]\d*/[1-9]\d*)", row)
            if rate:
                fps = rate[1]
        if not color:
            tags = re.search(r"color_range:(\S+) color_space:(\S+) color_primaries:(\S+) color_trc:(\S+)", row)
            if tags:
                color = tags.groups()
        frame = re.search(r"\bn:\s*\d+\s+pts:\s*(-?\d+).*?\bduration:\s*(\d+).*?\bsar:(\d+/\d+)\s+s:(\d+)x(\d+)", row)
        if frame and base:
            time = int(frame[1]) * base
            dimensions = int(frame[4]), int(frame[5])
            pixel_shape = Fraction(frame[3]) or Fraction(1)
            if not shape:
                shape, sar = dimensions, pixel_shape
            if (shape != dimensions or sar != pixel_shape or max(shape) > 4096 or min(shape) > 2160
                    or (stamps and time <= stamps[-1])):
                refuse("picture", f"{name}: unsupported size or changing picture shape or timestamps",
                       "Export a single picture stream up to 4K with increasing timestamps.")
            if time > limit:
                refuse("duration", f"{name} exceeds {limit} seconds", "Split the take into shorter parts.")
            stamps.append(time)
            last_duration = int(frame[2]) * base
    if not stamps:
        refuse("picture", f"{name}: no readable frames", "Choose a camera video with moving pictures.")
    if not last_duration:
        last_duration = 1 / Fraction(fps)
    end = stamps[-1] + last_duration
    return Media(name, path, tuple(stamps), end, fps, shape, sar, *audio_ranges(path), streams, color=color)


def audio_ranges(path):
    streams = mic_sync._streams(path)
    if ": Audio: " not in streams:
        return [], 0
    spans, channels = [], 0
    for row in scan(path, ["-map", "0:a:0", "-vn", "-af", "asettb=1/sr,ashowinfo"]):
        frame = re.search(r"\bpts:\s*(-?\d+).*?\bchannels:(\d+).*?\brate:(\d+)\s+nb_samples:(\d+)", row)
        if frame:
            pts, channels, rate, samples = map(int, frame.groups())
            left, right = Fraction(pts, rate), Fraction(pts + samples, rate)
            if spans and left <= spans[-1][1] + Fraction(1, rate):
                spans[-1] = spans[-1][0], max(spans[-1][1], right)
            else:
                spans.append((left, right))
    return merge_ranges(spans), channels


def matching_sound(media, path, limit):
    run([FFMPEG, "-hide_banner", "-v", "error", "-xerror", "-nostdin", "-y",
         "-i", str(media.path), "-map", "0:a:0",
         "-af", f"aresample=async=1:first_pts=0,aresample={mic_sync.RATE}:out_chlayout=mono:rematrix_maxval=1",
         "-t", str(limit + 1), "-f", "f32le", str(path)], media.name)
    return np.memmap(path, mode="r", dtype="<f4")


def run(command, name):
    done = subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    if done.returncode:
        detail = done.stderr.decode("utf-8", "replace").strip().splitlines()[-3:]
        refuse("encode", f"{name}: {' '.join(detail)}", "Check the media format and available disk space.")


def canvas(media):
    width, height = media.shape
    display_width = width * media.sar
    max_width, max_height = (1920, 1080) if display_width >= height else (1080, 1920)
    scale = min(Fraction(1), max_width / display_width, Fraction(max_height, height))
    return max(2, 2 * round(display_width * scale / 2)), max(2, 2 * round(height * scale / 2))


class PictureReader:
    def __init__(self, media, width, height, stack):
        self.media = media
        self.times = [media.mapped(time, picture=True) for time in media.stamps]
        self.size = width * height * 3 // 2
        self.index = -1
        self.frame = None
        filt = (f"scale={width}:{height}:force_original_aspect_ratio=decrease:force_divisible_by=2:"
                f"reset_sar=1,pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,setsar=1,format=yuv420p")
        self.errors = stack.enter_context(tempfile.TemporaryFile())
        self.proc = stack.enter_context(subprocess.Popen(
            [FFMPEG, "-v", "error", "-nostdin", "-xerror", "-threads", "2", "-i", str(media.path),
             "-map", "0:V:0", "-an", "-filter_threads", "1", "-vf", filt, "-fps_mode", "passthrough",
             "-c:v", "rawvideo", "-threads", "1", "-f", "rawvideo", "-"],
            stdout=subprocess.PIPE, stderr=self.errors))
        stack.callback(self.proc.kill)

    def at(self, time):
        index = bisect_left(self.times, time)
        if index == len(self.times) or (index and time - self.times[index - 1] <= self.times[index] - time):
            index -= 1
        while self.index < index:
            self.frame = self.proc.stdout.read(self.size)
            if len(self.frame) != self.size:
                self.errors.seek(0)
                detail = self.errors.read().decode("utf-8", "replace").strip()
                refuse("decode", f"{self.media.name}: video ended while rendering frame {index}: {detail}",
                       "Check the file or export it again.")
            self.index += 1
        return self.frame, abs(time - self.times[index]), index


def render_picture(path, sources, cuts, start, count, fps, shape, color):
    width, height = shape
    if any(isinstance(row["angle"], list) for row in cuts):
        width = max(4, width - width % 4)
    panel_width = width // 2
    blank = bytes([16]) * (panel_width * height) + bytes([128]) * (panel_width * height // 2)
    buffers = {}
    largest_error = 0.0
    tags = [
        flag for key, value in zip(("-color_range", "-colorspace", "-color_primaries", "-color_trc"), color)
        if value not in ("unknown", "unspecified", "reserved") for flag in (key, value)
    ]
    with tempfile.TemporaryFile(dir=path.parent) as errors, ExitStack() as stack:
        encoded = stack.enter_context(subprocess.Popen(
            [FFMPEG, "-v", "error", "-nostdin", "-y", "-f", "rawvideo",
             "-pixel_format", "yuv420p", "-video_size", f"{width}x{height}", "-framerate", str(fps),
             "-i", "-", "-an", "-c:v", "libx264", "-threads", "4", "-preset", "fast",
             "-crf", "19", "-pix_fmt", "yuv420p", *tags, str(path)],
            stdin=subprocess.PIPE, stderr=errors))
        stack.callback(encoded.kill)
        boundaries = iter(cuts[1:] + [{"frame": count}])
        current, next_cut = cuts[0], next(boundaries)
        try:
            for frame in range(count):
                if frame == next_cut["frame"]:
                    current, next_cut = next_cut, next(boundaries)
                time = start + Fraction(frame, 1) / fps
                for key, (reader, scope) in list(buffers.items()):
                    if time >= reader.media.mapped(reader.media.end, picture=True):
                        scope.close()
                        del buffers[key]
                angles = current["angle"]
                is_pair = isinstance(angles, list)
                panels = []
                for angle in angles if is_pair else [angles]:
                    if angle is None:
                        panels.append(blank)
                        continue
                    media = next((item for item in sources[angle]
                                  if item.mapped(item.stamps[0], True) <= time < item.mapped(item.end, True)), None)
                    if media is None:
                        refuse("picture", f"{angle}: no picture at output frame {frame}", "Check the coverage and cuts.")
                    key = media.name, is_pair
                    if key not in buffers:
                        scope = stack.enter_context(ExitStack())
                        reader = PictureReader(media, panel_width if is_pair else width, height, scope)
                        buffers[key] = reader, scope
                    data, error, source_frame = buffers[key][0].at(time)
                    if current["frame"] == frame:
                        current.setdefault("sources", []).append(
                            {"angle": angle, "file": media.name, "frame": source_frame,
                             "time_seconds": float(media.stamps[source_frame])})
                    largest_error = max(largest_error, float(error))
                    panels.append(data)
                picture = join_panels(panels, panel_width, height) if is_pair else panels[0]
                try:
                    encoded.stdin.write(picture)
                except OSError:             # FFmpeg stopped. On Windows this is an invalid argument and not a broken pipe.
                    break
        finally:
            try:
                encoded.stdin.close()
            except OSError:
                pass
        if encoded.wait():
            errors.seek(0)
            refuse("encode", errors.read().decode("utf-8", "replace"), "Check video encoding and free disk space.")
    return width, height, largest_error


def join_panels(panels, width, height):
    data = [np.frombuffer(panel, dtype=np.uint8) for panel in panels]
    luma = width * height
    planes = [(0, luma, width), (luma, luma * 5 // 4, width // 2),
              (luma * 5 // 4, luma * 3 // 2, width // 2)]
    return b"".join(np.concatenate([panel[left:right].reshape(-1, stride) for panel in data], axis=1).tobytes()
                    for left, right, stride in planes)


def render_sound(path, sources, start, end, microphones=()):
    """Channels in `microphones`, counted from one, are mixed into both ears. Others are left out."""
    remaining = round((end - start) * SOUND)
    total = remaining
    with open(path, "wb") as out:
        while remaining:
            at = start + Fraction(total - remaining, SOUND)
            available = [(media.mapped(right), media) for media in sources for left, right in media.audio
                         if media.mapped(left) <= at + Fraction(1, SOUND) < media.mapped(right)]
            if not available:
                refuse("sound-gap", f"main sound is missing at {float(at):.6f} s", "Choose continuous main sound.")
            right, media = max(available, key=lambda entry: entry[0])
            take = min(remaining, round((right - at) * SOUND))
            speed = media.clock.speed if media.clock else 1.0
            offset = media.clock.offset if media.clock else 0.0
            layout = mic_sync._stereo(media.streams)
            present = [channel for channel in sorted(microphones) if 1 <= channel <= media.channels]
            if present and media.channels > 1:
                summed = "+".join(f"c{channel - 1}" for channel in present)
                layout = f"pan=stereo|c0<{summed}|c1<{summed},volume=0.9,alimiter=limit=0.9:level=0:latency=1"
            sound = mic_sync._placed(media.path, offset - float(at), 1 / speed,
                                     (take + 2) / SOUND, layout)
            written = 0
            try:
                for block in sound:
                    part = block[:take - written]
                    out.write(part.astype("<f4").tobytes())
                    written += len(part)
                    if written == take:
                        break
            finally:
                sound.close()
            if written != take or take == 0:
                refuse("sound-gap", f"{media.name}: audio ended at sample {total - remaining + written}",
                       "Supply sound that covers the entire edit.")
            remaining -= take
