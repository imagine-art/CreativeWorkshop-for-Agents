"""Reading the clips and the song of a beat edit, and writing the finished video, one shot after the other."""
import os
import re
import shutil
import subprocess
import tempfile
import zipfile
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction

import imageio_ffmpeg
import numpy as np

import mic_sync

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
SOUND = 48000
VIDEOS = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v", ".mpg", ".mpeg", ".mts", ".m2ts"}
MOST_CLIPS, MOST_BYTES = 500, 20 * 1024 ** 3
LONGEST_CLIP, LONGEST_MUSIC = 3600, 900     # seconds
STEP, SMALL = 0.1, 96                       # how often and how wide the clips are looked at
NEW_SCENE, DARK = 30.0, 6.0                 # levels of 255: a change that is a cut, and a spread that is an empty picture
RATES = {"23.98": Fraction(24000, 1001), "29.97": Fraction(30000, 1001), "59.94": Fraction(60000, 1001)}
SHAPES = {"16:9": Fraction(16, 9), "9:16": Fraction(9, 16), "1:1": Fraction(1), "4:5": Fraction(4, 5)}
Stop = mic_sync.Stop


@dataclass
class Clip:
    name: str
    path: str
    seconds: float
    fps: Fraction
    size: tuple                 # as shown: turned upright, with square pixels
    sound: bool
    matrix: str                 # how its colours are stored
    motion: np.ndarray = None   # per STEP
    scenes: list = None         # stretches without a cut inside


def _order(name):
    """2.mp4 comes before 10.mp4."""
    return [int(part) if part.isdigit() else part.casefold() for part in re.split(r"(\d+)", name)]


def _unpack(path, work):
    found = []
    try:
        with zipfile.ZipFile(path) as archive:
            entries = [e for e in archive.infolist() if not e.is_dir()
                       and os.path.splitext(e.filename)[1].lower() in VIDEOS
                       and not any(part.startswith((".", "__MACOSX")) for part in e.filename.split("/"))]
            size = sum(e.file_size for e in entries)
            if len(entries) > MOST_CLIPS or size > min(MOST_BYTES, shutil.disk_usage(work).free * 0.8):
                raise Stop("archive.too-large", f"the ZIP holds {len(entries)} clips of {size / 1e9:.1f} GB together",
                           f"use at most {MOST_CLIPS} clips that fit on the disk")
            for n, entry in enumerate(sorted(entries, key=lambda e: _order(e.filename))):
                target = os.path.join(work, f"clip-{n}{os.path.splitext(entry.filename)[1].lower()}")   # never the name from the ZIP
                with archive.open(entry) as source, open(target, "wb") as out:
                    shutil.copyfileobj(source, out, 1 << 20)
                found.append((entry.filename, target))
    except (zipfile.BadZipFile, RuntimeError, NotImplementedError, EOFError) as error:
        raise Stop("archive.broken", f"the ZIP cannot be read: {error}", "make a new ZIP without a password") from None
    if not found:
        raise Stop("archive.no-clips", "there is no video in the ZIP", "put clips such as MP4 or MOV files in it")
    return found


def _about(name, path):
    text = mic_sync._streams(path)
    line = next((row for row in text.splitlines() if ": Video:" in row and "attached pic" not in row), "")
    size, rate = re.search(r"\b(\d{2,5})x(\d{2,5})\b", line), re.search(r"([\d.]+) fps", line)
    if not size or not rate:
        raise Stop("video.unreadable", f"{name} has no readable picture", "export this clip again as MP4, or leave it out")
    if re.search(r"smpte2084|arib-std-b67|dovi", line, re.IGNORECASE):
        raise Stop("video.hdr", f"{name} is an HDR clip, and its colours would come out wrong", "convert it to SDR first")
    width, height = Fraction(size[1]), int(size[2])
    pixel = re.search(r"SAR (\d+):(\d+)", line)
    if pixel and int(pixel[1]) and int(pixel[2]):
        width *= Fraction(int(pixel[1]), int(pixel[2]))
    turned = re.search(r"rotation of (-?[\d.]+) degrees", text)
    if turned and round(float(turned[1]) / 90) % 2:
        width, height = height, width
    fps = RATES.get(rate[1]) or Fraction(rate[1])
    matrix = "bt709" if "bt709" in line or (min(int(size[1]), int(size[2])) >= 720 and not re.search("smpte170m|bt470bg|bt601", line)) else "bt601"
    return Clip(name, path, 0.0, min(max(fps, Fraction(10)), Fraction(60)), (float(width), float(height)), ": Audio:" in text, matrix)


def _look(clip):
    """Measure the length of a clip, how much moves in it, and where it changes to another scene."""
    height = max(2, round(SMALL * clip.size[1] / clip.size[0] / 2) * 2)
    cells = SMALL * height
    command = [FFMPEG, "-v", "error", "-nostdin", "-i", clip.path, "-map", "0:V:0", "-an", "-vf",
               f"fps={round(1 / STEP)}:start_time=0,scale={SMALL}:{height}:flags=area,format=gray",
               "-f", "rawvideo", "-"]
    motion, before = [], None
    with tempfile.TemporaryFile() as errors, subprocess.Popen(command, stdout=subprocess.PIPE, stderr=errors) as process:
        while len(frame := process.stdout.read(cells)) == cells:
            now = np.frombuffer(frame, np.uint8).astype(np.float32)
            if before is not None:
                change = now - before
                brighter = abs(float(change.mean()))
                motion.append((float(np.abs(change - change.mean()).mean()), brighter, float(now.std())))
            before = now
            if len(motion) * STEP > LONGEST_CLIP:
                process.kill()
                raise Stop("video.too-long", f"{clip.name} is longer than an hour", "cut it into parts first")
        if process.wait() or before is None:
            errors.seek(0)
            detail = errors.read().decode("utf-8", "replace").strip().splitlines()[-1:]
            raise Stop("video.unreadable", f"{clip.name} cannot be read to its end: {' '.join(detail)}",
                       "export this clip again, or leave it out")
    rows = np.array(motion or [(0, 0, 0)])
    usual = np.array([np.median(rows[max(0, n - 5):n + 6, 0]) for n in range(len(rows))])
    cuts = [n for n in range(len(rows)) if rows[n, 0] > max(NEW_SCENE, 4 * usual[n])]
    steady = np.minimum(rows[:, 0], np.percentile(rows[:, 0], 95))       # one jerk of the camera is not the best part
    clip.motion = np.where(rows[:, 2] < DARK, 0, steady)
    # A cut lies somewhere between two looks, so neither side comes closer than one look.
    edges = [(0.0, None)] + [(n * STEP, (n + 1) * STEP) for n in cuts]
    clip.scenes = [((after if after is not None else 0.0), (edges[k + 1][0] if k + 1 < len(edges) else clip.seconds))
                   for k, (_, after) in enumerate(edges)]
    clip.scenes = [(a, b) for a, b in clip.scenes if b - a > 2 * STEP]
    return clip


def _length(clip):
    """Until when there is a picture. The length in the header may be that of the sound."""
    done = subprocess.run([FFMPEG, "-hide_banner", "-nostdin", "-i", clip.path, "-map", "0:V:0", "-c", "copy", "-f", "null", "-"],
                          capture_output=True, text=True, encoding="utf-8", errors="replace")
    ends = re.findall(r"time=(\d+):(\d+):([\d.]+)", done.stderr)
    if done.returncode or not ends:
        raise Stop("video.unreadable", f"{clip.name} cannot be read", "export this clip again, or leave it out")
    hours, minutes, seconds = ends[-1]
    clip.seconds = int(hours) * 3600 + int(minutes) * 60 + float(seconds)
    return clip


def clips_of(path, work, look=True):
    clips = [_length(_about(name, file)) for name, file in _unpack(path, work)]
    if look:
        clips = [_look(clip) for clip in clips]
        if not any(clip.scenes for clip in clips):
            raise Stop("video.not-enough-footage", "every clip is shorter than a quarter of a second", "add longer clips")
    return clips


def music(path, work):
    """The song as stereo samples. They stay on the disk until they are needed."""
    target = os.path.join(work, "music.raw")
    done = subprocess.run([FFMPEG, "-v", "error", "-nostdin", "-i", path, "-map", "0:a:0", "-ar", str(SOUND), "-ac", "2",
                           "-t", str(LONGEST_MUSIC + 1), "-f", "f32le", target], capture_output=True)
    if done.returncode or not os.path.getsize(target):
        raise Stop("audio.unreadable", "no sound could be read from the music", "convert it to MP3 or WAV first")
    song = np.fromfile(target, "<f4").reshape(-1, 2)
    if len(song) > LONGEST_MUSIC * SOUND:
        raise Stop("audio.too-long", f"the music is longer than {LONGEST_MUSIC // 60} minutes", "cut out the part you need first")
    return song


def common_rate(clips):
    """The frame rate most clips have, so that most of them keep every frame."""
    counts = Counter(clip.fps for clip in clips)
    return max(counts, key=lambda fps: (counts[fps], fps))


def canvas(clips, aspect):
    shapes = Counter(round(clip.size[0] / clip.size[1], 2) for clip in clips)
    like = next(clip for clip in clips if round(clip.size[0] / clip.size[1], 2) == max(shapes, key=shapes.get))
    shape = SHAPES.get(aspect) or Fraction(like.size[0] / like.size[1])
    short = min(1080.0, float(np.median([min(clip.size) for clip in clips])))
    width, height = (short * shape, short) if shape >= 1 else (short, short / shape)
    shrink = min(1.0, 1920 / max(width, height))
    return tuple(max(2, 2 * round(float(side) * shrink / 2)) for side in (width, height))


def _tags(matrix):
    space = matrix if matrix == "bt709" else "smpte170m"
    return ["-color_range", "tv", "-colorspace", space, "-color_primaries", space, "-color_trc", space]


ROUNDED = 0.001        # seconds; a time rounded up in the cut list must not skip the frame it names


def _picture(clip, size, fit, fps, matrix):
    width, height = size
    shown = clip.size[0] / clip.size[1]
    larger = (shown > width / height) == (fit == "cover")
    scaled = (max(2, 2 * round(height * shown / 2)), height) if larger else (width, max(2, 2 * round(width / shown / 2)))
    if fit == "cover":
        scaled = max(scaled[0], width), max(scaled[1], height)
        frame = f"crop={width}:{height}"
    else:
        scaled = min(scaled[0], width), min(scaled[1], height)
        frame = f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2"
    # Colours are only converted where a clip differs from the others: even the same colours would lose a little.
    colours = "" if clip.matrix == matrix else f":in_color_matrix={clip.matrix}:out_color_matrix={matrix}"
    return (f"setpts=PTS-STARTPTS,fps={fps},scale={scaled[0]}:{scaled[1]}:flags=bicubic{colours}:out_range=tv,"
            f"{frame},setsar=1,format=yuv420p")


def _shot(clip, cut, count, fps, size, fit, matrix):
    """The frames of one shot, one at a time."""
    size_in_bytes = size[0] * size[1] * 3 // 2
    command = [FFMPEG, "-v", "error", "-nostdin", "-ss", f"{max(0, cut['from'] - ROUNDED):.4f}", "-i", clip.path, "-map", "0:V:0", "-an",
               "-vf", _picture(clip, size, fit, fps, matrix), "-frames:v", str(count), "-f", "rawvideo", "-"]
    frame, made = None, 0
    with tempfile.TemporaryFile() as errors, subprocess.Popen(command, stdout=subprocess.PIPE, stderr=errors) as process:
        try:
            while made < count and len(data := process.stdout.read(size_in_bytes)) == size_in_bytes:
                frame, made = data, made + 1
                yield frame
        finally:
            process.kill()
        if made < count - 2 or frame is None:
            errors.seek(0)
            raise Stop("video.unreadable", f"{clip.name} ended {(count - made) / float(fps):.2f} seconds too early: "
                       + errors.read().decode("utf-8", "replace").strip()[-200:], "export this clip again, or leave it out")
    for _ in range(count - made):           # the last frame of a clip can be shown longer than the others
        yield frame


def _own_sound(clip, cut, count):
    done = subprocess.run([FFMPEG, "-v", "error", "-nostdin", "-ss", f"{cut['from']:.4f}", "-i", clip.path, "-map", "0:a:0",
                           "-af", f"aresample={SOUND}:async=1:first_pts=0", "-ac", "2", "-t", f"{count / SOUND:.6f}", "-f", "f32le", "-"],
                          capture_output=True)
    heard, sound = np.frombuffer(done.stdout[:len(done.stdout) // 8 * 8], "<f4").reshape(-1, 2)[:count], np.zeros((count, 2), np.float32)
    sound[:len(heard)] = heard
    edge = min(SOUND // 100, count // 2)            # 10 ms, or every cut would click
    slope = np.linspace(0, 1, edge, dtype=np.float32)[:, None]
    sound[:edge] *= slope
    sound[count - edge:] *= slope[::-1]
    return sound


def render(path, work, cuts, clips, total, fps, size, fit, sound, keep_sound):
    ends = [cut["frame"] for cut in cuts[1:]] + [total]
    matrix = Counter(clips[cut["clip"]].matrix for cut in cuts).most_common(1)[0][0]
    if keep_sound:
        for cut, end in zip(cuts, ends):
            left, right = round(cut["frame"] / fps * SOUND), min(round(end / fps * SOUND), len(sound))
            if clips[cut["clip"]].sound:
                sound[left:right] += keep_sound * _own_sound(clips[cut["clip"]], cut, right - left)
    peak = float(np.abs(sound).max())
    if peak > 0.98:
        sound *= 0.98 / peak
    track = os.path.join(work, "sound.raw")
    sound.astype("<f4").tofile(track)
    command = [FFMPEG, "-v", "error", "-nostdin", "-y",
               "-f", "rawvideo", "-pixel_format", "yuv420p", "-video_size", f"{size[0]}x{size[1]}", "-framerate", str(fps),
               *_tags(matrix), "-i", "-",
               "-f", "f32le", "-ar", str(SOUND), "-ac", "2", "-i", track, "-map", "0:v", "-map", "1:a",
               "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
               *_tags(matrix),
               "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", path]
    with tempfile.TemporaryFile() as errors, subprocess.Popen(command, stdin=subprocess.PIPE, stderr=errors) as writer:
        try:
            for cut, end in zip(cuts, ends):
                for frame in _shot(clips[cut["clip"]], cut, end - cut["frame"], fps, size, fit, matrix):
                    writer.stdin.write(frame)
            writer.stdin.close()
        except OSError:
            pass                            # the encoder says why, below
        except BaseException:
            writer.kill()
            raise
        if writer.wait():
            errors.seek(0)
            raise RuntimeError(errors.read().decode("utf-8", "replace").strip()[-400:])
    return round(20 * np.log10(peak / 0.98), 2) if peak > 0.98 else 0.0
