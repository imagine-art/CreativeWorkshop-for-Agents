"""Inspect local source media and stream safe ZIP members."""

from dataclasses import dataclass
from fractions import Fraction as F
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import subprocess
import unicodedata
from zipfile import ZipFile

import imageio_ffmpeg

from edit_time import EditError, timecode


MEDIA_EXTENSIONS = {".mp4", ".m4v", ".mov", ".mxf", ".mkv", ".avi", ".webm",
                    ".wav", ".aif", ".aiff", ".m4a", ".aac", ".flac", ".mp3", ".ogg"}
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
SOUND_JOIN = F(5, 1000)     # Containers round packet times. A shorter hole is not a gap in the recording.


@dataclass(frozen=True)
class Media:
    path: Path
    fps: F | None
    sample_rate: int | None
    picture: tuple
    sound: tuple
    audio_parts: tuple
    start: F = F(0)     # The timecode recorded in the file, in seconds.
    stray: F = F(0)     # Largest distance of a picture timestamp from the constant frame grid.


def safe_name(value):
    parts = value.rstrip("/").split("/")
    if (any(part in ("", ".", "..") or part.endswith((" ", ".")) for part in parts)
            or any(char in value for char in '\\:*?"<>|\0')
            or any(ord(char) < 32 for char in value)
            or any(re.fullmatch(r"CON|PRN|AUX|NUL|COM[1-9¹²³]|LPT[1-9¹²³]",
                                part.split(".")[0], re.I) for part in parts)):
        raise EditError(f"Unsafe archive path {value!r}")
    return unicodedata.normalize("NFC", value.rstrip("/"))


def member_name(item):
    """Macs store UTF-8 names without the flag that says so."""
    if not item.flag_bits & 0x800:
        try:
            return item.orig_filename.encode("cp437").decode("utf-8")
        except UnicodeError:
            pass
    return item.orig_filename


def zip_members(archive):
    """Map usable names to members. A problem name maps to its error, raised only if that file is needed."""
    members, seen = {}, {}
    for item in archive.infolist():
        try:
            path = safe_name(member_name(item))
        except EditError:
            continue
        key = path.casefold()
        if key in seen:
            members[path] = members[seen[key]] = EditError(f"Duplicate ZIP path {path!r}")
            continue
        mode = stat.S_IFMT(item.external_attr >> 16)
        if mode not in (0, stat.S_IFDIR, stat.S_IFREG) or item.flag_bits & 1:
            members[path], seen[key] = EditError(f"Unsupported ZIP member {path!r}"), path
            continue
        if (item.is_dir() or path == "__MACOSX" or path.startswith("__MACOSX/")
                or PurePosixPath(path).name.startswith("._") or PurePosixPath(path).name == ".DS_Store"):
            continue
        members[path], seen[key] = item, path
    return members


def stage_media(paths, archive_path, mode, temporary, copies):
    if archive_path and mode != "copy":
        raise EditError("A media ZIP requires media=copy")
    staged = {}
    if archive_path:
        with ZipFile(archive_path, allowZip64=True) as archive:
            entries = zip_members(archive)
            wanted = {}
            for key, value in paths.items():
                path = safe_name(value)
                if path not in entries:
                    raise EditError(f"Missing ZIP media {key!r}: {path!r}")
                if isinstance(entries[path], EditError):
                    raise entries[path]
                wanted[key] = entries[path]
            size = sum(entry.file_size for entry in set(wanted.values()))
            if shutil.disk_usage(temporary).free < (1 + copies) * size + 64 * 1024 * 1024:
                raise EditError("Not enough free disk space for extracted media and the project bundle")
            extracted = {}
            for key, entry in sorted(wanted.items()):
                if entry not in extracted:
                    basename = PurePosixPath(safe_name(member_name(entry))).name
                    folder = temporary / f"source-{len(extracted):04d}"
                    folder.mkdir()
                    destination = folder / basename
                    with archive.open(entry) as src, destination.open("wb") as out:
                        shutil.copyfileobj(src, out, length=1024 * 1024)
                    extracted[entry] = destination
                staged[key] = extracted[entry]
    else:
        for key, value in paths.items():
            path = Path(value)
            if not path.is_absolute():
                raise EditError(f"Media {key!r} needs an absolute path. The runtime provides a stored copy of the "
                                "cut list, so its original folder is unavailable. Use an absolute path or a media ZIP.")
            if not path.is_file():
                raise EditError(f"Media {key!r} does not exist: {value!r}")
            staged[key] = path.resolve()
    for key, path in staged.items():
        if path.suffix.lower() not in MEDIA_EXTENSIONS:
            raise EditError(f"Unsupported media type for {key!r}: {path.suffix!r}")
    return staged


def picture_rate(times, tick):
    """Find the constant rate whose frame grid fits every timestamp, and how far they stray from it."""
    if len(times) < 2:
        return None, F(0)
    average = (len(times) - 1) / (times[-1] - times[0])
    choices = {F(n) for n in range(1, 121)} | {F(n * 1000, 1001) for n in (24, 30, 48, 60, 120)}
    choices.add(average.limit_denominator(1001))
    best = None
    for rate in sorted(choices, key=lambda value: abs(value - average))[:6]:
        stray = max(abs(at - times[0] - F(i) / rate) for i, at in enumerate(times))
        # Prefer a standard rate: rounding to container ticks explains two ticks.
        rank = (stray > 2 * tick, rate.denominator not in (1, 1001), stray)
        if best is None or rank < best[0]:
            best = rank, rate, stray
    return best[1], best[2]


def inspect_media(key, path):
    """Read packet times. Decoding hours of 4K only to learn its length would take far longer."""
    command = [FFMPEG, "-hide_banner", "-nostdin", "-nostats", "-xerror", "-protocol_whitelist", "file,pipe",
               "-i", str(path), "-map", "0:V:0?", "-map", "0:a:0?", "-c", "copy", "-f", "framecrc", "-"]
    done = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace")
    ticks, kinds, sample_rate, times, blocks = {}, {}, None, [], []
    for row in done.stdout.splitlines():
        header = re.match(r"#(tb|media_type|sample_rate) (\d+): (\S+)", row)
        if header:
            field, stream, value = header.groups()
            if field == "tb":
                ticks[stream] = F(value)
            elif field == "media_type":
                kinds[stream] = value
            else:
                sample_rate = int(value)
        elif not row.startswith("#"):
            stream, _, pts, duration, *rest = [part.strip() for part in row.split(",")]
            flags = next((int(part[2:], 16) for part in rest if part.startswith("F=")), 0)
            if flags & 4:  # Decoder start-up packets are not part of the recording.
                continue
            at, length = int(pts) * ticks[stream], int(duration) * ticks[stream]
            if kinds[stream] == "video" and at >= 0:
                times.append(at)
            elif kinds[stream] == "audio" and at + length > 0:
                blocks.append((max(at, F(0)), at + length))
    if done.returncode or not (times or blocks):
        problem = next((row.strip() for row in done.stderr.splitlines() if re.search("error|invalid", row, re.I)), "")
        raise EditError(f"Cannot read media {key!r}: {problem[:300] or 'no readable picture or sound'}")
    fps, stray, picture, start = None, F(0), (F(0), F(0)), F(0)
    if times:
        times.sort()
        fps, stray = picture_rate(times, ticks[next(i for i, kind in kinds.items() if kind == "video")])
        if fps is None or not 1 <= fps <= 120 or stray > 1 / (2 * fps):
            raise EditError(f"Media {key!r} has a variable frame rate. Convert it to a constant frame rate first.")
        picture = times[0], times[0] + F(len(times)) / fps
        label = re.search(r"^\s*timecode\s*: (\S+)", done.stderr, re.M)
        if label:
            try:
                start = F(timecode(label[1], fps)[0]) / fps
            except EditError:
                start = F(0)
    parts = []
    for at, end in sorted(blocks):
        if parts and at <= parts[-1][1] + SOUND_JOIN:
            parts[-1] = parts[-1][0], max(parts[-1][1], end)
        else:
            parts.append((at, end))
    sound = (parts[0][0], parts[-1][1]) if parts else (F(0), F(0))
    return Media(path, fps, sample_rate if parts else None, picture, sound, tuple(parts), start, stray)
