"""What an audiobook needs besides its sound: chapter names, exact chapter times, levels and tags."""
import os
import re
import struct

MOST_CHAPTERS = 200
RATES = (8000, 11025, 12000, 16000, 22050, 24000, 32000, 44100, 48000)
KILOBITS = {"small": 32, "normal": 64, "high": 96}      # for each channel
CEILING_DB = -1.5       # room for the peaks that compression adds
SILENT_LUFS = -69.0     # the meter shows -70 for silence and for less than 0.4 seconds of sound
MOST_GAIN_DB = 30.0     # more would only bring up the noise of an almost empty recording


def read_titles(data, count):
    """The chapter names of a text file, one for each recording."""
    text = data.decode("utf-16" if data[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig", "replace")
    titles = [" ".join(line.split()) for line in text.splitlines() if line.strip()]
    if len(titles) != count:
        raise ValueError(f"the list has {len(titles)} chapter names, but there are {count} recordings")
    return titles


def common_rate(rates):
    """The lowest rate that players know and that keeps the sound of every recording, up to 48 kHz."""
    return next((rate for rate in RATES if rate >= max(rates)), RATES[-1])


def read_measurement(log):
    """(samples, loudness, highest peak) from what the meters print at the end."""
    samples = re.findall(r"Number of samples:\s*(\d+)", log)
    loudness = re.findall(r"^\s*I:\s*(-?[\d.]+|-?inf|nan) LUFS", log, re.MULTILINE)
    peak = re.findall(r"^\s*Peak:\s*(-?[\d.]+|-?inf|nan) dBFS", log, re.MULTILINE)
    if not samples or not int(samples[-1]):
        return 0, None, None
    level = float(loudness[-1]) if loudness else float("-inf")
    return int(samples[-1]), level if level > SILENT_LUFS else None, float(peak[-1]) if peak else None


def _boxes(data):
    """The (kind, content) of the boxes that an MP4 file is made of."""
    at = 0
    while at + 8 <= len(data):
        length, kind, head = struct.unpack(">I", data[at:at + 4])[0], data[at + 4:at + 8], 8
        if length == 1 and at + 16 <= len(data):
            length, head = struct.unpack(">Q", data[at + 8:at + 16])[0], 16
        length = length or len(data) - at
        if length < head:
            return
        yield kind, data[at + head:at + length]
        at += length


def _index(path):
    """The index of an MP4 or MOV file, without reading its sound and picture, or nothing."""
    size, at = os.path.getsize(path), 0
    with open(path, "rb") as f:
        while at + 8 <= size:
            f.seek(at)
            head = f.read(16)
            length, start = struct.unpack(">I", head[:4])[0], 8
            if length == 1 and len(head) == 16:
                length, start = struct.unpack(">Q", head[8:])[0], 16
            length = length or size - at
            if length < start:
                return None
            if head[4:8] == b"moov":
                f.seek(at + start)
                return f.read(min(length, size - at) - start)
            at += length
    return None


def _mp4_seconds(index):
    """How long the first sound track of an MP4 plays. Cuts made without a new export are in its edit list."""
    def clock(header):      # (ticks in a second, length in ticks)
        return struct.unpack(">IQ", header[20:32]) if header[0] else struct.unpack(">II", header[12:20])

    movie = dict(_boxes(index))
    for kind, track in _boxes(index):
        parts = dict(_boxes(track)) if kind == b"trak" else {}
        media = dict(_boxes(parts.get(b"mdia", b"")))
        if media.get(b"hdlr", b"")[8:12] != b"soun":
            continue
        edits, played = dict(_boxes(parts.get(b"edts", b""))).get(b"elst", b""), 0
        if edits:
            form = ">Qq4x" if edits[0] else ">Ii4x"
            count = struct.unpack(">I", edits[4:8])[0]
            for length, begins in struct.iter_unpack(form, edits[8:8 + count * struct.calcsize(form)]):
                played += length if begins >= 0 else 0      # -1 is a wait before the sound
        ticks, length = clock(movie[b"mvhd"]) if played else clock(media[b"mdhd"])
        return (played or length) / ticks or None           # a live recording has zeros here
    return None


def _tracks(log):
    """What FFmpeg prints about each track of a file, without pictures of a cover."""
    found = re.split(r"^\s*Stream #0:", log.split("Stream mapping:")[0], flags=re.MULTILINE)[1:]
    return [track for track in found if "(attached pic)" not in track.split("\n")[0]]


def several_tracks(log):
    """Then the length of the file is that of its longest track, which may be the picture."""
    return len(_tracks(log)) > 1


def sound_seconds(path, log):
    """The length that a file states for its first sound track, or nothing when it has none for single tracks."""
    sound = next(track for track in _tracks(log) if "Audio:" in track.split("\n")[0])
    stated = re.search(r"^\s*DURATION(?:-\w+)?\s*: (\d+):(\d+):(\d+(?:\.\d+)?)", sound, re.MULTILINE)
    if stated:          # Matroska and WebM write where the track ends
        begins = re.search(r", start (\d+\.\d+)", sound.split("\n")[0])
        return int(stated[1]) * 3600 + int(stated[2]) * 60 + float(stated[3]) - (float(begins[1]) if begins else 0)
    if not re.search(r"^Input #0, mov,", log, re.MULTILINE):
        return None
    try:
        return _mp4_seconds(_index(path) or b"")
    except (struct.error, KeyError, IndexError, ZeroDivisionError):       # an index that is itself damaged
        return None


def missing(log, samples, rate, sound=None):
    """(readable, stated) seconds when a recording ends before the length that its file states, or nothing.

    FFmpeg leaves out what it cannot read and carries on, so a damaged chapter would lose its end without a word.
    `sound` is the length of the sound track alone, where that is known.
    """
    if sound is not None:
        return (samples / rate, sound) if samples / rate < sound - 0.15 else None
    stated = re.search(r"Duration: (\d+):(\d+):(\d+(?:\.\d+)?)", log)
    if not stated or "Estimating duration from bitrate" in log:       # then the length is only a guess
        return None
    seconds = int(stated[1]) * 3600 + int(stated[2]) * 60 + float(stated[3])
    return (samples / rate, seconds) if samples / rate < seconds - 0.15 else None


def gain(loudness, target):
    """One change for the whole chapter, so that loud and quiet words keep their distance."""
    return 0.0 if loudness is None else round(min(MOST_GAIN_DB, target - loudness), 2)


def spans(samples, pause):
    """[(start, end)] in samples. The pause belongs to the chapter before it."""
    found, start = [], 0
    for number, length in enumerate(samples, 1):
        end = start + length + (pause if number < len(samples) else 0)
        found.append((start, end))
        start = end
    return found


def _tag(name, value):
    escaped = re.sub(r"([=;#\\])", r"\\\1", " ".join(value.split()))
    return f"{name}={escaped}\n"


def tags(title, author, narrator, chapters, rate):
    """The tags and chapters in the text form that FFmpeg reads. media_type 2 tells players that this is a book."""
    text = ";FFMETADATA1\n" + _tag("title", title) + _tag("album", title) + "genre=Audiobook\nmedia_type=2\n"
    if author.strip():
        text += _tag("artist", author) + _tag("album_artist", author)
    if narrator.strip():
        text += _tag("composer", narrator)      # where audiobook players look for the narrator
    for name, (start, end) in chapters:
        text += f"[CHAPTER]\nTIMEBASE=1/{rate}\nSTART={start}\nEND={end}\n" + _tag("title", name)
    return text
