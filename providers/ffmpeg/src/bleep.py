"""Which moments of a recording to hide, and hiding them inside a WAV file.

Only the samples of the hidden moments are written again. All others are never touched, so they stay
exactly as they were, in every sample format and for any number of channels.

As with hidden areas in a picture, hiding too much is harmless and hiding too little is not: a word
that is hit in part is hidden as a whole, and times are rounded outwards.
"""
import array
import math
import re
import struct
import sys
import unicodedata

MOST = 0xFFFFFFFF       # bytes that fit in the size fields of a WAV file, about 4 GB. FFmpeg writes this number when more follow
RAMP = 0.005            # seconds in which the voice goes and the beep comes, so that neither clicks
JOIN = 0.1              # a shorter rest between two hidden moments is hidden as well
QUIET_PEAK = 0.1        # the beep where nothing was heard and there is no loudness to follow
STARRED = re.compile(r"[^\W\d]\*+[^\W\d]|\*\*")       # f*ck, f*** or ***, but not *laughs* or 2*3
UNWRITTEN = re.compile("[\u0591-\u05c7\u0640\u064b-\u065f\u0670]")      # vowel signs that few people type
UNSPACED = re.compile("[\u0e00-\u0eff\u1000-\u109f\u1780-\u17ff\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff]")
CLOCK = r"(?:(?:(\d+):)?(\d+):)?(\d+(?:\.\d+)?)"
MOMENT = re.compile(rf"\s*{CLOCK}\s*[-\u2013\u2014]\s*{CLOCK}\s*")


def _plain(text):
    """Lower-case letters, digits and apostrophes, with a hyphen for anything else in between."""
    text = unicodedata.normalize("NFKC", text).casefold().replace("\u2019", "'").replace("\u2018", "'")
    kept = "".join(c if c.isalnum() or c in "'*" or unicodedata.category(c)[0] == "M" else
                   "" if unicodedata.category(c) == "Cf" else " " if c.isspace() else "-"
                   for c in UNWRITTEN.sub("", text))
    return " ".join(part.strip("-'") for part in kept.split() if part.strip("-'"))


def _pattern(term):
    """The regular expression that finds a word or phrase, or None when it holds no letter or digit."""
    term = _plain(term)
    if not any(c.isalnum() for c in term):
        return None
    parts = [{" ": "[ -]", "-": "[ -]?", "*": "[^ ]*"}.get(c, re.escape(c)) for c in term]
    before = "" if UNSPACED.match(term[0]) else "(?<![^ '-])"
    # "country" is also in "country's", but "can" is not in "can't"
    after = "" if UNSPACED.match(term[-1]) else "(?![^ '-]|'(?!s(?:[ -]|$)))"
    return re.compile(before + "-?".join(parts) + after)


def terms(value):
    """The words and phrases of a comma-separated list, each with its pattern."""
    return [(term.strip(), _pattern(term)) for term in value.split(",") if term.strip()]


def find(words, wanted):
    """Which words to hide, as indices, and the wanted terms that were never said.

    words   the texts of the transcript, in order
    wanted  what `terms` gives
    """
    text, spans = "", []
    for word in words:
        word = _plain(word.replace("*", "")).replace(" ", "-")
        if text and word and not (UNSPACED.match(text[-1]) and UNSPACED.match(word)):
            text += " "         # Chinese or Thai has no spaces, so a word may be cut anywhere
        spans.append((len(text), len(text) + len(word)))
        text += word
    hidden = {i for i, word in enumerate(words) if STARRED.search(word)}
    missing = []
    for term, pattern in wanted:
        hits = [match.span() for match in pattern.finditer(text)]
        if not hits:
            missing.append(term)
        hidden.update(i for i, (a, b) in enumerate(spans) if a < b and any(a < end and b > start for start, end in hits))
    return sorted(hidden), missing


def moments(value):
    """Times such as "12.5-13.2, 1:04-1:05.5" as pairs of seconds. Raises ValueError for anything else."""
    found = []
    for part in filter(str.strip, value.split(",")):
        match = MOMENT.fullmatch(part)
        if not match:
            raise ValueError(f"{part.strip()!r} is not a start and an end")
        start, end = (int(h or 0) * 3600 + int(m or 0) * 60 + float(s)
                      for h, m, s in (match.groups()[:3], match.groups()[3:]))
        if end <= start:
            raise ValueError(f"{part.strip()!r} ends before it starts")
        found.append((start, end))
    return found


def merge(ranges):
    """Ranges (start, end, texts) in order, with those that touch or nearly touch made one."""
    out = []
    for start, end, texts in sorted(ranges, key=lambda r: r[:2]):
        if out and start - out[-1][1] < JOIN:
            out[-1] = (out[-1][0], max(out[-1][1], end), out[-1][2] + texts)
        else:
            out.append((start, end, texts))
    return out


# ---------------------------------------------------------------- samples

CODES = {"pcm_s16le": "h", "pcm_s24le": None, "pcm_s32le": "i", "pcm_f32le": "f", "pcm_f64le": "d"}
FULL = {"pcm_s16le": 1 << 15, "pcm_s24le": 1 << 23, "pcm_s32le": 1 << 31}      # floats run from -1 to 1


def _samples(data, codec):
    if CODES[codec] is None:
        return [int.from_bytes(data[i:i + 3], "little", signed=True) for i in range(0, len(data), 3)]
    values = array.array(CODES[codec])
    values.frombytes(data)
    if sys.byteorder == "big":
        values.byteswap()
    return values


def _bytes(values, codec):
    if codec in FULL:
        top = FULL[codec]
        values = [max(-top, min(top - 1, round(v))) for v in values]
    if CODES[codec] is None:
        return b"".join(v.to_bytes(3, "little", signed=True) for v in values)
    values = array.array(CODES[codec], values)
    if sys.byteorder == "big":
        values.byteswap()
    return values.tobytes()


class Wav:
    """The sound inside an open WAV file, read and written in whole frames."""

    def __init__(self, file, codec):
        self.file, self.codec = file, codec
        file.seek(0, 2)
        end = file.tell()
        file.seek(12)
        while True:
            header = file.read(8)
            if len(header) < 8:
                raise ValueError("the decoded sound has no samples")
            name, size = struct.unpack("<4sI", header)
            at = file.tell()
            if name == b"fmt ":
                _, self.channels, self.rate, _, self.block = struct.unpack("<HHIIH", file.read(14))
            elif name == b"data":
                self.start = at
                self.frames = (end - at if size == MOST else min(size, end - at)) // self.block
                return
            file.seek(at + size + size % 2)

    def span(self, start, end):
        """The frames between two times, rounded outwards and at least one. The 1e-6 keeps 0.3 s from counting as more."""
        first = min(self.frames - 1, math.floor(start * self.rate + 1e-6))
        return first, min(self.frames, max(first + 1, math.ceil(end * self.rate - 1e-6)))

    def read(self, first, count):
        self.file.seek(self.start + first * self.block)
        data = self.file.read(count * self.block)
        if len(data) != count * self.block:
            raise ValueError("the recording ended before all of its sound was read")
        return data

    def fits(self, frames):
        """Whether one file can hold this many frames of the same kind of sound."""
        size = frames * self.block
        return self.start - 8 + size + size % 2 <= MOST

    def header(self, frames):
        """The start of a file with this many frames of the same kind of sound."""
        if not self.fits(frames):
            raise ValueError("this is too long for a WAV file, which holds 4 GB at most")
        self.file.seek(0)
        head, size = bytearray(self.file.read(self.start)), frames * self.block
        struct.pack_into("<I", head, 4, self.start - 8 + size + size % 2)
        struct.pack_into("<I", head, self.start - 4, size)
        fact = head.find(b"fact", 12)
        if fact > 0:
            struct.pack_into("<I", head, fact + 8, frames)      # floating point also stores its length here
        return bytes(head)

    def write(self, first, data):
        self.file.seek(self.start + first * self.block)
        self.file.write(data)


def loudness(wav, spans):
    """The effective value (RMS) of each channel over all spans of frames, from evenly spread short looks."""
    chunk = 1024
    chunks = [(at, min(chunk, last - at)) for first, last in spans for at in range(first, last, chunk)]
    total, count = [0.0] * wav.channels, 0
    for at, length in chunks[::max(1, len(chunks) // 500)]:
        values = _samples(wav.read(at, length), wav.codec)
        for channel in range(wav.channels):
            total[channel] += sum(v * v for v in values[channel::wav.channels] if math.isfinite(v))
        count += length
    return [math.sqrt(t / count) / FULL.get(wav.codec, 1) if count else 0.0 for t in total]


def hide(wav, spans, pitch=None, volume=0.0):
    """Replace spans of frames by silence, or by a beep that is as loud as what it hides and comes from the same side."""
    full, rate, channels = FULL.get(wav.codec, 1), wav.rate, wav.channels
    peaks = [0.0] * channels
    if pitch:
        gain = 10 ** (volume / 20)
        peaks = [value * math.sqrt(2) * gain for value in loudness(wav, spans)]
        if max(peaks) < 1e-5:
            peaks = [QUIET_PEAK * gain] * channels
        peaks = [value * min(1, 0.95 / max(peaks)) * full for value in peaks]
        pitch = min(pitch, rate * 2 // 5)           # a very low sample rate cannot hold a high beep
        # whole hertz repeat every second, so one second of beep is all there is to work out
        wave = [math.sin(2 * math.pi * (pitch * n % rate) / rate) for n in range(rate)]
        second = _bytes([peak * value for value in wave for peak in peaks], wav.codec)
    else:
        wave, second = [0.0] * rate, bytes(rate * wav.block)
    for first, last in spans:
        length = last - first
        ramp = max(1, min(round(RAMP * rate), length // 2))
        for begin in (0, length - ramp) if length > 1 else (0,):
            old = _samples(wav.read(first + begin, min(ramp, length)), wav.codec)
            new = []
            for n in range(len(old) // channels):
                hidden = (n + 1) / (ramp + 1) if begin == 0 else (ramp - n) / (ramp + 1)
                beep = wave[(begin + n) % rate]
                for channel in range(channels):
                    value = old[n * channels + channel]
                    value = value if math.isfinite(value) else 0.0
                    new.append(value * (1 - hidden) + peaks[channel] * beep * hidden)
            wav.write(first + begin, _bytes(new, wav.codec))
        at = ramp
        while at < length - ramp:
            skip = at % rate
            count = min(rate - skip, length - ramp - at)
            wav.write(first + at, second[skip * wav.block:(skip + count) * wav.block])
            at += count
