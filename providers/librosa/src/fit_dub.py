"""Put every line of a spoken recording at its subtitle, without two lines ever overlapping.

A recording that holds all lines is cut at its pauses. There are more pauses than lines, so the cuts are chosen
together: each line should take about as long as its text suggests, and long pauses are better cuts than short ones.
Then every line gets a speed. The quiet after a line is used first, and only what still does not fit is spoken
faster, by overlapping short pieces of the voice where their waves agree, which leaves the pitch alone.
"""
import json
import math
import os
import re
import tempfile
import zipfile

import numpy as np
import soundfile
import soxr
from scipy import signal

from fit_music import Stop, _read

STEP = 0.005                    # seconds between two measurements of loudness
SHORT_PAUSE, SHORT_SOUND = 0.09, 0.04   # a shorter pause is part of a word; a shorter sound is a click
CLEAR = 15                      # dB the voice must stand above the quiet between its lines
LEAD, TAIL = 0.06, 0.08         # seconds kept around a line for breath and soft consonants
APART = 0.2                     # seconds between two starts that one voice can speak
MOST_PIECES = 25                # stretches of sound between pauses in one phrase
INSIDE, MISSING = 0.5, 0.1      # prices of a pause where the text has none, and of no pause at a comma
PAUSE_COUNTS = 0.6              # how much a long pause counts against a line of an unlikely length
SURE = 0.35                     # a cut whose best alternative is closer than this should be listened to
NEAR, CALM = 2.0, 0.5           # lines closer than this many seconds get similar speeds, this strongly
FADE_DOWN, FADE_UP = 0.2, 0.4   # seconds the background takes to go down and to come back
LONGEST = 5400                  # seconds
CLOCK = r"(?:(\d+):)?(\d{1,2}):(\d{2})[.,](\d{1,3})"


# ---------------------------------------------------------------- subtitles

def _seconds(hours, minutes, seconds, part):
    return int(hours or 0) * 3600 + int(minutes) * 60 + int(seconds) + int(part) / 10 ** len(part)


def _spoken(text):
    """What a voice says of a subtitle: no formatting, no [door slams], no song signs."""
    text = re.sub(r"<[^>]*>|\{[^}]*\}|\[[^\]]*\]|\([^)]*\)|[♪♫#]", " ", text.replace("\\N", " ").replace("\\n", " "))
    text = " ".join(text.split())
    return text if any(c.isalnum() for c in text) else ""


def read_subtitle(path):
    """Every subtitle in order of time: its number in the file, start, end and spoken text."""
    with open(path, "rb") as f:
        raw = f.read()
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        text = raw.decode("utf-16", "replace")
    else:
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = raw.decode("cp1252", "replace")
    found, written, lines = [], [], text.splitlines()
    for n, line in enumerate(lines):
        if line.startswith("Dialogue:"):
            parts = line.split(":", 1)[1].split(",", 9)
            times = [re.fullmatch(CLOCK, p.strip()) for p in parts[1:3]]
            if len(parts) == 10 and all(times):
                found.append((*(_seconds(*t.groups()) for t in times), parts[9]))
            continue
        times = re.match(rf"\s*{CLOCK}\s*-->\s*{CLOCK}", line)
        if times:
            words = []
            for following in lines[n + 1:]:
                if not following.strip():
                    break
                words.append(following)
            above = lines[n - 1].strip() if n else ""
            written.append(int(above) if re.fullmatch(r"[0-9]{1,9}", above) else None)
            found.append((_seconds(*times.groups()[:4]), _seconds(*times.groups()[4:]), " ".join(words)))
    if not found:
        raise Stop("subtitle.empty", "no timed lines were found in the subtitle file", "choose an SRT, VTT or ASS file with times")
    # The numbers in the file name the lines, unless one is missing or used twice. Then their order does.
    if None in written or len(set(written)) != len(found):
        written = range(1, len(found) + 1)
    cues = [{"number": n, "start": start, "end": end, "text": _spoken(words)}
            for n, (start, end, words) in zip(written, found)]
    for cue in cues:
        if cue["end"] <= cue["start"]:
            raise Stop("subtitle.times", f"subtitle {cue['number']} ends before it starts", "correct its times")
    return sorted(cues, key=lambda c: c["start"])


def _name(cue):
    text = cue["text"]
    return f"line {cue['number']} (\"{text[:40] + '…' if len(text) > 40 else text}\")"


# ---------------------------------------------------------------- finding the lines in the recording

def pieces(sound, rate):
    """Where there is a voice, as (from, to) in seconds, and how far it stands above the quiet in dB."""
    hop = max(1, round(STEP * rate))
    count = len(sound) // hop
    if not count:
        return np.zeros((0, 2)), 0.0
    power = (sound[:count * hop].astype(np.float64) ** 2).mean(axis=1).reshape(count, hop).mean(axis=1)
    loud = 10 * np.log10(np.convolve(power, np.ones(3) / 3, mode="same") + 1e-10)
    voice, quiet = np.percentile(loud, 95), np.percentile(loud, 3)
    if voice < -70:
        return np.zeros((0, 2)), 0.0
    line = max(voice - 38, quiet + 0.3 * (voice - quiet))
    edges = np.flatnonzero(np.diff(np.concatenate([[False], loud > line, [False]]).astype(int)))
    spans = (edges.reshape(-1, 2) * hop / rate).tolist()
    joined = []
    for start, end in spans:
        if joined and start - joined[-1][1] < SHORT_PAUSE:
            joined[-1][1] = end
        else:
            joined.append([start, end])
    return np.array([s for s in joined if s[1] - s[0] >= SHORT_SOUND]).reshape(-1, 2), float(voice - quiet)


def _phrases(text):
    """The parts of a line between which a voice may pause."""
    return [p for p in re.split(r"(?<=[.!?,;:…—؟،؛।])\s+|(?<=[。，、！？；：])", text) if any(c.isalnum() for c in p)]


def _walk(starts, ends, pauses, phrases):
    """cost[i, j]: the cheapest way to say the first i phrases with the first j pieces; came: pieces and phrases of
    the last step. A phrase is (line, expected seconds); phrases of one line may run together without a pause."""
    many = len(starts)
    cost = np.full((len(phrases) + 1, many + 1), np.inf)
    came = np.zeros((len(phrases) + 1, many + 1, 2), int)
    cost[0, 0] = 0
    for i in range(1, len(phrases) + 1):
        wanted = 0
        for together in range(1, i + 1):
            line, seconds = phrases[i - together]
            if line != phrases[i - 1][0]:
                break
            wanted += seconds
            new_line = i > together and phrases[i - together - 1][0] != line
            for k in range(1, min(MOST_PIECES, many) + 1):
                length = ends[k - 1:] - starts[:many - k + 1]
                price = (cost[i - together, :many - k + 1] + np.log(length / wanted) ** 2
                         + INSIDE * (k - 1) + MISSING * (together - 1))
                if new_line:
                    price = price + pauses[:many - k + 1]
                better = price < cost[i, k:]
                cost[i, k:][better], came[i, k:][better] = price[better], (k, together)
    return cost, came


def split(spans, texts):
    """The piece each line starts and ends with, and for each line how much worse the next best cut would be."""
    many, starts, ends = len(spans), spans[:, 0], spans[:, 1]
    phrases = [(n, len(p) + 4.0) for n, text in enumerate(texts) for p in _phrases(text)]     # even "No." takes a moment
    scale = max((ends - starts).sum(), 1e-3) / sum(w for _, w in phrases)
    phrases = [(n, w * scale) for n, w in phrases]
    price = -PAUSE_COUNTS * np.log(np.concatenate([[1.0], starts[1:] - ends[:-1]]))     # of a new line at each piece
    cost, came = _walk(starts, ends, price, phrases)
    if not np.isfinite(cost[-1, many]):
        raise Stop("audio.too-many-pauses", f"the recording has {many} stretches of speech between pauses, too many for "
                   f"the {len(texts)} spoken {'line' if len(texts) == 1 else 'lines'} of the subtitles",
                   "split the recording and its subtitles into parts that belong together, or give one file per line")
    at, piece, cuts = len(phrases), many, {}
    while at:
        k, together = came[at, piece]
        at, piece = at - together, piece - k
        cuts[phrases[at][0]] = int(piece)               # the first phrase of a line is reached last
    cuts = [cuts[n] for n in range(len(texts))] + [many]
    back, _ = _walk(-ends[::-1], -starts[::-1], np.concatenate([[0.0], price[:0:-1]]), phrases[::-1])
    best, margins = cost[-1, many], [np.inf]
    for n in range(1, len(texts)):
        said = sum(line < n for line, _ in phrases)
        through = cost[said, 1:many] + back[len(phrases) - said, many - 1:0:-1] + price[1:many]
        through[cuts[n] - 1] = np.inf
        margins.append(through.min() - best)
    margins.append(np.inf)
    return list(zip(cuts[:-1], [c - 1 for c in cuts[1:]])), [min(margins[n:n + 2]) for n in range(len(texts))]


def _cut(sound, rate, spans, first, last):
    """One line with a little of the quiet around it, and where the voice starts and stops in it."""
    before = spans[first, 0] - (spans[first - 1, 1] if first else 0)
    after = (spans[last + 1, 0] if last + 1 < len(spans) else len(sound) / rate) - spans[last, 1]
    lead, tail = min(LEAD, before / 2), min(TAIL, max(after, 0) / 2)
    a, b = round((spans[first, 0] - lead) * rate), round((spans[last, 1] + tail) * rate)
    clip = sound[a:b].copy()
    fade = min(round(0.005 * rate), len(clip) // 2)
    if fade:
        ramp = np.linspace(0, 1, fade, dtype=np.float32)[:, None]
        clip[:fade] *= ramp
        clip[-fade:] *= ramp[::-1]
    return {"sound": clip, "lead": lead, "length": len(clip) / rate - lead, "found_at": float(spans[first, 0])}


def _recording(path):
    sound, rate = _read(path)
    if len(sound) > LONGEST * rate:
        raise Stop("audio.too-long", f"the recording is longer than {LONGEST // 60} minutes", "do it in parts")
    return sound, rate


def from_speech(path, cues):
    sound, rate = _recording(path)
    spans, clear = pieces(sound, rate)
    if not len(spans):
        raise Stop("audio.silent", "no voice was heard in the recording", "choose the recording of the spoken lines")
    if len(cues) > 1 and clear < CLEAR:
        raise Stop("audio.no-pauses", "the voice hardly stands out from what is heard between the lines",
                   "use the voice without music, or give one file per line")
    if len(spans) < len(cues):
        raise Stop("audio.too-few-pauses", f"the subtitles have {len(cues)} spoken lines, but the recording has only "
                   f"{len(spans)} stretches of speech between pauses", "give one file per line, or record a short pause after each line")
    places, margins = split(spans, [c["text"] for c in cues])
    clips = {}
    for cue, (first, last), margin in zip(cues, places, margins):
        clips[cue["number"]] = {**_cut(sound, rate, spans, first, last), "rate": rate, "sure": bool(margin >= SURE)}
    return clips


def from_files(path, cues):
    """Lines that have a file of their own, by the number in the file name."""
    clips, wanted = {}, {c["number"] for c in cues}
    try:
        archive = zipfile.ZipFile(path)
    except zipfile.BadZipFile:
        raise Stop("archive.broken", "the file with the single lines is not a ZIP file", "put the sound files in a ZIP file") from None
    with archive, tempfile.TemporaryDirectory() as work:
        for entry in archive.infolist():
            base = os.path.basename(entry.filename)
            numbers = re.findall(r"[0-9]+", os.path.splitext(base)[0])
            if entry.is_dir() or base.startswith(".") or "__MACOSX" in entry.filename:
                continue
            if len(numbers) != 1 or int(numbers[0]) not in wanted:
                raise Stop("archive.unknown-line", f"{base!r} does not belong to a spoken subtitle",
                           "name each file after the number of its subtitle and use no other number, such as 12.wav")
            number = int(numbers[0])
            if number in clips:
                raise Stop("archive.two-files", f"there are two files for line {number}", "keep one file per line")
            if entry.file_size > 200_000_000:
                raise Stop("archive.too-large", f"{base!r} is too large for one line", "give one short sound file per line")
            copy = os.path.join(work, f"{number}{os.path.splitext(base)[1]}")
            with open(copy, "wb") as f:
                f.write(archive.read(entry))
            sound, rate = _recording(copy)
            spans, _ = pieces(sound, rate)
            if not len(spans):
                raise Stop("audio.silent", f"no voice was heard in {base!r}", "record this line again")
            clips[number] = {**_cut(sound, rate, spans, 0, len(spans) - 1), "rate": rate, "sure": True, "file": base}
    return clips


# ---------------------------------------------------------------- speeds

def speeds(cues, clips, slowest, fastest, borrow):
    """One speed per line. Refuses with the lines that cannot fit and how much text is too much."""
    low, want, rooms = [], [], []
    for n, cue in enumerate(cues):
        clip, own = clips[cue["number"]], cue["end"] - cue["start"]
        room = math.inf
        if n + 1 < len(cues):
            following = cues[n + 1]
            room = following["start"] - clips[following["number"]]["lead"] / slowest - cue["start"]
        if not borrow:
            room = min(room, own)
        rooms.append(room)
        low.append(max(slowest, clip["length"] / max(room, 1e-3)))
        fits = clip["length"] <= own
        want.append(max(low[-1], clip["length"] / own) if fits else max(1.0, low[-1]))
    late = []
    for cue, least, room in zip(cues, low, rooms):
        if least > fastest * 1.0005:
            many = max(1, math.ceil(len(cue["text"]) * (1 - fastest / least)))
            late.append(f"{_name(cue)} would need speed {least:.2f}: cut about {many} of its {len(cue['text'])} characters")
    if late:
        more = f"; and {len(late) - 5} more" if len(late) > 5 else ""
        raise Stop("audio.line-too-long", "; ".join(late[:5]) + more,
                   "shorten these lines and record them again, or allow a higher maximum_speed"
                   + ("" if borrow else " or borrow_pauses"))
    speed = np.array(want)
    high = [fastest if least > 1 else 1.0 for least in low]     # a line that fits is never hurried along with its neighbours
    near = [b["start"] - a["end"] < NEAR for a, b in zip(cues, cues[1:])]
    for _ in range(100):                    # each line in turn moves towards its neighbours, inside its own limits
        for n in range(len(speed)):
            beside = [speed[m] for m, close in ((n - 1, n > 0 and near[n - 1]), (n + 1, n < len(near) and near[n])) if close]
            speed[n] = min(max((want[n] + CALM * sum(beside)) / (1 + CALM * len(beside)), low[n]), high[n])
    return [float(s) if abs(s - 1) > 0.002 or least > 1 else 1.0 for s, least in zip(speed, low)]


def stretch(sound, rate, speed):
    """The same voice at another speed and the same pitch, exactly len(sound) / speed samples long."""
    if speed == 1 or not len(sound):
        return sound
    hop, reach = round(0.018 * rate), round(0.009 * rate)       # reach: more than half a period of a deep voice
    wide, length = 2 * hop, round(len(sound) / speed)
    padded = np.pad(sound, ((wide + reach, wide * 2 + reach), (0, 0)))
    listen = padded.mean(axis=1).astype(np.float64)
    if np.abs(listen).max() < 0.1 * np.abs(padded).max():        # left and right cancel each other
        listen = padded[:, 0].astype(np.float64)
    energy = np.concatenate([[0], np.cumsum(listen ** 2)])
    window = signal.windows.hann(wide, sym=False).astype(np.float32)[:, None]
    out = np.zeros((length + 2 * wide, sound.shape[1]), np.float32)
    before = None
    for at in range(0, length + hop, hop):                       # the piece at `at` is heard from at - hop
        ideal = wide + reach + min(round((at - hop) * speed), len(sound))
        if before is None:
            place = ideal
        else:
            goes_on = listen[before + hop:before + hop + wide]
            around = listen[ideal - reach:ideal + reach + wide]
            match = signal.correlate(around, goes_on, mode="valid", method="fft")
            first = np.arange(ideal - reach, ideal + reach + 1)
            match = match / np.sqrt(energy[first + wide] - energy[first] + 1e-6)
            match = match - 1e-6 * np.abs(first - ideal)         # in silence stay where the speed says
            place = int(first[match.argmax()])
        out[at:at + wide] += padded[place:place + wide] * window
        before = place
    return out[hop:hop + length]


# ---------------------------------------------------------------- the finished track

def _under(background, rate, spans, duck):
    """The background, quieter while somebody speaks and in the short pauses between lines."""
    joined = []
    for start, end in spans:
        if joined and start - joined[-1][1] < FADE_DOWN + FADE_UP:
            joined[-1][1] = max(end, joined[-1][1])
        else:
            joined.append([start, end])
    times = [t for a, b in joined for t in (a - FADE_DOWN, a, b, b + FADE_UP)]
    levels = [0, -duck, -duck, 0] * len(joined)
    for first in range(0, len(background), rate * 30):
        part = background[first:first + rate * 30]
        part *= (10 ** (np.interp((first + np.arange(len(part))) / rate, times, levels) / 20)).astype(np.float32)[:, None]
    return background


def _channels(sound, many):
    if sound.shape[1] == many:
        return sound
    return np.repeat(sound.mean(axis=1, keepdims=True), many, axis=1)


def fit(inputs, s, out_dir):
    cues = read_subtitle(inputs["subtitle"]["path"])
    silent = [c["number"] for c in cues if not c["text"]]
    cues = [c for c in cues if c["text"]]
    if not cues:
        raise Stop("subtitle.no-speech", "the subtitles hold no spoken words", "choose the subtitles of the spoken lines")
    if cues[-1]["end"] > LONGEST:
        raise Stop("subtitle.too-long", f"the subtitles run for more than {LONGEST // 60} minutes", "do it in parts")
    for one, two in zip(cues, cues[1:]):
        if two["start"] - one["start"] < APART:
            raise Stop("subtitle.two-at-once", f"{_name(one)} and {_name(two)} start together, which one voice cannot speak",
                       "make one subtitle file and one recording per speaker")
    slowest, fastest = float(s.get("minimum_speed", 1)), float(s.get("maximum_speed", 1.25))
    borrow, duck = bool(s.get("borrow_pauses", True)), float(s.get("duck", 12))

    single = from_files(inputs["line_files"]["path"], cues) if inputs.get("line_files") else {}
    missing = [c for c in cues if c["number"] not in single]
    if missing and not inputs.get("speech"):
        what = "no recording was given" if not single else f"there is no file for {_name(missing[0])}" + (
            f" and {len(missing) - 1} more" if len(missing) > 1 else "")
        raise Stop("audio.missing-line", what, "give the recording of all lines as speech, or a ZIP file with one file per line")
    clips = {**(from_speech(inputs["speech"]["path"], cues) if missing else {}), **single}
    chosen = speeds(cues, clips, slowest, fastest, borrow)

    background, rate = None, max(c["rate"] for c in clips.values())
    many = max(c["sound"].shape[1] for c in clips.values())
    if inputs.get("background"):
        background, own = _recording(inputs["background"]["path"])
        rate, many = max(rate, own), max(many, background.shape[1])
        if own != rate:
            background = soxr.resample(background, own, rate)
        background = _channels(background, many)
    many = min(many, 2) if background is None else many

    placed, lines, busy = [], [], 0
    for cue, speed in zip(cues, chosen):
        clip = clips[cue["number"]]
        voice = clip["sound"] if clip["rate"] == rate else soxr.resample(clip["sound"], clip["rate"], rate)
        voice = _channels(stretch(voice, rate, speed), many)
        at = round((cue["start"] - clip["lead"] / speed) * rate)
        voice, at = voice[max(0, -at):], max(0, at)
        if at < busy:                               # rounding to whole samples
            voice, at = voice[busy - at:], busy
        busy = at + len(voice)
        placed.append((at, voice))
        stops = cue["start"] + clip["length"] / speed
        lines.append({"line": cue["number"], "text": cue["text"], "start": round(cue["start"], 3), "end": round(stops, 3),
                      "speed": round(speed, 3), "natural_seconds": round(clip["length"], 3),
                      "after_subtitle": round(max(0.0, stops - cue["end"]), 3),
                      "from": clip.get("file") or round(clip["found_at"], 3), "sure": clip["sure"]})

    length = max(busy, math.ceil(cues[-1]["end"] * rate), len(background) if background is not None else 0)
    track = np.zeros((length, many), np.float32)
    if background is not None:
        track[:len(background)] = _under(background, rate, [(x["start"], x["end"]) for x in lines], duck)
    for at, voice in placed:
        track[at:at + len(voice)] += voice
    peak = float(np.abs(track).max())
    if peak > 0.99:
        track *= 0.99 / peak

    sound_path, report_path = os.path.join(out_dir, "dub.wav"), os.path.join(out_dir, "report.json")
    soundfile.write(sound_path, track, rate, subtype="PCM_24")
    report = {"length": round(length / rate, 3), "lines": lines, "fastest": max(x["speed"] for x in lines),
              "lines_faster": sum(x["speed"] > 1 for x in lines), "lines_to_check": [x["line"] for x in lines if not x["sure"]],
              "not_spoken": silent, "turned_down_db": round(max(0.0, 20 * math.log10(peak / 0.99)), 2) if peak > 0 else 0.0}
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    return {"audio": {"path": sound_path, "format": "wav",
                      "props": {"duration": report["length"], "sample_rate": rate, "channels": many}},
            "report": {"path": report_path, "format": "json",
                       "props": {"lines": len(lines), "lines_faster": report["lines_faster"], "fastest": report["fastest"]}}}
