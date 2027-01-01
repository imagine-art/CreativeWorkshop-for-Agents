"""Re-time subtitle cues so they follow the speech in a video.

Speech is found from short-time loudness. Each candidate timing maps a cue time t
to scale * t + offset. The candidate whose captions sit on speech, and off silence,
is kept. Common frame-rate ratios are tried when speed correction is on.
"""
import array
import math
import os
import re
import subprocess

RATE = 8000
WINDOW = 160  # 20 ms at 8 kHz
STEP = WINDOW / RATE

# Ratios between the frame rates subtitle files are commonly timed at.
SPEEDS = (
    1.0,
    24.0 / 25.0,
    25.0 / 24.0,
    23.976 / 25.0,
    25.0 / 23.976,
    25.0 / 30.0,
    30.0 / 25.0,
    24.0 / 30.0,
    30.0 / 24.0,
)

ARROW = re.compile(
    r"^(?:\s*\ufeff)?\s*(?P<a>(?:\d+:){1,2}\d{1,2}[.,]\d{1,3})\s*-->\s*(?P<b>(?:\d+:){1,2}\d{1,2}[.,]\d{1,3})"
)
ASS_LINE = re.compile(r"^(?P<kind>Dialogue|Comment):", re.IGNORECASE)
ASS_TIME = re.compile(r"\d+:\d{2}:\d{2}\.\d{2}")
INLINE_TIME = re.compile(r"<((?:\d+:){1,2}\d{2}\.\d{1,3})>")


def decode_loudness(ffmpeg, path):
    """RMS of each 20 ms window of the first audio stream, in dB."""
    command = [
        ffmpeg, "-nostdin", "-v", "error", "-i", path, "-map", "0:a:0",
        "-af", "aresample=async=1:first_pts=0", "-ac", "1", "-ar", str(RATE), "-f", "s16le", "pipe:1",
    ]
    proc = subprocess.run(command, capture_output=True)
    if proc.returncode != 0:
        tail = (proc.stderr or b"").decode("utf-8", "replace").strip().splitlines()[-4:]
        raise ValueError("could not read the sound of the video: " + " ".join(tail))
    samples = array.array("h")
    samples.frombytes(proc.stdout[: len(proc.stdout) - (len(proc.stdout) % 2)])
    if sys_little_endian() is False:
        samples.byteswap()
    levels = []
    for start in range(0, len(samples) - WINDOW + 1, WINDOW):
        total = 0
        for sample in samples[start:start + WINDOW]:
            total += sample * sample
        rms = math.sqrt(total / WINDOW) / 32768.0
        levels.append(20.0 * math.log10(rms) if rms > 1e-8 else -160.0)
    return levels


def sys_little_endian():
    import sys
    return sys.byteorder == "little"


def speech_mask(levels):
    """1 where a window is speech, 0 where it is silence. None when the sound never changes."""
    if len(levels) < 8:
        return None
    ordered = sorted(levels)
    floor = ordered[max(0, int(len(ordered) * 0.15))]
    peak = ordered[min(len(ordered) - 1, int(len(ordered) * 0.90))]
    if peak - floor < 8.0:
        return None
    threshold = floor + 0.35 * (peak - floor)
    mask = [1 if level >= threshold else 0 for level in levels]
    # Drop clicks shorter than 60 ms, and fill gaps shorter than 120 ms inside speech.
    mask = _drop_short(mask, 1, 3)
    mask = _drop_short(mask, 0, 6)
    if sum(mask) < 5 or sum(mask) > len(mask) - 3:
        return None
    return mask


def _drop_short(mask, value, minimum):
    out = list(mask)
    start = 0
    while start < len(out):
        end = start + 1
        while end < len(out) and out[end] == out[start]:
            end += 1
        if out[start] == value and end - start < minimum:
            fill = 1 - value
            for i in range(start, end):
                out[i] = fill
        start = end
    return out


def prefix(mask):
    sums = [0]
    for bit in mask:
        sums.append(sums[-1] + bit)
    return sums


def clock_seconds(text):
    text = text.strip().replace(",", ".")
    parts = text.split(":")
    if len(parts) == 3:
        return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
    if len(parts) == 2:
        return int(parts[0]) * 60 + float(parts[1])
    return float(parts[0])


def read_cues(text):
    """Cue intervals in seconds, in file order."""
    cues = []
    for line in text.split("\n"):
        stripped = line.strip()
        match = ARROW.search(stripped)
        if match and "-->" in stripped:
            start = clock_seconds(match.group("a"))
            end = clock_seconds(match.group("b"))
            if end > start:
                cues.append((start, end))
            continue
        event = ASS_LINE.match(stripped)
        if event and event["kind"].lower() == "dialogue":
            times = ASS_TIME.findall(stripped)
            if len(times) >= 2:
                start = clock_seconds(times[0])
                end = clock_seconds(times[1])
                if end > start:
                    cues.append((start, end))
    return cues


def _overlap(sums, start, end):
    n = len(sums) - 1
    a = int(math.floor(start / STEP))
    b = int(math.ceil(end / STEP))
    a = 0 if a < 0 else n if a > n else a
    b = 0 if b < 0 else n if b > n else b
    if b <= a:
        return 0, 0
    return sums[b] - sums[a], b - a


def score_timing(cues, sums, scale, offset):
    """Speech covered by captions, minus captions that sit on silence."""
    speech = 0
    length = 0
    for start, end in cues:
        heard, span = _overlap(sums, scale * start + offset, scale * end + offset)
        speech += heard
        length += span
    return 2 * speech - length


def choose_timing(cues, mask, max_offset, correct_speed):
    sums = prefix(mask)
    scales = SPEEDS if correct_speed else (1.0,)
    limit = int(round(max_offset / STEP))
    best = None
    identity = score_timing(cues, sums, 1.0, 0.0)
    for scale in scales:
        for step in range(-limit, limit + 1):
            offset = step * STEP
            score = score_timing(cues, sums, scale, offset)
            key = (
                score,
                -abs(scale - 1.0),
                -abs(offset),
                -offset,
            )
            if best is None or key > best[0]:
                best = (key, scale, offset, score)
    _, scale, offset, score = best
    # Keep the original timing unless the new one clearly fits the speech better.
    if score < identity + max(3, int(0.04 * len(mask))):
        return 1.0, 0.0, identity, False
    if abs(scale - 1.0) < 1e-9 and abs(offset) < STEP / 2:
        return 1.0, 0.0, score, False
    return scale, offset, score, True


def format_arrow(seconds, sample):
    seconds = 0.0 if seconds < 0 else seconds
    millis = int(round(seconds * 1000.0))
    hours, millis = divmod(millis, 3600 * 1000)
    minutes, millis = divmod(millis, 60 * 1000)
    secs, millis = divmod(millis, 1000)
    comma = "," in sample
    frac_len = len(re.split(r"[.,]", sample)[-1])
    if frac_len == 2:
        frac = f"{millis // 10:02d}"
    else:
        frac = f"{millis:03d}"
    sep = "," if comma else "."
    if sample.count(":") == 1 and hours == 0:
        return f"{minutes:02d}:{secs:02d}{sep}{frac}"
    return f"{hours:02d}:{minutes:02d}:{secs:02d}{sep}{frac}"


def format_ass(seconds):
    seconds = 0.0 if seconds < 0 else seconds
    centis = int(round(seconds * 100.0))
    hours, centis = divmod(centis, 3600 * 100)
    minutes, centis = divmod(centis, 60 * 100)
    secs, centis = divmod(centis, 100)
    return f"{hours:d}:{minutes:02d}:{secs:02d}.{centis:02d}"



def shift_inline(line, scale, offset):
    def repl(match):
        moved = scale * clock_seconds(match.group(1)) + offset
        return "<" + format_arrow(moved, match.group(1)) + ">"
    return INLINE_TIME.sub(repl, line)


def shift_text(text, scale, offset):
    """Rewrite cue times and leave every other character as it was."""
    lines = text.split("\n")
    out = []
    for line in lines:
        match = ARROW.search(line)
        if match and "-->" in line:
            start = scale * clock_seconds(match.group("a")) + offset
            end = scale * clock_seconds(match.group("b")) + offset
            if end < 0.04:
                end = 0.04
            if start < 0:
                start = 0.0
            if end <= start:
                end = start + 0.04
            line = (
                line[: match.start("a")]
                + format_arrow(start, match.group("a"))
                + line[match.end("a"): match.start("b")]
                + format_arrow(end, match.group("b"))
                + line[match.end("b"):]
            )
            out.append(shift_inline(line, scale, offset))
            continue
        if ASS_LINE.match(line.strip()):
            times = list(ASS_TIME.finditer(line))
            if len(times) >= 2:
                start = scale * clock_seconds(times[0].group(0)) + offset
                end = scale * clock_seconds(times[1].group(0)) + offset
                if end < 0.04:
                    end = 0.04
                if start < 0:
                    start = 0.0
                if end <= start:
                    end = start + 0.04
                line = (
                    line[: times[0].start()]
                    + format_ass(start)
                    + line[times[0].end(): times[1].start()]
                    + format_ass(end)
                    + line[times[1].end():]
                )
        out.append(shift_inline(line, scale, offset))
    return "\n".join(out)


def sync_subtitles(ffmpeg, video, subtitle_text, max_offset, correct_speed):
    levels = decode_loudness(ffmpeg, video)
    mask = speech_mask(levels)
    cues = read_cues(subtitle_text)
    if not cues:
        raise ValueError("subtitle file contains no captions")
    if mask is None:
        return subtitle_text, 1.0, 0.0, False
    scale, offset, _score, changed = choose_timing(cues, mask, max_offset, correct_speed)
    if not changed:
        return subtitle_text, 1.0, 0.0, False
    return shift_text(subtitle_text, scale, offset), scale, offset, True


def output_name(subtitle_path):
    ext = os.path.splitext(subtitle_path)[1].lower()
    if ext not in (".srt", ".vtt", ".ass", ".ssa"):
        ext = ".srt"
    return "synced" + ext
