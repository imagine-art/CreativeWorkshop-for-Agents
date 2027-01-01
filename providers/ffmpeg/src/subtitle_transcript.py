"""Subtitles as a text to read."""
import html
import re

VOICE = re.compile(r"^<v(?:\.[^\s>]*)?\s+([^>]+)>")             # WebVTT: <v Bob>
CLOCK_TAG = re.compile(r"<\d[\d:.]*>")                          # word times inside rolling captions
ASS_DRAWING = re.compile(r"\{[^}]*\\p[1-9][^}]*\}.*?(?:\{[^}]*\\p0[^}]*\}|$)")
ASS_STYLE = re.compile(r"\{[^}]*\}")
NOTE = re.compile(r"\[[^\]]*\]")
LONGEST = 600                   # a paragraph this long ends at the next full stop
ENDS = (".", "!", "?", "…", "。", "！", "？", "۔", "؟", "।")


def _seconds(clock):
    hours, minutes, seconds = clock.split(":")
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def ass_cues(text):
    """(start, end, lines, speaker) of the Dialogue lines, in the order they are said."""
    cues = []
    for line in text.split("\n"):
        if not line.startswith("Dialogue:"):
            continue
        fields = line[len("Dialogue:"):].split(",", 9)
        if len(fields) < 10:
            continue
        try:
            start, end = _seconds(fields[1].strip()), _seconds(fields[2].strip())
        except ValueError:
            raise ValueError(f"could not read the times of this line: {line[:80]!r}") from None
        body = ASS_STYLE.sub("", ASS_DRAWING.sub("", fields[9]))
        body = body.replace("\\N", "\n").replace("\\n", "\n").replace("\\h", " ")
        cues.append((start, end, body.split("\n"), fields[4].strip()))
    return sorted(cues, key=lambda cue: cue[0])


def _clean(lines, speaker, tag, remove_notes):
    """The words of a cue, line by line, and who says them."""
    cleaned = []
    for line in lines:
        voice = VOICE.match(line.strip())
        if voice:
            speaker = voice[1].strip()
        line = tag.sub("", CLOCK_TAG.sub("", line))
        line = html.unescape(line)
        if remove_notes:
            line = "" if "♪" in line else NOTE.sub("", line)
        line = " ".join(line.split())
        if line:
            cleaned.append(line)
    return cleaned, speaker


def _without_rolling(cues):
    """Rolling captions show the line before again. Only a file that mostly does so is treated as rolling,
    so that someone who really says a thing twice is not cut."""
    repeats = sum(before[2][-1] == after[2][0] for before, after in zip(cues, cues[1:]))
    if len(cues) < 3 or repeats < (len(cues) - 1) / 2:
        return cues
    kept, shown = [], []
    for start, end, lines, speaker in cues:
        again = next((n for n in range(min(len(shown), len(lines)), 0, -1) if shown[-n:] == lines[:n]), 0)
        shown = lines
        if lines[again:]:
            kept.append((start, end, lines[again:], speaker))
    return kept


def _stamp(seconds):
    minutes, second = divmod(int(seconds), 60)
    hour, minute = divmod(minutes, 60)
    return f"[{hour}:{minute:02}:{second:02}]" if hour else f"[{minute:02}:{second:02}]"


def transcript(cues, settings, tag):
    """cues: (start, end, lines, speaker). tag: what matches the markup to drop."""
    remove_notes = settings.get("sound_notes", "keep") == "remove"
    spoken = []
    for start, end, lines, speaker in cues:
        lines, speaker = _clean(lines, speaker, tag, remove_notes)
        if lines:
            spoken.append((start, end, lines, speaker))
    pause = float(settings.get("paragraph_pause", 2))
    paragraphs, last_end, last_speaker = [], 0.0, None
    length = 0
    for start, end, lines, speaker in _without_rolling(spoken):
        words = " ".join(lines)
        new = (not paragraphs or speaker != last_speaker or (pause and start - last_end >= pause)
               or (pause and length >= LONGEST and paragraphs[-1][2][-1].endswith(ENDS)))
        if new:
            paragraphs.append((start, speaker, [words]))
            length = len(words)
        else:
            paragraphs[-1][2].append(words)
            length += 1 + len(words)
        last_end, last_speaker = max(end, last_end), speaker
    if not paragraphs:
        raise ValueError("there are no spoken words in these subtitles")
    out = []
    for start, speaker, words in paragraphs:
        name = f"{speaker}: " if speaker and settings.get("speakers", True) else ""
        time = f"{_stamp(start)} " if settings.get("timestamps", False) else ""
        out.append(time + name + " ".join(words))
    return "\n\n".join(out) + "\n"
