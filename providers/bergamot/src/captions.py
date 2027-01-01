"""Read and write SRT, WebVTT and ASS so that everything except the words stays as it is."""
import codecs
import html
import os
import re

from stop import Stop

CLOCK = r"(?:\d+:){0,2}\d+(?:[.,]\d+)?"
TIMES = re.compile(rf"^\s*({CLOCK})[ \t]*-->[ \t]*({CLOCK})(?=\s|$)")
ENTITY = re.compile(r"&(?:#\d+|#[xX][0-9a-fA-F]+|[a-zA-Z]\w*);")
TAG = re.compile(r"</?[a-zA-Z][^<>]*>")
OVERRIDE = re.compile(r"\{\\[^{}]*\}")
WORD_TIME = re.compile(r"<\d[\d:.]*>")


# One command of an override code, and its name without the value. Those that place the whole caption stay whatever follows.
COMMAND = re.compile(r"\\(?:\w+\([^()]*(?:\([^()]*\)[^()]*)*\)|[^\\{}]*)")
NAME = re.compile(r"\\(iclip|clip|alpha|xbord|ybord|xshad|yshad|move|fade|bord|shad|blur|fscx|fscy|pos|org|fad|fsp|fax|fay|frx|fry|frz|[1-4][ac]|an|be|fn|fs|fr|fe|kf|ko|kt|pbo|[abcikKpqrstu])")
PLACES = {"an", "a", "pos", "move", "org", "fad", "fade", "clip", "iclip", "q"}
SAME = {"c": "1c", "fr": "frz"}
KARAOKE = {"k", "K", "kf", "ko", "kt"}              # each one starts a new syllable, also with the same time as the one before
PARTS = {"1a": "alpha", "2a": "alpha", "3a": "alpha", "4a": "alpha", "xbord": "bord", "ybord": "bord", "xshad": "shad", "yshad": "shad"}


def _commands(codes):
    """[(name, command)]"""
    out = []
    for command in COMMAND.findall(codes):
        found = NAME.match(command)
        name = found[1] if found else command
        out.append((SAME.get(name, name), command.strip()))
    return out


class Cue:
    """One caption. Its lines hold HTML text: tags, and &amp; for a real &."""

    def __init__(self, start, end, lines, at, style=""):
        self.start, self.end, self.lines, self.at, self.style = start, end, lines, at, style
        self.lead = ""                  # ASS and SRT position codes such as {\an8}
        self.lost = False               # whether a style inside the text could not be kept


def seconds(clock):
    total = 0.0
    for part in clock.replace(",", ".").split(":"):
        total = total * 60 + float(part)
    return total


def _escape(text):
    """Text with tags as HTML: every & and < that is not a tag is escaped."""
    parts = re.split(f"({TAG.pattern})", text)
    return "".join(part if i % 2 else html.escape(html.unescape(part) if ENTITY.search(part) else part, quote=False) for i, part in enumerate(parts))


def _codes(cue):
    """Take the codes at the start apart, and leave out those between words.

    A style from the start that changes between words goes too: without its end it would cover the whole caption.
    """
    text = "\n".join(cue.lines)
    lead = re.match(rf"(?:\s*{OVERRIDE.pattern})*", text)[0]
    words, opened = text[len(lead):], dict(_commands(lead))
    inner = re.sub(rf"(?:\s*{OVERRIDE.pattern})+\s*$", "", words)      # after the last word a code changes nothing
    between = _commands("".join(OVERRIDE.findall(inner)))
    changed = {name for name, command in between if name in KARAOKE or opened.get(name) != command}
    if any(name == "r" for name, _ in between) and opened.keys() - PLACES - {"r"}:
        changed.add("r")                                                # a reset ends the styles, also after another reset
    if changed & KARAOKE:
        changed |= KARAOKE
    changed |= {part for part, whole in PARTS.items() if whole in changed} | {whole for part, whole in PARTS.items() if part in changed}
    if changed:
        def keep(code):
            kept = "".join(command for name, command in _commands(code[0]) if name in PLACES or name not in changed and "r" not in changed)
            return "{" + kept + "}" if kept else ""
        lead = OVERRIDE.sub(keep, lead)
    rest, times = WORD_TIME.subn("", OVERRIDE.sub("", words))
    cue.lead, cue.lost = lead, bool(changed or times)
    cue.lines = [_escape(line.strip()) for line in rest.split("\n") if line.strip()]
    return cue


class File:
    def __init__(self, path):
        with open(path, "rb") as f:
            data = f.read()
        try:
            text = data.decode("utf-16" if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)) else "utf-8-sig")
        except UnicodeDecodeError as exc:
            raise Stop("subtitle.encoding", "the subtitles are not in UTF-8", "save the file as UTF-8 and try again") from exc
        self.lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
        kind = os.path.splitext(path)[1].lower().lstrip(".")
        if text.lstrip().startswith("WEBVTT"):
            kind = "vtt"
        elif re.search(r"^\[Events\]", text, re.M | re.I):
            kind = kind if kind in ("ass", "ssa") else "ass"
        elif kind not in ("srt", "vtt"):
            kind = "srt"
        self.kind = kind
        self.cues = self._events() if kind in ("ass", "ssa") else self._cues()
        if not self.cues:
            raise Stop("subtitle.empty", "the file has no captions", "give an SRT, WebVTT or ASS file with captions")

    def _cues(self):
        """at: the first and the last line of the words."""
        out, i, note = [], 0, self.kind == "vtt"
        while i < len(self.lines):
            line = self.lines[i]
            if not line.strip():
                note = False
            elif self.kind == "vtt" and (not i or not self.lines[i - 1].strip()) and re.match(r"(?:NOTE|STYLE|REGION)(?:\s|$)", line):
                note = True
            times = None if note else TIMES.match(line)
            i += 1
            if not times:
                if "-->" in line and not note:
                    raise Stop("subtitle.times", f"line {i} has times that cannot be read: {line.strip()!r}", "write them as 00:00:01,000 --> 00:00:02,000")
                continue
            first = i
            while i < len(self.lines) and self.lines[i].strip() and not TIMES.match(self.lines[i]):
                i += 1
            if i < len(self.lines) and TIMES.match(self.lines[i]) and i - first > 1 and self.lines[i - 1].strip().isdigit():
                i -= 1                                          # no empty line before the next number
            cue = Cue(seconds(times[1]), seconds(times[2]), self.lines[first:i], (first, i), line[times.end():].strip())
            out.append(_codes(cue))
        return out

    def _events(self):
        out, names, inside = [], None, False
        for i, line in enumerate(self.lines):
            if line.startswith("["):
                inside = line.strip().lower() == "[events]"
            elif inside and line.lower().startswith("format:"):
                names = [name.strip().lower() for name in line.split(":", 1)[1].split(",")]
            elif inside and line.lower().startswith("dialogue:"):
                if not names or names[-1] != "text" or not {"start", "end"} <= set(names):
                    raise Stop("subtitle.format", "the [Events] part has no usable Format line", "save the file again with a subtitle program")
                values = line.split(":", 1)[1].split(",", len(names) - 1)
                if len(values) < len(names) or re.search(r"\\p[1-9]", values[-1]):      # drawings have no words
                    continue
                event = dict(zip(names, values))
                text = values[-1].replace("\\N", "\n").replace("\\n", "\n").replace("\\h", " ")
                cue = Cue(seconds(event["start"].strip()), seconds(event["end"].strip()), text.split("\n"), (i, len(line) - len(values[-1])), event.get("style", ""))
                cue.lines = [html.escape(part, quote=False).replace("&amp;", "&") for part in cue.lines]
                out.append(_codes(cue))
        return out

    def text(self):
        """The file again, with the present lines of the cues."""
        lines = list(self.lines)
        for cue in reversed(self.cues):
            if self.kind in ("ass", "ssa"):
                i, at = cue.at
                words = "\\N".join(html.unescape(line) for line in cue.lines)
                lines[i] = lines[i][:at] + cue.lead + words
            else:
                shown = cue.lines or [""]
                if self.kind == "srt":
                    shown = ["".join(part if n % 2 else html.unescape(part) for n, part in enumerate(re.split(f"({TAG.pattern})", line))) for line in shown]
                lines[cue.at[0]:cue.at[1]] = [cue.lead.strip() + shown[0], *shown[1:]]
        return "\n".join(lines).rstrip("\n") + "\n"
