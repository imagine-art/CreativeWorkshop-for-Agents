"""Cut a subtitle file to a part of its time, leaving the captions as they are written."""
import re

CLOCK = r"(?:\d+:)?\d{1,2}:\d{2}(?:[.,]\d+)?"
TIMES = re.compile(rf"^\s*({CLOCK})[ \t]*-->[ \t]*({CLOCK})(?=\s|$)(.*)$")
WORD_TIME = re.compile(rf"<({CLOCK})>")          # WebVTT times words inside a caption


def seconds(clock):
    parts = clock.replace(",", ".").split(":")
    return sum(float(part) * 60 ** n for n, part in enumerate(reversed(parts)))


def stamp(value, mark):
    """HH:MM:SS with milliseconds, with the comma of SRT or the full stop of WebVTT."""
    thousandths = round(value * 1000)
    total, rest = divmod(thousandths, 1000)
    return f"{total // 3600:02}:{total // 60 % 60:02}:{total % 60:02}{mark}{rest:03}"


def ass_stamp(value):
    hundredths = round(value * 100)
    total, rest = divmod(hundredths, 100)
    return f"{total // 3600}:{total // 60 % 60:02}:{total % 60:02}.{rest:02}"


def _window(a, b, start, end, from_zero):
    """The new times of a caption, or None when none of it is in the part."""
    low, high = max(a, start), min(b, end)
    if high - low < 0.001:
        return None
    moved = start if from_zero else 0.0
    return low - moved, high - moved


def cut_ass(text, start, end, from_zero):
    lines, kept = [], 0
    for line in text.split("\n"):
        if not line.startswith(("Dialogue:", "Comment:")):
            lines.append(line)
            continue
        fields = line.split(",", 3)
        try:
            window = _window(seconds(fields[1].strip()), seconds(fields[2].strip()), start, end, from_zero)
        except (IndexError, ValueError):
            raise ValueError(f"could not read the times of this line: {line[:80]!r}") from None
        if window:
            fields[1], fields[2] = ass_stamp(window[0]), ass_stamp(window[1])
            lines.append(",".join(fields))
            kept += line.startswith("Dialogue:")
    return "\n".join(lines), kept


def cut_text(text, start, end, from_zero, vtt):
    """SRT and WebVTT: blocks with a blank line between them."""
    mark = "." if vtt else ","
    out, kept = [], 0
    for block in re.split(r"\n[ \t]*\n", text.strip("\n")):
        lines = block.split("\n")
        at = next((n for n, line in enumerate(lines[:2]) if TIMES.match(line)), None)
        if at is None:
            # The header, and the styles and regions captions refer to. Notes speak about captions that may be gone.
            if vtt and lines[0].startswith(("WEBVTT", "STYLE", "REGION")):
                out.append(block)
            elif any("-->" in line for line in lines[:2]):
                raise ValueError(f"could not read the caption times in {block[:80]!r}")
            continue
        a, b, settings = TIMES.match(lines[at]).groups()
        window = _window(seconds(a), seconds(b), start, end, from_zero)
        if not window:
            continue
        kept += 1
        moved = start if from_zero else 0.0
        body = [WORD_TIME.sub(lambda m: f"<{stamp(min(max(seconds(m[1]) - moved, window[0]), window[1]), '.')}>", line)
                for line in lines[at + 1:]]
        name = lines[:at] if vtt else [str(kept)]            # SRT numbers its captions from 1
        out.append("\n".join([*name, f"{stamp(window[0], mark)} --> {stamp(window[1], mark)}{settings}", *body]))
    return "\n\n".join(out) + "\n", kept
