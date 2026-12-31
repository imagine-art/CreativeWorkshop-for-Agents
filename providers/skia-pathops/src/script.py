"""Read a comic script: a group of lines for each picture, with an empty line in between."""
import codecs
import re

from stop import Stop

KINDS = {"whispers": "whisper", "whisper": "whisper", "whispering": "whisper", "thinks": "thought", "thinking": "thought", "thought": "thought",
         "shouts": "shout", "shouting": "shout", "shout": "shout", "off": "off", "off-panel": "off"}
SIDES = {"left": 0.22, "center": 0.5, "centre": 0.5, "middle": 0.5, "right": 0.78}
LINE = re.compile(r"\s*([^:：]{1,40}?)\s*(?:[(（]([^()（）]*)[)）])?\s*[:：]\s*(.*)$")


class Line:
    def __init__(self, kind, who, text, spot=None):
        self.kind, self.who, self.text, self.spot = kind, who, text, spot


def _notes(notes, number):
    """The words in brackets after a name: how it is said, and where the speaker is."""
    kind, x, y = "speech", None, None
    for note in filter(None, re.split(r"\s*[,،]\s*", notes.strip().lower())):
        place = re.fullmatch(r"(\d{1,3})\s*%\s*(\d{1,3})\s*%", note)
        if note in KINDS:
            kind = KINDS[note]
        elif note in SIDES:
            x = SIDES[note]
        elif place and int(place[1]) <= 100 and int(place[2]) <= 100:
            x, y = int(place[1]) / 100, int(place[2]) / 100
        else:
            raise Stop("script.note", f"line {number} has ({note}), which is not known here",
                       "use whispers, thinks, shouts or off, and left, center, right or a place in the picture such as 30% 45%")
    return kind, None if x is None else (x, y)


def read(path):
    """(title, [the lines of every panel])"""
    with open(path, "rb") as f:
        data = f.read()
    try:
        text = data.decode("utf-16" if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)) else "utf-8-sig")
    except UnicodeDecodeError as exc:
        raise Stop("script.encoding", "the script is not in UTF-8", "save it as UTF-8 text and try again") from exc
    title, panels, now = "", [], None
    for number, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line:
            now = None
            continue
        if line.startswith("#"):
            continue
        found = LINE.match(line)
        if found and found[1].lower() == "title" and not panels:
            title = found[3]
            continue
        if now is None:
            now = []
            panels.append(now)
        if re.fullmatch(r"[-–—]+", line):                # a picture without words
            continue
        if found and not re.search(r"[.!?…]\s", found[1] + " "):
            who, text = found[1], found[3]
            if not text:
                raise Stop("script.empty", f"line {number} has nothing after {who}:", "write the words behind the colon")
            if who.lower() in ("caption", "narrator", "sfx", "sound"):
                now.append(Line("caption" if who.lower() in ("caption", "narrator") else "sound", "", text, _notes(found[2] or "", number)[1]))
            else:
                kind, spot = _notes(found[2] or "", number)
                now.append(Line(kind, who.casefold(), text, spot))
        elif now:
            now[-1].text += " " + line                  # it goes on from the line before
        else:
            now.append(Line("caption", "", line))
    return title, panels
