"""What appears in the terminal, and when. Nothing in the file is ever run."""
import json
import random
import re

from wcwidth import wcswidth

from stop import Stop

LONGEST = 15 * 60
HELP = "put $ and a space before each command, and write what it prints on the lines below"


class Session:
    def __init__(self, columns, rows, look=None):
        self.columns, self.rows, self.look = columns, rows, look
        self.events = []                    # (second, "o" for text or "r" for a new size, what)
        self.skipped = 0.0                  # seconds of waiting that were left out

    def add(self, second, kind, what):
        self.events.append((second, kind, what))


def read(path, settings):
    with open(path, "rb") as f:
        raw = f.read(64 << 20)
    try:
        text = raw.decode("utf-16" if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig")
    except UnicodeDecodeError as exc:
        raise Stop("session.encoding", "the file is not UTF-8 text", "save it as UTF-8") from exc
    recording = text.lstrip().startswith("{") and re.search(r'"version"\s*:', text[:5000])
    session = _recording(text, settings) if recording else _script(text, settings)
    if session.events[-1][0] > LONGEST:
        raise Stop("session.too-long", f"this would be {session.events[-1][0] / 60:.0f} minutes long, and at most {LONGEST // 60} are possible", "set a higher speed or a shorter idle, or use a part of it")
    return session


def _size(columns, rows, where):
    if not all(isinstance(n, int) and not isinstance(n, bool) and 1 <= n <= 500 for n in (columns, rows)):
        raise Stop("session.size", f"{where}: {columns} x {rows} is not a size of a terminal", "use 1 to 500 columns and rows")
    return columns, rows


def _recording(text, settings):
    """A file of asciinema, version 1, 2 or 3."""
    def wrong(line, why):
        return Stop("session.recording", f"line {line}: {why}", "record it again with asciinema, or remove this line")
    lines = text.splitlines()
    first = next(n for n, line in enumerate(lines) if line.strip())
    try:
        head, body = json.loads(text), None
    except ValueError:
        try:
            head, body = json.loads(lines[first]), lines[first + 1:]
        except ValueError as exc:
            raise wrong(first + 1, "this is not JSON") from exc
    version = head.get("version")
    if version not in (1, 2, 3):
        raise Stop("session.version", f"this is version {version!r} of the asciinema format, and only 1, 2 and 3 are known", "convert it with: asciinema convert")
    about = head.get("term") or {} if version == 3 else head
    columns, rows = _size(*((about.get("cols"), about.get("rows")) if version == 3 else (head.get("width"), head.get("height"))), f"line {first + 1}")
    session = Session(columns, rows, about.get("theme"))
    if version == 1:
        events = [(first + 1, [*event[:1], "o", *event[1:]] if isinstance(event, list) else event) for event in head.get("stdout") or []]
    else:
        events = []
        for number, line in enumerate(body or [], first + 2):
            if line.strip() and not (version == 3 and line.startswith("#")):
                try:
                    events.append((number, json.loads(line)))
                except ValueError as exc:
                    raise wrong(number, "this is not JSON; the recording may be cut off here") from exc
    speed, idle = float(settings.get("speed", 1)), float(settings.get("idle", 2))
    clock = shown = 0.0
    for number, event in events:
        if not (isinstance(event, list) and len(event) == 3 and isinstance(event[0], (int, float)) and event[0] >= 0 and isinstance(event[1], str)):
            raise wrong(number, "this is not an event with a time, a kind and a text")
        now = event[0] if version == 2 else clock + event[0]
        wait = max(0.0, now - clock)
        clock = max(clock, now)
        session.skipped += max(0.0, wait - idle)
        shown += min(wait, idle) / speed
        if event[1] == "o":
            session.add(shown, "o", str(event[2]))
        elif event[1] == "r":
            found = re.fullmatch(r"(\d+)x(\d+)", str(event[2]))
            if not found:
                raise wrong(number, f"{event[2]!r} is not a size")
            session.add(shown, "r", _size(int(found[1]), int(found[2]), f"line {number}"))
    if not any(kind == "o" for _, kind, _ in session.events):
        raise Stop("session.empty", "nothing appears in this recording", "record it again")
    return session


def _script(text, settings):
    lines = [re.sub(r"\\(?:e|x1b|033)\[", "\x1b[", line.rstrip("\r")) for line in text.split("\n")]
    while lines and not lines[-1].strip():
        lines.pop()
    if not any(re.match(r"\$ \s*\S", line) for line in lines):
        raise Stop("session.no-command", "the file has no command", HELP)
    speed = float(settings.get("speed", 1))
    typing = float(settings.get("typing", 18)) * speed
    prompt = str(settings.get("prompt", "$ ")) or "$ "
    prompt = prompt if prompt.endswith(" ") else prompt + " "
    session, chance, now, waiting, printed = Session(0, 0), random.Random(7), 0.0, False, False
    session.add(0.0, "o", "")

    def ready():                            # the prompt waits for the next command
        nonlocal waiting
        if not waiting:
            session.add(now, "o", f"\x1b[1;32m{prompt}\x1b[0m")
            waiting = True
    for number, line in enumerate(lines, 1):
        if re.match(r"@pause\b", line):
            found = re.fullmatch(r"@pause\s+(\d+(?:\.\d+)?)\s*", line)
            if not found or not 0 < float(found[1]) <= 60:
                raise Stop("session.pause", f"line {number}: {line[:40]!r} has no time", "write the seconds, up to 60, such as: @pause 2")
            coming = next((after for after in lines[number:] if not re.match(r"@(pause|clear)\b", after)), "$ ")
            if coming.startswith("$ "):     # else the program is still busy
                ready()
            now += float(found[1]) / speed
        elif line.strip() == "@clear":
            now += 0.3 / speed
            session.add(now, "o", "\x1b[0m\x1b[2J\x1b[H")
            waiting = False
        elif line.startswith("$ ") or line == "$":
            if printed:
                now += 0.15 / speed
            ready()
            now += (0.9 if printed else 0.6) / speed
            for letter in line[2:].strip():
                session.add(now, "o", letter)
                now += chance.uniform(0.55, 1.45) / typing * (1.6 if letter == " " else 1)
            now += 0.35 / speed
            session.add(now, "o", "\r\n")
            waiting, printed = False, False
            now += 0.35 / speed
        else:
            if waiting:                     # what a program prints does not start behind a prompt
                session.add(now, "o", "\r\x1b[K")
                waiting = False
            session.add(now, "o", re.sub(r"^\\(?=[$@])", "", line) + "\x1b[0m\r\n")
            now += 0.07 / speed
            printed = True
    now += 0.15 / speed
    ready()
    session.add(now, "o", "")               # a pause at the end counts too
    session.columns, session.rows = _fit(lines, prompt)
    return session


def _fit(lines, prompt):
    wide = []
    for line in lines:
        plain = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", line).expandtabs(8)
        wide.append(max(0, wcswidth(plain)) + (wcswidth(prompt) if line.startswith("$ ") else 0))
    columns = min(100, max(60, max(wide) + 2))
    return columns, min(24, max(10, 1 + sum(max(1, -(-n // columns)) for n in wide)))
