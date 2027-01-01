"""Karaoke: which words are sung when, which lines stand on the screen, and the script that fills them in.

Standard library only. libass draws the script; its \\kf command fills a word from left to right while it is sung.
"""
import html
import re
import unicodedata

from title_cards import colour, escaped, right_to_left, stamp

CLOCK = r"(?:\d+:)?\d{1,3}:\d{1,2}(?:[.,:]\d{1,3})?"
LRC_LINE = re.compile(rf"\s*((?:\[{CLOCK}\]\s*)+)(.*)")
LRC_FACT = re.compile(r"\s*\[([a-zA-Z#]+):(.*)\]\s*")
INSIDE = re.compile(rf"[<\[]({CLOCK})[>\]]")
TAG = re.compile(r"</?[a-zA-Z][^>]*>")
PAUSE = 5.0             # seconds without singing after which the screen is cleared
LEAD = 4.0              # seconds the first lines are shown before they are sung
SLOWEST = 0.3           # seconds a letter is sung at most, when the lyrics do not say where a line ends


class LyricsError(ValueError):
    pass


def seconds(clock):
    """1:02.5, 01:02.50, 1:01:02.500 and the 01:02:50 that some programs write, where 50 are hundredths."""
    clock = clock.replace(",", ".")
    parts = clock.split(":")
    if len(parts) == 3 and "." not in clock and len(parts[0]) == 2 == len(parts[2]):
        return int(parts[0]) * 60 + int(parts[1]) + int(parts[2]) / 100
    at = 0.0
    for part in parts:
        at = at * 60 + float(part)
    return at


def sung(text):
    return any(char.isalnum() for char in text)


def spoken_length(text):
    return sum(char.isalnum() for char in text) or 1


def pieces(text):
    """Words with the space after them. Chinese and Japanese have no spaces, so there every character is one."""
    out = []
    for word in re.findall(r"\S+\s*", text):
        part = ""
        for char in word:
            if part and unicodedata.east_asian_width(char) in "WF" and unicodedata.category(char)[0] == "L":
                out.append(part)
                part = ""
            part += char
        out.append(part)
    return out


def spread(text, start, end):
    """The words of a text that is sung between two times, each as long as its letters."""
    words = pieces(text)
    total, seen, out = sum(map(spoken_length, words)), 0, []
    for word in words:
        first = start + (end - start) * seen / total
        seen += spoken_length(word)
        out.append((word, first, start + (end - start) * seen / total))
    return out


def line_words(raw, start, limit, cap):
    """The words of one line, and whether the line says when they are sung. `limit` is where the line has to end, and
    with `cap` it ends sooner when nobody would sing so slowly."""
    parts = INSIDE.split(raw)
    texts, times = [re.sub(r"\s+", " ", part) for part in parts[0::2]], [start, *map(seconds, parts[1::2])]
    for n in range(1, len(times)):
        times[n] = max(times[n], times[n - 1])
    limit = max(limit, times[-1])
    timed = len([text for text in texts if sung(text)]) > 1
    words = []
    for n, text in enumerate(texts):
        if not text.strip():
            if words and text:
                words[-1] = (words[-1][0].rstrip() + " ", *words[-1][1:])
            continue
        if text[0] == " " and words:
            words[-1] = (words[-1][0].rstrip() + " ", *words[-1][1:])
        end = times[n + 1] if n + 1 < len(times) else limit
        if cap and n + 1 == len(times):
            end = min(end, times[n] + 1 + SLOWEST * spoken_length(text))
        words += spread(text, times[n], end)
    if words:
        words[-1] = (words[-1][0].rstrip(), *words[-1][1:])
    return words, timed


def is_lrc(text):
    return any(LRC_LINE.match(line) for line in text.split("\n"))


def read_lrc(text):
    """(lines, facts, timed): lines as lists of (word, start, end), and what the file says about the song."""
    facts, found = {}, []
    for line in text.split("\n"):
        if match := LRC_LINE.match(line):
            stamps = [seconds(clock) for clock in INSIDE.findall(match[1])]
            for at in stamps:       # a chorus is written once with all its times; times inside it belong to the first
                body = match[2] if at == stamps[0] else INSIDE.sub("", match[2])
                found.append((at, body))
        elif match := LRC_FACT.fullmatch(line):
            facts[match[1].lower()] = match[2].strip()
    try:
        early = float(facts.get("offset") or 0) / 1000       # a positive offset shows the words sooner
    except ValueError:
        early = 0.0
    found.sort(key=lambda item: item[0])
    lines, timed = [], 0
    for n, (at, body) in enumerate(found):
        if not sung(INSIDE.sub("", body)):
            continue
        later = next((start for start, _ in found[n + 1:] if start > at), float("inf"))
        words, said = line_words(html.unescape(body), at, later, cap=True)
        timed += said
        lines.append([(word, start - early, end - early) for word, start, end in words])
    return lines, facts, timed > len(lines) / 2


def read_cues(cues):
    """The same from captions as (start, end, text), with tags such as <00:00:01.500> where a word starts."""
    lines, timed = [], 0
    for start, end, raw in cues:
        text = html.unescape(TAG.sub("", raw)).replace("\u266a", "").replace("\u266b", "")
        if sung(INSIDE.sub("", text)):
            words, said = line_words(text.strip(), start, end, cap=False)
            timed += said
            lines.append(words)
    lines.sort(key=lambda words: words[0][1])
    joined = []
    for words in lines:     # speech recognition often leaves the first word of a line alone in a caption
        alone = joined[-1] if joined and len(joined[-1]) == 1 else None
        if alone and alone[0][0][-1].isalpha() and words[0][0][0].islower() and 0 <= words[0][1] - alone[0][2] < 1.5:
            joined[-1] = [(alone[0][0] + " ", *alone[0][1:]), *words]
        else:
            joined.append(words)
    return joined, timed > len(lines) / 2


def read_ass(text):
    """The same from an ASS script, where karaoke editors write {\\k50} before a syllable that is sung for 50 hundredths."""
    lines, timed, columns, inside = [], 0, [], False
    for row in text.split("\n"):
        kind, _, rest = row.partition(":")
        if row.startswith("["):
            inside = row.strip().lower() == "[events]"
        elif inside and kind == "Format":
            columns = [name.strip().lower() for name in rest.split(",")]
        elif inside and kind == "Dialogue" and {"start", "end", "text"} <= set(columns):
            cell = dict(zip(columns, rest.split(",", len(columns) - 1)))
            if len(cell) < len(columns) or cell.get("effect", "").strip() == "fx" or re.search(r"\\p[1-9]", cell["text"]):
                continue        # fx lines are copies that a program made to move the letters; \\p draws shapes
            start, end = seconds(cell["start"].strip()), seconds(cell["end"].strip())
            at, now, words = start, start, []
            raw = ""
            for part in re.split(r"(\{[^}]*\})", re.sub(r"\\[Nnh]", " ", cell["text"])):
                if not part.startswith("{"):
                    raw += part
                    continue
                for beat in re.findall(r"\\(?:kf|ko|k|K)(\d+(?:\.\d+)?)", part):
                    if raw:
                        words.append((raw, at))
                        raw = ""
                    at, now = now, now + float(beat) / 100
            if raw:
                words.append((raw, at))
            stamped = "".join(f"<{int(when // 60)}:{when % 60:06.3f}>{said}" for said, when in words)
            if sung(INSIDE.sub("", stamped)):
                sungline, said = line_words(stamped, start, min(end, now) if now > start else end, cap=False)
                timed += said
                lines.append(sungline)
    return sorted(lines, key=lambda words: words[0][1]), timed > len(lines) / 2


def in_song(lines, length, delay=0.0):
    """Move the words by `delay` and leave out what is not in the song. Returns the lines and how many were lost."""
    kept = []
    for words in lines:
        moved = [(word, min(length, max(0.0, start + delay)), min(length, max(0.0, end + delay))) for word, start, end in words]
        if words[0][1] + delay < length - 0.1 and words[-1][2] + delay > 0:
            kept.append(moved)
    return kept, len(lines) - len(kept)


def text_of(words):
    return "".join(word for word, _, _ in words)


def _unspaced(char):
    """Chinese, Japanese, Thai, Lao, Burmese and Khmer put no space between words."""
    return unicodedata.east_asian_width(char) in "WF" or "\u0e00" <= char <= "\u0eff" or "\u1000" <= char <= "\u109f" or "\u1780" <= char <= "\u17ff"


def whole(words):
    """The words in groups that a line must not be broken inside: the syllables of one word, each with its own time."""
    out = []
    for word in words:
        last = out[-1][-1][0] if out else " "
        if last[-1].isspace() or _unspaced(last[-1]) or _unspaced(word[0][0]):
            out.append([])
        out[-1].append(word)
    return out


def cut(words, count):
    """Share the words out over `count` lines of about the same length, without breaking inside a word."""
    total, seen, out = sum(len(word) for word, _, _ in words), 0, [[]]
    for group in whole(words):
        size = len(text_of(group))
        if out[-1] and len(out) < count and seen + size / 2 > total * len(out) / count:
            out.append([])
        out[-1] += group
        seen += size
    return out


def fit(lines, widths, room):
    """Break lines that are wider than `room`. `widths` measures texts. Returns [(words, size)], where size is under 1
    only for a single word that is too wide."""
    parts = {n: 1 for n in range(len(lines))}
    done, open_lines = {}, list(range(len(lines)))
    while open_lines:
        made = {n: cut(lines[n], parts[n]) for n in open_lines}
        wide = iter(widths([text_of(piece).strip() for n in open_lines for piece in made[n]]))
        still = []
        for n in open_lines:
            sizes = [next(wide) for _ in made[n]]
            if max(sizes) > room and len(made[n]) < len(whole(lines[n])):
                parts[n] += 1
                still.append(n)
            else:
                done[n] = [(piece, min(1.0, room / size)) for piece, size in zip(made[n], sizes)]
        open_lines = still
    return [piece for n in sorted(done) for piece in done[n]]


def schedule(lines, rows, length, free_from=0.0):
    """When and where each line stands. A line makes room for a new one as soon as it is sung, so the words that come
    next are always there to read. Returns ([(row, show, hide)], [start of every part after a pause])."""
    groups = [[0]]
    for n in range(1, len(lines)):
        ended = max(words[-1][2] for words in lines[groups[-1][0]:n])
        if lines[n][0][1] - ended >= PAUSE:
            groups.append([])
        groups[-1].append(n)
    shown, entries = [None] * len(lines), []
    clear = free_from
    for number, group in enumerate(groups):
        first = lines[group[0]][0][1]
        show = min(first, max(clear, first - LEAD))
        entries.append((first, show))
        over = max(lines[n][-1][2] for n in group)
        following = lines[groups[number + 1][0]][0][1] if number + 1 < len(groups) else length
        clear = min(over + 1.0, max(over, following))
        begins = {}
        for place, n in enumerate(group):
            begins[n] = show if place < rows else max(begins[group[place - rows]], min(lines[group[place - rows]][-1][2], lines[n][0][1]))
        for place, n in enumerate(group):
            hide = begins[group[place + rows]] if place + rows < len(group) else clear
            shown[n] = (place % rows, begins[n], hide)
    return shown, entries


def fill(words, show):
    """The words with the commands that fill them in. Letters read from the right cannot be filled from the right,
    so there every word lights up as a whole."""
    out, now = [], round(show * 100)
    for word, start, end in words:
        first, last = max(now, round(start * 100)), max(now, round(start * 100), round(end * 100))
        if first > now:
            out.append(f"{{\\k{first - now}}}")
        # an escaped word without the mark for its direction, which the line has once
        body = escaped(word)[1:]
        out.append(f"{{\\{'k' if right_to_left(word) else 'kf'}{last - first}}}{body}")
        now = last
    return "".join(out)


def events(lines, shown, entries, look):
    """The lines, a countdown before each part and the title of the song as events of an ASS script.

    `lines` are (words, size). `look`: width, height, size, rows, color, sung, countdown, title, artist, title_until."""
    wide, size, gap = look["width"], look["size"], look["size"] * 1.55
    top = look["height"] / 2 - gap * (look["rows"] - 1) / 2
    edge = f"\\bord{size * 0.07:.1f}\\shad0\\3c&H000000&\\3a&H50&"
    out = []
    for (words, small), (row, show, hide) in zip(lines, shown):
        text = text_of(words)
        mark = "\u200f" if right_to_left(text) else "\u200e"
        fade = min(150, int((hide - show) * 250))
        out.append(f"Dialogue: 1,{stamp(show)},{stamp(hide)},Strong,,0,0,0,,{{\\an5\\pos({wide / 2:.1f},{top + gap * row:.1f})"
                   f"\\fs{size * small:.1f}\\1c{colour(look['sung'])}\\2c{colour(look['color'])}{edge}\\fad({fade},{fade})}}"
                   + mark + fill(words, show))
    if look["countdown"]:
        r = size * 0.16
        k = r * 0.5523
        circle = (f"m {r:.1f} 0 b {r + k:.1f} 0 {2 * r:.1f} {r - k:.1f} {2 * r:.1f} {r:.1f} {2 * r:.1f} {r + k:.1f} {r + k:.1f} {2 * r:.1f} {r:.1f} {2 * r:.1f} "
                  f"{r - k:.1f} {2 * r:.1f} 0 {r + k:.1f} 0 {r:.1f} 0 {r - k:.1f} {r - k:.1f} 0 {r:.1f} 0")
        for first, show in entries:
            for left in (3, 2, 1):          # as many dots as seconds are left
                if first - show < 3:
                    break
                x = wide / 2 + (2 - left) * -3.2 * r
                out.append(f"Dialogue: 1,{stamp(first - 3)},{stamp(first - left + 1)},Strong,,0,0,0,,{{\\an5\\pos({x:.1f},{top - gap:.1f})"
                           f"\\1c{colour(look['sung'])}{edge}\\p1}}{circle}{{\\p0}}")
    if look["title_until"] > 0:
        for text, style, scale, y in ((look["title"], "Strong", 1.25, -0.5 if look["artist"] else 0), (look["artist"], "Light", 0.7, 0.75)):
            if text:
                out.append(f"Dialogue: 2,{stamp(0)},{stamp(look['title_until'])},{style},,0,0,0,,{{\\an5\\pos({wide / 2:.1f},"
                           f"{look['height'] / 2 + y * size * 1.4:.1f})\\fs{size * scale * look['shrink'][style]:.1f}"
                           f"\\1c{colour(look['color'])}{edge}\\fad(200,300)}}{escaped(text)}")
    return out
