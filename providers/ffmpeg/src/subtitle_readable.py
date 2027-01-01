"""Fit subtitles to what people can read: line length, number of lines, time on screen and overlaps.

Only the times and the places where captions and lines break may change. Every word and every tag stays.
"""
import html
import re
import unicodedata

GAP = 0.08              # two pictures at 25 a second, so that the eye notices a new caption
LONGEST = 7.0           # seconds for a caption that is made by joining two
CLOCK = r"(?:\d+:){0,2}\d+(?:[.,]\d+)?"
TIMES = re.compile(rf"^\s*({CLOCK})[ \t]*-->[ \t]*({CLOCK})(?=\s|$)(.*)$")
TAG = re.compile(r"</?[a-zA-Z][^<>]*>|<[\d:.]+>|\{\\[^{}]*\}")
WORD_TIME = re.compile(r"<\d[\d:.]*>")
ENTITY = re.compile(r"&(?:#\d+|#[xX][0-9a-fA-F]+|\w+);")
DASH = re.compile(r"\s*[-\u2010-\u2015]\s*\S")
SENTENCE = tuple(".!?\u2026\u3002\uff01\uff1f\u06d4\u061f\u0964")
CLAUSE = tuple(",;:\u060c\u061b\u3001\uff0c\uff1b\uff1a\u2013\u2014")
CLOSING = "\"'\u201d\u2019\u00bb)]\u300d\u300f\uff09\u3011"
OPENING = "\u300c\u300e\uff08\u3010\u300a"


class Cue:
    def __init__(self, start, end, lines, head="", settings="", number=0):
        self.start, self.end, self.lines = start, end, lines
        self.head, self.settings, self.number = head, settings, number

    @property
    def text(self):
        return "\n".join(self.lines)

    @property
    def place(self):
        """Where the caption stands. Two captions in different places may be shown together."""
        return self.settings.split(), re.findall(r"\\(?:an?\d+|pos\([^)]*\))", self.text)


class Atom:
    """A word, or one character of a script that breaks anywhere, with the tags that belong to it."""
    def __init__(self, text, width, space, hard, before, after):
        self.text, self.width, self.space, self.hard = text, width, space, hard
        self.before, self.after = before, after         # the tags that are open there

    def cost(self):
        """How bad it is to break after this word."""
        shown = TAG.sub("", self.text).rstrip(CLOSING)
        return 0 if shown.endswith(SENTENCE) else 1 if shown.endswith(CLAUSE) else 3


def seconds(clock):
    total = 0.0
    for part in clock.replace(",", ".").split(":"):
        total = total * 60 + float(part)
    return total


def clock(value, vtt):
    millis = max(0, round(value * 1000))
    rest, millis = divmod(millis, 1000)
    return f"{rest // 3600:02d}:{rest // 60 % 60:02d}:{rest % 60:02d}{'.' if vtt else ','}{millis:03d}"


def width(text):
    """Characters a reader sees. Chinese, Japanese and Korean ones take the room and the time of two."""
    shown = html.unescape(TAG.sub("", text))
    return sum(2 if unicodedata.east_asian_width(char) in "WF" else 1 for char in shown
               if unicodedata.category(char) not in ("Mn", "Me", "Cf"))


# ---------------------------------------------------------------- reading and writing

def parse(text, vtt):
    """The file as a list of cues, with everything else (a header, notes, styles) as plain text in between."""
    lines = text.split("\n")
    items, other, i = [], [], 0
    note = vtt              # the header of a WebVTT file runs to the first empty line

    def keep():
        block = "\n".join(other).strip("\n")
        if block.strip():
            items.append(block)
        other.clear()

    while i < len(lines):
        if not lines[i].strip():
            note = False
        elif vtt and (not i or not lines[i - 1].strip()) and re.match(r"NOTE(?:[ \t]|$)|(?:STYLE|REGION)[ \t]*$", lines[i]):
            note = True
        times = None if note else TIMES.match(lines[i])
        if not times:
            if not note and "-->" in lines[i]:
                raise ValueError(f"could not read the caption times {lines[i].strip()!r}: "
                                 "write them as 00:00:01,000 --> 00:00:02,000")
            other.append(lines[i])
            i += 1
            continue
        head = other.pop().strip() if other and other[-1].strip() else ""
        if not vtt and not head.isdigit():      # SRT only has numbers there, so this belongs to something else
            other.extend([head] if head else [])
            head = ""
        keep()
        body, i = [], i + 1
        while i < len(lines) and lines[i].strip():
            if TIMES.match(lines[i]):           # some files leave out the empty line
                if len(body) > 1 and body[-1].isdigit():
                    i -= 1
                    body.pop()
                break
            body.append(lines[i].strip())
            i += 1
        items.append(Cue(seconds(times[1]), seconds(times[2]), body, head, times[3].rstrip()))
    keep()
    return items


def write(items, vtt):
    blocks, number = [], 0
    for item in items:
        if isinstance(item, str):
            blocks.append(item)
            continue
        number += 1
        head = item.head if vtt else str(number)
        blocks.append("\n".join([*([head] if head else []),
                                 f"{clock(item.start, vtt)} --> {clock(item.end, vtt)}{item.settings}", *item.lines]))
    return "\n\n".join(blocks) + "\n"


# ---------------------------------------------------------------- words and lines

def _name(tag):
    return re.match(r"</?([a-zA-Z]+)", tag)[1].lower()


def atoms(cue):
    """The words of a cue. In a conversation every line starts with a dash and stays a line of its own."""
    talk = len(cue.lines) > 1 and all(DASH.match(TAG.sub("", line)) for line in cue.lines)
    found, tags = [], []
    text, before, space, hard = "", [], False, False

    def finish():
        nonlocal text, space, hard
        if text and width(text):
            found.append(Atom(text, width(text), space, hard, before, list(tags)))
            text, space, hard = "", False, False

    for n, line in enumerate(cue.lines):
        if n:
            finish()
            space, hard = True, hard or talk
        for part in re.split(f"({TAG.pattern})", line):
            if TAG.fullmatch(part):
                closing = part.startswith("</")
                if not closing:
                    finish()
                if not text:
                    before = list(tags)
                text += part
                if part.startswith("{"):
                    tags.append(part)
                elif closing:
                    for k in reversed(range(len(tags))):
                        if tags[k].startswith("<") and _name(tags[k]) == _name(part):
                            del tags[k]
                            break
                    if found and not width(text):       # it closes the word before it
                        found[-1].text += text
                        found[-1].after = list(tags)
                        text = ""
                elif not WORD_TIME.fullmatch(part) and _name(part) != "br":
                    tags.append(part)
                continue
            for char in re.findall(rf"{ENTITY.pattern}|.", part):
                if char.isspace() and char != "\u00a0":
                    finish()
                    space = True
                    continue
                wide = unicodedata.east_asian_width(char[0]) in "WF"
                last = TAG.sub("", text)[-1:]
                if last and (wide or unicodedata.east_asian_width(last) in "WF"):
                    # Punctuation stays with the character it belongs to.
                    if last not in OPENING and unicodedata.category(char[0]) not in ("Pe", "Pf", "Po", "Lm", "Mn"):
                        finish()
                if not text:
                    before = list(tags)
                text += char
    finish()
    if text and found:
        found[-1].text += text
        found[-1].after = list(tags)
    return found


def _line_width(words):
    return sum(word.width + (word.space and n > 0) for n, word in enumerate(words))


def _line_count(words, longest):
    """How many lines these words need."""
    count, used = 1, 0
    for n, word in enumerate(words):
        step = word.width + (word.space and used > 0)
        if n and (word.hard or used + step > longest):
            count, used = count + 1, word.width
        else:
            used += step
    return count


def wrap(words, longest):
    """Break into as few lines as possible, of similar length and rather after punctuation."""
    count = _line_count(words, longest)
    # best[k][j]: the lowest cost of putting the first j words on k lines
    best = [{0: (0, [])}]
    for _ in range(count):
        row = {}
        for start, (cost, breaks) in best[-1].items():
            for end in range(start + 1, len(words) + 1):
                if end > start + 1 and words[end - 1].hard:
                    break
                size = _line_width(words[start:end])
                if size > longest and end > start + 1:
                    break
                price = cost + size ** 2 + (3 * words[end - 1].cost() * longest if end < len(words) else 0)
                if end not in row or price < row[end][0]:
                    row[end] = (price, breaks + [end])
        best.append(row)
    ends = best[-1][len(words)][1]
    return ["".join((" " if word.space and n else "") + word.text for n, word in enumerate(words[start:end]))
            for start, end in zip([0] + ends, ends)]


def pieces(words, longest, most):
    """Divide words over captions that each fit, as few as possible, rather between sentences."""
    share = sum(word.width for word in words) / max(1, -(-_line_count(words, longest) // most))
    best = [(0, 0, 0)] + [None] * len(words)            # captions, cost, start of the last one
    for start in range(len(words)):
        if best[start] is None:
            continue
        for end in range(start + 1, len(words) + 1):
            if end > start + 1 and _line_count(words[start:end], longest) > most:
                break
            ending = 0 if end == len(words) or words[end].hard else words[end - 1].cost()
            uneven = (_line_width(words[start:end]) / share - 1) ** 2
            price = (best[start][0] + 1, best[start][1] + ending + 4 * uneven, start)
            if best[end] is None or price < best[end]:
                best[end] = price
    ends = [len(words)]
    while best[ends[0]][2]:
        ends.insert(0, best[ends[0]][2])
    return [words[start:end] for start, end in zip([0] + ends, ends)]


def _tagged(lines, words):
    """Open and close the tags again that run on from the caption before, or into the next one."""
    lines = list(lines)
    lines[0] = "".join(words[0].before) + lines[0]
    lines[-1] += "".join(f"</{_name(tag)}>" for tag in reversed(words[-1].after) if tag.startswith("<"))
    return lines


# ---------------------------------------------------------------- timing

def fits(cue, longest, most):
    return len(cue.lines) <= most and all(width(line) <= longest for line in cue.lines)


def _wanted(cue, speed, shortest):
    return max(shortest, _line_width(atoms(cue)) / speed)


def _join(cues, options, joined):
    """Join a caption that is gone too soon with the next one, when they are parts of one sentence."""
    longest, most, speed, shortest = options
    out = []
    for cue in cues:
        last = out[-1] if out else None
        if last and 0 <= cue.start - last.end <= 0.5 and last.place == cue.place:
            both = Cue(last.start, cue.end, last.lines + cue.lines, last.head, last.settings, last.number)
            plain = [TAG.sub("", line) for line in both.lines]
            hurried = any(c.end - c.start < _wanted(c, speed, shortest) - 0.001 for c in (last, cue))
            ended = plain[len(last.lines) - 1].rstrip(CLOSING).endswith(SENTENCE)
            if (hurried and not ended and both.end - both.start <= LONGEST and "<v" not in both.text
                    and "{\\" not in both.text and not WORD_TIME.search(both.text)
                    and not any(DASH.match(line) for line in plain)
                    and _line_count(atoms(both), longest) <= most):
                both.lines = wrap(atoms(both), longest)
                out[-1] = both
                joined.append(cue.number)
                continue
        out.append(cue)
    return out


def improve(items, longest=42, most=2, speed=17.0, shortest=1.0):
    """The new items, and a report of what changed and what is still hard to read."""
    cues = [item for item in items if isinstance(item, Cue)]
    if not cues:
        raise ValueError("subtitle file contains no captions")
    for number, cue in enumerate(cues, 1):
        cue.number = number
        if cue.end <= cue.start:
            raise ValueError(f"caption {number} ends before it starts: correct its times first")
    options = (longest, most, speed, shortest)
    joined, split, rewrapped, longer, shorter = [], [], [], [], []
    result, group = [], []

    def finish():
        result.extend(_time(_join(group, options, joined), options, split, rewrapped, longer, shorter))
        group.clear()

    for item in items:          # a note or style between captions keeps its place
        if isinstance(item, Cue):
            group.append(item)
        else:
            finish()
            result.append(item)
    finish()
    done = [item for item in result if isinstance(item, Cue)]
    hard = []
    for n, cue in enumerate(done, 1):
        rate = _line_width(atoms(cue)) / (cue.end - cue.start)
        reasons = []
        if rate > speed * 1.01:
            reasons.append("too fast")
        if cue.end - cue.start < shortest - 0.011:
            reasons.append("too short")
        if not fits(cue, longest, most):
            reasons.append("too long")
        if n < len(done) and cue.start <= done[n].start < cue.end - 0.001 and cue.place == done[n].place:
            reasons.append("overlaps the next caption")
        if reasons:
            hard.append({"caption": n, "start_seconds": round(cue.start, 3),
                         "characters_per_second": round(rate, 1), "reasons": reasons})
    return result, {
        "captions_before": len(cues), "captions_after": len(done), "joined": len(joined), "split": len(split),
        "new_line_breaks": len(rewrapped), "shown_longer": len(longer), "overlaps_removed": len(shorter),
        "still_hard_to_read": hard}


def _time(cues, options, split, rewrapped, longer, shorter):
    longest, most, speed, shortest = options
    out = []
    for n, cue in enumerate(cues):
        after = cues[n + 1] if n + 1 < len(cues) else None
        words = atoms(cue)
        parts = [words] if fits(cue, longest, most) or not words else pieces(words, longest, most)
        wanted = _wanted(cue, speed, shortest) + GAP * (len(parts) - 1)
        if after and cue.start < after.start < cue.end and after.place == cue.place:
            # Two people who talk at once are shown together on purpose. Only a caption that has been read may go early.
            if after.start - GAP - cue.start >= wanted:
                cue.end = after.start - GAP
                shorter.append(cue.number)
        elif cue.end - cue.start < wanted:
            end = cue.start + wanted
            if after and after.start >= cue.end:
                end = min(end, max(cue.end, after.start - GAP))
            if end > cue.end + 0.001:
                cue.end = end
                longer.append(cue.number)
        if fits(cue, longest, most) or not words:
            out.append(cue)
            continue
        room = cue.end - cue.start - GAP * (len(parts) - 1)
        total = sum(_line_width(part) for part in parts)
        spans = [room * _line_width(part) / total for part in parts]
        # Word times belong to one caption, and a part that only flashes by helps nobody.
        if len(parts) == 1 or WORD_TIME.search(cue.text) or min(spans) < min(shortest, 1.0) * 0.7:
            cue.lines = wrap(words, longest)
            rewrapped.append(cue.number)
            out.append(cue)
            continue
        split.append(cue.number)
        start = cue.start
        for k, (part, span) in enumerate(zip(parts, spans)):
            out.append(Cue(start, start + span if k + 1 < len(parts) else cue.end, _tagged(wrap(part, longest), part),
                           cue.head if not k else "", cue.settings, cue.number))
            start += span + GAP
    return out


def make_readable(text, vtt, longest, most, speed, shortest):
    items, report = improve(parse(text, vtt), longest, most, speed, shortest)
    return write(items, vtt), report
