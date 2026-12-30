"""Words, lines, and how a translated sentence is laid back over its captions."""
import html
import re
import unicodedata

from captions import ENTITY, TAG

SENTENCE = tuple(".!?…。！？۔؟।")
CLAUSE = tuple(",;:،؛、，；：–—")
CLOSING = "\"'”’»)]」』）】"
OPENING = "「『（【《([“‘«¿¡"


def bare(text):
    return html.unescape(TAG.sub("", text))


def width(text):
    """Characters a reader sees. Chinese, Japanese and Korean ones take the room of two."""
    return sum(2 if unicodedata.east_asian_width(char) in "WF" else 1 for char in bare(text) if unicodedata.category(char) not in ("Mn", "Me", "Cf"))


class Atom:
    """A word, or one character of a script that breaks anywhere, with the tags at it."""

    def __init__(self, text, space, before, after):
        self.text, self.space, self.before, self.after = text, space, before, after
        self.width = width(text)

    def cost(self):
        """How bad it is to break after this word."""
        shown = bare(self.text).rstrip(CLOSING)
        return 0 if shown.endswith(SENTENCE) else 1 if shown.endswith(CLAUSE) else 3


def _breaks_anywhere(char):
    return unicodedata.east_asian_width(char) in "WF" and not "\uac00" <= char <= "\ud7a3"        # Korean has spaces


def _name(tag):
    return re.match(r"</?([a-zA-Z]+)", tag)[1].lower()


def atoms(text):
    found, open_tags, now, before, space = [], [], "", [], False

    def finish():
        nonlocal now, space
        if width(now):
            found.append(Atom(now, space, before, list(open_tags)))
            now, space = "", False

    for part in re.split(f"({TAG.pattern})", text):
        if TAG.fullmatch(part):
            if part.startswith("</"):
                now += part
                for k in reversed(range(len(open_tags))):
                    if _name(open_tags[k]) == _name(part):
                        del open_tags[k]
                        break
                if found and not width(now):            # it closes the word before
                    found[-1].text += now
                    found[-1].after = list(open_tags)
                    now = ""
            else:
                finish()
                if not now:
                    before = list(open_tags)
                now += part
                open_tags.append(part)
            continue
        for char in re.findall(rf"{ENTITY.pattern}|.", part, re.S):
            seen = html.unescape(char)
            if seen.isspace() and seen != "\u00a0":
                finish()
                space = True
                continue
            last = bare(now)[-1:]
            if last and (_breaks_anywhere(seen[0]) or _breaks_anywhere(last)):
                if last not in OPENING and unicodedata.category(seen[0]) not in ("Pe", "Pf", "Po", "Lm", "Mn") and seen not in "ぁぃぅぇぉっゃゅょァィゥェォッャュョー":
                    finish()
            if not now:
                before = list(open_tags)
            now += char
    finish()
    if now and found:
        found[-1].text += now
    return found


def size(words):
    return sum(word.width + (word.space and n > 0) for n, word in enumerate(words))


def write(words):
    """The words as text, with tags closed and opened again where they run on."""
    if not words:
        return ""
    text = "".join((" " if word.space and n else "") + word.text for n, word in enumerate(words))
    return "".join(words[0].before) + text + "".join(f"</{_name(tag)}>" for tag in reversed(words[-1].after))


def wrap(text, longest):
    """As few lines as possible, of similar length and rather broken after punctuation."""
    words = atoms(text)
    if not words:
        return [text] if text else []
    if size(words) <= longest:
        return [text]
    best = {0: (0, 0, [])}                              # words used: lines, cost, breaks
    for start in range(len(words)):
        if start not in best:
            continue
        for end in range(start + 1, len(words) + 1):
            room = size(words[start:end])
            if room > longest and end > start + 1:
                break
            lines, cost, breaks = best[start]
            price = lines + 1, cost + room ** 2 + (3 * words[end - 1].cost() * longest if end < len(words) else 0), breaks + [end]
            if end not in best or price[:2] < best[end][:2]:
                best[end] = price
    ends = best[len(words)][2]
    return [write(words[start:end]) for start, end in zip([0] + ends, ends)]


def share_out(text, shares):
    """Divide a sentence over captions by the room its original took in each, rather at a comma than inside a phrase."""
    words = atoms(text)
    if len(shares) == 1 or len(words) < len(shares):
        return [text] + [""] * (len(shares) - 1)
    total, whole = size(words), sum(shares)
    aims = [sum(shares[:n + 1]) / whole * total for n in range(len(shares) - 1)]
    best = {0: (0.0, [])}
    for n, aim in enumerate(aims):
        row = {}
        for start, (cost, breaks) in best.items():
            for end in range(start + 1, len(words) - (len(aims) - n) + 1):
                price = cost + ((size(words[:end]) - aim) / max(8, total / len(shares)) * 4) ** 2 + words[end - 1].cost()
                if end not in row or price < row[end][0]:
                    row[end] = price, breaks + [end]
        best = row
    ends = min(best.values())[1] + [len(words)]
    return [write(words[start:end]) for start, end in zip([0] + ends, ends)]
