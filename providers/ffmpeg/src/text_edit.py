"""Edit a recording by its text: which words of a transcript an edited text still holds, and where to cut.

Standard library only. A repeated word or a second take leaves several ways to read a deletion, so the
way with the fewest cuts wins, and among those the one that cuts in the longer pauses.
"""
import array
import math
import re
import unicodedata
from difflib import SequenceMatcher

ADDED = 6.0           # cost of a word the recording does not hold; a cut costs about 1
PAUSE_BONUS = 0.3     # how much cheaper a cut gets on each side that has half a second of silence
RATE, HOP = 8000, 80  # sound for finding quiet places: samples a second, samples in 10 ms
REACH = 0.08          # heard word times are this far off at most, so a cut may move into a word's edge


def _unspaced(char):
    """Chinese, Japanese kana, Thai, Lao, Burmese and Khmer put no space between words."""
    code = ord(char)
    return (0x3040 <= code <= 0x30FF or 0x3400 <= code <= 0x9FFF or 0xF900 <= code <= 0xFAFF
            or 0x20000 <= code <= 0x3FFFF or 0x0E00 <= code <= 0x0EFF or 0x1000 <= code <= 0x109F
            or 0x1780 <= code <= 0x17FF)


def tokens(text):
    """The words of a text without case, punctuation or accents, so that only a changed word is a change."""
    text = re.sub(r"(?<=\w)['\u2019\u02bc](?=\w)", "", unicodedata.normalize("NFKD", text).casefold())
    out, joined = [], False
    for char in text:
        kind = unicodedata.category(char)
        if kind == "Mn" or char in "\u200c\u200d":
            continue                      # an accent, a vowel sign or a joiner inside a word
        if kind[0] not in "LNM":
            joined = False
        elif joined and not _unspaced(char):
            out[-1] += char
        else:
            out.append(char)
            joined = not _unspaced(char)
    return out


class _Lowest:
    """The lowest (cost, node) seen at any place before a given one."""
    def __init__(self, size):
        self.tree = [(math.inf, None)] * (size + 1)

    def put(self, place, value):
        place += 1
        while place < len(self.tree):
            if value[0] < self.tree[place][0]:
                self.tree[place] = value
            place += place & -place

    def before(self, place):
        best = (math.inf, None)
        while place > 0:
            if self.tree[place][0] < best[0]:
                best = self.tree[place]
            place -= place & -place
        return best


def match(wanted, spoken, pauses):
    """[(i, j)]: wanted word i is spoken word j. pauses[j] is the silence before spoken word j, with one more at the end."""
    places = {}
    for j, word in enumerate(spoken):
        places.setdefault(word, []).append(j)
    ease = [PAUSE_BONUS * min(pause, 0.5) / 0.5 for pause in pauses]
    ends, latest = _Lowest(len(spoken)), {}          # the best way to have come as far as each spoken word
    best = (ADDED * len(wanted), None)
    for i, word in enumerate(wanted):
        found = []
        for j in places.get(word, ()):
            start = 0.0 if j == 0 else 1 - ease[j]
            cost, before = ADDED * i + start, None
            jumped, node = ends.before(j)
            if jumped + ADDED * i + start < cost:
                cost, before = jumped + ADDED * i + start, node
            if j - 1 in latest and latest[j - 1][0] + ADDED * i <= cost:
                cost, before = latest[j - 1][0] + ADDED * i, latest[j - 1][1]
            found.append((j, cost - ADDED * (i + 1), (i, j, before)))
        for j, cost, node in found:
            if j not in latest or cost <= latest[j][0]:
                latest[j] = (cost, node)
            ends.put(j, (cost - ease[j + 1], node))
            last = 0.0 if j == len(spoken) - 1 else 1 - ease[j + 1]
            if cost + ADDED * len(wanted) + last < best[0]:
                best = (cost + ADDED * len(wanted) + last, node)
    pairs, node = [], best[1]
    while node:
        pairs.append(node[:2])
        node = node[2]
    return pairs[::-1]


def kept_words(words, text):
    """(the numbers of the words to keep, the wanted words nobody says there). words: [(text, start, end)]"""
    spoken, owner = [], []
    for n, word in enumerate(words):
        for token in tokens(word[0]):
            spoken.append(token)
            owner.append(n)
    wanted = tokens(text)
    pauses = [0.0] + [max(0.0, words[b][1] - words[a][2]) if a != b else 0.0 for a, b in zip(owner, owner[1:])] + [0.0]
    pairs = match(wanted, spoken, pauses)
    keep, added = {owner[j] for _, j in pairs}, []
    edges = [(-1, -1)] + pairs + [(len(wanted), len(spoken))]
    for (i, j), (next_i, next_j) in zip(edges, edges[1:]):
        new, old = wanted[i + 1:next_i], spoken[j + 1:next_j]
        if not new:
            continue
        # a corrected spelling is not a cut: the words between two kept ones were rewritten, not removed
        alike = SequenceMatcher(None, "".join(new), "".join(old), autojunk=False).ratio() if old else 0
        if old and (alike >= 0.5 or len(new) == len(old) <= 2):
            keep.update(owner[j + 1:next_j])
        else:
            added += new
    # a mark or a sound without letters goes with the word before it
    lettered = set(owner)
    for n in range(len(words)):
        if n not in lettered and (n - 1 in keep or n == 0 and 1 in keep):
            keep.add(n)
    return sorted(keep), added


def levels(samples):
    """Loudness of every 10 ms of 16-bit sound, as mean absolute sample values."""
    sound = array.array("h")
    sound.frombytes(samples[:len(samples) // 2 * 2])
    return [sum(map(abs, sound[at:at + HOP])) / HOP for at in range(0, len(sound), HOP)]


def _quietest(loud, start, end, near):
    """The middle of the quietest 30 ms between two times, the nearest to `near` if several are as quiet."""
    first, last = max(1, math.ceil(start * RATE / HOP)), min(len(loud) - 2, math.floor(end * RATE / HOP) - 1)
    if last < first:
        return near
    return min(((sum(loud[n - 1:n + 2]), abs((n + .5) * HOP / RATE - near), (n + .5) * HOP / RATE)
                for n in range(first, last + 1)))[2]


def spans(words, keep, duration, breath, loud, fps):
    """[(start, end)] of the recording to keep. The start and end of the recording stay if their words do."""
    runs = []
    for n in keep:
        if runs and n == runs[-1][1] + 1:
            runs[-1][1] = n
        else:
            runs.append([n, n])
    out = []
    for first, last in runs:
        start, end = 0.0, duration
        if first > 0:
            quiet, begins = words[first - 1][2], words[first][1]
            start = begins - breath if begins - quiet >= 2 * breath else _quietest(
                loud, min(quiet, begins) - REACH, max(quiet, begins) + REACH, (quiet + begins) / 2)
        if last < len(words) - 1:
            ends, begins = words[last][2], words[last + 1][1]
            end = ends + breath if begins - ends >= 2 * breath else _quietest(
                loud, min(ends, begins) - REACH, max(ends, begins) + REACH, (ends + begins) / 2)
        if fps:                            # whole pictures, so that picture and sound stay together over many cuts
            start, end = round(start * fps) / fps, round(end * fps) / fps
        start, end = max(start, out[-1][1] if out else 0.0), min(end, duration)
        if end - start < 0.02:
            continue
        if out and start - out[-1][1] < 1e-6:
            out[-1] = (out[-1][0], end)
        else:
            out.append((start, end))
    return out
