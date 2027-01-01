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
ALIKE = 0.5           # from here on two spellings can be one word
ALIKE_FAR = 0.7       # the same where much was deleted, so that some word is a little like the new one by chance
GROUP = 4             # words that can be one word in the other spelling: "Mac Donald", "McDonald"
JOIN = 3              # letters that have to be won for every further word in such a group
MOST = 20_000         # new words times old words in one place that are still compared one by one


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


def _letters_won(one, other, enough):
    """How much better it is to read two spellings as one word than as a deleted and an added one, or None."""
    size = len(one) + len(other)
    if 2 * min(len(one), len(other)) < enough * size:
        return None
    same = sum(block.size for block in SequenceMatcher(None, one, other, autojunk=False).get_matching_blocks())
    return 4 * same - size if 2 * same >= enough * size else None


def respelled(new, old):
    """[((a, b), (c, d))]: new[a:b] is old[c:d] in another spelling. Old words outside of these were deleted."""
    enough = ALIKE if len(old) <= 4 * len(new) else ALIKE_FAR
    shapes = [(1, 1)] + [shape for n in range(2, GROUP + 1) for shape in ((1, n), (n, 1))]
    best = [[(0, None)] * (len(old) + 1) for _ in range(len(new) + 1)]
    for i in range(1, len(new) + 1):
        for j in range(1, len(old) + 1):
            top = max(best[i - 1][j], best[i][j - 1], key=lambda way: way[0])
            for a, b in shapes:
                if a > i or b > j:
                    continue
                won = _letters_won("".join(new[i - a:i]), "".join(old[j - b:j]), enough)
                if won is None:
                    continue
                won += best[i - a][j - b][0] - JOIN * (a + b - 2)
                if won > top[0]:
                    top = (won, ((i - a, i), (j - b, j), best[i - a][j - b][1]))
            best[i][j] = top
    found, way = [], best[-1][-1][1]
    while way:
        found.append(way[:2])
        way = way[2]
    return found[::-1]


def _rewritten(new, old):
    """(places in `old` that are still said, words of `new` that are not) between two words that did not change."""
    if len(new) * len(old) > MOST:
        alike = SequenceMatcher(None, "".join(new), "".join(old), autojunk=False).ratio()
        return (range(len(old)), []) if alike >= ALIKE else ([], new)
    still, added, i, j = [], [], 0, 0
    for (a, b), (c, d) in respelled(new, old) + [((len(new),) * 2, (len(old),) * 2)]:
        if 0 < a - i == c - j <= 2:          # one or two words in the place of as many: corrected, however different
            still += range(j, c)
        else:
            added += new[i:a]
        still += range(c, d)
        i, j = b, d
    return still, added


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
        if new:             # a corrected spelling is not a cut, and a deletion beside it still is one
            still, unsaid = _rewritten(new, old)
            keep.update(owner[j + 1 + n] for n in still)
            added += unsaid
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
