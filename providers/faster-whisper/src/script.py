"""Put the times of heard words on the words of a script.

The recogniser hears roughly what the script says: names come out misspelt, numbers as digits, a
word goes missing. So both are lined up as wholes, and every script word takes the time of the
word it lines up with, or a share of the time between its neighbours.
"""
import re
import unicodedata
from difflib import SequenceMatcher

import numpy as np

SAME, SWAP, SKIP = 4, -3, -2     # lining up: the same word, another word in its place, a word only one side has
MOST = 400_000_000               # script words times heard words that still fit in memory
ALIKE = 0.35                     # a sentence whose letters agree less than this was not said
PAUSE = 0.6                      # seconds of silence that keep words apart
ALIKE_SHORT = 0.55               # the same for a short sentence, where a few letters agree by chance
LETTERS = 3                      # a sentence of so few letters has to be heard exactly
SHORT = 3                        # up to this many words, between good matches, may be heard as something else ("1961")
NOTE = re.compile(r"\[[^\[\]\n]*\]")     # [Chorus], [music]: for the reader, not spoken
SENTENCE = re.compile(r"[.?!…。？！۔؟।][\"'”’»)\]」』]*$")
FULL_STOP = re.compile(r"[。？！｡][\"'”’»)\]」』）】]*$")      # Chinese and Japanese put no space after these


def _unspaced(char):
    """Chinese, Japanese kana, Thai, Lao, Burmese and Khmer put no space between words."""
    code = ord(char)
    return (0x3040 <= code <= 0x30FF or 0x3400 <= code <= 0x9FFF or 0xF900 <= code <= 0xFAFF
            or 0x20000 <= code <= 0x3FFFF or 0x0E00 <= code <= 0x0EFF or 0x1000 <= code <= 0x109F
            or 0x1780 <= code <= 0x17FF)


def key(text):
    """What two spellings of one word share: letters and digits, without case, accents or vowel signs above."""
    text = unicodedata.normalize("NFKD", text).casefold()
    return "".join(c for c in text if unicodedata.category(c)[0] in "LN" or unicodedata.category(c) == "Mc")


def pieces(text):
    """The text cut into words, each with the space before it. Joined again they give the text back.
    Writing without spaces is cut into characters; signs stay with the word they follow."""
    out = []
    for chunk in re.findall(r"\s*\S+", text):
        start = len(out)
        for char in chunk:
            last = out[-1] if len(out) > start else None
            if last is None:
                out.append(char)
            elif key(last) and key(char) and (_unspaced(char) or _unspaced(last.strip()[-1])
                                              or any(map(_unspaced, last))):
                out.append(char)
            else:
                out[-1] = last + char
        if len(out) - start == 1 and start and not key(out[-1]):      # a dash on its own
            out[-2:] = [out[-2] + out[-1]]
    return out


def read(text):
    """[[word, ...], ...]: the lines of a script that hold words, without notes in [brackets]."""
    lines = []
    for line in NOTE.sub(" ", text).splitlines():
        words = pieces(" ".join(line.split()))
        if len(words) > 1 and not key(words[0]):          # "- Hello": the dash goes with the word after it
            words[:2] = [words[0] + words[1]]
        if any(key(word) for word in words):
            lines.append(words)
    return lines


def _fine(heard):
    """Heard words cut the same way as the script, sharing out their time by length."""
    out = []
    for text, start, end, *_ in heard:
        parts = [part for part in pieces(text) if key(part)]
        total, done = sum(len(key(part)) for part in parts), 0
        for part in parts:
            size = len(key(part))
            out.append((key(part), start + (end - start) * done / total, start + (end - start) * (done + size) / total))
            done += size
    return out


def line_up(ours, theirs):
    """[(i, j)] in order, where i or j is None for a word only the other side has. The best over the whole text."""
    n, m = len(ours), len(theirs)
    numbers = {}
    a = np.array([numbers.setdefault(word, len(numbers)) for word in ours], dtype=np.int32)
    b = np.array([numbers.setdefault(word, len(numbers)) for word in theirs], dtype=np.int32)
    came = np.zeros((n + 1, m + 1), dtype=np.uint8)       # 0: both, 1: only ours, 2: only theirs
    came[0, 1:], came[1:, 0] = 2, 1
    # Break ties in favour of consecutive exact matches, so a shared ending stays with the words heard before it.
    # Even the longest run earns fewer extra points than one point of the original score.
    unit = min(n, m) + 1
    steps = SKIP * unit * np.arange(m + 1, dtype=np.int64)
    row = steps.copy()
    for i in range(1, n + 1):
        same = b == a[i - 1]
        both = row[:-1] + np.where(same, SAME * unit, SWAP * unit)
        if i > 1:
            both[1:] += same[1:] & (b[:-1] == a[i - 2]) & (came[i - 1, 1:m] == 0)
        best = row + SKIP * unit
        came[i, 1:] = both < best[1:]
        best[1:] = np.maximum(best[1:], both)
        row = np.maximum.accumulate(best - steps) + steps
        came[i][row > best] = 2
    pairs, i, j = [], n, m
    while i or j:
        way = came[i, j]
        i, j = i - (way != 2), j - (way != 1)
        pairs.append((i if way != 2 else None, j if way != 1 else None))
    return pairs[::-1]


def _sentences(lines):
    """(first, last + 1) of every sentence, counted in words over the whole script.
    The end of a line ends one too, and so does a Chinese or Japanese full stop without a space after it."""
    out, start, now = [], 0, 0
    for line in lines:
        for i, word in enumerate(line):
            now += 1
            if i == len(line) - 1 or FULL_STOP.search(word) or SENTENCE.search(word) and line[i + 1][:1].isspace():
                out.append((start, now))
                start = now
    return out


def _share(words, start, end):
    """The time from start to end, shared out by the length of the words."""
    sizes = [max(1, len(key(word))) for word in words]
    marks = np.concatenate([[0], np.cumsum(sizes)]) / sum(sizes) * (end - start) + start
    return list(zip(marks[:-1].tolist(), marks[1:].tolist()))


def _join_extra(near, pairs, theirs):
    """One script word can be heard as several ("1961"): heard words left over right beside a swapped
    word belong to it too, up to the next pause."""
    for order, add in ((pairs, list.append), (pairs[::-1], lambda found, j: found.insert(0, j))):
        found = None
        for i, j in order:
            if i is not None:
                found = near.get(i)
            elif found is not None:
                edge = found[-1] if add is list.append else found[0]
                first, second = sorted((edge, j))
                if second - first == 1 and theirs[second][1] - theirs[first][2] <= PAUSE:
                    add(found, j)
                else:
                    found = None


def _sounds_like(text, sound, short):
    """Whether enough letters of a sentence were heard, in order. Unrelated words share a few letters by chance,
    so a short sentence has to be like the whole sound in its place."""
    if len(text) <= LETTERS:
        return bool(text) and text == sound
    same = sum(block.size for block in SequenceMatcher(None, text, sound, autojunk=False).get_matching_blocks()
               if block.size > 1)
    return same >= (ALIKE_SHORT * (len(text) + len(sound)) / 2 if short else ALIKE * len(text))


def _vouched(good, n, text):
    """Whether the sentences around a short one were heard, so that other sounds in its place must be it.
    Speech before or after the script is common, so at its edges only a number is taken on trust."""
    before, after = n > 0 and good[n - 1], n + 1 < len(good) and good[n + 1]
    edge = n in (0, len(good) - 1)
    return before and after or edge and (before or after) and any(map(str.isdigit, text))


def place(lines, heard):
    """([[(word, start, end), ...] for every line], [sentence that was not said, ...]).
    A line nobody said comes back empty."""
    words = [word for line in lines for word in line]
    ours, theirs = [key(word) for word in words], _fine(heard)
    pairs = line_up(ours, [word for word, _, _ in theirs]) if theirs else []

    # what was heard in the place of every script word
    exact, near = {}, {}
    for i, j in pairs:
        if i is not None and j is not None:
            if ours[i] == theirs[j][0]:
                exact[i] = j
            else:
                near[i] = [j]
    _join_extra(near, pairs, theirs)

    parts, heard_there, good = _sentences(lines), [], []
    for first, end in parts:
        text = "".join(ours[first:end])
        found = sorted([exact[i] for i in range(first, end) if i in exact]
                       + [j for i in range(first, end) for j in near.get(i, ())])
        heard_there.append(found)
        good.append(_sounds_like(text, "".join(theirs[j][0] for j in found), end - first <= SHORT))

    said, missing = [False] * len(words), []
    for n, (first, end) in enumerate(parts):
        if good[n] or heard_there[n] and end - first <= SHORT and _vouched(good, n, "".join(ours[first:end])):
            said[first:end] = [True] * (end - first)
        else:
            missing.append("".join(words[first:end]).strip())

    times, i = [None] * len(words), 0
    while i < len(words):
        if not said[i] or i in exact:
            if said[i]:
                times[i] = theirs[exact[i]][1:]
            i += 1
            continue
        end = i
        while end < len(words) and said[end] and end not in exact:
            end += 1
        taken = [j for k in range(i, end) for j in near.get(k, ())]
        if taken:
            times[i:end] = _share(words[i:end], theirs[taken[0]][1], theirs[taken[-1]][2])
        i = end
    _squeeze(words, times, said)

    out, i = [], 0
    for line in lines:
        out.append([(word, *times[i + k]) for k, word in enumerate(line) if times[i + k] is not None])
        i += len(line)
    return out, missing


def _squeeze(words, times, said):
    """A word the recogniser skipped, inside a sentence it heard, shares the time of the word before it (or after)."""
    i = 0
    while i < len(words):
        if not said[i] or times[i] is not None:
            i += 1
            continue
        end = i
        while end < len(words) and said[end] and times[end] is None:
            end += 1
        if i and times[i - 1] is not None:
            until = times[i - 1][1]
            if end < len(words) and times[end] is not None:       # a small gap belongs to them, a pause does not
                until = max(until, min(times[end][0], until + 0.4 * (end - i)))
            times[i - 1:end] = _share(words[i - 1:end], times[i - 1][0], until)
        elif end < len(words) and times[end] is not None:
            times[i:end + 1] = _share(words[i:end + 1], *times[end])
        i = end
