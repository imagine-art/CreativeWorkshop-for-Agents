"""Hide words in squares of letters, one puzzle on a page, and show where they are on pages at the end."""
import math
import os
import random
import re
import tempfile
import unicodedata
import zlib

import typst

from photo_calendar import _quoted

PAPERS = {"a4": (210, 297), "a5": (148, 210), "letter": (215.9, 279.4), "6x9": (152.4, 228.6)}
LARGEST = 30        # letters on a side that can still be read on paper
MOST_WORDS = 40     # on one page
MOST_PUZZLES = 200
ACROSS, DOWN, FALLING, RISING = (0, 1), (1, 0), (1, 1), (-1, 1)
WAYS = {"easy": [ACROSS, DOWN], "medium": [ACROSS, DOWN, FALLING, RISING]}
WAYS["hard"] = WAYS["medium"] + [(-row, -column) for row, column in WAYS["medium"]]
# Letters to fill the square when the words themselves have only a few different ones.
ALPHABETS = ("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "0123456789", "ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ", "АБВГДЕЖЗИКЛМНОПРСТУФХЦЧШЫЬЮЯ",
             "אבגדהוזחטיכלמנסעפצקרשת", "ابتثجحخدذرزسشصضطظعغفقلمنهو")
FEW = 12
# One family that holds every Arabic, Persian, Urdu and Hebrew letter. If the letters of a word come from two fonts,
# they do not join in the list of words.
FONTS = ("Libertinus Serif", "Noto Naskh Arabic", "Geeza Pro", "Segoe UI", "Arial", "Tahoma", "DejaVu Sans")

NARROWED = """#let narrowed(wide, size, weight, words) = context {
  let made = text(size: size, weight: weight, words)
  let space = measure(made).width
  if space > wide { text(size: size * (wide / space), weight: weight, words) } else { made }
}"""


def _letters(word):
    """The letters of a word as they stand in the square: capitals, without spaces or marks such as hyphens."""
    letters = []
    for char in unicodedata.normalize("NFC", unicodedata.normalize("NFC", word).upper()):
        kind = unicodedata.category(char)
        if kind[0] == "M" and letters:
            letters[-1] += char             # an accent or vowel sign stays with its letter
        elif kind[0] in "LN":
            letters.append(char)
    return tuple(letters)


def _puzzles(text, title):
    """Titles with their words. The same word twice in one puzzle is taken once."""
    puzzles, again = [(title, {})], 0
    for line in text.replace("\r", "\n").split("\n"):
        if line.lstrip().startswith("#"):
            puzzles.append((" ".join(line.lstrip(" \t#").split()) or title, {}))
            continue
        for word in re.split(r"[,;\t]", line):
            word = " ".join(word.split())
            if not word:
                continue
            letters = _letters(word)
            if len(letters) < 2:
                raise ValueError(f"{word!r} has fewer than two letters to hide")
            if len(letters) > LARGEST:
                raise ValueError(f"{word!r} has {len(letters)} letters. The longest word that fits a page has {LARGEST}")
            again += letters in puzzles[-1][1]
            puzzles[-1][1].setdefault(letters, word)
    puzzles = [puzzle for puzzle in puzzles if puzzle[1]]
    if not puzzles:
        raise ValueError("the list has no words. Write one on each line")
    if len(puzzles) > MOST_PUZZLES:
        raise ValueError(f"the list has {len(puzzles)} puzzles, and {MOST_PUZZLES} is the most. Split it")
    for name, words in puzzles:
        if len(words) > MOST_WORDS:
            raise ValueError(f"{name!r} has {len(words)} words, and {MOST_WORDS} is the most on one page. Begin another puzzle with a line such as # More words")
    return puzzles, again


def _cells(row, column, way, length):
    return [(row + way[0] * n, column + way[1] * n) for n in range(length)]


def _found(square, word, ways):
    """Every place where a word can be read. A word that is the same backwards counts once."""
    size, places = len(square), {}
    for row in range(size):
        for column in range(size):
            if square[row][column] != word[0]:
                continue
            for way in ways:
                last = row + way[0] * (len(word) - 1), column + way[1] * (len(word) - 1)
                if not (0 <= last[0] < size and 0 <= last[1] < size):
                    continue
                cells = _cells(row, column, way, len(word))
                if all(square[r][c] == letter for (r, c), letter in zip(cells, word)):
                    places.setdefault(frozenset(cells), cells)
    return list(places.values())


def _inside(word, longer, ways, longer_ways):
    """Is the word sure to be found in the longer one, wherever that is hidden?"""
    if set(ways) != set(longer_ways):       # one is read from the left and the other from the right
        return False
    reads = [longer, longer[::-1]] if {(0, 1), (0, -1)} <= set(ways) else [longer]
    return any(read[n:n + len(word)] == word for read in reads for n in range(len(read) - len(word) + 1))


def _hide(words, size, ways, chance):
    """A square with every word in it once, or nothing when this try does not work out. `ways` has those of each word."""
    square = [[None] * size for _ in range(size)]
    longest_first = sorted(words, key=lambda word: (-len(word), word))
    # SUN is already hidden in SUNFLOWER. A second one would leave two right answers.
    held = {word for n, word in enumerate(longest_first) if any(_inside(word, longer, ways[word], ways[longer]) for longer in longest_first[:n])}
    for word in longest_first:
        if word in held:
            continue
        best = None
        for way in ways[word]:
            for row in range(size):
                for column in range(size):
                    last = row + way[0] * (len(word) - 1), column + way[1] * (len(word) - 1)
                    if not (0 <= last[0] < size and 0 <= last[1] < size):
                        continue
                    there = [square[r][c] for r, c in _cells(row, column, way, len(word))]
                    if any(old is not None and old != letter for old, letter in zip(there, word)):
                        continue
                    # Any place will do, but one that crosses another word is a little better.
                    score = chance.random() + 0.25 * sum(old is not None for old in there)
                    if best is None or score > best[0]:
                        best = score, row, column, way
        if best is None:
            return None
        for (row, column), letter in zip(_cells(*best[1:], len(word)), word):
            square[row][column] = letter
    before = {word: _found(square, word, ways[word]) for word in words}
    if any(len(places) != 1 for word, places in before.items() if word not in held):
        return None
    # The empty places take letters of the words themselves, so any alphabet works and none of them stands out.
    own = {letter for word in words for letter in word}
    pool = sorted(own.union(*(alphabet for alphabet in ALPHABETS if own.intersection(alphabet))) if len(own) < FEW else own)

    def any_letter():
        return pool[int(chance.random() * len(pool))]

    empty = {(r, c) for r in range(size) for c in range(size) if square[r][c] is None}
    for r, c in sorted(empty):
        square[r][c] = any_letter()
    for _ in range(60):
        extra = [cells for word in words for cells in _found(square, word, ways[word]) if empty.intersection(cells)]
        if not extra:
            return square, before
        for cells in extra:                 # a word came about by chance: change one of its letters
            r, c = next(cell for cell in cells if cell in empty)
            square[r][c] = any_letter()
    return None


def _made(name, words, size, ways, chance, leftward=()):
    """A square and the places of its words. Those in `leftward` are read from right to left."""
    ways = {word: [(row, -column) for row, column in ways] if word in leftward else ways for word in words}
    longest, letters = max(map(len, words)), sum(map(len, words))
    if size and size < longest:
        raise ValueError(f"{name!r} has a word of {longest} letters, which does not fit a size of {size}")
    first = size or min(LARGEST, max(8, longest + (longest < LARGEST), math.ceil(math.sqrt(letters * 1.8))))
    few = len({letter for word in words for letter in word}) < 4     # then a larger square seldom helps
    for side in [first] if size or few else range(first, LARGEST + 1):
        for _ in range(3 if few else 30 if size else 8):
            made = _hide(words, side, ways, chance)
            if made:
                return made
    if few and first >= 8:
        raise ValueError(f"the words of {name!r} have too few different letters to hide them. Add other words")
    raise ValueError(f"the words of {name!r} do not fit. " + ("Choose a larger size or take words out" if size else "Take words out"))


def write(text, s, out_dir, undated, language):
    puzzles, again = _puzzles(text, " ".join(str(s.get("title", "Word search")).split()) or "Word search")
    ways, size = WAYS[str(s.get("level", "medium"))], int(s.get("size", 0))
    page_w, page_h = PAPERS[str(s.get("paper", "a4"))]
    margin = page_w * 0.08
    wide, high = page_w - 2 * margin, page_h - 2 * margin
    parts = [undated, f"#set page(width: {page_w}mm, height: {page_h}mm, margin: 0mm)",
             f"#set text(font: ({', '.join(map(_quoted, FONTS))}))", NARROWED]

    def put(x, y, what):
        return f"#place(dx: {x:.3f}mm, dy: {y:.3f}mm, {what})"

    def words_at(x, y, space, tall, points, words, weight="regular"):
        lang = language(words)
        said = f"text(lang: {_quoted(lang)}, {_quoted(words)})" if lang else _quoted(words)
        return put(x, y, f"box(width: {space:.3f}mm, height: {tall:.3f}mm, align(center + horizon, narrowed({space:.3f}mm, {points:.2f}pt, {_quoted(weight)}, {said})))")

    def drawn(square, x, y, side, shown=()):
        step = side / len(square)

        def middle(cell):
            return x + (cell[1] + 0.5) * step, y + (cell[0] + 0.5) * step

        for cells in shown:
            (x1, y1), (x2, y2) = middle(cells[0]), middle(cells[-1])
            for paint, thick in ((110, 0.8), (222, 0.7)):       # an edge, so that words that cross stay apart
                parts.append(put(0, 0, f"line(start: ({x1:.3f}mm, {y1:.3f}mm), end: ({x2:.3f}mm, {y2:.3f}mm), "
                                       f"stroke: (paint: luma({paint}), thickness: {step * thick:.3f}mm, cap: \"round\"))"))
        for r, row in enumerate(square):
            for c, letter in enumerate(row):
                mx, my = middle((r, c))
                parts.append(put(mx - step / 2, my - step / 2, f"box(width: {step:.3f}mm, height: {step:.3f}mm, align(center + horizon, "
                                                               f"text(size: {step * 0.62:.3f}mm, top-edge: \"cap-height\", bottom-edge: \"baseline\", {_quoted(letter)})))"))
        parts.append(put(x, y, f"rect(width: {side:.3f}mm, height: {side:.3f}mm, stroke: 0.6pt)"))

    made = []
    for number, (name, words) in enumerate(puzzles):
        chance = random.Random(zlib.crc32("\n".join([name, *map("".join, words)]).encode()) * 10_000 + int(s.get("arrangement", 1)))
        leftward = {letters for letters, word in words.items() if language(word)}
        square, places = _made(name, list(words), size, ways, chance, leftward)
        made.append((name, square, places))
        if number:
            parts.append("#pagebreak()")
        base = page_w / 210
        head, line, columns = 18 * base, 7.5 * base, 4 if len(words) > 24 else 3
        list_high = -(-len(words) // columns) * line
        side = min(wide, high - head - list_high - 8 * base)
        parts.append(words_at(margin, margin, wide, head * 0.7, 26 * base, name, "bold"))
        drawn(square, (page_w - side) / 2, margin + head, side)
        for n, word in enumerate(words.values()):
            parts.append(words_at(margin + n % columns * wide / columns + 1, margin + head + side + 8 * base + n // columns * line,
                                  wide / columns - 2, line, 13 * base, word))
    pages = len(made)
    if s.get("answers", True):
        side, head = (wide - margin) / 2, 9 * page_w / 210
        for number, (name, square, places) in enumerate(made):
            if number % 4 == 0:
                pages += 1
                parts.append("#pagebreak()")
                parts.append(words_at(margin, margin, wide, head * 1.4, 22 * page_w / 210, " ".join(str(s.get("answers_title", "Answers")).split()), "bold"))
            x, y = margin + number % 2 * (side + margin), margin + head * 2 + number % 4 // 2 * (side + head * 1.6)
            parts.append(words_at(x, y, side, head * 0.8, 12 * page_w / 210, name, "bold"))
            drawn(square, x, y + head, side, [cells for found in places.values() for cells in found])
    with tempfile.TemporaryDirectory(dir=out_dir) as folder:
        source = os.path.join(folder, "puzzles.typ")
        with open(source, "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(parts) + "\n")
        document = typst.compile(source)
    out = os.path.join(out_dir, "word-search.pdf")
    with open(out, "wb") as f:
        f.write(document)
    props = {"puzzles": len(made), "words": sum(len(words) for _, words in puzzles), "pages": pages,
             "sizes": [len(square) for _, square, _ in made], "bytes": len(document)}
    if again:
        props["repeated_words_left_out"] = again
    return {"document": {"path": out, "format": "pdf", "props": props}}
