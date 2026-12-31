"""Set words into a crossword that crosses them, and lay it out to print with its clues and the answers.

The search for places always runs the same number of rounds with a seeded chance, never against a clock, so one list
gives one puzzle on every computer. Rows and columns are counted from the corner where reading begins: only the
drawing turns a puzzle around for words that run from right to left.
"""
import csv
import os
import random
import re
import tempfile
import unicodedata

import typst

PAPERS = {"a4": (210, 297), "a5": (148, 210), "letter": (215.9, 279.4), "6x9": (152.4, 228.6)}
# Across, down, answers, and the words to use.
HEADINGS = {
    "en": ("Across", "Down", "Answers", "Words"),
    "ar": ("أفقي", "عمودي", "الحل", "الكلمات"),
    "de": ("Waagerecht", "Senkrecht", "Lösung", "Wörter"),
    "es": ("Horizontales", "Verticales", "Solución", "Palabras"),
    "fa": ("افقی", "عمودی", "پاسخ", "واژه‌ها"),
    "fr": ("Horizontalement", "Verticalement", "Solution", "Mots"),
    "he": ("מאוזן", "מאונך", "פתרון", "מילים"),
    "hi": ("बाएँ से दाएँ", "ऊपर से नीचे", "उत्तर", "शब्द"),
    "it": ("Orizzontali", "Verticali", "Soluzione", "Parole"),
    "nl": ("Horizontaal", "Verticaal", "Oplossing", "Woorden"),
    "pl": ("Poziomo", "Pionowo", "Rozwiązanie", "Słowa"),
    "pt": ("Horizontais", "Verticais", "Solução", "Palavras"),
    "tr": ("Soldan sağa", "Yukarıdan aşağıya", "Çözüm", "Kelimeler"),
    "ur": ("دائیں سے بائیں", "اوپر سے نیچے", "جوابات", "الفاظ"),
}
MOST_WORDS, MOST_PUZZLES, LONGEST = 100, 100, 28
GRID_SHARE = 0.64                # of the height of the page
TRIES_PER_WORD = 2000            # places looked at for one word: enough for any language, and lists like AAA, AAB stay quick
FINALS = str.maketrans("ךםןףץ", "כמנפצ")              # Hebrew puzzles use one form of a letter in every place


# ---------------------------------------------------------------- reading the list

def _split(line):
    """The word and the clue of a line: `word: clue`, or two cells of a table."""
    line = re.sub(r"^\d+[.)]\s+", "", line.strip("| \t"))           # rows of a Markdown table, and numbered lists
    if line.startswith('"'):
        mark = re.match(r'"(?:[^"]|"")*"\s*([,;\t:])', line)
        if mark:
            cells = next(csv.reader([line], delimiter=mark[1], skipinitialspace=True))
            return cells[0].strip(), mark[1].join(cells[1:]).strip()
    # A colon inside a time and a hyphen inside a word belong to the word.
    parts = re.split(r"\s*(?:[\t;,=|→،؛：，]|:(?!\d)|(?<!\d):)\s*|\s+[-–—]+\s*|\s*—+\s*", line, maxsplit=1)
    clue = parts[1].strip() if len(parts) > 1 else ""
    if re.fullmatch(r'"(?:[^"]|"")*"', clue):
        clue = clue[1:-1].replace('""', '"')
    return parts[0].strip(), clue


def _squares(word, plain, language):
    """What stands in each square. Marks and joined letters stay with the letter that carries them."""
    word = unicodedata.normalize("NFC", word)
    if language == "tr":
        word = word.replace("i", "İ").replace("ı", "I")
    word = word.translate(FINALS).upper()
    squares = []
    for char in word:
        base = unicodedata.normalize("NFD", char)[0]
        if plain and unicodedata.name(base, "").startswith(("LATIN", "GREEK")):
            char = {"Œ": "OE", "Æ": "AE", "Ø": "O", "Ł": "L"}.get(base, base)
            squares.extend(char)
            continue
        kind = unicodedata.category(char)
        joins = squares and unicodedata.combining(squares[-1][-1]) == 9       # क् + ष is one sign
        if kind[0] == "M" or char in "\u200c\u200d":
            right = squares and unicodedata.bidirectional(squares[-1][0]) in ("R", "AL")
            if squares and kind[0] == "M" and not right and not (plain and squares[-1].isascii()):
                squares[-1] += char                     # vowel points of Arabic and Hebrew are left out, as in newspapers
        elif joins and kind[0] == "L":
            squares[-1] += char
        elif kind[0] in "LN" and char != "\u0640":
            squares.append(char)
    return squares


def _read(text, title, plain, language):
    """[(title, [(word, squares, clue)])], one for each `# title` line."""
    puzzles, entries = [], []
    for number, line in enumerate(text.splitlines(), 1):
        line = line.strip().strip("\ufeff\u200e\u200f")
        if re.match(r"#+\s", line) or line.startswith("#") and not _split(line)[1]:
            if entries:
                puzzles.append((title, entries))
            title, entries = line.lstrip("#").strip(), []
            continue
        if not line.strip(",;\t "):
            continue
        word, clue = _split(line)
        squares = _squares(word, plain, language)
        if len(squares) < 2:
            raise ValueError(f"line {number}: {word[:40]!r} needs at least two letters. Write each line as word: clue")
        if len(squares) > LONGEST:
            raise ValueError(f"line {number}: {word[:40]!r} has {len(squares)} letters, more than {LONGEST}. "
                             "Write each line as word: clue")
        if any(squares == other for _, other, _ in entries):
            raise ValueError(f"line {number}: {word!r} is in the puzzle twice")
        entries.append((word, squares, clue))
        if len(entries) > MOST_WORDS:
            raise ValueError(f"a puzzle can have {MOST_WORDS} words. Begin another one with a line such as # Part two")
    if entries:
        puzzles.append((title, entries))
    if not puzzles:
        raise ValueError("the list has no words. Write each line as word: clue")
    if len(puzzles) > MOST_PUZZLES:
        raise ValueError(f"the list has {len(puzzles)} puzzles, more than {MOST_PUZZLES}")
    return puzzles


# ---------------------------------------------------------------- finding places

class _Board:
    def __init__(self, wide, high):
        self.wide, self.high = wide, high
        self.letters, self.along, self.where = {}, {}, {}      # along: the directions of the words through a square
        self.placed, self.crossings = {}, 0
        self.box = None
        self.tried = 0

    def fits(self, squares, row, column, down):
        """How many words this one would cross there, or None where it cannot stand."""
        step = (1, 0) if down else (0, 1)
        side = (step[1], step[0])
        letters, end = self.letters, len(squares)
        if (row - step[0], column - step[1]) in letters or (row + step[0] * end, column + step[1] * end) in letters:
            return None
        crossed = 0
        for place, letter in enumerate(squares):
            at = (row + step[0] * place, column + step[1] * place)
            if at in letters:
                if letters[at] != letter or down in self.along[at]:
                    return None
                crossed += 1
            elif (at[0] + side[0], at[1] + side[1]) in letters or (at[0] - side[0], at[1] - side[1]) in letters:
                return None                             # words side by side would make new ones that mean nothing
        return crossed

    def grown(self, squares, row, column, down):
        """The outline of the board with this word, or None if it is too large."""
        last = (row + (len(squares) - 1) * down, column + (len(squares) - 1) * (not down))
        top, left, bottom, right = self.box or (row, column, *last)
        box = min(top, row), min(left, column), max(bottom, last[0]), max(right, last[1])
        return box if box[2] - box[0] < self.high and box[3] - box[1] < self.wide else None

    def put(self, number, squares, row, column, down):
        self.box = self.grown(squares, row, column, down)
        for place, letter in enumerate(squares):
            at = (row + place * down, column + place * (not down))
            if at in self.letters:
                self.crossings += 1
            else:
                self.letters[at] = letter
                self.where.setdefault(letter, []).append(at)
            self.along.setdefault(at, set()).add(down)
        self.placed[number] = (row, column, down)

    def best(self, squares, chance):
        """The place that crosses most words and lets the board grow least."""
        found, most, last = None, None, self.tried + TRIES_PER_WORD
        for place, letter in enumerate(squares):
            for row, column in self.where.get(letter, ()):
                if len(self.along[row, column]) == 2:
                    continue
                if self.tried >= last:
                    return found
                self.tried += 1
                down = not next(iter(self.along[row, column]))
                start = (row - place * down, column - place * (not down))
                crossed = self.fits(squares, *start, down)
                box = crossed and self.grown(squares, *start, down)
                if not box:
                    continue
                high, wide = box[2] - box[0] + 1, box[3] - box[1] + 1
                value = crossed * 12 - (high + wide) - abs(high - wide) * 0.3 + chance.random() * 3
                if most is None or value > most:
                    found, most = (*start, down), value
        return found


def _arrange(words, wide, high, seed, tries=600_000):
    """The best of many boards: first the most words, then the most crossings on the smallest square."""
    winner, most, tried = None, None, 0
    for attempt in range(max(30, min(1000, 12000 // len(words)))):
        chance = random.Random(f"{seed}/{attempt}")
        order = sorted(range(len(words)), key=lambda n: -len(words[n]) - chance.random() * (1 + attempt % 5))
        board = _Board(wide, high)
        first = next((n for n in order for down in (False, True) if board.grown(words[n], 0, 0, down)), None)
        if first is None:
            return board
        across = board.grown(words[first], 0, 0, False) and (attempt % 3 or not board.grown(words[first], 0, 0, True))
        board.put(first, words[first], 0, 0, not across)
        waiting = [n for n in order if n != first]
        while waiting:
            left = []
            for number in waiting:
                place = board.best(words[number], chance)
                if place:
                    board.put(number, words[number], *place)
                else:
                    left.append(number)
            if len(left) == len(waiting):
                break
            waiting = left
        rows, columns = board.box[2] - board.box[0] + 1, board.box[3] - board.box[1] + 1
        tried += board.tried
        value = (len(board.placed), board.crossings * 3 - 1.5 * (rows + columns) - abs(rows - columns) * 0.5)
        if most is None or value > most:
            winner, most = board, value
        if tried > tries:
            break
    return winner


def _numbered(board):
    """The number of each first square in reading order, and [(number, word)] across and down."""
    top, left = board.box[:2]
    starts = sorted({(row - top, column - left) for row, column, _ in board.placed.values()})
    numbers = {start: count for count, start in enumerate(starts, 1)}
    lists = ([], [])
    for word, (row, column, down) in board.placed.items():
        lists[down].append((numbers[row - top, column - left], word))
    return numbers, [sorted(entries) for entries in lists]


# ---------------------------------------------------------------- drawing

def _quoted(text):
    """Any words as a string that the typesetter prints as they are."""
    text = "".join(char if char.isprintable() or char in "\u200c\u200d" else " " for char in str(text))
    text = re.sub(r"(\S{25})(?=\S{5})", "\\1\u200b", text)            # a web address may go on in the next line
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _clue(clue, length):
    """The clue and its number of letters. Each keeps its place also when one of them runs from right to left."""
    return '"' + "\u2068" + _quoted(clue)[1:-1] + "\u2069" + (" " + length if length else "") + '"'


def _grid(board, numbers, cell, right, shown):
    """The squares as a block. `shown` says which places have their letter."""
    top, left, bottom, end = board.box
    rows, columns = bottom - top + 1, end - left + 1
    small = min(0.42 * cell, max(0.27 * cell, 1.9))              # millimetres; smaller numbers are hard to read
    parts = [f"#block(width: {columns * cell:.3f}mm, height: {rows * cell:.3f}mm, breakable: false)["]
    for (row, column), letter in sorted(board.letters.items()):
        row, column = row - top, column - left
        x = (columns - 1 - column if right else column) * cell
        inside = ""
        if (row, column) in numbers:
            inside += (f"#place(top + {'right' if right else 'left'}, dx: {-0.05 * cell if right else 0.05 * cell:.3f}mm, dy: {0.06 * cell:.3f}mm, "
                       f"text(size: {small:.3f}mm, {_quoted(numbers[row, column])}))")
        if shown((row + top, column + left)):
            inside += (f"#place(center + horizon, dy: {0.08 * cell:.3f}mm, "
                       f"text(size: {0.56 * cell:.3f}mm, top-edge: \"cap-height\", bottom-edge: \"baseline\", {_quoted(letter)}))")
        parts.append(f"#place(top + left, dx: {x:.3f}mm, dy: {row * cell:.3f}mm, "
                     f"box(width: {cell:.3f}mm, height: {cell:.3f}mm, stroke: 0.6pt + black, fill: white)[{inside}])")
    return "".join(parts) + "]"


def _length(word, plain, language):
    """(5), or (3, 5) for a name of two words."""
    parts = [len(_squares(part, plain, language)) for part in re.split(r"[\s\-‐‑–—]+", word)]
    return "(" + ", ".join(str(part) for part in parts if part) + ")"


def write(text, s, out_dir, undated, guess_language):
    plain = not bool(s.get("accents", True))
    chosen = str(s.get("language", "auto"))
    if chosen == "auto" and re.search("[ığİ]", text):               # only Turkish has these; it writes i as İ
        chosen = "tr"
    puzzles = _read(text, str(s.get("title", "")).strip(), plain, chosen)
    paper = PAPERS[str(s.get("paper", "a4"))]
    margin = 0.075 * paper[0]
    space = paper[0] - 2 * margin, paper[1] - 2 * margin
    hints, seed = str(s.get("hints", "none")), int(s.get("arrangement", 1))
    limit = int(s.get("size", 0))
    wide, high = limit or min(LONGEST + 2, int(space[0] / 5.5)), limit or min(LONGEST + 2, int(GRID_SHARE * space[1] / 5.5))
    sheets, answers, warnings, props = [], [], [], {"puzzles": len(puzzles), "words": 0}
    for title, entries in puzzles:
        words = [squares for _, squares, _ in entries]
        language = guess_language(" ".join(word for word, _, _ in entries)) or "en"
        right = language in ("ar", "fa", "he", "ur")
        # The words can be in another language than the clues, as in a puzzle for learners.
        spoken = chosen if chosen != "auto" else guess_language(" ".join(clue for _, _, clue in entries) or entries[0][0]) or "en"
        across, down, solution, bank = HEADINGS[spoken]
        board = _arrange(words, wide, high, f"{seed}/{title}", max(20_000, 600_000 // len(puzzles)))
        if len(board.placed) < min(2, len(words)):
            raise ValueError(f"no two words {'of ' + title + ' ' if title else ''}could be crossed. They need letters in common, and room: "
                             f"the puzzle can have {wide} by {high} squares")
        lost = [entries[number][0] for number in range(len(words)) if number not in board.placed]
        if lost:
            warnings.append(f"{title + ': ' if title else ''}no place was found for {', '.join(lost)}. Try another arrangement, a larger size, or more words")
        numbers, lists = _numbered(board)
        rows, columns = board.box[2] - board.box[0] + 1, board.box[3] - board.box[1] + 1
        cell = min(10, space[0] / columns, GRID_SHARE * space[1] / rows)
        begins = {(row, column) for row, column, _ in board.placed.values()}
        show = (lambda at, begins=begins: at in begins) if hints == "first-letters" else (lambda at: False)
        heading = f"#align(center, text(size: 1.7em, weight: \"bold\", {_quoted(title)}))\n#v(0.6em)\n" if title else ""
        clues, any_clue = [], any(clue for _, _, clue in entries)
        bare = [word for number, (word, _, clue) in enumerate(entries) if not clue and number in board.placed]
        if bare and any_clue:
            warnings.append(f"{title + ': ' if title else ''}there is no clue for {', '.join(bare)}. Write each line as word: clue")
        for name, found in zip((across, down), lists):
            if not found or not any_clue:
                continue
            lines = []
            for number, word in found:
                length = _length(entries[word][0], plain, chosen) if bool(s.get("lengths", True)) else ""
                lines.append(f"grid.cell(align: end, text(weight: \"bold\", {_quoted(number)})), {_clue(entries[word][2], length)}")
            clues.append(f"[#text(size: 1.15em, weight: \"bold\", {_quoted(name)})\n#v(0.1em)\n"
                         f"#grid(columns: (1.6em, 1fr), column-gutter: 0.6em, row-gutter: 0.65em, {', '.join(lines)})]")
        words_shown = ""
        if hints == "word-list" or not any_clue:         # without clues, it is a puzzle of fitting the words in
            names = sorted((entries[number][0] for number in board.placed), key=str.casefold)
            words_shown = f"#v(0.8em)\n#text(weight: \"bold\", {_quoted(bank + ':')}) #{_quoted(', '.join(names) if spoken not in ('ar', 'fa', 'ur') else '، '.join(names))}\n"
        setting = f"#set text(lang: \"{spoken}\")\n"
        sheets.append(f"{setting}{heading}#align(center)[{_grid(board, numbers, cell, right, show)}]\n{words_shown}"
                      + (f"#v(1em)\n#grid(columns: ({'1fr, ' * len(clues)}), column-gutter: 8mm, {', '.join(clues)})\n" if clues else ""))
        half = (space[0] - 8) / 2 if len(puzzles) > 1 else space[0]
        small = min(8 if len(puzzles) == 1 else 6, half / columns, 0.42 * space[1] / rows)
        answers.append((spoken, f"block(breakable: false, width: 100%)[{setting}#align(center)[#text(weight: \"bold\", {_quoted(title or solution)})\n#v(0.3em)\n"
                                f"{_grid(board, numbers if small > 5 else {}, small, right, lambda at: True)}]]"))
        props["words"] += len(board.placed)
    if bool(s.get("answers", True)):
        solution = HEADINGS[answers[0][0]][2]
        head = f"#align(center, text(size: 1.7em, weight: \"bold\", {_quoted(solution)}))\n#v(0.6em)\n" if any(title for title, _ in puzzles) else ""
        columns = "(1fr, 1fr)" if len(puzzles) > 1 else "(1fr, )"
        sheets.append(f"#set text(lang: \"{answers[0][0]}\")\n{head}#grid(columns: {columns}, column-gutter: 8mm, row-gutter: 8mm, "
                      f"{', '.join(block for _, block in answers)})\n")
    source = (f"{undated}#set page(width: {paper[0]:g}mm, height: {paper[1]:g}mm, margin: {margin:.2f}mm)\n"
              f"#set text(size: {10.5 if paper[0] > 180 else 9}pt, fallback: true)\n#set par(leading: 0.5em)\n#set block(spacing: 0.8em)\n"
              + "\n#pagebreak()\n".join(f"#[\n{sheet}]" for sheet in sheets) + "\n")
    out = os.path.join(out_dir, "crossword.pdf")
    with tempfile.TemporaryDirectory(dir=out_dir) as folder:
        path = os.path.join(folder, "crossword.typ")
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(source)
        made = typst.compile(path)
    with open(out, "wb") as f:
        f.write(made)
    props["bytes"] = len(made)
    if warnings:
        props["warnings"] = warnings
    return {"document": {"path": out, "format": "pdf", "props": props}}
