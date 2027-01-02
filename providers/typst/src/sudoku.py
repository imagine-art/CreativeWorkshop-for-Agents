"""Make Sudoku puzzles that have exactly one solution, and lay them out to print with the answers.

A puzzle starts as a full grid. Its digits are taken away in pairs, for as long as it can still be solved in one way.
Chance comes from the seed and nothing is measured against a clock, so one seed gives the same puzzles on every computer.

A grid is a list of 81 digits, row by row, with 0 for an empty square. Candidates are bits: 1 << 0 is the digit 1.
"""
import os
import random
import tempfile
from itertools import combinations

import typst

from crossword import HEADINGS, PAPERS, _quoted

LEVELS = ("easy", "medium", "hard", "expert")
FEWEST = {"easy": 36, "medium": 28, "hard": 17, "expert": 17}      # digits that stay; 17 is the least any puzzle can have
LONGEST_HEADING, LONGEST_NOTE, NOTE_LINES = 60, 240, 4              # what fits above a puzzle on the smallest paper
ALL = 0b111111111

ROWS = [[row * 9 + column for column in range(9)] for row in range(9)]
COLUMNS = [[row * 9 + column for row in range(9)] for column in range(9)]
BOXES = [[(box // 3 * 3 + place // 3) * 9 + box % 3 * 3 + place % 3 for place in range(9)] for box in range(9)]
UNITS = ROWS + COLUMNS + BOXES
PEERS = [sorted({other for unit in UNITS if cell in unit for other in unit} - {cell}) for cell in range(81)]
# A box and a line that share three squares: those three, the rest of the box and the rest of the line.
CROSSINGS = [([cell for cell in box if cell in line], [cell for cell in box if cell not in line], [cell for cell in line if cell not in box])
             for box in BOXES for line in ROWS + COLUMNS if set(box) & set(line)]


# ---------------------------------------------------------------- solving

def _candidates(grid):
    """What each empty square can still hold, and 0 for a filled one."""
    return [0 if digit else ALL & ~sum({1 << grid[peer] - 1 for peer in PEERS[cell] if grid[peer]})
            for cell, digit in enumerate(grid)]


def _put(grid, left, cell, bit):
    grid[cell], left[cell] = bit.bit_length(), 0
    for peer in PEERS[cell]:
        left[peer] &= ~bit


def _solutions(grid, most=2, chance=None):
    """Up to `most` full grids that fit, by trying the square with the fewest digits first."""
    found = []

    def search(grid, left):
        empty = [cell for cell in range(81) if not grid[cell]]
        if not empty:
            found.append(grid)
            return
        cell = min(empty, key=lambda cell: left[cell].bit_count())
        bits = [1 << n for n in range(9) if left[cell] >> n & 1]
        if chance:
            chance.shuffle(bits)
        for bit in bits:
            if len(found) < most:
                grid_, left_ = grid[:], left[:]
                _put(grid_, left_, cell, bit)
                search(grid_, left_)

    search(list(grid), _candidates(grid))
    return found


def _only_place(grid, left):
    """A digit that fits in one square of a row, column or box."""
    for unit in UNITS:
        once = twice = 0
        for cell in unit:
            twice |= once & left[cell]
            once |= left[cell]
        once &= ~twice
        if once:
            cell = next(cell for cell in unit if left[cell] & once)
            _put(grid, left, cell, left[cell] & once & -(left[cell] & once))
            return True
    return False


def _only_digit(grid, left):
    """A square that only one digit fits in."""
    for cell in range(81):
        if left[cell] and not left[cell] & left[cell] - 1:
            _put(grid, left, cell, left[cell])
            return True
    return False


def _strike(left, cells, bits):
    """Take digits out of squares, and say whether that changed anything."""
    changed = False
    for cell in cells:
        if left[cell] & bits:
            left[cell] &= ~bits
            changed = True
    return changed


def _shared_lines(_grid, left):
    """A digit that a box can only hold on one line cannot stand elsewhere on that line, and the other way round."""
    for shared, box, line in CROSSINGS:
        here = left[shared[0]] | left[shared[1]] | left[shared[2]]
        if here:
            in_box = in_line = 0
            for cell in box:
                in_box |= left[cell]
            for cell in line:
                in_line |= left[cell]
            if _strike(left, line, here & ~in_box) or _strike(left, box, here & ~in_line):
                return True
    return False


def _groups(_grid, left):
    """Two squares that hold the same two digits, or three that share three, keep them from the rest of the unit."""
    for size in (2, 3):
        for unit in UNITS:
            empty = [cell for cell in unit if left[cell]]
            if len(empty) <= size:
                continue
            for cells in combinations([cell for cell in empty if left[cell].bit_count() <= size], size):
                bits = 0
                for cell in cells:
                    bits |= left[cell]
                if bits.bit_count() == size and _strike(left, [cell for cell in empty if cell not in cells], bits):
                    return True
            if size == 2:                   # the same seen from the digits: two that fit only in the same two squares
                places = {}
                for digit in range(9):
                    cells = tuple(cell for cell in empty if left[cell] >> digit & 1)
                    if len(cells) == 2:
                        places[cells] = places.get(cells, 0) | 1 << digit
                for cells, bits in places.items():
                    if bits.bit_count() == 2 and _strike(left, cells, ALL & ~bits):
                        return True
    return False


# The ways of thinking that solve each level. What they cannot solve is for experts.
WAYS = {"easy": (_only_place,), "medium": (_only_place, _only_digit), "hard": (_only_place, _only_digit, _shared_lines, _groups)}


def _solved_by(grid, level):
    """Whether the ways of a level are enough. Each step is forced, so a puzzle solved like this has one solution."""
    grid, left = list(grid), _candidates(grid)
    while any(way(grid, left) for way in WAYS[level]):
        pass
    return all(grid)


# ---------------------------------------------------------------- making

def _make(level, chance):
    """(puzzle, answer). The puzzle needs a way of thinking that the level before does not know."""
    before = LEVELS[LEVELS.index(level) - 1] if level != "easy" else None
    while True:
        answer = _solutions([0] * 81, 1, chance)[0]
        puzzle = answer[:]
        cells = list(range(41))
        chance.shuffle(cells)
        for cell in cells:
            pair = {cell, 80 - cell}                    # opposite squares go together, as in printed puzzles
            if sum(map(bool, puzzle)) - len(pair) < FEWEST[level]:
                continue
            smaller = [0 if at in pair else digit for at, digit in enumerate(puzzle)]
            if level == "expert":
                possible = _solved_by(smaller, "medium") or len(_solutions(smaller)) == 1
            else:
                possible = _solved_by(smaller, level)
            if possible:
                puzzle = smaller
        if before is None or not _solved_by(puzzle, before):
            return puzzle, answer


# ---------------------------------------------------------------- drawing

def _grid(puzzle, cell, answer=None):
    """The squares as a block. With an answer, the digits to be found are lighter than the printed ones."""
    side = 9 * cell
    parts = [f"#block(width: {side:.3f}mm, height: {side:.3f}mm, breakable: false)["]
    for at, digit in enumerate(answer or puzzle):
        if digit:
            look = "fill: luma(35%)" if not puzzle[at] else 'weight: "bold"'
            parts.append(f"#place(top + left, dx: {at % 9 * cell:.3f}mm, dy: {at // 9 * cell:.3f}mm, "
                         f"box(width: {cell:.3f}mm, height: {cell:.3f}mm, align(center + horizon, text(size: {0.7 * cell:.3f}mm, "
                         f'number-type: "lining", top-edge: "cap-height", bottom-edge: "baseline", {look}, "{digit}"))))')
    for thick in (False, True):                                 # thick lines lie over the thin ones
        stroke = f'(paint: black, thickness: {0.05 * cell:.3f}mm, cap: "square")' if thick else f"{0.015 * cell:.3f}mm + luma(40%)"
        for line in range(10):
            if (line % 3 == 0) == thick:
                parts.append(f"#place(top + left, dy: {line * cell:.3f}mm, line(length: {side:.3f}mm, stroke: {stroke}))"
                             f"#place(top + left, dx: {line * cell:.3f}mm, line(length: {side:.3f}mm, angle: 90deg, stroke: {stroke}))")
    return "".join(parts) + "]"


def _words(text):
    """The heading and the lines of the note."""
    lines = [line.strip().strip("\ufeff\u200e\u200f") for line in text.splitlines()]
    lines = [line for line in lines if line]
    heading, note = lines[0] if lines else "", lines[1:]
    if len(heading) > LONGEST_HEADING:
        raise ValueError(f"the first line is the heading, and it has {len(heading)} letters, more than {LONGEST_HEADING}. Write a shorter one")
    if len(note) > NOTE_LINES or sum(map(len, note)) > LONGEST_NOTE:
        raise ValueError(f"the lines after the heading stand above every puzzle. Write {NOTE_LINES} lines at most, and {LONGEST_NOTE} letters in all")
    return heading, note


def write(text, s, out_dir, undated, guess_language):
    heading, note = _words(text)
    level, count, seed = str(s.get("difficulty", "medium")), int(s.get("puzzles", 6)), int(s.get("seed", 1))
    paper = PAPERS[str(s.get("paper", "a4"))]
    margin = 0.075 * paper[0]
    space = paper[0] - 2 * margin, paper[1] - 2 * margin
    # Each puzzle has its own chance, so a longer book begins with the puzzles of a shorter one.
    made = [_make(level, random.Random(f"{seed}/{level}/{number}")) for number in range(1, count + 1)]

    language = guess_language(" ".join([heading, *note])) or "en"
    cell = min(18, space[0] / 9, 0.66 * space[1] / 9)
    dots = "".join(f"#box(circle(radius: 0.32em, stroke: 0.6pt, fill: {'black' if n <= LEVELS.index(level) else 'white'}))#h(0.25em)"
                   for n in range(len(LEVELS)))
    top = f"#align(center, text(size: 1.7em, weight: \"bold\", {_quoted(heading)}))\n" if heading else ""
    top += "".join(f"#align(center, {_quoted(line)})\n" for line in note)
    sheets = [f"{top}#v(1fr)\n#align(center, block(width: {9 * cell:.3f}mm)[#text(dir: ltr)[#text(size: 1.4em, weight: \"bold\", \"{number}\")#h(1fr){dots}]\n"
              f"#v(0.3em)\n{_grid(puzzle, cell)}])\n#v(2fr)\n" for number, (puzzle, _) in enumerate(made, 1)]

    wide = 2 if paper[0] < 180 or count <= 4 else 3
    gap = 8 if paper[0] > 180 else 5
    small = min(9, (space[0] - gap * (wide - 1)) / wide / 9, (space[1] - 30 - 2 * gap) / 3 / 9)          # three rows, their numbers and the heading
    answers = [f"block(breakable: false)[#align(center)[#text(weight: \"bold\", \"{number}\")\n#v(0.1em)\n{_grid(puzzle, small, answer)}]]"
               for number, (puzzle, answer) in enumerate(made, 1)]
    sheets.append(f"#align(center, text(size: 1.7em, weight: \"bold\", {_quoted(HEADINGS[language][2])}))\n#v(0.6em)\n"
                  f"#set text(dir: ltr)\n#grid(columns: ({'1fr, ' * wide}), align: center, column-gutter: {gap}mm, row-gutter: {gap}mm, {', '.join(answers)})\n")

    source = (f"{undated}#set page(width: {paper[0]:g}mm, height: {paper[1]:g}mm, margin: {margin:.2f}mm)\n"
              f"#set text(size: {10.5 if paper[0] > 180 else 9}pt, lang: \"{language}\", fallback: true)\n#set par(leading: 0.5em)\n#set block(spacing: 0.8em)\n"
              + "\n#pagebreak()\n".join(f"#[\n{sheet}]" for sheet in sheets) + "\n")
    out = os.path.join(out_dir, "sudoku.pdf")
    with tempfile.TemporaryDirectory(dir=out_dir) as folder:
        path = os.path.join(folder, "sudoku.typ")
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(source)
        document = typst.compile(path)
    with open(out, "wb") as f:
        f.write(document)
    return {"document": {"path": out, "format": "pdf", "props": {
        "puzzles": count, "difficulty": level, "seed": seed, "bytes": len(document)}}}
