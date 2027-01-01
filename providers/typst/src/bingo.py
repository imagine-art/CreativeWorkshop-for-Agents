"""Bingo cards from a list of words, a sheet for the caller, and slips to draw from a bag.

The caller's sheet gives an order in which one card alone completes the first line, so a game has one winner.
"""
import math
import os
import random
import re
import tempfile
import unicodedata

import typst

PAPERS = {"a4": (210, 297), "a5": (148, 210), "letter": (215.9, 279.4)}
SHEETS = {1: (1, 1), 2: (1, 2), 4: (2, 2)}          # cards on a page: across and down
MARGIN, GAP = 12, 10            # millimetres
MOST_WORDS, LONGEST = 300, 60
SAYS = {                        # the head of the caller's sheet, who wins, and who wins together
    "en": ("Call the words in this order", "Card {card} wins first, after {count} words", "Cards {card} win together, after {count} words"),
    "ar": ("الكلمات بترتيب النداء", "البطاقة الفائزة أولاً: {card} (عدد الكلمات: {count})", "البطاقات الفائزة معاً: {card} (عدد الكلمات: {count})"),
    "de": ("In dieser Reihenfolge ausrufen", "Karte {card} gewinnt zuerst, nach {count} Begriffen",
           "Die Karten {card} gewinnen gleichzeitig, nach {count} Begriffen"),
    "es": ("Palabras en el orden de llamada", "El cartón {card} gana primero, tras {count} palabras",
           "Los cartones {card} ganan a la vez, tras {count} palabras"),
    "fr": ("Mots à annoncer dans cet ordre", "La carte {card} gagne la première, après {count} mots",
           "Les cartes {card} gagnent en même temps, après {count} mots"),
    "ur": ("الفاظ اس ترتیب سے پکاریں", "کارڈ {card} سب سے پہلے جیتتا ہے، {count} الفاظ کے بعد", "کارڈ {card} ایک ساتھ جیتتے ہیں، {count} الفاظ کے بعد"),
}
# The largest letters with which the words stay inside the square, found by trying.
FIT = """#let fit(whole, parts, width, height, largest) = context {
  let size = largest
  while size > 3.5pt and (measure(box(width: width, text(size: size, whole))).height > height
      or parts.any(part => measure(text(size: size, part)).width > width)) { size = size * 0.92 }
  box(width: width, align(center, text(size: size, whole)))
}
"""


def _clean(line):
    """A line without what lists and spreadsheets put around the words."""
    line = re.sub(r"^(\d+[.)]|[-*•])\s+", "", line).rstrip(",; ")
    if re.fullmatch(r'"(?:[^"]|"")*"', line):
        line = line[1:-1].replace('""', '"').strip()
    return line


def read(text):
    """(title from a first `# ` line or None, words without blanks and repeats, what was left out)."""
    title, words, seen, repeated, passed = None, [], set(), 0, []
    for number, line in enumerate(text.splitlines(), 1):
        line = " ".join(line.strip("\ufeff\u200e\u200f \t").split())
        if re.match(r"#+\s", line):
            line = _clean(line.lstrip("# "))
            if words or title:
                passed.append(line)
            title = title or (None if words else line)
            continue
        line = _clean(line)
        if not line:
            continue
        _short(line, f"line {number}")
        same = unicodedata.normalize("NFKC", line).casefold()
        if same in seen:
            repeated += 1
            continue
        seen.add(same)
        words.append(line)
    if len(words) > MOST_WORDS:
        raise ValueError(f"the list has {len(words)} words, more than {MOST_WORDS}")
    notes = []
    if repeated:
        notes.append(f"{repeated} repeated {'line was' if repeated == 1 else 'lines were'} left out")
    if passed:
        notes.append(f"only a first line can be the title; left out: {', '.join(passed)}")
    return title, words, notes


def _short(text, name):
    if len(text) > LONGEST:
        raise ValueError(f"{name} has {len(text)} letters, too many for a square. Write one word or a short phrase, up to {LONGEST} letters")
    return text


def deal(words, cards, size, free, seed):
    """`cards` different cards: lists of word numbers from the first square to the last, None for the free one."""
    middle = size * size // 2 if free and size % 2 else None
    need = size * size - (middle is not None)
    if len(words) < need:
        raise ValueError(f"the list has {len(words)} different words, but a card of {size} by {size} needs {need}. Add words, or choose a smaller size")
    # With the same words on every card, only their places differ.
    many = math.comb(len(words), need) >= 2 * cards
    chance, made, seen = random.Random(f"cards {seed}"), [], set()
    while len(made) < cards:
        picked = chance.sample(range(len(words)), need)
        key = frozenset(picked) if many else tuple(picked)
        if key in seen:
            continue
        seen.add(key)
        if middle is not None:
            picked.insert(middle, None)
        made.append(picked)
    return made


def lines_of(size):
    rows = [[row * size + column for column in range(size)] for row in range(size)]
    return rows + [list(column) for column in zip(*rows)] + [[at * (size + 1) for at in range(size)], [(at + 1) * (size - 1) for at in range(size)]]


def first_line(card, turn, size):
    """After how many calls the card has its first full line. `turn` says when each word is called."""
    return min(max((turn[card[at]] for at in line if card[at] is not None), default=0) for line in lines_of(size))


def calling(count, cards, size, seed):
    """An order for all words with a single first winner where there is one, the cards that win first, and when."""
    chance, best = random.Random(f"calls {seed}"), None
    for _ in range(300):
        order = chance.sample(range(count), count)
        turn = {word: at for at, word in enumerate(order, 1)}
        done = [first_line(card, turn, size) for card in cards]
        winners = [number for number, when in enumerate(done, 1) if when == min(done)]
        if best is None or len(winners) < len(best[1]):
            best = order, winners, min(done)
        if len(winners) == 1:
            break
    return best


# ---------------------------------------------------------------- drawing

def _quoted(text):
    text = "".join(char if char.isprintable() or char in "\u200b\u200c\u200d" else " " for char in str(text))
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _fit(word, width, height, largest):
    """The words of a square. A break is allowed inside a very long word only."""
    word = re.sub(r"([^\s\u3040-\u9fff]{14})(?=[^\s\u3040-\u9fff]{4})", "\\1\u200b", word)
    # Chinese and Japanese may go on in the next line after any sign.
    signs = any("\u3040" <= char <= "\u9fff" for char in word)
    parts = [part for part in (word if signs else re.split("[ \u200b]", word)) if part.strip()]
    return (f"fit({_quoted(word)}, ({', '.join(map(_quoted, parts))},), {width:.2f}mm, {height:.2f}mm, {largest:.2f}mm)")


def _letters(title):
    """The letters of a title, with the marks that belong to them."""
    found = []
    for char in unicodedata.normalize("NFC", title):
        if found and unicodedata.category(char)[0] == "M":
            found[-1] += char
        else:
            found.append(char)
    return found


def _card(card, number, size, side, title, star, right):
    """One card as a block of `side` millimetres across."""
    square = side / size
    head, letters = "", _letters(title)
    # Joined letters, signs with marks, and letters that run against the card stay together in one line.
    loose = all(len(letter) == 1 and unicodedata.category(letter)[0] in "LNP" and unicodedata.bidirectional(letter) != "AL"
                and (unicodedata.bidirectional(letter) == "R") == right for letter in letters)
    if len(letters) == size and loose:                              # BINGO stands above its five columns
        cells = ", ".join(f"text(size: {square * 0.62:.2f}mm, weight: \"bold\", {_quoted(letter)})" for letter in letters)
        head = f"#grid(columns: ({f'{square:.3f}mm, ' * size}), rows: {square * 0.72:.2f}mm, align: center + horizon, {cells})\n"
    elif title:
        head = f"#box(width: {side:.2f}mm, height: {square * 0.72:.2f}mm, align(center + horizon, {_fit(title, side, square * 0.7, square * 0.5)}))\n"
    cells = ", ".join(f"text(size: {square * 0.5:.2f}mm, {_quoted(star)})" if word is None and len(star) == 1 else
                      f"w{word}" if word is not None else _fit(star, square * 0.88, square * 0.88, square * 0.3) for word in card)
    return (f"block(width: {side:.2f}mm, breakable: false)[#set par(leading: 0.35em, spacing: 0pt)\n#set block(spacing: 1.5mm)\n{head}"
            f"#table(columns: ({f'{square:.3f}mm, ' * size}), rows: {square:.3f}mm, inset: 0pt, align: center + horizon, stroke: 0.8pt, {cells})\n"
            f"#align(end, text(size: 8pt, {_quoted(number)}))]")


def write(text, s, out_dir, undated, guess_language):
    title, words, notes = read(text)
    title = _short(" ".join(str(s.get("title", "")).split()) or title or "BINGO", "the title")
    size, seed, per_page = int(s.get("size", 5)), int(s.get("seed", 1)), int(s.get("per_page", 2))
    star = _short(" ".join(str(s.get("free_text", "★")).split()) or "★", "the text of the free square")
    cards = deal(words, int(s.get("cards", 24)), size, bool(s.get("free", True)), seed)
    order, winners, when = calling(len(words), cards, size, seed)
    language = guess_language(" ".join(words)) or "en"
    said = str(s.get("language", "auto"))
    heading, wins, together = SAYS[said if said != "auto" else language if language in SAYS else "en"]

    paper = PAPERS[str(s.get("paper", "a4"))]
    across, down = SHEETS[per_page]
    if per_page == 2 and paper[1] > paper[0]:                       # two cards side by side on a page that lies down
        paper, across, down = paper[::-1], 2, 1
    wide, high = paper[0] - 2 * MARGIN, paper[1] - 2 * MARGIN
    # Above the squares there is a title, and below them the number of the card.
    side = min((wide - GAP * (across - 1)) / across, ((high - GAP * (down - 1)) / down - 8) * size / (size + 0.72))
    square = side / size
    source = [undated, FIT, f'#set page(width: {paper[0]:g}mm, height: {paper[1]:g}mm, margin: {MARGIN}mm)\n',
              f'#set text(lang: "{language}", hyphenate: false, fallback: true)\n']
    source += [f"#let w{number} = {_fit(word, square * 0.9, square * 0.84, square * 0.23)}\n" for number, word in enumerate(words)]
    drawn = [_card(card, number, size, side, title, star, language in ("ar", "fa", "he", "ur")) for number, card in enumerate(cards, 1)]
    pages = [f"#align(center + horizon, grid(columns: {across}, column-gutter: {GAP}mm, row-gutter: {GAP}mm, {', '.join(drawn[at:at + per_page])}))\n"
             for at in range(0, len(drawn), per_page)]
    upright = f"#set page(width: {min(paper):g}mm, height: {max(paper):g}mm, margin: 15mm)\n"
    if bool(s.get("caller", True)):
        rows = ", ".join(f"[#box(width: 3.4mm, height: 3.4mm, stroke: 0.6pt) #h(1mm) *{turn}* #h(1mm) #{_quoted(words[word])}]"
                         for turn, word in enumerate(order, 1))
        told = (wins if len(winners) == 1 else together).format(card=", ".join(map(str, winners)), count=when)
        pages.append(f"{upright}#set text(size: 12pt)\n#align(center)[#text(size: 1.5em, weight: \"bold\", {_quoted(title)})\n\n#text(weight: \"bold\", {_quoted(heading)})\n\n"
                     f"#{_quoted(told)}]\n#v(4mm)\n#columns(2, for row in ({rows},) {{ block(below: 2.6mm, breakable: false, par(hanging-indent: 9mm, row)) }})\n")
    if bool(s.get("slips", False)):
        slip = (min(paper) - 30) / 4
        cells = ", ".join(_fit(word, slip * 0.88, slip * 0.4, slip * 0.2) for word in words)
        pages.append(f"{upright}#table(columns: ({f'{slip:.3f}mm, ' * 4}), rows: {slip / 2:.3f}mm, inset: 0pt, align: center + horizon, "
                     f"stroke: (paint: gray, dash: \"dashed\", thickness: 0.5pt), {cells})\n")
    source.append("#pagebreak(weak: true)\n".join(pages))
    out = os.path.join(out_dir, "bingo.pdf")
    with tempfile.TemporaryDirectory(dir=out_dir) as folder:
        path = os.path.join(folder, "bingo.typ")
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write("".join(source))
        made = typst.compile(path)
    with open(out, "wb") as f:
        f.write(made)
    props = {"cards": len(cards), "words": len(words), "first_winner": winners[0] if len(winners) == 1 else None, "calls_to_win": when, "bytes": len(made)}
    if len(winners) > 1:
        notes.append(f"{len(winners)} cards have the first full line together. Make fewer cards, or add words")
    if notes:
        props["warnings"] = notes
    return {"document": {"path": out, "format": "pdf", "props": props}}
