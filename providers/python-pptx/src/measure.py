"""How much room words need, before a program lays them out. The widths are those of Arial."""
import math
import re
import unicodedata

WIDTHS = [278, 278, 355, 556, 556, 889, 667, 191, 333, 333, 389, 584, 278, 333, 278, 278] + [556] * 10 + [
    278, 278, 584, 584, 584, 556, 1015, 667, 667, 722, 722, 667, 611, 778, 722, 278, 500, 667, 556, 833, 722, 778, 667, 778, 722, 667, 611, 722, 667, 944,
    667, 667, 611, 278, 278, 278, 469, 556, 333, 556, 556, 500, 556, 556, 278, 556, 556, 222, 222, 500, 222, 833, 556, 556, 556, 556, 333, 500, 278, 556,
    500, 722, 500, 500, 500, 334, 260, 334, 584]


def _letter(letter):
    if " " <= letter <= "~":
        return WIDTHS[ord(letter) - 32]
    if unicodedata.combining(letter) or unicodedata.category(letter) in ("Cf", "Mn"):
        return 0
    if unicodedata.east_asian_width(letter) in "WF":
        return 1000
    base = unicodedata.normalize("NFD", letter)[0]
    return WIDTHS[ord(base) - 32] if " " <= base <= "~" else 620


def width(text, size, bold=False, code=False):
    """In inches, a little generous, since another font may take the place of the wished one."""
    if code:
        return sum(1000 if unicodedata.east_asian_width(letter) in "WF" else 602 for letter in text) * size / 72000
    return sum(map(_letter, text)) * size / 72000 * (1.09 if bold else 1.02)


def lines(runs, room, size, bold=False):
    """How many lines the runs take in this width."""
    count, used = 1, 0.0
    for run in runs:
        # A line can end after a space and next to every Chinese or Japanese letter.
        for part in re.findall(r"\v|[^\S\v]+|[\u3000-\u9fff\uac00-\ud7af\uf900-\ufaff\uff00-\uffef]|[^\s\u3000-\u9fff\uac00-\ud7af\uf900-\ufaff\uff00-\uffef]+", run.text):
            if part == "\v":
                count, used = count + 1, 0.0
                continue
            wide = width(part, size, bold or run.bold, run.code)
            if used + wide <= room or part.isspace():
                used += wide
            elif wide <= room:
                count, used = count + 1, wide
            else:                                       # a word longer than the line is broken
                rows = math.ceil((wide + used) / room)
                count, used = count + rows - 1, room
    return count


def right_to_left(text):
    return next((kind != "L" for kind in map(unicodedata.bidirectional, text) if kind in ("L", "R", "AL")), False)


def line_height(text):
    """As a share of the size. Arabic and Urdu letters reach further up and down."""
    return 1.5 if any(unicodedata.bidirectional(letter) == "AL" for letter in text) else 1.2
