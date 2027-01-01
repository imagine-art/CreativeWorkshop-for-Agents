"""Read amounts the way people write them: 1,234.5 or 1.234,5, currency signs, percent signs and gaps."""
import math
import re

from stop import Stop

SIGNS = "$€£¥₹₩₽₺₨"
EMPTY = {"", "-", "–", "—", "n/a", "na", "nan", "null", "none", "#n/a"}
NUMBER = re.compile(rf"^(?P<open>\()?(?P<minus>[-+−])?\s*(?P<before>[{SIGNS}])?\s*(?P<minus2>[-−])?(?P<digits>\d[\d.,'\s\u00a0\u202f]*|[.,]\d+)"
                    rf"(?P<power>[eE][-+]?\d+)?\s*(?P<after>[%{SIGNS}])?(?P<close>\))?$")


def _digits(digits, comma):
    """The digits with a dot for the decimals, or None when they cannot be meant with this decimal mark: 1.20 is not a hundred and twenty."""
    mark, group = (",", r"\.") if comma else (r"\.", ",")
    space = r"'\s\u00a0\u202f"
    if not re.fullmatch(rf"(\d+|[1-9]\d{{0,2}}([{group}{space}]\d{{2,3}})*[{group}{space}]\d{{3}})?({mark}\d*)?", digits.strip()):
        return None
    return re.sub(rf"[{group}{space}]", "", digits).replace(",", ".")


def _marked(cells):
    """(a number that can only have a decimal point, one that can only have a decimal comma), None for what there is not."""
    found = [None, None]
    for cell in cells:
        match = NUMBER.match(cell)
        if match:
            ways = [_digits(match["digits"], comma) is not None for comma in (False, True)]
            if ways[0] != ways[1]:
                found[ways[1]] = found[ways[1]] or cell
    return found


def decimal_comma(cells, others, separator, name=""):
    """(whether 1,5 means one and a half in this column, a number that could be read both ways or None).

    The column itself decides. If its numbers could be both, such as 1,234, the rest of the table does, and then the
    separator: a semicolon is usual where the comma is taken for decimals.
    """
    dot, comma = _marked(cells)
    if dot and comma:
        raise Stop("table.mixed-numbers", f"the column {name!r} has {dot!r} with a decimal point and {comma!r} with a decimal comma",
                   "write all numbers of the column in the same way")
    if dot or comma:
        return bool(comma), None
    dot, comma = _marked(others)
    if bool(dot) != bool(comma):
        return bool(comma), None
    unsure = next((cell for cell in cells if re.search(r"\d[.,]\d", cell) and NUMBER.match(cell)), None)
    return separator == ";", unsure if separator == ";" else None


def number(cell, comma=False):
    """The number in a cell, None for an empty one, or ValueError."""
    if cell.lower() in EMPTY:
        return None
    match = NUMBER.match(cell)
    if not match or bool(match["open"]) != bool(match["close"]):
        raise ValueError(cell)
    digits = _digits(match["digits"], comma)
    if digits is None:
        raise ValueError(cell)
    value = float(digits + (match["power"] or ""))
    if not math.isfinite(value):
        raise ValueError(cell)
    return -value if match["open"] or match["minus"] in ("-", "−") or match["minus2"] else value
