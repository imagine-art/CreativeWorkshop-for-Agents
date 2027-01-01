"""Read who gives how much to whom, from a table or from lines such as Salary -> Rent: 900."""
import csv
import io
import re

from amounts import EMPTY, NUMBER, decimal_comma, number
from stop import Stop

HELP = "write lines such as Salary -> Rent: 900, or a CSV with the columns from, to and amount"
ARROW = re.compile(r"^(.+?)\s*(?:->|→|=>)\s*(.+)$")
BRACKET = re.compile(r"^(.+?)\s*\[([^\[\]]*)\]\s*(.+)$")
COLOUR = re.compile(r"^:\s*(.+?)\s+(#[0-9a-fA-F]{6}|#[0-9a-fA-F]{3})\b")
NAMES = {"from": 0, "source": 0, "to": 1, "target": 1, "destination": 1, "amount": 2, "value": 2, "weight": 2}
MOST = 300


def _text(path):
    with open(path, "rb") as f:
        raw = f.read(8 << 20)
    if raw[:4] == b"PK\x03\x04":
        raise Stop("flows.not-text", "this is an office file and not text", "save the sheet as CSV first")
    try:
        return raw.decode("utf-16" if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig")
    except UnicodeDecodeError as exc:
        raise Stop("flows.encoding", "the file is not UTF-8 text", "save it as UTF-8") from exc


def _lines(text):
    """([(line, from, to, amount)], {name: colour}) or None when this is a table."""
    rows, colours, arrows = [], {}, False
    lines = [(n, line.strip()) for n, line in enumerate(text.splitlines(), 1) if line.strip() and not line.strip().startswith(("#", "//", "'"))]
    for number_, line in lines:
        colour, bracket, arrow = COLOUR.match(line), BRACKET.match(line), ARROW.match(line)
        if colour:
            colours[" ".join(colour[1].split())] = colour[2]
        elif arrow:
            arrows = True
            to, mark, amount = arrow[2].rpartition(":")
            if not mark:
                raise Stop("flows.line", f"line {number_} has no amount: {line[:60]!r}", "put a colon and the amount at the end, such as Salary -> Rent: 900")
            rows.append((number_, arrow[1], to, amount))
        elif bracket:
            arrows = True
            rows.append((number_, bracket[1], bracket[3], bracket[2]))
        else:
            rows.append((number_, None, line, None))
    if not arrows:
        return None
    for number_, start, line, _ in rows:
        if start is None:
            raise Stop("flows.line", f"line {number_} is not a flow: {line[:60]!r}", HELP)
    return rows, colours


def _table(text):
    best = None
    for separator in ",;\t|":
        reader = csv.reader(io.StringIO(text), delimiter=separator)
        rows = [(reader.line_num, [cell.strip() for cell in row]) for row in reader]
        rows = [(n, row) for n, row in rows if any(row)]
        fits = sum(len(row) >= 3 for _, row in rows)
        if fits and (best is None or fits > best[0]):
            best = fits, rows, separator
    if best is None:
        raise Stop("flows.none", "there are no flows in this file", HELP)
    _, rows, separator = best
    head = [NAMES.get(cell.casefold()) for cell in rows[0][1]]
    if sorted(n for n in head if n is not None) == [0, 1, 2]:
        order = [head.index(n) for n in range(3)]
        rows = rows[1:]
    else:
        order = [0, 1, 2]
        if len(rows[0][1]) >= 3 and not re.search(r"\d", rows[0][1][2]):
            rows = rows[1:]                                 # headings in other words
    out = []
    for n, row in rows:
        if len(row) <= max(order):
            raise Stop("flows.line", f"line {n} has {len(row)} cells, and a flow needs three", HELP)
        out.append((n, *(row[at] for at in order)))
    return out, separator


class Flows:
    """names: every place in the order of the file. links: [(from, to, amount)] with numbers of names."""

    def __init__(self, path):
        text = _text(path)
        found = _lines(text)
        self.colours = found[1] if found else {}
        rows, separator = (found[0], ",") if found else _table(text)
        if not rows:
            raise Stop("flows.none", "there are no flows in this file", HELP)
        cells = [amount.strip() for *_, amount in rows]
        comma, unsure = decimal_comma(cells, [], separator, "amount")
        self.names, self.zero, self.joined, sums = [], [], [], {}
        self.unsure = {unsure: number(unsure, comma)} if unsure else {}
        self.places, units = 0, set()
        for (n, start, end, _), cell in zip(rows, cells):
            start, end = (" ".join(name.split()) for name in (start, end))
            if not start or not end:
                raise Stop("flows.name", f"line {n}: a name is missing", HELP)
            if cell.casefold() in EMPTY:
                raise Stop("flows.amount", f"line {n}: the flow from {start!r} to {end!r} has no amount", "write a number, or 0 to leave it out")
            try:
                amount = number(cell, comma)
            except ValueError as exc:
                raise Stop("flows.amount", f"line {n}: {cell!r} is not a number", "write an amount such as 1200 or 1,200.50") from exc
            if amount < 0:
                raise Stop("flows.negative", f"line {n}: the flow from {start!r} to {end!r} is negative", "turn it around: write the two names the other way round, with a positive amount")
            if start == end:
                raise Stop("flows.itself", f"line {n}: {start!r} flows into itself", "use two different names")
            if amount == 0:
                self.zero.append(f"{start} -> {end}")
                continue
            match = NUMBER.match(cell)
            for unit in (match["before"], match["after"]):
                if unit:
                    if units - {"", unit}:
                        raise Stop("flows.unit", f"line {n}: {unit!r} conflicts with an earlier unit", "use one unit for all amounts")
                    units.add(unit)
            if not match["before"] and not match["after"]:
                units.add("")
            digits = match["digits"].strip()
            if not match["power"]:
                self.places = max(self.places, len(digits.rpartition("," if comma else ".")[2]) if ("," if comma else ".") in digits else 0)
            for name in (start, end):
                if name not in self.names:
                    self.names.append(name)
            pair = self.names.index(start), self.names.index(end)
            if pair in sums:
                self.joined.append(f"{start} -> {end}")
            sums[pair] = sums.get(pair, 0) + amount
        if not sums:
            raise Stop("flows.none", "all amounts are 0", "write at least one amount above 0")
        if len(sums) > MOST:
            raise Stop("flows.too-many", f"there are {len(sums)} flows, and at most {MOST} are possible", "join the small ones")
        self.links = [(*pair, amount) for pair, amount in sums.items()]
        self.unit = units.pop() if len(units) == 1 else ""
        self._circle()
        size = range(len(self.names))
        self.into = [sum(amount for _, end, amount in self.links if end == n) for n in size]
        self.out = [sum(amount for start, _, amount in self.links if start == n) for n in size]

    def _circle(self):
        """Stop when something flows back to where it came from: there is no order from left to right then."""
        after = {n: [end for start, end, _ in self.links if start == n] for n in range(len(self.names))}
        done = set()
        for first in after:
            way, stack = [first], [iter(after[first])]
            while stack and first not in done:
                following = next(stack[-1], None)
                if following is None:
                    done.add(way.pop())
                    stack.pop()
                elif following in way:
                    names = [self.names[n] for n in way[way.index(following):] + [following]]
                    raise Stop("flows.circle", "this flows in a circle: " + " -> ".join(names[:8]), "give the second one another name, such as Savings next year")
                elif following not in done:
                    way.append(following)
                    stack.append(iter(after[following]))

    def differences(self):
        """Places where more or less goes out than comes in."""
        found = {}
        for name, into, out in zip(self.names, self.into, self.out):
            if into and out and abs(into - out) > 1e-9 * max(into, out) and round(into - out, self.places + 1):
                found[name] = {"in": round(into, 6), "out": round(out, 6)}
        return found

    def alike(self):
        """Names that differ only in capitals, which are probably meant to be one."""
        seen = {}
        for name in self.names:
            seen.setdefault(name.casefold(), []).append(name)
        return [names for names in seen.values() if len(names) > 1]
