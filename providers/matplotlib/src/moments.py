"""Read dates and times the way people write them, and say how long each one lasts.

2026-03-04 is a whole day, March 2026 a whole month and 1914 a whole year, so work that ends on a day fills that day.
"""
import datetime
import re

from table import Stop

MONTHS = ("january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december")
CLOCK = re.compile(r"(?:^|[T,\s]\s*)(?:(\d{1,2}):(\d{2})(?::\d{2}(?:\.\d+)?)?\s*([ap]\.?m\.?)?|(\d{1,2})\s*([ap]\.?m\.?))$", re.IGNORECASE)
WEEKDAY = re.compile(r"^(?:mon|tues?|wed(?:nes)?|thu(?:rs?)?|fri|sat(?:ur)?|sun)(?:day)?\b[.,]*\s+", re.IGNORECASE)
ISO = re.compile(r"(\d{4})[-/.](\d{1,2})(?:[-/.](\d{1,2}))?")
NUMBERS = re.compile(r"(\d{1,2})([-/.])(\d{1,2})\2(\d{4}|\d{2})")
DAY_MONTH = re.compile(r"(\d{1,2})(?:st|nd|rd|th|\.)?[\s-]*([a-z]{3,9})\.?[\s,-]*(\d{4}|\d{2})", re.IGNORECASE)
MONTH_DAY = re.compile(r"([a-z]{3,9})\.?\s*(\d{1,2})(?:st|nd|rd|th)?[\s,]+(\d{4})", re.IGNORECASE)
MONTH = re.compile(r"([a-z]{3,9})\.?[\s,-]*(\d{4})", re.IGNORECASE)
CLOCK_DAY = datetime.datetime(2000, 1, 1)           # the day of a programme that has times only


class When:
    """A moment, or a day, month or year from its start to its end."""

    def __init__(self, start, end, unit):
        self.start, self.end, self.unit = start, end, unit

    @property
    def middle(self):
        return self.start + (self.end - self.start) / 2


def _month(word):
    return next((n for n, name in enumerate(MONTHS, 1) if name.startswith(word.lower())), None)


def _year(digits):
    return int(digits) if len(digits) == 4 else int(digits) + (1900 if int(digits) > 68 else 2000)


def _day(text, day_first):
    """(year, month or None, day or None) or None."""
    if match := ISO.fullmatch(text):
        return tuple(int(n) if n else None for n in match.groups())
    if match := NUMBERS.fullmatch(text):
        first, second = int(match[1]), int(match[3])
        return (_year(match[4]), *((second, first) if day_first or match[2] == "." else (first, second)))
    if match := DAY_MONTH.fullmatch(text):
        return _year(match[3]), _month(match[2]), int(match[1])
    if match := MONTH_DAY.fullmatch(text):
        return int(match[3]), _month(match[1]), int(match[2])
    if match := MONTH.fullmatch(text):
        return int(match[2]), _month(match[1]), None
    return None


def when(cell, day_first=False):
    """The time in a cell, or None when it holds something else."""
    cell = WEEKDAY.sub("", cell)
    clock, day = CLOCK.search(cell), cell
    try:
        if clock:
            half = (clock[3] or clock[5] or "").lower()[:1]
            hour, minute = int(clock[1] or clock[4]), int(clock[2] or 0)
            if minute > 59 or hour > 24 or hour == 24 and minute or half and not 1 <= hour <= 12:
                return None
            passed = datetime.timedelta(hours=hour % 12 + 12 * (half == "p") if half else hour, minutes=minute)
            day = cell[:clock.start()].strip()
            if not day:
                return When(CLOCK_DAY + passed, CLOCK_DAY + passed, "clock")
        found = _day(day, day_first)
        if not found or not 1000 <= found[0] <= 2999 or not found[1]:
            return None
        year, month, number = found
        start = datetime.datetime(year, month, number or 1)
    except ValueError:                              # there is no 31 February
        return None
    if clock:
        return When(start + passed, start + passed, "time") if number else None
    if number:
        return When(start, start + datetime.timedelta(days=1), "day")
    return When(start, datetime.datetime(year + month // 12, month % 12 + 1, 1), "month")


def either(cell):
    """The time in a cell, whichever way round its day and month are."""
    return when(cell) or when(cell, True)


def year(cell):
    """The whole year in a cell, or None."""
    if not re.fullmatch(r"\d{3,4}", cell) or not 100 <= int(cell) <= 2999:
        return None
    return When(datetime.datetime(int(cell), 1, 1), datetime.datetime(int(cell) + 1, 1, 1), "year")


def day_first(cells, order="auto"):
    """(whether 3/4/2026 is the third of April, a date that could be read both ways or None).

    A date such as 25/12/2026 in the same columns settles it for all of them. A point, as in 3.4.2026, means day first.
    """
    seen = {True: None, False: None}
    unclear = None
    for cell in cells:
        day = WEEKDAY.sub("", cell)
        clock = CLOCK.search(day)
        match = NUMBERS.fullmatch(day[:clock.start()].strip() if clock else day)
        if not match or match[2] == ".":
            continue
        first, second = int(match[1]), int(match[3])
        if first > 12 or second > 12:
            seen[first > 12] = seen[first > 12] or cell
        elif first != second:
            unclear = unclear or cell
    if seen[True] and seen[False]:
        raise Stop("table.mixed-dates", f"{seen[True]!r} starts with the day and {seen[False]!r} with the month", "write all dates in the same way, such as 2026-03-04")
    if order != "auto":
        if wrong := seen[order != "day-month"]:
            raise Stop("table.mixed-dates", f"{wrong!r} is not written as {order}", "correct it, or change dates to how the table writes them")
        return order == "day-month", unclear
    if unclear and not seen[True] and not seen[False]:
        raise Stop("table.unclear-dates", f"{unclear!r} could be two different days", "say which one with dates: day-month or month-day, or write 2026-03-04")
    return bool(seen[True]), unclear
