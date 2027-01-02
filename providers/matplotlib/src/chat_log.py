"""Read who wrote when from a WhatsApp chat export. What was written is never kept.

Each phone writes dates in its own way: 31/12/2023, 12/31/23, 2023-12-31 or 31.12.23, with 9:15 PM, 21:15 or 下午9:15, in
brackets or before a hyphen, and in the digits of its language. One export comes from one phone, so the whole chat tells
which number is the day. When it does not, this stops and asks: a guess would move every message to another month.
"""
import codecs
import datetime
import re
import unicodedata
from collections import Counter

from table import Stop

HIDDEN = re.compile("[\u061c\u200b\u200e\u200f\u202a-\u202e\u2060\u2066-\u2069\ufeff]")      # marks for the direction of writing
HEAD = re.compile(r"""(?P<open>\[)?\s?
    (?P<a>\d{1,4})\s?(?P<mark>[./-])\s?(?P<b>\d{1,2})\s?(?P=mark)\s?(?P<c>\d{1,4})\.?        # the date
    (?:[,،、]\s?|\s|(?=[^\W\d]))(?P<before>[^\d\[\]:]{0,20}?)
    (?P<hour>\d{1,2})[:.](?P<minute>\d{2})(?:[:.]\d{2})?\s?(?P<after>[^\d\[\]:–-]{0,20}?)    # the time
    (?(open)\]\s|\s[–-]\s)(?P<rest>.*)""", re.VERBOSE)
MORNING = {"am", "a", "ص", "صباحا", "上午", "早上", "清晨", "凌晨", "오전", "午前", "पूर्वाह्न", "قظ", "قبلازظهر", "πμ", "öö", "sa", "pg", "прп", "дп", "fm"}
EVENING = {"pm", "p", "م", "مساء", "下午", "晚上", "中午", "오후", "午後", "अपराह्न", "بظ", "بعدازظهر", "μμ", "ös", "ch", "ptg", "пп", "em"}
JOINING = {"", "at", "um", "à", "às", "kl", "klo", "ore", "om", "alle", "la", "las", "o"}         # 31.12.23 um 21:15
ORDERS = {"day-first": (2, 1, 0), "month-first": (2, 0, 1), "year-first": (0, 1, 2)}         # where year, month and day stand
FIRST_YEAR = 2009                       # of WhatsApp
LONGEST_NAME = 100


def _text(path):
    with open(path, "rb") as f:
        data = f.read()
    if data.startswith(b"PK\x03\x04"):
        raise Stop("chat.zipped", "this is a ZIP file", "unzip it, and give the text file inside, such as _chat.txt")
    try:
        return data.decode("utf-16" if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)) else "utf-8-sig")
    except UnicodeDecodeError:
        raise Stop("chat.encoding", "this text is not in UTF-8", "give the file as WhatsApp exported it") from None


def _half(before, after, line):
    """Whether the time is in the first or the second half of the day, or None on a 24-hour clock."""
    found = None
    for words in (before, after):
        word = "".join(c for c in unicodedata.normalize("NFKC", words).casefold() if unicodedata.category(c)[0] in "LM")
        word = unicodedata.normalize("NFC", word)
        if words is before and word in JOINING:
            continue
        if word in MORNING or word in EVENING:
            found = word in EVENING
        elif word:
            raise Stop("chat.unknown-time", f"line {line}: it is not clear what {words.strip()!r} next to the time means",
                       "set the phone to the 24-hour clock, and export the chat again")
    return found


def _hour(hour, evening):
    return hour if evening is None or hour > 12 else hour % 12 + 12 * evening


def _day(numbers, order):
    """The date, or None when there is no such day in this order."""
    year, month, day = (numbers[at] for at in ORDERS[order])
    year += 2000 if year < 100 else -543 if 2500 < year < 2700 else 0           # phones in Thailand count from the Buddha
    try:
        return datetime.date(year, month, day) if FIRST_YEAR <= year < 2100 else None
    except ValueError:
        return None


def _order(dates, wanted="auto"):
    """Which order the numbers of all dates have. `dates` are in the order of the chat."""
    if any(1300 < number < 1500 for date in dates for number in date):
        raise Stop("chat.calendar", "the years in this chat are of another calendar", "set the phone to the Gregorian calendar, and export the chat again")
    if any(date[0] > 99 for date in dates):
        possible = ["year-first"]
    elif wanted != "auto":
        possible = [wanted]
    else:
        possible = ["day-first", "month-first", "year-first"]
    days = {order: [_day(date, order) for date in dates] for order in possible}
    days = {order: found for order, found in days.items() if None not in found}
    if not days:
        example = next((date for date in dates if not any(_day(date, order) for order in possible)), None)
        raise Stop("chat.dates", f"the dates do not fit together{': there is no day ' + '/'.join(map(str, example)) if example else ', some begin with the day and others do not'}",
                   "give the file as WhatsApp exported it" if wanted == "auto" else "leave date_order at auto")
    if len(days) > 1:
        # Time goes on in a chat. In the wrong order it seems to jump back.
        back = {order: sum(b < a for a, b in zip(found, found[1:])) for order, found in days.items()}
        days = {order: found for order, found in days.items() if back[order] == min(back.values())}
    if len(days) > 1 and len(set(dates)) > 2:
        # Some days of one month, read in the wrong order, are the same day of many months.
        days = {order: found for order, found in days.items() if len({day.day for day in found}) > 1} or days
    if len(days) > 1:
        days.pop("year-first", None)                # two digits of a year at the start are rare
    if len(days) > 1 and len({tuple(found) for found in days.values()}) > 1:
        a, b = (next(day for day, other in zip(found, others) if day != other) for found, others in (days.values(), list(days.values())[::-1]))
        raise Stop("chat.which-date", f"this chat does not show whether its dates begin with the day or the month: one could be {a:%d %B %Y} or {b:%d %B %Y}",
                   "set date_order to day-first or month-first")
    return next(iter(days))


def _sender(rest):
    """The name before the message, or None for a note of WhatsApp, such as: Sara added Omar."""
    name, colon, _ = (rest + " ").partition(": ")
    name = unicodedata.normalize("NFC", " ".join(name.split())).removeprefix("~").strip()
    # Sara changed the subject to "Trip: 2024" has a colon too, inside quotes that are still open.
    if not colon or not name or len(name) > LONGEST_NAME or name.count('"') % 2 or len(re.findall("[“„«]", name)) > len(re.findall("[”»]", name)):
        return None
    return name


def read(path, date_order="auto"):
    """([(time without minutes, name)], the order of the dates, number of notes). Times are those of the phone that made the export."""
    found = []
    for number, line in enumerate(_text(path).split("\n"), 1):
        plain = HIDDEN.sub("", line).replace("\u00a0", " ").replace("\u202f", " ").strip()
        match = HEAD.match(plain) if plain[:1] == "[" or plain[:1].isdecimal() else None
        if match and int(match["hour"]) < 24 and int(match["minute"]) < 60:
            marked = re.search(r":\s\u200e", line) is not None
            found.append((number, match, marked))
    if not found:
        raise Stop("chat.no-messages", "no WhatsApp messages were found in this text",
                   "export the chat in WhatsApp with More, Export chat, and give the text file")
    # A message can quote lines that look like messages. Those of the phone itself all look alike.
    shapes = [(bool(match["open"]), match["mark"], len(match["a"]) > 2) for _, match, _ in found]
    usual = Counter(shapes).most_common(1)[0][0]
    found = [item for item, shape in zip(found, shapes) if shape == usual]
    dates = [tuple(int(match[part]) for part in "abc") for _, match, _ in found]
    order = _order([date for i, date in enumerate(dates) if not i or date != dates[i - 1]], date_order)
    known = {date: _day(date, order) for date in set(dates)}
    senders = [_sender(match["rest"]) for _, match, _ in found]
    # An iPhone writes its own notes as messages of the group, and the first one says that the chat is encrypted.
    notes = set()
    first = found[0][1]["rest"]                 # a photo or a deleted message is marked in the same way, but is short
    if usual[0] and senders[0] and found[0][2] and len(first.partition(": ")[2]) > 30 and not first.endswith(">"):
        group = senders[0]
        notes.add(0)
        own = [i for i, name in enumerate(senders) if name == group]
        if len({name for name in senders if name}) > 2 and all(found[i][2] for i in own):
            notes.update(own)
    messages = []
    for i, ((line, match, _), name) in enumerate(zip(found, senders)):
        if name and i not in notes:
            hour = _hour(int(match["hour"]), _half(match["before"], match["after"], line))
            messages.append((datetime.datetime.combine(known[dates[i]], datetime.time(hour)), name))
    if not messages:
        raise Stop("chat.no-messages", "this chat has only notes of WhatsApp, and no messages", "choose another chat")
    return messages, order, len(found) - len(messages)
