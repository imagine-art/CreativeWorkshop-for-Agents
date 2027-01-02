"""Tests for the charts of a chat. All chats and names are made up, and the numbers are counted here a second time."""
import datetime
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), "src")
sys.path.insert(0, SRC)
import adapter  # noqa: E402,F401  sets up the folder for the font list
import chat_activity  # noqa: E402
import chat_log  # noqa: E402
from table import Stop  # noqa: E402

PEOPLE = ("Sara Ali", "Omar", "Lena (work)", "بلال احمد", "+44 7700 900123")
WORDS = ("See you at six", "Who: me", "https://example.com/a", "Thanks!\nSee you there\n\n3 balls", "10:30 is fine", "", "[maybe] 1/2/24 or 3/2/24")


def made_up(seed, days, number, people=PEOPLE, start=datetime.datetime(2023, 11, 20)):
    """[(time, name, words)] in the order of the chat."""
    chance = random.Random(seed)
    times = sorted(start + datetime.timedelta(days=chance.randrange(days), hours=chance.randrange(24), minutes=chance.randrange(60)) for _ in range(number))
    return [(time, chance.choice(people), chance.choice(WORDS)) for time in times]


def digits(text, zero):
    return "".join(chr(ord(zero) + int(c)) if c in "0123456789" else c for c in text)


def half(time, morning, evening):
    return f"{time.hour % 12 or 12}:{time:%M}", evening if time.hour > 11 else morning


def twelve(pattern, morning="AM", evening="PM", seconds=""):
    def write(t):
        clock, word = half(t, morning, evening)
        return pattern.format(t=t, d=t.day, m=t.month, clock=clock + seconds, word=word)
    return write


# How phones begin a message, by language and system.
PHONES = {
    "iPhone, USA": twelve("[{m}/{d}/{t:%y}, {clock}\u202f{word}] ", seconds=":07"),
    "Android, USA": twelve("{m}/{d}/{t:%y}, {clock}\u202f{word} - "),
    "Android, UK": lambda t: f"{t:%d/%m/%Y, %H:%M} - ",
    "iPhone, UK": lambda t: f"[{t:%d/%m/%Y, %H:%M}:07] ",
    "Android, India": twelve("{t:%d/%m/%y}, {clock} {word} - ", "am", "pm"),
    "Android, Germany": lambda t: f"{t:%d.%m.%y, %H:%M} - ",
    "Android, Germany, older": lambda t: f"{t:%d.%m.%y} um {t:%H:%M} - ",
    "iPhone, Germany": lambda t: f"[{t:%d.%m.%y, %H:%M}:07] ",
    "Android, Spain": twelve("{d}/{m}/{t:%y}, {clock} {word} - ", "a.\u00a0m.", "p.\u00a0m."),
    "Android, France": lambda t: f"{t:%d/%m/%Y} à {t:%H:%M} - ",
    "Android, Brazil": lambda t: f"{t:%d/%m/%Y %H:%M} - ",
    "Android, Netherlands": lambda t: f"{t:%d-%m-%Y %H:%M} - ",
    "Android, Indonesia": lambda t: f"{t:%d/%m/%y %H.%M} - ",
    "Android, Sweden": lambda t: f"{t:%Y-%m-%d %H:%M} - ",
    "iPhone, Canada": twelve("[{t:%Y-%m-%d}, {clock} {word}] ", seconds=":07"),
    "Android, China": twelve("{t.year}/{m}/{d} {word}{clock} - ", "上午", "下午"),
    "iPhone, Japan": lambda t: f"[{t:%Y/%m/%d %H:%M}:07] ",
    "Android, Korea": twelve("{t.year}. {m}. {d}. {word} {clock} - ", "오전", "오후"),
    "Android, Hungary": lambda t: f"{t:%Y. %m. %d. %H:%M} - ",
    "Android, Egypt": lambda t: digits(twelve("\u200f{d}\u200f/{m}\u200f/{t.year}، {clock} {word} - ", "ص", "م")(t), "٠"),
    "Android, Iran": lambda t: digits(twelve("{t.year}/{m}/{d}،\u200f {clock} {word} - ", "ق.ظ.", "ب.ظ.")(t), "۰"),
    "Android, Turkey": twelve("{t:%d.%m.%Y} {word} {clock} - ", "ÖÖ", "ÖS"),
    "Android, Greece": twelve("{d}/{m}/{t:%y}, {clock} {word} - ", "π.μ.", "μ.μ."),
    "Android, Thailand": lambda t: f"{t.day}/{t.month}/{t.year + 543} {t:%H:%M} - ",
    "Android, India in Hindi": twelve("{t:%d/%m/%y}, {clock} {word} - ", "पूर्वाह्न", "अपराह्न"),
}


class ChatTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name

    def file(self, text, encoding="utf-8"):
        path = os.path.join(self.folder, "chat.txt")
        with open(path, "wb") as f:
            f.write(text if isinstance(text, bytes) else text.encode(encoding))
        return path

    def export(self, chat, phone="Android, UK"):
        return "".join(f"{PHONES[phone](time)}{name}: {words}\n" for time, name, words in chat)

    def read(self, text, order="auto"):
        return chat_log.read(self.file(text), order)

    def stops(self, code, call, *args, **kwargs):
        with self.assertRaises(Stop) as caught:
            call(*args, **kwargs)
        self.assertEqual(caught.exception.code, code)
        self.assertTrue(caught.exception.fix)
        return f"{caught.exception} {caught.exception.fix}"

    def draw(self, text, **settings):
        """(the picture, the numbers, the props)"""
        out = chat_activity.write(self.file(text), settings, self.folder)
        with open(out["vector"]["path"], encoding="utf-8") as f:
            svg = f.read()
        ET.fromstring(svg)
        with open(out["report"]["path"], encoding="utf-8") as f:
            return svg, json.load(f), out["vector"]["props"]

    # ------------------------------------------------------------ reading

    def test_every_phone_gives_the_same_times_and_names(self):
        for days, number in ((120, 80), (4, 30)):
            chat = made_up(days, days, number)
            wanted = [(time.replace(minute=0), name) for time, name, _ in chat]
            for phone in PHONES:
                with self.subTest(phone=phone, days=days):
                    found, _, notes = self.read(self.export(chat, phone))
                    self.assertEqual(found, wanted)
                    self.assertEqual(notes, 0)

    def test_midnight_and_noon(self):
        for clock, hour in (("12:05 AM", 0), ("12:05 PM", 12), ("1:05 AM", 1), ("11:59 PM", 23), ("00:05", 0), ("12:05", 12)):
            with self.subTest(clock):
                self.assertEqual(self.read(f"31/12/2023, {clock} - Sara: hi\n")[0][0][0].hour, hour)

    def test_the_whole_chat_tells_which_number_is_the_day(self):
        def chat(*days):
            return "".join(f"{day}, 21:15 - Sara: hi\n" for day in days)
        for days, order, first in ((("3/4/24", "13/4/24"), "day-first", (2024, 4, 3)), (("4/3/24", "4/13/24"), "month-first", (2024, 4, 3)),
                                   (("3/4/24", "4/4/24", "5/4/24"), "day-first", (2024, 4, 3)),             # three days in a row, and not one day in three months
                                   (("4/3/24", "4/4/24", "4/5/24"), "month-first", (2024, 4, 3)),
                                   (("10/4/24", "2/5/24"), "day-first", (2024, 4, 10)),                     # 2 May comes after 10 April, but 5 February not after 4 October
                                   (("4/10/24", "5/2/24"), "month-first", (2024, 4, 10)),
                                   (("23/12/31", "24/01/01"), "year-first", (2023, 12, 31)), (("5/5/24",), "day-first", (2024, 5, 5))):
            with self.subTest(days=days):
                found, known, _ = self.read(chat(*days))
                self.assertEqual((known, found[0][0].date()), (order, datetime.date(*first)))

    def test_it_asks_when_a_date_could_be_two_days(self):
        words = self.stops("chat.which-date", self.read, "03/04/2024, 21:15 - Sara: hi\n")
        for part in ("03 April 2024", "04 March 2024", "date_order"):
            self.assertIn(part, words)
        for order, month in (("day-first", 4), ("month-first", 3)):
            self.assertEqual(self.read("03/04/2024, 21:15 - Sara: hi\n", order)[0][0][0].month, month)
        self.stops("chat.dates", self.read, "31/12/2023, 21:15 - Sara: hi\n", "month-first")
        self.stops("chat.dates", self.read, "31/12/2023, 21:15 - Sara: hi\n12/31/2023, 21:15 - Sara: hi\n")

    def test_a_guess_is_never_wrong(self):
        chance = random.Random(3)
        orders = {"day-first": lambda d: (d.day, d.month, d.year % 100), "month-first": lambda d: (d.month, d.day, d.year % 100)}
        asked = 0
        for _ in range(1500):
            start = datetime.date(2012, 1, 1) + datetime.timedelta(chance.randrange(5000))
            span = chance.choice((1, 3, 10, 60, 700))
            days = sorted({start + datetime.timedelta(chance.randrange(span)) for _ in range(chance.choice((3, 8, 40)))})
            for order, write in orders.items():
                dates = [write(day) for day in days]
                try:
                    self.assertEqual([chat_log._day(date, chat_log._order(dates)) for date in dates], days)
                except Stop as stop:
                    self.assertEqual(stop.code, "chat.which-date")
                    asked += 1
        self.assertTrue(50 < asked < 600, asked)            # of 3,000: most chats can be read without a question

    def test_notes_of_whatsapp_are_not_messages(self):
        notes = ("Messages and calls are end-to-end encrypted. Only people in this chat can read, listen to, or share them.", 'Sara created group "Trip"',
                 'Sara changed the subject from "Trip" to "Trip: 2024"', "Sara changed the subject to “Trip: 2024”", "Sara added Omar", "Omar left")
        found, _, left = self.read("".join(f"31/12/2023, 21:15 - {note}\n" for note in notes) + '31/12/2023, 21:16 - Sara "S" Ali: hi: there\n')
        self.assertEqual([name for _, name in found], ['Sara "S" Ali'])
        self.assertEqual(left, len(notes))

    def test_notes_on_an_iphone_have_the_name_of_the_group(self):
        secret = "\u200eMessages and calls are end-to-end encrypted. Only people in this chat can read, listen to, or share them."
        line = "[31/12/2023, 21:15:07] {}: {}\n".format
        photo = "\u200e[31/12/2023, 21:15:08] \u2068~\u202fOmar\u2069: \u200eimage omitted\n"
        group = line("Trip 2024", secret) + line("Trip 2024", "\u200eSara created this group") + line("Sara", "hi") + photo + line("Trip 2024", "\u200eSara added you")
        self.assertEqual(self.names(group), ["Sara", "Omar"])
        self.assertEqual(self.names(line("Sara", secret) + line("Sara", "hi") + photo), ["Sara", "Omar"])            # a chat of two has the name of the other
        self.assertEqual(self.names(photo + line("Sara", "hi")), ["Omar", "Sara"])                                # a chat that was cut off

    def names(self, text):
        return [name for _, name in self.read(text)[0]]

    def test_quoted_lines_inside_a_message_are_not_counted(self):
        text = self.export(made_up(1, 30, 20)) + "[1/2/24, 9:15 PM] Omar: a line from another phone\n5.5.2024 10:30 - 12:00: football\n"
        self.assertEqual(len(self.read(text)[0]), 20)

    def test_files_it_cannot_read_say_what_to_do(self):
        for code, data in (("chat.zipped", b"PK\x03\x04..."), ("chat.encoding", "31/12/2023, 21:15 - Zoë: hi".encode("latin-1")), ("chat.no-messages", b""),
                           ("chat.no-messages", b"Just a letter\nwith two lines"), ("chat.no-messages", b"31/12/2023, 21:15 - Sara added Omar"),
                           ("chat.unknown-time", b"31/12/2023, 9:15 xx - Sara: hi"), ("chat.calendar", b"12/10/1445, 21:15 - Sara: hi")):
            with self.subTest(code=code, data=data[:20]):
                self.stops(code, self.read, data)
        for encoding in ("utf-16", "utf-8-sig"):
            self.assertEqual(len(chat_log.read(self.file("31/12/2023, 21:15 - Zoë: hi\r\n", encoding))[0]), 1)

    # ------------------------------------------------------------ counting and drawing

    def test_the_numbers_are_those_of_the_chat(self):
        chat = made_up(7, 60, 400)
        _, report, props = self.draw(self.export(chat))
        for key, names, wanted in (("by_day", "day", Counter(f"{time:%Y-%m-%d}" for time, _, _ in chat)), ("by_hour", "hour", Counter(time.hour for time, _, _ in chat)),
                                   ("by_weekday", "weekday", Counter(f"{time:%A}" for time, _, _ in chat)), ("by_person", "name", Counter(name for _, name, _ in chat))):
            with self.subTest(key):
                self.assertEqual({row[names]: row["messages"] for row in report[key] if row["messages"]}, dict(wanted))
        self.assertEqual((report["messages"], props["messages"], props["people"], props["group"]), (400, 400, 5, "day"))
        self.assertEqual(len(report["by_hour"]), 24)
        numbers = [row["messages"] for row in report["by_person"]]
        self.assertEqual(numbers, sorted(numbers, reverse=True))

    def test_days_without_messages_are_kept(self):
        _, report, _ = self.draw("28/02/2024, 21:15 - Sara: hi\n03/03/2024, 21:15 - Sara: hi\n")
        self.assertEqual([(row["day"], row["messages"]) for row in report["by_day"]],
                         [("2024-02-28", 1), ("2024-02-29", 0), ("2024-03-01", 0), ("2024-03-02", 0), ("2024-03-03", 1)])

    def test_weeks_and_months_hold_every_message(self):
        days = Counter(time.date() for time, _, _ in made_up(2, 800, 500))
        for group in ("day", "week", "month"):
            periods = chat_activity._periods(days, group)
            self.assertEqual(sum(n for _, n in periods), 500)
            self.assertTrue(all(chat_activity._next(a, group) == b for (a, _), (b, _) in zip(periods, periods[1:])))
            self.assertTrue(group != "week" or all(day.weekday() == 0 for day, _ in periods))

    def test_long_chats_take_weeks_and_then_months(self):
        for days, group in ((1, "day"), (300, "day"), (900, "week"), (4000, "month")):
            with self.subTest(days=days):
                chat = made_up(5, days, 60, start=datetime.datetime(2012, 1, 1))
                self.assertEqual(self.draw(self.export(chat))[2]["group"], group)
        self.stops("setting.too-small", self.draw, self.export(made_up(5, 4000, 60)), group="day")

    def test_what_was_written_and_hidden_names_are_nowhere(self):
        chat = [(time, name, "a-secret-word") for time, name, _ in made_up(4, 30, 60)]
        svg, report, _ = self.draw(self.export(chat))
        self.assertNotIn("secret", svg + json.dumps(report))
        self.assertIn("Sara Ali", json.dumps(report))
        svg, report, _ = self.draw(self.export(chat), names="hide")
        everything = svg + json.dumps(report, ensure_ascii=False)
        for name in PEOPLE:
            self.assertNotIn(name, everything)
        self.assertEqual([row["name"] for row in report["by_person"]], [f"Person {n}" for n in range(1, 6)])

    def bars(self, text, **settings):
        """What is written next to the bars of people."""
        seen, draw = [], chat_activity.Picture.draw_people
        try:
            chat_activity.Picture.draw_people = lambda picture, people, others, total: (seen.append((people, others, total)), draw(picture, people, others, total))[1]
            self.draw(text, **settings)
        finally:
            chat_activity.Picture.draw_people = draw
        return seen[0]

    def test_many_people_are_added_up(self):
        people = [f"Friend {n}" for n in range(30)]
        text = self.export(made_up(6, 30, 600, people))
        shown, others, total = self.bars(text, people=8)
        self.assertEqual((len(shown), others[0], total), (8, "22 others", 600))
        self.assertEqual(sum(n for _, n in shown) + others[1], 600)
        shown, others, _ = self.bars(self.export(made_up(6, 30, 600, people[:9])), people=8)
        self.assertEqual((len(shown), others), (9, None))

    def test_names_in_any_script(self):
        text = "".join(f"31/12/2023, 21:15 - {name}: hi\n" for name in ("Lena 🌻", "🌻", "Ωmega 😀", "بلال", "Борис", "x" * 90))
        names = [name for name, _ in self.bars(text)[0]]
        self.assertEqual(names[:5], ["Lena", "Person 2", "Ωmega 😀", "بلال", "Борис"])
        self.assertIn("names: hide", self.stops("font.missing-letter", self.draw, "31/12/2023, 21:15 - राम: hi\n"))
        self.draw("31/12/2023, 21:15 - राम: hi\n", names="hide")

    def test_sizes_themes_and_titles(self):
        text = self.export(made_up(8, 90, 200))
        for settings in ({"width": 360}, {"width": 700, "theme": "dark"}, {"width": 4000}, {"title": "A very long title " * 20}, {"group": "week"}, {"group": "month"},
                         {"background": "transparent"}, {"people": 1}, {"width": 360, "title": "ہماری کرکٹ ٹیم"}):
            with self.subTest(settings=settings):
                svg, _, props = self.draw(text, **settings)
                self.assertRegex(svg, rf'<svg [^>]*width="{props["width"]}"')
                self.assertRegex(svg, rf'viewBox="0 0 {props["width"]} {props["height"]}"')
                self.assertEqual(props["width"], settings.get("width", 960))

    def test_the_same_chat_gives_the_same_files(self):
        text = self.export(made_up(9, 50, 100))
        first, second = self.draw(text, title="Trip"), self.draw(text, title="Trip")
        self.assertTrue(first == second)

    def test_through_the_protocol(self):
        requests = [{"jsonrpc": "2.0", "id": n, "method": "invoke", "params": {"capability": "design.chart.chat-activity@1", "settings": {},
                     "inputs": {"chat": {"path": path}}, "output_dir": self.folder}} for n, path in enumerate((self.file(self.export(made_up(1, 9, 9))), os.path.join(HERE, "missing.txt")))]
        made = subprocess.run([sys.executable, "-I", "-X", "utf8", os.path.join(SRC, "adapter.py")], input="".join(json.dumps(r) + "\n" for r in requests),
                              capture_output=True, text=True, encoding="utf-8")
        good, bad = map(json.loads, made.stdout.splitlines())
        self.assertEqual(good["result"]["outputs"]["report"]["props"]["messages"], 9)
        self.assertTrue(bad["error"]["data"]["fix"])


if __name__ == "__main__":
    unittest.main()
