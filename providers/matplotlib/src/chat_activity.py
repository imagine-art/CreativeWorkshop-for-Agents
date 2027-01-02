"""Count the messages of a chat over time, by hour and by person, and draw the three charts in one picture.

Every chart shows one measure, so all columns have one colour. Days without messages stay empty, and are not left out.
"""
import datetime
import json
import logging
import os
import re
import sys
import unicodedata
import warnings
from collections import Counter

import matplotlib
matplotlib.use("svg")
from matplotlib import dates as mdates, font_manager, pyplot as plt, ticker  # noqa: E402

import chat_log  # noqa: E402
from chart import THEMES  # noqa: E402
from table import Stop  # noqa: E402

THINNEST = 2.4                          # pixels for one column and its gap
NARROW = 640                            # pixels; below it the charts stand under each other
WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
ARABIC = re.compile("[\u0600-\u06ff\u0750-\u077f\ufb50-\ufdff\ufe70-\ufeff]")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)          # Vazirmatn has no bold letters here, and that is fine


# ---------------------------------------------------------------- counting

def _first(day, group):
    """The first day of the week or month of a day."""
    return day - datetime.timedelta(day.weekday()) if group == "week" else day.replace(day=1) if group == "month" else day


def _next(day, group):
    return (day.replace(day=1) + datetime.timedelta(32)).replace(day=1) if group == "month" else day + datetime.timedelta(7 if group == "week" else 1)


def _periods(counts, group):
    """[(first day, messages)] from the first to the last message, with the empty ones."""
    sums = Counter()
    for day, count in counts.items():
        sums[_first(day, group)] += count
    day, last, periods = min(sums), max(sums), []
    while day <= last:
        periods.append((day, sums[day]))
        day = _next(day, group)
    return periods


def count(messages):
    days = Counter(time.date() for time, _ in messages)
    hours = Counter(time.hour for time, _ in messages)
    people = Counter(name for _, name in messages).most_common()            # people with the same number stay in the order of the chat
    weekdays = Counter()
    for day, number in days.items():
        weekdays[day.weekday()] += number
    return days, [hours[hour] for hour in range(24)], people, [weekdays[day] for day in range(7)]


# ---------------------------------------------------------------- drawing

class Letters:
    """Gives each text a font that has its letters. The letters of an Urdu name only join within one font."""

    def __init__(self, own=None):
        bundled = os.path.join(os.environ.get("CW_FILES_DIR") or os.path.join(sys.prefix, "files"), "font", "Vazirmatn.ttf")
        self.fonts, self.own = [], bool(own)
        for file in ([own] if own else []) + [font_manager.findfont("DejaVu Sans"), bundled]:
            try:
                font_manager.fontManager.addfont(file)
                self.fonts.append((font_manager.FontProperties(fname=file).get_name(), set(font_manager.get_font(file).get_charmap())))
            except (OSError, RuntimeError):
                if file != own:
                    raise
                raise Stop("font.unreadable", "this font cannot be used for a picture", "give a TTF or OTF font") from None

    def readable(self, text):
        """The text without emoji that no font has. Many people have some in their name."""
        known = set().union(*(letters for _, letters in self.fonts))
        kept = "".join(c for c in text if ord(c) in known or c.isspace() or unicodedata.category(c) not in ("So", "Sk", "Cn", "Co", "Cf", "Me") and c not in "\ufe0e\ufe0f")
        return " ".join(kept.split())

    def family(self, text):
        needed = {ord(c) for c in text if not unicodedata.category(c).startswith(("C", "Z"))}
        lost = [needed - letters for _, letters in self.fonts]
        if set.intersection(*lost):
            raise Stop("font.missing-letter", f"the font has no {chr(min(set.intersection(*lost)))!r}", "give a font that has this letter as the font input, or use names: hide")
        order = list(range(len(lost)))
        if ARABIC.search(text):
            order[self.own:] = order[:self.own - 1:-1] if self.own else order[::-1]           # one look for all Urdu names
        order.sort(key=lambda at: len(lost[at]))
        return [self.fonts[at][0] for at in (order if lost[order[0]] else order[:1])]


def _date(day):
    return f"{day.day} {day:%b} {day.year}"


def _plural(number, one, many):
    return f"{number:,} {one if number == 1 else many}"


class Picture:
    def __init__(self, width, theme, font, rows, titled):
        self.width, self.theme, self.letters = width, THEMES[theme], Letters(font)
        self.size = 9 + width / 200
        size = self.size
        narrow = width < NARROW
        below = max(width * 0.24, rows * size * 1.9)
        heights = [width * (0.5 if narrow else 0.24)] + ([width * 0.45, rows * size * 1.9] if narrow else [below])
        self.head = size * (5.2 if titled else 2.9)
        height = round(self.head + sum(heights) + size * (5.2 * len(heights) + 1))
        plt.rcdefaults()
        plt.rcParams.update({
            "font.family": self.letters.family("0"), "font.size": size, "svg.fonttype": "path", "svg.hashsalt": "chart", "text.parse_math": False,
            "text.color": self.theme["ink"], "xtick.color": self.theme["soft"], "ytick.color": self.theme["soft"],
            "figure.facecolor": self.theme["paper"], "axes.facecolor": self.theme["paper"]})
        self.height = height
        self.figure = plt.figure(figsize=(width / 72, height / 72), dpi=72, layout="constrained")
        # room for the title is taken from the layout, so that long names never push it away
        self.figure.get_layout_engine().set(w_pad=size / 72, h_pad=size * 0.7 / 72, hspace=0.04, wspace=0.03, rect=(0, 0, 1, 1 - self.head / height))
        if narrow:
            grid = self.figure.add_gridspec(3, 1, height_ratios=heights)
            places = grid[0], grid[1], grid[2]
        else:
            grid = self.figure.add_gridspec(2, 2, height_ratios=heights, width_ratios=(1, 1))
            places = grid[0, :], grid[1, 0], grid[1, 1]
        self.time, self.hours, self.people = (self.figure.add_subplot(place) for place in places)
        self.inner = width - 6 * size

    def _short(self, text, room, **style):
        """The text, cut at the end where it would be too long."""
        cut, keep = text, len(text)
        while keep > 1:
            drawn = self.figure.text(0, 0, cut, family=self.letters.family(cut), **style)
            wide = drawn.get_window_extent().width
            drawn.remove()
            if wide <= room:
                break
            keep = min(keep - 1, int(keep * 0.92))
            cut = text[:keep].rstrip() + "\u2026"
        return cut

    def heading(self, title, line):
        left, size, top = self.size * 1.2 / self.width, self.size, 1
        room = self.width - 2.4 * size
        if title:
            title = self._short(title, room, fontsize=size * 1.5, fontweight="bold")
            self.figure.text(left, 1 - size * 1.2 / self.height, title, fontsize=size * 1.5, fontweight="bold", va="top", family=self.letters.family(title))
            top = 1 - size * 3.5 / self.height
        else:
            top = 1 - size * 1.2 / self.height
        self.figure.text(left, top, self._short(line, room), va="top", color=self.theme["soft"])

    def _frame(self, axes, name, values):
        axes.set_title(name, loc="left", fontsize=self.size * 1.05, fontweight="bold", color=self.theme["ink"], pad=self.size * 0.8)
        axes.tick_params(length=0, pad=self.size * 0.5)
        for side in axes.spines.values():
            side.set_visible(False)
        axes.set_axisbelow(True)
        if values:
            axes.axhline(0, color=self.theme["base"], linewidth=1, zorder=3)
            axes.set_ylim(0, max(values) * 1.05)
            axes.yaxis.set_major_locator(ticker.MaxNLocator(5, steps=[1, 2, 2.5, 5, 10], integer=True, min_n_ticks=1))
            axes.yaxis.set_major_formatter(lambda value, _: f"{value:,.0f}")
            axes.grid(axis="y", color=self.theme["grid"], linewidth=1)

    def draw_time(self, periods, group):
        axes, count, blue = self.time, len(periods), self.theme["colours"][0]
        self._frame(axes, f"Messages per {group}" + (", from Monday" if group == "week" else ""), [n for _, n in periods])
        starts = [mdates.date2num(day) for day, _ in periods]
        wide = [(b - a) for a, b in zip(starts, starts[1:] + [mdates.date2num(_next(periods[-1][0], group))])]
        slot = self.inner / count
        gap = min(0.28, 2 / slot) if slot > THINNEST else 0
        axes.bar([a + w / 2 for a, w in zip(starts, wide)], [n for _, n in periods], [w * (1 - gap) for w in wide], color=blue, linewidth=0)
        spare = max(0, 9 - count) * wide[0] / 2                # a single day is not a wall
        axes.set_xlim(starts[0] - spare - wide[0] * 0.2, starts[-1] + wide[-1] * 1.2 + spare)
        most = max(2, int(self.inner / (self.size * 5.5)))
        if group != "day" or count > most:
            finder = mdates.AutoDateLocator(minticks=min(4, most), maxticks=most)
            if group == "month" and count <= most or count * (7 if group == "week" else 1) < 20 or group == "month" and count < 3:
                axes.set_xticks([a + w / 2 for a, w in zip(starts, wide)], [f"{day:%b}\n{day.year}" if group == "month" else f"{day.day} {day:%b}" for day, _ in periods])
            else:
                axes.xaxis.set_major_locator(finder)
                axes.xaxis.set_major_formatter(mdates.ConciseDateFormatter(finder, formats=["%Y", "%b", "%d %b", "%H:%M", "%H:%M", "%S"], show_offset=False))
        else:
            axes.set_xticks([a + 0.5 for a in starts], [f"{day.day} {day:%b}" for day, _ in periods])

    def draw_hours(self, hours):
        axes = self.hours
        self._frame(axes, "Messages by hour", hours)
        axes.bar([hour + 0.5 for hour in range(24)], hours, 0.78, color=self.theme["colours"][0], linewidth=0)
        axes.set_xlim(-0.2, 24.2)
        axes.set_xticks(range(0, 25, 6 if self.width < 480 else 3), [f"{hour:02}:00" for hour in range(0, 25, 6 if self.width < 480 else 3)], fontsize=self.size * 0.85)

    def draw_people(self, people, others, total):
        axes, rows = self.people, people + ([others] if others else [])
        self._frame(axes, "Messages by person", None)
        colours = [self.theme["colours"][0]] * len(people) + [self.theme["rest"]] * bool(others)
        bars = axes.barh(range(len(rows)), [n for _, n in rows], 0.68, color=colours, linewidth=0)
        labels = [f"{n:,} ({'<1' if 200 * n < total else f'{100 * n / total:.0f}'}%)" for _, n in rows]
        axes.bar_label(bars, labels, padding=self.size * 0.4, fontsize=self.size * 0.9, color=self.theme["ink"])
        room = self.width * (0.27 if self.width < NARROW else 0.18)
        names = [self._short(name, room) for name, _ in rows]
        axes.set_yticks(range(len(rows)), names, color=self.theme["ink"])
        for label, name in zip(axes.get_yticklabels(), names):
            label.set_family(self.letters.family(name))
        axes.set_xticks([])
        axes.set_ylim(max(len(rows), 5) - 0.4, -0.6)           # a chat of two has no thick bars
        axes.set_xlim(0, max(n for _, n in rows) * 1.5)
        axes.axvline(0, color=self.theme["base"], linewidth=1, zorder=3)

    def save(self, title, transparent, out):
        with warnings.catch_warnings(record=True) as heard:
            warnings.simplefilter("always")
            self.figure.savefig(out, format="svg", transparent=transparent, metadata={"Title": title or "Chat activity", "Date": None, "Creator": None})
        plt.close(self.figure)
        if any("layout not applied" in str(warning.message) for warning in heard):
            raise Stop("setting.too-small", f"a picture {self.width} pixels wide is too small for these charts", "choose a larger width")
        with open(out, encoding="utf-8") as f:
            svg = f.read()
        # One unit of the drawing is one pixel, and not one point.
        svg = re.sub(r'(<svg [^>]*?)width="[\d.]+pt" height="[\d.]+pt"|(<svg [^>]*?)height="[\d.]+pt"([^>]*?)width="[\d.]+pt"',
                     lambda m: f'{m[1]}width="{self.width}" height="{self.height}"' if m[1] else f'{m[2]}height="{self.height}"{m[3]}width="{self.width}"', svg, count=1)
        with open(out, "w", encoding="utf-8", newline="\n") as f:
            f.write(svg)


def write(path, settings, out_dir, font=None):
    messages, order, notes = chat_log.read(path, str(settings.get("date_order", "auto")))
    days, hours, people, weekdays = count(messages)
    total, width = len(messages), int(settings.get("width", 960))
    if settings.get("names", "show") == "hide":
        people = [(f"Person {number}", n) for number, (_, n) in enumerate(people, 1)]
    most = int(settings.get("people", 10))
    shown, rest = (people, []) if len(people) <= most + 1 else (people[:most], people[most:])         # one person left over has a name too
    title = " ".join(str(settings.get("title", "")).split())
    picture = Picture(width, settings.get("theme", "light"), font, max(5, len(shown) + bool(rest)), bool(title))
    group = str(settings.get("group", "auto"))
    if group == "auto":
        group = next((g for g in ("day", "week") if len(_periods(days, g)) * THINNEST <= picture.inner), "month")
    periods = _periods(days, group)
    if len(periods) > picture.inner:
        raise Stop("setting.too-small", f"{len(periods):,} {group}s do not fit in a picture {width} pixels wide", "use group: auto, or a larger width")
    first, last = min(days), max(days)
    picture.heading(title, f"{_plural(total, 'message', 'messages')} from {_plural(len(people), 'person', 'people')}, "
                    + (_date(first) if first == last else f"{_date(first)} to {_date(last)}"))
    picture.draw_time(periods, group)
    picture.draw_hours(hours)
    named = [(picture.letters.readable(name) or f"Person {number}", n) for number, (name, n) in enumerate(shown, 1)]
    picture.draw_people(named, (f"{len(rest)} others", sum(n for _, n in rest)) if rest else None, total)
    out, data = os.path.join(out_dir, "chat-activity.svg"), os.path.join(out_dir, "chat-activity.json")
    picture.save(title, settings.get("background", "solid") == "transparent", out)
    report = {"messages": total, "first_day": first.isoformat(), "last_day": last.isoformat(), "date_order": order, "notes_left_out": notes,
              "by_day": [{"day": day.isoformat(), "messages": n} for day, n in _periods(days, "day")],
              "by_hour": [{"hour": hour, "messages": n} for hour, n in enumerate(hours)],
              "by_weekday": [{"weekday": day, "messages": n} for day, n in zip(WEEKDAYS, weekdays)],
              "by_person": [{"name": name, "messages": n} for name, n in people]}
    with open(data, "w", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    return {"vector": {"path": out, "format": "svg", "props": {"width": picture.width, "height": picture.height, "group": group, "messages": total, "people": len(people),
                                                              "first_day": report["first_day"], "last_day": report["last_day"], "date_order": order}},
            "report": {"path": data, "format": "json", "props": {"messages": total, "people": len(people)}}}
