"""Draw a table of tasks with their dates as a timeline, also called a Gantt chart."""
import datetime
import os

from matplotlib import dates, ticker

import chart
import moments
from table import Stop, _rows, _text

ROOM = 2.7                              # height of a row with names in two lines, in letters
THICK = 0.62                            # share of its row that a bar fills, up to 24 pixels
MOST = 120                              # rows
FEW = 25                                # rows that get their dates written next to them


class Plan:
    """rows: [(name, start, end or None for a milestone, group)]. start and end are moments.When."""

    def __init__(self, path, settings):
        rows, _ = _rows(_text(path))
        if len(rows) > MOST + 1:
            raise Stop("table.too-long", f"{len(rows)} rows are too many for one timeline", f"use at most {MOST} rows")
        width, columns = len(rows[0]), [name.strip() for name in str(settings.get("columns", "")).split(",") if name.strip()]
        read, found = moments.either, self._dated(rows, moments.either)
        if not found and self._dated(rows, moments.year):           # a history: 1914, 1918
            read, found = moments.year, self._dated(rows, moments.year)
        headed = not any(read(rows[0][at]) for at in found)
        self.head, body = (rows[0], rows[1:]) if headed else ([""] * width, rows)
        if columns:
            found = [self._column(name) for name in columns]
        if not found:
            raise Stop("table.no-dates", "no column has dates or times", "write them such as 2026-03-04, 4 Mar 2026, 2026-03-04 09:30 or 09:30")
        if len(columns) > 2:
            raise Stop("setting.invalid", f"{len(columns)} columns are too many", "name the start and the end, or only the start to draw milestones")
        at, until = (*found[:2], None)[:2]
        group = self._column(settings["group"]) if str(settings.get("group", "")).strip() else None
        if until is None and not columns and any(row[n] for row in body for n in range(1, width) if n not in (at, group)):
            raise Stop("table.no-end", "only one column has dates", "add a column with the end, or name the one with the start in columns to draw milestones")
        mark = str(settings.get("mark", "")).strip()
        first, self.unclear = moments.day_first([mark, *(row[n] for row in body for n in (at, until) if n is not None)], settings.get("dates", "auto"))

        def cell(row, n, needed):
            text = row[n]
            moment = moments.year(text) if read is moments.year else moments.when(text, first)
            if moment is None and (text or needed):
                raise Stop("table.not-dates", f"{row[0] or 'a row'!r} has " + (f"{text!r}, which is not a date" if text else "no start"),
                           "write dates such as 2026-03-04, or remove the row")
            return moment

        self.rows = [[row[0], cell(row, at, True), cell(row, until, False) if until is not None else None, row[group] if group is not None else ""] for row in body]
        self.unclear = self.unclear and (self.unclear, moments.when(self.unclear, first).start)
        self.unused = [name for n, name in enumerate(self.head) if n and n not in (at, until, group) and name]
        self._check()
        self.mark = moments.when(mark, first) or (moments.year(mark) if read is moments.year else None)
        if mark and (not self.mark or (self.mark.unit == "clock") != self.clock):
            raise Stop("setting.invalid", f"{mark!r} is not a {'time' if self.clock else 'date'} to mark", "write it such as " + ("09:30" if self.clock else "2026-03-04"))

    @staticmethod
    def _dated(rows, read):
        """The columns after the first one with dates in most of their cells, so that a wrong one can be named."""
        cells = {n: [row[n] for row in rows[1:] if row[n]] or [rows[0][n]] for n in range(1, len(rows[0]))}
        return [n for n, column in cells.items() if sum(read(cell) is not None for cell in column) > len(column) / 2]

    def _column(self, name):
        names = [heading.casefold() for heading in self.head]
        if str(name).strip().casefold() not in names:
            raise Stop("setting.invalid", f"there is no column {str(name).strip()!r}", "columns in this table: " + ", ".join(filter(None, self.head)))
        return names.index(str(name).strip().casefold())

    def _check(self):
        cells = [moment for row in self.rows for moment in row[1:3] if moment]
        clocks = [moment.unit == "clock" for moment in cells]
        if any(clocks) and not all(clocks):
            raise Stop("table.mixed-dates", "some cells have only a time and others a date", "write the date in all of them, such as 2026-03-04 09:30")
        self.clock = all(clocks)
        # A spreadsheet often writes a plain date as 2026-03-04 00:00:00.
        times = [moment for moment in cells if moment.unit == "time"]
        if times and not any(moment.start.hour or moment.start.minute for moment in times):
            for moment in times:
                moment.end, moment.unit = moment.start + datetime.timedelta(days=1), "day"
        for row in self.rows:
            name, start, end, _ = row
            if end and end.end < start.start and self.clock:            # a party from 22:00 to 01:00
                end.start = end.end = end.end + datetime.timedelta(days=1)
            if end and (end.end < start.start or end.start < start.start and end.unit == start.unit):
                raise Stop("table.ends-early", f"{name or 'a row'!r} ends before it starts", "correct its dates" + (
                    ", or say how they are written with dates: day-month or month-day" if self.unclear else ""))


def _short(moment, last=False):
    """How a date is written next to a bar, as (what is left out when both ends share it, the rest)."""
    if moment.unit == "clock":
        return "", ("24:00" if last and moment.start.time() == datetime.time() else f"{moment.start:%H:%M}")
    if moment.unit == "year":
        return "", str(moment.start.year)
    day = f"{moment.start.day} {moment.start:%b}" if moment.unit != "month" else f"{moment.start:%b}"
    return (f"{day} ", f"{moment.start:%H:%M}") if moment.unit == "time" else ("", day)


def between(start, end, years):
    """4 to 6 March as '4 Mar' or '4\u20136 Mar', with the year when the timeline covers more than one."""
    def year(moment):
        return f" {moment.start.year}" if years and moment.unit in ("day", "month", "time") else ""

    if end is None or end.unit == start.unit and end.start == start.start:
        return "".join(_short(start)) + year(start)
    (day, left), (last_day, right) = _short(start), _short(end, True)
    if start.unit == end.unit == "day" and (start.start.year, start.start.month) == (end.start.year, end.start.month):
        return f"{start.start.day}\u2013{right}{year(end)}"
    if start.unit == end.unit == "time" and start.start.date() == end.start.date():
        return f"{day.strip()}{year(start)} {left}\u2013{right}"
    same = start.start.year == end.start.year
    return f"{day}{left}{'' if same else year(start)}\u2013{last_day}{right}{year(end)}"


class Marks(ticker.Formatter):
    """Dates below the axis, each with its month. The year, or the day of a time, stands below where it changes."""

    def __init__(self, clock):
        self.clock = clock

    def __call__(self, value, _=None):
        return ""

    def format_ticks(self, values):
        first, last = sorted(self.axis.get_view_interval())
        days, texts, before = [dates.num2date(value) for value in values], [], None
        times = any(day.hour or day.minute for day in days)
        months = all(day.day == 1 for day in days) and not times
        years = months and all(day.month == 1 for day in days)
        for value, day in zip(values, days):
            if self.clock or years:
                texts.append(f"{day:%H:%M}" if self.clock else str(day.year))
                continue
            text = f"{day:%H:%M}" if times else f"{day:%b}" if months else f"{day.day} {day:%b}"
            below = f"{day.day} {day:%b %Y}" if times else str(day.year)
            shown = first <= value <= last
            texts.append(f"{text}\n{below}" if shown and below != before else text)
            before = below if shown else before
        return texts


class Timeline(chart.Chart):
    kind = "timeline"

    def __init__(self, plan, settings, font=None):
        self.plan, self.highlight = plan, ""
        self.rows = sorted(plan.rows, key=lambda row: row[1].start) if settings.get("order") == "start" else plan.rows
        self.names = list(dict.fromkeys(row[3] for row in plan.rows))
        self.series = self.names                    # one colour for each group
        if len(self.names) > len(chart.THEMES["light"]["colours"]):
            raise Stop("table.too-many-groups", f"{len(self.names)} groups cannot be told apart by colour",
                       f"use at most {len(chart.THEMES['light']['colours'])}")
        self._look({**settings, "height": settings.get("height") or 540})
        self.colours = self._colours(str(settings.get("colors", "")))
        self.written = settings.get("values", "auto") == "show" or settings.get("values", "auto") == "auto" and len(self.rows) <= FEW
        self.given = int(settings.get("height") or 0)
        self._canvas(font)

    def _names(self, lines):
        return [self._wrap(row[0], self.width * 0.3, lines) for row in self.rows]

    def _marks(self):
        axes = self.axes
        shown = [time for _, start, end, _ in self.rows for time in ((start.start, end.end) if end else (start.middle,))]
        if self.plan.mark:
            shown.append(self.plan.mark.start)
        first, last = min(shown), max(shown)
        span = last - first or datetime.timedelta(hours=1)
        named, self.labels = set(), []

        def label(right, at, text, gap):
            axes.annotate(text, (right, at), (gap, 0), textcoords="offset points", va="center", color=self.theme["soft"], fontsize=self.size * 0.85, zorder=4)
            self.labels.append((right, self._width_of(text, fontsize=self.size * 0.85) + gap + self.size * 0.5))

        for at, (_, start, end, group) in enumerate(self.rows):
            colour = self.colours[self.names.index(group)]
            about = {"color": colour, "zorder": 3, "label": group if group not in named else None}
            named.add(group)
            if end and end.end > start.start:           # the rim keeps an hour in a long year visible
                axes.barh(at, end.end - start.start, THICK, left=start.start, edgecolor=colour, linewidth=1.5, joinstyle="round", **about)
            else:
                axes.scatter([start.middle], [at], s=(self.size * 0.95) ** 2, marker="D", edgecolor=self.theme["paper"], linewidth=1, **about)
            if self.written:
                text = between(start, end, first.year != (last - datetime.timedelta(microseconds=1)).year)
                label(end.end if end else start.middle, at, text, self.size * (0.4 if end else 0.9))
        axes.set_yticks(range(len(self.rows)), self._names(2), color=self.theme["ink"])
        axes.set_ylim(len(self.rows) - 0.4, -1.4 if self.plan.mark else -0.6)
        axes.grid(axis="x", color=self.theme["grid"], linewidth=1)
        axes.set_axisbelow(True)
        self.view = first - span * 0.015, last + span * 0.015
        axes.set_xlim(*self.view)
        self._ticks()
        if self.plan.mark:
            axes.axvline(self.plan.mark.start, color=self.theme["soft"], linewidth=1.5, dashes=(4, 2.7), zorder=2)
            label(self.plan.mark.start, -1, between(self.plan.mark, None, False), self.size * 0.4)

    def _settle(self):
        """Give the rows their height and the dates their room, now that the title and the legend have theirs."""
        axes, count = self.axes, len(self.rows) + bool(self.plan.mark)
        self.figure.canvas.draw()
        if not self.given:
            high = ROOM if any("\n" in name for name in self._names(2)) else ROOM - 0.4
            self.height = min(4000, max(180, round(self.height + self.size * high * count - axes.get_window_extent().height)))
            self.figure.set_size_inches(self.width / 72, self.height / 72)
            self.figure.canvas.draw()
        row = axes.get_window_extent().height / count
        if row < 1.2 * self.size:
            raise Stop("setting.too-small", f"the rows do not fit into a height of {self.height}",
                       "set height to 0, which takes what the rows need" if self.given else "use fewer rows")
        if row < 2.5 * self.size:
            axes.set_yticks(range(len(self.rows)), self._names(1))
        thick = min(THICK, 24 / row)
        for bar in axes.patches:
            bar.set(y=bar.get_y() + (bar.get_height() - thick) / 2, height=thick)
        self.figure.canvas.draw()
        wide, (left, right) = axes.get_window_extent().width, self.view
        for moment, needs in self.labels:
            right = max(right, left + (moment - left) * (wide / max(wide - needs, wide / 3)))
        axes.set_xlim(left, right)
        self._ticks()

    def _ticks(self):
        room = max(3, int(self.width * 0.7 / (self.size * 5)))
        self.axes.xaxis.set_major_locator(dates.AutoDateLocator(minticks=3, maxticks=room))
        self.axes.xaxis.set_major_formatter(Marks(self.plan.clock))


def write(path, settings, out_dir, font=None):
    plan = Plan(path, settings)
    drawn = Timeline(plan, settings, font)
    props = {"rows": len(plan.rows), "groups": len(drawn.names) if drawn.names != [""] else 0, "unused_columns": plan.unused}
    if plan.unclear:
        cell, day = plan.unclear
        props["dates_to_check"] = [f"{cell} was read as {day.day} {day:%B %Y}"]
    return chart.save(drawn, settings, os.path.join(out_dir, "timeline.svg"), props)
