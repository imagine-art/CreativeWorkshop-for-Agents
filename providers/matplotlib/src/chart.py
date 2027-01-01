"""Draw a table as a chart that can be read by everybody.

The colours keep their distance for the common kinds of colour blindness when they are used in this order, so there are
eight of them and no more. Bars start at zero. Letters become outlines, so that the chart looks the same everywhere.
"""
import os
import re
import warnings

import matplotlib
matplotlib.use("svg")
from matplotlib import dates, font_manager, pyplot as plt, ticker  # noqa: E402
import numpy as np  # noqa: E402

from table import SIGNS, Stop, Table  # noqa: E402

THEMES = {
    "light": {"colours": ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"],
              "paper": "#ffffff", "ink": "#191919", "soft": "#666666", "grid": "#e7e7e7", "base": "#c2c2c2", "rest": "#c9cdd2"},
    "dark": {"colours": ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"],
             "paper": "#191919", "ink": "#efefef", "soft": "#9c9c9c", "grid": "#303030", "base": "#474747", "rest": "#55595e"}}
MOST_ROWS = {"column": 60, "bar": 60, "line": 5000, "area": 5000, "scatter": 5000, "pie": 500, "donut": 500}
SLICES = 7                              # parts of a pie before the smallest ones are put together
CLOSE = 3                               # series whose dots may lie anywhere next to each other and still be told apart


def _amount(value, unit="", places=None, short=False):
    """12345.6 as 12,345.6, or 12.3K when it is short, with its unit on the usual side."""
    size, letter = abs(value), ""
    if short:
        for limit, sign in ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "K")):
            if size >= limit:
                size, letter = size / limit, sign
                break
    text = f"{size:,.{2 if places is None else places}f}"
    if places is None and "." in text:
        text = text.rstrip("0").rstrip(".")
    minus = "\u2212" if value < 0 and re.search("[1-9]", text) else ""
    if unit[:1] and unit[0] in SIGNS:
        return f"{minus}{unit}{text}{letter}"
    return f"{minus}{text}{letter}{unit if unit in ('', '%', '°') else ' ' + unit}"


def _enough(values, step):
    """The fewest decimals that keep these numbers within a twentieth of a step."""
    return next((n for n in range(15) if all(abs(v - round(v, n)) <= step / 20 for v in values)), 15)


def _places(values):
    """Decimals that the numbers of a table really have. More than two only if they are needed to tell them apart."""
    marks = sorted({0.0, *values})
    if len(marks) < 2:
        return 0
    usual = next((n for n in (0, 1) if all(abs(v - round(v, n)) < 1e-9 for v in values)), 2)
    return max(usual, _enough(values, min(b - a for a, b in zip(marks, marks[1:]))))


class Ticks(ticker.Formatter):
    """Numbers on an axis, with the decimals that their distance needs."""

    def __init__(self, unit="", short=False):
        self.unit, self.short, self.marks = unit, short, []

    def format_ticks(self, values):
        self.marks = sorted(values)
        return [self(value) for value in values]

    def __call__(self, value, _=None):
        marks = self.marks if len(self.marks) > 1 else [0, abs(value) or 1]
        step = min(b - a for a, b in zip(marks, marks[1:]))

        def scale(v):
            return next((limit for limit in (1e12, 1e9, 1e6, 1e3) if abs(v) >= limit), 1)

        short = self.short and all(_enough([v / scale(v)], step / scale(v)) <= 2 for v in marks)
        size = scale(value) if short else 1
        return _amount(value, self.unit, _enough([value / size], step / size), short)


class Chart:
    def __init__(self, table, settings, font=None):
        self.table, self.unit = table, str(settings.get("unit", "") or table.unit).strip()
        self._look(settings)
        self.stack = settings.get("stack", "none")
        self.values = settings.get("values", "auto")
        self.highlight = str(settings.get("highlight", "")).strip()
        self.names, self.series = list(table.series), [np.array([np.nan if v is None else v for v in s], float) for s in table.series.values()]
        self.kind = self._kind(settings.get("type", "auto"))
        self.colours = self._colours(str(settings.get("colors", "")))
        self._canvas(font)

    def _look(self, settings):
        self.theme = THEMES[settings.get("theme", "light")]
        self.width, self.height = int(settings.get("width", 960)), int(settings.get("height", 540))
        self.size = 9 + min(self.width, self.height) / 100          # letters grow with the picture

    def _canvas(self, font):
        family = ["DejaVu Sans"]
        if font:
            font_manager.fontManager.addfont(font)
            family.insert(0, font_manager.FontProperties(fname=font).get_name())
        plt.rcdefaults()
        plt.rcParams.update({
            "font.family": family, "font.size": self.size, "svg.fonttype": "path", "svg.hashsalt": "chart", "text.parse_math": False,
            "axes.unicode_minus": True, "text.color": self.theme["ink"], "axes.labelcolor": self.theme["soft"],
            "xtick.color": self.theme["soft"], "ytick.color": self.theme["soft"], "axes.edgecolor": self.theme["base"],
            "figure.facecolor": self.theme["paper"], "axes.facecolor": self.theme["paper"]})
        self.figure, self.axes = plt.subplots(figsize=(self.width / 72, self.height / 72), dpi=72, layout="constrained")
        pad = self.size / 72
        self.figure.get_layout_engine().set(w_pad=pad, h_pad=pad)

    # ------------------------------------------------------------ choices

    def _kind(self, kind):
        rows, longest = len(self.table.names), max(map(len, self.table.names))
        if kind == "auto":
            ordered = self.table.axis is not None and all(a < b for a, b in zip(self.table.axis, self.table.axis[1:]))
            if ordered and rows > 2:
                kind = "line"
            else:
                kind = "bar" if rows > 12 or longest * rows * self.size * 0.6 > 1.6 * self.width else "column"
        if rows > MOST_ROWS[kind]:
            raise Stop("table.too-long", f"{rows} rows are too many for a {kind} chart", f"use at most {MOST_ROWS[kind]} rows, or type: line")
        if kind == "scatter" and self.table.axis is None:
            raise Stop("table.no-axis", "a scatter chart needs numbers or dates in the first column", "put the values for the horizontal axis first")
        together = kind in ("pie", "donut") or self.stack != "none" and kind in ("bar", "column", "area")
        if together and any((s < 0).any() for s in self.series):
            raise Stop("table.negative", "parts of a whole cannot be negative", "use stack: none, or type: column")
        if kind in ("pie", "donut"):
            if len(self.series) > 1:
                raise Stop("table.too-many-series", f"a {kind} shows one column of numbers, and this table has {len(self.series)}",
                           "name one with columns, or use type: column with stack: share")
            if not np.nansum(self.series[0]) > 0:
                raise Stop("table.empty", "all parts are zero", "add numbers above zero")
        limit = CLOSE if kind == "scatter" else len(THEMES["light"]["colours"])
        if len(self.series) > limit:
            raise Stop("table.too-many-series", f"{len(self.series)} series cannot be told apart in one {kind} chart",
                       f"choose at most {limit} with columns, such as: {', '.join(self.names[:2])}")
        return kind

    def _colours(self, wanted):
        count = len(self.table.names) if self.kind in ("pie", "donut") else len(self.series)
        colours = [c.strip() for c in wanted.split(",") if c.strip()]
        for colour in colours:
            if not matplotlib.colors.is_color_like(colour):
                raise Stop("setting.invalid", f"{colour!r} is not a colour", "use colours such as #1d4ed8,#f59e0b")
        own = len(colours)
        colours += [c for c in self.theme["colours"] if c not in colours]
        self.marked = None
        if self.highlight:
            names = self.names if len(self.series) > 1 else self.table.names
            found = [i for i, name in enumerate(names) if name.strip().casefold() == self.highlight.casefold()]
            if not found or len(self.series) == 1 and self.kind in ("line", "area", "scatter"):
                raise Stop("setting.invalid", f"there is nothing called {self.highlight!r} to highlight", "use one of: " + ", ".join(filter(None, names[:8])))
            self.marked = found[0]
            return [colours[0] if i == self.marked else self.theme["rest"] for i in range(max(count, len(names)))]
        if own and own < min(count, SLICES + 1) and own > 1:
            raise Stop("setting.invalid", f"{own} colours for {count} parts", "give one colour for each, or a single one to start with")
        return colours

    # ------------------------------------------------------------ drawing

    def _width_of(self, text, **style):
        drawn = self.figure.text(0, 0, text, **style)
        width = drawn.get_window_extent().width
        drawn.remove()
        return width

    def _wrap(self, text, room, most=3, **style):
        """The text in lines that fit, the last one shortened when there would be too many."""
        lines = [""]
        for word in text.split():
            longer = f"{lines[-1]} {word}".strip()
            if lines[-1] and self._width_of(longer, **style) > room:
                lines.append(word)
            else:
                lines[-1] = longer
        cut = len(lines) > most
        lines = lines[:most]
        for i, line in enumerate(lines):
            short = line
            while len(short) > 1 and self._width_of(short + ("…" if short != line or cut and i == most - 1 else ""), **style) > room:
                short = short[:-1]
            lines[i] = short.rstrip() + ("…" if short != line or cut and i == most - 1 else "")
        return "\n".join(lines)

    def _bars(self, across):
        axes, count = self.axes, len(self.table.names)
        at, stacked = np.arange(count), self.stack != "none" and len(self.series) > 1
        slot = (self.height if across else self.width) * 0.8 / count
        thick = min(0.72, 72 * max(1, 1 if stacked else len(self.series)) / slot)
        thick = thick if stacked else thick / len(self.series)
        draw = axes.barh if across else axes.bar
        gap = {"edgecolor": self.theme["paper"], "linewidth": 1.5 if slot * thick > 6 else 0}
        base, values = np.zeros(count), self._shares() if stacked else self.series
        for i, series in enumerate(values):
            place = at if stacked else at + (i - (len(values) - 1) / 2) * thick
            colour = [self.colours[n] for n in at] if self.marked is not None and len(self.series) == 1 else self.colours[i]
            drawn = draw(place, np.nan_to_num(series), thick, **({"left": base} if across else {"bottom": base}), color=colour, label=self.names[i], **gap)
            if stacked:
                if self._show_values(count * len(values)):
                    self._label_inside(drawn, across, series)
                base = base + np.nan_to_num(series)
            elif self._show_values(count * len(values)):
                labels = ["" if np.isnan(v) else self._label(v) for v in series]
                axes.bar_label(drawn, labels, padding=3, fontsize=self.size * 0.85, color=self.theme["ink"])
        (axes.axvline if across else axes.axhline)(0, color=self.theme["base"], linewidth=1, zorder=3)
        if across:
            names = [self._wrap(name, self.width * 0.3, 2) for name in self.table.names]
            axes.set_yticks(at, names, color=self.theme["ink"])
            axes.invert_yaxis()
            axes.set_ylim(count - 0.4, -0.6)
        else:
            names = [self._wrap(name, slot * 0.95, 3) for name in self.table.names]
            if any("…" in name for name in names):
                names = [self._wrap(name, self.height * 0.3, 1) for name in self.table.names]
                axes.set_xticks(at, names, rotation=40, ha="right", rotation_mode="anchor", color=self.theme["ink"])
            else:
                axes.set_xticks(at, names, color=self.theme["ink"])
            axes.set_xlim(-0.6, count - 0.4)
        axes.margins(**{"x" if across else "y": 0.1 if self._show_values(count * len(values)) and not stacked else 0.04})
        self._value_axis(axes.xaxis if across else axes.yaxis)

    def _label_inside(self, drawn, across, series):
        """The numbers of a stacked bar, left out where a part is too small for them."""
        total = np.nansum(self._shares(), axis=0).max()
        for bar, value in zip(drawn, series):
            text = _amount(value, "%", 0) if self.stack == "share" else self._label(value)
            long, high = (0.75 * v / total * abs(value) for v in (self.width, self.height))
            thick = (bar.get_height() * self.height if across else bar.get_width() * self.width) * 0.7 / len(self.table.names)
            wide = self._width_of(text, fontsize=self.size * 0.85) + self.size * 0.6
            if np.isnan(value) or not value or (wide > long or self.size * 1.2 > thick if across else wide > thick or self.size * 1.2 > high):
                continue
            red, green, blue = matplotlib.colors.to_rgb(bar.get_facecolor())
            ink = "#0b0b0b" if 0.299 * red + 0.587 * green + 0.114 * blue > 0.6 else "#ffffff"
            self.axes.text(bar.get_x() + bar.get_width() / 2, bar.get_y() + bar.get_height() / 2, text, ha="center", va="center",
                           fontsize=self.size * 0.85, color=ink)

    def _shares(self):
        if self.stack != "share":
            return self.series
        total = np.nansum(self.series, axis=0)
        return [100 * np.divide(np.nan_to_num(s), total, out=np.zeros(len(total)), where=total > 0) for s in self.series]

    def _label(self, value):
        return _amount(value, self.unit, _places([v for s in self.series for v in s[~np.isnan(s)]]))

    def _show_values(self, marks):
        return self.values == "show" or self.values == "auto" and marks <= 12

    def _value_axis(self, axis):
        share = self.stack == "share" and len(self.series) > 1 and self.kind in ("bar", "column", "area")
        limit = max(map(abs, axis.get_view_interval()))
        axis.set_major_locator(ticker.MaxNLocator(5, steps=[1, 2, 2.5, 5, 10]))
        axis.set_major_formatter(Ticks("%" if share else self.unit, limit >= 10000))
        self.axes.grid(axis=axis.axis_name, color=self.theme["grid"], linewidth=1)
        self.axes.set_axisbelow(True)

    def _lines(self):
        axes, where = self.axes, self.table.axis
        named = where is None
        order = np.arange(len(self.table.names)) if named else np.argsort(np.array(where, dtype=object if self.table.dates else float), kind="stable")
        at = np.arange(len(order)) if named else [where[i] for i in order]
        together = self.kind == "area" and self.stack != "none" and len(self.series) > 1
        if together:
            values = [np.nan_to_num(s)[order] for s in self._shares()]
            axes.stackplot(at, *values, colors=self.colours, labels=self.names, edgecolor=self.theme["paper"], linewidth=1.5)
        else:
            for i in sorted(range(len(self.series)), key=lambda i: i == self.marked):
                series, colour = self.series[i][order], self.colours[i]
                if self.kind == "scatter":
                    axes.scatter(at, series, s=self.size * 4, color=colour, edgecolor=self.theme["paper"], linewidth=1, label=self.names[i], zorder=3)
                    continue
                alone = ~np.isnan(series) & np.isnan(np.r_[np.nan, series[:-1]]) & np.isnan(np.r_[series[1:], np.nan])
                axes.plot(at, series, color=colour, linewidth=max(2, self.size / 6), solid_capstyle="round", solid_joinstyle="round", label=self.names[i], zorder=3)
                if alone.any():         # a value between two gaps has no line
                    axes.plot([a for a, on in zip(at, alone) if on], series[alone], "o", color=colour, markersize=self.size / 2, zorder=3)
                if self.kind == "area":
                    axes.fill_between(at, series, color=colour, alpha=0.12, linewidth=0)
        if self.kind == "area":
            axes.axhline(0, color=self.theme["base"], linewidth=1)
        if together:
            axes.set_ylim(0, 100 if self.stack == "share" else None)
        axes.margins(x=0.03 if self.kind == "scatter" else 0.01)
        if named:
            step = max(1, -(-len(at) // max(2, int(self.width / (self.size * 7)))))
            axes.set_xticks(at[::step], [self._wrap(self.table.names[i], self.width * 0.8 / (len(at) / step), 2) for i in at[::step]])
        elif self.table.dates:
            finder = dates.AutoDateLocator(maxticks=max(3, int(self.width / (self.size * 8))))
            axes.xaxis.set_major_locator(finder)
            axes.xaxis.set_major_formatter(dates.ConciseDateFormatter(finder, show_offset=len({d.year for d in where}) == 1))
        else:
            whole = all(v == int(v) for v in where)
            axes.xaxis.set_major_locator(ticker.MaxNLocator(8, integer=whole))
            years = whole and 1000 <= min(where) and max(where) <= 2999
            axes.xaxis.set_major_formatter((lambda v, _: str(int(v))) if years else Ticks())
        self._value_axis(axes.yaxis)

    def _pie(self):
        values = np.nan_to_num(self.series[0])
        parts = [(n, v, i) for i, (n, v) in enumerate(zip(self.table.names, values)) if v > 0]
        if len(parts) > SLICES + 1:
            keep = {i for _, _, i in sorted(parts, key=lambda p: (-p[1], p[2]))[:SLICES]} | ({self.marked} if self.marked is not None else set())
            rest = [p for p in parts if p[2] not in keep]
            parts = [p for p in parts if p[2] in keep] + [(f"Other ({len(rest)})", sum(p[1] for p in rest), None)]
        colours = [self.theme["rest"] if i is None else self.colours[i if self.marked is not None else n] for n, (_, _, i) in enumerate(parts)]
        total = values.sum()
        ring = 0.42 if self.kind == "donut" else 1
        wedges = self.axes.pie([v for _, v, _ in parts], colors=colours, startangle=90, counterclock=False, radius=1,
                               wedgeprops={"width": ring, "edgecolor": self.theme["paper"], "linewidth": 2})[0]
        if self.values != "hide":
            names = [f"{name}  {'<0.1%' if v / total < 0.0005 else _amount(100 * v / total, '%', 0 if v / total >= 0.095 or v / total * 100 % 1 == 0 else 1)}" for name, v, _ in parts]
        else:
            names = [name for name, _, _ in parts]
        self.axes.legend(wedges, [self._wrap(n, self.width * 0.4, 2) for n in names], loc="center left", bbox_to_anchor=(1.05, 0.5),
                         frameon=False, handlelength=0.9, handleheight=0.9, labelspacing=0.8)
        if self.kind == "donut" and self.values != "hide":
            self.axes.text(0, 0, self._label(total), ha="center", va="center", fontsize=self.size * 1.7, fontweight="bold")

    def _marks(self):
        {"bar": lambda: self._bars(True), "column": lambda: self._bars(False), "pie": self._pie, "donut": self._pie}.get(self.kind, self._lines)()

    def _settle(self):
        """Last changes, when everything is in its place."""

    def draw(self, title, note, transparent, out):
        with warnings.catch_warnings(record=True) as heard:
            warnings.simplefilter("always")
            self._marks()
            self.axes.tick_params(length=0)
            for side in self.axes.spines.values():
                side.set_visible(False)
            edge = self.size / self.width
            if title:
                style = {"fontsize": self.size * 1.45, "fontweight": "bold"}
                self.figure.suptitle(self._wrap(title, self.width - 2.5 * self.size, 3, **style), x=edge, ha="left", **style)
            if note:
                self.figure.supxlabel(self._wrap(note, self.width - 2.5 * self.size, 3, fontsize=self.size * 0.8), x=edge, ha="left",
                                      fontsize=self.size * 0.8, color=self.theme["soft"])
            if len(self.series) > 1:
                self._legend()
            self._settle()
            self.figure.savefig(out, format="svg", transparent=transparent, metadata={"Title": title or "Chart", "Date": None, "Creator": None})
        plt.close(self.figure)
        for warning in heard:
            missing = re.search(r"Glyph (\d+)", str(warning.message))
            if missing:
                raise Stop("font.missing-letter", f"the font has no {chr(int(missing[1]))!r}", "give a font that has this letter as the font input")
            if "layout not applied" in str(warning.message):
                raise Stop("setting.too-small", f"{self.width} x {self.height} is too small for these names", "choose a larger width and height")

    def _legend(self):
        handles, names = self.axes.get_legend_handles_labels()
        pairs = sorted(zip(names, handles), key=lambda pair: self.names.index(pair[0]))
        names = [self._wrap(name, self.width * 0.4, 1) for name, _ in pairs]
        widest = max(self._width_of(name) for name in names) + 3.4 * self.size
        columns = max(1, min(len(names), int((self.width - 2 * self.size) // widest)))
        rows = -(-len(names) // columns)
        order = [row * columns + column for column in range(columns) for row in range(rows) if row * columns + column < len(names)]
        self.axes.legend([pairs[i][1] for i in order], [names[i] for i in order], loc="lower left", bbox_to_anchor=(0, 1.01), ncols=columns, frameon=False,
                         handlelength=1.1, handleheight=0.8, columnspacing=1.6, borderaxespad=0, borderpad=0.3)


def save(chart, settings, out, props):
    title = str(settings.get("title", "")).strip()
    chart.draw(title, str(settings.get("note", "")).strip(), settings.get("background", "solid") == "transparent", out)
    with open(out, encoding="utf-8") as f:
        svg = f.read()
    # One unit of the drawing is one pixel, and not one point.
    svg = re.sub(r'(<svg [^>]*?)width="([\d.]+)pt"', r'\1width="\2"', svg.replace(f'height="{chart.height}pt"', f'height="{chart.height}"', 1), count=1)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write(svg)
    return {"vector": {"path": out, "format": "svg", "props": {"width": chart.width, "height": chart.height, **props}}}


def write(path, settings, out_dir, font=None):
    table = Table(path, str(settings.get("columns", "")))
    chart = Chart(table, settings, font)
    props = {"type": chart.kind, "rows": len(table.names), "series": len(chart.series),
             "skipped_columns": table.skipped}
    if table.unsure:
        props["numbers_to_check"] = [f"{cell} was read as {value:.15g}" for cell, value in table.unsure.items()]
    return save(chart, settings, os.path.join(out_dir, "chart.svg"), props)
