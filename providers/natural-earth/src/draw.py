"""Colour the countries or states of a map by the numbers or words of a table."""
import bisect
import math
import os
import re
import unicodedata
from xml.sax.saxutils import escape, quoteattr

import geometry
import places
from letters import Writer
from stop import Stop
from table import EMPTY, NUMBER, decimal_comma, number, rows_of, sign_of

THEMES = {"light": {"paper": "#ffffff", "ink": "#191919", "soft": "#5f6368", "land": "#e9ebee", "low": "#b5d2f3", "high": "#0b3a75", "middle": "#eeeeee", "minus": "#8f2d0a"},
          "dark": {"paper": "#17191c", "ink": "#efefef", "soft": "#a9adb3", "land": "#3a3f46", "low": "#1d4472", "high": "#c4e0ff", "middle": "#5b5f66", "minus": "#ffb48f"}}
WORDS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
HEADINGS = set("country countries nation nations land lander pays pais paises paese paesi ulke negara kraj страна країна χωρα ملک دولة بلد देश 国 国家 國家 国名 국가 나라 "
               "state states province provinces region regions territory area entity economy location geo geography place places name names code iso iso2 iso3".split())
NAMES = {"usa": "the United States", "middle-east": "the Middle East", "world": "the world"}


def _colour(value):
    found = re.fullmatch(r"#?([0-9a-fA-F]{3}|[0-9a-fA-F]{6})", value.strip())
    if not found:
        raise Stop("setting.invalid", f"{value.strip()!r} is not a colour", "use hex colours such as #1d4ed8,#f59e0b")
    short = found[1].lower()
    return "#" + ("".join(c * 2 for c in short) if len(short) == 3 else short)


def _mix(one, other, share):
    return "#" + "".join(f"{round(int(one[i:i + 2], 16) * (1 - share) + int(other[i:i + 2], 16) * share):02x}" for i in (1, 3, 5))


def _light(colour):
    return sum(int(colour[i:i + 2], 16) * weight for i, weight in ((1, 0.299), (3, 0.587), (5, 0.114))) > 140


def said(value, unit, step=0):
    """1234567 as 1.23M, or with more digits when a neighbour is only a step away."""
    for limit, tail in ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1, "")):
        size = abs(value) / limit
        if size < 1 and limit > 1:
            continue
        places = 0 if size >= 1000 or size == round(size) else 2 - math.floor(math.log10(size))
        while step and places < 15 and abs(round(size, places) - size) * limit > step / 20:
            places += 1
        if places <= 3 or limit == 1:           # 1,234,001 and not 1.234001M
            break
    text = f"{size:,.{places}f}"
    text = text.rstrip("0").rstrip(".") if "." in text else text
    text = f"−{text}{tail}" if value < 0 else text + tail
    if unit and unit in "$€£¥₹₩₽₺₨":
        return text.replace("−", "−" + unit, 1) if value < 0 else unit + text
    return text + ("%" if unit == "%" else " " + unit if unit else "")


class Data:
    """What the table says about each place."""

    def __init__(self, path, settings):
        rows, separator = rows_of(path)
        region = settings.get("region", "auto")
        lists = {}
        if region == "auto" or region not in places.STATES:
            lists["countries"] = places.countries()
        if region == "auto" or region in places.STATES:
            for place in places.states():
                name = next((name for name, code in places.STATES.items() if code == place.country), None)
                if name and region in ("auto", name):
                    lists.setdefault(name, []).append(place)
        best = None
        for name, members in lists.items():
            names = places.directory(members)
            for column in range(len(rows[0])):
                score = len({names[key] for key in (places.plain(row[column]) for row in rows) if key in names})
                if best is None or score > best[0]:
                    best = score, name, column, names
        score, self.kind, column, self.names = best
        if not score:
            raise Stop("map.no-places", "no column has names of countries" + ("" if region == "auto" else f" or states for {region}"),
                       "write the name or the code of a country or state on each line, such as: France,68")
        self.members = lists[self.kind]
        wanted = str(settings.get("column", "")).strip()
        head = rows[0] if _is_heading(rows, column, self.names, wanted) else None
        body = rows[1:] if head else rows
        self.values, self.heading, self.unit, self.words = {}, "", "", False
        cells = self._column(head, body, column, wanted)
        self.unsure = ""                        # a number that could be read in two ways, and how it was read
        if cells:
            shaped = sum(bool(NUMBER.match(cell)) for cell in cells) > sum(cell.lower() not in EMPTY for cell in cells) / 2
            comma, unsure = decimal_comma(cells if shaped else [], [cell for row in rows for cell in row], separator, self.heading)
            try:
                read = [number(cell, comma) for cell in cells]
                if not any(value is not None for value in read):
                    raise Stop("table.no-values", f"the column {self.heading!r} is empty", "choose another one with column")
                self.unit = sign_of(cells)
                self.unsure = f"{unsure} was read as {number(unsure, comma):.15g}" if unsure else ""
            except ValueError as exc:
                numbers = [cell for cell in cells if _is_number(cell, comma)]
                if len(numbers) > len(cells) / 2:
                    raise Stop("table.not-numbers", f"the column {self.heading!r} holds {str(exc)!r}, which is not a number", "correct the cell or leave it empty") from exc
                read, self.words = [cell or None for cell in cells], True
        else:
            read = [True] * len(body)
        self.unknown, self.said = [], {}
        for row, value in zip(body, read):
            name = row[column]
            place = self.names.get(places.plain(name))
            if place is None:
                if name:
                    self.unknown.append(name)
            elif value is not None:
                if self.values.get(place, value) != value:
                    raise Stop("map.twice", f"{name} is in the table more than once, with different values", "keep one line for each place, such as those of one year")
                self.values[place], self.said[place] = value, name
        if self.unknown and settings.get("unknown", "stop") == "stop":
            hints = [(name, places.near(name, self.names)) for name in self.unknown]
            listed = ", ".join(f"{name!r}" + (f" (is it {hint}?)" if hint else "") for name, hint in hints[:6])
            raise Stop("map.unknown-place", f"these are not on the map: {listed}" + (f" and {len(hints) - 6} more" if len(hints) > 6 else ""),
                       "correct the names, or leave them out with unknown: skip"
                       + (". If the first line is the heading, call its first cell country" if not head and rows[0][column] in self.unknown else ""))
        if not self.values:
            raise Stop("table.no-values", "no place in the table has a value", "check the column with the values")

    def _column(self, head, body, taken, wanted):
        """The cells to colour by, or None for a list of names alone."""
        if wanted:
            at = next((i for i, name in enumerate(head or []) if name.casefold() == wanted.casefold()), None)
            if at is None:
                raise Stop("setting.invalid", f"there is no column {wanted!r}", "columns in this table: " + ", ".join(filter(None, head or ["none have a heading"])))
        else:
            # Another name or code of the place, as in many downloads, is not a value.
            order = [*range(taken + 1, len(body[0])), *range(taken)] if body else []
            at = next((i for i in order if any(row[i] for row in body)
                       and sum(places.plain(row[i]) in self.names for row in body) < max(1, len(body) / 2)), None)
            if at is None:
                return None
        self.heading = head[at] if head else ""
        return [row[at] for row in body]


def _is_heading(rows, column, names, wanted):
    """Whether the first line is the heading. If it could also be a line with a misspelled place, it is not, so that no line is lost."""
    first = rows[0]
    if places.plain(first[column]) in names:
        return False
    others = [i for i, cell in enumerate(first) if i != column and cell]
    if wanted and any(first[i].casefold() == wanted.casefold() for i in others):
        return True
    if any(NUMBER.match(first[i]) and not re.fullmatch(r"(1[89]|20)\d\d", first[i]) for i in others):
        return False
    if not first[column] or HEADINGS.intersection(re.split(r"[\W_]+", _bare(first[column]))):
        return True
    if places.near(first[column], names):
        return False
    # Words above a column of numbers are a heading.
    for i in others:
        below = [row[i] for row in rows[1:] if row[i].lower() not in EMPTY]
        if first[i].lower() not in EMPTY and not NUMBER.match(first[i]) and below and sum(bool(NUMBER.match(cell)) for cell in below) > len(below) / 2:
            return True
    return False


def _bare(words):
    """Small letters without accents."""
    return "".join(c for c in unicodedata.normalize("NFD", words.casefold()) if not unicodedata.combining(c))


def _is_number(cell, comma):
    try:
        return number(cell, comma) is not None
    except ValueError:
        return False


def _nice(value, spread):
    """A round number near this one."""
    if not value or not spread:
        return value
    step = 10 ** math.floor(math.log10(spread))
    return float(f"{round(value / step * 2) / 2 * step:.12g}")


def _parting(value, ranked, slack):
    """A round number near this one that leaves nearly as many of the ranked numbers below."""
    below, near = bisect.bisect_left(ranked, value), abs(value) / 4
    for _ in range(14):
        found = _nice(value, near)
        if abs(bisect.bisect_left(ranked, found) - below) <= slack:
            return found
        near /= 10
    return value


def limits(values, wanted, steps):
    """The numbers between the colours."""
    low, high = min(values), max(values)
    if wanted.strip() not in ("auto", "even", ""):
        try:
            found = sorted({number(part.strip()) for part in wanted.split(",")})
        except (ValueError, TypeError) as exc:
            raise Stop("setting.invalid", f"breaks has {wanted!r}", "write numbers with commas, such as 10,50,100, or auto or even") from exc
        return found
    if low == high:
        return []
    if wanted.strip() == "even":
        exact = [low + (high - low) * i / steps for i in range(1, steps)]
        near = (high - low) / steps / 4
        found = {_nice(value, near) for value in exact}
    else:                                       # as many places in each colour, so that one giant does not hide all differences
        ranked = sorted(values)
        if ranked[(len(ranked) - 1) // steps] == ranked[(len(ranked) - 1) * (steps - 1) // steps]:
            ranked = sorted(set(values))        # most are the same, such as zero
        found = set()
        for i in range(1, steps):
            at = (len(ranked) - 1) * i / steps
            value = ranked[int(at)] + (ranked[min(int(at) + 1, len(ranked) - 1)] - ranked[int(at)]) * (at % 1)
            found.add(_parting(value, ranked, len(ranked) / steps / 4))
    if low < 0 < high:
        near = min(found, key=abs, default=None)
        if len(found) > 1 or near is None:
            found.discard(near)
        found.add(0)
    return sorted(value for value in found if low < value <= high)


def ramp(count, cuts, colours, theme):
    """Light to dark in one colour. Numbers below and above zero run in two colours from a grey middle."""
    if 0 in cuts and count > 1:
        below, above = cuts.index(0) + 1, count - cuts.index(0) - 1
        minus, plus = (colours + [theme["high"]])[:2] if colours else (theme["minus"], theme["high"])
        return ([_mix(theme["middle"], minus, 0.25 + 0.75 * (below - i) / below) for i in range(below)]
                + [_mix(theme["middle"], plus, 0.25 + 0.75 * (i + 1) / above) for i in range(above)])
    if colours:
        low, high = (colours[0], colours[1]) if len(colours) > 1 else (_mix(theme["paper"], colours[0], 0.2), colours[0])
    else:
        low, high = theme["low"], theme["high"]
    return [_mix(low, high, i / (count - 1) if count > 1 else 0.65) for i in range(count)]


class Map:
    def __init__(self, data, settings, font):
        self.data, self.settings = data, settings
        self.theme = THEMES[settings.get("theme", "light")]
        self.width = int(settings.get("width", 1200))
        self.small = self.width / 75
        self.writer = Writer(font)
        self.parts = []

    def text(self, words, x, y, size, colour, weight=400, middle=False, halo=None):
        width, path = self.writer.write(words, size, weight)
        if path:
            edge = f' stroke="{halo}" stroke-width="{size * 0.32:.2f}" stroke-linejoin="round" paint-order="stroke"' if halo else ""
            self.parts.append(f'<path fill="{colour}"{edge} transform="translate({x - (width / 2 if middle else 0):.2f} {y:.2f})" d="{path}"/>')
        return width

    def lines(self, words, size, weight=400):
        """Words in lines that fit."""
        room, out = self.width - 2 * self.edge, []
        for word in words.split():
            if out and self.writer.write(out[-1] + " " + word, size, weight)[0] <= room:
                out[-1] += " " + word
            else:
                out.append(word)
        return out

    def colours(self):
        """({place: colour}, [(colour, words for the legend)])"""
        chosen = [_colour(part) for part in str(self.settings.get("colors", "")).split(",") if part.strip()]
        values = self.data.values
        if self.data.words:
            kinds = list(dict.fromkeys(values.values()))
            colours = chosen or WORDS
            if len(kinds) > len(colours):
                raise Stop("map.many-kinds", f"the table has {len(kinds)} different words, and there are {len(colours)} colours",
                           "use fewer words, or choose a column with numbers with column")
            legend = dict(zip(kinds, colours))
            return {place: legend[value] for place, value in values.items()}, [(colour, kind) for kind, colour in legend.items()]
        if all(value is True for value in values.values()):
            colour = chosen[0] if chosen else WORDS[0]
            return dict.fromkeys(values, colour), []
        shown = [value for place, value in values.items() if place in self.shown]
        breaks, steps, single = str(self.settings.get("breaks", "auto")), int(self.settings.get("steps", 5)), sorted(set(shown))
        exact = len(single) <= steps and breaks.strip() in ("auto", "")         # few numbers, such as marks from 1 to 5
        cuts = single[1:] if exact else limits(shown, breaks, steps)
        scale = ramp(len(cuts) + 1, cuts, chosen, self.theme)
        filled = {place: scale[sum(value >= cut for cut in cuts)] for place, value in values.items()}
        unit = str(self.settings.get("unit", "")).strip() or self.data.unit
        if not cuts:
            return filled, [(scale[0], said(shown[0], unit) if len(single) == 1 else f"{self.value_said(single[0])} to {self.value_said(single[-1])}")]
        marks = single if exact else sorted({single[0], *cuts, single[-1]})
        step = min(b - a for a, b in zip(marks, marks[1:]))
        if exact:
            return filled, [(colour, said(value, unit, step)) for colour, value in zip(scale, single)]
        edges = [said(cut, unit, step) for cut in cuts]
        names = ["under " + edges[0]] + [f"{a} to {b}" for a, b in zip(edges, edges[1:])] + [edges[-1] + " and more"]
        return filled, list(zip(scale, names))

    def region(self):
        """(name, places to draw, projection, what it shows)"""
        wanted, data = self.settings.get("region", "auto"), self.data
        if data.kind != "countries":
            if data.kind == "usa":
                project = geometry.usa()
            else:
                lon = sorted(place.label[0] for place in data.members)
                lat = sorted(place.label[1] for place in data.members)
                project = geometry.around((lon[0] + lon[-1]) / 2, (lat[0] + lat[-1]) / 2)
            shapes = [[project(*point[:2]) for point in polygon[0]] for place in data.members for polygon in place.polygons if data.kind != "usa" or len(polygon[0]) > 8]
            return data.kind, data.members, project, geometry.bounds(shapes)
        if wanted == "auto":
            wanted = next((name for name in geometry.VIEWS if all(self.on_view(place, name) for place in data.values)), "world")
        if wanted == "world":
            project = geometry.world
            members = [place for place in data.members if place.continent != "Antarctica" or place in data.values]
            south = -84 if len(members) == len(data.members) else -56
            left, right = project(-180, 0)[0], project(180, 0)[0]
            return wanted, members, project, (left, project(0, 83.7)[1], right, project(0, south)[1])
        centre, box = geometry.VIEWS[wanted]
        project = geometry.around(*centre)
        return wanted, data.members, project, geometry.frame(project, box)

    def on_view(self, place, view):
        """Whether the middle of a place is on this map. Russia also belongs to a map of Europe that shows its west."""
        if view == "europe" and place.code == "RU":
            return len(self.data.values) > 1
        project = geometry.around(*geometry.VIEWS[view][0])
        left, top, right, bottom = geometry.frame(project, geometry.VIEWS[view][1])
        spot = project(*place.label)
        return spot is not None and left <= spot[0] <= right and top <= spot[1] <= bottom

    def draw(self):
        theme, small, data = self.theme, self.small, self.data
        self.edge = edge = round(self.width / 40)
        name, members, project, (left, top, right, bottom) = self.region()
        k = (self.width - 2 * edge) / (right - left)
        tall = (bottom - top) * k
        if tall > self.width * 1.1:                             # Africa and South America are taller than wide
            k *= self.width * 1.1 / tall
        across, down = (right - left) * k, (bottom - top) * k
        shapes = {}
        for place in members:
            polygons = []
            for polygon in place.polygons:
                rings = []
                for i, ring in enumerate(polygon):
                    points = [project(*point[:2]) for point in ring]
                    if None in points:
                        break
                    points = [((x - left) * k, (y - top) * k) for x, y in points]
                    points = geometry.clip(points, across, down, 0 if name != "world" and data.kind == "countries" else 4)
                    points = geometry.thin(points) if points else []
                    if points:
                        rings.append(points)
                    elif i == 0:
                        break
                if rings:
                    polygons.append(rings)
            spot = project(*place.label)
            spot = ((spot[0] - left) * k, (spot[1] - top) * k) if spot else (-1, -1)
            inside = 0 <= spot[0] <= across and 0 <= spot[1] <= down
            if polygons or inside:
                shapes[place] = polygons, spot, inside
        self.shown = {place for place, (polygons, _, inside) in shapes.items() if place in data.values and (inside or polygons)}
        if not self.shown:
            raise Stop("map.elsewhere", f"no place in the table is on the map of {NAMES.get(name, name.replace('-', ' ').title())}", "choose another region, or auto")
        filled, legend = self.colours()

        y = float(edge)
        title = " ".join(str(self.settings.get("title", "")).split())
        for line in self.lines(title, small * 1.9, 700) if title else []:
            y += small * 1.9
            self.text(line, edge, y, small * 1.9, theme["ink"], 700)
            y += small * 0.6
        if legend and self.settings.get("legend", True):
            y = self.legend(legend, y, any(place not in data.values for place, (_, _, inside) in shapes.items() if inside))
        x0, y0 = (self.width - across) / 2, y + (small if y > edge else 0)

        paths = []
        for place, (polygons, spot, inside) in shapes.items():
            d = "".join("M" + "L".join(f"{x + x0:.1f} {y + y0:.1f}" for x, y in ring) + "Z" for rings in polygons for ring in rings)
            fill = filled.get(place, theme["land"])
            tip = place.name + (f": {self.value(place)}" if place in self.shown and self.value(place) else "")
            shape = f'<path d="{d}"/>' if d else ""
            size = sum(geometry.area(rings[0]) for rings in polygons)
            if place in self.shown and inside and size < (small * 0.45) ** 2:          # Singapore and Malta would not be seen
                shape += f'<circle cx="{spot[0] + x0:.1f}" cy="{spot[1] + y0:.1f}" r="{small * 0.28:.1f}"/>'
            if shape:
                paths.append((place in self.shown and size < (small * 0.45) ** 2, f'<g fill="{fill}"><title>{escape(tip)}</title>{shape}</g>'))
        paths.sort(key=lambda part: part[0])
        self.parts.append(f'<g stroke="{theme["paper"]}" stroke-width="{max(0.5, small * 0.05):.2f}" stroke-linejoin="round" fill-rule="evenodd">' + "\n".join(part for _, part in paths) + "</g>")
        hidden = self.names(shapes, filled, x0, y0, across, down)
        y = y0 + down
        note = " ".join(str(self.settings.get("note", "")).split())
        for i, line in enumerate(self.lines(note, small * 0.85)) if note else []:
            y += small * (1.9 if not i else 1.25)
            self.text(line, edge, y, small * 0.85, theme["soft"])
        return name, title, round(y + edge), hidden

    def legend(self, legend, y, gaps):
        size = self.small
        items = legend + ([(self.theme["land"], "no data")] if gaps else [])
        x, y = self.edge, y + size * 1.3
        for colour, words in items:
            width = self.writer.write(words, size)[0] + size * 2.6
            if x > self.edge and x + width - size > self.width - self.edge:
                x, y = self.edge, y + size * 1.7
            self.parts.append(f'<rect x="{x:.1f}" y="{y - size * 0.85:.1f}" width="{size:.1f}" height="{size:.1f}" rx="{size * 0.2:.1f}" fill="{colour}"/>')
            self.text(words, x + size * 1.45, y, size, self.theme["ink"])
            x += width
        return y + size * 0.4

    def value(self, place):
        value = self.data.values[place]
        if value is True:
            return ""
        return value if self.data.words else self.value_said(value)

    def value_said(self, value):
        """With enough digits to see a hundredth of the difference between the smallest and the largest number."""
        values = self.data.values.values()
        return said(value, str(self.settings.get("unit", "")).strip() or self.data.unit, (max(values) - min(values)) / 5)

    def names(self, shapes, filled, x0, y0, across, down):
        """Write on the places that have room, largest first. Says how many had none."""
        wanted = self.settings.get("labels", "none")
        if wanted == "none":
            return 0
        size, taken, hidden = self.small * 0.8, [], 0
        order = sorted(self.shown, key=lambda place: -sum(geometry.area(rings[0]) for rings in shapes[place][0]))
        for place in order:
            polygons, (x, y), inside = shapes[place]
            lines = [self.data.said[place] if wanted != "values" else "", self.value(place) if wanted != "names" else ""]
            lines = [line for line in lines if line]
            if not lines:
                continue
            widest = max(self.writer.write(line, size, 600)[0] for line in lines)
            tall = len(lines) * size * 1.2
            box = x - widest / 2 - 2, y - tall / 2 - 1, x + widest / 2 + 2, y + tall / 2 + 1
            main = max((rings[0] for rings in polygons), key=geometry.area, default=None)
            fits = False
            if main and inside and box[0] >= 0 and box[2] <= across:
                left, top, right, bottom = geometry.bounds([main])
                fits = widest <= (right - left) * 1.05 and tall <= (bottom - top) * 1.1
            if not fits or any(box[0] < b[2] and box[2] > b[0] and box[1] < b[3] and box[3] > b[1] for b in taken):
                hidden += 1
                continue
            taken.append(box)
            light = _light(filled[place])
            for i, line in enumerate(lines):
                self.text(line, x + x0, y + y0 - tall / 2 + size * (0.98 + i * 1.2), size, "#111111" if light else "#ffffff", 600, True, filled[place])
        return hidden


def write(table, font, settings, out_dir):
    data = Data(table, settings)
    picture = Map(data, settings, font)
    name, title, height, hidden = picture.draw()
    width = picture.width
    label = title or f"Map of {NAMES.get(name, name.replace('-', ' ').title())}" + (f" by {data.heading}" if data.heading else "")
    back = "" if settings.get("background", "solid") == "transparent" else f'<rect width="{width}" height="{height}" fill="{picture.theme["paper"]}"/>\n'
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-label={quoteattr(label)}>\n'
           f'<title>{escape(label)}</title>\n{back}' + "\n".join(picture.parts) + "\n</svg>\n")
    out = os.path.join(out_dir, "map.svg")
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write(svg)
    props = {"format": "svg", "width": width, "height": height, "region": name, "places": len(picture.shown)}
    if data.unknown:
        props["left_out"] = data.unknown
    if data.unsure:
        props["number_to_check"] = data.unsure
    if hidden:
        props["without_label"] = hidden
    return {"vector": {"path": out, "format": "svg", "props": props}}
