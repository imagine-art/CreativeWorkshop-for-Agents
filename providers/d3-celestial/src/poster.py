"""The poster: a round map of the sky, and words under it. One unit of the drawing is a tenth of a millimetre."""
import html
import json
import math
import os

import night
import sky
from letters import Writer

SIZES = {"a4": (2100, 2970), "a3": (2970, 4200), "a2": (4200, 5940), "letter": (2159, 2794), "18x24in": (4572, 6096), "square": (2000, 2000)}
# paper, sky, Milky Way, lines, stars, soft words, strong words, planets
STYLES = {"midnight": ("#0b1730", "#101f40", "#b9c8f0", "#8ea3d6", "#ffffff", "#a9b8de", "#f6f1e4", "#f2c879"),
          "black": ("#0a0a0b", "#131315", "#d5d5da", "#8f8f98", "#ffffff", "#a8a8b0", "#f4f4f4", "#e9c46a"),
          "forest": ("#10261f", "#16332a", "#bfe0cf", "#86b3a0", "#ffffff", "#a5c9b9", "#f5efdf", "#f0c674"),
          "wine": ("#2a0f1d", "#381628", "#ecc3d3", "#c08aa3", "#ffffff", "#d6aabd", "#f8ece4", "#f3c67f"),
          "paper": ("#f7f3ea", "#fdfbf5", "#8b9ab8", "#8793ad", "#1c2740", "#5d6880", "#1c2740", "#b3541e")}
MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December")
PHASES = ("new moon", "waxing crescent", "first quarter", "waxing gibbous", "full moon", "waning gibbous", "last quarter", "waning crescent")
FAR = 3.0           # nothing is drawn farther out than this many times the radius of the horizon


def _points(points):
    return "M" + "L".join(f"{x:.1f} {y:.1f}" for x, y in points)


def milky_way(above):
    """Shapes of the Milky Way on the map, as rings of points."""
    poles = [sky.on_map(above.star(right, up)) for right, up in ((192.859, 27.128), (12.859, -27.128))]
    clear = min(poles, key=lambda p: math.hypot(*p))       # one pole of the galaxy is always up, and never in the band
    for feature in sky.load("mw.json")["features"]:
        rings = [_flat([above.star(*point) for point in ring]) for shape in feature["geometry"]["coordinates"] for ring in shape]
        if sum(_inside(clear, ring) for ring in rings) % 2:
            rings.append([(-9, -9), (9, -9), (9, 9), (-9, 9)])      # the band goes round the point under our feet: turn it inside out
        yield [ring for ring in rings if len(ring) > 2 and min(math.hypot(*point) for point in ring) < 1 or _inside((0, 0), ring)]


def _flat(ring):
    """Points of a ring on the map. Those far below the horizon move onto a circle, which the line has to follow."""
    out = []
    for start, end in zip(ring, ring[1:] + ring[:1]):
        out.extend(_steps(start, end, 0))
    return out


def _pulled(v):
    x, y = sky.on_map(v)
    size = math.hypot(x, y)
    return (x * FAR / size, y * FAR / size) if size > FAR else (x, y)


def _steps(start, end, depth):
    one, two = _pulled(start), _pulled(end)
    if depth < 14 and math.hypot(one[0] - two[0], one[1] - two[1]) > 1.0:
        middle = [a + b for a, b in zip(start, end)]
        size = math.sqrt(sum(value * value for value in middle))
        if size > 1e-9:
            middle = tuple(value / size for value in middle)
            return _steps(start, middle, depth + 1) + _steps(middle, end, depth + 1)
    return [one]


def _inside(point, ring):
    x, y = point
    odd = False
    for (x1, y1), (x2, y2) in zip(ring, ring[1:] + ring[:1]):
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            odd = not odd
    return odd


def phase(lit, waxing):
    if lit < 0.02 or lit > 0.98:
        return PHASES[0 if lit < 0.5 else 4]
    step = 2 if 0.45 <= lit <= 0.55 else 1 if lit < 0.5 else 3
    return PHASES[step if waxing else 8 - step]


class Map:
    """Draws inside one circle, and keeps the names from running into each other."""

    def __init__(self, x, y, radius, colours, writer):
        self.x, self.y, self.radius, self.colours, self.writer = x, y, radius, colours, writer
        self.parts, self.taken = [], []

    def at(self, v):
        x, y = sky.on_map(v)
        return self.x + x * self.radius, self.y + y * self.radius

    def add(self, text):
        self.parts.append(text)

    def name(self, text, x, y, size, colour, away, space=0.0, weight=400):
        """Writes a name around a point, `away` from it, where there is room. False if there is none."""
        wide, path = self.writer.write(text, size, weight, space)
        tall = size * 0.72
        spots = [(away, tall / 2), (-away - wide, tall / 2), (-wide / 2, away + tall), (-wide / 2, -away)]
        if not away:
            spots = [(-wide / 2, tall / 2 + step * size) for step in (0, 1.2, -1.2, 2.4, -2.4)]
        for dx, dy in spots:
            left, base = x + dx, y + dy
            box = (left - size * 0.25, base - tall * 1.25, left + wide + size * 0.25, base + tall * 0.4)
            corners = [(px, py) for px in (box[0], box[2]) for py in (box[1], box[3])]
            if any(math.hypot(px - self.x, py - self.y) > self.radius * 0.985 for px, py in corners):
                continue
            if any(box[0] < b[2] and b[0] < box[2] and box[1] < b[3] and b[1] < box[3] for b in self.taken):
                continue
            self.taken.append(box)
            self.add(f'<path transform="translate({left:.1f} {base:.1f})" fill="{colour}" d="{path}"/>')
            return True
        return False

    def keep(self, x, y, size):
        self.taken.append((x - size, y - size, x + size, y + size))


def _moon(chart, moon, sun, lit):
    x, y = chart.at(moon)
    size = chart.radius * 0.03
    step = [a + 0.01 * b for a, b in zip(moon, sun)]
    length = math.sqrt(sum(value * value for value in step))
    x2, y2 = chart.at([value / length for value in step])
    turn = math.degrees(math.atan2(y2 - y, x2 - x))
    chart.add(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{size:.1f}" fill="{chart.colours[1]}" stroke="{chart.colours[7]}" stroke-width="{size * 0.08:.1f}"/>')
    edge = size * abs(1 - 2 * lit)
    chart.add(f'<path transform="translate({x:.1f} {y:.1f}) rotate({turn:.1f})" fill="{chart.colours[7]}" '
              f'd="M0 {-size:.1f}A{size:.1f} {size:.1f} 0 0 1 0 {size:.1f}A{edge:.2f} {size:.1f} 0 0 {int(lit > 0.5)} 0 {-size:.1f}Z"/>')
    chart.keep(x, y, size * 1.1)
    return x, y, size


def draw_sky(chart, above, bodies, lit, s):
    paper, _, band, line, star, soft, _, planet = chart.colours
    radius = chart.radius
    if s["milky_way"]:
        for rings in milky_way(above):
            path = "".join(_points([(chart.x + x * radius, chart.y + y * radius) for x, y in ring]) + "Z" for ring in rings)
            if path:
                chart.add(f'<path fill="{band}" fill-opacity="0.07" fill-rule="evenodd" d="{path}"/>')
    if s["lines"]:
        parts, gap = [], radius * 0.012
        for feature in sky.load("constellations.lines.json")["features"]:
            for row in feature["geometry"]["coordinates"]:
                stops = [above.star(*point) for point in row]
                for one, two in zip(stops, stops[1:]):
                    if max(one[2], two[2]) < 0 or min(one[2], two[2]) < -0.7:
                        continue
                    (x1, y1), (x2, y2) = chart.at(one), chart.at(two)
                    long = math.hypot(x2 - x1, y2 - y1)
                    if long > gap * 3:          # stop just before the stars
                        k = gap / long
                        x1, y1, x2, y2 = x1 + (x2 - x1) * k, y1 + (y2 - y1) * k, x2 - (x2 - x1) * k, y2 - (y2 - y1) * k
                    parts.append(_points([(x1, y1), (x2, y2)]))
        chart.add(f'<path fill="none" stroke="{line}" stroke-opacity="0.6" stroke-width="{radius * 0.0016:.2f}" stroke-linecap="round" d="{"".join(parts)}"/>')
    shown, bright, dots = 0, [], []
    for feature in sky.load("stars.6.json")["features"]:
        power = feature["properties"]["mag"]
        if power > s["faintest"]:
            continue
        v = above.star(*feature["geometry"]["coordinates"])
        if v[2] < 0:
            continue
        x, y = chart.at(v)
        size = radius * 0.0092 * 10 ** (-0.125 * (max(power, -1.5) + 1.5))
        dots.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{size:.2f}"/>')
        shown += 1
        if power < 2.1:
            bright.append((power, str(feature["id"]), x, y, size))
            chart.keep(x, y, size)
    chart.add(f'<g fill="{star}">{"".join(dots)}</g>')
    small = radius * 0.026
    if s["planets"]:
        spots = []
        if bodies["Moon"][2] > 0:
            x, y, size = _moon(chart, bodies["Moon"], bodies["Sun"], lit)
            spots.append(("Moon", x, y, size))
        for name in ("Venus", "Jupiter", "Mars", "Saturn", "Mercury"):
            if bodies[name][2] > 0:
                x, y = chart.at(bodies[name])
                size = radius * 0.0085
                chart.add(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{size:.1f}" fill="{planet}" stroke="{paper}" stroke-width="{size * 0.25:.1f}"/>')
                chart.keep(x, y, size)
                spots.append((name, x, y, size))
        if s["names"] != "none":
            for name, x, y, size in spots:
                chart.name(name, x, y, small, planet, size + small * 0.4, weight=600)
    if s["names"] in ("stars", "both"):
        called = sky.load("starnames.json")
        for _power, key, x, y, size in sorted(bright):
            if called.get(key, {}).get("name"):
                chart.name(called[key]["name"], x, y, small * 0.85, star, size + small * 0.35)
    overhead = []
    for feature in sorted(sky.load("constellations.json")["features"], key=lambda f: (int(f["properties"]["rank"]), f["id"])):
        v = above.star(*feature["geometry"]["coordinates"])
        if v[2] > 0:
            overhead.append(feature["properties"]["name"])
            if s["names"] in ("constellations", "both"):
                x, y = chart.at(v)
                chart.name(feature["properties"]["name"].upper(), x, y, small * 0.8, soft, 0, space=small * 0.14)
    return shown, sorted(set(overhead))


def _stand(v):
    return {"height": round(sky.height(v), 1), "compass": round(sky.compass(v), 1), "above_horizon": v[2] > 0}


def coordinates(north, east):
    return f"{abs(north):.2f}\u00b0 {'N' if north >= 0 else 'S'}, {abs(east):.2f}\u00b0 {'E' if east >= 0 else 'W'}"


def write(path, font, settings, folder):
    s = {"size": "a4", "style": "midnight", "lines": True, "names": "constellations", "planets": True,
         "milky_way": True, "faintest": 5.5, "details": True, "utc_offset": "auto", **settings}
    where, local, words = night.read(path)
    name, north, east, zone, city = night.place(where)
    utc, ahead = night.to_utc(local, zone, s["utc_offset"])
    above = sky.Sky(utc, north, east)
    bodies, lit, waxing = above.bodies()

    wide, tall = SIZES[s["size"]]
    colours = STYLES[s["style"]]
    unit = min(wide, tall * 0.75)
    plain, fancy = Writer("NotoSans.ttf"), Writer("CormorantGaramond.ttf", "NotoSans.ttf", extra=font)
    rows = []           # (width, outline, height of the row, colour)
    for index, text in enumerate(words):
        size = unit * (0.034 if index else 0.078)
        width, outline = fancy.write(text, size, 500)
        if width > wide * 0.84:
            size *= wide * 0.84 / width
            width, outline = fancy.write(text, size, 500)
        rows.append((width, outline, size * (1.45 if index else 1.2), colours[6]))
    if s["details"]:
        parts = [name, f"{local.day} {MONTHS[local.month - 1]} {local.year}, {local:%H:%M}", coordinates(north, east)]
        text, size = "   \u00b7   ".join(part for part in parts if part), unit * 0.0165
        width, outline = plain.write(text, size, 400, size * 0.06)
        if width > wide * 0.84:
            size *= wide * 0.84 / width
            width, outline = plain.write(text, size, 400, size * 0.06)
        rows.append((width, outline, size * 3.2, colours[5]))
    block = sum(row[2] for row in rows)
    edge = unit * 0.085
    radius = min(wide / 2 - edge, (tall - 2.4 * edge - block) / 2)
    middle = edge + radius if rows else tall / 2
    chart = Map(wide / 2, middle, radius, colours, plain)
    shown, overhead = draw_sky(chart, above, bodies, lit, s)

    ring = radius + unit * 0.008
    title = html.escape("".join(c for c in f"Night sky, {where}, {local:%Y-%m-%d %H:%M}" if c.isprintable()))
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{wide / 10:g}mm" height="{tall / 10:g}mm" viewBox="0 0 {wide} {tall}">',
           f"<title>{title}</title>",
           f'<defs><clipPath id="horizon"><circle cx="{wide / 2:g}" cy="{middle:.1f}" r="{radius:.1f}"/></clipPath></defs>',
           f'<rect width="{wide}" height="{tall}" fill="{colours[0]}"/>',
           f'<circle cx="{wide / 2:g}" cy="{middle:.1f}" r="{radius:.1f}" fill="{colours[1]}"/>',
           f'<g clip-path="url(#horizon)">{"".join(chart.parts)}</g>',
           f'<circle cx="{wide / 2:g}" cy="{middle:.1f}" r="{ring:.1f}" fill="none" stroke="{colours[6]}" stroke-width="{unit * 0.0016:.1f}"/>']
    for letter, x, y in (("N", 0, -1), ("E", -1, 0), ("S", 0, 1), ("W", 1, 0)):
        size = unit * 0.018
        width, outline = plain.write(letter, size, 500)
        far = ring + size
        out.append(f'<path transform="translate({wide / 2 + x * far - width / 2:.1f} {middle + y * far + size * 0.36:.1f})" fill="{colours[5]}" d="{outline}"/>')
    space = tall - middle - ring - block
    y = middle + ring + space * 0.45
    for width, outline, height, colour in rows:
        y += height
        out.append(f'<path transform="translate({(wide - width) / 2:.1f} {y - height * 0.28:.1f})" fill="{colour}" d="{outline}"/>')
    out.append("</svg>")
    target = os.path.join(folder, "star-map.svg")
    with open(target, "w", encoding="utf-8", newline="\n") as file:
        file.write("\n".join(out) + "\n")

    report = {"place": name or coordinates(north, east), "city_found": city, "latitude": round(north, 4), "longitude": round(east, 4),
              "local_time": local.isoformat(), "utc_time": utc.replace(microsecond=0).isoformat() + "Z", "hours_ahead_of_utc": round(ahead, 4),
              "time_zone": zone if s["utc_offset"].strip().lower() == "auto" else None,
              "sun": _stand(bodies["Sun"]), "sky": _light(bodies["Sun"]),
              "moon": {**_stand(bodies["Moon"]), "phase": phase(lit, waxing), "lit": round(lit, 3)},
              "planets": {key: _stand(bodies[key]) for key in ("Mercury", "Venus", "Mars", "Jupiter", "Saturn")},
              "stars_drawn": shown, "constellations": overhead}
    data = os.path.join(folder, "star-map.json")
    with open(data, "w", encoding="utf-8", newline="\n") as file:
        json.dump(report, file, ensure_ascii=False, indent=1)
    return {"vector": {"path": target, "format": "svg", "props": {"format": "svg", "width": wide / 10, "height": tall / 10, "stars": shown, "sky": report["sky"]}},
            "report": {"path": data, "format": "json", "props": {"format": "json"}}}


def _light(sun):
    height = sky.height(sun)
    return "day" if height > -0.8 else "twilight" if height > -12 else "night"
