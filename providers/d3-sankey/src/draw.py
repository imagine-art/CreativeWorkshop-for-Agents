"""Draw the flows. d3-sankey finds the places, and this adds colours and words."""
import json
import math
import os
import re
import sys
from xml.sax.saxutils import escape

from py_mini_racer import MiniRacer

from amounts import SIGNS
from flows import Flows
from letters import Writer
from stop import Stop

LOOKS = {
    "light": {"colours": ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"], "paper": "#ffffff", "ink": "#191919", "soft": "#5c5c5c", "link": 0.38},
    "dark": {"colours": ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"], "paper": "#191919", "ink": "#efefef", "soft": "#a8a8a8", "link": 0.45},
}
SCRIPTS = ("d3-array", "d3-path", "d3-shape", "d3-sankey")
LAYOUT = """(text => {
  const given = JSON.parse(text), align = {justify: d3.sankeyJustify, left: d3.sankeyLeft, right: d3.sankeyRight, center: d3.sankeyCenter}[given.align];
  const make = d3.sankey().nodeAlign(align).nodeWidth(given.bar).nodePadding(given.gap).extent([[given.left, given.top], [given.right, given.bottom]]).iterations(32);
  if (given.keep) make.nodeSort(null).linkSort(null);
  const graph = make({nodes: given.nodes.map(() => ({})), links: given.links.map(([source, target, value]) => ({source, target, value}))});
  return JSON.stringify({nodes: graph.nodes.map(n => [n.layer, n.x0, n.y0, n.x1, n.y1]), links: graph.links.map(l => [l.y0, l.y1, l.width])});
})"""


def _hex(text, what):
    found = re.fullmatch(r"#?([0-9a-fA-F]{6}|[0-9a-fA-F]{3})", text.strip())
    if not found:
        raise Stop("setting.invalid", f"{what}: {text.strip()!r} is not a colour", "use a hex colour such as #1d4ed8")
    return "#" + (found[1] if len(found[1]) == 6 else "".join(c * 2 for c in found[1])).lower()


def _n(value):
    return f"{value:.2f}".rstrip("0").rstrip(".") or "0"


class Numbers:
    def __init__(self, flows, settings):
        largest = max(map(max, zip(flows.into, flows.out)))
        way = settings.get("numbers", "auto")
        self.short = way == "short" or way == "auto" and largest >= 100000
        self.places = min(flows.places, 6)
        self.unit = str(settings.get("unit", "")) or flows.unit
        self.whole = sum(out for into, out in zip(flows.into, flows.out) if not into)
        self.share = bool(settings.get("share", False))

    def write(self, value):
        text = f"{value:,.{self.places}f}"
        if self.short and value >= 1000:
            power = min(4, int(math.log10(value) / 3 + 1e-12))
            if float(f"{value / 1000 ** power:.3g}") >= 1000 and power < 4:
                power += 1
            part = value / 1000 ** power
            text = (f"{part:.3g}" if part < 1000 else f"{part:,.0f}") + ["", "K", "M", "B", "T"][power]
        elif self.places and not (self.unit and self.unit in SIGNS):
            text = text.rstrip("0").rstrip(".")
        unit = self.unit
        text = unit + text if unit and unit in SIGNS else text + ("" if unit in ("", "%") or unit.startswith(" ") else " ") + unit
        if self.share:
            part = 100 * value / self.whole
            text += f" ({math.floor(part + 0.5 + 1e-9)}%)" if part >= 9.95 else f" ({part:.1f}%)"
        return text


class Chart:
    def __init__(self, flows, font, settings):
        self.flows, self.settings, self.writer = flows, settings, Writer(font)
        self.look = LOOKS[settings.get("theme", "light")]
        self.wide = int(settings.get("width", 1200))
        self.size = max(9.0, self.wide / 1200 * 17) * float(settings.get("text_size", 1))
        self.numbers = Numbers(flows, settings)
        self.values = bool(settings.get("values", True))
        self.edge = round(self.wide * 0.025)
        self._layout()
        self.colours = self._colours()

    def _run(self, top, bottom, left, right, gap):
        if not hasattr(self, "js"):
            folder = os.path.join(os.environ.get("CW_FILES_DIR") or os.path.join(sys.prefix, "files"), "js")
            self.js = MiniRacer()
            for name in SCRIPTS:
                path = os.path.join(folder, name + ".min.js")
                if not os.path.isfile(path):
                    raise Stop("provider.missing-file", "d3-sankey is not downloaded yet", "run: bin/cw add d3-sankey")
                with open(path, encoding="utf-8") as f:
                    self.js.eval(f.read())
        given = {"align": self.settings.get("align", "justify"), "keep": self.settings.get("order", "auto") == "file", "bar": self.bar, "gap": gap, "left": left, "right": right, "top": top, "bottom": bottom,
                 "nodes": self.flows.names, "links": self.flows.links}
        return json.loads(self.js.eval(f"{LAYOUT}({json.dumps(json.dumps(given))})"))

    def _wrap(self, text, room):
        """(lines, size). Long names take several lines, and a very long word is written smaller."""
        size = self.size
        longest = max(self.writer.write(word, size, 600)[0] for word in text.split())
        if longest > room:
            size *= room / longest
            if size < self.size * 0.65:
                raise Stop("chart.name-too-long", f"there is no room for the name {text[:60]!r}", "use a larger width, a smaller text_size or a shorter name")
        lines = [""]
        for word in text.split():
            longer = f"{lines[-1]} {word}".strip()
            if self.writer.write(longer, size, 600)[0] <= room * 1.001 or not lines[-1]:
                lines[-1] = longer
            else:
                lines.append(word)
        return lines, size

    def _label(self, n, room):
        """[(text, size, weight, soft)] and the height of the words of one place."""
        lines, size = self._wrap(self.flows.names[n], room)
        words = [(line, size, 600, False) for line in lines]
        if self.values:
            text, small = self.numbers.write(max(self.flows.into[n], self.flows.out[n])), self.size * 0.86
            wide = self.writer.write(text, small, 400)[0]
            words.append((text, small * min(1, room / wide), 400, True))
        return words, sum(part[1] * 1.24 for part in words)

    def _layout(self):
        flows, count = self.flows, len(self.flows.names)
        self.bar = max(6, round(self.wide * 0.013))
        layers = [node[0] for node in self._run(0, 1000, 0, 1000, 0.01)["nodes"]]
        self.last = max(layers)
        columns = [[n for n in range(count) if layers[n] == layer] for layer in range(self.last + 1)]
        space = self.size * 0.5
        # Words of the first column stand on its left, those of the last on its right, and the others on the right of their bar.
        limit = self.wide * (0.24 if self.last > 1 else 0.3)
        sides = []
        for column in (columns[0], columns[-1]):
            labels = [self._label(n, limit)[0] for n in column]
            sides.append(max(self.writer.write(text, size, weight)[0] for words in labels for text, size, weight, _ in words) + space)
        left, right = self.edge + sides[0], self.wide - self.edge - sides[1]
        step = (right - left - self.bar) / max(1, self.last)
        self.labels, tall = [], []
        for n in range(count):
            words, high = self._label(n, limit if layers[n] in (0, self.last) else step - self.bar - 2 * space)
            self.labels.append(words)
            tall.append(high)
        title, note = str(self.settings.get("title", "")).strip(), str(self.settings.get("note", "")).strip()
        self.heads = self._paragraph(title, self.size * 1.6, 700) if title else []
        self.notes = self._paragraph(note, self.size * 0.82, 400) if note else []
        top = self.edge + sum(size * 1.25 for _, size in self.heads) + (self.size * 1.1 if self.heads else 0)
        foot = self.edge + sum(size * 1.3 for _, size in self.notes) + (self.size * 0.9 if self.notes else 0)
        gap = max(tall) * 0.96
        # The words of a thin bar reach over it by half of their height.
        rim = max(tall) / 2
        need = max(len(column) for column in columns)
        needed = top + foot + (need - 1) * gap * 1.35 + max(tall) + self.size * 2
        self.high = int(self.settings.get("height", 0)) or math.ceil(max(self.wide * 0.52, needed))
        smallest = math.ceil(top + foot + (need - 1) * gap + max(tall) + self.size * 2)
        if self.high < smallest:
            raise Stop("chart.too-low", f"{need} places stand above each other, and {self.high} pixels are too low for their words", f"use a height of at least {smallest}, or 0 to let it fit")
        placed = self._run(top + rim * 0.5, self.high - foot - rim * 0.5, left, right, gap)
        self.nodes, self.ribbons, self.foot = placed["nodes"], placed["links"], foot

    def _paragraph(self, text, size, weight):
        room, lines = self.wide - 2 * self.edge, [""]
        for word in text.split():
            longer = f"{lines[-1]} {word}".strip()
            if self.writer.write(longer, size, weight)[0] <= room or not lines[-1]:
                lines[-1] = longer
            else:
                lines.append(word)
        widest = max(self.writer.write(line, size, weight)[0] for line in lines)
        return [(line, size * min(1, room / widest)) for line in lines]

    def _colours(self):
        """Colours that were asked for, and for the others one that no neighbour has."""
        names, wanted, free = self.flows.names, dict(self.flows.colours), []
        for part in filter(None, (part.strip() for part in str(self.settings.get("colors", "")).split(","))):
            name, mark, colour = part.rpartition("=")
            if mark:
                wanted[" ".join(name.split())] = colour
            else:
                free.append(_hex(part, "colors"))
        unknown = [name for name in wanted if name not in names]
        if unknown:
            raise Stop("chart.unknown-name", f"a colour is given for {unknown[0]!r}, which is not one of the names", "write the name as in the flows")
        fixed = {names.index(name): _hex(colour, name) for name, colour in wanted.items()}
        palette, out = free or self.look["colours"], {}
        order = sorted(range(len(names)), key=lambda n: (self.nodes[n][0], self.nodes[n][2]))
        for n in order:
            if n in fixed:
                out[n] = fixed[n]
                continue
            near = [out[m] for m in order if m in out and (self.nodes[m][0] == self.nodes[n][0] or any({a, b} == {m, n} for a, b, _ in self.flows.links))]
            out[n] = min(palette, key=lambda colour: (near.count(colour), sum(colour == other for other in out.values()), palette.index(colour)))
        return out

    def _words(self, text, size, weight, x, base, side, paint, halo):
        wide, path = self.writer.write(text, size, weight)
        at = {"left": x, "right": x - wide}[side]
        place = f'transform="translate({_n(at)} {_n(base)})" d="{path}"'
        # Not every program knows paint-order, so the edge around the letters is a path of its own.
        edge = f'<path {place} fill="{halo}" stroke="{halo}" stroke-width="{_n(size * 0.28)}" stroke-linejoin="round" opacity="0.8"/>' if halo else ""
        return f'{edge}<path {place} fill="{paint}"/>'

    def svg(self):
        look, nodes, out, shades = self.look, self.nodes, [], []
        way = self.settings.get("ribbons", "blend")
        for i in sorted(range(len(self.ribbons)), key=lambda i: -self.ribbons[i][2]):       # thin ones on top
            (start, end, amount), (y0, y1, wide) = self.flows.links[i], self.ribbons[i]
            x0, x1 = nodes[start][3], nodes[end][1]
            middle, half = (x0 + x1) / 2, max(0.4, wide / 2)
            first, last = self.colours[start], self.colours[end]
            paint = {"from": first, "to": last, "gray": look["soft"]}.get(way) or (first if first == last else f"url(#r{i})")
            if paint.startswith("url"):
                shades.append(f'<linearGradient id="r{i}" gradientUnits="userSpaceOnUse" x1="{_n(x0)}" y1="0" x2="{_n(x1)}" y2="0"><stop offset="0" stop-color="{first}"/><stop offset="1" stop-color="{last}"/></linearGradient>')
            shape = (f"M{_n(x0)} {_n(y0 - half)}C{_n(middle)} {_n(y0 - half)} {_n(middle)} {_n(y1 - half)} {_n(x1)} {_n(y1 - half)}"
                     f"V{_n(y1 + half)}C{_n(middle)} {_n(y1 + half)} {_n(middle)} {_n(y0 + half)} {_n(x0)} {_n(y0 + half)}Z")
            told = escape(f"{self.flows.names[start]} → {self.flows.names[end]}: {self.numbers.write(amount)}")
            out.append(f'<path d="{shape}" fill="{paint}" fill-opacity="{look["link"]}"><title>{told}</title></path>')
        words = []
        for n, (layer, x0, y0, x1, y1) in enumerate(nodes):
            out.append(f'<rect x="{_n(x0)}" y="{_n(y0)}" width="{_n(x1 - x0)}" height="{_n(max(1, y1 - y0))}" fill="{self.colours[n]}"/>')
            y = (y0 + y1) / 2 - sum(size * 1.24 for _, size, _, _ in self.labels[n]) / 2
            for text, size, weight, soft in self.labels[n]:
                x, side = (x0 - self.size * 0.5, "right") if layer == 0 else (x1 + self.size * 0.5, "left")
                words.append(self._words(text, size, weight, x, y + size * 0.98, side, look["soft" if soft else "ink"], look["paper"] if 0 < layer < self.last else None))
                y += size * 1.24
        y = self.edge
        for text, size in self.heads:
            words.append(self._words(text, size, 700, self.edge, y + size, "left", look["ink"], None))
            y += size * 1.25
        y = self.high - self.edge - sum(size * 1.3 for _, size in self.notes)
        for text, size in self.notes:
            words.append(self._words(text, size, 400, self.edge, y + size, "left", look["soft"], None))
            y += size * 1.3
        ground = "" if self.settings.get("background", "solid") == "transparent" else f'<rect width="{self.wide}" height="{self.high}" fill="{look["paper"]}"/>'
        about = escape(str(self.settings.get("title", "")).strip() or "Flow chart")
        return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.wide}" height="{self.high}" viewBox="0 0 {self.wide} {self.high}" role="img"><title>{about}</title>'
                f'<defs>{"".join(shades)}</defs>{ground}{"".join(out)}{"".join(words)}</svg>\n')


def write(path, font, settings, out_dir):
    flows = Flows(path)
    chart = Chart(flows, font, settings)
    out = os.path.join(out_dir, "flow.svg")
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write(chart.svg())
    props = {"format": "svg", "width": chart.wide, "height": chart.high, "names": len(flows.names), "flows": len(flows.links), "total": round(chart.numbers.whole, 6)}
    for name, value in (("differences", flows.differences()), ("added_up", flows.joined), ("left_out_zero", flows.zero), ("similar_names", flows.alike()), ("read_as", flows.unsure)):
        if value:
            props[name] = value
    return {"vector": {"path": out, "format": "svg", "props": props}}
