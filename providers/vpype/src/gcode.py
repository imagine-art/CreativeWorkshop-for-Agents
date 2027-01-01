"""Write the lines as G-code. x goes right, y goes up, and 0, 0 is the lower left corner."""
import math
import os
import re

import numpy as np

import paths
from stop import Stop

COLOUR = re.compile(r"#[0-9a-f]{6}")
COMMAND = re.compile(r"[GMSFPXYZ0-9 .\-]{2,60}")


def _colour(text):
    text = text.strip().lower()
    if re.fullmatch(r"#[0-9a-f]{3}", text):
        text = "#" + "".join(c * 2 for c in text[1:])
    if not COLOUR.fullmatch(text):
        raise Stop("setting.invalid", f"{text!r} is not a colour", "write a hex colour such as #ff0000")
    return text


def by_colour(text, name, low, high):
    """(value for all, {colour: value}) from 1200 or 1200,#ff0000=300."""
    every, single = None, {}
    for piece in filter(None, (piece.strip() for piece in str(text).split(","))):
        colour, mark, number = piece.rpartition("=")
        try:
            value = float(number)
        except ValueError:
            value = math.nan
        if not low <= value <= high:
            raise Stop("setting.invalid", f"{name}: {number.strip()!r} is not a number from {low:g} to {high:g}", f"write a number for all colours, or #ff0000={high / 2:g} for one")
        if mark:
            single[_colour(colour)] = value
        else:
            every = value
    return every, single


def commands(text, name):
    """The G-code that lifts or lowers the pen, with ; between two commands."""
    found = [piece.strip().upper() for piece in str(text).split(";") if piece.strip()]
    if not found or not all(COMMAND.fullmatch(piece) and piece[0] in "GM" for piece in found):
        raise Stop("setting.invalid", f"{name}: {text!r} is not G-code", "write commands such as M3 S30; G4 P0.2")
    return found


def _n(value):
    return f"{value:.3f}".rstrip("0").rstrip(".").replace("-0", "0", 1) if abs(value) < 5e-4 else f"{value:.3f}".rstrip("0").rstrip(".")


class Job:
    def __init__(self, path, settings, folder):
        get = settings.get
        self.laser = get("machine", "pen") == "laser"
        self.speeds = by_colour(get("speed", "1500"), "speed", 1, 100000)
        self.powers = by_colour(get("power", "20"), "power", 0, 100)
        self.travel, self.passes = float(get("travel_speed", 3000)), int(get("passes", 1))
        self.up, self.down = commands(get("pen_up", "G0 Z5"), "pen_up"), commands(get("pen_down", "G1 Z0 F500"), "pen_down")
        self.top = float(get("full_power", 1000))
        layers, page, self.notes = paths.read(path, folder, float(get("width", 0)), get("fill", "none"), float(get("spacing", 0.5)), float(get("angle", 45)), bool(get("hide_covered", True)))
        chosen = [_colour(piece) for piece in str(get("colors", "")).split(",") if piece.strip()]
        for colour in {*chosen, *self.speeds[1], *(self.powers[1] if self.laser else ())}:
            if colour not in layers:
                raise Stop("drawing.unknown-colour", f"nothing is drawn in {colour}", "colours in this drawing: " + ", ".join(list(layers)[:12]))
        if chosen:
            layers = {colour: layers[colour] for colour in dict.fromkeys(chosen)}
        elif self.laser:                            # engrave first: a part that is cut out can move
            layers = dict(sorted(layers.items(), key=lambda item: self._of(self.powers, item[0], 20)))
        self.layers = {}
        for colour, lines in layers.items():
            found = [np.column_stack([line[:, 0], page[1] - line[:, 1]]) for line in paths.order(lines, page, self.laser)]
            if found:
                self.layers[colour] = found
        if not self.layers:
            raise Stop("drawing.empty", "this SVG shows no lines or shapes inside of its page" + "".join(f". {note}" for note in self.notes), "give an SVG with lines or filled shapes")
        self._put(get("place", "page"), float(get("x", 0)), float(get("y", 0)), float(get("bed_width", 0)), float(get("bed_height", 0)))

    @staticmethod
    def _of(setting, colour, usual):
        every, single = setting
        return single.get(colour, usual if every is None else every)

    def _put(self, place, x, y, bed_wide, bed_high):
        corners = np.vstack([line for lines in self.layers.values() for line in lines])
        move = np.array([x, y]) - (corners.min(axis=0) if place == "corner" else 0)
        for lines in self.layers.values():
            for line in lines:
                line += move
        self.low, self.high = corners.min(axis=0) + move, corners.max(axis=0) + move
        for name, limit, high in (("bed_width", bed_wide, self.high[0]), ("bed_height", bed_high, self.high[1])):
            if limit and high > limit + 0.01:
                raise Stop("bed.too-small", f"the drawing reaches {high:.1f} mm, and {name} is {limit:g} mm", "use a smaller width, or place corner")

    def text(self):
        out = ["; Made from an SVG. x goes right, y goes up, millimetres",
               f"; Reaches from {_n(self.low[0])}, {_n(self.low[1])} to {_n(self.high[0])}, {_n(self.high[1])}", "G21", "G90"]
        out += ["M4 S0"] if self.laser else self.up
        self.drawn = self.way = self.minutes = 0.0
        at = np.zeros(2)
        for n, (colour, lines) in enumerate(self.layers.items()):
            speed, power = self._of(self.speeds, colour, 1500), self._of(self.powers, colour, 20)
            out.append(f"; Colour {n + 1} of {len(self.layers)}: {colour}" + (f", power {_n(power)} percent" if self.laser else ""))
            if n and not self.laser:
                out += [f"G0 X0 Y0 F{_n(self.travel)}", "M0"]
                self._go(at, np.zeros(2))
                at = np.zeros(2)
            lowered = False
            for line in lines * self.passes:
                if not lowered or np.abs(line[0] - at).max() > 5e-4:        # a second pass around a shape goes straight on
                    out += self.up if lowered and not self.laser else []
                    out.append(f"G0 X{_n(line[0][0])} Y{_n(line[0][1])}" + (" S0" if self.laser else "") + f" F{_n(self.travel)}")
                    out += [] if self.laser else self.down
                ends = [f"G1 X{_n(x)} Y{_n(y)}" for x, y in line[1:]]
                ends[0] += (f" S{_n(self.top * power / 100)}" if self.laser else "") + f" F{_n(speed)}"
                out += ends
                self._go(at, line[0])
                long = float(np.linalg.norm(np.diff(line, axis=0), axis=1).sum())
                self.drawn += long
                self.minutes += long / speed
                at, lowered = line[-1], True
            out += [] if self.laser else self.up
        out += ["M5"] if self.laser else []
        out += ["G0 X0 Y0" + (" S0" if self.laser else "") + f" F{_n(self.travel)}", "M2"]
        self._go(at, np.zeros(2))
        return "\n".join(out) + "\n"

    def _go(self, start, end):
        long = float(np.linalg.norm(end - start))
        self.way += long
        self.minutes += long / self.travel


def write(path, settings, out_dir):
    job = Job(path, settings, out_dir)
    out = os.path.join(out_dir, "drawing.gcode")
    with open(out, "w", encoding="ascii", newline="\n") as f:
        f.write(job.text())
    props = {"format": "gcode", "size_mm": [round(float(v), 2) for v in job.high - job.low], "reaches_mm": [round(float(v), 2) for v in job.high], "colors": list(job.layers),
             "lines": sum(map(len, job.layers.values())), "drawn_mm": round(job.drawn, 1), "travel_mm": round(job.way, 1), "minutes_at_least": round(job.minutes, 1)}
    if job.low.min() < -0.01:
        props["warning"] = "part of the drawing lies left of or below 0, 0"
    if job.notes:
        props["notes"] = job.notes
    return {"toolpath": {"path": out, "format": "gcode", "props": props}}
