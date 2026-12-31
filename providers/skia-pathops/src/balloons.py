"""Balloons: how their words break, where they stand, and their shape."""
import math

import numpy as np

from drawing import Path, circle, closed, joined, rectangle

SUPER = 2.5                     # between an ellipse (2) and a rectangle
GROW = 2 ** (1 / SUPER)
STYLE = {"speech": "speech", "off": "speech", "whisper": "soft", "thought": "soft", "shout": "loud", "caption": "speech", "sound": "sound"}
LEADING = 1.12


class Balloon:
    def __init__(self, line, writer, size, widest, capitals):
        self.line, self.size, self.writer = line, size, writer
        self.style = STYLE[line.kind]
        text = " ".join(line.text.split())
        self.text = text.upper() if capitals or line.kind == "sound" else text
        real = size * {"loud": 1.25, "soft": 0.92}.get(self.style, 1.0)
        self.step = real * LEADING
        self.lines, wide = self._break(widest)
        tall = self.step * len(self.lines)
        pad = real * 0.55
        if line.kind == "caption":
            self.width, self.height = wide + 2 * pad, tall + 1.3 * pad
        else:
            # The first and last lines are the shortest when there are three or more, so the shape may be tighter.
            tight = 0.93 if len(self.lines) > 2 else 1.0
            self.width, self.height = (wide * GROW * tight + pad * 1.2, tall * GROW * tight + pad * 0.9)
        if line.kind == "shout":
            self.width, self.height = self.width * 1.22 + pad, self.height * 1.32 + pad
        elif line.kind == "thought":
            self.width, self.height = self.width * 1.08 + pad, self.height * 1.12 + pad
        self.text_width, self.text_height = wide, tall

    def _break(self, widest):
        """Lines of similar length that make a balloon a little wider than high."""
        words = self.text.split(" ")
        spaces = self.writer.width(" ", self.size, self.style)
        sizes = [self.writer.width(word, self.size, self.style) for word in words]
        total = sum(sizes) + spaces * (len(words) - 1)
        aim = max(max(sizes), min(widest, math.sqrt(total * self.step * (4.5 if self.line.kind == "caption" else 2.8))))
        if total <= aim * 1.15 and total <= widest:
            return [self.text], total
        best = [(0.0, 0)] + [None] * len(words)
        for start in range(len(words)):
            used = -spaces
            for end in range(start + 1, len(words) + 1):
                used += sizes[end - 1] + spaces
                if used > aim * 1.12 and end > start + 1:
                    break
                price = best[start][0] + (aim - used) ** 2 * (0.4 if end == len(words) else 0.75 if not start else 1), start
                if best[end] is None or price[0] < best[end][0]:
                    best[end] = price
        ends = [len(words)]
        while best[ends[0]][1]:
            ends.insert(0, best[ends[0]][1])
        lines = [" ".join(words[start:end]) for start, end in zip([0] + ends, ends)]
        return lines, max(self.writer.width(line, self.size, self.style) for line in lines)

    def at(self, x, y):
        self.x, self.y = x, y
        return self

    @property
    def centre(self):
        return self.x + self.width / 2, self.y + self.height / 2

    def _oval(self):
        points = []
        (cx, cy), a, b = self.centre, self.width / 2, self.height / 2
        for i in range(120):
            turn = math.tau * i / 120
            cos, sin = math.cos(turn), math.sin(turn)
            points.append((cx + a * math.copysign(abs(cos) ** (2 / SUPER), cos), cy + b * math.copysign(abs(sin) ** (2 / SUPER), sin)))
        return closed(points)

    def _burst(self):
        (cx, cy), a, b = self.centre, self.width / 2, self.height / 2
        count = max(16, round((a + b) / self.size * 2.2))
        points = []
        for i in range(count * 2):
            turn = math.tau * i / (count * 2)
            reach = 1.0 - 0.08 * (i % 4 == 0) if i % 2 else 0.84
            cos, sin = math.cos(turn), math.sin(turn)
            points.append((cx + a * reach * math.copysign(abs(cos) ** 0.86, cos), cy + b * reach * math.copysign(abs(sin) ** 0.86, sin)))
        return closed(points)

    def _cloud(self):
        (cx, cy), a, b = self.centre, self.width / 2, self.height / 2
        bump = self.size * 0.72
        shape = closed([(cx + (a - bump * 0.6) * math.copysign(abs(math.cos(t)) ** 0.8, math.cos(t)), cy + (b - bump * 0.6) * math.copysign(abs(math.sin(t)) ** 0.8, math.sin(t)))
                         for t in (math.tau * i / 90 for i in range(90))])
        around = math.pi * (3 * (a + b) - math.sqrt((3 * a + b) * (a + 3 * b)))
        count = max(8, round(around / (bump * 1.55)))
        bumps = []
        for i in range(count):
            turn = math.tau * i / count
            cos, sin = math.cos(turn), math.sin(turn)
            bumps.append(circle(cx + (a - bump) * math.copysign(abs(cos) ** 0.8, cos), cy + (b - bump) * math.copysign(abs(sin) ** 0.8, sin), bump))
        return joined(shape, *bumps)

    def shape(self, mouth):
        """The outline, with a tail to the mouth."""
        kind = self.line.kind
        if kind == "caption":
            return rectangle(self.x, self.y, self.x + self.width, self.y + self.height)
        shape = self._burst() if kind == "shout" else self._cloud() if kind == "thought" else self._oval()
        if kind == "off" or mouth is None:
            return shape
        (cx, cy), (mx, my) = self.centre, mouth
        away = math.hypot(mx - cx, my - cy)
        if away < 1:
            return shape
        ux, uy = (mx - cx) / away, (my - cy) / away
        edge = 1 / max(1e-6, (abs(ux) / (self.width / 2)) ** SUPER + (abs(uy) / (self.height / 2)) ** SUPER) ** (1 / SUPER)
        room = away - edge                              # from the balloon to the mouth
        if room < self.size * 0.4:
            return shape
        reach = edge + min(room * 0.62, self.size * 5)
        if kind == "thought":
            trail = [(edge + (reach - edge) * share, radius) for share, radius in ((0.22, 0.34), (0.55, 0.24), (0.88, 0.15))]
            return joined(shape, *(circle(cx + ux * along, cy + uy * along, self.size * radius) for along, radius in trail))
        half = min(self.size * 0.62, self.width * 0.16, self.height * 0.3)
        tip, root = (cx + ux * reach, cy + uy * reach), edge * 0.55
        bend = self.size * 0.5 * (1 if ux >= 0 else -1)
        middle = (cx + ux * (root + reach) / 2 - uy * bend, cy + uy * (root + reach) / 2 + ux * bend)
        out = Path()
        out.moveTo(cx + ux * root - uy * half, cy + uy * root + ux * half)
        out.quadTo(middle[0] - uy * half * 0.7, middle[1] + ux * half * 0.7, *tip)
        out.quadTo(middle[0] + uy * half * 0.7, middle[1] - ux * half * 0.7, cx + ux * root + uy * half, cy + uy * root - ux * half)
        out.close()
        return joined(shape, out)

    def words(self):
        """The outlines of the text, every line in the middle."""
        top = self.y + (self.height - self.text_height) / 2
        for n, line in enumerate(self.lines):
            wide = self.writer.width(line, self.size, self.style)
            x = self.x + (self.width - wide) / 2
            yield self.writer.path(line, x, top + self.step * (n + 0.77), self.size, self.style)


def mouths(lines, panel, cut, mirrored):
    """Where each speaker is: as the script says, or side by side in the order in which they speak.

    cut: the part of the picture that the panel shows, as shares of its width and height.
    """
    left, top, right, bottom = panel
    known, unknown = {}, []
    for line in lines:
        if line.kind in ("caption", "sound"):
            continue
        if line.spot:
            x, y = line.spot
            known[line.who] = shown(x, cut[0], cut[2]), None if y is None else shown(y, cut[1], cut[3])
        elif line.who not in known and line.who not in unknown:
            unknown.append(line.who)
    unknown = [who for who in unknown if who not in known]
    taken = [spot[0] for spot in known.values()]
    places = {1: [0.5], 2: [0.27, 0.73], 3: [0.2, 0.5, 0.8]}.get(len(unknown) + len(taken)) or [(i + 0.5) / (len(unknown) + len(taken)) for i in range(len(unknown) + len(taken))]
    if mirrored:
        places = places[::-1]
    for x in taken:                                         # the place next to a known speaker is not free
        places.remove(min(places, key=lambda place: abs(place - x)))
    for who, x in zip(unknown, places):
        known[who] = (x, None)
    return {who: (left + (right - left) * x, top + (bottom - top) * (0.55 if y is None else y)) for who, (x, y) in known.items()}


def shown(at, start, end):
    """A place in the picture as a place in the panel, moved inside when it is cut off."""
    return min(0.95, max(0.05, (at - start) / (end - start)))


def place(balloons, panel, seen, spots, mirrored, inset):
    """Put the balloons where they hide the least, and so that they are read in their order. False if they do not fit."""
    left, top, right, bottom = panel
    wide, tall = right - left, bottom - top
    rows, columns = seen.shape
    total = np.zeros((rows + 1, columns + 1))
    total[1:, 1:] = seen.cumsum(0).cumsum(1)
    mean = float(seen.mean()) or 1.0
    gap = balloons[0].size * 0.25 if balloons else 0

    def hides(x, y, w, h):
        a, b = int((x - left) / wide * columns), min(columns, math.ceil((x + w - left) / wide * columns))
        c, d = int((y - top) / tall * rows), min(rows, math.ceil((y + h - top) / tall * rows))
        return (total[d, b] - total[c, b] - total[d, a] + total[c, a]) / max(1, (b - a) * (d - c)) / mean

    states = [(0.0, [])]
    for balloon in balloons:
        w, h, kind = balloon.width, balloon.height, balloon.line.kind
        flush = 0 if kind == "caption" else inset
        across, down = wide - w - 2 * flush, tall - h - 2 * flush
        if across < 0 or down < 0:
            return False
        xs = [left + flush + across * i / 12 for i in range(13)] if across > 1 else [left + flush]
        ys = [top + flush + down * i / 14 for i in range(15)] if down > 1 else [top + flush]
        if kind == "caption":
            xs = [right - w if mirrored else left] if across > 1 else xs
        spot = spots.get(balloon.line.who)
        if kind == "sound" and balloon.line.spot:
            spot = left + wide * balloon.line.spot[0], top + tall * (0.6 if balloon.line.spot[1] is None else balloon.line.spot[1])
        fresh = []
        options = []
        for x in xs:
            for y in ys:
                if any(x - gap < mx < x + w + gap and y - gap < my < y + h + balloon.size * 0.8 for mx, my in spots.values()):
                    continue                                # never over a mouth
                cost = 1.1 * hides(x, y, w, h)
                if kind == "sound":
                    cost += 0.0 if spot is None else 6 * math.hypot(x + w / 2 - spot[0], y + h / 2 - spot[1]) / math.hypot(wide, tall)
                else:
                    cost += (8 if kind == "caption" else 1.6) * (y - top) / tall
                    if spot:
                        cost += 1.4 * abs(x + w / 2 - spot[0]) / wide + (1.5 if y > spot[1] else 0)
                options.append((cost, x, y))
        for before, placed in states:
            for cost, x, y in options:
                bad = False
                for ox, oy, ow, oh, okind in placed:
                    if x < ox + ow + gap and ox < x + w + gap and y < oy + oh + gap and oy < y + h + gap:
                        bad = True
                        break
                    if kind != "sound" and okind != "sound":
                        later = (x + w / 2 < ox + ow / 2) if mirrored else (x + w / 2 > ox + ow / 2)
                        # Beside it or below it, or else it would be read before the one it answers.
                        if y + h * 0.5 < oy + oh * 0.5 - 0.35 * min(h, oh) if later else y < oy + oh * 0.85:
                            bad = True
                            break
                if not bad:
                    fresh.append((before + cost, placed + [(x, y, w, h, kind)]))
        if not fresh:
            return False
        fresh.sort(key=lambda state: state[0])
        states = fresh[:40]
    for balloon, (x, y, *_) in zip(balloons, states[0][1]):
        balloon.at(x, y)
    return True
