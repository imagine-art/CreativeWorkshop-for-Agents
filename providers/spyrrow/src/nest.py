"""Lay outlines out on sheets. spyrrow looks for the shortest strip, and this makes sheets out of it."""
import math

import numpy as np
import shapely
import spyrrow
from shapely import affinity

from stop import Stop

EFFORT = {"fast": 250_000, "normal": 1_000_000, "best": 5_000_000}      # places to try, so that a slow computer gives the same result
WORKERS = 4                     # the number changes the result, so it does not follow the computer
TURNS = {"none": [0], "half": [0, 180], "quarter": [0, 90, 180, 270], "free": list(range(0, 360, 10))}
SLACK = 0.05
MOST_SHEETS, MOST_COPIES = 100, 1000


class Shape:
    def __init__(self, n, part, wide, high, gap, turns):
        # Half of the gap goes around each part. Slack covers what gets lost when the outline is simplified.
        grown = part.outline.buffer(gap / 2 + SLACK, quad_segs=8).simplify(SLACK / 2)
        self.points = list(shapely.Polygon(grown.exterior).exterior.coords)[:-1]
        self.n, self.name, self.area = n, part.name, shapely.Polygon(grown.exterior).area
        self.turns = []
        points = np.array(self.points)
        for turn in turns:
            size = np.ptp(points @ _turn(turn).T, axis=0)
            if size[0] <= wide and size[1] <= high:
                self.turns.append(turn)
        self.fits = bool(self.turns)


def _turn(degrees):
    a = math.radians(degrees)
    return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])


class Nest:
    """sheets: [[(number of the part, degrees, x, y)]]. A part turns around 0, 0 and then moves by x and y."""

    def __init__(self, parts, counts, sheet, gap, margin, turning="quarter", effort="normal"):
        self.parts, self.gap, self.margin = parts, gap, margin
        self.wide, self.high = sheet
        self.inner = [side - 2 * margin + gap for side in sheet]        # the gap may reach over the edge
        if min(side - 2 * margin for side in sheet) <= 0:
            raise Stop("setting.invalid", "the margin leaves nothing of the sheet", "use a smaller margin or a larger sheet")
        self.shapes = [Shape(n, part, *self.inner, gap, TURNS[turning]) for n, part in enumerate(parts)]
        for shape in self.shapes:
            if counts[shape.n] and not shape.fits:
                x0, y0, x1, y1 = parts[shape.n].outline.bounds
                raise Stop("sheet.too-small", f"{shape.name!r} is {x1 - x0:.1f} x {y1 - y0:.1f} mm and does not fit on a sheet of {self.wide:g} x {self.high:g} mm with a margin of {margin:g} mm",
                           "use a larger sheet or a smaller margin, or let parts turn")
        if sum(counts) > MOST_COPIES:
            raise Stop("parts.too-many", f"these are {sum(counts)} parts, and at most {MOST_COPIES} are possible", "use fewer copies")
        self.effort = EFFORT[effort]
        left, self.sheets = list(counts), []
        while sum(left):
            if len(self.sheets) == MOST_SHEETS:
                raise Stop("sheet.too-many", f"this needs more than {MOST_SHEETS} sheets", "use a larger sheet or fewer copies")
            placed = self._sheet(left)
            for n, *_ in placed:
                left[n] -= 1
            self.sheets.append(placed)
        self._check()

    def _solve(self, counts, effort):
        """(length of the strip, [(part, degrees, x, y)])"""
        items = [spyrrow.Item(str(shape.n), shape.points, counts[shape.n], shape.turns) for shape in self.shapes if counts[shape.n]]
        config = spyrrow.StripPackingConfig(early_termination=True, total_computation_time=3600, max_evaluations=effort, num_workers=WORKERS, seed=1)
        found = spyrrow.StripPackingInstance("sheet", self.inner[1], items).solve(config)
        return found.width, [(int(item.id), item.rotation, *item.translation) for item in found.placed_items]

    def _sheet(self, left):
        """The parts of the next sheet: as many as fit, the large ones first."""
        room, chosen = self.inner[0] * self.inner[1], [0] * len(left)
        order = sorted((shape for shape in self.shapes if left[shape.n]), key=lambda shape: (-shape.area, shape.n))
        area = 0
        for shape in order:
            while chosen[shape.n] < left[shape.n] and area < 1.15 * room:
                chosen[shape.n] += 1
                area += shape.area
        long, placed = self._solve(chosen, self.effort)
        if long > self.inner[0]:
            # Too much for one sheet: keep what lies on it, and see what else can go into the rest.
            placed = [item for item in placed if self._right(item) <= self.inner[0]]
        if not placed:
            chosen = [0] * len(left)
            chosen[order[0].n] = 1
            _, placed = self._solve(chosen, self.effort // 4)
        failed = 0
        while failed < 3:
            have = [sum(item[0] == n for item in placed) for n in range(len(left))]
            free = room - sum(self.shapes[n].area * count for n, count in enumerate(have))
            more = [shape for shape in order if have[shape.n] < left[shape.n] and shape.area < 0.9 * free]
            if len(more) <= failed:
                break
            have[more[failed].n] += 1
            long, trial = self._solve(have, self.effort // 4)
            if long <= self.inner[0]:
                placed, failed = trial, 0
            else:
                failed += 1
        return sorted(placed, key=lambda item: (item[0], item[2], item[3]))

    def _right(self, item):
        n, degrees, x, _ = item
        return (np.array(self.shapes[n].points) @ _turn(degrees).T)[:, 0].max() + x

    def shift(self, item):
        """The same place, counted from the corner of the sheet."""
        n, degrees, x, y = item
        edge = self.margin - self.gap / 2
        return n, degrees, x + edge, y + edge

    def outline(self, item):
        n, degrees, x, y = self.shift(item)
        return affinity.translate(affinity.rotate(self.parts[n].outline, degrees, origin=(0, 0)), x, y)

    def _check(self):
        """Measure the finished sheets with the true outlines, so that a mistake of the solver never ruins material."""
        inside = shapely.box(self.margin, self.margin, self.wide - self.margin, self.high - self.margin).buffer(0.01, join_style="mitre")
        for sheet in self.sheets:
            shapes = [self.outline(item) for item in sheet]
            near = shapely.STRtree(shapes).query([shape.buffer(max(self.gap - 0.02, 0)) if self.gap > 0.02 else shape.buffer(-0.02) for shape in shapes], predicate="intersects")
            if any(a != b for a, b in near.T.tolist()) or not all(inside.covers(shape) for shape in shapes):
                raise Stop("sheet.failed", "the parts could not be laid out without touching", "try another effort, a larger gap or turning")

    def used(self):
        """How much of each sheet the parts cover, from 0 to 1."""
        return [sum(self.parts[item[0]].outline.area for item in sheet) / (self.wide * self.high) for sheet in self.sheets]

    def lengths(self):
        return [max(self.outline(item).bounds[2] for item in sheet) for sheet in self.sheets]
