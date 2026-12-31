"""The map: countries and lakes in the Mercator projection, and the ways between places.

The world is 1 wide: x runs from 0 (180° west) to 1 (180° east), y from 0 (85° north) down to 1. A way over the date line runs on past 1 or below 0.
"""
import math

import numpy as np
from geographiclib.geodesic import Geodesic
from PIL import ImageDraw

from stops import data

EDGE = 1e-6


def project(longitude, latitude):
    turn = np.sin(np.radians(np.clip(latitude, -85.0511, 85.0511)))
    return np.asarray(longitude) / 360 + 0.5, 0.5 - np.log((1 + turn) / (1 - turn)) / (4 * math.pi)


class Way:
    """The shortest way over the globe, as points on the map."""

    def __init__(self, start, end):
        line = Geodesic.WGS84.InverseLine(start.latitude, start.longitude, end.latitude, end.longitude)
        self.metres = line.s13
        count = max(16, min(400, round(self.metres / 20000)))
        spots = [line.Position(self.metres * i / count, Geodesic.STANDARD | Geodesic.LONG_UNROLL) for i in range(count + 1)]
        x, y = project([spot["lon2"] for spot in spots], [spot["lat2"] for spot in spots])
        self.points = np.stack([x, y], 1)

    def moved(self, by):
        self.points[:, 0] += by
        return self

    def at(self, share):
        """The point after this share of the way."""
        place = share * (len(self.points) - 1)
        n = min(len(self.points) - 2, int(place))
        return self.points[n] + (self.points[n + 1] - self.points[n]) * (place - n)

    def until(self, share):
        return np.vstack([self.points[:int(share * (len(self.points) - 1)) + 1], self.at(share)])


def ways(stops):
    """One way after the other, without a jump where one of them crosses the date line."""
    out = []
    for start, end in zip(stops, stops[1:]):
        way = Way(start, end)
        if out:
            way.moved(round(out[-1].points[-1][0] - way.points[0][0]))
        out.append(way)
    return out


class Shape:
    def __init__(self, ring):
        ring = np.asarray(ring, float)
        x, y = project(ring[:, 0], ring[:, 1])
        self.points = np.stack([x, y], 1)
        self.low, self.high = self.points.min(0), self.points.max(0)
        self.thin = {}

    def simple(self, level):
        """Without points that are closer than a pixel when the world is 2**level pixels wide."""
        if level not in self.thin:
            grid = np.round(self.points * 2 ** level)
            keep = np.append(True, (grid[1:] != grid[:-1]).any(1))
            self.thin[level] = self.points[keep]
        return self.thin[level]


def _inside(points, low, high):
    """Without points that lie, with both of their neighbours, beyond the same side of the view. This changes nothing that is seen."""
    away = 0.02 * (high - low)
    for axis, sign, edge in ((0, -1, away[0] - low[0]), (0, 1, high[0] + away[0]), (1, -1, away[1] - low[1]), (1, 1, high[1] + away[1])):
        # One side after the other, or else a corner would be cut off.
        beyond = points[:, axis] * sign > edge
        alone = beyond[1:-1] & beyond[:-2] & beyond[2:]
        if alone.any():
            points = points[np.concatenate([[True], ~alone, [True]])]
    return points


def rings(feature):
    shape = feature["geometry"]
    for polygon in shape["coordinates"] if shape["type"] == "MultiPolygon" else [shape["coordinates"]]:
        yield polygon


class Country:
    def __init__(self, name, spot, shape):
        self.name, self.spot, self.shape = name, spot, shape


class World:
    def __init__(self):
        self.land, self.water, self.countries = [], [], []
        for feature in data("ne_10m_admin_0_countries"):
            about = feature["properties"]
            shapes = [Shape(polygon[0]) for polygon in rings(feature)]      # a hole is another country, which is drawn too
            self.land += shapes
            spot = np.array([float(value) for value in project(about["LABEL_X"], about["LABEL_Y"])])
            self.countries.append(Country(about["NAME"], spot, max(shapes, key=lambda shape: np.prod(shape.high - shape.low))))
        for feature in data("ne_50m_lakes"):
            self.water += [Shape(polygon[0]) for polygon in rings(feature)]

    def draw(self, image, view, colours, line):
        """Everything that this view shows."""
        pen, level = ImageDraw.Draw(image), max(8, math.ceil(math.log2(view.scale)))
        low, high = view.low, view.high
        if high[1] > 1:                             # below the map there is more of Antarctica
            pen.rectangle((0, (1 - low[1]) * view.scale - 1, *image.size), fill=colours["land"])
        for shapes, inside, edge in ((self.land, colours["land"], colours["border"]), (self.water, colours["water"], None)):
            for shape in shapes:
                if shape.high[1] < low[1] or shape.low[1] > high[1] or (shape.high - shape.low).max() * view.scale < 1:
                    continue
                for turn in range(math.ceil(low[0] - shape.high[0]), math.floor(high[0] - shape.low[0]) + 1):
                    points = _inside(shape.simple(level), low - (turn, 0), high - (turn, 0))
                    if len(points) < 3:
                        continue
                    spots = view.pixels(points + (turn, 0))
                    flat = spots.ravel().tolist()
                    pen.polygon(flat, fill=inside)
                    if edge:
                        # A country that is cut at the date line has no border there.
                        cut = ((points[:, 0] < EDGE) | (points[:, 0] > 1 - EDGE)).nonzero()[0]
                        if not len(cut):
                            pen.line(flat, fill=edge, width=line)
                        else:
                            for part in np.split(spots, cut):
                                if len(part) > 1:
                                    pen.line(part.ravel().tolist(), fill=edge, width=line)


class View:
    """The part of the world that a picture shows: its middle, and its width as a share of the world."""

    def __init__(self, middle, wide, size):
        self.size, self.wide = size, wide
        tall = self.wide * size[1] / size[0]
        self.middle = np.array([middle[0], 0.5 if tall > 1 else min(1 - tall / 2, max(tall / 2, middle[1]))])
        self.scale = size[0] / self.wide
        half = np.array([self.wide, tall]) / 2
        self.low, self.high = self.middle - half, self.middle + half

    def pixels(self, points):
        return (np.asarray(points) - self.low) * self.scale

    def place(self, spot):
        """The pixel of one place, in the copy of the world that is nearest to the middle."""
        return self.pixels(spot + np.array([round(self.middle[0] - spot[0]), 0]))


def fitting(points, size, room):
    """The middle and width of the view that shows all of these points. The whole world is wide enough for every journey, but not always high enough."""
    low, high = points.min(0), points.max(0)
    across, down = (high - low) * room
    return (low + high) / 2, max(min(across, 1.0), min(down, 1.0) * size[0] / size[1])
