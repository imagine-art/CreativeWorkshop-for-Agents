"""From places on the earth to places in the picture. All of these keep areas true, as coloured maps need."""
import math

A1, A2, A3, A4, HALF = 1.340264, -0.081106, 0.000893, 0.003796, math.sqrt(3) / 2
VIEWS = {       # middle of the map, and west, south, east and north of what it shows. The first one that fits is taken.
    "south-asia": ((79, 22), (60, 5, 98, 38)), "middle-east": ((46, 29), (25, 12, 64, 43)), "southeast-asia": ((116, 8), (92, -11, 141, 28)),
    "europe": ((15, 53), (-11, 35, 41, 71)), "africa": ((18, 2), (-19, -35.5, 52, 38)), "south-america": ((-60, -20), (-82, -55.5, -34, 13)),
    "north-america": ((-96, 42), (-150, 9, -58, 72)), "oceania": ((148, -22), (113, -47, 179, -1)), "asia": ((88, 30), (36, -10, 142, 54))}


def world(lon, lat):
    """Equal Earth"""
    t = math.asin(HALF * math.sin(math.radians(lat)))
    t2 = t * t
    t6 = t2 ** 3
    return (math.radians(lon) * math.cos(t) / (HALF * (A1 + 3 * A2 * t2 + t6 * (7 * A3 + 9 * A4 * t2))), -t * (A1 + A2 * t2 + t6 * (A3 + A4 * t2)))


def around(lon0, lat0):
    """Lambert's map around one place. None for the other side of the earth."""
    sin0, cos0 = math.sin(math.radians(lat0)), math.cos(math.radians(lat0))

    def project(lon, lat):
        turn, up = math.radians(lon - lon0), math.radians(lat)
        sin, cos = math.sin(up), math.cos(up)
        facing = sin0 * sin + cos0 * cos * math.cos(turn)
        if facing < -0.5:
            return None
        k = math.sqrt(2 / (1 + facing))
        return k * cos * math.sin(turn), -k * (cos0 * sin - sin0 * cos * math.cos(turn))
    return project


def _cone(lon0, lat0, south, north):
    """Albers"""
    n = (math.sin(math.radians(south)) + math.sin(math.radians(north))) / 2
    c = math.cos(math.radians(south)) ** 2 + 2 * n * math.sin(math.radians(south))
    rho0 = math.sqrt(c - 2 * n * math.sin(math.radians(lat0))) / n

    def project(lon, lat):
        turn = n * math.radians((lon - lon0 + 180) % 360 - 180)
        rho = math.sqrt(c - 2 * n * math.sin(math.radians(lat))) / n
        return rho * math.sin(turn), rho * math.cos(turn) - rho0
    return project


def usa():
    """The usual map of the United States, with Alaska at a third of its size and Hawaii at the lower left."""
    main, alaska, hawaii = _cone(-96, 38, 29.5, 45.5), _cone(-154, 58.5, 55, 65), _cone(-157, 20.5, 8, 18)

    def project(lon, lat):
        if lat > 50:
            x, y = alaska(lon, lat)
            return x * 0.35 - 0.3, y * 0.35 + 0.2
        if lon < -140:
            x, y = hawaii(lon, lat)
            return x - 0.17, y + 0.215
        return main(lon, lat)
    return project


def frame(project, box):
    """left, top, right, bottom of a piece of the earth"""
    west, south, east, north = box
    points = [project(west + (east - west) * i / 24, south + (north - south) * j / 24) for i in range(25) for j in range(25)]
    return bounds([points])


def bounds(rings):
    points = [point for ring in rings for point in ring if point]
    return min(p[0] for p in points), min(p[1] for p in points), max(p[0] for p in points), max(p[1] for p in points)


def clip(ring, width, height, over=4):
    """The part of a ring inside the picture, with its edges just outside."""
    for axis, limit, keep in ((0, -over, 1), (0, width + over, -1), (1, -over, 1), (1, height + over, -1)):
        out = []
        for i, point in enumerate(ring):
            before = ring[i - 1]
            inside, was = (point[axis] - limit) * keep >= 0, (before[axis] - limit) * keep >= 0
            if inside != was:
                share = (limit - before[axis]) / (point[axis] - before[axis])
                out.append((before[0] + share * (point[0] - before[0]), before[1] + share * (point[1] - before[1])))
            if inside:
                out.append(point)
        ring = out
        if len(ring) < 3:
            return []
    return ring


def thin(ring, step=0.45):
    """Without points that nobody can see."""
    out = [ring[0]]
    for point in ring[1:]:
        if abs(point[0] - out[-1][0]) >= step or abs(point[1] - out[-1][1]) >= step:
            out.append(point)
    return out if len(out) > 2 else []


def area(ring):
    return abs(sum(ring[i - 1][0] * p[1] - p[0] * ring[i - 1][1] for i, p in enumerate(ring))) / 2
