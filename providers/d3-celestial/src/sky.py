"""Where everything stands above a place. Directions are unit vectors: x to the east, y to the north, z straight up.

The moon follows the largest terms of Meeus, Astronomical Algorithms, chapter 47, and is right to about a tenth of its
own width in most places of its orbit; the planets follow the approximate orbits of JPL, right to a few arc minutes.
"""
import json
import math
import os
import sys

from stop import Stop

EARTH = 6378.14         # km
# argument (D, M, M', F), then the terms of longitude and distance of the moon
LONGITUDE = [(0, 0, 1, 0, 6.288774, -20905.355), (2, 0, -1, 0, 1.274027, -3699.111), (2, 0, 0, 0, 0.658314, -2955.968),
             (0, 0, 2, 0, 0.213618, -569.925), (0, 1, 0, 0, -0.185116, 48.888), (0, 0, 0, 2, -0.114332, -3.149),
             (2, 0, -2, 0, 0.058793, 246.158), (2, -1, -1, 0, 0.057066, -152.138), (2, 0, 1, 0, 0.053322, -170.733),
             (2, -1, 0, 0, 0.045758, -204.586), (0, 1, -1, 0, -0.040923, -129.620), (1, 0, 0, 0, -0.034720, 108.743),
             (0, 1, 1, 0, -0.030383, 104.755), (2, 0, 0, -2, 0.015327, 10.321)]
LATITUDE = [(0, 0, 0, 1, 5.128122), (0, 0, 1, 1, 0.280602), (0, 0, 1, -1, 0.277693), (2, 0, 0, -1, 0.173237),
            (2, 0, -1, 1, 0.055413), (2, 0, -1, -1, 0.046271), (2, 0, 0, 1, 0.032573), (0, 0, 2, 1, 0.017198)]


def folder(name):
    path = os.path.join(os.environ.get("CW_FILES_DIR") or os.path.join(sys.prefix, "files"), name)
    if not os.path.isdir(path):
        raise Stop("provider.missing-files", "the sky is not downloaded yet", "run: bin/cw add d3-celestial")
    return path


def load(name):
    with open(os.path.join(folder("sky"), name), encoding="utf-8") as file:
        return json.load(file)


def vector(right, up):
    right, up = math.radians(right), math.radians(up)
    return math.cos(up) * math.cos(right), math.cos(up) * math.sin(right), math.sin(up)


def _times(rows, v):
    return tuple(sum(a * b for a, b in zip(row, v)) for row in rows)


def _product(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def _turn(axis, degrees):
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    i, j = [(1, 2), (2, 0), (0, 1)][axis]
    rows = [[float(a == b) for b in range(3)] for a in range(3)]
    rows[i][i] = rows[j][j] = c
    rows[i][j], rows[j][i] = s, -s
    return rows


class Sky:
    def __init__(self, utc, north, east):
        self.north = north
        day = (utc - utc.replace(year=2000, month=1, day=1, hour=12, minute=0, second=0)).total_seconds() / 86400
        self.t = t = day / 36525                                        # centuries since 2000
        self.tilt = 23.439291 - 0.0130042 * t
        # The axis of the Earth moves slowly: turn the stars of the year 2000 to those of the date (IAU 1976).
        zeta = (2306.2181 * t + 0.30188 * t * t) / 3600
        z = (2306.2181 * t + 1.09468 * t * t) / 3600
        theta = (2004.3109 * t - 0.42665 * t * t) / 3600
        precess = _product(_turn(2, -z), _product(_turn(1, theta), _turn(2, -zeta)))
        spin = 280.46061837 + 360.98564736629 * day + 0.000387933 * t * t + east     # local sidereal time
        level = [[0, 1, 0], [-math.sin(math.radians(north)), 0, math.cos(math.radians(north))],
                 [math.cos(math.radians(north)), 0, math.sin(math.radians(north))]]
        self.of_date = _product(level, _turn(2, spin))
        self.of_2000 = _product(self.of_date, precess)

    def star(self, right, up):
        return _times(self.of_2000, vector(right, up))

    def bodies(self):
        """Direction of the sun, the moon and the planets that the eye can see, and how much of the moon is lit."""
        orbits = load("planets.json")
        earth = self._orbit(orbits["ter"])
        found = {"Sun": self._seen([-value for value in earth])}
        for key in ("mer", "ven", "mar", "jup", "sat"):
            found[orbits[key]["en"]] = self._seen([a - b for a, b in zip(self._orbit(orbits[key]), earth)])
        t = self.t
        mean = 218.3164477 + 481267.88123421 * t - 0.0015786 * t * t
        angles = (297.8501921 + 445267.1114034 * t - 0.0018819 * t * t, 357.5291092 + 35999.0502909 * t,
                  134.9633964 + 477198.8675055 * t + 0.0087414 * t * t, 93.2720950 + 483202.0175233 * t - 0.0036539 * t * t)

        def argument(term):
            return math.radians(sum(a * b for a, b in zip(term, angles)))
        along = mean + sum(term[4] * math.sin(argument(term)) for term in LONGITUDE)
        above = sum(term[4] * math.sin(argument(term)) for term in LATITUDE)
        far = 385000.56 + sum(term[5] * math.cos(argument(term)) for term in LONGITUDE)
        centre = _times(self.of_date, _times(_turn(0, -self.tilt), vector(along, above)))
        # The moon is so close that it stands lower for us than for the centre of the Earth.
        moon = (centre[0], centre[1], centre[2] - EARTH / far)
        size = math.sqrt(sum(value * value for value in moon))
        found["Moon"] = tuple(value / size for value in moon)
        apart = sum(a * b for a, b in zip(centre, found["Sun"]))
        waxing = math.sin(math.radians(angles[0])) > 0
        return found, (1 - apart) / 2, waxing

    def _orbit(self, planet):
        """Position in the plane of the Earth's orbit of 2000, from the approximate elements."""
        e = planet["elements"][0]
        a, off, tip, mean, near, node = (e[key] + e["d" + key] * self.t for key in ("a", "e", "i", "L", "W", "N"))
        anomaly = math.radians((mean - near + 180) % 360 - 180)
        middle = anomaly
        for _ in range(12):
            middle -= (middle - off * math.sin(middle) - anomaly) / (1 - off * math.cos(middle))
        flat = (a * (math.cos(middle) - off), a * math.sqrt(1 - off * off) * math.sin(middle), 0.0)
        return _times(_turn(2, -node), _times(_turn(0, -tip), _times(_turn(2, node - near), flat)))

    def _seen(self, v):
        size = math.sqrt(sum(value * value for value in v))
        return _times(self.of_2000, _times(_turn(0, -23.439291), [value / size for value in v]))


def on_map(v):
    """The point on a round map of the sky: straight up is the middle, the horizon has radius 1, east is on the left."""
    deep = max(1 + v[2], 1e-6)
    return -v[0] / deep, -v[1] / deep


def height(v):
    return math.degrees(math.asin(max(-1.0, min(1.0, v[2]))))


def compass(v):
    return math.degrees(math.atan2(v[0], v[1])) % 360
