"""The list of stops, and where they are."""
import difflib
import functools
import json
import os
import re
import sys
import unicodedata

from stop import Stop

WAYS = {"plane": "plane", "fly": "plane", "flight": "plane", "car": "car", "drive": "car", "taxi": "car", "bus": "bus", "train": "train", "rail": "train",
        "ship": "ship", "boat": "ship", "ferry": "ship", "walk": "walk", "hike": "walk", "bike": "bike", "bicycle": "bike"}
COUNTRIES = {"uk": "united kingdom", "great britain": "united kingdom", "england": "united kingdom", "scotland": "united kingdom", "wales": "united kingdom",
             "usa": "united states of america", "us": "united states of america", "united states": "united states of america", "uae": "united arab emirates",
             "czech republic": "czechia", "holland": "netherlands", "south korea": "korea south", "north korea": "korea north", "turkiye": "turkey"}
MOST = 60


def plain(name):
    """Without accents, signs and capitals, so that São Paulo and SAO PAULO are the same."""
    name = unicodedata.normalize("NFKD", re.sub(r"['’`´.]", "", name.replace("ı", "i")).casefold())
    name = "".join(letter for letter in name if unicodedata.category(letter)[0] != "M" or "\u0900" <= letter <= "\u0dff")
    return " ".join(re.sub(r"[^\w\u0900-\u0dff]+", " ", name.replace("&", " and ")).split())


def data(name):
    path = os.path.join(os.environ.get("CW_FILES_DIR") or os.path.join(sys.prefix, "files"), "map", name + ".geojson")
    if not os.path.isfile(path):
        raise Stop("provider.missing-map", "the map is not downloaded yet", "run: bin/cw add geographiclib")
    with open(path, encoding="utf-8") as f:
        return json.load(f)["features"]


@functools.lru_cache
def cities():
    """{plain name: [(people, name, state, country, code, longitude, latitude)]}, the largest first."""
    found = {}
    for feature in data("ne_10m_populated_places_simple"):
        about = feature["properties"]
        city = (max(0, about["pop_max"] or 0), about["name"], about["adm1name"] or "", about["adm0name"], about["iso_a2"], about["longitude"], about["latitude"])
        names = [about["name"], about["nameascii"], about["namepar"], about["meganame"], *re.split(r"[|,;]", about["namealt"] or "")]
        for name in {plain(name or "") for name in names} - {""}:
            found.setdefault(name, []).append(city)
    for same in found.values():
        same.sort(key=lambda city: -city[0])
    return found


class Place:
    def __init__(self, way, label, where, longitude, latitude):
        self.way, self.label, self.where, self.longitude, self.latitude = way, label, where, longitude, latitude

    @property
    def spot(self):
        return round(self.longitude, 4), round(self.latitude, 4)


def find(name, line):
    """The city of this name. A name that fits several cities needs its country, unless one is far larger than the others."""
    city, *more = [part.strip() for part in name.split(",")]
    near = plain(", ".join(more))
    same = cities().get(plain(city), [])
    if not same and more:                       # the comma can be part of the name, as in Washington, D.C.
        # Try the comma in the city name before interpreting any remaining country or region.
        joined = city + ", " + more[0]
        same = cities().get(plain(joined), [])
        if same:
            city, more = joined, more[1:]
            near = plain(", ".join(more))
    if not same:
        close = difflib.get_close_matches(plain(city), cities(), 3, 0.8)
        hint = "did you mean " + " or ".join(cities()[key][0][1] for key in close) + "? If not, " if close else ""
        raise Stop("stop.unknown", f"line {line}: there is no city {city!r} on the map", f"{hint}give the place: {city} @ 24.86, 67.01 (north, then east)")
    if near:
        near = COUNTRIES.get(near, near)
        inside = [found for found in same if near in (plain(found[3]), plain(found[2]), plain(found[4]), plain(found[2] + " " + found[3]), plain(found[2] + " " + found[4]))]
        if not inside:
            raise Stop("stop.unknown", f"line {line}: there is no {city} in {', '.join(more)} on the map; there is one in {_list(same)}", f"give the place: {city} @ 24.86, 67.01 (north, then east)")
        same = inside
    if len(same) > 1 and same[1][0] * 5 > same[0][0]:
        raise Stop("stop.ambiguous", f"line {line}: there is a {city} in {_list(same)}", f"say which one, such as: {same[0][1]}, {same[0][2] if same[0][3] == same[1][3] and same[0][2] else same[0][3]}")
    return same[0]


def _list(same):
    return " and in ".join(", ".join(part for part in (found[2], found[3]) if part) for found in same[:4])


def _number(text, most, line):
    try:
        value = float(text)
    except ValueError:
        value = float("nan")
    if not abs(value) <= most:
        raise Stop("stop.position", f"line {line}: {text.strip()!r} is not a position between -{most} and {most}", "write degrees north, then degrees east: Camp @ 35.88, 76.51")
    return value


def read(path, usual):
    """The stops in their order. `usual` is how one travels when a line does not say it."""
    with open(path, "rb") as f:
        raw = f.read(1 << 20)
    try:
        text = raw.decode("utf-16" if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig")
    except UnicodeDecodeError as exc:
        raise Stop("stops.encoding", "the list is not UTF-8 text", "save it as UTF-8") from exc
    stops = []
    for number, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        way, rest = usual, line
        if ":" in line.split("=")[0]:
            word, rest = (part.strip() for part in line.split(":", 1))
            way = WAYS.get(word.casefold())
            if way is None:
                raise Stop("stop.way", f"line {number}: {word!r} is not a way to travel", "use plane, car, bus, train, ship, bike or walk")
            if not stops:
                raise Stop("stop.way", f"line {number}: the first stop is where the journey starts, so nothing brings you there", "write only the name of the place")
        rest, _, label = (part.strip() for part in rest.partition("="))
        name, at, position = (part.strip() for part in rest.partition("@"))
        if at:
            parts = position.split(",")
            if len(parts) != 2:
                raise Stop("stop.position", f"line {number}: {position!r} is not a position", "write degrees north, then degrees east: Camp @ 35.88, 76.51")
            latitude, longitude = _number(parts[0], 84, number), _number(parts[1], 180, number)
            label = label or name
            stop = Place(way, label, f"{latitude:g}, {longitude:g}", longitude, latitude)
        elif name:
            found = find(name, number)
            label = label or name.split(",")[0].strip()
            stop = Place(way, label, ", ".join(part for part in (found[1], found[3]) if part), found[5], found[6])
        else:
            raise Stop("stop.empty", f"line {number} has no place", "write the name of a city")
        if stops and stops[-1].spot == stop.spot:
            raise Stop("stop.twice", f"line {number}: {label or stop.where} is where the journey already is", "take one of the two lines out")
        stops.append(stop)
    if len(stops) < 2:
        raise Stop("stops.too-few", f"a journey needs at least 2 places, and there {'is 1' if stops else 'are none'}", "write one place on each line")
    if len(stops) > MOST:
        raise Stop("stops.too-many", f"there are {len(stops)} places, and at most {MOST} are possible", "make several videos and join them")
    return stops
