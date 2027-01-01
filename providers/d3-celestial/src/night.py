"""Reads the text: a place, a local date and time, and the words to print."""
import datetime
import json
import math
import os
import re
import unicodedata
import zoneinfo

from stop import Stop

DATES = ("%Y-%m-%d", "%Y/%m/%d", "%d %B %Y", "%d %b %Y", "%B %d %Y", "%b %d %Y")
TIMES = ("%H:%M", "%H:%M:%S", "%I:%M %p", "%I %p", "%I:%M%p", "%I%p")
FIRST, LAST = 1800, 2050        # the years that the orbits of the planets are good for


def plain(name):
    name = unicodedata.normalize("NFKD", name).casefold()
    return " ".join("".join(c if c.isalnum() else " " for c in name if not unicodedata.combining(c)).split())


def read(path):
    with open(path, "rb") as file:
        data = file.read()
    try:
        text = data.decode("utf-16" if data[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig")
    except UnicodeDecodeError as exc:
        raise Stop("input.unreadable", "the text is not UTF-8", "save it as UTF-8") from exc
    lines = [" ".join(line.split()) for line in text.splitlines() if line.strip()]
    if len(lines) < 2:
        raise Stop("input.invalid", "the text needs a place on line 1 and a date with a time on line 2",
                   "write for example: Paris, France and below it: 2019-06-21 22:30")
    if len(lines) > 6:
        raise Stop("input.invalid", f"there are {len(lines) - 2} lines of words, but room for 4", "use fewer lines")
    return lines[0], moment(lines[1]), lines[2:]


def moment(text):
    clean = " ".join(re.sub(r"(?<=\d)T(?=\d)|,", " ", text).split())
    for day in DATES:
        for hour in TIMES:
            try:
                found = datetime.datetime.strptime(clean, f"{day} {hour}")
            except ValueError:
                continue
            if not FIRST <= found.year <= LAST:
                raise Stop("input.invalid", f"the year {found.year} is outside {FIRST} to {LAST}", "use a year in this range")
            return found
    raise Stop("input.invalid", f"{text!r} is not a date with a time", "write it as 2019-06-21 22:30, or as 21 June 2019 10:30 pm")


def cities():
    from sky import folder
    with open(os.path.join(folder("map"), "ne_10m_populated_places.geojson"), encoding="utf-8") as file:
        return [feature["properties"] for feature in json.load(file)["features"]]


def _apart(a, north, east):
    """Degrees between a city and a point."""
    one, two, turn = math.radians(a["LATITUDE"]), math.radians(north), math.radians(a["LONGITUDE"] - east)
    return math.degrees(math.acos(max(-1.0, min(1.0, math.sin(one) * math.sin(two) + math.cos(one) * math.cos(two) * math.cos(turn)))))


def place(text):
    """(name to print, degrees north, degrees east, time zone, the city that was found)."""
    towns = cities()
    at = re.fullmatch(r"(.*?)\s*@\s*([-+]?\d+(?:\.\d+)?)\s*[, ]\s*([-+]?\d+(?:\.\d+)?)", text)
    if at:
        name, north, east = at[1], float(at[2]), float(at[3])
        if abs(north) > 90 or abs(east) > 180:
            raise Stop("input.invalid", f"{at[2]}, {at[3]} is not a place on Earth", "give degrees north, then degrees east")
        country = city = None
    else:
        parts = [plain(part) for part in text.split(",")]
        found = [town for town in towns if parts[0] and parts[0] in {
            plain(value) for key, value in town.items() if value and (key in ("NAME", "NAMEASCII", "NAMEALT") or key.startswith("NAME_"))}]
        for part in parts[1:]:
            wider = {"usa": "united states of america", "us": "united states of america", "uk": "united kingdom"}.get(part, part)
            found = [town for town in found if wider in {plain(str(town[key])) for key in ("ADM0NAME", "ADM1NAME", "ISO_A2", "ADM0_A3", "SOV0NAME") if town[key]}]
        if not found:
            raise Stop("input.unknown-place", f"{text!r} is not in the list of cities",
                       "check the spelling, take a larger city nearby, or give the point, such as: Our cabin @ 61.2, 8.5")
        best = max(found, key=lambda town: (parts[0] in (plain(town["NAME"]), plain(town["NAMEASCII"])), town["POP_MAX"], -town["NE_ID"]))
        name, north, east, country = text, best["LATITUDE"], best["LONGITUDE"], best["ADM0_A3"]
        city = ", ".join(best[key] for key in ("NAME", "ADM1NAME", "ADM0NAME") if best[key])
        if best["TIMEZONE"]:
            return name, north, east, best["TIMEZONE"], city
    # Without a time zone of its own, a place takes the one of the closest city, in its own country if there is one.
    timed = [town for town in towns if town["TIMEZONE"]]
    near = [town for town in timed if town["ADM0_A3"] == country] or timed
    return name, north, east, min(near, key=lambda town: _apart(town, north, east))["TIMEZONE"], city


def to_utc(local, zone, offset):
    """(UTC, hours ahead of UTC)."""
    if offset.strip().lower() != "auto":
        parts = re.fullmatch(r"\s*(?:utc|gmt)?\s*([-+\u2212]?)(\d{1,2})(?::?([0-5]\d))?\s*", offset, re.IGNORECASE)
        if not parts or int(parts[2]) > 14:
            raise Stop("input.invalid", f"utc_offset {offset!r} is not a time zone", "write it as +5:30 or -4")
        ahead = datetime.timedelta(hours=int(parts[2]), minutes=int(parts[3] or 0)) * (-1 if parts[1] in ("-", "\u2212") else 1)
    else:
        ahead = local.replace(tzinfo=zoneinfo.ZoneInfo(zone)).utcoffset()
    return local - ahead, ahead.total_seconds() / 3600
