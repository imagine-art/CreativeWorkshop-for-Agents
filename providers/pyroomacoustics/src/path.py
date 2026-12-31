"""Where the sound is at each moment."""
import re

import numpy as np

from stop import Stop

SIDES = {"front": 0, "ahead": 0, "front right": 45, "right": 90, "back right": 135, "behind": 180, "back": 180, "back left": -135, "left": -90, "front left": -45}
MOST = 500


def _spot(text, line, before):
    """(angle, height, metres). What is not said stays as it was."""
    angle, height, away = before
    for part in (part.strip().casefold() for part in text.split(",")):
        words = " ".join(part.replace("-", " ").split()) if not re.search(r"\d", part) else part
        number = re.fullmatch(r"([+-]?\d+(?:\.\d+)?)\s*°?", part)
        tilt = re.fullmatch(r"(up|down)\s+(\d+(?:\.\d+)?)\s*°?", part)
        far = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(?:m|metres?|meters?)", part)
        if words in SIDES:
            angle = SIDES[words]
        elif words == "above":
            height = 90
        elif words == "level":
            height = 0
        elif number and abs(float(number[1])) <= 360:
            angle = float(number[1])
        elif tilt and float(tilt[2]) <= (90 if tilt[1] == "up" else 40):
            height = float(tilt[2]) * (1 if tilt[1] == "up" else -1)
        elif far and 0.3 <= float(far[1]) <= 20:
            away = float(far[1])
        else:
            raise Stop("path.spot", f"line {line}: {part!r} is not a place", "use front, right, behind, left, front left, above, degrees such as 120, up 30, down 20 (at most 40), or a distance of 0.3 to 20 m such as 2 m")
    return angle, height, away


def read(path, away, seconds):
    """[(second, angle, height, metres)] in the order of time."""
    with open(path, "rb") as f:
        raw = f.read(1 << 20)
    try:
        text = raw.decode("utf-16" if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig")
    except UnicodeDecodeError as exc:
        raise Stop("path.encoding", "the list of places is not UTF-8 text", "save it as UTF-8") from exc
    spots, now = [], (0, 0, away)
    for number, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        found = re.fullmatch(r"(?:(\d+):)?(\d+):(\d\d(?:\.\d+)?)\s+(.+)", line)
        if not found or float(found[3]) >= 60 or (found[1] and int(found[2]) >= 60):
            raise Stop("path.line", f"line {number} is not a time and a place: {line[:60]!r}", "write lines such as: 0:05 front left, up 30, 2 m")
        time = int(found[1] or 0) * 3600 + int(found[2]) * 60 + float(found[3])
        if spots and time <= spots[-1][0]:
            raise Stop("path.order", f"line {number}: this time is not after the time of the line before", "put the lines in the order of their times")
        if time > seconds + 0.01:
            raise Stop("path.after-end", f"line {number}: the sound is already over, it lasts {seconds:.2f} seconds", "use an earlier time")
        now = _spot(found[4], number, now)
        spots.append((time, *now))
    if not spots:
        raise Stop("path.empty", "the list has no places", "write lines such as: 0:05 left")
    if len(spots) > MOST:
        raise Stop("path.too-long", f"the list has {len(spots)} places, and at most {MOST} are possible", "use fewer places")
    return spots


def along(spots, times):
    """(angle, height, metres) at these times. Between two places it goes the shorter way round, and to the right when both are the same."""
    at = np.array([spot[0] for spot in spots])
    angle = [float(spots[0][1])]
    for spot in spots[1:]:
        turn = (spot[1] - angle[-1]) % 360
        angle.append(angle[-1] + (turn if turn <= 180 else turn - 360))
    return (np.interp(times, at, angle), np.interp(times, at, [spot[2] for spot in spots]),
            np.exp(np.interp(times, at, np.log([spot[3] for spot in spots]))))


def circle(settings, times):
    """Round the listener, or in one place."""
    angle = np.full(len(times), float(settings.get("angle", 0)))
    if settings.get("motion", "circle") == "circle":
        angle += times / float(settings.get("turn_seconds", 10)) * (360 if settings.get("direction", "clockwise") == "clockwise" else -360)
    return angle, np.full(len(times), float(settings.get("height", 0))), np.full(len(times), float(settings.get("distance", 1.5)))
