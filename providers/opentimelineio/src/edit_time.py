"""Exact clocks before conversion to OTIO's floating-point RationalTime."""

from fractions import Fraction
import re


class EditError(ValueError):
    """An edit could not be represented as requested."""


def rational(value):
    if isinstance(value, bool) or not isinstance(value, (int, float, str, Fraction)):
        raise EditError(f"Invalid time or rate {value!r}")
    try:
        return Fraction(str(value))
    except (ValueError, ZeroDivisionError) as exc:
        raise EditError(f"Invalid time or rate {value!r}") from exc


def frame_rate(value):
    rate = rational(value)
    rate = {Fraction("23.976"): Fraction(24000, 1001),
            Fraction("29.97"): Fraction(30000, 1001),
            Fraction("59.94"): Fraction(60000, 1001),
            Fraction("119.88"): Fraction(120000, 1001)}.get(rate, rate)
    if not 1 <= rate <= 120:
        raise EditError("Frame rate must be from 1 to 120")
    return rate


def nearest(value):
    """Round ties up, including on a source with a negative start."""
    return (value + Fraction(1, 2)).__floor__()


def timecode(value, rate):
    match = re.fullmatch(r"(\d{2}):(\d{2}):(\d{2})([:;])(\d{2,3})", value)
    if not match:
        raise EditError("timecode_start must use HH:MM:SS:FF or HH:MM:SS;FF")
    hour, minute, second, frame = map(int, (*match.groups()[:3], match[5]))
    nominal = nearest(rate)
    if hour > 23 or minute > 59 or second > 59 or frame >= nominal:
        raise EditError(f"timecode_start out of range: {value}")
    drop = match[4] == ";"
    if drop and rate not in (Fraction(30000, 1001), Fraction(60000, 1001)):
        raise EditError("Drop-frame requires 30000/1001 or 60000/1001")
    minutes = 60 * hour + minute
    skipped = 0
    if drop:
        per_minute = nominal // 15
        if minute % 10 and second == 0 and frame < per_minute:
            raise EditError(f"timecode_start names a skipped drop-frame label: {value}")
        skipped = per_minute * (minutes - minutes // 10)
    return (minutes * 60 + second) * nominal + frame - skipped, drop


def drift_segments(start, end, origin, offset, speed, source_rate, edit_rate, tolerance,
                   source_start=Fraction(0), source_end=None):
    """Build contiguous, unit-speed playback spans on output edit ticks.

    The source starts are on the source grid. Within a span the error is
    affine, so checking both endpoints bounds every interior sample.
    """
    if speed <= 0 or start >= end or tolerance <= 0:
        raise EditError("Invalid clock span")
    result = []
    at = start
    while at < end:
        wanted = (origin + Fraction(at, 1) / edit_rate - offset) / speed
        allowed = tolerance
        tick = max(0, nearest((wanted - source_start) * source_rate))
        if source_end is not None:
            last_tick = ((source_end - source_start - 1 / Fraction(edit_rate)) * source_rate).__floor__()
            if last_tick < 0:
                raise EditError("Source is shorter than one output tick")
            if tick > last_tick:    # The recording ends here, so its last frame is held.
                tick, allowed = last_tick, tolerance + 1 / Fraction(source_rate)
        source = source_start + Fraction(tick, 1) / source_rate
        error = offset + source * speed - origin - Fraction(at, 1) / edit_rate
        delta = (speed - 1) / edit_rate
        if abs(error) > allowed:
            raise EditError("Source grid cannot meet the clock error bound")
        # A span owns ticks [at, stop). The next span resets the error at stop.
        possible = end - at
        if source_end is not None:
            possible = min(possible, ((source_end - source) * edit_rate).__floor__())
        if delta:
            room = max(0, allowed - error if delta > 0 else allowed + error)
            possible = min(possible, 1 + room // abs(delta))
        last_error = error + (possible - 1) * delta
        result.append((at, at + possible, source, max(abs(error), abs(last_error))))
        at += possible
    return result
