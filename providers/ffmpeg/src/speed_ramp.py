"""Speed curves for video.timeline.speed-ramp.

A curve is a list of (source time, speed) points. Between points the speed glides
with the chosen easing. Output time is the integral of 1/speed over source time.
"""
import json
import math

PRESETS = ("impact", "bullet-time", "flash-in", "flash-out", "ramp-up", "ramp-down", "custom")
MIN_SPEED = 0.1
MAX_SPEED = 8.0
MAX_KEYS = 32


def ease(name, p):
    p = min(1.0, max(0.0, p))
    if name == "linear":
        return p
    if name == "ease-in":
        return p * p
    if name == "ease-out":
        return 1 - (1 - p) * (1 - p)
    if name == "ease-in-out":
        return p * p * (3 - 2 * p)
    raise ValueError(f"unknown easing {name!r}")


def read_keyframes(value, duration):
    if isinstance(value, str):
        text = value.strip()
        if not text:
            raise ValueError("custom needs keyframes")
        try:
            value = json.loads(text)
        except ValueError:
            raise ValueError("keyframes must be a list of points, or that list as JSON text") from None
    if not isinstance(value, list) or not value:
        raise ValueError("custom needs 2 to 32 keyframes")
    if not 2 <= len(value) <= MAX_KEYS:
        raise ValueError("custom needs 2 to 32 keyframes")
    points = []
    for item in value:
        if not isinstance(item, dict) or "t" not in item or "speed" not in item:
            raise ValueError("each keyframe needs t and speed")
        try:
            t = float(item["t"])
            speed = float(item["speed"])
        except (TypeError, ValueError):
            raise ValueError("keyframe t and speed must be numbers") from None
        if isinstance(item["t"], bool) or isinstance(item["speed"], bool):
            raise ValueError("keyframe t and speed must be numbers")
        if not math.isfinite(t) or not math.isfinite(speed):
            raise ValueError("keyframe t and speed must be finite numbers")
        if t < 0 or t > duration + 1e-6:
            raise ValueError("keyframe times must stay inside the clip")
        if not MIN_SPEED <= speed <= MAX_SPEED:
            raise ValueError("keyframe speed must be from 0.1 to 8")
        if points and t <= points[-1][0]:
            raise ValueError("keyframe times must increase from one keyframe to the next")
        points.append((t, speed))
    return points


def _clamp_points(points, duration):
    cleaned = []
    for t, speed in points:
        # Keep the last key clamped to the start and the first clamped to
        # the end. Recovery beyond the clip must not replace a slow endpoint.
        if cleaned and cleaned[-1][0] == duration:
            break
        t = min(duration, max(0.0, t))
        speed = min(MAX_SPEED, max(MIN_SPEED, speed))
        if cleaned and t <= cleaned[-1][0] + 1e-9:
            cleaned[-1] = (cleaned[-1][0], speed)
            continue
        cleaned.append((t, speed))
    if cleaned[0][0] > 0:
        cleaned.insert(0, (0.0, cleaned[0][1]))
    if cleaned[-1][0] < duration:
        cleaned.append((duration, cleaned[-1][1]))
    return cleaned


def curve(preset, strength, focus, duration, easing, keyframes=None):
    """Return (points, easing) for a preset. points are (source seconds, speed)."""
    s = float(strength)
    d = float(duration)
    f = focus * d
    chosen = easing or "ease-in-out"

    if preset == "custom":
        return _clamp_points(keyframes, d), chosen

    if preset == "impact":
        fast = 1 + 1.6 * s
        slow = max(MIN_SPEED, 1 - 0.75 * s)
        window = max(0.04, 0.08 * d)
        points = [
            (0.0, fast),
            (f - window, fast),
            (f - window * 0.25, slow),
            (f + window * 0.25, slow),
            (f + window, fast),
            (d, fast),
        ]
        return _clamp_points(points, d), easing or "linear"

    if preset == "bullet-time":
        slow = 1 - 0.85 * s
        span = 0.32 * d
        points = [
            (0.0, 1.0),
            (f - span, 1.0),
            (f, slow),
            (f + span, 1.0),
            (d, 1.0),
        ]
        return _clamp_points(points, d), chosen

    if preset == "flash-in":
        return _clamp_points([(0.0, 1 + 2.5 * s), (d, 1.0)], d), easing or "ease-out"

    if preset == "flash-out":
        return _clamp_points([(0.0, 1.0), (d, 1 + 2.5 * s)], d), easing or "ease-in"

    if preset == "ramp-up":
        start = max(0.35, 1 - 0.5 * s)
        end = 1 + 2.4 * s
        return _clamp_points([(0.0, start), (d, end)], d), chosen

    if preset == "ramp-down":
        start = 1 + 1.0 * s
        end = 1 - 0.75 * s
        return _clamp_points([(0.0, start), (d, end)], d), chosen

    raise ValueError(f"unknown preset {preset!r}")


def speed_at(points, easing, t):
    if t <= points[0][0]:
        return points[0][1]
    if t >= points[-1][0]:
        return points[-1][1]
    for (t0, s0), (t1, s1) in zip(points, points[1:]):
        if t0 <= t <= t1:
            if t1 <= t0:
                return s1
            p = (t - t0) / (t1 - t0)
            return s0 + (s1 - s0) * ease(easing, p)
    return points[-1][1]


def segments(points, easing, duration, count):
    """Split the source into pieces and give each piece one speed.

    Boundaries include the curve points so a sudden change is not averaged away.
    Each speed is the source length divided by the output length of that piece.
    """
    count = max(8, int(count))
    edges = {0.0, float(duration)}
    for i in range(1, count):
        edges.add(duration * i / count)
    for t, _ in points:
        if 0 < t < duration:
            edges.add(t)
    # Merge nearly coincident boundaries instead of dropping source time.
    ordered = [0.0]
    for edge in sorted(edges):
        if edge - ordered[-1] >= 1e-4 and duration - edge >= 1e-4:
            ordered.append(edge)
    ordered.append(float(duration))
    pieces = []
    for a, b in zip(ordered, ordered[1:]):
        samples = 6
        acc = 0.0
        for i in range(samples):
            mid = a + (b - a) * (i + 0.5) / samples
            acc += 1.0 / speed_at(points, easing, mid)
        out_len = (b - a) * acc / samples
        speed = (b - a) / out_len if out_len > 0 else 1.0
        pieces.append((a, b, speed, out_len))
    return pieces


def join_constant_pieces(pieces):
    """Stretch each continuous section of constant speed with one audio filter."""
    joined = []
    for a, b, speed, length in pieces:
        if joined and math.isclose(joined[-1][2], speed, rel_tol=1e-9):
            start, _, speed, prior_length = joined[-1]
            joined[-1] = (start, b, speed, prior_length + length)
        else:
            joined.append((a, b, speed, length))
    return joined
