"""When each picture of a slideshow is on screen. Plain arithmetic, so it can be tested without FFmpeg."""
import json
import math

LONGEST = 600          # seconds
MOST_PICTURES = 100
SETTLE = 0.2           # seconds a zoom takes to settle after a change


def dimensions(source_width, source_height, width, height):
    """Scale both axes together when the first photo determines the video shape."""
    scale = width / source_width if width else height / source_height if height else 1
    scale = min(scale, 3840 / max(source_width, source_height))
    return round(source_width * scale), round(source_height * scale)


def read_beats(path):
    """The beat times of a beats.json, in rising order."""
    try:
        with open(path, "rb") as f:
            times = json.load(f)["beats_sec"]
        if not isinstance(times, list) or any(isinstance(t, bool) for t in times):
            raise ValueError("expected an array of beat times")
        times = [float(t) for t in times]
    except (OSError, ValueError, KeyError, TypeError, OverflowError) as exc:
        raise ValueError("the beats file has no list of beat times") from exc
    if not times:
        raise ValueError("the beats file holds no beats")
    if any(not math.isfinite(t) or t < 0 for t in times):
        raise ValueError("beat times must be zero or more")
    return sorted(times)


def plan(count, *, fps, seconds, every=1, first=1, beats=None, music=None):
    """The video as (picture number, frames) runs, in order.

    count is the number of pictures, music the length of the song in seconds. Beat times are rounded to
    the nearest frame, each on its own, so a long song never drifts away from its beat.
    """
    if beats:
        # Count a simultaneous beat once, before selecting every nth beat
        # and estimating the last interval. Keep distinct sub-frame times.
        beats = sorted(set(beats))
        gaps = sorted(b - a for a, b in zip(beats, beats[1:]))
        changes = beats[first - 1::every]
        length = music or beats[-1] + (gaps[len(gaps) // 2] if gaps else seconds)
    else:
        length = music or count * seconds
        changes = [n * seconds for n in range(1, math.ceil(min(length, LONGEST + 1) / seconds))]
    if length > LONGEST:
        raise OverflowError(f"the video would last {length:.0f} s and the limit is {LONGEST} s")
    total = max(1, round(length * fps))
    edges = [0] + sorted({round(t * fps) for t in changes if 0 < round(t * fps) < total}) + [total]
    return [(n % count, end - start) for n, (start, end) in enumerate(zip(edges, edges[1:]))]


def zoom_expression(punch, drift, fps):
    """The zoom of each frame of one picture, counted from 0 by FFmpeg's `on`.

    punch is a short extra zoom that settles after the change, drift the zoom gained every second.
    """
    parts = ["1"]
    if punch > 0:
        parts.append(f"{punch}*pow(max(0,1-on/{max(1, round(SETTLE * fps))}),2)")
    if drift > 0:
        parts.append(f"{drift}*on/{fps}")
    return "+".join(parts)
