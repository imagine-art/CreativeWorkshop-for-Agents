"""Where to point the crop so faces stay in it. Plain arithmetic: no video, no files.

It behaves like a careful camera operator: locked off when one framing works for the whole shot,
easing over when someone moves, and never cutting anyone in half. A shot it cannot frame well
(nobody there, or people too far apart) comes back as None, meaning "show the whole picture".
"""
import math

STEP = 0.1             # seconds between decisions
COMFORT = 0.07         # how far off centre a face may drift, as a share of the frame, before the camera moves
SOFTNESS = 0.45        # seconds over which a move eases in and out
AIR = 0.3              # room kept beside a face, as a share of its size
MINOR = 0.5            # faces smaller than this share of the biggest one are in the background
PRESENT = 0.3          # a face must be there for this share of the shot to matter
MISFIT = 0.1           # share of a shot in which people may not all fit before it shows the whole picture


def plan(faces, shots, length, frame, centre=0.5):
    """One entry per shot: None, or [(time, left edge)] with straight lines between.

    faces  [[(time, low edge, high edge)]] along the direction the crop can move, in pixels
    shots  [(start, end)] in seconds
    length, frame   size of the picture and of the crop in that direction, in pixels
    centre          where in the frame a face should sit
    """
    out, camera = [], None
    for start, end in shots:
        path = _shot(faces, start, end, length, frame, centre, camera)
        out.append(path)
        camera = path[-1][1] if path else None
    return out


def _shot(faces, start, end, length, frame, centre, camera):
    here = [[b for b in face if start - 1e-3 <= b[0] < end - 1e-3] for face in faces]
    here = [f for f in here if len(f) > 1 and f[-1][0] - f[0][0] >= PRESENT * (end - start) - 0.4]
    if not here:
        return None
    size = {id(f): _median([high - low for _, low, high in f]) for f in here}
    here = [f for f in here if size[id(f)] >= MINOR * max(size.values())]

    count = max(2, math.ceil((end - start) / STEP) + 1)
    times = [start + (end - start) * n / (count - 1) for n in range(count)]
    far = length - frame
    want, low, high, misfit, seen = [], [], [], 0, 0
    for t in times:
        boxes = [b for b in (_at(f, t) for f in here) if b]
        if not boxes:
            want.append(None), low.append(0.0), high.append(far)
            continue
        seen += 1
        left, right = min(b[0] for b in boxes), max(b[1] for b in boxes)
        air = AIR * sum(b[1] - b[0] for b in boxes) / len(boxes)
        target = min(max((left + right) / 2 - centre * frame, 0.0), far)
        first, last = max(0.0, right + air - frame), min(far, left - air)      # framings that hold everyone
        misfit += right - left > frame
        if first > last:
            # Give up the extra air before cutting into a face.
            first, last = max(0.0, right - frame), min(far, left)
            if first > last:
                first = last = target
        target = min(max(target, first), last)
        first, last = max(first, target - COMFORT * frame), min(last, target + COMFORT * frame)
        want.append(target), low.append(first), high.append(last)
    if misfit > MISFIT * seen:
        return None

    # stay still for as long as one framing works; after that move only as much as needed
    floor, ceiling, held = low[0], high[0], 1
    while held < count and max(floor, low[held]) <= min(ceiling, high[held]):
        floor, ceiling, held = max(floor, low[held]), min(ceiling, high[held]), held + 1
    if camera is None or not floor <= camera <= ceiling:       # a cut that changes nothing keeps the framing
        camera = min(max(_median([w for w in want[:held] if w is not None] or [far / 2]), floor), ceiling)
    if held == count:
        return [(start, camera), (end, camera)]
    path = []
    for first, last in zip(low, high):
        camera = min(max(camera, first), last)
        path.append(camera)
    return _straighten(list(zip(times, _soften(path, SOFTNESS / (times[1] - times[0])))))


def _at(face, t):
    """The face's box at a time, between two sightings if need be."""
    if not face[0][0] - 0.11 <= t <= face[-1][0] + 0.21:
        return None
    if t <= face[0][0]:
        return face[0][1:]
    for (t0, a0, b0), (t1, a1, b1) in zip(face, face[1:]):
        if t <= t1:
            k = (t - t0) / (t1 - t0) if t1 > t0 else 0
            return a0 + (a1 - a0) * k, b0 + (b1 - b0) * k
    return face[-1][1:]


def _soften(path, sigma):
    reach = math.ceil(3 * sigma)
    weights = [math.exp(-0.5 * (n / sigma) ** 2) for n in range(-reach, reach + 1)]
    whole, last = sum(weights), len(path) - 1
    return [sum(w * path[min(max(i + n - reach, 0), last)] for n, w in enumerate(weights)) / whole
            for i in range(len(path))]


def _straighten(points):
    """Drop points that lie on the line between their neighbours, within a third of a pixel."""
    kept = [points[0]]
    begin = 0
    for end in range(2, len(points)):
        (t0, x0), (t1, x1) = points[begin], points[end]
        if any(abs(x0 + (x1 - x0) * (t - t0) / (t1 - t0) - x) > 0.34 for t, x in points[begin + 1:end]):
            begin = end - 1
            kept.append(points[begin])
    return kept + [points[-1]]


def _median(values):
    values = sorted(values)
    return (values[(len(values) - 1) // 2] + values[len(values) // 2]) / 2
