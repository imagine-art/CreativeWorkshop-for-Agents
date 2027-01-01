"""Measure how the picture moves in one video and move another video the same way.

A camera position is four numbers against the first frame: where the camera looks (x, y), how far it is zoomed in and
how far the picture is turned. Distances are shares of the picture's diagonal, so both videos can have any size and
shape. This is a flat move: it shifts, enlarges and turns the picture and does not invent a new point of view.
"""

import json
import math
import os
import tempfile
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import cv2
import numpy as np

from surface import Clip, encode

SIDE = 640              # the reference is measured at this size
POINTS = 400
MIN_POINTS = 20
AGREE = .5              # share of the points that has to move as one picture
SPREAD = .2             # share of the picture those points have to surround
BLACK = 24              # bars around the picture are darker than this
GAP = .25               # seconds that may be bridged: a flash or a smear
SHAKE = .35             # seconds; movement quicker than this counts as shake
STILL = .0015           # of the diagonal: less than this over the whole reference is no movement
LARGEST = 3.0           # enlarging more than this leaves too little picture
WORKERS = min(4, os.cpu_count() or 1)


class Unsuitable(Exception):
    def __init__(self, message, fix):
        super().__init__(message)
        self.fix = fix


def whole(matrix):
    return np.vstack([matrix, [0, 0, 1]])


def similarity(scale, turn, x=0.0, y=0.0):
    a, b = scale * math.cos(turn), scale * math.sin(turn)
    return np.float64([[a, -b, x], [b, a, y], [0, 0, 1]])


def picture_area(gray):
    """Where the picture is, without black bars. The edge of a bar stands still and would hide a movement."""
    area = np.zeros_like(gray)
    rows, columns = (np.flatnonzero(gray.max(axis) > BLACK) for axis in (1, 0))
    if len(rows) and len(columns):
        inset = [12 if bar else 0 for bar in (rows[0], gray.shape[0] - 1 - rows[-1],
                                              columns[0], gray.shape[1] - 1 - columns[-1])]
        area[rows[0] + inset[0]:rows[-1] + 1 - inset[1], columns[0] + inset[2]:columns[-1] + 1 - inset[3]] = 255
    return area


class Anchor:
    """A frame that the following frames are compared with, so small errors do not add up from frame to frame."""

    def __init__(self, gray, place):
        self.gray, self.place = gray, place             # place: first frame to this frame
        found = cv2.goodFeaturesToTrack(gray, POINTS, .01, 7, mask=picture_area(gray))
        self.points = np.zeros((0, 1, 2), np.float32) if found is None else found
        self.best = 0

    def measure(self, gray, guess):
        """The movement from this frame to `gray`, or None. `guess` is laid over first and only the rest is measured."""
        height, width = gray.shape
        if len(self.points) < MIN_POINTS:
            return None
        for _ in range(4):
            there = cv2.transform(self.points, guess[:2])[:, 0]
            inside = ((there >= 4) & (there < (width - 4, height - 4))).all(1)
            points = self.points[inside]
            if len(points) < MIN_POINTS:
                return None
            laid = cv2.warpAffine(gray, guess[:2], (width, height), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
            options = dict(winSize=(21, 21), maxLevel=4)
            moved, ok, _ = cv2.calcOpticalFlowPyrLK(self.gray, laid, points, None, **options)
            back, back_ok, _ = cv2.calcOpticalFlowPyrLK(laid, self.gray, moved, None, **options)
            good = (ok[:, 0] == 1) & (back_ok[:, 0] == 1) & (np.linalg.norm((back - points)[:, 0], axis=1) < 1)
            if good.sum() < max(MIN_POINTS, .3 * len(points)):
                return None
            rest, same = cv2.estimateAffinePartial2D(points[good], moved[good], method=cv2.RANSAC,
                                                     ransacReprojThreshold=1.5, maxIters=2000, confidence=.999)
            if rest is None or not np.isfinite(rest).all():
                return None
            same = same.ravel().astype(bool)
            kept = points[good][same]
            hull = cv2.contourArea(cv2.convexHull(kept)) / (width * height) if len(kept) > 2 else 0
            if len(kept) < MIN_POINTS or same.mean() < AGREE or hull < SPREAD:
                return None
            guess = guess @ whole(rest)
            if not .1 < math.hypot(*guess[:2, 0]) < 10:
                return None
            corners = np.float64([[0, 0, 1], [width, 0, 1], [0, height, 1], [width, height, 1]])
            if np.abs(corners @ (whole(rest) - np.eye(3))[:2].T).max() < .15:
                break
        self.best = max(self.best, len(kept))
        return guess, len(kept), float(same.mean())

    def worn(self, guess, kept):
        """Too little of this frame is left in view to measure well against it."""
        return kept < .5 * self.best or not .6 < math.hypot(*guess[:2, 0]) < 1.6


def not_followed(seconds):
    return Unsuitable(f"the camera move cannot be followed in the reference at {seconds:.2f} seconds: there is a cut, too "
                      "little detail, or things in the picture move in different ways",
                      "trim the reference to one shot in which most of the picture is background")


def follow(path):
    """[(seconds, first frame to this frame)] in pixels of the measured size, its diagonal and centre, and a summary."""
    clip = Clip(path)
    across, down = (float(part) for part in clip.sar.split("/"))
    shape = clip.size[0] * across / down, float(clip.size[1])
    size = tuple(max(16, round(side * SIDE / max(shape))) for side in shape)
    anchor = last = None
    before = np.eye(3)
    places, agreement, lost = [], [], None
    with closing(iter(clip)) as frames:
        for index, frame in enumerate(frames):
            gray = cv2.cvtColor(cv2.resize(frame, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
            if anchor is None:
                anchor, last = Anchor(gray, np.eye(3)), (gray, np.eye(3))
                places.append((0.0, np.eye(3)))
                continue
            here = last[1]
            onward = here @ np.linalg.inv(before) @ here
            found = None
            for guess in (here, onward):
                found = anchor.measure(gray, guess @ np.linalg.inv(anchor.place))
                if found:
                    break
            if not found or anchor.worn(*found[:2]):
                fresh = Anchor(*last)
                for guess in (np.eye(3), onward @ np.linalg.inv(here)):
                    again = fresh.measure(gray, guess)
                    if again:
                        anchor, found = fresh, again
                        break
            if not found:
                lost = index if lost is None else lost
                if (index - lost + 1) / clip.fps > GAP:
                    raise not_followed(lost / clip.fps)
                continue
            lost = None
            before, last = here, (gray, found[0] @ anchor.place)
            places.append((index / clip.fps, last[1]))
            agreement.append(found[2])
    if len(places) < 3:
        if lost is not None:
            raise not_followed(lost / clip.fps)
        raise Unsuitable("the reference is too short to show a camera move", "use a reference of at least 3 frames")
    count = index + 1 if lost is None else lost          # what could not be followed at the very end is left out
    about = {"seconds": round(places[-1][0], 3), "frames": count, "bridged_frames": count - len(places),
             "agreement": round(float(np.mean(agreement)), 3)}
    return places, size, about


class Path:
    """Camera positions over time: x, y (shares of the diagonal from the middle), natural log of zoom, turn (radians)."""

    def __init__(self, times, values):
        self.times, self.values = np.asarray(times, float), np.asarray(values, float)

    @classmethod
    def of(cls, places, size):
        diagonal = math.hypot(*size)
        middle = np.float64([(size[0] - 1) / 2, (size[1] - 1) / 2, 1])
        rows = []
        for _, place in places:
            look = np.linalg.inv(place) @ middle
            rows.append([*((look - middle)[:2] / diagonal), math.log(math.hypot(*place[:2, 0])),
                         math.atan2(place[1, 0], place[0, 0])])
        values = np.asarray(rows)
        values[:, 3] = np.unwrap(values[:, 3])
        return cls([time for time, _ in places], values)

    def even(self, fps):
        times = np.arange(round(self.times[-1] * fps) + 1) / fps
        return Path(times, self.at(times))

    def at(self, times):
        return np.stack([np.interp(times, self.times, column) for column in self.values.T], 1)

    def smooth(self, fps):
        """Without the shake. The ends are carried on in the same direction, so a steady pan stays as it is."""
        sigma = SHAKE * fps
        reach = min(len(self.times) - 1, math.ceil(3 * sigma))
        if reach < 1:
            return self
        weights = np.exp(-.5 * (np.arange(-reach, reach + 1) / sigma) ** 2)
        values = self.values
        padded = np.vstack([2 * values[0] - values[reach:0:-1], values, 2 * values[-1] - values[-2:-reach - 2:-1]])
        calm = np.stack([np.convolve(column, weights / weights.sum(), "valid") for column in padded.T], 1)
        return Path(self.times, calm)

    def shake(self, calm):
        """What is left when the smooth move is taken out, as it was seen on the screen."""
        rows = []
        for (x, y, zoom, turn), (cx, cy, czoom, cturn) in zip(self.values, calm.values):
            dx, dy = x - cx, y - cy
            grow, cos, sin = math.exp(czoom), math.cos(cturn), math.sin(cturn)
            rows.append([grow * (cos * dx - sin * dy), grow * (sin * dx + cos * dy), zoom - czoom, turn - cturn])
        return Path(self.times, rows)

    def size(self):
        """How far the corner of the picture moves at most, as a share of the diagonal."""
        spans = np.ptp(self.values, axis=0)
        return float(max(math.hypot(spans[0], spans[1]), spans[2] / 2, spans[3] / 2))


def schedule(count, fps, length, fit):
    """The moment of the reference that belongs to each frame of the video."""
    times = np.arange(count) / fps
    if fit == "stretch":
        return times * (length / times[-1]) if count > 1 else times
    if fit == "back-and-forth":
        return length - np.abs(length - np.mod(times, 2 * length))
    return np.minimum(times, length)


def views(values, size):
    """For each camera position, the matrix from places on the screen to places in the picture, both from the middle."""
    diagonal = math.hypot(*size)
    result = []
    for x, y, zoom, turn in values:
        view = similarity(math.exp(-zoom), -turn)
        view[:2, 2] = x * diagonal, y * diagonal
        result.append(view)
    return np.asarray(result)


def reach(looks, size):
    """The box around everything the camera sees: left, top, right, bottom from the middle."""
    x, y = (size[0] - 1) / 2, (size[1] - 1) / 2
    corners = np.float64([[-x, -y, 1], [x, -y, 1], [-x, y, 1], [x, y, 1]]).T
    seen = (looks @ corners)[:, :2]
    return [*seen.min((0, 2)), *seen.max((0, 2))]


def inside(looks, size):
    """Enlarge the picture just enough, and start just far enough to the side, that the camera never sees past its edge."""
    left, top, right, bottom = reach(looks, size)
    share = min(1.0, (size[0] - 1) / (right - left), (size[1] - 1) / (bottom - top))
    frame = similarity(share, 0)
    for axis, (low, high) in enumerate(((left, right), (top, bottom))):
        half = (size[axis] - 1) / 2
        lowest, highest = -half - share * low, half - share * high
        frame[axis, 2] = 0 if lowest <= 0 <= highest else (lowest if lowest > 0 else highest)
    return frame


def draw(picture, look, mirrored):
    ratio = math.hypot(*look[:2, 0])
    if ratio > 1.05:                                    # made smaller: soften first, so fine detail does not flicker
        blur = .5 * math.sqrt(ratio * ratio - 1)
        picture = cv2.GaussianBlur(picture, (0, 0), blur, borderType=cv2.BORDER_REFLECT_101)
    height, width = picture.shape[:2]
    return cv2.warpAffine(picture, look[:2], (width, height), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REFLECT_101 if mirrored else cv2.BORDER_REPLICATE)


def keyframes(times, looks, shape):
    """Up to 64 positions in the form that the custom path of video.effects.camera-move takes."""
    keys = []
    for index in np.unique(np.linspace(0, len(times) - 1, min(64, len(times))).round().astype(int)):
        look = looks[index]
        keys.append({"t": round(float(times[index]), 4),
                     "x": round(.5 + float(look[0, 2]) / shape[0], 5), "y": round(.5 + float(look[1, 2]) / shape[1], 5),
                     "zoom": round(1 / math.hypot(*look[:2, 0]), 5),
                     "rotation": round(-math.degrees(math.atan2(look[1, 0], look[0, 0])), 4)})
    return keys


def plan(path, reference, settings):
    """The matrix from the screen to the source picture for every frame of the video, and what to tell about it."""
    places, size, about = follow(reference)
    moved = Path.of(places, size)
    rate = Clip(reference).fps
    moved = moved.even(rate)
    if settings["part"] != "all":
        calm = moved.smooth(rate)
        moved = calm if settings["part"] == "smooth" else moved.shake(calm)
    if moved.size() < STILL:
        what = {"all": "movement", "smooth": "smooth movement", "shake": "shake"}[settings["part"]]
        raise Unsuitable(f"there is no camera {what} to copy in the reference",
                         "choose a reference in which the whole picture moves" if settings["part"] == "all" else
                         "copy another part of the move, or choose another reference")

    clip = Clip(path)
    with closing(iter(clip)) as frames:
        count = sum(1 for _ in frames)
    times = schedule(count, clip.fps, moved.times[-1], settings["fit"])
    values = moved.at(times) * settings["amount"]
    across, down = (float(part) for part in clip.sar.split("/"))
    shape = clip.size[0] * across / down, float(clip.size[1])
    looks = views(values, shape)
    mirrored = settings["edges"] == "mirror"
    enlarged = 1.0
    if mirrored:
        away = np.abs(looks[:, :2, 2]) / np.float64(shape)
        if away.max() > .75:
            when = float(np.argmax(away.max(1))) / clip.fps
            raise Unsuitable(f"the move leaves the picture: at {when:.2f} seconds almost nothing of it would be left",
                             "lower the amount, or use a reference that moves less")
    else:
        frame = inside(looks, shape)
        enlarged = 1 / frame[0, 0]
        if enlarged > LARGEST:
            raise Unsuitable(f"the picture would have to be enlarged {enlarged:.1f} times to have no empty edges during "
                             "this move", "lower the amount, use --edges mirror, or use a reference that moves less")
        looks = frame @ looks
    report = {"reference": about, "enlarged": round(float(enlarged), 3), "keyframes": keyframes(
        np.arange(count) / clip.fps, looks, shape)}
    stretch = np.diag([across / down, 1, 1])
    middle = np.eye(3)
    middle[:2, 2] = (clip.size[0] - 1) / 2, (clip.size[1] - 1) / 2
    looks = middle @ np.linalg.inv(stretch) @ looks @ stretch @ np.linalg.inv(middle)
    return clip, looks, report


def copy(path, reference, settings, out_dir):
    clip, looks, report = plan(path, reference, settings)
    mirrored = settings["edges"] == "mirror"

    def pictures():
        with closing(iter(clip)) as frames, ThreadPoolExecutor(WORKERS) as pool:
            waiting = deque()
            for picture, look in zip(frames, looks):
                waiting.append(pool.submit(draw, picture, look, mirrored))
                if len(waiting) > WORKERS:
                    yield waiting.popleft().result()
            for ready in waiting:
                yield ready.result()

    with tempfile.TemporaryDirectory(dir=out_dir) as work:
        video = encode(clip, path, pictures(), len(looks), work, out_dir)
    out = os.path.join(out_dir, "camera-path.json")
    with open(out, "w", encoding="utf-8") as file:
        json.dump(report, file, allow_nan=False)
    return {"video": video, "path": {"path": out, "format": "json", "props": report}}
