"""Find flashing that can trigger seizures, by the limits of WCAG 2.2, success criterion 2.3.1.

A flash is a pair of opposing changes in brightness, or to and from a saturated red. A video fails when more than
three flashes fall within one second on more than a quarter of any 10 degree field of view. WCAG takes a rectangle
of 341 x 256 pixels on a 1024 x 768 screen as that field, and asks to judge a video at the largest size it can be
shown, so the picture is measured as if it fills that screen.
"""
import collections
import math

import av
import cv2
import numpy as np

SCREEN = (1024, 768)
FIELD = (341, 256)
SHARE = 0.25           # of the field that has to flash
CELL = 8               # screen pixels. Every cell is averaged with its neighbours, so noise and fine patterns even out
ALLOWED = 6            # changes in one second: three flashes, each there and back
STEP, DARK = 0.1, 0.8  # smallest change of relative luminance, and how bright the darker picture may be
RED, SHIFT = 0.8, 0.2  # share of red in a saturated red, and the smallest change of its colour (CIE 1976 u'v')
FAINT = 0.02           # linear R + G + B below which a colour is too dark to have a hue
SLACK = 0.01           # seconds: files round the times of their pictures
MISSING = 0.5          # seconds that may be missing at the end before a video counts as incomplete

LINEAR = np.array([c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in np.arange(256) / 255],
                  np.float32)
XYZ = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750],
                [0.0193339, 0.1191920, 0.9503041]], np.float32)


def _chromaticity(rgb):
    xyz = rgb @ XYZ.T
    return np.stack([4 * xyz[..., 0], 9 * xyz[..., 1]], -1) / np.maximum(xyz @ np.float32([1, 15, 3]), 1e-6)[..., None]


WHITE = _chromaticity(np.ones(3, np.float32))
PURE_RED = _chromaticity(np.float32([1, 0, 0]))


class Brightness:
    """Opposing changes of relative luminance, followed from peak to valley in every cell."""

    def __init__(self, rgb):
        self.low = self.high = self._measure(rgb)
        self.heading = np.zeros(self.low.shape, np.int8)

    @staticmethod
    def _measure(rgb):
        return rgb @ np.float32([0.2126, 0.7152, 0.0722])

    def changes(self, rgb):
        now = self._measure(rgb)
        self.low, self.high = np.minimum(self.low, now), np.maximum(self.high, now)
        up = (self.heading < 1) & (now - self.low >= STEP - 1e-4) & (self.low < DARK)
        down = ~up & (self.heading > -1) & (self.high - now >= STEP - 1e-4) & (now < DARK)
        turned = up | down
        self.heading[up], self.heading[down] = 1, -1
        self.low, self.high = np.where(turned, now, self.low), np.where(turned, now, self.high)
        return up, down


class Redness:
    """Changes to and from a saturated red. The reddest, or the least red, colour since the last one is kept."""

    def __init__(self, rgb):
        self.kept, self.red, _ = self._measure(rgb)

    @staticmethod
    def _measure(rgb):
        light = rgb.sum(-1)
        visible = light >= FAINT
        colour = np.where(visible[..., None], _chromaticity(rgb), WHITE)
        return colour, visible & (rgb[..., 0] >= RED * light), np.linalg.norm(colour - PURE_RED, axis=-1)

    def changes(self, rgb):
        now, saturated, distance = self._measure(rgb)
        moved = np.linalg.norm(now - self.kept, axis=-1) > SHIFT
        up, down = ~self.red & saturated & moved, self.red & moved
        self.red = (self.red | up) & ~down
        kept = np.linalg.norm(self.kept - PURE_RED, axis=-1)
        further = np.where(self.red, distance < kept, distance > kept)
        self.kept = np.where((up | down | further)[..., None], now, self.kept)
        return up, down


class Second:
    """How many changes each place saw during the last second."""

    def __init__(self, shape):
        self.count, self.recent = np.zeros(shape, np.int16), collections.deque()

    def add(self, now, changed):
        while self.recent and now - self.recent[0][0] >= 1 - SLACK:
            self.count -= self.recent.popleft()[1]
        if changed.any():
            self.recent.append((now, changed))
            self.count += changed


def _wide(cells):
    """For the field of view around every cell: does the marked part cover more than a quarter of it?"""
    field = tuple(round(side / CELL) for side in FIELD)
    return cv2.boxFilter(cells.astype(np.float32), -1, field, borderType=cv2.BORDER_CONSTANT) > SHARE + 1e-4


class Watch:
    """One kind of flash. It is counted in two ways, and the higher count holds.

    By place: the same quarter of a field changes again and again, even if not in the same picture.
    By field: a quarter of the field changes in one picture, even if every flash is in another place.
    """

    def __init__(self, kind, tracker, shape):
        self.kind, self.tracker = kind, tracker
        self.places, self.fields = Second(shape), Second(shape)
        self.heading = np.zeros(shape, np.int8)
        self.peak, self.intervals = 0, []

    def see(self, now, rgb):
        up, down = self.tracker.changes(rgb)
        self.places.add(now, up | down)
        rises, falls = _wide(up) & (self.heading < 1), _wide(down) & (self.heading > -1)
        falls &= ~rises
        self.heading[rises], self.heading[falls] = 1, -1
        self.fields.add(now, rises | falls)
        self.peak = max(self.peak, int(self.fields.count.max()))
        while _wide(self.places.count > self.peak).any():
            self.peak += 1
        failing = _wide(self.places.count > ALLOWED) | (self.fields.count > ALLOWED)
        if failing.any():
            times = [second.recent[at][0] for second in (self.places, self.fields) if second.recent for at in (0, -1)]
            if self.intervals and min(times) <= self.intervals[-1]["end_seconds"]:
                self.intervals[-1]["end_seconds"] = max(times)
            else:
                self.intervals.append({"kind": self.kind, "start_seconds": min(times), "end_seconds": max(times)})


def pictures(path):
    """(seconds, picture) for every picture. Files without a usable clock are timed by their frame rate."""
    video = cv2.VideoCapture(path)
    try:
        video.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
        fps = video.get(cv2.CAP_PROP_FPS)
        fps = fps if math.isfinite(fps) and fps > 0 else 30
        first, now = None, 0.0
        while True:
            ok, picture = video.read()
            if not ok:
                return
            stamp = video.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if first is None:
                first = stamp
            else:
                now = stamp - first if math.isfinite(stamp) and stamp - first > now else now + 1 / fps
            yield now, picture
    finally:
        video.release()


def _incomplete(path, seen):
    """Why the file holds more than the `seen` seconds of pictures, or None. A reader ends the same way at a cut as at the end."""
    try:
        with av.open(path) as file:
            video = file.streams.video[0]
            packets, first, last, end = 0, math.inf, -math.inf, -math.inf
            for packet in file.demux():
                if packet.pts is None or not packet.size:
                    continue
                at = float(packet.pts * packet.time_base)
                end = max(end, at + float((packet.duration or 0) * packet.time_base))
                if packet.stream.index == video.index:
                    packets += 1
                    if not packet.is_discard:
                        first, last = min(first, at), max(last, at)
            exact = "mp4" in file.format.name            # its index counts every picture; other formats estimate
            start = (file.start_time or 0) / av.time_base
            length = file.duration / av.time_base if file.duration else 0
            if exact and video.frames > packets:
                return f"only {packets} of its {video.frames} pictures are in the file"
            if length and end - start < length - max(MISSING, 0.02 * length):
                return f"it should be {length:.2f} seconds long and ends after {max(0, end - start):.2f}"
            if last - first > seen + max(MISSING, 0.02 * (last - first)):
                return f"its pictures could be read only up to {seen:.2f} of {last - first:.2f} seconds"
    except (av.FFmpegError, IndexError) as exc:
        return f"reading it stopped with an error ({exc})"
    return None


def analyze(path):
    grid, watches, now, count = None, [], 0.0, 0
    for now, picture in pictures(path):
        count += 1
        if grid is None:
            height, width = picture.shape[:2]
            fit = min(SCREEN[0] / width, SCREEN[1] / height)
            grid = tuple(max(1, round(side * fit / CELL)) for side in (width, height))
        if fit < 1:
            picture = cv2.resize(picture, None, fx=fit, fy=fit, interpolation=cv2.INTER_AREA)
        light = cv2.resize(cv2.LUT(picture, LINEAR), grid, interpolation=cv2.INTER_AREA)
        rgb = cv2.blur(light, (3, 3), borderType=cv2.BORDER_REPLICATE)[..., ::-1]
        if not watches:
            watches = [Watch("brightness", Brightness(rgb), grid[::-1]), Watch("red", Redness(rgb), grid[::-1])]
            continue
        for watch in watches:
            watch.see(now, rgb)
    if not count:
        raise ValueError("no picture could be read from this file")
    problem = _incomplete(path, now)
    if problem:
        raise ValueError(f"the video is damaged or incomplete, so it cannot be judged: {problem}")
    intervals = sorted((i for watch in watches for i in watch.intervals), key=lambda i: i["start_seconds"])
    for interval in intervals:
        interval.update({key: round(interval[key], 3) for key in ("start_seconds", "end_seconds")})
    return {"passes": not intervals, "limit_flashes_per_second": ALLOWED // 2,
            "most_flashes_per_second": {watch.kind: watch.peak / 2 for watch in watches},
            "pictures": count, "observed_until_seconds": round(now, 3), "intervals": intervals}
