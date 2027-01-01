"""Follow a marked part of the picture, such as a number plate or a screen, through a video.

Points on the thing and just around it say how it moved, turned and grew from one picture to the next. Each place
found is checked against what was there before, so a thing that is covered, leaves the picture or is cut away is
reported as lost, and no box is made up for that time. It is taken up again only where it clearly shows.
"""
import json
import os
import tempfile

import cv2
import numpy as np

import removal
import surface

LONG_SIDE = 960        # pictures are followed at this size
AROUND = 0.25          # share of the box added on each side, so that its edges help to follow it
FEWEST = 5             # points that must agree on the movement
SUDDEN = 0.5           # likeness to the picture before; below it something got in the way
STRAYED = 0.3          # likeness to the marked picture; below it the box is on something else
FOUND = 0.8            # likeness needed to take up a lost thing again
CLEAR = 0.08           # by how much that place must beat every other one
SEEN = 0.2             # share of the box that must be inside the picture
SEARCH_EVERY = 2       # pictures between two searches for a lost thing


class Unsuitable(ValueError):
    """A readable video in which the marked thing cannot be followed."""


def _pictures(path):
    """(time, upright grey picture) for every frame, timed from the first one as video.analyze.track-faces does."""
    video = cv2.VideoCapture(path)
    video.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    fps = video.get(cv2.CAP_PROP_FPS)
    fps = fps if 0 < fps < 1000 else 30.0
    first, last = None, -1.0
    try:
        while True:
            ok, picture = video.read()
            if not ok:
                return
            stamp = video.get(cv2.CAP_PROP_POS_MSEC) / 1000
            first = stamp if first is None else first
            now = stamp - first
            if not now > last:                              # some files carry no clock
                now = last + 1 / fps if last >= 0 else 0.0
            last = now
            yield now, cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)
    finally:
        video.release()


def _shape(path):
    """Upright width and height, the width as a full-size thumbnail shows it, and the length of one frame."""
    video = cv2.VideoCapture(path)
    video.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    fps = video.get(cv2.CAP_PROP_FPS)
    x, y = video.get(cv2.CAP_PROP_SAR_NUM), video.get(cv2.CAP_PROP_SAR_DEN)
    if video.get(cv2.CAP_PROP_ORIENTATION_META) % 180 == 90:
        x, y = y, x
    ok, picture = video.read()
    video.release()
    if not ok:
        raise surface.DecodeError("no picture could be read from this file")
    height, width = picture.shape[:2]
    aspect = x / y if x > 0 and y > 0 else 1.0
    shown = round(width * aspect) if abs(aspect - 1) >= 0.01 else width
    return (width, height), shown, 1 / (fps if 0 < fps < 1000 else 30.0)


def _likeness(a, b):
    """How alike two pieces of one size are, from -1 to 1, whatever their light."""
    a, b = a.astype(np.float32) - a.mean(), b.astype(np.float32) - b.mean()
    spread = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum()) / spread if spread > 1e-3 else 0.0


class Follower:
    """One walk away from the marked frame. 'take' gives the box in each next picture, or None while it is lost."""

    def __init__(self, reference, box):
        self.reference, self.box = reference, box.astype(np.float64)
        width, height = box[2] - box[0], box[3] - box[1]
        picture = np.array([reference.shape[1], reference.shape[0]])
        self.low = np.maximum(box[:2] - AROUND * np.array([width, height]), 0).astype(int)
        high = np.minimum(np.ceil(box[2:] + AROUND * np.array([width, height])), picture).astype(int)
        self.size = tuple(int(v) for v in high - self.low)
        self.marked = self._straight(reference, np.eye(3))
        inner = np.rint(box - np.tile(self.low, 2)).astype(int)
        self.template = self.marked[inner[1]:inner[3], inner[0]:inner[2]]
        self.previous, self.move, self.patch = reference, np.eye(3), self.marked
        self.points = self._points(reference, self.move)
        self.why, self.since = None, 0
        if len(self.points) < FEWEST:
            raise Unsuitable("there is too little detail in the box to follow")

    def _corners(self, move):
        x0, y0, x1, y1 = self.box
        corners = np.float64([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
        return corners @ move[:2, :2].T + move[:2, 2]

    def _points(self, picture, move):
        corners = self._corners(move)
        middle = corners.mean(0)
        mask = np.zeros(picture.shape, np.uint8)
        cv2.fillConvexPoly(mask, np.int32(np.rint(middle + (corners - middle) * (1 + 2 * AROUND))), 255)
        around = cv2.goodFeaturesToTrack(picture, 200, 0.01, 3, mask=mask)
        inner = np.zeros(picture.shape, np.uint8)
        cv2.fillConvexPoly(inner, np.int32(np.rint(corners)), 255)
        # looked for on their own, so that a busy background cannot leave the thing itself without points
        own = cv2.goodFeaturesToTrack(picture, 100, 0.01, 3, mask=inner)
        found = [points for points in (own, around) if points is not None]
        return np.concatenate(found) if found else np.empty((0, 1, 2), np.float32)

    def _inner(self, points):
        """Which of these points lie in the box as it was last seen."""
        corners = np.float32(self._corners(self.move))
        return np.array([cv2.pointPolygonTest(corners, (float(x), float(y)), False) >= 0
                         for x, y in points.reshape(-1, 2)], bool)

    @staticmethod
    def _fit(before, after):
        """The movement most of these points agree on and which of them do, or None."""
        if len(before) < FEWEST:
            return None
        cv2.setRNGSeed(0)
        step, agree = cv2.estimateAffinePartial2D(before, after, method=cv2.RANSAC, ransacReprojThreshold=2.0)
        if step is None or agree.sum() < max(FEWEST, 0.5 * len(before)):
            return None
        return step, agree.ravel() > 0

    def _straight(self, picture, move):
        """The box and its surroundings as they would look at the place and size they were marked at."""
        back = move.copy()
        back[:2, 2] += move[:2, :2] @ self.low
        return cv2.warpAffine(picture, back[:2], self.size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                              borderMode=cv2.BORDER_REPLICATE)

    def _inside(self, move):
        corners = self._corners(move)
        low, high = corners.min(0), corners.max(0)
        limit = np.array([self.reference.shape[1], self.reference.shape[0]])
        shown = np.clip(np.minimum(high, limit) - np.maximum(low, 0), 0, None)
        return float(np.prod(shown) / max(np.prod(high - low), 1e-9))

    def _step(self, picture):
        """The move to this picture, or None with the reason kept in 'why'."""
        self.why = "lost"
        if len(self.points) < FEWEST or picture.shape != self.previous.shape:
            return None
        options = dict(winSize=(21, 21), maxLevel=4)
        there, ok, _ = cv2.calcOpticalFlowPyrLK(self.previous, picture, self.points, None, **options)
        back, again, _ = cv2.calcOpticalFlowPyrLK(picture, self.previous, there, None, **options)
        good = (ok.ravel() > 0) & (again.ravel() > 0) & (np.abs(back - self.points).max((1, 2)) < 1)
        if good.sum() < FEWEST:
            return None
        before, after = self.points[good], there[good]
        inner = self._inner(before)
        # The points on the thing decide. Those around it may be the scenery, which moves differently.
        fit = self._fit(before[inner], after[inner])
        if fit is None:
            fit = self._fit(before, after)
            if fit is None:
                return None
            if inner.sum() >= 3:                   # too few to decide, but they may not disagree
                moved = cv2.transform(before[inner], fit[0])
                if np.median(np.linalg.norm(moved - after[inner], axis=2)) > 2:
                    return None
        step = fit[0]
        move = np.vstack([step, [0, 0, 1]]) @ self.move
        if not 0.2 < np.hypot(*move[:2, 0]) < 5:
            return None
        if self._inside(move) < SEEN:
            self.why = "left the picture"
            return None
        patch = self._straight(picture, move)
        if _likeness(patch, self.patch) < SUDDEN or _likeness(patch, self.marked) < STRAYED:
            return None
        moved = cv2.transform(before, step)
        self.points = after[np.linalg.norm(moved - after, axis=2).ravel() < 2]
        if len(self.points) < 3 * FEWEST:
            self.points = self._points(picture, move)
        self.patch = patch
        return move

    def _search(self, picture):
        """A move that puts the box where the marked thing clearly shows again, or None."""
        if self.template.std() < 8:                # an even piece looks like many others
            return None
        last = np.hypot(*self.move[:2, 0])
        # Looking over a half-size copy costs a quarter as much; a small piece needs every pixel.
        half = 0.5 if min(self.template.shape) >= 24 else 1.0
        small = cv2.resize(picture, None, fx=half, fy=half, interpolation=cv2.INTER_AREA)
        best = None
        for scale in sorted({1.0, *(round(last * k, 3) for k in (0.8, 0.9, 1.0, 1.1, 1.25))}):
            piece = cv2.resize(self.template, None, fx=scale * half, fy=scale * half, interpolation=cv2.INTER_AREA)
            high, width = piece.shape
            if min(high, width) < 8 or high >= small.shape[0] or width >= small.shape[1]:
                continue
            scores = cv2.matchTemplate(small, piece, cv2.TM_CCOEFF_NORMED)
            _, score, _, place = cv2.minMaxLoc(scores)
            if best is None or score > best[0]:
                x, y = place                          # blank out the winner, to see how good the next one is
                scores[max(0, y - high):y + high, max(0, x - width):x + width] = -1
                best = score, float(scores.max()), scale, place
        if best is None or best[0] < FOUND - 0.1 or best[0] - best[1] < CLEAR:
            return None
        scale = best[2]
        piece = cv2.resize(self.template, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        high, width = piece.shape
        left, top = (max(0, int(v / half) - 4) for v in best[3])
        near = picture[top:top + high + 8, left:left + width + 8]
        if near.shape[0] < high or near.shape[1] < width:
            return None
        _, score, _, place = cv2.minMaxLoc(cv2.matchTemplate(near, piece, cv2.TM_CCOEFF_NORMED))
        if score < FOUND:
            return None
        move = np.diag([scale, scale, 1.0])
        move[:2, 2] = np.array([left, top]) + place - scale * self.box[:2]
        return move

    def take(self, picture):
        move = None
        if self.since == 0:
            move = self._step(picture)
        elif self.since % SEARCH_EVERY == 0:
            move = self._search(picture)
            if move is not None:
                self.patch = self._straight(picture, move)
                self.points = self._points(picture, move)
        self.previous = picture
        if move is None:
            if self._inside(self.move) < 0.9:          # it was on its way out when it was last seen
                self.why = "left the picture"
            self.since += 1
            return None, self.why
        self.move, self.since = move, 0
        corners = self._corners(move)
        return (*corners.min(0), *(corners.max(0) - corners.min(0))), None


class _Kept:
    """The pictures before the marked one, on disk, so that a long video takes no more memory than a short one."""

    def __init__(self, path):
        self.file, self.index = open(path, "w+b"), []

    def add(self, now, picture):
        data = cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, 92])[1]
        self.index.append((now, self.file.tell(), len(data)))
        self.file.write(data.tobytes())

    def backwards(self):
        for now, offset, length in reversed(self.index):
            self.file.seek(offset)
            yield now, cv2.imdecode(np.frombuffer(self.file.read(length), np.uint8), cv2.IMREAD_GRAYSCALE)

    def close(self):
        self.file.close()


def _runs(seen):
    """Stretches of boxes without a break, and the stretches where there is none."""
    areas, lost, open_area, open_gap = [], [], None, None
    for now, box, why in seen:
        if box is None:
            open_area = None
            if open_gap is None:
                open_gap = {"from": now, "to": now, "why": why}
                lost.append(open_gap)
            open_gap["to"] = now
        else:
            open_gap = None
            if open_area is None:
                open_area = []
                areas.append(open_area)
            open_area.append([now, *box])
    return areas, lost


def track(path, settings, out_dir):
    size, shown, frame = _shape(path)
    box = removal.area(str(settings.get("box", "0.3,0.3 0.7,0.7")), size, shown)
    at = float(settings.get("at", 0))
    scale = min(1.0, LONG_SIDE / max(size))
    small = tuple(max(1, round(side * scale)) for side in size)
    factor = np.array([small[0] / size[0], small[1] / size[1]] * 2)

    def shrunk():
        for now, picture in _pictures(path):
            yield now, picture if small == size else cv2.resize(picture, small, interpolation=cv2.INTER_AREA)

    def share(found):
        x, y, width, height = found
        return [round(float(x) / small[0], 4), round(float(y) / small[1], 4),
                round(max(float(width) / small[0], 0.0001), 4), round(max(float(height) / small[1], 0.0001), 4)]

    def walk(follower, pictures):
        for now, picture in pictures:
            found, why = follower.take(picture)
            yield round(now, 3), None if found is None else share(found), why

    with tempfile.TemporaryDirectory(dir=out_dir) as folder:
        kept = _Kept(os.path.join(folder, "before"))
        try:
            pictures, marked, last = shrunk(), None, 0.0
            for now, picture in pictures:
                last = now
                if now + frame / 2 >= at:
                    marked = now, picture
                    break
                kept.add(now, picture)
            if marked is None:
                raise ValueError(f"the box is marked at {at} s but the video ends at {last + frame:.2f} s")
            start = box * factor
            here = [round(marked[0], 3), *share((start[0], start[1], start[2] - start[0], start[3] - start[1]))]
            after = list(walk(Follower(marked[1], start), pictures))
            before = list(walk(Follower(marked[1], start), kept.backwards()))
        finally:
            kept.close()

    seen = [*reversed(before), (here[0], here[1:], None), *after]
    areas, lost = _runs(seen)
    duration = round(seen[-1][0] + frame, 3)
    out = os.path.join(out_dir, "areas.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"width": size[0], "height": size[1], "duration": duration, "count": len(areas),
                   "box": ["time", "x", "y", "width", "height"],
                   "areas": [{"id": n, "from": boxes[0][0], "to": boxes[-1][0], "boxes": boxes}
                             for n, boxes in enumerate(areas, 1)],
                   "lost": lost}, f, allow_nan=False)
    gaps = ", ".join(f"{gap['from']:.2f}-{gap['to']:.2f} s" for gap in lost[:5])
    return {"areas": {"path": out, "format": "json",
                      "props": {"count": len(areas), "lost": gaps + (" and more" if len(lost) > 5 else "") or "never"}}}
