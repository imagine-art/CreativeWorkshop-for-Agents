"""Blend the pictures of a video into one photo, as a camera does while its shutter stays open."""
import contextlib
import math
import os

import cv2
import numpy as np

import exposures
import photos
import surface

LOOK = 960                  # hand shake is measured on copies of at most this many pixels
MOST = 1500                 # pictures blended at most; a longer video gives every second or third one
PLENTY = 64                 # pictures the 'empty' look compares: enough to outvote whoever passes
MEMORY = 512 * 1024 ** 2    # bytes those pictures may take, so a large video compares fewer
FAR = 0.15                  # share of the picture the camera may wander before it shows another view
STILL = 0.5                 # pixels of shake that are not worth softening a picture for
NEAR = 0.75                 # pixels a point may be off and still agree with the others
STRIP = 64                  # rows worked on at a time

_step = np.arange(256) / 255
LIGHT = np.where(_step <= 0.04045, _step / 12.92, ((_step + 0.055) / 1.055) ** 2.4).astype(np.float32)


class Unsuitable(ValueError):
    """A readable video that does not hold one view."""


class _Steady:
    """Where each picture sits on the first one, told from the points that hold still."""

    def __init__(self, first):
        height, width = first.shape[:2]
        self.size, self.scale = (width, height), min(1.0, LOOK / max(height, width))
        self.gray = self._small(first)
        self.points = cv2.goodFeaturesToTrack(self.gray, maxCorners=600, qualityLevel=0.01, minDistance=8)
        self.guess = None if self.points is None else self.points.copy()

    def _small(self, picture):
        gray = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)
        if self.scale < 1:
            gray = cv2.resize(gray, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
        return gray

    def shift(self, picture):
        """The move that lays this picture on the first one, or None when too little of it holds still."""
        if self.points is None or len(self.points) < 12:
            return None
        gray, options = self._small(picture), dict(winSize=(21, 21), maxLevel=3, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
        moved, found, _ = cv2.calcOpticalFlowPyrLK(self.gray, gray, self.points, self.guess.copy(), **options)
        back, returned, _ = cv2.calcOpticalFlowPyrLK(gray, self.gray, moved, self.points.copy(), **options)
        # A point on water or on a passer-by does not lead back to where it started.
        good = (found[:, 0] == 1) & (returned[:, 0] == 1) & (np.linalg.norm((back - self.points)[:, 0], axis=1) < 1)
        here, there = moved[good, 0], self.points[good, 0]
        if len(here) < 12:
            return None
        # A picture that only moved and turned is told most exactly without asking how it leans as well.
        cv2.setRNGSeed(0)
        plain, simple = cv2.estimateAffinePartial2D(here, there, method=cv2.RANSAC, ransacReprojThreshold=NEAR)
        cv2.setRNGSeed(0)
        move, agree = cv2.findHomography(here, there, cv2.RANSAC, NEAR)
        simple = 0 if plain is None else int(simple.sum())
        agree = np.zeros(len(here), bool) if move is None else agree.ravel().astype(bool)
        spread = cv2.contourArea(cv2.convexHull(there[agree])) / self.gray.size if agree.sum() >= 3 else 0
        if agree.sum() < 12 or spread < 0.2 or agree.sum() <= 1.1 * simple:
            if simple < 12:
                return None
            move = np.vstack([plain, [0, 0, 1]])
        if not np.isfinite(move).all() or abs(np.linalg.det(move)) < 1e-6:
            return None
        # Look for every point next time where this picture says it is, also those just lost.
        self.guess = cv2.perspectiveTransform(self.points, np.linalg.inv(move)).astype(np.float32)
        grow = np.diag([self.scale, self.scale, 1.0])
        return np.linalg.inv(grow) @ move @ grow

    def lay(self, picture, move, smooth):
        """The picture laid on the first one and the part of the frame it covers; None for both when it sits there."""
        width, height = self.size
        corners = np.float32([[[0, 0]], [[width, 0]], [[width, height]], [[0, height]]])
        wander = np.abs(cv2.perspectiveTransform(corners, move) - corners).max()
        if wander > FAR * max(width, height):
            raise Unsuitable("the camera moves on to another view, and a long exposure needs one view")
        if wander < STILL:
            return None, None
        # Sharper sampling overshoots at edges, and the 'trails' look would keep every overshoot.
        laid = cv2.warpPerspective(picture, move, self.size, flags=cv2.INTER_CUBIC if smooth else cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_REPLICATE)
        covered = cv2.warpPerspective(np.full((height, width), 255, np.uint8), move, self.size, flags=cv2.INTER_NEAREST)
        return laid, covered


def _count(path):
    video = cv2.VideoCapture(path)
    count = video.get(cv2.CAP_PROP_FRAME_COUNT)
    video.release()
    return int(count) if math.isfinite(count) and count > 0 else 0


def _shown(light, count):
    """The light of all pictures as the numbers a picture file holds, a strip at a time to stay within memory."""
    result = np.empty(light.shape, np.uint8)
    for top in range(0, len(light), STRIP):
        part = np.clip(light[top:top + STRIP] / count, 0, 1)
        result[top:top + STRIP] = np.rint(np.where(part <= 0.0031308, part * 12.92,
                                                   1.055 * part ** (1 / 2.4) - 0.055) * 255)
    return result


def _middle(kept):
    """The value each place has most of the time, a strip at a time to stay within memory."""
    result = np.empty_like(kept[0])
    for top in range(0, len(result), STRIP):
        result[top:top + STRIP] = np.rint(np.median(np.stack([picture[top:top + STRIP] for picture in kept]), axis=0))
    return result


def expose(path, settings, out_dir):
    look, steady = str(settings.get("look", "smooth")), bool(settings.get("steady", True))
    start, end = float(settings.get("start", 0)), float(settings.get("end", 0))
    if look not in ("smooth", "trails", "empty"):
        raise ValueError(f"'look' is smooth, trails or empty, not {look}")
    if end and end <= start:
        raise ValueError("'end' must come after 'start'; 0 goes on to the end of the video")
    clip = surface.Clip(path)
    width, height = clip.size
    first, last, count = round(start * clip.fps), round(end * clip.fps) if end else None, _count(path)
    most = max(9, min(PLENTY, MEMORY // (width * height * 3))) if look == "empty" else MOST
    stop = min(last, count) if last and count else last or count           # 0 when the file does not say
    step = max(1, math.ceil((stop - first) / most))
    light = np.zeros((height, width, 3), np.float64) if look == "smooth" else None
    brightest, kept, guide = None, [], None
    covered, used, left_out, moved, final = np.full((height, width), 255, np.uint8), 0, 0, False, first
    with contextlib.closing(iter(clip)) as pictures:
        for index, picture in enumerate(pictures):
            if last is not None and index >= last:
                break
            if index < first or (index - first) % step:
                continue
            if steady and guide is None:
                guide = _Steady(picture)
            elif steady:
                move = guide.shift(picture)
                if move is None:
                    left_out += 1
                    continue
                laid, part = guide.lay(picture, move, look != "trails")
                if laid is not None:
                    picture, moved = laid, True
                    covered &= part
            used, final = used + 1, index
            if look == "smooth":
                cv2.accumulate(cv2.LUT(picture, LIGHT), light)       # light adds up; the numbers in a file do not
            elif look == "trails":
                brightest = picture.copy() if brightest is None else np.maximum(brightest, picture, out=brightest)
            else:
                kept.append(picture.copy())
                if len(kept) > most:            # longer than expected: go on with every second picture
                    kept, step = kept[::2], step * 2
    if not used and index < first:
        raise ValueError(f"'start' is past the end of the video, which is {(index + 1) / clip.fps:.1f} seconds long")
    if not used:
        raise ValueError("the video has no picture between 'start' and 'end'; move them further apart")
    if left_out > used:
        raise Unsuitable("most of the pictures could not be lined up: too little of the scene holds still")
    result = _shown(light, used) if look == "smooth" else brightest if look == "trails" else _middle(kept)
    rows, columns = exposures._trim(covered) if moved else (slice(None), slice(None))
    result = np.ascontiguousarray(result[rows, columns])
    if clip.display_width != width:             # pixels that are not square: a photo is shown as it is stored
        wide = max(1, round(result.shape[1] * clip.display_width / width))
        result = cv2.resize(result, (wide, result.shape[0]),
                            interpolation=cv2.INTER_AREA if wide < result.shape[1] else cv2.INTER_CUBIC)
    out = os.path.join(out_dir, "long-exposure.png")
    photos.write(out, result)
    props = {"width": result.shape[1], "height": result.shape[0], "format": "png",
             "pictures": len(kept) if look == "empty" else used,
             "seconds": round((final - first + 1) / clip.fps, 2), "steadied": moved}
    if left_out:
        props["warnings"] = [f"{left_out} of {used + left_out} pictures could not be lined up and were left out."]
    return {"path": out, "format": "png", "props": props}
