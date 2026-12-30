"""Measure how the colours of a shot move away from one frame, and take that change out again."""

import json
import math
import os
import tempfile
from contextlib import closing

import cv2
import numpy as np

from surface import Clip, encode


MAX_SECONDS = 60
MAX_FRAMES = 1800
SIDE = 320          # longest side of the pictures that are compared
A_SECOND = 8        # comparisons a second: drift is slow
LOST = 0.25         # least share of the picture that must match the reference
FEW = 0.50          # below this, compare with a nearer frame instead
CLOSE = 6           # grey levels by which a matching point may be off
SUDDEN = 14         # most grey levels the light may change between two comparisons
PRIOR = 25.0        # tonal variance (grey levels squared) below which the last known contrast is trusted more


class Unsuitable(Exception):
    """The shot cannot be corrected confidently."""


def small(picture):
    height, width = picture.shape[:2]
    share = min(1.0, SIDE / max(height, width))
    size = max(16, round(width * share)), max(16, round(height * share))
    return cv2.GaussianBlur(cv2.resize(picture, size, interpolation=cv2.INTER_AREA), (3, 3), 0)


def undo(picture, gain, offset, strength=1.0):
    # Each channel is independent, so a 256-entry lookup avoids a float copy of the picture.
    levels = np.arange(256)[:, None]
    values = levels + strength * ((levels - offset) / gain - levels)
    return cv2.LUT(picture, np.clip(np.rint(values), 0, 255).astype(np.uint8).reshape(256, 1, 3))


def matched(reference, picture, steady):
    """The picture as seen from the reference frame, and where that is known. `steady` has the drift taken out."""
    height, width = reference.shape[:2]
    x, y = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    one, two = (cv2.cvtColor(p, cv2.COLOR_BGR2GRAY) for p in (reference, steady))
    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    there, back = flow.calc(one, two, None), flow.calc(two, one, None)
    to_x, to_y = x + there[..., 0], y + there[..., 1]
    miss = np.linalg.norm(there + cv2.remap(back, to_x, to_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), axis=2)
    known = (miss < 1) & (to_x >= 0) & (to_x <= width - 1) & (to_y >= 0) & (to_y <= height - 1)
    return cv2.remap(picture, to_x, to_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), known


def fit(reference, picture, steady, gain, offset):
    """Gain and offset per channel that turn the reference into the picture, and the share of it that agrees."""
    seen, known = matched(reference, picture, steady)
    usable = known & (np.minimum(seen, reference).min(axis=2) > 3) & (np.maximum(seen, reference).max(axis=2) < 252)
    if usable.sum() < 64:
        return gain, offset, 0.0
    x, y = reference[usable].astype(np.float64), seen[usable].astype(np.float64)
    before = gain
    spread = np.median(np.abs(y - x * gain - offset).max(axis=1)) + 1
    for _ in range(12):
        off = np.abs(y - x * gain - offset).max(axis=1)
        weight = (1 / (1 + (off / max(1.5, min(spread, 2 * np.median(off)))) ** 2) ** 2)[:, None]
        total = weight.sum()
        middle, level = (weight * x).sum(axis=0) / total, (weight * y).sum(axis=0) / total
        variance = (weight * (x - middle) ** 2).sum(axis=0) / total
        together = (weight * (x - middle) * (y - level)).sum(axis=0) / total
        gain = (together + PRIOR * before) / (variance + PRIOR)
        offset = level - gain * middle
    off = np.abs(y - x * gain - offset).max(axis=1)
    return gain, offset, float((off <= CLOSE).sum() / usable.size)


def follow(pictures, start, order, fps):
    """Walk away from the anchor frame and measure how far the colours have moved at each step."""
    reference = nearest = pictures[start]
    gain, offset, found = np.ones(3), np.zeros(3), {}
    for index in order:
        picture = pictures[index]
        steady = undo(picture, gain, offset)
        new, shift, share = fit(reference, picture, steady, gain, offset)
        if share < FEW and nearest is not reference:
            reference = nearest             # the shot has moved on: compare with the last frame that was matched
            new, shift, share = fit(reference, picture, steady, gain, offset)
        where = f"frame {index} at {index / fps:.3f}s"
        if share < LOST:
            raise Unsuitable(f"{where}: too little of the picture matches the frames before it, as after a cut")
        jump = max(np.abs((new - gain) * level + shift - offset).max() for level in (32, 224))
        if jump > SUDDEN:
            raise Unsuitable(f"{where}: the light changes abruptly")
        if np.any((new < 0.5) | (new > 2)):
            raise Unsuitable(f"{where}: the colours have changed too much to bring back")
        gain, offset = new, shift
        nearest = undo(picture, gain, offset)
        found[index] = gain, offset, share
    return found


def estimate(frames, anchor, fps):
    """Gain and offset for every frame, and the weakest share of the picture that agreed with them."""
    step = max(1, round(fps / A_SECOND))
    pictures, count = {}, 0
    for index, frame in enumerate(frames):
        if index >= MAX_FRAMES or index / fps >= MAX_SECONDS:
            raise Unsuitable(f"trim the shot to at most {MAX_SECONDS} seconds and {MAX_FRAMES} frames")
        if (index - anchor) % step == 0:
            pictures[index] = small(frame)
        last, count = frame, index + 1
    if anchor >= count:
        raise Unsuitable("the anchor time is outside the clip")
    if count < 2:
        raise Unsuitable("at least two frames are required")
    pictures[count - 1] = small(last)
    after = [i for i in sorted(pictures) if i > anchor]
    before = [i for i in sorted(pictures, reverse=True) if i < anchor]
    found = {anchor: (np.ones(3), np.zeros(3), 1.0), **follow(pictures, anchor, after, fps),
             **follow(pictures, anchor, before, fps)}
    known = sorted(found)

    def every(part):
        values = np.array([found[i][part] for i in known])
        return np.stack([np.interp(np.arange(count), known, values[:, c]) for c in range(3)], axis=1)

    return every(0), every(1), min(share for _, _, share in found.values())


def render(frames, gains, offsets, anchor_index, strength):
    with closing(frames) as source:
        for index, picture in enumerate(source):
            if index == anchor_index or strength == 0:
                yield picture
                continue
            start, end = max(0, index - 2), min(len(gains), index + 3)
            radius = min(index - start, end - index - 1)
            window = slice(index - radius, index + radius + 1)
            gain, offset = gains[window].mean(axis=0), offsets[window].mean(axis=0)
            yield undo(picture, gain, offset, strength)


def correct(path, settings, out_dir):
    clip = Clip(path)
    strength = settings["strength"]
    anchor_index = math.floor(settings["anchor"] * clip.fps + 0.5)
    if anchor_index >= MAX_FRAMES:
        raise Unsuitable("the anchor is beyond the supported frame limit")
    with closing(iter(clip)) as frames:
        gains, offsets, agreement = estimate(frames, anchor_index, clip.fps)
    change = np.abs(gains[:, None] * np.array([64, 192])[None, :, None] + offsets[:, None] - np.array([64, 192])[None, :, None])
    report = {
        "largest_drift": round(float(change.max()), 2),
        "anchor_frame": anchor_index,
        "anchor_seconds": round(anchor_index / clip.fps, 6),
        "frame_count": len(gains),
        "minimum_agreement": round(agreement, 6),
        "strength": strength,
    }
    report_path = os.path.join(out_dir, "color-drift.json")
    with tempfile.TemporaryDirectory(dir=out_dir) as work:
        staged_report = os.path.join(work, "color-drift.json")
        with open(staged_report, "w", encoding="utf-8") as file:
            json.dump(report, file, indent=2)
        video = encode(clip, path, render(iter(clip), gains, offsets, anchor_index, strength),
                       len(gains), work, out_dir)
        os.replace(staged_report, report_path)
    return {"video": video, "report": {"path": report_path, "format": "json", "props": report}}
