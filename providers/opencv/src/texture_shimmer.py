"""Calm fine texture that is redrawn in every frame, by following each part of the picture through nearby frames.

Only the fine detail is averaged over time. Light, colour and large shapes always come from the frame itself, so
a wrong match can cost a little detail but cannot leave a ghost.
"""
import json
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import cv2
import numpy as np

from surface import Clip, encode

MAX_SECONDS = 30
MAX_FRAMES = 1800
MAX_PIXELS = 4_194_304
FEWEST = 5
FLOW_SIDE = 960        # movement is measured at this size
FINE = 1.5             # detail smaller than about this many pixels counts as texture
TONE = 6.0             # how far the smooth picture may differ before a match is distrusted
TEAR = 0.5             # change of movement from pixel to pixel that marks the outline of something moving
SAME_SHOT = 0.2        # with less of the picture matched than this, the other frame belongs to another shot


class Unsuitable(Exception):
    """The shot falls outside the supported limits."""


def separate(frame):
    pixels = frame.astype(np.float32)
    smooth = cv2.GaussianBlur(pixels, (0, 0), FINE)
    return smooth, pixels - smooth


def small_grey(frame):
    grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    scale = min(1.0, FLOW_SIDE / max(grey.shape))
    if scale < 1:
        size = [max(16, round(side * scale)) for side in grey.shape[::-1]]
        grey = cv2.resize(grey, size, interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(grey, (0, 0), 1)       # the shimmer itself must not steer the match


class Frame:
    """One picture with what every comparison needs from it."""

    def __init__(self, picture):
        self.picture = picture
        self.grey = small_grey(picture)
        self.smooth, self.detail = separate(picture)


def movement(current, other):
    """Where each pixel of the current frame is in the other one, and where that movement tears."""
    height, width = current.picture.shape[:2]
    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(current.grey, other.grey, None)
    tear = np.maximum(np.abs(cv2.Sobel(flow, cv2.CV_32F, 1, 0)).max(2),
                      np.abs(cv2.Sobel(flow, cv2.CV_32F, 0, 1)).max(2)) / 8
    if flow.shape[:2] != (height, width):
        ratio = np.float32([width / flow.shape[1], height / flow.shape[0]])
        flow = cv2.resize(flow, (width, height), interpolation=cv2.INTER_LINEAR) * ratio
        tear = cv2.resize(tear, (width, height), interpolation=cv2.INTER_LINEAR)
    return flow, tear


def matched_detail(current, other):
    """The other frame's detail moved onto the current one, and how far to trust it at each pixel."""
    height, width = current.picture.shape[:2]
    flow, tear = movement(current, other)
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    x, y = x + flow[..., 0], y + flow[..., 1]
    moved = cv2.remap(other.picture, x, y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    smooth, detail = separate(moved)
    apart = cv2.GaussianBlur(np.abs(smooth - current.smooth).max(2), (0, 0), 2)
    trust = np.exp(-(apart / TONE) ** 2 - (tear / TEAR) ** 2)
    trust[(x < 0) | (y < 0) | (x > width - 1) | (y > height - 1)] = 0
    return detail, trust


def calm(current, earlier, later, settings, pool):
    """One finished picture. Earlier and later frames come nearest first; a cut ends the list on its side."""
    matches = list(pool.map(lambda other: matched_detail(current, other), [*earlier, *later]))
    total, weight = current.detail.copy(), np.ones(current.picture.shape[:2], np.float32)
    used, lost = 0, False
    for side in (matches[:len(earlier)], matches[len(earlier):]):
        for detail, trust in side:
            if trust.mean() < SAME_SHOT:
                lost = True
                break
            total += trust[..., None] * detail
            weight += trust
            used += 1
    if not used:
        return current.picture, lost
    limit = settings["largest_change"]
    change = np.clip(settings["strength"] * (total / weight[..., None] - current.detail), -limit, limit)
    return np.rint(current.picture + change).clip(0, 255).astype(np.uint8), lost


def calmed_frames(source, settings, report):
    reach = settings["nearby_frames"]
    changed = 0.0
    threads = cv2.getNumThreads()
    cv2.setNumThreads(1)       # the measured movement depends on how the picture is shared between threads
    try:
        with closing(source) as frames, ThreadPoolExecutor(min(2 * reach, os.cpu_count() or 1)) as pool:
            if settings["strength"] == 0:
                yield from frames
                return
            held, at = [], 0       # neighbouring frames, and which of them is next to finish
            ended = False
            while True:
                while not ended and len(held) <= at + reach:
                    picture = next(frames, None)
                    if picture is None:
                        ended = True
                    else:
                        held.append(Frame(picture))
                if at == len(held):
                    break
                output, lost = calm(held[at], held[max(0, at - reach):at][::-1], held[at + 1:at + 1 + reach],
                                   settings, pool)
                difference = float(cv2.absdiff(output, held[at].picture).mean())
                changed += difference
                report["changed_frames"] += difference > 0
                report["poorly_matched_frames"] += lost
                yield output
                at += 1
                if at > reach:
                    held.pop(0)
                    at -= 1
    finally:
        cv2.setNumThreads(threads)
        report["mean_change"] = round(changed / max(1, report["frame_count"]), 3)


def restore(path, settings, out_dir):
    clip = Clip(path)
    width, height = clip.size
    if min(clip.size) < 32 or width * height > MAX_PIXELS:
        raise Unsuitable("use pictures of at least 32 pixels on each side and at most 4,194,304 pixels in total")
    count = 0
    with closing(iter(clip)) as frames:
        for count, _ in enumerate(frames, start=1):
            if count > MAX_FRAMES or (count - 1) / clip.fps >= MAX_SECONDS:
                raise Unsuitable("trim the shot to at most 30 seconds and 1,800 frames")
    if count < FEWEST:
        raise Unsuitable("at least five frames are needed to tell shimmer from detail")

    report = {"frame_count": count, "changed_frames": 0, "poorly_matched_frames": 0, "mean_change": 0.0}
    with tempfile.TemporaryDirectory(dir=out_dir) as work:
        video = encode(clip, path, calmed_frames(iter(clip), settings, report), count, work, out_dir)
    report_path = os.path.join(out_dir, "texture-shimmer.json")
    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
    return {"video": video, "report": {"path": report_path, "format": "json", "props": report}}
