"""Add the blur a camera shutter would have left on everything that moves.

Every frame is replaced by the average of the pictures seen while the shutter is open. Those pictures are drawn between
the real frames by following the movement, so a moving edge smears over what is behind it and still parts stay sharp.
"""

import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import cv2
import numpy as np

from surface import Clip, encode


SIDE = 512           # longest side of the pictures in which movement is measured
STEP = 2.0           # pixels between two drawn pictures
MOST = 16            # most drawn pictures on each side of a frame
STILL = 0.3, 1.0     # pixels of blur: below the first a place is kept as it is, above the second it is fully drawn
AGREE = 1.0          # pixels by which movement there and back may differ
CUT_MATCH = 0.45     # a cut leaves less of the picture than this in place
CUT_LEVEL = 18       # and a larger mean difference, in grey levels, after following the movement
WORKERS = min(8, os.cpu_count() or 1)

_levels = np.arange(256) / 255
LIGHT = np.where(_levels <= 0.04045, _levels / 12.92, ((_levels + 0.055) / 1.055) ** 2.4).astype(np.float32)
_fine = np.arange(65536) / 65535
CODES = np.rint(255 * np.where(_fine <= 0.0031308, _fine * 12.92, 1.055 * _fine ** (1 / 2.4) - 0.055)).astype(np.uint8)


def grid(shape):
    y, x = np.mgrid[:shape[0], :shape[1]].astype(np.float32)
    return np.dstack([x, y])


def fetch(picture, places):
    return cv2.remap(picture, places, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


class Seen:
    """One frame, with the small grey copy in which movement is measured."""

    def __init__(self, picture):
        self.picture = picture
        self.light = None
        height, width = picture.shape[:2]
        self.share = min(1.0, SIDE / max(height, width))
        size = max(16, round(width * self.share)), max(16, round(height * self.share))
        self.grey = cv2.cvtColor(cv2.resize(picture, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)

    def linear(self):
        if self.light is None:
            self.light = LIGHT[self.picture]
        return self.light


class Between:
    """The movement from one frame to the next and back, and how far each can be trusted. None of it across a cut."""

    def __init__(self, first, second, finder):
        self.there = finder.calc(first.grey, second.grey, None)
        self.back = finder.calc(second.grey, first.grey, None)
        places = grid(first.grey.shape)
        self.there_off = np.linalg.norm(self.there + fetch(self.back, places + self.there), axis=2)
        self.back_off = np.linalg.norm(self.back + fetch(self.there, places + self.back), axis=2)
        left = cv2.absdiff(first.grey, fetch(second.grey, places + self.there)).mean()
        self.cut = left > CUT_LEVEL and (self.there_off < AGREE).mean() < CUT_MATCH


def believed(flow, off, other, other_off):
    """Something about to be covered is not found in the next frame, but its movement since the last one is known."""
    if other is None:
        return flow, off
    swap = (off > AGREE) & (other_off < AGREE)
    return np.where(swap[..., None], -other, flow), np.where(swap, AGREE, off)


class Landing:
    """Where each place of a picture drawn between two frames comes from, and which places nothing lands on."""

    def __init__(self, flow, off):
        self.shape = off.shape
        order = np.argsort(-off, axis=None, kind="stable")      # the surest comes last and stays on top
        self.flow = flow.reshape(-1, 2)[order]
        self.start = grid(off.shape).reshape(-1, 2)[order]

    def at(self, part):
        height, width = self.shape
        x, y = np.rint(self.start + part * self.flow).astype(np.int32).T
        inside = (x >= 0) & (y >= 0) & (x < width) & (y < height)
        place = (y * width + x)[inside]
        moved, hit = np.zeros((height * width, 2), np.float32), np.zeros(height * width, np.float32)
        moved[place], hit[place] = self.flow[inside], 1
        moved, hit = moved.reshape(height, width, 2), hit.reshape(height, width)
        # Rounding leaves single empty places inside a surface that grows. Close those, not real gaps.
        near = cv2.boxFilter(hit, -1, (3, 3))
        small = (hit == 0) & (near > 0.5)
        if small.any():
            moved[small] = cv2.boxFilter(moved, -1, (3, 3))[small] / near[small][:, None]
            hit[small] = 1
        return moved, hit


def draw(source, landing, part, places, scale):
    height, width = places.shape[:2]
    moved, hit = landing.at(part)
    moved = cv2.resize(moved * (scale * -part), (width, height), interpolation=cv2.INTER_LINEAR)
    return fetch(source, cv2.add(places, moved)), cv2.resize(hit, (width, height), interpolation=cv2.INTER_LINEAR)


def half(now, flow, off, other, back, back_off, reach, places, pool):
    """The mean of the pictures drawn from `now` towards `other`."""
    height, width = now.picture.shape[:2]
    scale = np.float32([width / off.shape[1], height / off.shape[0]])
    longest = float(np.percentile(np.linalg.norm(flow * scale, axis=2), 99.5)) * reach
    count = int(np.clip(np.ceil(longest / STEP), 1, MOST))
    from_now, from_other = Landing(flow, off), other and Landing(back, back_off)
    light, behind_light = now.linear(), other and other.linear()

    def one(step):
        part = reach * (step + 0.5) / count
        drawn, own = draw(light, from_now, part, places, scale)
        if other is not None:                                   # what was hidden in this frame shows in the other one
            behind, seen = draw(behind_light, from_other, 1 - part, places, scale)
            own = np.maximum(own, 1 - seen)
            gap = own < 1
            weight = own[gap][:, None]
            drawn[gap] = weight * drawn[gap] + (1 - weight) * behind[gap]
        return drawn

    total = np.zeros_like(light)
    for start in range(0, count, WORKERS):
        for drawn in pool.map(one, range(start, min(start + WORKERS, count))):
            cv2.add(total, drawn, total)
    return total / count


def expose(now, before, last, following, after, shutter, places, pool):
    """`last` and `following` are the movements around this frame, or None at a cut and at either end."""
    ways = []
    if following is not None:
        flow, off = believed(following.there, following.there_off, last and last.back, last and last.back_off)
        ways.append((flow, off, after, following.back, following.back_off))
    if last is not None:
        flow, off = believed(last.back, last.back_off, following and following.there, following and following.there_off)
        ways.append((flow, off, before, last.there, last.there_off))
    if not ways:
        return now.picture
    if len(ways) == 1:                                          # carry on the way it was moving
        flow, off, *_ = ways[0]
        ways.append((-flow, off, None, None, None))
    speed = np.max([np.linalg.norm(way[0], axis=2) for way in ways], axis=0) * shutter / now.share
    speed = cv2.dilate(speed, np.ones((3, 3), np.uint8))
    wide = int(np.clip(np.ceil(np.percentile(speed, 99.5) * now.share / 2), 1, 60))
    near = cv2.dilate(speed, np.ones((2 * wide + 1, 2 * wide + 1), np.uint8))
    share = np.clip((near - STILL[0]) / (STILL[1] - STILL[0]), 0, 1).astype(np.float32)
    if not share.any():
        return now.picture
    height, width = now.picture.shape[:2]
    light = sum(half(now, *way, shutter / 2, places, pool) for way in ways) / 2
    share = cv2.resize(share, (width, height), interpolation=cv2.INTER_LINEAR)[..., None]
    light = share * light + (1 - share) * now.linear()
    return CODES[np.rint(np.clip(light, 0, 1) * 65535).astype(np.uint16)]


def render(pictures, shutter):
    """`shutter` is the share of the time between two frames that the shutter is open."""
    finder = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)

    def link(first, second):
        found = Between(first, second, finder)
        return None if found.cut else found

    before = now = last = places = None
    with ThreadPoolExecutor(WORKERS) as pool:
        for picture in pictures:
            after = Seen(picture)
            if now is None:
                places = grid(picture.shape)
            else:
                following = link(now, after)
                yield expose(now, before, last, following, after, shutter, places, pool)
                before, last = now, following
            now = after
        if now is not None:
            yield expose(now, before, last, None, None, shutter, places, pool)


def add(path, settings, out_dir):
    clip = Clip(path)
    count = 0

    def counted():
        nonlocal count
        with closing(iter(clip)) as frames:
            for picture in render(frames, settings["shutter"] / 360):
                count += 1
                yield picture

    with tempfile.TemporaryDirectory(dir=out_dir) as work:
        video = encode(clip, path, counted(), 0, work, out_dir)
    video["props"]["duration"] = round(count / clip.fps, 3)
    return video
