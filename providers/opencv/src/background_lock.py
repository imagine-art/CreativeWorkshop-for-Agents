"""Build a static plate from the unprotected samples of a locked-off shot."""

import json
import math
import os
import tempfile
from contextlib import closing
from itertools import zip_longest

import cv2
import numpy as np

from removal import Stack
from surface import Clip, encode


MAX_SECONDS = 30
MAX_FRAMES = 1800
MAX_CACHE_BYTES = 2 * 1024 ** 3
BAND_BYTES = 8 * 1024 ** 2
MINIMUM_LOCKED_SHARE = 0.1


class Unsuitable(Exception):
    """The source or mask cannot produce a reliable plate."""


def build_plate(stack, minimum_observations):
    height, width = stack.shape[:2]
    rows = max(1, BAND_BYTES // (stack.count * width * 4))
    plate = np.empty((height, width, 3), dtype=np.uint8)
    locked = np.zeros((height, width), dtype=bool)
    never_visible = 0
    weakest = stack.count
    for top in range(0, height, rows):
        bottom = min(height, top + rows)
        band = np.stack([stack.rows(index, top, bottom) for index in range(stack.count)])
        visible = band[..., 3] == 0
        count = visible.sum(axis=0)
        enough = count >= minimum_observations
        locked[top:bottom] = enough
        never_visible += int((count == 0).sum())
        if enough.any():
            weakest = min(weakest, int(count[enough].min()))
        # Hidden entries sort last. Pixels outside `locked` never use this plate.
        values = np.where(visible[..., None], band[..., :3], 255)
        values.sort(axis=0)
        lower = np.maximum(count - 1, 0) // 2
        upper = count // 2
        low_values = np.take_along_axis(values, lower[None, ..., None], axis=0)[0].astype(np.uint16)
        high_values = np.take_along_axis(values, upper[None, ..., None], axis=0)[0]
        plate[top:bottom] = (low_values + high_values + 1) // 2
    background = int(locked.sum())
    if background < locked.size * MINIMUM_LOCKED_SHARE:
        raise Unsuitable("too little of the background is visible in enough frames")
    return plate, locked, {
        "background_pixels": background,
        "always_protected_pixels": never_visible,
        "rarely_visible_pixels": locked.size - background - never_visible,
        "minimum_visible_frames": weakest,
    }


class CameraCheck:
    """Reject clear global motion or cuts where the background gives evidence."""

    def __init__(self, picture, mask):
        height, width = mask.shape
        self.scale = min(1.0, 480 / max(height, width))
        self.size = (max(1, round(width * self.scale)), max(1, round(height * self.scale)))
        self.reference, self.open = self.prepare(picture, mask)
        self.points = cv2.goodFeaturesToTrack(self.reference, 180, 0.015, 6, mask=self.open)
        self.checked = 0

    def prepare(self, picture, mask):
        gray = cv2.resize(cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY), self.size,
                          interpolation=cv2.INTER_AREA)
        hidden = cv2.resize(mask, self.size, interpolation=cv2.INTER_NEAREST)
        open_area = cv2.erode(255 - hidden, np.ones((5, 5), np.uint8))
        return gray, open_area

    def check(self, picture, mask):
        now, open_area = self.prepare(picture, mask)
        common = (self.open > 0) & (open_area > 0)
        if common.mean() >= 0.25:
            difference = np.abs(now[common].astype(np.int16) - self.reference[common])
            if np.median(difference) > 42:
                raise Unsuitable("background changes too much for one locked-off shot")
        if self.points is None or len(self.points) < 12:
            return
        moved, status, _ = cv2.calcOpticalFlowPyrLK(self.reference, now, self.points, None)
        if moved is None:
            return
        returned, reverse_status, _ = cv2.calcOpticalFlowPyrLK(now, self.reference, moved, None)
        if returned is None:
            return
        source, target = self.points[:, 0], moved[:, 0]
        consistent = ((status.ravel() > 0) & (reverse_status.ravel() > 0)
                      & (np.linalg.norm(returned[:, 0] - source, axis=1) < 1))
        source, target = source[consistent], target[consistent]
        columns, lines = np.rint(target).astype(int).T
        width, height = self.size
        visible = ((columns >= 0) & (columns < width) & (lines >= 0) & (lines < height)
                   & (open_area[lines.clip(0, height - 1), columns.clip(0, width - 1)] > 0))
        source, target = source[visible], target[visible]
        if len(source) < 12:
            return
        transform, inliers = cv2.estimateAffinePartial2D(
            source, target, method=cv2.RANSAC, ransacReprojThreshold=1.5)
        if transform is None or inliers.mean() < 0.65:
            return
        points = source[inliers.ravel() != 0]
        if len(points) < 12 or np.any(np.ptp(points, axis=0) < np.array(self.size) * 0.35):
            return
        self.checked += 1
        displacement = points @ transform[:, :2].T + transform[:, 2] - points
        if np.median(np.linalg.norm(displacement, axis=1)) > max(2.5 * self.scale, min(self.size) * 0.018):
            raise Unsuitable("the camera appears to move across the shot")


def composite(picture, mask, plate, edge_softness):
    if not edge_softness or not mask.any():
        return np.where(mask[..., None] > 0, picture, plate)
    distance = cv2.distanceTransform(255 - mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    original = np.maximum(0, 1 - distance / edge_softness)[..., None]
    return np.rint(picture * original + plate * (1 - original)).astype(np.uint8)


def collect(source, mask_clip, stack, minimum):
    width, height = source.size
    with closing(iter(source)) as pictures, closing(iter(mask_clip)) as masks:
        for index, (picture, matte) in enumerate(zip_longest(pictures, masks)):
            if picture is None or matte is None:
                raise Unsuitable("the picture and mask videos have different frame counts")
            if (index >= MAX_FRAMES or index / source.fps >= MAX_SECONDS
                    or (index + 1) * width * height * 4 > MAX_CACHE_BYTES):
                raise Unsuitable("the shot exceeds 30 seconds, 1,800 frames or the 2 GiB decoded cache limit")
            mask = cv2.threshold(cv2.cvtColor(matte, cv2.COLOR_BGR2GRAY), 127, 255, cv2.THRESH_BINARY)[1]
            where = f"frame {index} at {index / source.fps:.3f}s"
            if cv2.countNonZero(mask) * 2 >= mask.size:
                raise Unsuitable(f"{where}: the white mask covers half the picture or more")
            if index == 0:
                motion = CameraCheck(picture, mask)
            else:
                try:
                    motion.check(picture, mask)
                except Unsuitable as exc:
                    raise Unsuitable(f"{where}: {exc}") from exc
            stack.add(np.dstack((picture, mask)))
    if stack.count < minimum:
        raise Unsuitable("the shot is shorter than the minimum background observation count")
    return motion.checked


def lock(path, mask_path, settings, out_dir):
    source, mask_clip = Clip(path), Clip(mask_path)
    if source.size != mask_clip.size or not math.isclose(source.fps, mask_clip.fps, rel_tol=0.0001):
        raise Unsuitable("the picture and mask videos must have the same size and frame rate")
    width, height = source.size
    minimum = settings["minimum_observations"]
    softness = settings["edge_softness"]
    with tempfile.TemporaryDirectory(dir=out_dir) as work:
        with Stack(os.path.join(work, "frames"), (height, width, 4)) as stack:
            checked = collect(source, mask_clip, stack, minimum)
            plate, locked, report = build_plate(stack, minimum)

            def pictures():
                for index in range(stack.count):
                    frame = stack[index]
                    # Too few views make a poor median, so those pixels keep the original.
                    keep = np.where(locked, frame[..., 3], 255).astype(np.uint8)
                    yield composite(frame[..., :3], keep, plate, softness)

            report.update(frame_count=stack.count, camera_checks=checked, edge_softness=softness)
            staged = os.path.join(work, "background-lock.json")
            with open(staged, "w", encoding="utf-8") as file:
                json.dump(report, file, indent=2)
            video = encode(source, path, pictures(), stack.count, work, out_dir)
            report_path = os.path.join(out_dir, "background-lock.json")
            os.replace(staged, report_path)
    return {"video": video, "report": {"path": report_path, "format": "json", "props": report}}
