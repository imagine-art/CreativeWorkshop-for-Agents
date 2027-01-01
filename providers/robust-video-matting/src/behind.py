"""Follow the scenery behind the people and lay the title between the two."""
import cv2
import numpy as np


def composite(image, foreground, alpha, color, coverage, softness):
    result = image.copy()
    active = (coverage > 0) & (alpha[:, :, 0] < 1)
    if not active.any():
        return result
    a = alpha[active]
    if softness:
        blurred = cv2.GaussianBlur(alpha[:, :, 0], (0, 0), softness)
        # Keep both plateaus and never reveal more of the old background.
        a = np.minimum(a, blurred[active, None])
    t = coverage[active, None]
    behind = a * foreground[active] + (1 - a) * color
    result[active] = np.clip(image[active] * (1 - t) + 255 * t * behind + .5, 0, 255)
    return result


def preview(frame):
    return cv2.resize(frame, (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32)


def changed(a, b):
    # Discard global lighting shifts. A pan retains much of the colour distribution.
    delta = a - b
    residual = np.abs(delta - np.median(delta, axis=(0, 1))).mean()
    shift = np.abs(np.sort(a.reshape(-1, 3), axis=0) - np.sort(b.reshape(-1, 3), axis=0)).mean()
    chroma = np.abs(delta.mean(axis=(0, 1)) - delta.mean()).max()
    return (residual > 30 and shift > 19) or chroma > 55 or abs(delta.mean()) > 100


class Shot:
    def __init__(self):
        self.last = self.pending = None
        self.flash = False

    def check(self, picture, time):
        self.flash = False
        if self.pending:
            before, when = self.pending
            self.pending = None
            if changed(before, picture):
                raise ValueError(f"Cut at {when:.3f}s. Select a single shot.")
            # A one-frame flash returned to the previous scene.
            self.flash = True
        elif self.last is not None and changed(self.last, picture):
            self.pending = self.last, time
        self.last = picture

    def finish(self):
        if self.pending:
            raise ValueError(f"Cut at {self.pending[1]:.3f}s. Select a single shot.")


WORK = 960             # frames are followed at this width at most, so 4K costs little more than 1080p
AGREE = 2.0            # pixels at that size within which a point follows the same camera move
LEAST = 12             # points that must agree
SHARE = 0.3            # share of the points that must agree; flames, leaves and passers-by may be the rest
LEAP = 0.15            # share of the picture width that a title may move from one frame to the next


def detail(gray):
    """Local contrast without local brightness, so firelight or an exposure change does not look like motion."""
    gray = gray.astype(np.float32)
    reach = max(gray.shape) / 60
    flat = gray - cv2.GaussianBlur(gray, (0, 0), reach)
    spread = np.sqrt(cv2.GaussianBlur(flat * flat, (0, 0), reach))
    return np.clip(128 + 45 * flat / (spread + 6), 0, 255).astype(np.uint8)


def corners(picture, clear, per_cell=12):
    """Corners from every part of the picture, so one busy object cannot outvote the scenery."""
    height, width = picture.shape
    found = []
    for y in range(6):
        for x in range(8):
            top, left = height * y // 6, width * x // 8
            cell = np.s_[top:height * (y + 1) // 6, left:width * (x + 1) // 8]
            points = cv2.goodFeaturesToTrack(picture[cell], per_cell, .05, 5, mask=clear[cell])
            if points is not None:
                found.append(points + np.float32([left, top]))
    return np.concatenate(found) if found else np.empty((0, 1, 2), np.float32)


class Camera:
    """Poses map the first title frame onto each later frame."""

    def __init__(self):
        self.key = self.near = None
        self.previous = np.eye(3)
        self.scale = 1.
        self.error = 0.
        self.share = None
        self.moving = False
        self.low_detail = False

    def _view(self, frame, alpha):
        height, width = alpha.shape[:2]
        self.scale = min(1., WORK / max(height, width))
        size = round(width * self.scale), round(height * self.scale)
        gray = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY), size, interpolation=cv2.INTER_AREA)
        there = cv2.resize(alpha[:, :, 0], size, interpolation=cv2.INTER_AREA)
        around = max(5, max(size) // 45) | 1
        return gray, detail(gray), cv2.erode(np.uint8(there < .05), np.ones((around, around), np.uint8))

    def _match(self, saved, view, wall):
        """The move from a saved view to this one, or None when the scenery does not agree on one."""
        _, picture, clear = view
        if "points" not in saved:        # found only when needed, most frames never become a reference
            saved["points"] = corners(saved["picture"], saved["clear"])
        points, base = saved["points"], saved["pose"]
        if len(points) < LEAST:
            return None
        height, width = picture.shape
        guess = cv2.transform(points, (self.previous @ np.linalg.inv(base))[:2])
        options = dict(winSize=(21, 21), maxLevel=4)
        found, there, _ = cv2.calcOpticalFlowPyrLK(saved["picture"], picture, points, guess.copy(),
                                                   flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **options)
        back, again, _ = cv2.calcOpticalFlowPyrLK(picture, saved["picture"], found, points.copy(),
                                                  flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **options)
        place = np.nan_to_num(found[:, 0], nan=-1, posinf=-1, neginf=-1)
        x, y = np.rint(place).astype(int).T
        good = (there[:, 0] == 1) & (again[:, 0] == 1) & (np.linalg.norm(back - points, axis=2)[:, 0] < 1)
        good &= (x >= 0) & (x < width) & (y >= 0) & (y < height)
        good &= clear[y.clip(0, height - 1), x.clip(0, width - 1)] > 0
        source, target = points[good], found[good]
        if len(source) < LEAST:
            return None
        fit, mask = cv2.estimateAffinePartial2D(source, target, method=cv2.RANSAC, ransacReprojThreshold=AGREE,
                                                maxIters=4000, confidence=.999, refineIters=20)
        if fit is None:
            return None
        keep = mask.ravel().astype(bool)
        if keep.sum() < LEAST or keep.mean() < SHARE:
            return None
        spread = np.ptp(source[keep, 0], axis=0) / [width, height]
        # With a mostly plain wall, a moving picture or passer-by may carry all the corners.
        if spread.max() < .3 or (wall and spread.min() < .65):
            return None
        pose = np.vstack((fit, [0, 0, 1])) @ base
        frame = np.float32([[[0, 0], [width, 0], [0, height], [width, height]]])
        moved = cv2.transform(frame, pose[:2]) - cv2.transform(frame, self.previous[:2])
        if np.linalg.norm(moved, axis=2).max() > LEAP * width:
            return None
        error = np.linalg.norm(cv2.transform(source[keep], fit) - target[keep], axis=2)
        return pose, float(error.max()), float(keep.mean()), int(keep.sum())

    def _pose(self):
        """The last pose at full size."""
        pose = self.previous.copy()
        pose[:2, 2] /= self.scale
        return pose[:2]

    def follow(self, frame, alpha, time, flash=False):
        if flash:        # a flash hides the scenery, so the title stays where it was
            return self._pose()
        view = gray, picture, clear = self._view(frame, alpha)
        saved = lambda: dict(gray=gray, picture=picture, clear=clear, pose=self.previous)
        if self.key is None:
            self.key = self.near = saved()
            return self._pose()
        common = (clear & self.key["clear"]).astype(bool)
        change = cv2.absdiff(gray, self.key["gray"])[common]
        still = wall = False
        if change.size:
            shade = self.key["gray"][common].astype(np.float32)
            wall = ((np.abs(shade - np.median(shade)) < 4) & (change < 5)).mean() > .65
            still = (change > 9).mean() < .025
        # Measure against an early picture while it is in view, so that small errors do not add up.
        match = self._match(self.key, view, wall)
        if match is None and self.near is not self.key:
            match = self._match(self.near, view, wall)
            if match:
                self.key = self.near
        if match is None:
            if not (still or wall):
                raise ValueError(f"Cannot follow the background at {time:.3f}s. Choose an interval within one shot, or set follow_camera=false.")
            self.low_detail = True
            return self._pose()
        pose, error, share, count = match
        self.error = max(self.error, error / self.scale)
        self.share = min(self.share or 1., share)
        height, width = gray.shape
        frame = np.float32([[[0, 0], [width, 0], [0, height], [width, height]]])
        # Hold a title perfectly still until the camera really moves, measuring noise must not make it tremble.
        if not self.moving and np.abs(cv2.transform(frame, pose[:2]) - frame).max() < .75:
            pose = np.eye(3)
        else:
            self.moving = True
        self.previous = pose
        self.near = saved()
        if count < len(self.key["points"]) * .3:
            self.key = self.near
        return self._pose()
