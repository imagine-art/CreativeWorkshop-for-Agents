"""Move the focus of a finished shot from one thing to another, with the blur of a real lens.

The clip is read twice. First every frame gets a small map of how near things are, held steady from frame to frame.
Then the focus is planned from the marked points, and every frame is drawn in layers, the furthest first, so that
sharp things in front never smear into the blur behind them.
"""
import math
import os
import tempfile
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import cv2
import numpy as np

from focus_video import Clip, write

LONGEST = 60                 # seconds
LOOK_SIDE = 518              # nearness is worked out with the long side this many pixels
WIDEST = .03                 # radius of the strongest blur at amount 1, as a share of the picture's short side
APART = .06                  # points closer in depth than this share of the scene give no visible pull
ALIKE = .6                   # how alike the detail of two frames in a row is, at least, within one shot
AGREE = .2                   # or the share of it whose movement is the same forwards and backwards
PATCH = 3                    # half the side of the area that is read around a point, in nearness pixels
JUMP = .15                   # a followed point that changes depth faster than this per frame is hidden
WORKERS = min(4, os.cpu_count() or 1)
LARGEST = 4096               # pixels on the long side
EASES = {"smooth": lambda s: s * s * (3 - 2 * s), "linear": lambda s: s,
         "slow-start": lambda s: s * s, "slow-end": lambda s: s * (2 - s)}

_levels = np.arange(256) / 255
LIGHT = np.where(_levels <= .04045, _levels / 12.92, ((_levels + .055) / 1.055) ** 2.4).astype(np.float32)
_fine = np.arange(65536) / 65535
CODES = np.rint(255 * np.where(_fine <= .0031308, _fine * 12.92, 1.055 * _fine ** (1 / 2.4) - .055)).astype(np.uint8)


class Unsuitable(ValueError):
    """The settings are fine, but this shot cannot be done."""


# ---- what to focus on ----

def read_points(text):
    """'0,0.3,0.5 2,0.7,0.4' is one point at the start and one at 2 seconds."""
    points = []
    for number, item in enumerate(str(text).split(), 1):
        try:
            t, x, y = map(float, item.split(","))
        except ValueError as exc:
            raise ValueError(f"point {number} is not second,x,y, such as 1.5,0.3,0.6") from exc
        if not (0 <= x <= 1 and 0 <= y <= 1):
            raise ValueError(f"point {number} is outside the picture; x and y are shares of it, from 0 to 1")
        if not (0 <= t < math.inf):
            raise ValueError(f"point {number} has no usable second")
        if points and t <= points[-1][0]:
            raise ValueError(f"point {number} must come later than the point before it")
        points.append((t, x, y))
    if not 1 <= len(points) <= 32:
        raise ValueError("give 1 to 32 points")
    return points


# ---- how near everything is ----

def look_size(size):
    """The model wants sides that are multiples of 14."""
    share = LOOK_SIDE / max(size)
    return tuple(max(14, round(side * share / 14) * 14) for side in size)


def estimator(load):
    """A function from an RGB picture to nearness, of any scale and offset."""
    _, model = load()
    import torch
    mean, spread = np.float32([.485, .456, .406]), np.float32([.229, .224, .225])

    def nearness(picture):
        values = ((picture.astype(np.float32) / 255 - mean) / spread).transpose(2, 0, 1)[None]
        with torch.inference_mode():
            found = model(pixel_values=torch.from_numpy(np.ascontiguousarray(values))).predicted_depth[0].numpy()
        if not np.isfinite(found).all():
            raise ValueError("the depth model returned no usable depth")
        return cv2.resize(found.astype(np.float32), picture.shape[1::-1], interpolation=cv2.INTER_LINEAR)
    return nearness


def flow_between(first, second):
    return cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST).calc(first, second, None)


def moved(values, flow):
    height, width = flow.shape[:2]
    x, y = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    return cv2.remap(values, x + flow[..., 0], y + flow[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def detail(grey):
    grey = grey.astype(np.float32)
    return grey - cv2.GaussianBlur(grey, (0, 0), 6)


def another_shot(before, now, flow):
    """Whether `now` cannot be `before` a moment later. Flow bends any picture into any other to some extent, so the
    broad light and shade of two shots often match; their detail does not, and the way back leads somewhere else."""
    fine = detail(now)
    warped = detail(moved(before, flow))
    size = float(fine.std() * warped.std())
    if size < .25 or float((fine * warped).mean() - fine.mean() * warped.mean()) / size >= ALIKE:
        return False
    there = cv2.GaussianBlur(np.abs(fine), (0, 0), 3) > 2
    if not there.any():
        return False
    miss = flow + moved(flow_between(before, now), flow)
    return float((np.hypot(miss[..., 0], miss[..., 1])[there] < 1.5).mean()) < AGREE


class Steady:
    """The model judges each frame alone, so its scale wanders. This holds it to the frames before."""

    def __init__(self):
        self.grey = self.near = None

    def add(self, grey, near):
        """The steadied nearness, or None if this frame belongs to another shot."""
        if self.grey is not None and grey.std() < 2:             # a black frame says nothing about depth
            return self.near
        if self.grey is not None and self.grey.std() >= 2:
            flow = flow_between(grey, self.grey)
            if another_shot(self.grey, grey, flow):
                return None
            before, old = moved(self.grey, flow).astype(np.float32), moved(self.near, flow)
            now = grey.astype(np.float32)
            # Brightness may change as a whole, so only what differs from that counts as a mismatch.
            light = now.std() / max(float(before.std()), 1e-3)
            wrong = np.abs((before - before.mean()) * light - (now - now.mean()))
            sure = wrong < 12
            if sure.mean() > .1:
                # Both spreads are measured the same way. A least-squares fit would shrink the depth a little each frame.
                scale = float(old[sure].std()) / max(float(near[sure].std()), 1e-6)
                near = (near - near[sure].mean()) * scale + old[sure].mean()
            span = max(float(np.ptp(np.percentile(near, (2, 98)))), 1e-6)
            keep = .8 * np.exp(-(wrong / 10) ** 2) * np.exp(-((old - near) / (.1 * span)) ** 2)
            near = near + keep * (old - near)
        self.grey, self.near = grey, near.astype(np.float32)
        return self.near


class Survey:
    """Nearness and a small grey copy of every frame, kept on disk."""

    def __init__(self, clip, nearness, folder):
        self.size = width, height = look_size(clip.size)
        self.shape = height, width
        steady, spans, self.count = Steady(), [], 0
        names = [os.path.join(folder, name) for name in ("near", "grey")]
        with open(names[0], "wb") as nears, open(names[1], "wb") as greys, closing(iter(clip)) as frames:
            for picture in frames:
                if self.count >= LONGEST * clip.fps + 1:
                    raise ValueError(f"this video is longer than {LONGEST} seconds; trim it to one shot first")
                small = cv2.resize(picture, self.size, interpolation=cv2.INTER_AREA)
                grey = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
                near = steady.add(grey, nearness(small))
                if near is None:
                    raise Unsuitable(f"the picture cuts to another shot at {self.count / clip.fps:.2f} s; "
                                     "split the video there and do each shot on its own")
                spans.append(np.percentile(near, (2, 98)))
                nears.write(near.tobytes())
                greys.write(grey.tobytes())
                self.count += 1
        low, high = np.median(spans, 0)
        self.span = float(high - low)
        if not self.span > 1e-6 * max(1.0, abs(float(high))):
            raise Unsuitable("everything in this shot looks equally far away, so there is nothing to blur")
        self.low = float(low)
        self.nears = np.memmap(names[0], np.float32, "r", shape=(self.count, *self.shape))
        self.greys = np.memmap(names[1], np.uint8, "r", shape=(self.count, *self.shape))

    def close(self):
        self.nears._mmap.close()                 # Windows cannot delete a file that is still mapped
        self.greys._mmap.close()

    def near(self, frame):
        """Nearness from about 0 (furthest) to 1 (nearest)."""
        return (self.nears[frame] - self.low) / self.span

    def follow(self, frame, x, y, start, end):
        """Nearness of the thing at x, y in one frame, for every frame from start to end."""
        height, width = self.shape
        found = {}

        def around(values, px, py):
            left, top = int(round(px)), int(round(py))
            return values[max(0, top - PATCH):top + PATCH + 1, max(0, left - PATCH):left + PATCH + 1]

        origin = min(width - 1, x * width), min(height - 1, y * height)
        found[frame] = float(np.median(around(self.near(frame), *origin)))
        for step, last in ((1, end), (-1, start)):
            (px, py), value = origin, found[frame]
            for now in range(frame + step, last + step, step):
                there = np.median(around(flow_between(self.greys[now - step], self.greys[now]), px, py), (0, 1))
                back = flow_between(self.greys[now], self.greys[now - step])
                qx, qy = px + float(there[0]), py + float(there[1])
                if 0 <= qx <= width - 1 and 0 <= qy <= height - 1:
                    home = np.median(around(back, qx, qy), (0, 1))
                    seen = float(np.median(around(self.near(now), qx, qy)))
                    if np.hypot(*(there + home)) < 2 and abs(seen - value) < JUMP:
                        px, py, value = qx, qy, seen
                found[now] = value               # hidden or out of the picture: the focus stays where it was
        return found


def beyond(points, seconds, fps):
    last = int(max(0, seconds - 1 / fps) * 1000 + 1e-6) / 1000         # rounded down, so that it can be used as it is
    return ValueError(f"point {len(points)} is at {points[-1][0]:g} s, but the video ends at {seconds:.2f} s; "
                      f"its last frame is at {last:.3f} s")


def plan(survey, points, fps, pull, ease):
    """The nearness that is sharp in every frame."""
    at = [round(t * fps) for t, _, _ in points]
    if at[-1] >= survey.count:
        raise beyond(points, survey.count / fps, fps)
    if len(set(at)) < len(at):
        raise ValueError("two points fall on the same frame")
    starts = [0] + [max(at[i - 1], round((points[i][0] - pull) * fps)) for i in range(1, len(at))]
    ends = at[1:] + [survey.count - 1]
    seen = []
    for (_, x, y), frame, start, end in zip(points, at, starts, ends):
        track = survey.follow(frame, x, y, start, end)
        values = np.float32([track[i] for i in range(start, end + 1)])
        smooth = cv2.GaussianBlur(values[None], (0, 0), max(.5, .08 * fps), borderType=cv2.BORDER_REPLICATE)[0]
        seen.append(dict(zip(range(start, end + 1), smooth.tolist())))
    for i in range(1, len(at)):
        if abs(seen[i][at[i]] - seen[i - 1][at[i]]) < APART:
            raise Unsuitable(f"points {i} and {i + 1} are almost equally far away, so moving the focus between them "
                             "would not show; choose points at different distances")
    focus = []
    for frame in range(survey.count):
        now = max((i for i in range(len(at)) if starts[i] <= frame), default=0)
        value = seen[now][frame]
        if now and frame < at[now]:
            share = EASES[ease]((frame - starts[now]) / (at[now] - starts[now]))
            value = seen[now - 1][frame] + share * (value - seen[now - 1][frame])
        focus.append(value)
    return focus


# ---- the blur of a lens ----

def aperture(radius, blades):
    """The shape that one point of light becomes: a disc, or a polygon with that many sides."""
    reach = math.ceil(radius)
    fine = 8
    axis = (np.arange((2 * reach + 1) * fine) + .5) / fine - reach - .5
    x, y = np.meshgrid(axis, axis)
    if blades:
        turn = 2 * math.pi / blades
        angle = (np.arctan2(x, y) + turn / 2) % turn - turn / 2
        # As large as the disc, so that fewer blades do not mean less blur.
        size = radius * math.sqrt(math.pi / (blades * math.tan(math.pi / blades)))
        inside = np.hypot(x, y) * np.cos(angle) <= size
        if size / math.cos(math.pi / blades) > reach + .5 and radius > .5:
            inside &= np.hypot(x, y) <= reach + .5
    else:
        inside = np.hypot(x, y) <= radius
    shape = cv2.resize(inside.astype(np.float32), (2 * reach + 1,) * 2, interpolation=cv2.INTER_AREA)
    return shape / shape.sum()


def fill(light, cover):
    """Continue the colors around a hole into it. `light` is already multiplied by `cover`."""
    if min(cover.shape) <= 2:
        return light / np.maximum(cover, 1e-4)[..., None]
    size = cover.shape[1::-1]
    half = (size[0] + 1) // 2, (size[1] + 1) // 2
    rest = cv2.resize(fill(cv2.resize(light, half, interpolation=cv2.INTER_AREA),
                           cv2.resize(cover, half, interpolation=cv2.INTER_AREA)), size, interpolation=cv2.INTER_LINEAR)
    return light + (1 - np.minimum(cover, 1))[..., None] * rest


class Lens:
    def __init__(self, size, amount=.5, blades=0, highlights=.3, sharp_depth=.1):
        self.size = size
        self.most = amount * WIDEST * min(size)
        self.highlights, self.zone = highlights, sharp_depth
        steps = [0.0, 1.0]
        while steps[-1] < self.most:
            steps.append(max(steps[-1] + 1, steps[-1] * 1.35))
        self.steps = np.float32(steps)
        self.kernels = []
        for radius in steps:
            smaller = 4 if radius >= 12 else 2 if radius >= 5 else 1     # a wide blur has no detail to lose
            self.kernels.append((smaller, aperture(radius / smaller, blades) if radius else None))

    def sharpen_edges(self, near, picture):
        """Bring small nearness up to the size of the picture, with its edges on the edges of the picture."""
        near = cv2.resize(near, self.size, interpolation=cv2.INTER_LINEAR)
        guide = cv2.cvtColor(picture, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
        side = max(3, 2 * round(1.5 * max(self.size) / LOOK_SIDE) + 1)

        def mean(values):
            return cv2.boxFilter(values, -1, (side, side), borderType=cv2.BORDER_REFLECT)
        middle, level = mean(guide), mean(near)
        slope = (mean(guide * near) - middle * level) / (mean(guide * guide) - middle * middle + 1e-3)
        return mean(slope) * guide + mean(level - slope * middle)

    def radius(self, near, focus):
        """Blur in pixels: below 0 behind the focus, above 0 in front of it."""
        away = near - focus
        return np.sign(away) * np.minimum(np.maximum(np.abs(away) - self.zone, 0) * self.most, self.steps[-1])

    def spread(self, light, share, step):
        smaller, kernel = self.kernels[step]
        layer = cv2.merge([*cv2.split(light * share[..., None]), share])
        if kernel is None:
            return layer
        if smaller > 1:
            layer = cv2.resize(layer, tuple(max(1, side // smaller) for side in self.size), interpolation=cv2.INTER_AREA)
        layer = cv2.filter2D(layer, -1, kernel, borderType=cv2.BORDER_REFLECT)
        return cv2.resize(layer, self.size, interpolation=cv2.INTER_LINEAR) if smaller > 1 else layer

    def layers(self, light, places, order):
        """Layers over each other, the furthest first: their light, and how much of each place they cover.

        `places` says which blur each pixel gets, counted in steps; a pixel between two steps is shared by both.
        """
        total = cover = None
        for step in order:
            share = np.maximum(1 - np.abs(places - np.float32(step)), 0)
            if share.max() < 1e-3:
                continue
            layer = self.spread(light, share, step)
            own = cv2.extractChannel(layer, 3)
            if total is None:
                total, cover = layer, own
            else:
                total *= cv2.merge([1 - own] * 4)
                total += layer
                cover += own
        return total, cover

    def through(self, picture, near, focus):
        if not self.most:
            return picture
        blur = self.radius(self.sharpen_edges(near, picture), focus).astype(np.float32)
        light = plain = LIGHT[picture]
        if self.highlights:
            # Lamps are brighter than a file can store. Giving some of that back makes them bloom into discs.
            # A large bright surface is just a bright surface, so only small ones count.
            bright = np.clip((plain.max(2) + plain.mean(2) - 1) / .8, 0, 1)
            small = tuple(max(1, side // 8) for side in self.size)
            around = cv2.GaussianBlur(cv2.resize(bright, small, interpolation=cv2.INTER_AREA), (0, 0), max(1, self.most / 4))
            bright *= np.clip(1.5 - 3 * cv2.resize(around, self.size, interpolation=cv2.INTER_LINEAR), 0, 1)
            bright *= np.minimum(np.abs(blur) / 4, 1)
            light = plain * (1 + 6 * self.highlights * bright)[..., None]
        places = np.interp(np.abs(blur), self.steps, np.arange(len(self.steps))).astype(np.float32)
        front = blur > 0
        steps = range(len(self.steps))
        back, _ = self.layers(light, np.where(front, np.float32(-9), places), reversed(steps))   # nothing in front is in it
        if back is None:
            result = np.zeros_like(light)
        else:
            result = fill(back[..., :3], back[..., 3]) if back[..., 3].min() < .999 else back[..., :3] / back[..., 3:]
        if front.any():
            near_ones, cover = self.layers(light, np.where(front, places, np.float32(-9)), steps)
            if near_ones is not None:
                cover = np.minimum(cover, 1)[..., None]
                result = result * (1 - cover) + near_ones[..., :3] / np.maximum(near_ones[..., 3:], 1e-4) * cover
        return CODES[np.rint(np.clip(result, 0, 1) * 65535).astype(np.uint16)]


def in_order(work, items, workers):
    """Do a few at a time and give them back in order."""
    with ThreadPoolExecutor(workers) as pool, closing(items):
        waiting = deque()
        for item in items:
            waiting.append(pool.submit(work, *item))
            if len(waiting) > workers:
                yield waiting.popleft().result()
        while waiting:
            yield waiting.popleft().result()


def run(path, settings, out_dir, nearness):
    points = read_points(settings["points"])
    clip = Clip(path)
    if clip.stated and clip.stated > LONGEST + 1:
        raise ValueError(f"this video is longer than {LONGEST} seconds; trim it to one shot first")
    if clip.stated and points[-1][0] > clip.stated + .1:
        raise beyond(points, clip.stated, clip.fps)
    if max(clip.size) > LARGEST:
        raise ValueError(f"this video is {clip.size[0]}x{clip.size[1]}; make its long side {LARGEST} pixels or less first")
    workers = max(1, min(WORKERS, 10_000_000 // (clip.size[0] * clip.size[1])))         # large frames need the memory
    lens = Lens(clip.size, **{name: settings[name] for name in ("amount", "blades", "highlights", "sharp_depth")})
    video, preview = (os.path.join(out_dir, name) for name in ("video.mp4", "preview.mp4"))
    with tempfile.TemporaryDirectory(dir=out_dir) as folder:
        survey = Survey(clip, nearness, folder)
        try:
            focus = plan(survey, points, clip.fps, settings["pull"], settings["ease"])

            def jobs():
                with closing(iter(clip)) as frames:
                    for frame, picture in enumerate(frames):
                        yield picture, survey.near(frame), focus[frame]

            def seen():
                for frame in range(survey.count):
                    near = survey.near(frame)
                    grey = np.rint(np.clip(near, 0, 1) * 200 + 20).astype(np.uint8)
                    shown = cv2.merge([grey] * 3)
                    sharp = np.abs(near - focus[frame]) <= max(lens.zone, .02)
                    shown[sharp] = shown[sharp] // 2 + np.uint8([0, 120, 30])
                    yield shown

            write(in_order(lens.through, jobs(), workers), clip.size, clip.rate, video, path)
            write(seen(), survey.size, clip.rate, preview)
            count = survey.count
        finally:
            survey.close()
    props = {"duration": round(count / clip.fps, 3), "fps": round(clip.fps, 3)}
    return {"video": {"path": video, "format": "mp4", "props": {
                "width": clip.size[0], "height": clip.size[1], "has_audio": clip.has_audio, **props}},
            "preview": {"path": preview, "format": "mp4", "props": {
                "width": survey.size[0], "height": survey.size[1], "has_audio": False, **props}}}
