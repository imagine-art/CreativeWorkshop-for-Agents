"""Make a digital video look like it was shot and printed on film.

Every part is separate: colour and tone, red glow around bright places, grain, unsteady gate and dust. Sizes follow
the height of the picture, so a small and a large copy of a video look alike. The seed decides everything random.
"""

import os
import re
import subprocess
import tempfile
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import cv2
import numpy as np

from surface import Clip, encode, ffmpeg

# For each stock: how much of red, green and blue goes into each new channel (rows red, green, blue; each adds up to 1,
# so grey keeps its brightness), then five points per channel (shadows to highlights) of the tone curve.
AT = [0, 0.25, 0.5, 0.75, 1]
STOCKS = {
    "warm-daylight": ([[1.10, -0.08, -0.02], [-0.03, 1.06, -0.03], [-0.02, -0.10, 1.12]],
                      [[0.030, 0.235, 0.525, 0.785, 0.975], [0.025, 0.220, 0.500, 0.765, 0.960], [0.030, 0.210, 0.465, 0.715, 0.900]]),
    "cool-night": ([[1.02, 0.00, -0.02], [-0.03, 1.05, -0.02], [-0.04, -0.06, 1.10]],
                   [[0.015, 0.195, 0.465, 0.750, 0.960], [0.025, 0.225, 0.500, 0.765, 0.960], [0.050, 0.265, 0.535, 0.780, 0.955]]),
    "faded-print": ([[0.88, 0.09, 0.03], [0.06, 0.88, 0.06], [0.04, 0.12, 0.84]],
                    [[0.100, 0.310, 0.545, 0.765, 0.930], [0.080, 0.285, 0.515, 0.735, 0.905], [0.095, 0.280, 0.480, 0.670, 0.820]]),
    "vivid-slide": ([[1.25, -0.20, -0.05], [-0.09, 1.22, -0.13], [-0.04, -0.20, 1.24]],
                    [[0.005, 0.185, 0.505, 0.805, 0.985], [0.005, 0.180, 0.500, 0.800, 0.985], [0.010, 0.185, 0.495, 0.785, 0.965]]),
    "black-and-white": ([[0.32, 0.56, 0.12]] * 3, [[0.020, 0.200, 0.490, 0.780, 0.970]] * 3),
}
GRAIN = 0.055        # strongest grain at a setting of 1, as a share of full brightness
SHARED = 0.7         # share of the grain that is the same in all three colour layers
GLOW_FROM = 0.55     # light above which a place glows
GLOW = np.float32([0.03, 0.22, 1.0])        # blue, green and red of the glow
WEAVE = 0.0016       # movement of the picture in the gate at a setting of 1, as a share of its height
WORKERS = min(4, os.cpu_count() or 1)       # frames made at once

_codes = np.arange(256) / 255
LIGHT = np.where(_codes <= 0.04045, _codes / 12.92, ((_codes + 0.055) / 1.055) ** 2.4).astype(np.float32)
_fine = np.arange(65536) / 65535
CODES = np.where(_fine <= 0.0031308, _fine * 12.92, 1.055 * _fine ** (1 / 2.4) - 0.055).astype(np.float32)


class Unsuitable(Exception):
    """The video cannot be given a film look."""


def curve(points):
    """A smooth curve through five points that never turns back (monotone cubic)."""
    x, y = np.float64(AT), np.float64(points)
    slope = np.diff(y) / np.diff(x)
    tangent = np.concatenate([[slope[0]], 2 * slope[1:] * slope[:-1] / (slope[1:] + slope[:-1]), [slope[-1]]])
    at = np.linspace(0, 1, 65536)
    i = np.minimum((at * 4).astype(int), 3)
    t = at * 4 - i
    return ((1 + 2 * t) * (1 - t) ** 2 * y[i] + t * (1 - t) ** 2 * tangent[i] / 4
            + t * t * (3 - 2 * t) * y[i + 1] + t * t * (t - 1) * tangent[i + 1] / 4).astype(np.float32)


def grain_at(brightness):
    """How strong grain is at a brightness from 0 to 1: most in the darker middle, none in black or white."""
    shape = np.sqrt(np.maximum(brightness, 0)) * np.maximum(1 - brightness, 0)
    return shape / (np.sqrt(1 / 3) * 2 / 3)


STEADY = grain_at(np.linspace(0, 1, 65536)).astype(np.float32)


def index(values):
    return np.rint(np.clip(values, 0, 1) * 65535).astype(np.uint16)


class Film:
    def __init__(self, size, fps, settings):
        self.width, self.height = size
        self.unit = min(size) / 1080                            # one pixel of a 1080p picture
        self.fps, self.settings = fps, settings
        matrix, points = STOCKS[settings["stock"]]
        strength = settings["strength"]
        mix = strength * np.float64(matrix) + (1 - strength) * np.eye(3)
        self.matrix = mix[::-1, ::-1].astype(np.float32)        # pictures are blue, green, red
        # From light straight to the finished code value, one table per channel.
        self.tables = [strength * curve(p)[np.rint(CODES * 65535).astype(int)] + (1 - strength) * CODES for p in points[::-1]]
        still = np.random.default_rng([settings["seed"], 1])
        self.phases = still.uniform(0, 2 * np.pi, (2, 3))

    def glow(self, light):
        """Bright light passes through the film, bounces off its back and comes out red around the bright place."""
        height, width = light.shape[:2]
        small = cv2.resize(light, (max(8, width // 4), max(8, height // 4)), interpolation=cv2.INTER_AREA)
        bright = np.clip((small @ np.float32([0.0722, 0.7152, 0.2126]) - GLOW_FROM) / (1 - GLOW_FROM), 0, 1)
        spread = cv2.GaussianBlur(bright, (0, 0), max(0.6, 5 * self.unit)) * 0.65
        spread += cv2.GaussianBlur(bright, (0, 0), max(1.2, 16 * self.unit)) * 0.35
        spread = np.maximum(spread - bright, 0)                 # around the bright place, not on it
        halo = cv2.resize(spread, (width, height), interpolation=cv2.INTER_LINEAR)[..., None]
        return light + (0.55 * self.settings["glow"]) * halo * GLOW

    def grain(self, picture, random):
        size = max(0.35, 0.75 * self.settings["grain_size"] * self.unit)
        height, width = picture.shape[:2]
        noise = random.standard_normal((height, width, 4), np.float32)
        if size > 0.4:
            noise = cv2.GaussianBlur(noise, (0, 0), size)
            noise /= noise.std()
        if self.settings["stock"] == "black-and-white":
            layers = noise[..., 3:]
        else:
            layers = np.sqrt(SHARED) * noise[..., 3:] + np.sqrt(1 - SHARED) * noise[..., :3]
        grey = picture @ np.float32([0.0722, 0.7152, 0.2126])
        amount = STEADY[index(grey)] * (GRAIN * self.settings["grain"])
        return picture + amount[..., None] * layers

    def weave(self, picture, number):
        """The picture wanders a little in the projector. A slight enlargement keeps the edges out of sight."""
        most = WEAVE * self.height * self.settings["gate_movement"]
        time = number / self.fps
        waves = np.sin(2 * np.pi * time * np.array([0.7, 1.9, 4.3]) + self.phases) @ np.array([0.55, 0.3, 0.15])
        x, y = waves * most * np.array([0.6, 1])
        room = 1 + 2 * (most + 1) / min(self.width, self.height)
        move = np.float32([[room, 0, (1 - room) * self.width / 2 + x], [0, room, (1 - room) * self.height / 2 + y]])
        return cv2.warpAffine(picture, move, (self.width, self.height), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    def dust(self, picture, random):
        """Specks and short hairs that each stay for one frame."""
        for _ in range(random.poisson(1.6 * self.settings["dust"])):
            mark = np.zeros(picture.shape[:2], np.float32)
            x, y = random.uniform(0, self.width), random.uniform(0, self.height)
            if random.random() < 0.25:
                turn = np.cumsum(random.normal(0, 0.35, 12)) + random.uniform(0, 2 * np.pi)
                path = np.cumsum(np.column_stack([np.cos(turn), np.sin(turn)]), 0) * random.uniform(3, 7) * self.unit + (x, y)
                cv2.polylines(mark, [np.int32(np.rint(path * 16))], False, 1, max(1, round(1.5 * self.unit)), cv2.LINE_AA, 4)
            else:
                axes = random.uniform(1.2, 4.5, 2) * self.unit
                cv2.ellipse(mark, ((x, y), (float(2 * axes[0]), float(2 * axes[1])), random.uniform(0, 180)), 1, -1, cv2.LINE_AA)
            mark = cv2.GaussianBlur(mark, (0, 0), max(0.5, 0.7 * self.unit))[..., None] * random.uniform(0.5, 0.9)
            picture = picture * (1 - mark) + (0.93 if random.random() < 0.7 else 0.04) * mark
        return picture

    def develop(self, picture, number):
        """One finished frame. `number` counts from 0, so any frame can be made alone."""
        random = np.random.default_rng([self.settings["seed"], 2, number])
        light = LIGHT[picture]
        if self.settings["glow"]:
            light = self.glow(light)
        light = index(cv2.transform(light, self.matrix))
        look = cv2.merge([table[light[..., i]] for i, table in enumerate(self.tables)])
        if self.settings["grain"]:
            look = self.grain(look, random)
        if self.settings["gate_movement"]:
            look = self.weave(look, number)
        if self.settings["dust"]:
            look = self.dust(look, random)
        return np.rint(np.clip(look, 0, 1) * 255).astype(np.uint8)


def check_range(path):
    about = subprocess.run([ffmpeg(), "-hide_banner", "-i", path], capture_output=True, text=True, encoding="utf-8",
                           errors="replace").stderr
    line = next((row for row in about.splitlines()
                 if re.match(r"\s*Stream #0:\d+(?:\[\w+\])?(?:\([^)]*\))?: Video:", row)
                 and "(attached pic)" not in row), "")
    if "smpte2084" in line or "arib-std-b67" in line:
        raise Unsuitable("this is an HDR video, and the film looks are made for standard video")


def shoot(path, settings, out_dir):
    clip = Clip(path)
    check_range(path)
    film = Film(clip.size, clip.fps, settings)
    count = 0

    def frames():
        nonlocal count
        waiting = deque()
        with ThreadPoolExecutor(WORKERS) as pool, closing(iter(clip)) as pictures:
            for number, picture in enumerate(pictures):
                waiting.append(pool.submit(film.develop, picture, number))
                count = number + 1
                if len(waiting) > WORKERS:
                    yield waiting.popleft().result()
            while waiting:
                yield waiting.popleft().result()

    with tempfile.TemporaryDirectory(dir=out_dir) as work:
        video = encode(clip, path, frames(), 0, work, out_dir)
    video["props"]["duration"] = round(count / clip.fps, 3)
    return video
