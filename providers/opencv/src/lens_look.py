"""Give a video the optics of a kind of lens: bent lines, coloured edges, soft corners, darker corners and flares.

Everything is worked out from the place in the picture and the light in this one frame, with nothing random and nothing
measured over time, so every shot of a film gets the same lens and nothing flickers on a steady light.
"""

import os
import re
import tempfile
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import cv2
import numpy as np

from surface import Clip, encode

# Shares at strength 1. The corner of the picture is 1 away from its middle.
# bend: how much further out the corner of the source is drawn from, across and down (above 0 bulges outward)
# fringe: how much more red and blue bend than green        soft: blur at the corner, as a share of the half diagonal
# dark: light lost at the corner                            streak, glow: strength of the two kinds of flare
LENSES = {
    "anamorphic": {"bend": (.09, .03), "fringe": (.0015, -.0025), "soft": .0022, "dark": .35, "streak": .8, "glow": .1,
                   "color": "4d8dff"},
    "vintage": {"bend": (.03, .03), "fringe": (.0025, -.0025), "soft": .0045, "dark": .5, "streak": 0, "glow": .5,
                "color": "ffb070"},
    "wide": {"bend": (.16, .16), "fringe": (.003, -.003), "soft": .0025, "dark": .55, "streak": 0, "glow": .1,
             "color": "ffffff"},
    "modern": {"bend": (.01, .01), "fringe": (.0004, -.0004), "soft": .0006, "dark": .18, "streak": 0, "glow": .08,
               "color": "ffffff"},
}
FLARE_WIDTH = 480            # flares have no detail, so they are worked out this wide
BRIGHT = .8, .97             # light from which a place begins to flare, and flares fully
LARGE = .12, .35             # share of its surroundings that a light fills: a lamp flares, a bright sky does not
WORKERS = min(4, os.cpu_count() or 1)
STREAK = .16                 # width of the picture over which a streak fades to a third

_levels = np.arange(256) / 255
LIGHT = np.where(_levels <= .04045, _levels / 12.92, ((_levels + .055) / 1.055) ** 2.4).astype(np.float32)
_fine = np.arange(65536) / 65535
CODES = np.rint(255 * np.where(_fine <= .0031308, _fine * 12.92, 1.055 * _fine ** (1 / 2.4) - .055)).astype(np.uint8)


def ease(value, low, high):
    share = np.clip((value - low) / (high - low), 0, 1)
    return share * share * (3 - 2 * share)


class BadColor(ValueError):
    pass


def light_of(color):
    """Six hex digits as blue, green and red light, scaled so that the strongest is 1."""
    given, color = color, color.strip().removeprefix("#")
    if not re.fullmatch("[0-9a-fA-F]{6}", color):
        raise BadColor(f"{given!r} is not a color")
    value = LIGHT[[int(color[i:i + 2], 16) for i in (4, 2, 0)]]
    return value / max(value.max(), 1e-6)


class Lens:
    """One lens for one size of picture. `pixel` is the width of a pixel over its height."""

    def __init__(self, size, pixel=1.0, lens="anamorphic", strength=1.0, bend=1.0, flares=1.0, flare_color=""):
        look = LENSES[lens]
        width, height = self.size = size
        middle = (width - 1) / 2, (height - 1) / 2
        self.far = max(1.0, float(np.hypot(middle[0] * pixel, middle[1])))
        y, x = np.mgrid[:height, :width].astype(np.float32)
        x, y = x - middle[0], y - middle[1]
        out = ((x * pixel) ** 2 + y ** 2) / self.far ** 2       # 0 in the middle, 1 in the corners

        # Blue, green and red are each drawn once, straight from the source, so nothing is softened twice.
        across, down = (share * strength * bend for share in look["bend"])
        fringe = [look["fringe"][1] * strength, 0.0, look["fringe"][0] * strength]
        reach = max(fringe)
        self.maps = None
        if across or down or any(fringe):
            self.maps = [(middle[0] + x * (1 + (across + more) * out) / (1 + across + reach),
                          middle[1] + y * (1 + (down + more) * out) / (1 + down + reach)) for more in fringe]

        blur = look["soft"] * strength * self.far               # pixels of blur in the corners
        self.levels = []
        if blur > .2:
            # Two blurred copies and the sharp one are mixed so that the blur grows evenly outwards.
            wanted = blur * out
            half = np.clip(wanted / (blur / 2), 0, 1)
            self.levels = [(blur / 2, (half ** 2)[..., None]),
                           (blur, (np.clip(wanted / (blur / 2) - 1, 0, 1))[..., None])]
        self.pixel = pixel

        self.shade = (1 - min(.95, look["dark"] * strength) * out ** 1.5)[..., None] if strength else None

        color = light_of(flare_color or look["color"])
        self.streak = look["streak"] * strength * flares * color
        self.glow = look["glow"] * strength * flares * color
        self.flares = bool(self.streak.any() or self.glow.any())
        self.small = max(1, min(FLARE_WIDTH, width)), max(1, round(height * min(1, FLARE_WIDTH / width)))
        self.plain = strength == 0

    def lights(self, light):
        """How strongly each place of a small copy of the frame flares."""
        found = ease(light @ np.float32([.0722, .7152, .2126]), *BRIGHT).astype(np.float32)
        found = cv2.resize(found, self.small, interpolation=cv2.INTER_AREA)
        around = max(1, round(self.small[0] * .08)) | 1
        filled = cv2.boxFilter(found, -1, (around, around), borderType=cv2.BORDER_REPLICATE)
        return found * (1 - ease(filled, *LARGE)).astype(np.float32)

    def flare(self, light):
        """The light that the lamps in the frame spread over it."""
        lamps = self.lights(light)
        if not lamps.any():
            return None
        width = self.small[0]
        added = np.zeros((*lamps.shape, 3), np.float32)
        if self.streak.any():
            reach = max(1, round(width * STREAK * 6))
            line = np.exp(-np.abs(np.arange(-reach, reach + 1)) / (width * STREAK)).astype(np.float32)
            line /= width * .02
            spread = cv2.sepFilter2D(lamps, -1, line, cv2.getGaussianKernel(3, .6, cv2.CV_32F),
                                     borderType=cv2.BORDER_CONSTANT)
            added += ((1 - np.exp(-spread)) ** 1.5)[..., None] * self.streak      # the power thins the edges
        if self.glow.any():
            spread = cv2.GaussianBlur(lamps, (0, 0), max(.5, width * .02), sigmaY=max(.5, width * .02 * self.pixel),
                                      borderType=cv2.BORDER_CONSTANT)
            wide = cv2.GaussianBlur(lamps, (0, 0), max(.5, width * .07), sigmaY=max(.5, width * .07 * self.pixel),
                                    borderType=cv2.BORDER_CONSTANT)
            added += (1 - np.exp(-4 * spread - 6 * wide))[..., None] * self.glow
        return cv2.resize(added, self.size, interpolation=cv2.INTER_LINEAR)

    def through(self, picture):
        """One frame seen through the lens."""
        if self.plain:
            return picture
        if self.maps:
            picture = cv2.merge([cv2.remap(layer, *places, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
                                 for layer, places in zip(cv2.split(picture), self.maps)])
        light = LIGHT[picture]
        flare = self.flare(light) if self.flares else None
        sharp = light
        for blur, share in self.levels:
            soft = cv2.GaussianBlur(sharp, (0, 0), blur / self.pixel, sigmaY=blur, borderType=cv2.BORDER_REPLICATE)
            light = light + share * (soft - light)
        light = light * self.shade
        if flare is not None:
            light = 1 - (1 - light) * (1 - np.minimum(flare, 1))
        return CODES[np.rint(np.clip(light, 0, 1) * 65535).astype(np.uint16)]


def apply(path, settings, out_dir):
    clip = Clip(path)
    across, down = (float(part) for part in clip.sar.split("/"))
    lens = Lens(clip.size, across / down, **settings)
    count = 0

    def seen():
        nonlocal count
        with closing(iter(clip)) as frames, ThreadPoolExecutor(WORKERS) as pool:
            waiting = deque()                                   # a few frames at a time, given back in order
            for picture in frames:
                waiting.append(pool.submit(lens.through, picture))
                if len(waiting) > WORKERS:
                    count += 1
                    yield waiting.popleft().result()
            for ready in waiting:
                count += 1
                yield ready.result()

    with tempfile.TemporaryDirectory(dir=out_dir) as work:
        video = encode(clip, path, seen(), 0, work, out_dir)
    video["props"]["duration"] = round(count / clip.fps, 3)
    return video
