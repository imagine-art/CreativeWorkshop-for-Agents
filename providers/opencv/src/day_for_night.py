"""Turn a shot filmed or generated in daylight into night.

The light of the picture is taken down as light, not as pixel values, and ground and sky get a level of their own. What
little light is left is seen the way eyes see at night: less colour, and blue things brighter than red ones. Lamps then
add light to that: the daylight picture shows what every surface looks like when it is lit, so the surface around a lamp
comes back in its own colours.
"""
import os
import re
import tempfile
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, nullcontext

import cv2
import numpy as np

import night_scene as scene
from surface import Clip, encode

LONGEST = 60             # seconds
# Light left, where 1 is white. ground, sky: the level the middle of each is brought to.
# moon: how far colours turn to moonlight, whose colour (blue, green, red) is tint. top, low: colour of the sky at the
# top of the picture and at the horizon.   fade: light of the top of the sky compared with the horizon.
TIMES = {
    "dusk": {"ground": .050, "sky": .085, "moon": .6, "tint": (1.8, 1.02, .62), "top": (2.3, .9, .5), "low": (1.25, .9, 1.2), "fade": .35},
    "moonlight": {"ground": .024, "sky": .016, "moon": .8, "tint": (2.0, 1.06, .52), "top": (2.6, .9, .42), "low": (2.2, .98, .55), "fade": .45},
    "deep-night": {"ground": .010, "sky": .0055, "moon": .9, "tint": (2.0, 1.06, .52), "top": (2.6, .9, .42), "low": (2.2, .98, .55), "fade": .5},
}
CONTRAST = .85           # sun and shade are this much closer together at night (an exponent)
ROD = np.float32([.38, .55, .07])       # what eyes see in the dark, in blue, green and red light
SIGHT = np.float32([.0722, .7152, .2126])
LAMP = "#FFB869"
TRACK = 640              # lamps are followed with this long side
GLOW = 4                 # lamp light has no detail, so it is worked out this many times smaller
WORKERS = min(4, os.cpu_count() or 1)

_levels = np.arange(256) / 255
LIGHT = np.where(_levels <= .04045, _levels / 12.92, ((_levels + .055) / 1.055) ** 2.4).astype(np.float32)
_light = (np.arange(4096) / 4095) ** 2          # by the square root of light, which keeps the dark steps fine
SHOWN = (255 * np.where(_light <= .0031308, _light * 12.92, 1.055 * _light ** (1 / 2.4) - .055)).astype(np.float32)


class Unsuitable(Exception):
    pass


def read_box(text):
    """None for a sky that is looked for everywhere, False for no sky, or left, top, right, bottom as shares."""
    text = str(text).strip().lower()
    if text in ("auto", "none"):
        return None if text == "auto" else False
    try:
        box = [float(part) for part in re.split(r"[,\s]+", text)]
    except ValueError:
        box = []
    if len(box) != 4 or not (0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1):
        raise ValueError("sky must be auto, none, or the left, top, right and bottom of a box as shares of the picture, "
                         "such as 0,0,1,0.5")
    return box


def read_lamps(text):
    """Lamps as (x, y, width, height, colour as light in blue, green and red), places and sizes as shares."""
    lamps = []
    for item in str(text).split():
        found = re.fullmatch(r"([\d.]+),([\d.]+)(?:,([\d.]+)(?:x([\d.]+))?)?(?:,(#[0-9a-fA-F]{6}))?", item)
        try:
            x, y, wide, high = float(found[1]), float(found[2]), float(found[3] or .03), float(found[4] or 0)   # 0 high: round
        except (TypeError, ValueError):
            raise ValueError(f"{item} is not a lamp: write x,y or x,y,size or x,y,widthxheight, and a color such as "
                             f"#FFB869 after another comma") from None
        if not (0 <= x <= 1 and 0 <= y <= 1 and .002 <= wide <= .5 and (high == 0 or .002 <= high <= .5)):
            raise ValueError(f"{item} is outside the picture or has a size outside 0.002 to 0.5: use shares of the picture")
        colour = LIGHT[[int((found[5] or LAMP)[i:i + 2], 16) for i in (5, 3, 1)]]
        if colour.max() < .05:
            raise ValueError(f"{item} has a color too dark for a lamp")
        lamps.append((x, y, wide, high, colour / colour.max()))
    if len(lamps) > 20:
        raise ValueError("at most 20 lamps can be lit")
    return lamps


class Lamp:
    """One light: its shape at every frame, and the light it throws."""

    def __init__(self, size, place, path):
        x, y, wide, high, self.colour = place
        self.half = np.float32([wide * size[0], high * size[1] if high else wide * size[0]]) / 2
        self.round = self.half.min() * (.12 if high else 1)
        self.path = path

    def away(self, xs, ys, i):
        """Pixels from the edge of the lamp, below 0 inside it."""
        x, y, scale = self.path[i]
        across = np.abs(xs - x)[None, :] - (self.half[0] - self.round) * scale
        down = np.abs(ys - y)[:, None] - (self.half[1] - self.round) * scale
        return np.hypot(np.maximum(across, 0), np.maximum(down, 0)) + np.minimum(np.maximum(across, down), 0) - self.round * scale

    def reach(self, i):
        return max(4.0, 3.5 * float(np.sqrt(self.half.prod())) * self.path[i][2])


class Night:
    def __init__(self, size, ground, sky, horizon, strength, time, lamps=()):
        self.look, self.strength, self.lamps, self.size = TIMES[time], strength, lamps, size
        level = np.maximum(LIGHT, 1e-4)
        # Gains by how bright a pixel is, so one lookup gives the whole curve. Nothing ever gets brighter.
        aim = min(self.look["ground"], ground)
        self.ground = (np.minimum(aim * (level / max(ground, 1e-4)) ** CONTRAST / level, 1) ** strength).astype(np.float32)
        self.sky = None
        if sky is not None:
            self.sky = np.float32(min(self.look["sky"] / max(sky, 1e-4), 1) ** strength)
            down = np.clip(np.arange(size[1], dtype=np.float32) / max(1, horizon * size[1]), 0, 1)[:, None]
            tint = np.float32(self.look["top"]) * (1 - down ** 1.5) + np.float32(self.look["low"]) * down ** 1.5
            tint /= (tint @ SIGHT)[:, None]
            fade = self.look["fade"] + (2 - 2 * self.look["fade"]) * down * .75
            self.sky_tint = (1 + strength * (tint * fade - 1))[:, None].astype(np.float32)
        tint, moon = np.float32(self.look["tint"]), self.look["moon"] * strength
        self.eyes = np.float32((1 - moon) * np.eye(3) + moon * np.outer(tint / (tint @ SIGHT), ROD))

    def through(self, i, picture, sky, front=None):
        """One frame at night. `sky` is the share of sky in every pixel, or None; `front` the picture without that sky."""
        if not self.strength:
            return picture
        light = LIGHT[picture if front is None else front]
        seen = cv2.transform(light, ROD[None])
        index = SHOWN[(cv2.sqrt(seen) * 4095).astype(np.uint16)].astype(np.uint8)
        night = cv2.transform(light, self.eyes) * self.ground[index][..., None]
        if self.sky is not None and sky is not None:
            share, whole = sky[..., None], light
            if front is not None:
                whole = LIGHT[picture]
                seen = cv2.transform(whole, ROD[None])
            # The sky gives up its own colour as gradually as it gets dark, so a little strength is a little change.
            above = (whole + self.strength * (seen[..., None] - whole)) * self.sky * self.sky_tint
            night += share * (above - night)
            if front is not None and self.strength < 1:     # so does the sky light that was taken out of the edges
                night += (1 - self.strength) * self.sky * (1 - share) * (whole - light)
        if self.lamps:
            self.shine(i, night, light, sky)
        shown = SHOWN[(cv2.sqrt(np.clip(night, 0, 1)) * 4095).astype(np.uint16)]
        # Less than one step of noise hides the bands that 8 bits leave in a dark sky. It is the same on every run.
        return (shown + np.random.default_rng(i).random(picture.shape[:2], np.float32)[..., None]).astype(np.uint8)

    def shine(self, i, night, light, sky):
        """Add what all lamps throw on the scene, then the lamps themselves."""
        width, height = self.size
        across, down = ((np.arange(0, side + GLOW, GLOW, np.float32) + (GLOW - 1) / 2) for side in (width, height))
        thrown = np.zeros((len(down), len(across), 3), np.float32)
        glow = np.zeros_like(thrown)
        for lamp in self.lamps:
            fall = (1 / (1 + (np.maximum(lamp.away(across, down, i), 0) / lamp.reach(i)) ** 2) ** 2)[..., None]
            thrown += fall * lamp.colour
            glow += fall ** 3 * lamp.colour
        thrown, glow = (cv2.resize(part, None, fx=GLOW, fy=GLOW, interpolation=cv2.INTER_LINEAR)[:height, :width]
                        for part in (thrown, glow))
        surface = light if sky is None else light * (1 - .97 * sky[..., None])      # walls light up, air does not
        night += surface * thrown * (1.1 * self.strength) + glow * (.08 * self.strength)
        for lamp in self.lamps:
            x, y, scale = lamp.path[i]
            right, low = lamp.half * scale + 3
            left, top = max(0, int(x - right)), max(0, int(y - low))
            right, low = min(width, int(x + right) + 2), min(height, int(y + low) + 2)
            if left >= right or top >= low:
                continue
            edge = max(1.0, .12 * float(lamp.half.min()) * scale)
            core = np.clip(.5 - lamp.away(np.arange(left, right), np.arange(top, low), i) / edge, 0, 1)[..., None]
            part = night[top:low, left:right]
            detail = np.clip(.7 + .6 * (light[top:low, left:right] @ SIGHT), 0, 1)[..., None]   # window bars stay visible
            part += (core * self.strength * (np.minimum(.12 + lamp.colour, 1) * detail - part)).astype(np.float32)


def survey(clip, lamps, work):
    """Read the shot once: pictures spread over it, and grey copies of all frames when lamps must be followed."""
    kept, every, before, count, length = [], 1, None, 0, LONGEST * clip.fps + 1
    grey = open(os.path.join(work, "grey"), "wb") if lamps else None
    with closing(iter(clip)) as frames, grey or nullcontext():
        for picture in frames:
            if count >= length:
                raise Unsuitable(f"the shot is longer than {LONGEST} seconds")
            now = scene.small(picture)
            if before is not None and not scene.same_shot(before, now):
                raise Unsuitable(f"there is a cut at {count / clip.fps:.2f} s")
            if count % every == 0:
                kept.append(now)
                if len(kept) == 24:
                    kept, every = kept[::2], every * 2
            if grey:
                shot = cv2.cvtColor(scene.small(picture, TRACK), cv2.COLOR_BGR2GRAY)
                grey.write(shot.tobytes())
            before, count = now, count + 1
    if grey:
        grey = np.memmap(os.path.join(work, "grey"), np.uint8, "r", shape=(count, *shot.shape))
    return kept, count, grey


def measure(kept, sky):
    """The middle light of the ground and of the sky over the shot, and how far down the sky reaches."""
    ground, above, ends = [], [], []
    for picture in kept:
        seen = LIGHT[picture] @ ROD
        part = sky.read(picture) if sky else None
        if part is None:
            ground.append(seen.ravel())
            continue
        ground.append(seen[part < .1])
        above.append(seen[part > .9])
        rows = np.flatnonzero((part > .5).mean(1) > .03)
        ends.append((rows[-1] + 1) / len(part) if len(rows) else 0)
    ground = np.concatenate(ground)
    above = np.concatenate(above) if above else np.empty(0)
    return (float(np.median(ground)) if len(ground) else TIMES["dusk"]["ground"],
            float(np.median(above)) if len(above) else None, float(np.median(ends)) if ends else 1)


def place(clip, lamps, grey, start):
    """The lamps with their way through the shot, from where they stand in frame `start`."""
    lit = []
    if lamps and start >= len(grey):
        raise Unsuitable(f"the lamps are placed at {start / clip.fps:.2f} s, but the shot is {len(grey) / clip.fps:.2f} s long")
    for number, lamp in enumerate(lamps, 1):
        size = np.float32(grey.shape[:0:-1])
        try:
            way = scene.follow(grey, start, np.float32(lamp[:2]) * size, max(.12 * size[1], 1.5 * lamp[2] * size[0]))
        except scene.Lost as exc:
            where = f"lamp {number} was lost at {exc.args[0] / clip.fps:.2f} s" if isinstance(exc.args[0], int) else str(exc)
            raise Unsuitable(where) from exc
        way[:, :2] *= np.float32(clip.size) / size
        lit.append(Lamp(clip.size, lamp, way))
    return lit


def apply(path, settings, out_dir):
    box, lamps = read_box(settings.get("sky", "auto")), read_lamps(settings.get("lights", ""))
    strength, at = settings.get("strength", 1), settings.get("lights_at", 0)
    clip = Clip(path)
    with tempfile.TemporaryDirectory(dir=out_dir) as work:
        kept, count, grey = survey(clip, lamps, work)
        sky = None if box is False else scene.Sky(kept, box)
        if sky and sky.colours is None:
            if box:
                raise Unsuitable("no sky was found in the box")
            sky = None
        ground, above, horizon = measure(kept, sky)
        if sky:
            sky.before = None
        try:
            lit = place(clip, lamps, grey, round(at * clip.fps))
        finally:
            if grey is not None:
                grey._mmap.close()                  # Windows cannot delete a file that is still open
        night = Night(clip.size, ground, above, horizon, strength, settings.get("time", "moonlight"), lit)

        def draw(i, picture, tiny, part):
            if part is None:
                return night.through(i, picture, None)
            return night.through(i, picture, *scene.sharpen(part, tiny, picture))

        def drawn():
            with closing(iter(clip)) as frames, ThreadPoolExecutor(WORKERS) as pool:
                waiting = deque()                   # a few frames at a time, given back in order
                for i, picture in enumerate(frames):
                    tiny = scene.small(picture)
                    waiting.append(pool.submit(draw, i, picture, tiny, sky.read(tiny) if sky else None))
                    if len(waiting) > WORKERS:
                        yield waiting.popleft().result()
                for ready in waiting:
                    yield ready.result()

        return encode(clip, path, drawn(), count, work, out_dir)
