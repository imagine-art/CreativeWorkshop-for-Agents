"""Place a cut-out person in a new scene so that they look as if they were filmed there.

Everything is mixed as light, with the see-through edge weighed by how much of it is person, so no dark or bright line
appears around them. What is measured (color, contrast, grain) is measured once for the whole clip, so nothing flickers.
The person is only placed, never redrawn.
"""
import os
import re
import subprocess
import tempfile
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from itertools import islice

import cv2
import numpy as np

import photos
from lens_look import CODES, LIGHT
from surface import EXACT, Clip, DecodeError, encode, ffmpeg

STILLS = ".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"
LONGEST_STILL = 1920       # a background photo is brought down to this, or to the size of the cut-out if that is larger
ALPHA = re.compile(r"\b(yuva\w+|rgba\w*|bgra\w*|argb|abgr|gbrap\w*|ya8|ya16\w*|pal8)\b")
SMALL = 256                # longest side of the copies in which color is measured
LUMA = np.float32([.0722, .7152, .2126])
DIM = .01                  # light added before taking logarithms, so that black does not rule the average
PULL = .6                  # share of the way to the background's brightness, tint and contrast at match_color 1
BRIGHTNESS = .5, 1.8       # the most that brightness, tint and contrast may change, which keeps skin looking like skin
TINT = .82, 1.22
CONTRAST = .8, 1.2
MOST_GRAIN = 12            # grey levels
# How the shadow lies: its height as a share of the person's, and how far it leans sideways per pixel of height.
# Below 0 it falls towards the viewer.
LIGHTS = {"above": (.1, 0), "left": (.14, .7), "right": (.14, -.7), "behind": (-.3, 0)}
FEET = .1                  # the part of the person, from the ground up, that darkens the floor where it touches
WORKERS = min(4, os.cpu_count() or 1)


class Unsuitable(Exception):
    def __init__(self, message, fix):
        super().__init__(message)
        self.fix = fix


class Cutout(Clip):
    """A video whose frames come with their transparency: blue, green, red, alpha."""

    def __init__(self, path):
        super().__init__(path)
        about = subprocess.run([ffmpeg(), "-hide_banner", "-i", path], capture_output=True, text=True,
                               encoding="utf-8", errors="replace").stderr
        video = next((line for line in about.splitlines() if "Video:" in line), "")
        codec = re.search(r"Video: (\w+)", video)
        hidden = re.search(r"alpha_mode\s*:\s*1", about, re.I)
        # The usual decoders for these two throw the transparency away.
        self.decoder = {"vp8": "libvpx", "vp9": "libvpx-vp9"}.get(codec and codec[1]) if hidden else None
        if not self.decoder and not ALPHA.search(video):
            raise opaque()

    def __iter__(self):
        width, height = self.size
        chosen = ["-c:v", self.decoder] if self.decoder else []
        args = [ffmpeg(), "-v", "error", "-xerror", *chosen, "-i", self.path, "-map", "0:v:0", "-r", f"{self.fps:.6f}",
                *EXACT, "-f", "rawvideo", "-pix_fmt", "bgra", "-"]
        with tempfile.TemporaryFile() as log, subprocess.Popen(args, stdout=subprocess.PIPE, stderr=log) as process:
            try:
                while raw := process.stdout.read(width * height * 4):
                    if len(raw) != width * height * 4:
                        raise DecodeError("the video ended in the middle of a frame")
                    yield np.frombuffer(raw, np.uint8).reshape(height, width, 4)
                failed = process.wait()
                log.seek(0)
                if failed or b"ended prematurely" in log.read():
                    raise DecodeError("the video is damaged or incomplete")
            finally:
                if process.poll() is None:
                    process.kill()


def opaque():
    return Unsuitable("this video has no transparent parts",
                      "cut the person out first with video.segment.remove-background or video.composite.green-screen")


class Still:
    """A photo that stays for as long as it is needed."""
    sar, bt709 = "1/1", True

    def __init__(self, path, longest):
        picture = photos.read(path)[0]
        height, width = picture.shape[:2]
        share = min(1, longest / max(width, height))
        size = [max(2, round(side * share) // 2 * 2) for side in (width, height)]
        self.picture = cv2.resize(picture, size, interpolation=cv2.INTER_AREA) if share < 1 else picture[:size[1], :size[0]]
        self.size = self.picture.shape[1], self.picture.shape[0]

    def __iter__(self):
        while True:
            yield self.picture


def aspect(clip):
    across, down = clip.sar.split("/")
    return int(across) / int(down)


def less(picture):
    share = min(1, SMALL / max(picture.shape[:2]))
    size = [max(1, round(side * share)) for side in picture.shape[1::-1]]
    return cv2.resize(picture, size, interpolation=cv2.INTER_AREA)


def noise(grey, inside=None):
    """Grain in grey levels, read where the picture is smoothest."""
    rough = np.abs(cv2.filter2D(grey.astype(np.float32), -1, np.float32([[1, -2, 1], [-2, 4, -2], [1, -2, 1]])))
    side, found = 16, []
    for y in range(0, grey.shape[0] - side + 1, side):
        for x in range(0, grey.shape[1] - side + 1, side):
            if inside is None or inside[y:y + side, x:x + side].all():
                found.append(np.median(rough[y:y + side, x:x + side]))
    return float(np.percentile(found, 25)) / (.6745 * 6) if found else 0.0


class Tally:
    """The usual light, contrast and grain of the places it was shown."""

    def __init__(self):
        self.light, self.spread, self.grain = [], [], []

    def add(self, colors, grain):
        light = np.log(LIGHT[colors] + DIM)
        self.light.append(light.mean(0))
        self.spread.append(np.log(LIGHT[colors] @ LUMA + DIM).std())
        self.grain.append(grain)

    def read(self):
        return np.exp(np.mean(self.light, 0)) - DIM, float(np.mean(self.spread)), float(np.median(self.grain))


def study(clip):
    """Number of frames, the box that holds everything visible, the lowest row that is stood on, and the look."""
    every, count, feet, tally = max(1, round(clip.fps / 2)), 0, 0, Tally()
    width, height = clip.size
    columns, rows, clear = np.zeros(width, bool), np.zeros(height, bool), False
    for picture in clip:
        alpha = picture[..., 3]
        columns |= cv2.reduce(alpha, 0, cv2.REDUCE_MAX).ravel() > 0
        rows |= cv2.reduce(alpha, 1, cv2.REDUCE_MAX).ravel() > 0
        clear = clear or bool((alpha < 250).any())
        solid = np.flatnonzero((alpha > 127).sum(1) >= max(2, width // 500))
        feet = max(feet, int(solid[-1]) + 1) if solid.size else feet
        if count % every == 0 and solid.size:
            small = less(picture)
            colors = small[small[..., 3] > 250][:, :3]
            if len(colors) > 20:
                tally.add(colors, noise(cv2.cvtColor(picture, cv2.COLOR_BGRA2GRAY), alpha > 250))
        count += 1
    if not clear:
        raise opaque()
    if not feet or not tally.light:
        raise Unsuitable("nothing in this video is solid enough to place", "check the cut-out, or make it again")
    x, y = np.flatnonzero(columns), np.flatnonzero(rows)
    return count, (int(x[0]), int(y[0]), int(x[-1]) + 1, int(y[-1]) + 1), feet, tally.read()


class Match:
    """Turns the subject's colors into the light that the scene would show them in."""

    def __init__(self, subject, scene, amount):
        (own, own_spread, _), (there, there_spread, _) = subject, scene
        own, there = np.maximum(own, 1e-3), np.maximum(there, 1e-3)
        self.middle = float(own @ LUMA)

        def towards(ratio, limits):
            return np.clip(ratio ** PULL, *limits) ** amount

        tint = (there / (there @ LUMA)) / (own / self.middle)
        self.gain = np.float32(towards(there @ LUMA / self.middle, BRIGHTNESS) * towards(tint, TINT))
        self.curve = float(towards(max(there_spread, .05) / max(own_spread, .05), CONTRAST))

    def __call__(self, colors):
        light = LIGHT[colors]
        if self.curve != 1:
            # Contrast follows the brightness of a pixel, so its hue stays.
            level = np.maximum(light @ LUMA, 1e-4) / self.middle
            light = np.minimum(1, light * (level ** (self.curve - 1))[..., None])
        more = np.maximum(self.gain - 1, 0)       # more light bends towards white instead of burning out
        return light * self.gain / (1 + more * light)


def soften(picture, sigma, tall=1.0):
    """Blur of any width at about the same cost, by blurring a small copy."""
    step = max(1, int(min(sigma, sigma * tall) / 2.5))
    height, width = picture.shape[:2]
    small = picture if step == 1 else cv2.resize(picture, (max(1, width // step), max(1, height // step)),
                                                 interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), max(.3, sigma / step), sigmaY=max(.3, sigma * tall / step),
                             borderType=cv2.BORDER_REPLICATE)
    return small if step == 1 else cv2.resize(small, (width, height), interpolation=cv2.INTER_LINEAR)


class Place:
    """Where the cut-out goes in the picture, and the part of the picture that changes."""

    def __init__(self, clip, scene, box, feet, settings):
        wide, high = scene.size
        self.tall = max(1, round(high * settings["scale"]))
        self.broad = max(1, round(self.tall * clip.size[0] * aspect(clip) / clip.size[1] / aspect(scene)))
        self.across, self.down = self.broad / clip.size[0], self.tall / clip.size[1]
        if min(self.broad, self.tall) < 8:
            raise Unsuitable("the subject would be too small to see", "raise 'scale'")
        ground = settings["ground"]
        self.left = round(wide * settings["position"] - self.broad / 2)
        self.top = round(high * ground - feet * self.down) if ground else high - self.tall
        self.ground = self.top + feet * self.down
        self.person = max(1.0, (feet - box[1]) * self.down)
        # Someone cut off by the edge of their own picture has no feet to cast a shadow from.
        self.stands = bool(ground) or feet < clip.size[1] - 1
        self.box = (self.left + int(box[0] * self.across) - 2, self.top + int(box[1] * self.down) - 2,
                    self.left + int(np.ceil(box[2] * self.across)) + 2, self.top + int(np.ceil(box[3] * self.down)) + 2)
        flat, lean = LIGHTS[settings["light_from"]]
        reach = .15 * self.person
        x1, y1, x2, y2 = self.box
        self.area = self.inside(min(x1, x1 + lean * self.person) - reach, y1,
                                max(x2, x2 + lean * self.person) + reach, max(y2, self.ground - min(0, flat) * self.person) + reach,
                                scene.size)
        x1, y1, x2, y2 = self.area
        if x1 >= x2 or y1 >= y2 or self.box[1] >= high:
            raise Unsuitable("the subject would be outside the picture", "change 'position', 'ground' or 'scale'")

    @staticmethod
    def inside(x1, y1, x2, y2, size):
        return max(0, int(x1)), max(0, int(y1)), min(size[0], int(np.ceil(x2))), min(size[1], int(np.ceil(y2)))

    def around(self, size):
        """The surroundings that the subject is matched with."""
        x1, y1, x2, y2 = self.box
        more = .3 * (x2 - x1)
        return self.inside(x1 - more, y1 - more, x2 + more, y2 + more, size)

    def layer(self, picture, match):
        """The changing part as light from the subject alone, and how much of each pixel the subject covers."""
        cover = picture[..., 3].astype(np.float32) / 255
        light = np.dstack([match(picture[..., :3]) * cover[..., None], cover]).astype(np.float32)
        if (self.broad, self.tall) != (picture.shape[1], picture.shape[0]):
            shrinks = self.tall < picture.shape[0]
            light = cv2.resize(light, (self.broad, self.tall), interpolation=cv2.INTER_AREA if shrinks else cv2.INTER_LINEAR)
        x1, y1, x2, y2 = self.area
        whole = np.zeros((y2 - y1, x2 - x1, 4), np.float32)
        a, b = max(x1, self.left), max(y1, self.top)
        c, d = min(x2, self.left + self.broad), min(y2, self.top + self.tall)
        if a < c and b < d:
            whole[b - y1:d - y1, a - x1:c - x1] = light[b - self.top:d - self.top, a - self.left:c - self.left]
        return whole[..., :3], whole[..., 3:]


class Blend:
    def __init__(self, place, match, grain, settings):
        self.place, self.match, self.grain = place, match, grain
        self.wrap = settings["light_wrap"]
        self.shadow = settings["shadow"] if place.stands else 0
        self.softness = settings["shadow_softness"]
        self.flat, self.lean = LIGHTS[settings["light_from"]]

    def shade(self, cover):
        """The subject's outline laid flat on the floor, and a darker, sharper patch where the feet touch it."""
        height, width = cover.shape[:2]
        person, floor = self.place.person, self.place.ground - self.place.area[1]
        rise = np.clip((floor - np.arange(height, dtype=np.float32)) / person, 0, 1)
        faded = cover[..., 0] * np.exp(-2.5 * rise)[:, None]
        nearer = .012 * person if self.flat > 0 else 0      # feet have depth, so some shadow lies in front of them
        lie = np.float32([[1, -self.lean, self.lean * floor], [0, self.flat, floor * (1 - self.flat) + nearer]])
        laid = cv2.warpAffine(faded, lie, (width, height), flags=cv2.INTER_LINEAR)
        cast = soften(laid, max(.6, (.006 + .05 * self.softness) * person), .4)
        touching = cover[..., 0] * np.clip(1 - rise / FEET, 0, 1)[:, None]
        under = np.float32([[1, 0, 0], [0, .3, floor * .7 + .006 * person]])
        touch = soften(cv2.warpAffine(touching, under, (width, height), flags=cv2.INTER_LINEAR), max(.6, .012 * person), .4)
        return (1 - (1 - cast) * (1 - np.minimum(1, 1.5 * touch)))[..., None]

    def draw(self, job):
        number, picture, scene = job
        x1, y1, x2, y2 = self.place.area
        front, cover = self.place.layer(picture, self.match)
        behind = LIGHT[scene[y1:y2, x1:x2]]
        lit = behind * (1 - self.shadow * self.shade(cover)) if self.shadow else behind
        if self.wrap:
            reach = max(.8, .012 * self.place.person)
            edge = np.clip(2 - 2 * soften(cover, reach).reshape(cover.shape), 0, 1) * self.wrap
            front = front + edge * (soften(behind, 2 * reach) * cover - front)
        light = front + lit * (1 - cover)
        mixed = CODES[np.rint(np.clip(light, 0, 1) * 65535).astype(np.uint16)]
        if self.grain:
            grain = np.random.default_rng(number).standard_normal(cover.shape, np.float32) * self.grain
            mixed = np.rint(np.clip(mixed + grain * cover, 0, 255)).astype(np.uint8)
        whole = scene.copy()
        whole[y1:y2, x1:x2] = mixed
        return whole


def repeat(scene):
    while True:
        yield from scene


def held(frames):
    """A background that ends a frame early keeps its last picture."""
    last = None
    for last in frames:
        yield last
    while last is not None:
        yield last


def in_order(pool, work, jobs):
    waiting = deque()
    for job in jobs:
        waiting.append(pool.submit(work, job))
        if len(waiting) > WORKERS:
            yield waiting.popleft().result()
    while waiting:
        yield waiting.popleft().result()


def blend(path, background, settings, out_dir):
    clip = Cutout(path)
    settings = {"position": .5, "scale": 1, "ground": 0, "match_color": .7, "light_wrap": .3, "shadow": .5,
                "shadow_softness": .4, "light_from": "above", "match_grain": 1, "loop": False, **settings}
    still = background.lower().endswith(STILLS)
    scene = Still(background, max(LONGEST_STILL, *clip.size)) if still else Clip(background)
    scene.fps = clip.fps                  # every frame of the performance stays, so the background follows its rate
    count, box, feet, own = study(clip)
    place = Place(clip, scene, box, feet, settings)

    x1, y1, x2, y2 = place.around(scene.size)
    tally, length, every = Tally(), 0, max(1, round(clip.fps / 2))
    with closing(iter(scene)) as frames:
        for picture in islice(frames, 1 if still else count):
            if length % every == 0:
                near = picture[y1:y2, x1:x2]
                tally.add(less(near).reshape(-1, 3), noise(cv2.cvtColor(near, cv2.COLOR_BGR2GRAY)))
            length += 1
    if not still and length < count - 1 and not settings["loop"]:
        raise Unsuitable(f"the background lasts {length / clip.fps:.2f} seconds and the subject {count / clip.fps:.2f}",
                         "use a longer background, trim the subject, or turn 'loop' on")
    there = tally.read()
    # Shrinking a picture averages its grain away.
    grain = np.sqrt(max(0, there[2] ** 2 - (own[2] * min(1, place.down)) ** 2)) * settings["match_grain"]
    grain = min(MOST_GRAIN, grain) if grain >= .4 else 0
    work = Blend(place, Match(own, there, settings["match_color"]), grain, settings)
    with tempfile.TemporaryDirectory(dir=out_dir) as tmp, ThreadPoolExecutor(WORKERS) as pool, \
            closing(repeat(scene) if settings["loop"] else held(scene)) as behind:
        jobs = zip(range(count), clip, behind)
        return encode(scene, path, in_order(pool, work.draw, jobs), count, tmp, out_dir)
