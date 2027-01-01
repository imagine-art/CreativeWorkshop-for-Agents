"""The moving pictures. Each one is a function of the time from 0 to 1, and 1 looks exactly like 0."""
import math

import numpy as np
from PIL import Image, ImageDraw
from pyfastnoiselite.pyfastnoiselite import FastNoiseLite, NoiseType

import paint

TURN = 2 * math.pi
RIM = 2


def larger(field, size, rim=0):
    """Enlarge smoothly. `rim` is how many rows and columns around the field lie outside of the picture."""
    box = (rim, rim, field.shape[1] - rim, field.shape[0] - rim)
    return np.asarray(Image.fromarray(np.asarray(field, np.float32)).resize(size, Image.Resampling.BICUBIC, box=box))


def _over(ground, colour, cover):
    """Put a colour on the picture, as far as it covers it. Works in place."""
    ground += (np.asarray(colour, np.float32) - ground) * cover[..., None]


class Scene:
    blends = False                  # whether it consists of nothing but the colours of the palette

    def __init__(self, colours, size, settings):
        self.colours, self.size = colours, size
        self.labs = paint.to_lab(colours)
        if self.blends and len(self.labs) == 1:             # one colour alone would be a still picture
            light = self.labs[0, 0]
            self.labs = np.stack([self.labs[0], self.labs[0] + (0.16 if light < 0.6 else -0.16, 0, 0)])
        self.wide, self.high = size
        self.unit = min(size)
        self.seed = int(settings.get("seed", 1))
        self.dice = np.random.default_rng(self.seed)
        self.amount = float(settings.get("amount", 0.5))
        self.movement = float(settings.get("movement", 0.5))
        self.prepare()

    def prepare(self):
        pass

    def places(self, across):
        """A coarse grid over the picture and a little around it; the shorter side is 1 long."""
        columns = max(8, round(self.wide / self.unit * across))
        rows = max(8, round(self.high / self.unit * across))
        x, y = np.meshgrid((np.arange(-RIM, columns + RIM) + 0.5) / columns * self.wide / self.unit, (np.arange(-RIM, rows + RIM) + 0.5) / rows * self.high / self.unit)
        return x.astype(np.float32), y.astype(np.float32)

    def noise(self, number, x, y, time, way):
        """Slowly changing hills. `way` is how far they change in one loop. Two moments are blended so that the end meets the start."""
        source = FastNoiseLite(self.seed * 101 + number)
        source.noise_type = NoiseType.NoiseType_OpenSimplex2S
        source.frequency = 1.0

        def at(depth):
            return source.gen_from_coords(np.stack([x.ravel(), y.ravel(), np.full(x.size, depth, np.float32)]).astype(np.float32)).reshape(x.shape)
        share = time * time * (3 - 2 * time)
        if share in (0, 1):
            return at(0.0)
        return (at(time * way) * (1 - share) + at((time - 1) * way) * share) / math.hypot(share, 1 - share)


class Flow(Scene):
    """Large soft clouds of all colours that flow into each other."""
    blends = True

    def picture(self, time):
        x, y = self.places(40)
        zoom, way = 0.35 + 0.8 * self.amount, 0.4 + 2.2 * self.movement
        x, y = x * zoom, y * zoom
        bend = 0.35
        x, y = x + bend * self.noise(90, x, y, time, way), y + bend * self.noise(91, x, y, time, way)
        weights = np.stack([np.exp(3.8 * self.noise(n, x, y, time, way)) for n in range(len(self.labs))], -1)
        blend = weights @ self.labs / weights.sum(-1, keepdims=True)
        middle = tuple(max(8, n // 4) for n in self.size)
        rgb = paint.from_lab(np.stack([larger(blend[..., n], middle, RIM) for n in range(3)], -1))
        return np.stack([larger(rgb[..., n], self.size) for n in range(3)], -1)


class Waves(Scene):
    """Hills of water, one behind the other."""
    blends = True

    def prepare(self):
        last = len(self.labs) - 1
        count = max(last, 3 + round(5 * self.amount))
        at = np.linspace(0, last, count + 1)
        for n in range(last + 1):                           # each colour of the palette is there unchanged, others are mixed
            at[round(n * count / max(1, last))] = n
        self.tones = paint.from_lab(np.stack([np.interp(at, np.arange(last + 1), self.labs[:, n]) for n in range(3)], 1))
        self.hills = [[(self.dice.integers(1, 3) * (1 if n % 2 else -1), self.dice.uniform(0.5, 1.6), self.dice.uniform(0, TURN), 1.0),
                       (self.dice.integers(1, 3) * (-1 if n % 2 else 1), self.dice.uniform(1.8, 3.2), self.dice.uniform(0, TURN), 0.45)] for n in range(count)]
        x = np.arange(self.wide) / self.unit
        self.x, self.y = x, np.arange(self.high)[:, None]

    def picture(self, time):
        image = np.empty((self.high, self.wide, 3), np.float32)
        image[:] = self.tones[0]
        count, tall = len(self.hills), self.high * (0.02 + 0.07 * self.movement)
        for n, hill in enumerate(self.hills):
            line = self.high * (0.3 + 0.62 * n / count)
            for turns, bends, start, share in hill:
                line = line + tall * share * np.sin(TURN * (bends * self.x + turns * time) + start)
            top, full = (int(np.clip(at, 0, self.high)) for at in (math.floor(line.min()) - 1, math.ceil(line.max()) + 1))
            _over(image[top:full], self.tones[n + 1], np.clip(self.y[top:full] - line + 0.5, 0, 1).astype(np.float32))
            image[full:] = self.tones[n + 1]
        return image


class Lights(Scene):
    """Soft discs of light out of focus, that rise and glow."""

    def prepare(self):
        count = 10 + round(50 * self.amount)
        others = self.colours[1:] if len(self.colours) > 1 else np.minimum(1, self.colours + 0.35)
        dice = self.dice
        self.discs = [{"x": dice.uniform(0, self.wide), "y": dice.uniform(0, 1), "r": self.unit * dice.uniform(0.025, 0.11), "paint": others[n % len(others)], "rise": int(dice.integers(0, 2 + round(2 * self.movement))),
                       "sway": self.unit * dice.uniform(0.01, 0.07) * (0.3 + self.movement), "start": dice.uniform(0, TURN), "glow": int(dice.integers(1, 4)), "bright": dice.uniform(0.2, 0.62)} for n in range(count)]
        down = np.linspace(0, 1, self.high)[:, None, None]
        dark = paint.from_lab(self.labs[0] * (0.72, 0.9, 0.9))
        self.ground = np.broadcast_to(self.colours[0] * (1 - down) + dark * down, (self.high, self.wide, 3)).astype(np.float32)

    def picture(self, time):
        image = self.ground.copy()
        for disc in self.discs:
            r = disc["r"]
            path = self.high + 2.4 * r                      # it leaves the picture before it comes back below
            x = disc["x"] + disc["sway"] * math.sin(TURN * time + disc["start"])
            y = ((disc["y"] - disc["rise"] * time) % 1) * path - 1.2 * r
            left, top, right, bottom = (int(max(0, x - r * 1.2)), int(max(0, y - r * 1.2)), int(min(self.wide, x + r * 1.2 + 1)), int(min(self.high, y + r * 1.2 + 1)))
            if left >= right or top >= bottom:
                continue
            far = np.hypot(np.arange(left, right) + 0.5 - x, (np.arange(top, bottom) + 0.5 - y)[:, None]) / r
            edge = np.clip((1.12 - far) / 0.24, 0, 1)
            shine = disc["bright"] * (0.65 + 0.35 * math.sin(TURN * disc["glow"] * time + disc["start"])) * edge * edge * (3 - 2 * edge) * (0.65 + 0.35 * np.clip(far, 0, 1) ** 4)
            part = image[top:bottom, left:right]
            part += (1 - part) * (disc["paint"] * shine[..., None]).astype(np.float32)
        return image


class Network(Scene):
    """Points that wander, with lines between those that come close."""

    def prepare(self):
        ratio = self.wide * self.high / self.unit ** 2
        count = round((14 + 46 * self.amount) * ratio)
        dice = self.dice
        self.start = dice.uniform(-0.05, 1.05, (count, 2)) * self.size
        self.turns = dice.integers(1, 3, (count, 2, 2)) * dice.choice((-1, 1), (count, 2, 2))
        self.shift = dice.uniform(0, TURN, (count, 2, 2))
        self.reach = self.unit * (0.02 + 0.1 * self.movement) * dice.uniform(0.5, 1, (count, 2, 2))
        self.near = self.unit * 1.55 / math.sqrt(count / ratio)
        self.dots = dice.uniform(0.0022, 0.0055, count) * self.unit
        self.line, self.dot = (self.colours[min(n, len(self.colours) - 1)] if len(self.colours) > 1 else np.where(self.colours[0].mean() > 0.5, 0.0, 1.0) * np.ones(3) for n in (1, 2))

    def picture(self, time):
        at = self.start + (self.reach * np.sin(TURN * self.turns * time + self.shift)).sum(-1)
        fine, flat = 2, np.empty((self.high, self.wide, 3), np.float32)
        flat[:] = self.colours[0]
        lines, dots = (Image.new("L", (self.wide * fine, self.high * fine)) for _ in range(2))
        pen = ImageDraw.Draw(lines)
        gap = np.hypot(*(at[:, None] - at[None]).transpose(2, 0, 1))
        one, two = np.nonzero(np.triu(gap < self.near, 1))
        strength = 1 - gap[one, two] / self.near
        for n in np.argsort(strength):                      # the clearest lines on top
            pen.line([*(at[one[n]] * fine), *(at[two[n]] * fine)], fill=round(255 * min(1, strength[n] * 2)), width=max(1, round(self.unit * 0.0016 * fine)))
        pen = ImageDraw.Draw(dots)
        for (x, y), r in zip(at * fine, self.dots * fine):
            pen.ellipse((x - r, y - r, x + r, y + r), fill=255)
        for paint_with, mask in ((self.line, lines), (self.dot, dots)):
            _over(flat, paint_with, np.asarray(mask.reduce(fine), np.float32) / 255)
        return flat


class Contours(Scene):
    """The lines of a map of hills that slowly change."""

    def picture(self, time):
        x, y = self.places(60)
        zoom = 0.9
        hills = self.noise(1, x * zoom, y * zoom, time, 0.15 + 0.9 * self.movement) + 0.3 * self.noise(2, x * zoom * 2.1, y * zoom * 2.1, time, 0.15 + 0.9 * self.movement)
        high, lines = larger(hills, self.size, RIM), np.float32(5 + 13 * self.amount)
        level = high * lines
        down, right = np.gradient(hills)
        cell = self.high / (hills.shape[0] - 2 * RIM), self.wide / (hills.shape[1] - 2 * RIM)
        steep = np.maximum(larger(np.hypot(down / cell[0], right / cell[1]), self.size, RIM) * lines, np.float32(1e-6))
        nearest = np.round(level)
        thick = np.where(nearest % 5 == 0, np.float32(1.9), np.float32(1.0)) * np.float32(max(1.0, self.unit / 1080) * 0.75)
        cover = np.clip(thick + 0.5 - np.abs(level - nearest) / steep, 0, 1) * np.clip(1.4 - steep * 1.2, 0.25, 1)
        if len(self.labs) == 1:
            tone = np.where(self.colours[0].mean() > 0.5, 0.0, 1.0) * np.ones(3)
            tones = np.repeat(tone[None], 1024, 0)
        else:
            tones = paint.from_lab(paint.ramp(self.labs[1:]))
        image = np.empty((self.high, self.wide, 3), np.float32)
        image[:] = self.colours[0]
        seen = cover > 0
        image[seen] += (tones.astype(np.float32)[np.clip((high[seen] + 1) * 512, 0, 1023).astype(int)] - image[seen]) * cover[seen][:, None]
        return image


SCENES = {"flow": Flow, "waves": Waves, "lights": Lights, "network": Network, "contours": Contours}
