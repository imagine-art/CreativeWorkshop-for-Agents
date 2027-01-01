"""The film: where the camera is, what is written on the map, and the pictures one after the other."""
import collections
import math
import os
import re
import subprocess

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw

import signs
from letters import Writer
from stop import Stop
from stops import read
from world import View, World, fitting, ways

STYLES = {
    "light": {"water": "#bcdcec", "land": "#f7f4ec", "border": "#c4bfb2", "text": "#1d2733", "halo": "#ffffff", "country": "#8d897e"},
    "dark": {"water": "#0f1722", "land": "#263345", "border": "#45566d", "text": "#ffffff", "halo": "#0f1722", "country": "#8295ad"},
    "vintage": {"water": "#c9d3c0", "land": "#efe0bd", "border": "#b59a6c", "text": "#46311b", "halo": "#f8eed6", "country": "#a08558"},
}
FINE = 2                        # pictures are drawn twice as large and made smaller, for smooth edges
NEAR = 10 / 360                 # the closest view shows 10 degrees: the map has no streets
START, FINISH = 0.8, 1.8        # seconds before the first way, and seconds in which the camera moves back at the end
LONGEST = 600


def _colour(value):
    if not re.fullmatch(r"#?([0-9a-fA-F]{3}|[0-9a-fA-F]{6})", value.strip()):
        raise Stop("setting.invalid", f"color has {value!r}, which is not a colour", "use a hex colour such as #e4572e")
    short = value.strip().lstrip("#")
    return "#" + ("".join(letter * 2 for letter in short) if len(short) == 3 else short)


def _ease(t):
    t = min(1.0, max(0.0, t))
    return t * t * (3 - 2 * t)


class Journey:
    """What happens at each moment."""

    def __init__(self, stops, size, settings):
        self.stops, self.size = stops, size
        self.ways = ways(stops)
        self.spots = [self.ways[0].points[0]] + [way.points[-1] for way in self.ways]
        self.travel, self.pause, self.hold = float(settings.get("seconds_per_leg", 3)), float(settings.get("pause", 0.7)), float(settings.get("hold", 2))
        self.arrive = [START + n * (self.travel + self.pause) + self.travel for n in range(len(self.ways))]
        self.seconds = self.arrive[-1] + self.pause + FINISH + self.hold
        spans = [fitting(way.points, size, 1.5)[1] for way in self.ways]
        self.spans = [min(1.0, span) for span in spans]
        around = [min(self.spans[max(0, n - 1):n + 1]) for n in range(len(stops))]
        self.near = [min(1.0, max(NEAR, span * 0.55)) for span in around]
        self.whole = fitting(np.vstack([way.points for way in self.ways]), size, 1.45)
        self.follow = settings.get("camera", "follow") == "follow"

    def now(self, t):
        """(number of the way, share of it that is done)"""
        for n, end in enumerate(self.arrive):
            if t < end + self.pause or n == len(self.arrive) - 1:
                return n, _ease((t - (end - self.travel)) / self.travel)

    def there(self, t):
        """How much of the vehicle is seen: it fades when the journey is over."""
        return 1 - _ease((t - self.arrive[-1] - self.pause) / 0.4)

    def view(self, t, n, share):
        middle, wide = self.whole[0], max(NEAR, self.whole[1])
        if self.follow:
            spot = self.ways[n].at(share)
            close = math.log(self.near[n]) * (1 - share) + math.log(self.near[n + 1]) * share
            far = max(close, math.log(max(NEAR, self.spans[n] * 0.8)))
            log = close + (far - close) * math.sin(math.pi * share) ** 2
            back = _ease((t - self.arrive[-1] - self.pause) / FINISH)
            log += (math.log(wide) - log) * back
            middle, wide = spot + (middle - spot) * back, math.exp(log)
        return View(middle, wide, self.size)


class Names:
    """Names on the map: never one over another, and never jumping from side to side."""

    def __init__(self, journey, world, writer, look, settings, unit):
        self.unit = unit
        self.places, seen = [], {}
        for n, stop in enumerate(journey.stops):
            since = 0.0 if n == 0 else journey.arrive[n - 1] - 0.15
            if stop.spot not in seen:
                picture = signs.words(writer, stop.label, unit * 0.045, look["text"], look["halo"]) if stop.label else None
                seen[stop.spot] = len(self.places)
                self.places.append([stop.label, journey.spots[n], since, picture])
        self.countries = [(country, signs.words(writer, country.name, unit * 0.03, look["country"], look["land"], 500))
                          for country in world.countries] if settings.get("countries", True) else []
        self.side, self.strength = {}, collections.defaultdict(float)
        # Ways leave a place in these directions, and its name goes to a side without one.
        self.busy = collections.defaultdict(list)
        for n, way in enumerate(journey.ways):
            for stop, spot, other in ((n, way.points[0], way.at(0.1)), (n + 1, way.points[-1], way.at(0.9))):
                self.busy[seen[journey.stops[stop].spot]].append((other - spot) / max(1e-12, math.hypot(*(other - spot))))
        self.reserved = []

    def _order(self, number):
        """The sides for the name of a place, from the one with the most room."""
        sides = {"right": (1, 0), "left": (-1, 0), "above": (0, -1), "below": (0, 1)}
        return sorted(sides, key=lambda side: round(max(np.dot(sides[side], way) for way in self.busy[number]), 1))

    def _boxes(self, spot, picture, vehicle, there):
        # Further away while the vehicle stands there.
        away = math.hypot(spot[0] - (vehicle[0] + vehicle[2]) / 2, spot[1] - (vehicle[1] + vehicle[3]) / 2) / self.unit
        gap, (w, h) = self.unit * (0.02 + 0.032 * there * max(0.0, 1 - away / 0.12)), picture.size
        x, y = spot
        return {"right": (x + gap, y - h / 2), "left": (x - gap - w, y - h / 2), "above": (x - w / 2, y - gap - h), "below": (x - w / 2, y + gap)}

    def step(self, view, t, step, vehicle, there):
        """[(picture, left, top, strength)] and the names of places that have no room."""
        taken, out, hidden = list(self.reserved), [], []
        width, height = view.size

        def free(box, w, h):
            left, top, right, bottom = box[0], box[1], box[0] + w, box[1] + h
            return left >= 0 and top >= 0 and right <= width and bottom <= height and all(right < a or c < left or bottom < b or d < top for a, b, c, d in taken)

        def show(key, picture, box, wanted):
            strength = self.strength[key] = min(1.0, max(0.0, self.strength[key] + (step if wanted else -step)))
            if strength and box:
                out.append((picture, box[0], box[1], strength))

        dots = self.unit * 0.012
        shown = [place for place in self.places if t >= place[2]]
        spots = {}
        for label, spot, _, _ in shown:
            spots[label, tuple(spot)] = view.place(spot)
        for x, y in spots.values():
            taken.append((x - dots, y - dots, x + dots, y + dots))
        for number in reversed(range(len(self.places))):    # the newest place first
            label, spot, since, picture = self.places[number]
            if t < since:
                continue
            if picture is None:
                continue
            key = label, tuple(spot)
            x, y = spots[key]
            boxes = self._boxes((x, y), picture, vehicle, there)
            order = sorted(self._order(number), key=lambda side: side != self.side.get(key))
            side = next((side for side in order if free(boxes[side], *picture.size)), None)
            if side:
                self.side[key] = side
                left, top = boxes[side]
                taken.append((left, top, left + picture.width, top + picture.height))
            elif 0 <= x < width and 0 <= y < height:
                hidden.append(label)
            show(key, picture, boxes[side or self.side.get(key, "right")], side is not None)
        if there:
            taken.append(vehicle)
        for country, picture in self.countries:
            x, y = view.place(country.spot)
            box = x - picture.width / 2, y - picture.height / 2
            room = (country.shape.high - country.shape.low) * view.scale
            wanted = room[0] > picture.width * 1.15 and room[1] > picture.height and free(box, *picture.size)
            if wanted:
                taken.append((box[0], box[1], box[0] + picture.width, box[1] + picture.height))
            show(country.name, picture, box, wanted)
        return out, hidden


def _paste(image, picture, left, top, strength=1.0):
    alpha = picture.getchannel("A")
    image.paste(picture, (round(left), round(top)), alpha if strength >= 1 else alpha.point(lambda value: round(value * strength)))


def _route(pen, points, colour, thick, halo):
    """The way so far. Parts that are far outside of the picture are left out, and points closer than 3 pixels too."""
    near = np.abs(points).max(1) < 20000
    parts = []
    for part, inside in zip(np.split(points, (near[1:] != near[:-1]).nonzero()[0] + 1), np.split(near, (near[1:] != near[:-1]).nonzero()[0] + 1)):
        if inside[0] and len(part) > 1:
            steps = np.append(0, np.hypot(*np.diff(part, axis=0).T).cumsum()) // 3
            keep = np.append(True, steps[1:] != steps[:-1])
            keep[-1] = True
            parts.append(part[keep])
    for paint, wide in ((halo, thick * 1.8), (colour, thick)):
        for part in parts:
            pen.line(part.ravel().tolist(), fill=paint, width=round(wide), joint="curve")
            for x, y in part[[0, -1]]:
                pen.ellipse((x - wide / 2, y - wide / 2, x + wide / 2, y + wide / 2), fill=paint)


class Film:
    def __init__(self, stops, font, settings):
        width, height = (int(settings.get(name, usual)) // 2 * 2 for name, usual in (("width", 1280), ("height", 720)))
        self.out, self.size = (width, height), (width * FINE, height * FINE)
        self.fps, self.settings = int(settings.get("fps", 30)), settings
        self.colour, self.look = _colour(str(settings.get("color", "#e4572e"))), STYLES[settings.get("style", "light")]
        self.unit = min(self.size)
        self.journey = Journey(stops, self.size, settings)
        if self.journey.seconds > LONGEST:
            raise Stop("video.too-long", f"the video would last {self.journey.seconds:.0f} seconds, and at most {LONGEST} are possible", "use fewer seconds_per_leg or fewer places")
        self.world, self.writer = World(), Writer(font)
        self.names = Names(self.journey, self.world, self.writer, self.look, settings, self.unit)
        title = str(settings.get("title", "")).strip()
        self.title = signs.words(self.writer, title, self.unit * 0.07, self.look["text"], self.look["halo"], 800) if title else None
        if self.title and self.title.width > self.size[0] * 0.94:
            self.title = signs.words(self.writer, title, self.unit * 0.07 * self.size[0] * 0.94 / self.title.width, self.look["text"], self.look["halo"], 800)
        if self.title:
            left, top = self.title_box = (self.size[0] - self.title.width) / 2, self.unit * 0.04
            self.names.reserved.append((left, top, left + self.title.width, top + self.title.height))
        if settings.get("distance", "km") != "off":
            self.names.reserved.append((0, self.size[1] - self.unit * 0.11, self.unit * 0.36, self.size[1]))
        self.count = round(self.journey.seconds * self.fps)
        self.hidden, self.ground = [], (None, None)

    def plans(self):
        """What is in each picture. One after the other, because names remember where they were."""
        for number in range(self.count):
            t = number / self.fps
            n, share = self.journey.now(t)
            view = self.journey.view(t, n, share)
            way = self.journey.ways[n]
            x, y = view.place(way.at(share))
            half = self.unit * 0.05
            names, self.hidden = self.names.step(view, t, 1.0 if number == 0 else 4 / self.fps, (x - half, y - half, x + half, y + half), self.journey.there(t))
            yield t, n, share, view, names

    def draw(self, plan):
        t, n, share, view, names = plan
        seen = (*view.middle, view.wide)
        if self.ground[0] != seen:                  # the map stays the same while the camera stands still
            image = Image.new("RGB", self.size, self.look["water"])
            self.world.draw(image, view, self.look, max(1, round(self.unit * 0.0014)))
            self.ground = seen, image
        image = self.ground[1].copy()
        pen, unit = ImageDraw.Draw(image), self.unit
        way = self.journey.ways[n]
        parts = [done.points for done in self.journey.ways[:n]] + ([way.until(share)] if share > 0 else [])
        # The date line: a place at the edge is seen again on the other side when the view shows the whole world.
        turns = range(math.floor(view.low[0] - self.low), math.ceil(view.high[0] - self.high) + 1) if parts else ()
        for turn in turns:
            _route(pen, view.pixels(np.vstack(parts) + (turn, 0)), self.colour, unit * 0.007, "#ffffff")
        for _, spot, since, _ in self.names.places:
            if t >= since:
                x, y = view.place(spot)
                for radius, paint in ((0.012, "#ffffff"), (0.0085, self.colour)):
                    pen.ellipse((x - unit * radius, y - unit * radius, x + unit * radius, y + unit * radius), fill=paint)
        for picture, left, top, strength in names:
            _paste(image, picture, left, top, strength)
        there = self.journey.there(t)
        if there:
            x, y = view.place(way.at(share))
            before, after = way.at(max(0.0, share - 0.01)), way.at(min(1.0, share + 0.01))
            angle = math.degrees(math.atan2(after[1] - before[1], after[0] - before[0]))
            _paste(image, *signs.vehicle(self.journey.stops[n + 1].way, unit * 0.085, x, y, angle, self.colour), there)
        if self.title:
            _paste(image, self.title, *self.title_box)
        kind = self.settings.get("distance", "km")
        if kind != "off":
            metres = sum(done.metres for done in self.journey.ways[:n]) + way.metres * share
            text = f"{metres / (1000 if kind == 'km' else 1609.344):,.0f} {'km' if kind == 'km' else 'mi'}"
            sign = signs.words(self.writer, text, unit * 0.05, self.look["text"], self.look["halo"], 700)
            _paste(image, sign, unit * 0.04, self.size[1] - unit * 0.03 - sign.height)
        return image.reduce(FINE).tobytes()

    @property
    def low(self):
        return min(way.points[:, 0].min() for way in self.journey.ways)

    @property
    def high(self):
        return max(way.points[:, 0].max() for way in self.journey.ways)


def make(path, font, settings, out_dir):
    stops = read(path, settings.get("travel_by", "plane"))
    film = Film(stops, font, settings)
    out = os.path.join(out_dir, "travel-map.mp4")
    log = os.path.join(out_dir, "ffmpeg.log")
    command = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % film.out, "-r", str(film.fps), "-i", "-",
               "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,setsar=1", "-c:v", "libx264", "-preset", "fast", "-crf", "18",
               "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv", "-movflags", "+faststart", out]
    with open(log, "wb") as errors:
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=errors)
        try:
            for plan in film.plans():
                picture = film.draw(plan)
                try:
                    process.stdin.write(picture)
                except OSError:                     # ffmpeg stopped, and its log says why
                    break
            process.stdin.close()
        except BaseException:
            process.kill()
            raise
        finally:
            process.wait()
    with open(log, encoding="utf-8", errors="replace") as f:
        said = f.read().strip()
    os.remove(log)
    if process.returncode or not os.path.isfile(out):
        raise Stop("video.not-written", f"the video could not be written: {said[-300:]}", "check that there is room on the disk")
    metres = sum(way.metres for way in film.journey.ways)
    props = {"format": "mp4", "width": film.out[0], "height": film.out[1], "fps": film.fps, "duration_s": round(film.count / film.fps, 3), "distance_km": round(metres / 1000, 1),
             "stops": [{"name": stop.label, "place": stop.where} for stop in stops]}
    if film.hidden:
        props["names_without_room"] = film.hidden[::-1]
    return {"video": {"path": out, "format": "mp4", "props": props}}
