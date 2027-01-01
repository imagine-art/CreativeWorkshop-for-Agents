"""Make a drawn character dance: the video around a puppet and its poses."""
import json
import math
import os
import re
import subprocess
import tempfile
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import cv2
import numpy as np

import figure
import moves
import puppet
import surface

ROOM = .09              # empty room around the movement, as a share of its larger side
SHAPES = {"square": 1, "portrait": 9 / 16, "landscape": 16 / 9, "drawing": None}      # width against height
MEDLEY = ("groove", "wave", "jacks", "disco", "floss", "jump", "robot", "cheer")
WORKERS = max(1, min(8, os.cpu_count() or 1))


class BadSetting(ValueError):
    pass


# ---------------------------------------------------------------- the paper without the character

def spread(values, known):
    """Fill what is not known smoothly from what is around it, like a sheet of rubber held at the rim."""
    if known.all() or min(known.shape) < 4:
        return values
    weight = known.astype(np.float32)[..., None]
    size = (known.shape[1] + 1) // 2, (known.shape[0] + 1) // 2
    total = cv2.resize(weight, size, interpolation=cv2.INTER_AREA)
    small = cv2.resize(values * weight, size, interpolation=cv2.INTER_AREA) / np.maximum(total, 1e-6)[..., None]
    guess = cv2.resize(spread(small, total > 0), known.shape[::-1], interpolation=cv2.INTER_LINEAR)
    filled = values * weight + guess * (1 - weight)
    for _ in range(40):
        filled = values * weight + cv2.blur(filled, (3, 3)) * (1 - weight)
    return filled


def light_of(paper, known, soft):
    """The slow changes of light over the paper, also where it is not known."""
    small, size = figure.within(known.shape, 400, 4)
    weight = cv2.GaussianBlur(cv2.resize(known, size, interpolation=cv2.INTER_AREA), (0, 0), soft * small)
    mean = cv2.GaussianBlur(cv2.resize(paper * known[..., None], size, interpolation=cv2.INTER_AREA), (0, 0), soft * small)
    light = spread(mean / np.maximum(weight, 1e-4)[..., None], weight > .35)
    return cv2.resize(cv2.GaussianBlur(light, (0, 0), 2), known.shape[::-1], interpolation=cv2.INTER_CUBIC)


def overlap(still, moved):
    """How much of two pictures lies on each other when the second one is moved over, for every move at once."""
    whole = [2 * n for n in still.shape]
    still, moved = (np.fft.rfft2(picture.astype(np.float32), whole) for picture in (still, moved))
    return np.fft.irfft2(np.conj(still) * moved, whole)


def patches(grain, hole, clean, seam):
    """Grain for a hole, copied from clean parts of the same paper that go on best with what is around the hole."""
    height, width = hole.shape
    # Every move of the paper is tried in small.
    small, size = figure.within(hole.shape, 420, 4)
    look = cv2.resize(cv2.GaussianBlur(grain.mean(2), (0, 0), max(.5, .4 / small)), size, interpolation=cv2.INTER_AREA)
    free = cv2.resize(clean.astype(np.float32), size, interpolation=cv2.INTER_AREA) > .98
    if free.any():
        free &= np.abs(look) < 5 * np.median(np.abs(look[free])) + 2    # no stains, folds or edges of the sheet
    todo = cv2.resize(hole, size, interpolation=cv2.INTER_NEAREST) > 0
    rim = (cv2.dilate(todo.astype(np.uint8), figure.disc(6)) > 0) & free
    shared = np.maximum(overlap(rim, free), .5)
    differs = overlap(rim, free * look ** 2) - 2 * overlap(rim * look, free * look) + overlap(rim * look ** 2, free)
    fits = 1 / (1 + np.maximum(differs / shared, 0)) * np.minimum(1, shared / max(20, .5 * rim.sum()))

    fine = cv2.resize(free.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST) & clean > 0
    filled, total, left = np.zeros_like(grain), np.full(hole.shape, 1e-6, np.float32), hole > 0
    for _ in range(8):
        if todo.sum() < 4:
            break
        cover = overlap(todo, free) / todo.sum()
        score = np.where(cover > .03, cover * (fits + .02), 0)
        if score.max() <= 0:
            break
        best = np.unravel_index(score.argmax(), score.shape)
        move = [n - 2 * side if n >= side else n for n, side in zip(best, look.shape)]
        dy, dx = (round(n / small) for n in move)
        y0, y1, x0, x1 = max(0, -dy), min(height, height - dy), max(0, -dx), min(width, width - dx)
        target, origin = np.s_[y0:y1, x0:x1], np.s_[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
        use = left[target] & fine[origin]
        weight = cv2.GaussianBlur(use.astype(np.float32), (0, 0), seam) * fine[origin]      # patches fade into each other
        filled[target] += grain[origin] * weight[..., None]
        total[target] += weight
        left[target] &= ~use
        spots = np.argwhere(todo)
        there = spots + move
        inside = ((there >= 0) & (there < look.shape)).all(1)
        inside[inside] = free[tuple(there[inside].T)]
        todo[tuple(spots[inside].T)] = False
    return filled / np.maximum(total, .5)[..., None]


def without(picture, hole, clean, large):
    """The picture with a hole filled like the clean paper around it: its light, and its grain or lines.
    `large` is the size of the sheet that the light falls on."""
    paper = picture.astype(np.float32)
    light = light_of(paper, clean.astype(np.float32), .035 * large)
    filled = light + patches(paper - light, hole, clean, max(1, .004 * large))
    share = np.maximum(cv2.GaussianBlur((hole > 0).astype(np.float32), (0, 0), 1.5), hole > 0)[..., None]
    return paper * (1 - share) + filled * share


def desk_goes_on(picture, sheet, more):
    """What the desk may look like around a photo: mirrored without the paper, and softer the farther away it is."""
    small, size = figure.within(sheet.shape, 1000)
    top, bottom, left, right = edges = [math.ceil(n * small) for n in more]
    def around(what):
        return cv2.copyMakeBorder(what, *edges, cv2.BORDER_REFLECT)
    paper = cv2.resize(sheet, size, interpolation=cv2.INTER_NEAREST)
    desk = 1 - cv2.dilate(paper, figure.disc(4 + .015 * max(size)))     # without the rim of the paper
    desk = desk if desk.any() else np.ones_like(desk)
    near = cv2.resize(picture, size, interpolation=cv2.INTER_AREA).astype(np.float32)
    result = np.zeros((size[1] + top + bottom, size[0] + left + right, 3), np.float32) + near[desk > 0].mean(0)
    near, desk = around(near), around(desk).astype(np.float32)
    tall, wide = desk.shape
    y, x = np.ogrid[-top:size[1] + bottom, -left:size[0] + right]
    away = np.maximum(np.maximum(-y, y - size[1] + 1), np.maximum(-x, x - size[0] + 1))
    softness = np.clip(away / 40, 0, 2)[..., None]
    # From a very wide blur to the desk itself. A wide one also reaches over mirrored paper, a fine one ends before it.
    for level, factor, reach in ((4, 100, 20), (3, 40, 10), (2, 12, 4), (1, 4, 1), (0, 1, 1)):
        cells = max(4, wide // factor), max(4, tall // factor)

        def soft(what, cells=cells):
            return cv2.GaussianBlur(cv2.resize(what, cells, interpolation=cv2.INTER_AREA), (0, 0), 1.2)
        seen = soft(desk)
        colour = near if factor == 1 else soft(near * desk[..., None]) / np.maximum(seen, 1e-3)[..., None]
        share = seen * reach if reach > 1 else cv2.GaussianBlur(desk, (0, 0), 8) * 2 - 1
        colour, share = (cv2.resize(what, (wide, tall), interpolation=cv2.INTER_LINEAR) for what in (colour, share))
        result += (colour - result) * np.clip(share, 0, 1)[..., None] * np.clip(level + 1 - softness, 0, 1)
    return cv2.resize(result, (sheet.shape[1] + more[2] + more[3], sheet.shape[0] + more[0] + more[1]), interpolation=cv2.INTER_LINEAR)


def clean_paper(character, hole):
    """The pixels to copy paper from: near the character, on its sheet, and without ink."""
    left, top, right, bottom = character.box
    reach = round(.4 * character.tall)
    part = np.s_[max(0, top - reach):bottom + reach, max(0, left - reach):right + reach]
    near = character.picture[part]
    size = figure.within(near.shape, figure.COARSE)[1]
    sheet = None if character.sheet is None else cv2.resize(character.sheet[part], size, interpolation=cv2.INTER_NEAREST)
    away, level = figure.ink_of(cv2.resize(near, size, interpolation=cv2.INTER_AREA), sheet)
    ink = cv2.dilate((away > .8 * level).astype(np.uint8), figure.disc(3))
    if sheet is not None:
        ink |= 1 - sheet
    clean = np.zeros_like(hole)
    clean[part] = 1 - cv2.resize(ink, near.shape[1::-1], interpolation=cv2.INTER_NEAREST)
    clean &= 1 - hole
    return clean if clean.sum() >= .01 * clean.size else 1 - hole


def paper_behind(character, window):
    """The part of the drawing inside a window, without the character. What is at the sides goes on where the picture ends."""
    x0, y0, x1, y1 = window
    height, width = character.picture.shape[:2]
    left, top, right, bottom = character.box
    hole = np.zeros((height, width), np.uint8)
    hole[top:bottom, left:right] = cv2.dilate((character.solid > .02).astype(np.uint8), figure.disc(max(2, .012 * character.tall)))
    sheet = np.ones_like(hole) if character.sheet is None else character.sheet.copy()
    hole &= sheet
    clean = clean_paper(character, hole)

    # Where paper reaches the edge of the picture it goes on, and so does a desk.
    more = [max(0, int(n)) for n in (-y0, y1 - height, -x0, x1 - width)]
    def around(what, kind):
        return cv2.copyMakeBorder(what, *more, kind)
    for turn in range(4):
        side = np.rot90(sheet, turn)
        bare = side[0] == 0
        if .2 < bare.mean() < .95:                                      # a cloth as white as the paper, beside a darker one
            side[:int(np.median((side[:, bare] > 0).argmax(0)))] = 0
    paper = around(sheet, cv2.BORDER_REPLICATE)
    outside = cv2.copyMakeBorder(np.zeros_like(hole), *more, cv2.BORDER_CONSTANT, value=1)
    empty = around(hole, cv2.BORDER_CONSTANT) | outside & paper
    filled = without(around(character.picture, cv2.BORDER_REPLICATE), empty, around(clean, cv2.BORDER_CONSTANT), max(height, width))
    bare = outside & (1 - paper)
    if bare.any():
        filled = np.where(bare[..., None] > 0, desk_goes_on(character.picture, sheet, more), filled)
    x, y = x0 + more[2], y0 + more[0]
    return filled[y:y + y1 - y0, x:x + x1 - x0]


# ---------------------------------------------------------------- when each pose comes

def blend(a, b, share):
    def mix(one, other):
        return one + (other - one) * share
    return {name: tuple(map(mix, a[name], b[name])) if isinstance(a[name], tuple) else mix(a[name], b[name]) for name in a}


def dance(actor, name, tempo, seconds, fps, still):
    """Poses for every frame. The last one leads back to the first."""
    beats = seconds * tempo / 60
    if name == "medley":
        parts = [(MEDLEY[n % len(MEDLEY)], 4) for n in range(max(1, round(beats / 4)))]
    else:
        parts = [(name, moves.beats_of(name) * max(1, round(beats / moves.beats_of(name))))]
    total = sum(size for _, size in parts)
    frames = max(2, round(total * 60 / tempo * fps))
    starts = np.r_[0, np.cumsum([size for _, size in parts])]
    poses = []
    for frame in range(frames):
        beat = frame * total / frames
        part = int(np.searchsorted(starts, beat, "right")) - 1
        since = beat - starts[part]
        pose = moves.pose_at(parts[part][0], since, actor.drawn)
        if since < 1 and len(parts) > 1:                                # one move flows into the next
            last = parts[part - 1]
            pose = blend(moves.pose_at(last[0], last[1] + since, actor.drawn), pose, float(puppet.smooth(since)))
        poses.append(pose)
    if still:
        rest = {**moves.REST, **actor.drawn}
        wait, rise = round(still * fps), max(2, round(45 / tempo * fps))
        ready = {**rest, "dip": .16, "stretch": -.06}                   # it gathers itself before it starts
        poses = [rest] * wait + [blend(rest, ready, float(puppet.smooth(n / rise))) for n in range(rise)] + \
                [blend(ready, pose, float(puppet.smooth((n + 1) / rise))) if n < rise else pose for n, pose in enumerate(poses)]
    return poses


# ---------------------------------------------------------------- the film

def frame_around(low, high, share, picture):
    """The window with this width against its height that shows the whole movement, inside the picture if it fits."""
    middle, size = (low + high) / 2, (high - low)
    margin = ROOM * size.max()
    size = size + 2 * margin
    wide = max(size[0], size[1] * share)
    size = np.array([wide, wide / share])
    start = middle - size / 2
    inside = np.sort([np.zeros(2), picture - size], 0)
    return np.clip(start, np.minimum(inside[0], low - margin), np.maximum(inside[1], high + margin - size)), size


class Film:
    """Frames of one character that makes these poses."""

    def __init__(self, character, actor, poses, share, size, background, transparent):
        """`share` is the width against the height, or None for the whole drawing. The background is a colour or None for the paper."""
        self.transparent = transparent
        self.turns = [pose["turn"] for pose in poses]
        self.orders = [(moves.mirror(pose) if pose["turn"] < 0 else pose).get("order", puppet.ORDER) for pose in poses]
        with ThreadPoolExecutor(WORKERS) as pool:
            self.bent = [corners.astype(np.float32) for corners in pool.map(actor.corners, poses)]
        offset = actor.body.offset
        low = np.min([corners.min(0) for corners in self.bent], 0) + offset
        high = np.max([corners.max(0) for corners in self.bent], 0) + offset
        height, width = character.picture.shape[:2]
        if share is None:
            start, extent = np.zeros(2), np.array([width, height], float)
        else:
            start, extent = frame_around(low, high, share, np.array([width, height], float))
        zoom = size // 2 * 2 / max(extent)                              # a video has even sides
        self.size = tuple(max(2, 2 * round(n * zoom / 2)) for n in extent)
        self.shift = (offset - start) * zoom
        self.skin = puppet.Skin(actor.body, character, zoom, min(self.turns) < 0)
        if transparent:
            self.back = np.zeros((self.size[1], self.size[0], 4), np.float32)
        elif background is not None:
            self.back = np.broadcast_to(np.float32(background), (self.size[1], self.size[0], 3))
        else:
            window = np.r_[np.floor(start), np.ceil(start + extent)].astype(int)
            paper = paper_behind(character, window)
            if zoom < .85:                                              # a smaller picture needs its fine grain blurred first
                paper = cv2.GaussianBlur(paper, (0, 0), .45 / zoom - .4)
            place = np.array([[zoom, 0, (window[0] - start[0] + .5) * zoom - .5], [0, zoom, (window[1] - start[1] + .5) * zoom - .5]])
            self.back = cv2.warpAffine(paper, place, self.size, flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    def __len__(self):
        return len(self.bent)

    def frame(self, number):
        canvas = self.back.copy()
        self.skin.draw(self.bent[number], canvas, self.shift, self.orders[number], self.turns[number])
        if self.transparent:
            canvas[..., :3] *= 255 / np.maximum(canvas[..., 3:], 1)
        return np.clip(np.round(canvas), 0, 255).astype(np.uint8)

    def __iter__(self):
        """All frames in order, a few at a time on all cores."""
        with ThreadPoolExecutor(WORKERS) as pool:
            waiting = deque()
            for number in range(len(self)):
                waiting.append(pool.submit(self.frame, number))
                if len(waiting) > 2 * WORKERS:
                    yield waiting.popleft().result()
            while waiting:
                yield waiting.popleft().result()


def save(pictures, size, count, fps, transparent, out_dir, sound=()):
    """Write the frames as an MP4, or with a transparent background as WebM or MOV. `sound` is what FFmpeg reads it from."""
    kind = transparent or "mp4"
    path = os.path.join(out_dir, f"video.{kind}")
    # With its macroblock tree on, x264 now and then stores the same pictures differently.
    codec = {"mp4": ["-c:v", "libx264", "-preset", "fast", "-crf", "17", "-x264-params", "mbtree=0", "-pix_fmt", "yuv420p",
                     "-movflags", "+faststart"],
             "webm": ["-c:v", "libvpx-vp9", "-crf", "24", "-b:v", "0", "-row-mt", "1", "-cpu-used", "4", "-pix_fmt", "yuva420p"],
             "mov": ["-c:v", "prores_ks", "-profile:v", "4444", "-pix_fmt", "yuva444p10le", "-vendor", "apl0"]}[kind]
    heard = ["-map", "0:v:0", "-map", "1:a:0?", "-c:a", {"mp4": "aac", "webm": "libopus", "mov": "pcm_s16le"}[kind]] if sound else []
    args = [surface.ffmpeg(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgra" if transparent else "bgr24",
            "-s", f"{size[0]}x{size[1]}", "-r", f"{fps:.6f}", "-i", "-", *sound, *heard, "-vf", "scale=out_color_matrix=bt709:out_range=tv",
            *surface.EXACT, "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", *codec,
            "-t", f"{count / fps:.6f}", path]
    with tempfile.TemporaryFile() as log:
        try:
            with subprocess.Popen(args, stdin=subprocess.PIPE, stderr=log) as writer, closing(iter(pictures)) as frames:
                for picture in frames:
                    writer.stdin.write(picture.tobytes())
        except BrokenPipeError:
            pass                                                        # the exit code says why
        if writer.returncode:
            log.seek(0)
            raise RuntimeError(log.read().decode("utf-8", "replace")[-300:])
    return {"path": path, "format": kind, "props": {"width": size[0], "height": size[1], "fps": round(fps, 3), "frames": count,
                                                    "duration": round(count / fps, 3)}}


# ---------------------------------------------------------------- what the provider calls

def read_character(path, joints):
    return figure.Figure(*figure.read(path), figure.read_joints(joints) if joints else None)


def background_of(settings):
    """(colour as blue, green, red or None for the paper, file type for a transparent video or None)."""
    given = str(settings.get("background", "paper")).strip().lower()
    if given == "paper":
        return None, None
    if given == "transparent":
        return None, settings.get("transparent", "webm")
    digits = given.removeprefix("#")
    digits = "".join(2 * digit for digit in digits) if len(digits) == 3 else digits
    if not re.fullmatch("[0-9a-f]{6}", digits):
        raise BadSetting(f"{given!r} is not a background: use paper, transparent or a colour such as #ffd54a")
    return [int(digits[n:n + 2], 16) for n in (4, 2, 0)], None


def write_joints(character, out_dir):
    """The joints as shares of the picture, so that a person or an agent can check them and give them back corrected."""
    size = np.array(character.picture.shape[1::-1])
    joints = {name: [round(float(n), 4) for n in point / size] for name, point in character.joints.items()}
    path = os.path.join(out_dir, "joints.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"joints": joints}, f, indent=2)
    return {"path": path, "format": "json", "props": {"parts": character.parts()}}


def missing(character):
    """What a person should know about a character that does not have all its parts."""
    lacks = []
    for part in ("arm", "leg"):
        sides = [side for side in ("left", "right") if f"{side} {part}" not in character.parts()]
        if sides:
            lacks.append(f"{part}s" if len(sides) == 2 else f"{sides[0]} {part}")
    if not lacks:
        return []
    alone = len(lacks) == 1 and not lacks[0].endswith("s")
    return [f"no {' and no '.join(lacks)} could be told apart from the body, so {'it stays' if alone else 'they stay'} as drawn"]


def make(path, settings, out_dir, joints=None):
    background, transparent = background_of(settings)
    character = read_character(path, joints)
    actor, fps = moves.Actor(puppet.Puppet(character)), float(settings.get("fps", 30))
    poses = dance(actor, settings.get("move", "medley"), float(settings.get("tempo", 120)), float(settings.get("duration", 8)), fps,
                  float(settings.get("still", .5)))
    film = Film(character, actor, poses, SHAPES[settings.get("shape", "square")], int(settings.get("size", 1080)), background, transparent)
    video = save(film, film.size, len(film), fps, transparent, out_dir)
    if notes := missing(character):
        video["props"]["warnings"] = notes
    return {"video": video, "joints": write_joints(character, out_dir)}
