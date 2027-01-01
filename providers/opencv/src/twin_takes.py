"""Put two takes from one camera position into one picture, with a join that stays between the people.

The empty scene is worked out from both takes. Whatever differs from it in a take is that take's person, so for
every row of every frame the join has a free stretch between the two. The join is chosen inside that stretch.
"""
import json
import os
import subprocess
import tempfile
from contextlib import closing

import cv2
import numpy as np

from surface import Clip, encode, ffmpeg

MAX_SECONDS = 60
MAX_FRAMES = 1800
MAX_PIXELS = 8_847_360
FEWEST = 5
PLATE_SIDE = 960       # the takes are lined up at this size
LOOK_SIDE = 480        # people are looked for at this size
SAMPLES = 31           # pictures that make up the empty scene of a take
SHAKE = 1.5            # pixels at PLATE_SIDE a camera on a stand may wander
FARTHEST = 0.06        # share of the width the camera may have been moved between takes
LEAST_DIFFERENT = 14   # colour steps that always count as background
LEAN = 3               # columns the join may move from one row to the next
CALM = (0.5, 0.25, 0.1, 0.0)       # seconds the join looks ahead and back, calmest first


class Unsuitable(Exception):
    def __init__(self, message, fix):
        super().__init__(message)
        self.fix = fix


def shrink(picture, side):
    scale = side / max(picture.shape[:2])
    if scale >= 1:
        return picture
    size = [max(16, round(length * scale)) for length in picture.shape[1::-1]]
    return cv2.resize(picture, size, interpolation=cv2.INTER_AREA)


def stretch(clip, start, count=None):
    """The clip's frames from a given one on. The decoder is closed as soon as they are no longer needed."""
    with closing(iter(clip)) as frames:
        for index, frame in enumerate(frames):
            if index >= start:
                if count is not None and index >= start + count:
                    return
                yield frame


def length(clip, start):
    count = 0
    with closing(stretch(clip, start)) as frames:
        for _ in frames:
            count += 1
            if count > MAX_FRAMES or (count - 1) / clip.fps >= MAX_SECONDS:
                break
    return count


class Take:
    """What one take usually shows, and where in the picture it changes."""

    def __init__(self, clip, start, count, name):
        wanted = set(np.linspace(0, count - 1, min(SAMPLES, count)).round().astype(int).tolist())
        with closing(stretch(clip, start, count)) as frames:
            seen = [shrink(frame, PLATE_SIDE) for index, frame in enumerate(frames) if index in wanted]
        stack = np.stack(seen)
        self.usual = np.median(stack, 0).astype(np.uint8)
        self.busy = np.zeros(self.usual.shape[:2], np.float32)
        for picture in seen:
            self.busy += cv2.GaussianBlur(cv2.absdiff(picture, self.usual), (0, 0), 2).max(2)
        self.busy /= len(seen)
        for picture in (seen[0], seen[len(seen) // 2], seen[-1]):
            if wander(self.usual, picture) > SHAKE:
                raise Unsuitable(f"the camera moves in the {name} take",
                                 "use takes from a camera on a stand, or steady both with video.enhance.stabilize first")


def grey(picture):
    return cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)


def wander(usual, picture):
    """How far the scene as a whole sits from its usual place, in pixels."""
    points = cv2.goodFeaturesToTrack(grey(usual), 400, 0.01, 8)
    if points is None or len(points) < 12:
        return 0.0
    there, ok, _ = cv2.calcOpticalFlowPyrLK(grey(usual), grey(picture), points, None, winSize=(21, 21), maxLevel=3)
    moved = (there - points)[ok.ravel() > 0, 0]
    return float(np.linalg.norm(np.median(moved, 0))) if len(moved) >= 12 else 0.0


def movements(start, end, near):
    """Ways the camera may have moved between matching points, simplest first. Points on people may disagree."""
    if len(start) < 12:
        return []
    found = []
    simple, agree = cv2.estimateAffinePartial2D(start, end, method=cv2.RANSAC, ransacReprojThreshold=near, maxIters=5000)
    if simple is not None and agree.sum() >= max(12, 0.3 * len(start)):
        step = np.eye(3)
        step[:2, 2] = np.median((end - start)[agree.ravel() > 0], 0)
        found += [step, np.vstack([simple, [0, 0, 1]])]
    full, agree = cv2.findHomography(start, end, cv2.RANSAC, near)
    if full is not None and agree.sum() >= max(12, 0.3 * len(start)):
        found.append(full)
    return found


def refined(first, second, move):
    """Follow many small details from where the first estimate puts them, for the last fractions of a pixel."""
    start = cv2.goodFeaturesToTrack(first, 1500, 0.005, 6)
    if start is None:
        return []
    guess = cv2.perspectiveTransform(start, move).astype(np.float32)
    how = {"winSize": (15, 15), "maxLevel": 2, "flags": cv2.OPTFLOW_USE_INITIAL_FLOW}
    end, seen, _ = cv2.calcOpticalFlowPyrLK(first, second, start, guess.copy(), **how)
    back, again, _ = cv2.calcOpticalFlowPyrLK(second, first, end, start.copy(), **how)
    good = (seen & again).ravel().astype(bool) & (np.linalg.norm(back - start, axis=2).ravel() < 0.3)
    return movements(start[good, 0], end[good, 0], 0.5)


def details(picture):
    """The picture without its slow changes of light."""
    picture = picture.astype(np.float32) + 4
    return cv2.GaussianBlur(picture, (0, 0), 1) / cv2.GaussianBlur(picture, (0, 0), 12)


def closest(first, second, choices):
    """The movement that makes the two pictures match best; a simpler one wins when it is about as good."""
    size = first.shape[1::-1]
    here, there = details(first), details(second)
    best, least = None, np.inf
    for move in choices:
        inside = filmed(size, move)
        if inside.mean() < 0.5:
            continue
        apart = np.abs(here - cv2.warpPerspective(there, move, size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP))[inside]
        apart = float(np.minimum(apart, 0.1).mean())        # people differ anyway, so their weight is limited
        if apart < 0.97 * least:
            best, least = move, apart
    return best


def line_up(first, second):
    """3x3 map from the first picture to the second, how far it moves a corner, and whether the scenes were matched."""
    finder = cv2.SIFT_create(3000, contrastThreshold=0.02)
    first, second = grey(first), grey(second)
    (here, a), (there, b) = (finder.detectAndCompute(picture, None) for picture in (first, second))
    choices = []
    if a is not None and b is not None and min(len(a), len(b)) >= 12:
        pairs = [m for m, *other in cv2.BFMatcher().knnMatch(a, b, k=2) if other and m.distance < 0.75 * other[0].distance]
        choices = movements(np.float32([here[m.queryIdx].pt for m in pairs]),
                            np.float32([there[m.trainIdx].pt for m in pairs]), 1.5)
    rough = closest(first, second, choices)
    choices += refined(first, second, np.eye(3) if rough is None else rough)
    known = bool(choices)
    move = closest(first, second, [np.eye(3), *choices])
    height, width = first.shape[:2]
    corners = np.float32([[[0, 0], [width, 0], [width, height], [0, height]]])
    away = float(np.linalg.norm(cv2.perspectiveTransform(corners, move) - corners, axis=2).max())
    if away > FARTHEST * width:
        raise Unsuitable("the camera stood in a different place in the two takes",
                         "use two takes filmed without moving the camera or changing the zoom")
    return move, away, known


def scaled(move, ratio):
    size = np.diag([ratio, ratio, 1.0])
    return size @ move @ np.linalg.inv(size)


def moved(picture, move):
    return cv2.warpPerspective(picture, move, picture.shape[1::-1], flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                               borderMode=cv2.BORDER_REPLICATE)


def light_between(first, second):
    """Gain and offset per colour that make the second scene look like the first, judged where nobody stands."""
    wanted, given = (cv2.GaussianBlur(p, (0, 0), 2)[::3, ::3].reshape(-1, 3).astype(np.float64) for p in (first, second))
    usable = ((wanted > 4) & (wanted < 250) & (given > 4) & (given < 250)).all(1)
    if usable.sum() < 200:
        return np.ones(3), np.zeros(3)
    wanted, given = wanted[usable], given[usable]
    gain = np.median(wanted / given, 0)
    offset = np.zeros(3)
    for _ in range(12):
        apart = np.abs(given * gain + offset - wanted).max(1)
        same = apart <= max(3.0, 2.0 * np.median(apart))
        for colour in range(3):
            x, y = given[same, colour], wanted[same, colour]
            if x.std() > 8:
                gain[colour], offset[colour] = np.polyfit(x, y, 1)
            else:                                           # a flat wall cannot tell gain from offset
                gain[colour], offset[colour] = np.median(y / x), 0.0
    if gain.min() < 0.4 or gain.max() > 2.5:
        return np.ones(3), np.zeros(3)
    return gain, offset


def relit(picture, table):
    return cv2.LUT(picture, table)


def outline(picture, area):
    """How strongly the picture changes along the edge of an area. A person stands out there, bare wall does not."""
    rim = area.astype(np.uint8) - cv2.erode(area.astype(np.uint8), np.ones((9, 9), np.uint8), borderValue=1)
    slope = cv2.morphologyEx(picture, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).max(2)
    return float(slope[rim > 0].mean()) + 1


def empty_scene(first, second, first_busy, second_busy, limit):
    """The scene without people. Someone who hardly leaves their place is in one take's usual picture, not in both."""
    apart = cv2.GaussianBlur(cv2.absdiff(first, second), (0, 0), 1.5).max(2)
    agree = apart <= limit
    scene = cv2.addWeighted(first, 0.5, second, 0.5, 0)
    unsure = cv2.dilate((~agree).astype(np.uint8), np.ones((5, 5), np.uint8))
    count, label = cv2.connectedComponents(unsure)
    reach = max(first.shape) / 40
    near_first, near_second = (cv2.GaussianBlur(busy, (0, 0), reach) for busy in (first_busy, second_busy))
    from_first = near_first < near_second
    for part in range(1, count):
        area = label == part
        if area.sum() < 30:
            continue
        one, two = float(first_busy[area].mean()), float(second_busy[area].mean())
        if max(one, two) > max(1.5, 2 * min(one, two)):              # one person: trust the whole outline, still legs included
            from_first[area] = one < two
            continue
        one, two = outline(first, area), outline(second, area)
        if max(one, two) > 1.4 * min(one, two):            # nobody moved: the emptier picture has no outline here
            from_first[area] = one < two
    pick = np.where(from_first[..., None], first, second)
    return np.where(unsure[..., None] > 0, pick, scene).astype(np.uint8), float((apart <= LEAST_DIFFERENT).mean())


def filmed(size, move):
    """The part of the picture that the second take really covers. Beyond it there is only a stretched edge."""
    inside = cv2.warpPerspective(np.full(size[::-1], 255, np.uint8), move, size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    return cv2.erode(inside, np.ones((7, 7), np.uint8), borderValue=255) > 250


def person(picture, scene, limit):
    """Where a frame differs from the empty scene, without specks. The limit may differ from place to place."""
    apart = cv2.GaussianBlur(cv2.absdiff(picture, scene), (0, 0), 1.5).max(2)
    mask = cv2.morphologyEx((apart > limit).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    count, label, about, _ = cv2.connectedComponentsWithStats(mask)
    area = about[:, cv2.CC_STAT_AREA]
    small = area < max(12, mask.size * 0.0004)
    thick = np.zeros(count)
    np.maximum.at(thick, label.ravel(), cv2.distanceTransform(mask, cv2.DIST_L2, 3).ravel())
    small |= (thick <= 2.5) & (area < 0.03 * area[1:].max(initial=0))        # a sliver along the edge of furniture
    small[0] = True
    return ~small[label]


def edges(mask):
    """First and last covered column of each row; an empty row gives (width, -1)."""
    width = mask.shape[1]
    covered = mask.any(1)
    start = np.where(covered, mask.argmax(1), width)
    end = np.where(covered, width - 1 - mask[:, ::-1].argmax(1), -1)
    return start, end


def widest(values, reach, pick):
    """The largest or smallest value of each row over the frames nearby."""
    if not reach:
        return values
    padded = np.pad(values, ((reach, reach), (0, 0)), mode="edge")
    return pick(np.lib.stride_tricks.sliding_window_view(padded, 2 * reach + 1, axis=0), axis=-1)


def paths(low, high, mismatch):
    """One join per frame: the cheapest way from top to bottom, staying from low to high in each row."""
    count, height = low.shape
    width = mismatch.shape[1]
    column = np.arange(width, dtype=np.float32)
    steps = np.arange(-LEAN, LEAN + 1)
    joins = np.empty((count, height), np.int32)
    for begin in range(0, count, 64):
        lows, highs = low[begin:begin + 64, :, None], high[begin:begin + 64, :, None]
        best, back = None, []
        for row in range(height):
            cost = 20 * (np.maximum(lows[:, row] - column, 0) + np.maximum(column - highs[:, row], 0)) + mismatch[row]
            room = np.maximum(highs[:, row] - lows[:, row], 1)
            cost = cost + 0.3 * np.abs(2 * column - lows[:, row] - highs[:, row]) / room      # keep clear of both
            if best is not None:
                around = np.pad(best, ((0, 0), (LEAN, LEAN)), constant_values=np.inf)
                options = np.stack([around[:, LEAN + s:LEAN + s + width] + 0.15 * abs(int(s)) for s in steps])
                choice = options.argmin(0)
                back.append(choice.astype(np.int8))
                cost = cost + np.take_along_axis(options, choice[None], 0)[0]
            best = cost.astype(np.float32)
        here = best.argmin(1)
        rows = np.arange(len(here))
        for row in range(height - 1, -1, -1):
            joins[begin:begin + 64, row] = here
            if row:
                here = here + steps[back[row - 1][rows, here]]
    return joins


def touched(joins, left_end, right_start):
    """Share of the rows in each frame where the join runs through somebody."""
    return ((joins <= left_end) | (joins >= right_start)).mean(1)


def find_joins(left_end, right_start, mismatch, clear, fps):
    """The calmest join that keeps clear of both people: one for the whole shot if possible, otherwise a moving one.

    A moving join is planned on everybody's reach over the frames nearby and then averaged over the same frames.
    Every plan in that average is clear of the people in the frame it is used for, so the average is as well.
    """
    count, width = len(left_end), mismatch.shape[1]
    low, high = left_end + 1 + clear, right_start - 1 - clear
    still = paths(low.max(0)[None], high.min(0)[None], mismatch)
    joins = np.repeat(still, count, 0).astype(np.float32)
    if not touched(joins, left_end, right_start).any():
        return joins, False
    for seconds in CALM:
        reach = min(round(seconds * fps), count - 1)
        plan = paths(widest(low, reach, np.max), widest(high, reach, np.min), mismatch).astype(np.float32)
        if reach:
            padded = np.pad(plan, ((reach, reach), (0, 0)), mode="edge")
            total = np.cumsum(np.concatenate([np.zeros((1, plan.shape[1])), padded]), 0)
            plan = ((total[2 * reach + 1:] - total[:-2 * reach - 1]) / (2 * reach + 1)).astype(np.float32)
        joins = plan.clip(0, width - 1)
        if not (touched(joins, left_end, right_start) > 0.01).any():
            break
    return joins, True


def moments(flags, fps):
    """Runs of marked frames as [start, end] in seconds."""
    marked = np.flatnonzero(np.diff(np.concatenate([[0], np.asarray(flags, np.int8), [0]])))
    return [[round(float(a) / fps, 2), round(float(b) / fps, 2)] for a, b in zip(marked[::2], marked[1::2])]


def blend(left, right, join, softness):
    """The left picture up to the join and the right one after it, mixed over a few columns."""
    height, width = left.shape[:2]
    small = np.linspace(0, len(join) - 1, height)
    line = np.interp(small, np.arange(len(join)), join)[:, None]
    column = np.arange(width, dtype=np.float32) + 0.5
    share = np.clip((column - line) / max(softness, 1) + 0.5, 0, 1).astype(np.float32)[..., None]
    share = share * share * (3 - 2 * share)
    return np.rint(left + share * (right.astype(np.float32) - left)).astype(np.uint8)


def has_sound(path):
    about = subprocess.run([ffmpeg(), "-hide_banner", "-i", path], capture_output=True, text=True, encoding="utf-8",
                           errors="replace").stderr
    return "Audio:" in about


def mix_sound(takes, choice, seconds, work):
    """The chosen sound, cut to the shared stretch. The encoder copies it from this file."""
    heard = [(path, start) for name, path, start in takes if choice in ("both", name) and has_sound(path)]
    out = os.path.join(work, "sound.mkv")
    if not heard:
        args = ["-f", "lavfi", "-i", "color=size=16x16:duration=0.1", "-c:v", "ffv1", out]
    else:
        args = [part for path, _ in heard for part in ("-i", path)]
        cuts = [f"[{i}:a:0]aresample=48000:async=1:first_pts=0,aformat=channel_layouts=stereo,"
                f"atrim=start={start:.6f},asetpts=PTS-STARTPTS,apad,atrim=duration={seconds:.6f}[a{i}]"
                for i, (_, start) in enumerate(heard)]
        names = "".join(f"[a{i}]" for i in range(len(heard)))
        join = f"{names}amix=inputs={len(heard)}:normalize=0,alimiter=limit=0.97:level=0[out]"
        args += ["-filter_complex", ";".join([*cuts, join]), "-map", "[out]", "-c:a", "pcm_s16le", out]
    result = subprocess.run([ffmpeg(), "-y", "-v", "error", *args], capture_output=True)
    if result.returncode:
        raise RuntimeError("the sound could not be mixed: " + result.stderr.decode("utf-8", "replace")[-200:])
    return out


def reach_of(clip, start, count, prepare, scene, limit):
    """For every frame, the first and last column a person covers in each row."""
    found = []
    with closing(stretch(clip, start, count)) as frames:
        for frame in frames:
            found.append(edges(person(prepare(shrink(frame, LOOK_SIDE)), scene, limit)))
    starts, ends = zip(*found)
    return np.stack(starts), np.stack(ends)


def combine(path, second_path, settings, out_dir):
    first, second = Clip(path), Clip(second_path)
    if first.size != second.size:
        raise Unsuitable("the two takes have different picture sizes", "export both takes at the same size")
    width, height = first.size
    if min(first.size) < 64 or width * height > MAX_PIXELS:
        raise Unsuitable("the pictures are too small or too large", "use takes from 64 pixels a side up to 4K")
    second.fps = first.fps                      # the second take is read at the first one's rate
    late = round(settings["offset"] * first.fps)
    starts = max(0, late), max(0, -late)
    lengths = [length(clip, start) for clip, start in zip((first, second), starts)]
    count = min(lengths)
    if count < FEWEST:
        raise Unsuitable("the takes share fewer than five frames", "use a smaller offset or longer takes")
    if count > MAX_FRAMES or (count - 1) / first.fps >= MAX_SECONDS:
        raise Unsuitable("the takes share more than 60 seconds or 1,800 frames", "trim both takes first")

    threads = cv2.getNumThreads()
    cv2.setNumThreads(1)                        # the same input must always give the same join
    try:
        return assemble((first, second), (path, second_path), starts, count, settings, out_dir)
    finally:
        cv2.setNumThreads(threads)


def assemble(clips, sources, starts, count, settings, out_dir):
    width, height = clips[0].size
    fps = clips[0].fps
    one, two = (Take(clip, start, count, name) for clip, start, name in zip(clips, starts, ("first", "second")))
    move, away, known = line_up(one.usual, two.usual)
    if away < 0.15:
        move = np.eye(3)
    plate, busy = moved(two.usual, move), moved(two.busy, move)
    gain, offset = light_between(one.usual, plate)       # needed to tell people from light, whatever is shown
    table = np.rint(np.arange(256)[:, None] * gain + offset).clip(0, 255).astype(np.uint8)[None]
    plate = relit(plate, table)
    if not settings["match_light"]:
        gain = np.ones(3)

    looks = [shrink(p, LOOK_SIDE) for p in (one.usual, plate)]
    size = looks[0].shape[1::-1]
    small_move = scaled(move, size[0] / plate.shape[1])
    inside = filmed(size, small_move)
    looks[1] = np.where(inside[..., None], looks[1], looks[0])
    calm = np.abs(looks[0].astype(np.float32) - looks[1]).max(2)
    limit = float(np.clip(4 * np.median(calm), LEAST_DIFFERENT, 40))
    scene, same = empty_scene(*looks, *(cv2.resize(b, size, interpolation=cv2.INTER_AREA) for b in (one.busy, busy)), limit)
    if same < (0.4 if known else 0.7):
        raise Unsuitable("the two takes do not show the same place",
                         "use two takes from one camera position with the same light")

    slope = cv2.morphologyEx(cv2.GaussianBlur(scene, (0, 0), 1.5), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).max(2)
    limit = limit + 0.4 * slope                 # strong edges differ more when the takes are a fraction of a pixel apart

    def second_view(small):
        return np.where(inside[..., None], relit(moved(small, small_move), table), scene)

    first_start, first_end = reach_of(clips[0], starts[0], count, lambda p: p, scene, limit)
    second_start, second_end = reach_of(clips[1], starts[1], count, second_view, scene, limit)
    for name, end in (("first", first_end), ("second", second_end)):
        if (end >= 0).any(1).mean() < 0.02:
            raise Unsuitable(f"nobody was found in the {name} take", "use takes with one person or object in each")

    sides = settings["sides"]
    if sides == "auto":
        blocked = [np.maximum(end - start + 1, 0).sum() for end, start in
                   ((first_end, second_start), (second_end, first_start))]
        sides = "first-left" if blocked[0] <= blocked[1] else "first-right"
    swap = sides == "first-right"
    left_end, right_start = (second_end, first_start) if swap else (first_end, second_start)

    ratio = width / size[0]
    softness = settings["softness"] / 100 * width
    if settings["join_at"] > 0:
        joins, moving = np.full(left_end.shape, settings["join_at"] * size[0], np.float32), False
    else:
        mismatch = cv2.GaussianBlur(cv2.absdiff(*looks), (0, 0), 1).max(2).astype(np.float32) / 10
        joins, moving = find_joins(left_end, right_start, mismatch, int(np.ceil(softness / ratio / 2)) + 1, fps)
    crossing = touched(joins, left_end, right_start) > 0.01
    if crossing.any() and settings["join_at"] == 0:
        spans = moments(crossing, fps)
        listed = ", ".join(f"{a:.2f}-{b:.2f} s" for a, b in spans[:6]) + (" and more" if len(spans) > 6 else "")
        raise Unsuitable(f"the two people meet or cross at {listed}",
                         "trim the takes, change 'offset' so they pass at different times, or set 'join_at' yourself")

    def pictures():
        full = scaled(move, width / plate.shape[1])
        still = np.array_equal(move, np.eye(3))
        with closing(stretch(clips[0], starts[0], count)) as a, closing(stretch(clips[1], starts[1], count)) as b:
            for one_frame, two_frame, join in zip(a, b, joins):
                two_frame = two_frame if still else moved(two_frame, full)
                if settings["match_light"]:
                    two_frame = relit(two_frame, table)
                pair = (two_frame, one_frame) if swap else (one_frame, two_frame)
                yield blend(*pair, (join + 0.5) * ratio, softness)

    report = {"frame_count": count, "sides": sides, "camera_shift_pixels": round(away * width / plate.shape[1], 2),
              "light_gain": [round(float(g), 3) for g in gain[::-1]], "moving_join": moving,
              "join_range": [round(float(joins.min()) / size[0], 3), round(float(joins.max()) / size[0], 3)],
              "touched_moments": moments(crossing, fps)}
    with tempfile.TemporaryDirectory(dir=out_dir) as work:
        sound = mix_sound([(name, source, start / fps) for name, source, start in zip(("first", "second"), sources, starts)],
                          settings["sound"], count / fps, work)
        video = encode(clips[0], sound, pictures(), count, work, out_dir)
    report_path = os.path.join(out_dir, "twin-takes.json")
    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
    return {"video": video, "report": {"path": report_path, "format": "json", "props": report}}
