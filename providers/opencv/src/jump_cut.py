"""Hide the jump where a piece was cut out of one shot.

Around the cut, every picture is drawn part of the way between the two sides: what is in both moves from its place in
one to its place in the other, and the colours change over in the middle. Before the cut the speaker goes on moving and
heads for the first picture after it; after the cut they come from the last picture before it. The number of pictures
stays the same, so the sound stays in step.
"""
import json
import os
import re
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import cv2
import numpy as np

from motion_blur import Landing, Seen, fetch, grid
from surface import Clip, encode

LOOK = 160               # longest side of the pictures in which cuts are searched
NEAR = 4                 # pictures on each side that a jump is compared with
JUMP = 2.5               # a jump changes the picture this many times as much as any picture near it
LEAST = 1.0              # and by at least this many grey levels on average
AGREE = 1.5              # pixels by which the movement there and back may differ
FOUND = .4               # share of the picture that must be found again on the other side of the cut
UNLIKE = 25              # grey levels by which it may still differ after following the movement
SWAP = .3, .7            # colours change over between these parts of the way


class Unsuitable(Exception):
    pass


class BadTimes(Exception):
    pass


def tiny(picture):
    height, width = picture.shape[:2]
    share = min(1.0, LOOK / max(height, width))
    size = max(8, round(width * share)), max(8, round(height * share))
    return cv2.cvtColor(cv2.resize(picture, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)


def jumps(changes):
    """Numbers of the pictures right after a jump. changes[i] is how much picture i + 1 differs from picture i."""
    found = []
    for i, change in enumerate(changes):
        around = changes[max(0, i - NEAR):i] + changes[i + 1:i + 1 + NEAR]
        if around and change >= LEAST and change > JUMP * max(around):
            found.append(i + 1)
    return found


def read_times(text, fps, count):
    """The picture each given time falls on, for times in seconds."""
    parts = [part for part in re.split(r"[,;\s]+", text.strip()) if part]
    found = set()
    for part in parts:
        try:
            at = float(part)
        except ValueError:
            raise BadTimes(f"'{part}' is not a time in seconds") from None
        number = round(at * fps) if np.isfinite(at) else -1
        if not 1 <= number < count:
            raise BadTimes(f"there is no cut at {part}: the video runs from 0 to {count / fps:.2f} seconds")
        found.add(number)
    return sorted(found)


def nearest(number, changes):
    """A time read off a player is a little off, so take the closest big change within two pictures of it."""
    close = range(max(1, number - 2), min(len(changes), number + 2) + 1)
    big = max(changes[i - 1] for i in close) / 2
    return min((i for i in close if changes[i - 1] >= big), key=lambda i: (abs(i - number), -changes[i - 1]))


class Match:
    """Where everything in one picture is in the other, both ways, and how far that can be trusted."""

    def __init__(self, first, second, finder, start=None):
        self.there = finder.calc(first.grey, second.grey, None if start is None else start.there.copy())
        self.back = finder.calc(second.grey, first.grey, None if start is None else start.back.copy())
        places = grid(first.grey.shape)
        self.there_off = np.linalg.norm(self.there + fetch(self.back, places + self.there), axis=2)
        self.back_off = np.linalg.norm(self.back + fetch(self.there, places + self.back), axis=2)

        self.left = float(cv2.absdiff(first.grey, fetch(second.grey, places + self.there)).mean())

    def same_shot(self):
        found = min((self.there_off < AGREE).mean(), (self.back_off < AGREE).mean())
        return bool(found >= FOUND and self.left <= UNLIKE)         # two plain pictures agree on any movement


def smooth(part):
    part = np.clip(part, 0, 1)
    return part * part * (3 - 2 * part)


def carried(picture, landing, part, places, scale):
    """The picture with everything moved `part` of its way, and where something landed."""
    height, width = places.shape[:2]
    moved, hit = landing.at(part)
    moved = cv2.resize(moved * (scale * -part), (width, height), interpolation=cv2.INTER_LINEAR)
    drawn = cv2.remap(picture, cv2.add(places, moved), None, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return drawn.astype(np.float32), cv2.resize(hit, (width, height), interpolation=cv2.INTER_LINEAR)[..., None]


def between(first, second, match, part, places):
    """The picture `part` of the way from the first to the second."""
    height, width = places.shape[:2]
    scale = np.float32([width / first.grey.shape[1], height / first.grey.shape[0]])
    one, one_hit = carried(first.picture, Landing(match.there, match.there_off), part, places, scale)
    two, two_hit = carried(second.picture, Landing(match.back, match.back_off), 1 - part, places, scale)
    share = float(smooth((part - SWAP[0]) / (SWAP[1] - SWAP[0])))
    # A place only one side can show comes from that side. The small share keeps places that neither can show defined.
    one_hit, two_hit = (1 - share) * one_hit + .001 * (1 - share), share * two_hit + .001 * share
    bare = one_hit + two_hit < .02
    one_hit, two_hit = np.where(bare, 1 - share, one_hit), np.where(bare, share, two_hit)
    return np.rint(np.clip((one * one_hit + two * two_hit) / (one_hit + two_hit), 0, 255)).astype(np.uint8)


def spans(cuts, count, half):
    """{cut: pictures to redraw on each side}, so that two cuts never reach for the same picture."""
    edges = [0, *cuts, count]
    return {cut: max(1, min(half, (cut - before) // (1 if before == 0 else 2), (after - cut) // (1 if after == count else 2)))
            for before, cut, after in zip(edges, edges[1:], edges[2:])}


def across(before, after, finder, pool, places):
    """The pictures before and after a cut, redrawn. The last of `before` and the first of `after` meet at the cut."""
    total = len(before) + len(after)
    left, right = [Seen(p) for p in before], [Seen(p) for p in after]
    middle = Match(left[-1], right[0], finder)
    pairs, match = [None] * total, middle
    for i in range(len(left) - 1, -1, -1):          # outwards from the cut, each search starting from the last answer
        match = middle if i == len(left) - 1 else Match(left[i], right[0], finder, match)
        pairs[i] = left[i], right[0], match
    match = middle
    for i, picture in enumerate(right):
        match = middle if i == 0 else Match(left[-1], picture, finder, match)
        pairs[len(left) + i] = left[-1], picture, match
    return pool.map(lambda job: between(*job[1], float(smooth((job[0] + .5) / total)), places), enumerate(pairs))


def render(clip, reach, pool):
    """Every picture of the clip, with those within reach[cut] of a cut redrawn."""
    finder = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    places = grid(clip.size[::-1])
    cuts, held, number = sorted(reach), [], 0
    with closing(iter(clip)) as pictures:
        for picture in pictures:
            if not cuts:
                yield picture
            else:
                held.append(picture)
                cut, half = cuts[0], reach[cuts[0]]
                if number < cut - half:
                    yield held.pop()
                elif number == cut + half - 1:
                    yield from across(held[:half], held[half:], finder, pool, places)
                    held, cuts = [], cuts[1:]
            number += 1


def hide(path, settings, out_dir):
    clip = Clip(path)
    finder = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    changes, last, count = [], None, 0
    for picture in clip:
        now = tiny(picture)
        if last is not None:
            changes.append(float(cv2.absdiff(last, now).mean()))
        last, count = now, count + 1
    given = read_times(str(settings.get("cuts") or ""), clip.fps, count)
    cuts = sorted({nearest(number, changes) for number in given}) if given else jumps(changes)
    if any(after - before < 2 for before, after in zip(cuts, cuts[1:])):
        raise BadTimes("two cuts need at least two frames between them")
    if not cuts:
        raise Unsuitable("no jump cut was found in this video")
    alike, wanted, last = {}, set(cuts), None
    for number, picture in enumerate(clip):
        if number in wanted:
            alike[number] = Match(Seen(last), Seen(picture), finder).same_shot()
        last = picture if number + 1 in wanted else None
    kept = [cut for cut in cuts if not alike[cut]]
    hidden = [cut for cut in cuts if cut not in kept]
    if given and kept or not hidden:
        raise Unsuitable("the pictures on both sides of the cut at "
                         f"{', '.join(f'{cut / clip.fps:.2f}' for cut in kept)} seconds are too different to join")
    half = max(1, round(float(settings.get("duration", .3)) * clip.fps / 2))
    reach = {cut: size for cut, size in spans(cuts, count, half).items() if cut in hidden}
    with tempfile.TemporaryDirectory(dir=out_dir) as tmp, ThreadPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
        video = encode(clip, path, render(clip, reach, pool), count, tmp, out_dir)
    report = {"hidden": [{"at": round(cut / clip.fps, 3), "start": round((cut - reach[cut]) / clip.fps, 3),
                          "end": round((cut + reach[cut]) / clip.fps, 3)} for cut in hidden],
              "left": [round(cut / clip.fps, 3) for cut in kept]}
    report_path = os.path.join(out_dir, "cuts.json")
    with open(report_path, "w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    return {"video": video, "report": {"path": report_path, "format": "json", "props": report}}
