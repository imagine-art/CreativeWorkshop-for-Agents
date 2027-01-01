"""Find places where part of a picture changes at once in a way that movement does not explain.

Each frame is redrawn from its neighbour along the motion between them. What that cannot draw, and any movement that
does not fit the movement before and after it, counts only when it is sudden: something fast leaves the same kind of
trace in every frame it crosses, a glitch leaves it in one.
"""
import json
import math
import os
import re
import subprocess
import tempfile
from collections import deque
from contextlib import closing
from dataclasses import dataclass, field

import cv2
import numpy as np
from surface import Clip, DecodeError, ffmpeg

SIDE = 480             # frames are compared at this size
CLOSE_UP = 960         # and shown in the overview from this size
TILE = 6               # pixels on the side of the squares in which they are compared
LONGEST = 600          # seconds
AROUND = 4             # steps before and after that show whether a change is sudden
WHOLE = 0.55           # share of the picture that changes at a cut
BRIEF = 6              # frames after which something that went away again no longer counts as a flash
ROWS = 12              # findings in the overview


class Unsuitable(Exception):
    pass


@dataclass(eq=False)
class Step:
    """What changed between the frame before `number` and that frame, in squares; 1 is just enough to count."""
    number: int
    before: np.ndarray
    after: np.ndarray
    there: np.ndarray            # where each point of the frame before went
    back: np.ndarray             # where each point of this frame came from
    unlike: np.ndarray           # what movement does not explain
    visible: np.ndarray          # what changed at all
    odd: np.ndarray = None       # movement that fits neither the step before nor the one after
    cut: bool = False

    @property
    def strength(self):
        return self.unlike if self.odd is None else np.maximum(self.unlike, self.odd)


@dataclass(eq=False)
class Finding:
    first: int                   # the first frame that differs
    last: int                    # the last one, or the same as first when the change stays
    kind: str
    box: tuple                   # squares: left, top, right, bottom
    area: float
    contrast: float
    places: np.ndarray = field(repr=False, default=None)
    stays: bool = True
    severity: int = 0


def frames(clip, side, times=None):
    """Every stored frame, none added or dropped. The time of each goes into `times` when all have been read."""
    scale = side / max(clip.display_width, clip.size[1])
    width, height = max(16, round(clip.display_width * scale)), max(16, round(clip.size[1] * scale))
    size = width * height * 3
    with tempfile.TemporaryDirectory() as folder, open(os.path.join(folder, "log"), "w+b") as log:
        # The clock is written to a file in the working folder, so that no path has to be escaped in a filter.
        args = [ffmpeg(), "-v", "error", "-xerror", "-abort_on", "empty_output", "-i", os.path.abspath(clip.path),
                "-map", "0:v:0", "-vf", f"scale={width}:{height}:flags=area+accurate_rnd+full_chroma_int,setsar=1,"
                "metadata=add:key=seen:value=1,metadata=print:file=clock", "-fps_mode", "passthrough",
                "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
        with subprocess.Popen(args, stdout=subprocess.PIPE, stderr=log, cwd=folder) as process:
            try:
                while raw := process.stdout.read(size):
                    if len(raw) != size:
                        raise DecodeError("the video ended in the middle of a frame")
                    yield np.frombuffer(raw, np.uint8).reshape(height, width, 3)
                failed = process.wait()
                log.seek(0)
                if failed or b"ended prematurely" in log.read():
                    raise DecodeError("the video is damaged or incomplete")
                if times is not None:
                    with open(os.path.join(folder, "clock"), encoding="ascii", errors="replace") as clock:
                        times += [float(t) for t in re.findall(r"pts_time:(-?[\d.]+)", clock.read())]
            finally:
                if process.poll() is None:
                    process.kill()


def tiles(values, how=cv2.INTER_AREA):
    height, width = values.shape[:2]
    return cv2.resize(values.astype(np.float32), (max(1, width // TILE), max(1, height // TILE)), interpolation=how)


def outside(picture, other):
    """How far each pixel is from anything the other picture has within one pixel of that place."""
    near = np.ones((3, 3), np.uint8)
    return cv2.max(cv2.subtract(cv2.erode(other, near), picture),
                   cv2.subtract(picture, cv2.dilate(other, near))).max(2)


def grid(shape):
    y, x = np.mgrid[0:shape[0], 0:shape[1]].astype(np.float32)
    return x, y


def along(values, flow):
    """The values at the place each point moves to."""
    x, y = grid(flow.shape[:2])
    return cv2.remap(values, x + flow[..., 0], y + flow[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def beyond(flow):
    """Where the movement leads out of the picture, or within two pixels of its edge."""
    (x, y), (height, width) = grid(flow.shape[:2]), flow.shape[:2]
    x, y = x + flow[..., 0], y + flow[..., 1]
    return (x < 2) | (y < 2) | (x > width - 3) | (y > height - 3)


class Search:
    """Give it every frame in order, then call done()."""

    def __init__(self, sensitivity, minimum_area, ignore_cuts):
        self.level = 30 - 24 * sensitivity                     # grey levels
        self.reach = SIDE * (0.018 - 0.012 * sensitivity)      # pixels
        self.sudden = 0.06 + 0.2 * sensitivity                 # share of the change its surroundings in time may also have
        self.least, self.ignore_cuts = minimum_area, ignore_cuts
        self.flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        self.past, self.count = None, 0
        self.steps, self.at = deque(), 0                       # steps in memory, and which one is judged next
        self.open, self.found, self.cuts = [], [], []

    def add(self, picture):
        self.shape = max(1, picture.shape[0] // TILE), max(1, picture.shape[1] // TILE)
        picture = cv2.GaussianBlur(picture, (0, 0), 1)
        if self.past is not None:
            self.steps.append(self._compare(self.count, self.past, picture))
            if len(self.steps) > 1:
                self._movement(self.steps[-3] if len(self.steps) > 2 else None, self.steps[-2], self.steps[-1])
            if len(self.steps) - self.at > AROUND + 1:
                self._next()
        self.past = picture
        self.count += 1

    def _compare(self, number, before, after):
        grey = [cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY) for picture in (before, after)]
        there, back = self.flow.calc(*grey, None), self.flow.calc(*grey[::-1], None)
        new, lost = outside(after, before), outside(before, after)
        visible = tiles(cv2.max(new, lost))
        new = cv2.min(new, outside(after, along(before, back)))
        lost = cv2.min(lost, outside(before, along(after, there)))
        # What comes in or goes out at the edges was never in the other picture.
        new[beyond(back)] = 0
        lost[beyond(there)] = 0
        unlike = tiles(cv2.max(new, lost)) / self.level
        step = Step(number, before, after, there, back, unlike, visible)
        step.cut = bool((unlike > 1).mean() > WHOLE)
        return step

    def _movement(self, last, step, following):
        """Mark movement in `step` that fits neither its past nor its future."""
        if last is None or last.cut or step.cut or following.cut:
            return
        # Both neighbours are read where the same point is at that moment, so a passing object is compared with itself.
        gone = np.linalg.norm(step.there + last.back, axis=2)
        coming = np.linalg.norm(step.there - along(following.there, step.there), axis=2)
        usual = np.maximum(np.linalg.norm(last.back, axis=2),
                           np.linalg.norm(along(following.there, step.there), axis=2))
        odd = tiles(np.minimum(gone, coming) / (self.reach + 0.6 * usual))
        step.odd = np.where(step.visible > self.level, odd, 0)

    def _next(self):
        step = self.steps[self.at]
        if step.cut:
            self.cuts.append(step.number)
            self._note(Finding(step.number, step.number, "cut", (0, 0, *step.unlike.shape[::-1]), 1.0,
                               float(step.visible.mean()), step.unlike > 0), step)
        else:
            for finding in self._sudden(step):
                self._note(finding, step)
        self.at += 1
        if self.at > AROUND:
            self.steps.popleft()
            self.at -= 1

    def _sudden(self, step):
        strong = (step.strength > 1).astype(np.uint8)
        if not strong.any():
            return
        joined = cv2.morphologyEx(strong, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(joined, connectivity=8)
        for label in range(1, count):
            left, top, width, height, _ = (int(v) for v in stats[label])
            places = (labels == label) & (strong > 0)
            area = float(places.mean())
            if area < self.least:
                continue
            box = left, top, left + width, top + height
            own = float(np.where(places, step.strength, 0).sum())
            if self._usual(box, step, places, own) > self.sudden * own:
                continue
            if self._uncovered(step, places, box):
                continue
            moved = step.odd is not None and float(step.odd[places].mean()) > float(step.unlike[places].mean())
            yield Finding(step.number, step.number, "jump" if moved else self._kind(step, places), box, area,
                          float(step.visible[places].mean()), places)

    def _uncovered(self, step, places, box):
        """Is this a strip that something passing by has just covered or left, no wider than it moves in a frame?"""
        wide, high = 0.5 * (box[2] - box[0]) + 4, 0.5 * (box[3] - box[1]) + 4
        left, top = max(0, int(box[0] - wide)), max(0, int(box[1] - high))
        right, bottom = math.ceil(box[2] + wide), math.ceil(box[3] + high)
        inside = np.pad(places[top:bottom, left:right].astype(np.uint8), 1)
        thick = (2 * float(cv2.distanceTransform(inside, cv2.DIST_L2, 5).max()) - 1) * TILE
        beside = cv2.dilate(inside, np.ones((3, 3), np.uint8))[1:-1, 1:-1] == 0
        most = 0.0
        for flow in (step.there, step.back):
            near = tiles(flow)[top:bottom, left:right][beside]
            if len(near):
                most = max(most, float(np.percentile(np.linalg.norm(near - np.median(near, axis=0), axis=1), 90)))
        return thick < 1.25 * most + TILE

    def _usual(self, box, step, places, own):
        """How much of the same goes on around this place in the steps before and after."""
        most = 0.0
        for way in (-1, 1):
            seen = []
            for away in range(1, AROUND + 1):
                i = self.at + way * away
                if not 0 <= i < len(self.steps) or self.steps[i].cut:
                    break
                strength = self.steps[i].strength
                margin = [0.5 * (box[2] - box[0]) + 0.04 * SIDE / TILE * away,
                          0.5 * (box[3] - box[1]) + 0.04 * SIDE / TILE * away]
                left, top = (max(0, int(box[k] - margin[k])) for k in (0, 1))
                right, bottom = (math.ceil(box[k + 2] + margin[k]) for k in (0, 1))
                part = strength[top:bottom, left:right]
                seen.append((float(part[part > 1].sum()), self.steps[i]))
            if len(seen) < AROUND:
                # Near an end or a cut there are too few steps to outvote the other half of a flash, so it is left out.
                seen = [(much, other) for much, other in seen if much <= self.sudden * own or not self._same(
                    *((other.before, step.after) if way < 0 else (step.before, other.after)), places)]
            if seen:
                most = max(most, float(np.median([much for much, _ in seen])))
        return most

    def _kind(self, step, places):
        """Something appears when it stands out from what is around it more than what was there before."""
        size = step.before.shape[1], step.before.shape[0]
        inside = cv2.resize(places.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)
        wide = cv2.dilate(inside, np.ones((25, 25), np.uint8))
        ring = (wide > 0) & (cv2.dilate(inside, np.ones((9, 9), np.uint8)) == 0)
        if not ring.any():
            return "changes"
        apart = [float(np.linalg.norm(picture[inside > 0].astype(np.float32).mean(0) - picture[ring].mean(0)))
                 for picture in (step.before, step.after)]
        if max(apart) < 8 or min(apart) > 0.5 * max(apart):
            return "changes"
        return "appears" if apart[1] > apart[0] else "vanishes"

    def _same(self, before, after, places):
        """Is there at these places again what was there before?"""
        now = tiles(cv2.min(outside(before, after), outside(after, before)))
        grey = [cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY) for picture in (before, after)]
        now = np.minimum(now, tiles(outside(after, along(before, self.flow.calc(*grey[::-1], None)))))
        return float((now[places] > self.level).mean()) < 0.3

    def _note(self, finding, step):
        """Join a change with the one that undoes it a few frames later."""
        self.open = [pair for pair in self.open if finding.first - pair[0].first <= BRIEF]
        for place, (other, before) in enumerate(self.open):
            shared = float((finding.places & other.places).mean())
            if shared < 0.5 * min(finding.area, other.area):
                continue
            places = finding.places | other.places
            if self._same(before, step.after, places):
                other.last, other.places, other.stays = finding.first - 1, places, False
                other.kind = "jump" if "jump" in (other.kind, finding.kind) else "flash"
                other.box = tuple(f(a, b) for f, a, b in zip((min, min, max, max), other.box, finding.box))
                other.area, other.contrast = float(places.mean()), max(other.contrast, finding.contrast)
                del self.open[place]
                self.cuts = [n for n in self.cuts if n not in (other.first, finding.first)]
                return
        self.found.append(finding)
        self.open.append((finding, step.before))

    def done(self, duration):
        while self.at < len(self.steps):
            self._next()
        kept = [f for f in self.found if f.kind != "cut" or not self.ignore_cuts]
        for finding in kept:
            seen = 1.0 if finding.stays else 0.7 + 0.3 * min(1, (finding.last - finding.first + 1) * duration / 0.1)
            part = min(1.0, finding.contrast / 90) * min(1.0, math.sqrt(finding.area / 0.12))
            finding.severity = max(1, round(100 * seen * math.sqrt(part)))
        return sorted(kept, key=lambda f: (-f.severity, f.first, f.box)), sorted(self.cuts)


def fit(picture, width, height):
    """The picture in the middle of a dark cell."""
    scale = min(width / picture.shape[1], height / picture.shape[0])
    size = max(1, round(picture.shape[1] * scale)), max(1, round(picture.shape[0] * scale))
    small = cv2.resize(picture, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    cell = np.full((height, width, 3), 28, np.uint8)
    left, top = (width - size[0]) // 2, (height - size[1]) // 2
    cell[top:top + size[1], left:left + size[0]] = small
    return cell


def clock(seconds):
    return f"{int(seconds // 60)}:{seconds % 60:06.3f}"


def overview(rows, pictures):
    """One line per finding: the whole frame with the place marked, then that place before, during and after."""
    font, white, soft = cv2.FONT_HERSHEY_SIMPLEX, (240, 240, 240), (165, 165, 165)
    label, wide, close, line = 170, 300, 170, 170
    width = label + wide + 3 * close + 5 * 10
    head = 34
    sheet = np.full((head + max(1, len(rows)) * (line + 10), width, 3), 28, np.uint8)
    if not rows:
        cv2.putText(sheet, "No sudden changes found", (20, head + line // 2), font, 0.8, white, 2, cv2.LINE_AA)
        return sheet
    for place, name in enumerate(("before", "changed", "after")):
        cv2.putText(sheet, name, (label + wide + 20 + place * (close + 10), 23), font, 0.5, soft, 1, cv2.LINE_AA)
    for number, row in enumerate(rows):
        top = head + number * (line + 10)
        for text, down, size, color in ((f"{number + 1}. {row['kind']}", 30, 0.6, white),
                                        (clock(row["time"]), 62, 0.55, white), (f"frame {row['frame']}", 88, 0.45, soft),
                                        (f"severity {row['severity']}", 112, 0.45, soft)):
            cv2.putText(sheet, text, (12, top + down), font, size, color, 1, cv2.LINE_AA)
        shown = [pictures.get(n) for n in (row["frame"] - 1, row["frame"], row["last_frame"] + 1)]
        shown = [shown[1] if picture is None else picture for picture in shown]
        height, across = shown[1].shape[:2]
        x, y, w, h = (round(v * s) for v, s in zip(row["box"], (across, height, across, height)))
        marked = shown[1].copy()
        thick = max(2, round(across / wide * 2))
        cv2.rectangle(marked, (x, y), (x + w, y + h), (0, 0, 0), thick * 2)
        cv2.rectangle(marked, (x, y), (x + w, y + h), (60, 220, 255), thick)
        sheet[top:top + line, label:label + wide] = fit(marked, wide, line)
        reach = max(w, h) * 0.75 + 0.02 * max(across, height)
        sides = [max(0, round(x + w / 2 - reach)), max(0, round(y + h / 2 - reach)),
                 round(x + w / 2 + reach), round(y + h / 2 + reach)]
        for place, picture in enumerate(shown):
            left = label + wide + 10 + place * (close + 10)
            sheet[top:top + line, left:left + close] = fit(picture[sides[1]:sides[3], sides[0]:sides[2]], close, line)
    return sheet


def analyze(path, settings, out_dir):
    clip = Clip(path)
    limit = int(settings.get("max_results", 20))
    search = Search(float(settings.get("sensitivity", 0.5)), float(settings.get("minimum_area", 0.003)),
                    bool(settings.get("ignore_cuts", True)))
    times = []
    with closing(frames(clip, SIDE, times)) as pictures:
        for picture in pictures:
            search.add(picture)
            if search.count > LONGEST * min(120.0, max(1.0, clip.fps)) + 1:
                raise Unsuitable(f"the video is longer than {LONGEST // 60} minutes")
    if len(times) != search.count:
        raise DecodeError("the frames of this video have no clock")
    if len(times) < 2:
        raise Unsuitable("the video has only one frame, so nothing can change in it")
    times = [moment - times[0] for moment in times]
    usual = float(np.median(np.diff(times)))
    found, cuts = search.done(usual)
    height, width = search.shape
    rows = []
    for finding in found[:limit]:
        left, top, right, bottom = finding.box
        end = finding.last + 1
        rows.append({
            "kind": finding.kind, "severity": finding.severity,
            "time": round(times[finding.first], 3), "frame": finding.first, "last_frame": finding.last,
            "until": None if finding.stays else round(times[end] if end < len(times) else times[-1] + usual, 3),
            "box": [round(left / width, 4), round(top / height, 4),
                    round((right - left) / width, 4), round((bottom - top) / height, 4)],
            "area": round(finding.area, 4), "contrast": round(finding.contrast / 255, 3)})
    wanted = {n for row in rows[:ROWS] for n in (row["frame"] - 1, row["frame"], row["last_frame"] + 1)}
    pictures = {}
    if wanted:
        with closing(frames(clip, CLOSE_UP)) as again:
            for number, picture in enumerate(again):
                if number in wanted:
                    pictures[number] = picture
                if number >= max(wanted):
                    break
    report = {"version": 1, "frames": search.count, "duration": round(times[-1] + usual, 3),
              "width": clip.display_width, "height": clip.size[1], "found": len(found), "listed": len(rows),
              "box": ["x", "y", "width", "height"], "findings": rows,
              "cuts": [{"time": round(times[n], 3), "frame": n} for n in cuts]}
    out, sheet = os.path.join(out_dir, "glitches.json"), os.path.join(out_dir, "glitches.png")
    with open(out, "w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    image = overview(rows[:ROWS], pictures)
    with open(sheet, "wb") as stream:
        stream.write(cv2.imencode(".png", image)[1])
    return {"report": {"path": out, "format": "json", "props": {"found": len(found), "cuts": len(cuts)}},
            "overview": {"path": sheet, "format": "png", "props": {"width": image.shape[1], "height": image.shape[0]}}}
