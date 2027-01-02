"""A video of people becomes a motion file (BVH) for each of them."""
import json
import math
import os
import sys
import zipfile

import numpy as np

import capture_follow as follow
import capture_look as look
import capture_pair as pair
import capture_solve as solve

SECOND_STARTS = 30          # most seconds between the starts of the two videos
MISFIT = 0.21               # metres by which two views of the same movement differ at most
CARRIED = 0.02              # a picture that moves by more than this part of its width is from a moving camera
PARTS = {"left arm": (13, 15), "right arm": (14, 16), "left leg": (25, 27), "right leg": (26, 28)}


class Unsuitable(Exception):
    """This video cannot give a movement; the second value says what to do."""


class View:
    """What one camera saw."""

    def __init__(self, path, networks, settings, what="the video"):
        try:
            self.film = follow.follow(path, networks, settings)
        except follow.Unsuitable as exc:
            raise Unsuitable(f"{what}: {exc}" if what != "the video" else str(exc),
                             "use a video in which the whole person can be seen clearly, or choose the part with 'start' and 'end'") from exc
        size, moves = self.film["size"], self.film["background"]
        self.focal = max(size) / 2 / math.tan(math.radians(settings.get("view_angle", 65)) / 2)
        corners = np.array([[0, 0, 1], [size[0], 0, 1], [0, size[1], 1], [size[0], size[1], 1.0]])
        moved = corners @ moves.transpose(0, 2, 1)
        self.moving = bool(np.abs(moved[..., :2] / moved[..., 2:] - corners[:, :2]).max(axis=(1, 2)).max() > CARRIED * max(size))
        if not self.moving:
            self.film["background"] = np.broadcast_to(np.eye(3), moves.shape)
        self.turns = solve.camera_turns(self.film["background"], size, self.focal)
        seen = [number for track in self.film["tracks"] for number in track.seen_in]
        self.span = self.film["times"][min(seen)], self.film["times"][max(seen)]

    def people(self, times, fps):
        return [solve.Seen(track, self.film, times, self.focal, self.turns, fps) for track in self.film["tracks"]]


def _times(view, fps):
    first, last = view.span
    return first + np.arange(max(2, int(round((last - first) * fps)) + 1)) / fps


def _second_view(view, people, other, fps):
    """Add what the second camera saw. Returns what the report says about it."""
    others = other.people(_times(other, fps), fps)
    fits = []
    for a, one in enumerate(people):
        for b, two in enumerate(others):
            try:
                fits.append((pair.match(one, two, fps, SECOND_STARTS), a, b))
            except pair.Unsuitable as exc:
                raise Unsuitable(str(exc), "film at least three seconds with both cameras") from exc
    fits.sort(key=lambda fit: fit[0][3])
    (shift, turned, angle, off), a, b = fits[0]
    if off > MISFIT:
        raise Unsuitable("the second video does not show the same movement as the first",
                         "film the same moment with both cameras, with the whole person in both videos, or leave out 'second'")
    if abs(angle) < pair.LEAST_ANGLE or abs(angle) > 180 - pair.LEAST_ANGLE:
        raise Unsuitable(f"both cameras look from nearly the same line ({abs(angle):.0f} degrees apart)",
                         "put the second camera further to the side; about 90 degrees is best")
    used, exact = {(a, b)}, False
    for fit, a2, b2 in fits[1:]:            # the others were filmed by the same two cameras
        if fit[3] <= MISFIT and abs(fit[0] - shift) <= 2 and all(a2 != x and b2 != y for x, y in used):
            used.add((a2, b2))
    for x, y in used:
        pair.join(people[x], others[y], shift, turned)
        if not view.moving and not other.moving:
            exact = pair.measure(people[x], others[y], shift, turned) or exact
    late = (_times(view, fps)[0] - _times(other, fps)[0]) + shift / fps
    return {"degrees_from_first": round(abs(angle)), "starts_seconds_later": round(-late, 2), "placed_precisely": bool(exact)}


def capture(path, settings, out_dir, second=None):
    networks = look.Networks(os.environ.get("CW_FILES_DIR") or os.path.join(sys.prefix, "files"))
    fps, fingers = settings.get("fps", 30), settings.get("fingers", True)
    view = View(path, networks, settings)
    times = _times(view, fps)
    people = view.people(times, fps)
    report = {"seconds": round(len(times) / fps, 2), "starts_at": round(float(settings.get("start", 0) + times[0]), 2), "fps": fps, "camera_moves": view.moving}
    if second:
        other = View(second, networks, dict(settings, start=0, end=0), "the second video")
        report["second_camera"] = _second_view(view, people, other, fps)
    calm = solve.Calm(fps, settings.get("smoothness", 0.5))
    movements = [solve.Movement(seen, calm, solve.upright(seen), settings.get("height", 170), fingers, view.moving, settings.get("steady_feet", True))
                 for seen in people]
    origin = movements[0].root[0] * (1, 0, 1)
    files, report["people"] = [], []
    for number, movement in enumerate(movements, 1):
        root = movement.root - origin
        if not settings.get("travel", True):
            root[:, [0, 2]] = 0
        files.append(bvh(movement.skeleton, movement.turns, root, fps))
        report["people"].append(describe(movement, number, fps))
    motion, everyone, notes = (os.path.join(out_dir, name) for name in ("motion.bvh", "everyone.zip", "report.json"))
    with open(motion, "w", encoding="ascii", newline="\n") as file:
        file.write(files[0])
    with zipfile.ZipFile(everyone, "w", zipfile.ZIP_DEFLATED) as file:
        for person, text in zip(report["people"], files):
            file.writestr(zipfile.ZipInfo(person["file"], (1980, 1, 1, 0, 0, 0)), text, zipfile.ZIP_DEFLATED)
    with open(notes, "w", encoding="utf-8", newline="\n") as file:
        json.dump(report, file, indent=2)
    return {"motion": {"path": motion, "props": {"frames": len(times), "fps": fps, "seconds": report["seconds"], "joints": len(movements[0].skeleton.names)}},
            "everyone": {"path": everyone, "props": {"people": len(files)}}, "report": {"path": notes, "props": {"people": len(files)}}}


def describe(movement, number, fps):
    """What is worth knowing about one person, above all the moments in which a part had to be guessed."""
    sure, guessed = movement.seen.sure, []
    for part, points in PARTS.items():
        for a, b in solve.spans(sure[:, list(points)].min(1) < solve.HIDDEN, max(2, round(0.25 * fps))):
            guessed.append({"part": part, "from": round(a / fps, 2), "to": round(b / fps, 2)})
    hands = np.mean([known > 0.5 for _, known in movement.seen.hands], axis=1)
    return {"file": f"person-{number}.bvh", "in_view": round(float(movement.seen.there.mean()), 2),
            "feet_on_the_floor": round(float(movement.stands.any(1).mean()), 2),
            "fingers_seen": {"left": round(float(hands[0]), 2), "right": round(float(hands[1]), 2)},
            "guessed": sorted(guessed, key=lambda item: item["from"])}


def angles(turns):
    """The turns as degrees around z, x and y, in the order in which BVH applies them, without jumps of a whole turn."""
    x = np.arcsin(turns[..., 2, 1].clip(-1, 1))
    z = np.arctan2(-turns[..., 0, 1], turns[..., 1, 1])
    y = np.arctan2(-turns[..., 2, 0], turns[..., 2, 2])
    return np.degrees(np.unwrap(np.stack([z, x, y], -1), axis=0))


def bvh(skeleton, turns, root, fps):
    """The motion file, in centimetres."""
    holders, lines = skeleton.holders, ["HIERARCHY"]
    order = []

    def write(number, depth):
        order.append(number)
        name, pad = skeleton.names[number], "\t" * depth
        offset = " ".join(f"{100 * v:.4f}" for v in skeleton.offsets[number])
        places = "6 Xposition Yposition Zposition" if depth == 0 else "3"
        lines.extend([f"{pad}{'JOINT' if depth else 'ROOT'} {name}", f"{pad}{{", f"{pad}\tOFFSET {offset}", f"{pad}\tCHANNELS {places} Zrotation Xrotation Yrotation"])
        for child in (n for n, holder in enumerate(holders) if holder == number):
            write(child, depth + 1)
        if name in skeleton.ends:
            end = " ".join(f"{100 * v:.4f}" for v in skeleton.ends[name])
            lines.extend([f"{pad}\tEnd Site", f"{pad}\t{{", f"{pad}\t\tOFFSET {end}", f"{pad}\t}}"])
        lines.append(f"{pad}}}")

    write(0, 0)
    values = [100 * root]
    for number in order:
        own = turns[:, number]
        values.append(angles(own if holders[number] < 0 else turns[:, holders[number]].transpose(0, 2, 1) @ own))
    lines.extend(["MOTION", f"Frames: {len(root)}", f"Frame Time: {1 / fps:.8f}"])
    table = np.concatenate(values, 1).round(4) + 0.0
    lines.extend(" ".join(f"{v:.4f}" for v in row) for row in table)
    return "\n".join(lines) + "\n"
