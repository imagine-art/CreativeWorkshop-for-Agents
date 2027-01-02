"""Follows the people in a video from picture to picture, and how the camera itself turns."""
import math

import av
import cv2
import numpy as np

import capture_look as look

SIDE = 1920             # longer side in pixels at which the pictures are looked at
RATE = 30               # most pictures a second; more only takes longer
SPARE = 2               # people followed besides those that are asked for, as the one who matters may come later
LOOK_AGAIN = 0.4        # seconds between two searches for people who have just come in
CLEAR_HAND = 0.8        # how sure the network has to be of a hand; below that the fingers are often wrong
SMALLEST_HAND = 26      # pixels; fingers cannot be told in less
STILL = 0.4             # pixels of such a picture by which a camera that stands still may seem to move
BACKGROUND = 480        # longer side of the pictures in which the turning of the camera is measured


class Unsuitable(Exception):
    """This video cannot give a movement."""


class Unreadable(Exception):
    """This is no video."""


def pictures(path, start, end):
    """(seconds, picture) as shown, upright, at most RATE a second."""
    try:
        with av.open(path) as file:
            if not file.streams.video:
                raise Unreadable("there are no pictures in this file")
            stream = file.streams.video[0]
            stream.thread_type = "AUTO"
            first, due = None, 0.0
            for frame in file.decode(stream):
                if frame.time is None:
                    continue
                first = frame.time if first is None else first
                time = frame.time - first
                if end and time >= end:
                    break
                if time < start or time - start < due - 0.25 / RATE:
                    continue
                due = max(due + 1 / RATE, time - start + 0.5 / RATE)
                picture = frame.to_ndarray(format="rgb24")
                turns = round(frame.rotation / 90) % 4
                if turns:
                    picture = np.ascontiguousarray(np.rot90(picture, turns))
                scale = SIDE / max(picture.shape[:2])
                if scale < 1:
                    picture = cv2.resize(picture, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                yield time - start, picture
    except av.FFmpegError as exc:
        raise Unreadable(f"the video cannot be read: {exc.strerror or exc}") from exc


class Track:
    """One person: what was seen of them in each picture, by its number."""

    def __init__(self, area):
        self.area, self.seen_in, self.lost = area, {}, 0

    def weight(self):
        """How much of the video this person fills."""
        return sum(shot["side"] for shot in self.seen_in.values())


class Background:
    """How the picture as a whole moves, measured beside the people."""

    def __init__(self):
        self.last, self.total, self.moves = None, np.eye(3), []

    def add(self, picture, areas):
        scale = BACKGROUND / max(picture.shape[:2])
        grey = cv2.cvtColor(cv2.resize(picture, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
        free = np.full(grey.shape, 255, np.uint8)
        for area in areas:
            box = cv2.boxPoints(((area.x * scale, area.y * scale), (area.side * scale * 0.6, area.side * scale), math.degrees(area.angle)))
            cv2.fillConvexPoly(free, box.round().astype(np.int32), 0)
        move = self._between(self.last[0], grey, self.last[1] & free) if self.last else np.eye(3)
        if move is not None:            # else go on comparing with the same picture, so that tiny errors do not add up
            unit = np.diag([1 / scale, 1 / scale, 1])
            self.total = unit @ move @ np.linalg.inv(unit) @ self.total
            self.total /= self.total[2, 2]
            self.last = grey, free
        self.moves.append(self.total.copy())

    @staticmethod
    def _between(before, after, free):
        """The movement between two pictures, or None if most of the background has not moved."""
        spots = cv2.goodFeaturesToTrack(before, 300, 0.01, 8, mask=free)
        if spots is None or len(spots) < 12:
            return np.eye(3)
        there, ok, _ = cv2.calcOpticalFlowPyrLK(before, after, spots, None, winSize=(21, 21), maxLevel=3)
        back, ok2, _ = cv2.calcOpticalFlowPyrLK(after, before, there, None, winSize=(21, 21), maxLevel=3)
        good = (ok.ravel() == 1) & (ok2.ravel() == 1) & (np.abs(back - spots).max(axis=(1, 2)) < 0.5)
        if good.sum() < 12:
            return np.eye(3)
        if np.median(np.linalg.norm(there - spots, axis=2)[good]) < STILL:
            return None
        move, kept = cv2.findHomography(spots[good], there[good], cv2.RANSAC, 1.0, maxIters=500, confidence=0.995)
        if move is None or kept.sum() < 0.3 * good.sum():
            return np.eye(3)
        return move


def _search(networks, picture):
    """The people in the whole picture, and in squares of it, as the finder misses those who are small."""
    height, width = picture.shape[:2]
    found = networks.people(picture)
    short, long = sorted((height, width))
    steps = max(2, math.ceil(long / short * 1.5)) if long > 1.25 * short else 0
    for number in range(steps):
        corner = round((long - short) * number / (steps - 1))
        part = picture[:, corner:corner + short] if width > height else picture[corner:corner + short]
        for sure, area in networks.people(part):
            area.x, area.y = (area.x + corner, area.y) if width > height else (area.x, area.y + corner)
            if all(not _same(area, other) for _, other in found):
                found.append((sure, area))
    return sorted(found, key=lambda item: -item[1].side)


def _same(one, other):
    return math.hypot(one.x - other.x, one.y - other.y) < 0.3 * min(one.side, other.side) and 0.5 < one.side / other.side < 2


def _hands(networks, picture, points, seen):
    """For each side, 21 points and how sure they are, or None."""
    hands = []
    for side in (0, 1):
        area = look.hand_area(points, side)
        found = None
        if area.side >= 2 * SMALLEST_HAND and seen[look.WRISTS[side]] > 0.5:
            sure, placed = networks.hand(picture, area)
            if sure > 0.2:
                sure, placed = networks.hand(picture, look.closer_hand_area(placed))
                size = np.ptp(placed[:, :2], axis=0).max()
                near = np.linalg.norm(placed[0, :2] - points[look.WRISTS[side], :2]) < 0.35 * area.side
                if sure > CLEAR_HAND and near and size >= SMALLEST_HAND:
                    found = placed - placed[0], sure
        hands.append(found)
    return hands


def follow(path, networks, settings):
    """What was seen of the people who fill the most of the video: times, size, tracks and the movement of the picture."""
    start, end, count = settings.get("start", 0), settings.get("end", 0), settings.get("people", 1)
    fingers = settings.get("fingers", True)
    if end and end <= start:
        raise Unsuitable("'end' has to be later than 'start'")
    tracks, times, size, background, searched = [], [], None, Background(), -1e9
    for number, (time, picture) in enumerate(pictures(path, start, end)):
        times.append(time)
        size = picture.shape[1], picture.shape[0]
        alive = [track for track in tracks if not track.lost]
        for track in alive:
            _see(track, number, picture, networks)
        for one in alive:               # two that have slipped onto the same person
            for other in alive:
                if one is not other and not one.lost and not other.lost and _same(one.area, other.area) \
                        and len(one.seen_in) >= len(other.seen_in):
                    other.seen_in.pop(number, None)
                    other.lost = 1
        alive = [track for track in alive if not track.lost]
        missing = any(0 < track.lost < RATE for track in tracks)
        if time - searched >= LOOK_AGAIN or not alive or missing and number % 3 == 0:
            searched = time
            for _, area in _search(networks, picture):
                if len(alive) >= count + SPARE:
                    break
                if any(_same(area, track.area) for track in alive):
                    continue
                track = Track(area)
                _see(track, number, picture, networks, looks=2)
                if track.lost or any(_same(track.area, other.area) for other in alive):
                    continue
                known = _known(tracks, track, number)
                if known:
                    known.area, known.lost = track.area, 0
                    known.seen_in.update(track.seen_in)
                    track = known
                else:
                    tracks.append(track)
                alive.append(track)
        for track in tracks:
            track.lost += bool(track.lost)
        if fingers:
            for track in alive:
                shot = track.seen_in[number]
                shot["hands"] = _hands(networks, picture, shot["points"], shot["seen"])
        background.add(picture, [track.area for track in alive])
    if not times:
        raise Unsuitable("there are no pictures between 'start' and 'end'")
    if len(times) < 5:
        raise Unsuitable("this is a picture or a very short video; a movement needs at least 5 pictures")
    enough = max(5, 0.1 * len(times))
    tracks = sorted((track for track in tracks if len(track.seen_in) >= enough), key=lambda track: -track.weight())[:count]
    if not tracks:
        raise Unsuitable("no person was found in this video")
    return {"times": np.array(times), "size": size, "tracks": tracks, "background": np.array(background.moves)}


def _see(track, number, picture, networks, looks=1):
    for _ in range(looks):
        sure, points, seen, world = networks.body(picture, track.area)
        if sure < 0.5:
            track.lost = 1
            return
        track.area = look.next_area(points)
    height, width = picture.shape[:2]
    inside = (points[:33, 0] > 0) & (points[:33, 0] < width) & (points[:33, 1] > 0) & (points[:33, 1] < height)
    track.seen_in[number] = {"points": points[:33, :2], "seen": seen[:33] * np.where(inside, 1, 0.2), "world": world[:33],
                             "side": track.area.side, "hands": [None, None]}


def _known(tracks, new, number):
    """The person who was lost near this place a short while ago."""
    best = None
    for track in tracks:
        if track.lost and track.seen_in:
            last = max(track.seen_in)
            away = math.hypot(track.area.x - new.area.x, track.area.y - new.area.y) / new.area.side
            alike = 0.5 < track.area.side / new.area.side < 2
            if alike and away < 0.5 + 0.05 * (number - last) and (best is None or away < best[0]):
                best = away, track
    return best and best[1]
