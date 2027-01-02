"""How far away everything in each photo is. Two photos from places next to each other show it as two eyes do.

COLMAP's own search for this needs a graphics card of one maker. OpenCV's does not, so it compares the photos here, and
COLMAP joins the results.
"""
import os
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

NEIGHBOURS = 4          # with how many others each photo is compared
SAME = 0.01             # two depths are the same if they differ by less than this part
PLAIN = 1.5             # brightness, of 255, by which an area must vary to be compared
WIDEST = 768            # how many pixels a spot may move from one photo to the other


def neighbours(views):
    """For each photo the others that help most: many common spots, seen from a direction about 9 degrees away."""
    chosen = []
    for view in views:
        marks = []
        for other in views:
            if other is view:
                continue
            _, here, _ = np.intersect1d(view.spots, other.spots, return_indices=True)
            if len(here) < 30:
                continue
            one, two = view.place - view.points[here], other.place - view.points[here]
            close = (one * two).sum(1) / np.linalg.norm(one, axis=1) / np.linalg.norm(two, axis=1)
            angle = np.median(np.degrees(np.arccos(close.clip(-1, 1))))
            if 2 < angle < 50:
                marks.append((len(here) * np.exp(-((angle - 9) / (5 if angle < 9 else 10)) ** 2 / 2), other))
        chosen.append([other for _, other in sorted(marks, key=lambda mark: -mark[0])[:NEIGHBOURS]])
    return chosen


def compare(view, other, sizes=(1,)):
    """The depth of every pixel of a photo from a second one, nan where nothing fits. None if they do not go together.

    Large photos show fine things, but a faint pattern has to be looked at in smaller copies of them.
    """
    found = None
    for less in sizes:              # from large to small
        far = _compare(view, other, less)
        if far is None:
            break
        found = far if found is None else np.where(patterned(view.picture) & ~np.isnan(found), found, far)
    return found


def _compare(view, other, less):
    _, here, _ = np.intersect1d(view.spots, other.spots, return_indices=True)
    step = other.place - view.place
    wide = np.linalg.norm(step)
    across = step / wide
    ahead = view.turn[2] + other.turn[2]
    ahead = ahead - across * (ahead @ across)
    if np.linalg.norm(ahead) < 1:                   # one camera stood behind the other
        return None
    ahead /= np.linalg.norm(ahead)
    turn = np.stack([across, np.cross(ahead, across), ahead])       # both photos turned so that spots only move sideways
    lens = (view.lens[0, 0] + other.lens[0, 0]) / 2 / less
    edges = [_edges(one, turn, lens) for one in (view, other)]
    if edges[0] is None or edges[1] is None:
        return None
    left, right = edges[0][:, 0].min(), edges[0][:, 0].max()
    top, bottom = max(edge[:, 1].min() for edge in edges), min(edge[:, 1].max() for edge in edges)
    width, height = int(right - left), int(bottom - top)
    if height < 40 / less or width * height > 6 * view.width * view.height:
        return None
    moves = lens * wide / ((view.points[here] - view.place) @ ahead)
    low, high = np.percentile(moves, (1, 99))
    spare = 0.15 * (high - low) + 8
    low, count = int(np.floor(low - spare)), int(np.ceil((high - low + 2 * spare) / 16)) * 16
    count = min(count, WIDEST)
    flat = [np.array([[lens, 0, -left - move], [0, lens, -top], [0, 0, 1]]) @ turn @ one.turn.T @ np.linalg.inv(one.lens)
            for one, move in ((view, 0), (other, -low))]
    soft = [one.picture if less == 1 else cv2.GaussianBlur(one.picture, (0, 0), less / 2) for one in (view, other)]
    seen = [cv2.copyMakeBorder(cv2.warpPerspective(picture, way, (width, height)), 0, 0, count, 0, cv2.BORDER_CONSTANT)
            for picture, way in zip(soft, flat)]
    inside = cv2.warpPerspective(np.full((view.height, view.width), 255, np.uint8), flat[0], (width, height), flags=cv2.INTER_NEAREST) > 0
    search = cv2.StereoSGBM_create(0, count, 5, 8 * 25, 32 * 25, 1, 31, 5, 100, 2, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    moved = search.compute(*seen)[:, count:].astype(np.float32) / 16
    moved[(moved <= 0) | ~inside] = np.nan
    with np.errstate(divide="ignore", invalid="ignore"):
        far = (lens * wide / (moved + low)).astype(np.float32)
    far = cv2.warpPerspective(far, np.linalg.inv(flat[0]), (view.width, view.height), borderMode=cv2.BORDER_CONSTANT, borderValue=float("nan"))
    slope = (view.turn @ ahead).astype(np.float32)
    far /= view.rays() @ slope[:2] + slope[2]
    far[~(far > 0)] = np.nan
    return far


def _edges(view, turn, lens):
    """The corners of a photo after turning it, or None if it then looks too far to the side."""
    corners = np.array([[0, 0, 1], [view.width, 0, 1], [view.width, view.height, 1], [0, view.height, 1]], float)
    corners = corners @ np.linalg.inv(view.lens).T @ view.turn @ turn.T
    return corners[:, :2] / corners[:, 2:] * lens if (corners[:, 2] > 0.2).all() else None


def patterned(picture, less=1):
    """Where a photo has anything to compare. On a plain wall every place looks the same, and a depth there would be a guess."""
    gray = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)
    high, wide = gray.shape
    if less != 1:
        gray = cv2.resize(gray, (round(wide / less), round(high / less)), interpolation=cv2.INTER_AREA)
    gray = gray.astype(np.float32)
    fine = gray - cv2.GaussianBlur(gray, (0, 0), 3)
    found = cv2.blur(fine * fine, (13, 13)) > PLAIN ** 2
    return found if less == 1 else cv2.resize(found.astype(np.uint8), (wide, high), interpolation=cv2.INTER_NEAREST) > 0


def agree(depths):
    """The depth that most comparisons give, 0 where fewer than two do."""
    depths = np.stack(depths)
    best, votes = np.zeros(depths.shape[1:], np.float32), np.ones(depths.shape[1:], np.int8)
    for depth in depths:
        with np.errstate(invalid="ignore"):
            same = np.abs(depths - depth) < SAME * depth
        count = same.sum(0).astype(np.int8)
        more = count > votes
        best[more] = (np.where(same, depths, 0).sum(0) / np.maximum(count, 1))[more]
        votes[more] = count[more]
    return best


def _facing(depth, rays):
    """Which way the surface looks at every pixel."""
    points = np.concatenate([rays, np.ones_like(rays[..., :1])], -1) * depth[..., None]
    points[depth == 0] = np.nan
    across = np.roll(points, -2, 1) - np.roll(points, 2, 1)
    down = np.roll(points, -2, 0) - np.roll(points, 2, 0)
    facing = np.cross(down, across)
    with np.errstate(divide="ignore", invalid="ignore"):
        facing /= np.linalg.norm(facing, axis=2, keepdims=True)
    facing[:2] = facing[-2:] = facing[:, :2] = facing[:, -2:] = np.nan
    facing[~np.isfinite(facing).all(2)] = 0
    return facing


def _save(path, picture):
    """The way COLMAP stores depths."""
    picture = picture[None] if picture.ndim == 2 else picture.transpose(2, 0, 1)
    with open(path, "wb") as file:
        file.write(b"%d&%d&%d&" % (picture.shape[2], picture.shape[1], len(picture)))
        file.write(picture.astype("<f4").tobytes())


def load(folder, view):
    """The depths of one photo, saved by measure."""
    with open(os.path.join(folder, "stereo", "depth_maps", view.name + ".geometric.bin"), "rb") as file:
        data = file.read()
    start = len(b"&".join(data.split(b"&", 3)[:3])) + 1
    return np.frombuffer(data, "<f4", offset=start).reshape(view.height, view.width)


def measure(views, folder, sizes=(1,)):
    """Write the depths of all photos to this folder of COLMAP. Returns which part of each photo they cover."""
    depths, normals = (os.path.join(folder, "stereo", kind) for kind in ("depth_maps", "normal_maps"))
    os.makedirs(depths, exist_ok=True)
    os.makedirs(normals, exist_ok=True)

    def one(pair):
        view, others = pair
        found = [depth for depth in (compare(view, other, sizes) for other in others) if depth is not None]
        depth = agree(found) if found else np.zeros((view.height, view.width), np.float32)
        facing = _facing(depth, view.rays())
        depth[~facing.any(2) | ~np.any([patterned(view.picture, less) for less in sizes], 0)] = 0
        _save(os.path.join(depths, view.name + ".geometric.bin"), depth)
        _save(os.path.join(normals, view.name + ".geometric.bin"), facing)
        return (depth > 0).mean()

    before = cv2.getNumThreads()
    cv2.setNumThreads(1)
    try:
        with ThreadPoolExecutor(min(4, os.cpu_count() or 1)) as team:
            return list(team.map(one, zip(views, neighbours(views))))
    finally:
        cv2.setNumThreads(before)
