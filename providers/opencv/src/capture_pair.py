"""Joins what two cameras saw of one person. Each camera knows well where a joint is across its picture and poorly how far away it is;
from another side, that is just what the other camera sees. Where the second camera stood and when it was started is found from the movement."""
import cv2
import numpy as np

from capture_solve import LIMBS, settle, trust, unit

PRECISE = 0.01                      # the error of a point in a picture, as a part of its distance
ACROSS, DEEP = 0.03, 0.20           # metres by which a camera is off across its picture, and in depth
LEAST_ANGLE = 20                    # degrees between the cameras from which they help each other
BODY = [0, 7, 8, *range(11, 33)]


class Unsuitable(Exception):
    """These two videos do not show the same movement."""


def _shape(world, sure):
    """Numbers that do not depend on where the camera stands: how far joints are from one another."""
    pairs = [(15, 23), (16, 24), (15, 16), (15, 11), (16, 12), (27, 28), (25, 26), (23, 27), (24, 28), (15, 0), (16, 0), (15, 27), (16, 28)]
    values = np.stack([np.linalg.norm(world[:, a] - world[:, b], axis=1) for a, b in pairs], 1)
    weight = np.stack([sure[:, [a, b]].min(1) for a, b in pairs], 1)
    return settle(values, weight + 1e-3, 20.0), weight


def _turn(a, b, weight):
    """The turn around the upright axis that takes points b to points a."""
    x = (weight * (a[..., 0] * b[..., 0] + a[..., 2] * b[..., 2])).sum()
    y = (weight * (a[..., 0] * b[..., 2] - a[..., 2] * b[..., 0])).sum()
    angle = np.arctan2(y, x)
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]), angle


def _overlap(count, other, shift):
    """Numbers of the pictures of both videos that show the same moments, when the second is `shift` pictures ahead."""
    first = np.arange(max(0, -shift), min(count, other - shift))
    return first, first + shift


def match(one, two, fps, longest):
    """(pictures by which the second video is ahead, the turn of its camera, its angle in degrees, how badly the two fit in metres)."""
    a, wa = _shape(one.world, one.sure)
    b, wb = _shape(two.world, two.sure)
    steady = lambda v, w: (v - np.average(v, axis=0, weights=w + 1e-6)) / (v.std(0) + 0.05)
    a, b = steady(a, wa), steady(b, wb)
    best = []
    reach = min(round(longest * fps), max(len(a), len(b)) - 1)
    need = max(2 * round(fps) // 1, 15)
    for shift in range(-reach, reach + 1):
        i, j = _overlap(len(a), len(b), shift)
        if len(i) < min(need, 0.8 * min(len(a), len(b))):
            continue
        w = wa[i] * wb[j]
        best.append(((w * np.minimum(np.abs(a[i] - b[j]), 2)).sum() / (w.sum() + 1e-9), shift))
    if not best:
        raise Unsuitable("the two videos are too short to be joined")
    found = []
    for _, shift in sorted(best)[:12]:          # the best few are then compared joint by joint
        for near in (shift - 1, shift, shift + 1):
            i, j = _overlap(len(a), len(b), near)
            if len(i) < 10 or any(near == f[1] for f in found):
                continue
            w = np.minimum(one.sure[i], two.sure[j])[:, BODY] ** 2
            x, y = one.world[i][:, BODY], two.world[j][:, BODY]
            turned, angle = _turn(x, y, w)
            off = np.linalg.norm(x - y @ turned.T, axis=-1)
            found.append((float((w * np.minimum(off, 0.5)).sum() / w.sum()), near, turned, float(np.degrees(angle))))
    off, shift, turned, angle = min(found, key=lambda f: f[0])
    return shift, turned, angle, off


def join(one, two, shift, turned):
    """Put both views together in the first. What only one camera saw stays as that one saw it."""
    i, j = _overlap(len(one.world), len(two.world), shift)
    other = two.world[j] @ turned.T
    views = []
    for seen, world, index, turn in ((one, one.world[i], i, np.eye(3)), (two, other, j, turned)):
        middle = (world[:, [23, 24]]).mean(1, keepdims=True)
        away = unit(turn @ np.array([0.0, 0, 1]))               # the direction in which this camera looks
        sure = np.maximum(trust(seen.sure[index]), 1e-4)[..., None, None]
        flat = np.eye(3) - np.outer(away, away)
        views.append((sure * (flat / ACROSS ** 2 + np.outer(away, away) / DEEP ** 2), world - middle))
    (p, a), (q, b) = views
    joined = np.linalg.solve(p + q, (p @ a[..., None] + q @ b[..., None]))[..., 0]
    one.world[i] = joined
    one.sure[i] = np.maximum(one.sure[i], two.sure[j])
    for side in (0, 1):             # the hand that is seen best
        points, sure = one.hands[side]
        others, known = two.hands[side]
        better = known[j] > np.maximum(sure[i], 0.5)
        points[i[better]] = others[j[better]] @ turned.T
        sure[i[better]] = known[j[better]]
    return i


def _between_cameras(a, b, turn, way):
    """Improve a rough idea of the turn and the way from the first camera to the second, until both lines of sight to each joint
    meet as well as they can. The rough idea keeps a small say, as shaky points alone can lead far astray."""
    first = np.concatenate([a, np.ones((len(a), 1))], 1)
    last = np.concatenate([b, np.ones((len(b), 1))], 1)
    far = np.linalg.norm(way)
    if far < 1e-3:
        return None
    start, way = turn, way / far
    side = unit(np.cross(way, np.eye(3)[np.abs(way).argmin()]))
    sides = np.stack([side, np.cross(way, side)])

    def moved(x):
        w = way + x[3:] @ sides
        return cv2.Rodrigues(x[:3])[0] @ start, w / np.linalg.norm(w)

    def misses(x):
        r, w = moved(x)
        cross = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]]) @ r
        one, two = first @ cross.T, last @ cross
        off = (last * one).sum(1) / np.sqrt((one[:, :2] ** 2).sum(1) + (two[:, :2] ** 2).sum(1)).clip(1e-9)
        return off / PRECISE

    x, damp = np.zeros(5), 1e-2
    say = np.array([0.15, 0.15, 0.15, 0.25, 0.25]) / np.sqrt(len(a) / 30)        # radians: how far off the rough idea may well be

    def cost(x):
        off = misses(x)
        return 2 * (np.sqrt(1 + off ** 2) - 1).sum() + ((x / say) ** 2).sum()

    now = cost(x)
    for _ in range(60):
        off = misses(x)
        slope = np.stack([(misses(x + step) - misses(x - step)) / 2e-5 for step in np.eye(5) * 1e-5], 1)
        weight = 1 / np.sqrt(1 + off ** 2)
        square = slope.T @ (weight[:, None] * slope) + np.diag(1 / say ** 2)
        better = x - np.linalg.solve(square + damp * np.diag(np.diag(square)), slope.T @ (weight * off) + x / say ** 2)
        then = cost(better)
        if then < now:
            done, x, now, damp = now - then < 1e-6 * now, better, then, damp / 5
            if done:
                break
        else:
            damp *= 5
            if damp > 1e8:
                break
    if np.median(np.abs(misses(x))) > 2 or np.degrees(np.linalg.norm(x[:3])) > 35:
        return None
    return moved(x)


def measure(one, two, shift, turned):
    """Where the joints are by the crossing of both lines of sight, once it is known precisely where the cameras stood: that follows
    from the many joints that both of them saw. Only for cameras that stand still. False if the views do not agree."""
    i, j = _overlap(len(one.world), len(two.world), shift)
    sure = np.minimum(one.sure[i], two.sure[j])[:, LIMBS]
    clear = sure > 0.7
    a, b = one.eyes[i][:, LIMBS][clear], two.eyes[j][:, LIMBS][clear]
    if len(a) < 60:
        return False
    rough = two.level.T @ turned.T @ one.level
    both = np.minimum(one.sure[i], two.sure[j])[:, [23, 24]].min(1) > 0.5
    if not both.any():
        return False
    hips1, hips2 = one.place[i][both] @ one.level, two.place[j][both] @ two.level
    found = _between_cameras(a, b, rough, np.median(hips2 - hips1 @ rough.T, axis=0))
    if found is None:
        return False
    turn, way = found
    second = -turn.T @ way                  # where the second camera stands, seen from the first, one unit away
    ahead = lambda eyes: unit(np.concatenate([eyes, np.ones((*eyes.shape[:-1], 1))], -1))
    d1, d2 = ahead(one.eyes[i]), ahead(two.eyes[j]) @ turn
    square = lambda d: np.eye(3) - d[..., None] * d[..., None, :]
    w1, w2 = (np.maximum(trust(seen.sure[index]), 1e-4)[..., None, None] for seen, index in ((one, i), (two, j)))
    left = w1 * square(d1) + w2 * square(d2)
    right = (w2 * square(d2)) @ second
    crossing = np.linalg.solve(left + 1e-9 * np.eye(3), right[..., None])[..., 0]
    told = one.world[i] @ one.level                             # axes of the first camera
    pairs = [(11, 13), (12, 14), (13, 15), (14, 16), (23, 25), (24, 26), (25, 27), (26, 28)]
    ratio = [np.linalg.norm(told[:, p] - told[:, q], axis=1) / np.linalg.norm(crossing[:, p] - crossing[:, q], axis=1).clip(1e-6) for p, q in pairs]
    weight = np.stack([np.minimum(one.sure[i], two.sure[j])[:, [p, q]].min(1) > 0.7 for p, q in pairs])
    if weight.sum() < 10:
        return False
    scale = float(np.median(np.stack(ratio)[weight]))
    crossing, second = crossing * scale, second * scale
    hips = crossing[:, [23, 24]].mean(1)
    near1, near2 = (np.maximum(np.linalg.norm(hips - place, axis=1), 0.3)[:, None, None, None] * PRECISE for place in (0, second))
    p1, p2, faint = w1 * square(d1) / near1 ** 2, w2 * square(d2) / near2 ** 2, np.eye(3) / DEEP ** 2
    target = p2 @ second + (faint @ (told + hips[:, None])[..., None])[..., 0]
    points = np.linalg.solve(p1 + p2 + faint, target[..., None])[..., 0]
    middle = points[:, [23, 24]].mean(1)
    one.world[i] = (points - middle[:, None]) @ one.level.T
    one.place[i] = middle @ one.level.T
    return True
