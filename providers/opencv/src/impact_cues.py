"""Find frames where visible action peaks, for placing sound effects.

Each pair of neighbouring pictures gives a dense flow. Its median is the camera
motion; what remains after undoing that motion is subject motion. A subject
that reverses direction marks an impact, subject motion that stops abruptly
marks a sudden stop, a sudden jump of the camera marks a whip-pan, and a short
brightness jump that returns marks a flash. Hard cuts are found and skipped.
"""
import math
from contextlib import closing

import cv2
import numpy as np

SIDE = 256            # pictures are looked at this size on the long side
MARGIN = 12           # border ignored after undoing camera motion
KINDS = ("impact", "sudden-stop", "whip-pan", "flash")
MAX_FRAMES = 36000    # about 20 minutes at 30 fps


class Unreadable(ValueError):
    pass


def iter_frames(path, region=None):
    """Yield one downscaled grayscale picture at a time with its actual timestamp."""
    cap = cv2.VideoCapture(path)
    count = 0
    try:
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
        fps = cap.get(cv2.CAP_PROP_FPS)
        fps = fps if math.isfinite(fps) and fps > 0 else 30.0
        first = None
        clock = -1.0
        estimated = False
        while cap.grab():
            if count >= MAX_FRAMES:
                raise Unreadable("The video is too long for this analysis")
            stamp = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if first is None:
                first = stamp
            now = stamp - first
            if not math.isfinite(now) or now <= clock:
                now = 0.0 if not count else clock + 1 / fps
                estimated = estimated or count > 0
            clock = now
            ok, frame = cap.retrieve()
            if not ok:
                raise Unreadable("A picture in the video could not be decoded")
            h, w = frame.shape[:2]
            if min(w, h) < 16:
                raise Unreadable("Pictures need at least 16 pixels on each side")
            if region is not None:
                x, y, rw, rh = region
                frame = frame[int(y * h):max(int(y * h) + 1, int((y + rh) * h)),
                              int(x * w):max(int(x * w) + 1, int((x + rw) * w))]
                if min(frame.shape[:2]) < 16:
                    raise Unreadable("The chosen region is smaller than 16 pixels on a side")
            h, w = frame.shape[:2]
            scale = min(1.0, SIDE / max(w, h))
            if scale < 1.0:
                frame = cv2.resize(frame, (max(1, round(w * scale)), max(1, round(h * scale))),
                                   interpolation=cv2.INTER_AREA)
            picture = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
            del frame
            count += 1
            yield picture, now, fps, estimated
            del picture
    finally:
        cap.release()
    if not count:
        raise Unreadable("No readable video frames")


def measure_pair(out, a, b):
    h, w = a.shape
    m = MARGIN if min(h, w) > 4 * MARGIN else 0
    inner = (slice(m, h - m), slice(m, w - m))
    flow = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    g = np.median(flow.reshape(-1, 2), axis=0)
    moved = cv2.warpAffine(a, np.float32([[1, 0, g[0]], [0, 1, g[1]]]), (w, h),
                           flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    diff = np.abs(b - moved)[inner]
    weight = np.clip(diff - 10, 0, None)
    total = float(weight.sum())
    center, box = None, None
    if total > 0:
        ys, xs = np.nonzero(weight)
        vals = weight[ys, xs]
        center = np.array([float((xs * vals).sum() / total) + m, float((ys * vals).sum() / total) + m])
        strong = diff > 12
        if strong.any():
            sy, sx = np.nonzero(strong)
            box = (int(sx.min()) + m, int(sy.min()) + m, int(sx.max()) + m, int(sy.max()) + m)
    raw = np.abs(b - a)[inner]
    out["g"].append(g)
    out["energy"].append(total / diff.size)
    out["center"].append(center)
    out["box"].append(box)
    out["raw"].append(float(raw.mean()))
    out["area"].append(float((diff > 15).mean()))
    out["left"].append(float((diff > 30).mean()) / max(float((raw > 30).mean()), 1e-6))
    out["lum"].append(float(b.mean() - a.mean()))
    out["level"].append(float(b[inner].mean()))


def finish_measurements(out):
    return {k: (np.array(v) if k not in ("center", "box", "g") else v) for k, v in out.items()}


def new_measurements():
    return {k: [] for k in ("g", "energy", "center", "box", "raw", "area", "left", "lum", "level")}


def robust_limit(values, k):
    values = np.asarray(values, dtype=float)
    if not len(values):
        return 0.0
    middle = np.median(values)
    spread = np.median(np.abs(values - middle)) * 1.4826
    return float(middle + k * spread)


def find_break(k, frames, count, s, cuts, flashes):
    """Classify the transition at k and return the next pair to check."""
    # A true cut or flash changes a broad part of the frame, not just one small moving subject.
    unexplained = (s["raw"][k] > 6 and s["area"][k] > 0.25 and s["left"][k] > 0.5
                   and (s["raw"][k] > 12 or s["left"][k] > 0.9))
    if unexplained:
        # A flash returns to the original shot within one or two frames.
        # Find the closest return, including one that fades in two steps.
        closest = 0.35 * s["raw"][k]
        end = None
        for i in range(k + 2, min(k + 4, count)):
            difference = np.abs(frames[i] - frames[k]).mean()
            if difference < closest:
                closest, end = difference, i
        if end is not None:
            flashes[k] = max(abs(s["lum"][k]), 0.5 * s["raw"][k])
            # A new shot can be closer to the original than the flash was.
            # Recheck the last step unless it too looks like a return.
            if end == k + 3 and closest >= 0.35 * s["raw"][k + 2]:
                return k + 2
            return end
        cuts.add(k)
    return k + 1


def scan(path, region=None):
    """Decode as a stream, keeping only the few pictures needed to compare neighbours."""
    out = new_measurements()
    times, window = [], {}
    cuts, flashes = set(), {}
    fps, estimated = 30.0, False
    shape = None
    size_changed = False
    next_pair = 0

    def classify_ready(final=False):
        nonlocal next_pair
        count = len(times)
        while next_pair < count - 1:
            k = next_pair
            # Pair k looks ahead to frame k+3.
            if not final and k + 3 >= count:
                break
            next_pair = find_break(k, window, count, out, cuts, flashes)
        for i in list(window):
            if i < next_pair:
                del window[i]

    with closing(iter_frames(path, region)) as stream:
        for picture, now, fps, estimated in stream:
            k = len(times)
            times.append(now)
            if shape is None:
                shape = picture.shape
            if picture.shape != shape:
                size_changed = True
            window[k] = picture
            del picture
            if size_changed:
                # Finish decoding first so unreadable frames keep their original error.
                for i in list(window):
                    if i != k:
                        del window[i]
                continue
            if k == 3:
                for j in range(1, 4):
                    measure_pair(out, window[j - 1], window[j])
            elif k > 3:
                measure_pair(out, window[k - 1], window[k])
            if k >= 3:
                classify_ready()

    if len(times) < 4:
        return times, fps, estimated, None, None, cuts, flashes
    if size_changed:
        raise Unreadable("The picture size changes during the video")
    classify_ready(final=True)
    window.clear()
    h, w = shape
    return times, fps, estimated, finish_measurements(out), (w, h), cuts, flashes


def subject_velocity(s, k):
    c0, c1 = s["center"][k - 1], s["center"][k]
    if k < 1 or c0 is None or c1 is None or s["energy"][k] < 0.01 or s["energy"][k - 1] < 0.01:
        return np.zeros(2)
    return c1 - c0


def analyze(path, sensitivity=0.5, minimum_gap=0.2, kinds=KINDS, region=None):
    times, fps, estimated, s, size, cuts, flashes = scan(path, region)
    warnings = []
    n = len(times)
    report = {"frames": n, "fps": round(fps, 3), "duration": round(times[-1] + 1 / fps, 3),
              "estimated_timing": estimated, "cues": [], "scene_cuts": [], "warnings": warnings}
    if n < 4:
        warnings.append("The video has fewer than 4 pictures, too few to find action peaks.")
        return report, None
    w, h = size
    pairs = n - 1
    report["scene_cuts"] = [k + 1 for k in sorted(cuts)]
    skip = set()
    for c in cuts:
        skip.update({c - 1, c, c + 1, c + 2})
    for f in flashes:
        skip.update({f - 1, f, f + 1, f + 2})

    # sensitivity 0 -> strict (k=8), 1 -> loose (k=3)
    strict = 8.0 - 5.0 * float(sensitivity)
    E = s["energy"]
    moving = E > 0.01
    cands = []   # (frame, kind, score, pair)

    # Impacts: the subject moves one way, then the opposite way.
    rev = np.zeros(pairs)
    for k in range(1, pairs - 1):
        before = subject_velocity(s, k)
        # The turning pair itself can be slow, so look one or two pairs ahead.
        after = max((subject_velocity(s, j) for j in (k + 1, k + 2) if j < pairs),
                    key=lambda v: -float(np.dot(before, v)))
        nb = np.linalg.norm(before)
        if nb > 1.5 and np.linalg.norm(after) > 1.0 and max(E[k], E[min(k + 1, pairs - 1)]) > 0.03:
            rev[k] = max(0.0, -float(np.dot(before, after)) / nb)
    limit = max(6.0, robust_limit(rev, strict))
    for k in range(1, pairs - 1):
        if rev[k] >= limit and k not in skip and not ({k - 1, k + 1} & cuts):
            cands.append((k, "impact", rev[k] / limit, k))

    # Sudden stops: subject motion that was going on ends abruptly and stays still.
    stop = np.zeros(pairs)
    for k in range(3, pairs):
        if E[k] > 0.25 * E[k - 1]:
            continue
        before = E[k - 3:k]
        after = E[k:min(pairs, k + 3)]
        if (before > 0.02).sum() >= 2 and (after < 0.25 * before.min()).all():
            stop[k] = float(before.min() - after.max())
    for k in range(3, pairs):
        if stop[k] > 0.02 and k not in skip and (k - 1) not in cuts:
            # ignore when the stop is really a cut or flash boundary
            cands.append((k - 1, "sudden-stop", min(3.0, stop[k] / 0.05), k))

    # Whip-pans: the camera motion jumps suddenly.
    G = np.array(s["g"])
    gs = np.linalg.norm(G, axis=1)
    acc = np.zeros(pairs)
    for k in range(1, pairs):
        acc[k] = np.linalg.norm(G[k] - G[k - 1])
    acc[0] = gs[0]
    glimit = max(2.0, robust_limit(acc, strict))
    k = 0
    while k < pairs:
        if acc[k] >= glimit and gs[k] >= 2.0 and k not in cuts and (k - 1) not in cuts:
            end = k
            while end + 1 < pairs and gs[end + 1] >= 0.5 * gs[k]:
                end += 1
            cands.append((k + 1, "whip-pan", acc[k] / glimit, k))
            k = end + 1
        else:
            k += 1

    for k, strength in flashes.items():
        cands.append((k + 1, "flash", max(1.0, strength / 20.0), k))

    # Keep only chosen kinds, then thin out neighbours closer than the minimum gap.
    # A gap exactly on the boundary can round down when timestamps are
    # subtracted (1.0 - 0.8, for instance). Allow a nanosecond of roundoff.
    gap = max(0.0, float(minimum_gap) - 1e-9)
    chosen = [c for c in cands if c[1] in kinds]
    chosen.sort(key=lambda c: -c[2])
    kept = []
    for c in chosen:
        # One cue per picture; compare the actual, unrounded timestamps in seconds.
        if all(c[0] != o[0] and abs(times[c[0]] - times[o[0]]) >= gap for o in kept):
            kept.append(c)
    kept.sort(key=lambda c: c[0])

    top = max([c[2] for c in kept], default=1.0)
    cues = []
    for frame, kind, score, pair in kept:
        cue = {"frame": int(frame), "time": round(float(times[frame]), 3),
               "intensity": round(float(min(1.0, 0.5 + 0.5 * (score - 1.0) / max(top - 1.0, 1e-6))), 3),
               "kind": kind}
        box = s["box"][pair] if kind in ("impact", "sudden-stop") else None
        if box is not None:
            x0, y0, x1, y1 = box
            cue["region"] = [round(x0 / w, 3), round(y0 / h, 3), round((x1 - x0 + 1) / w, 3), round((y1 - y0 + 1) / h, 3)]
        cues.append(cue)
    report["cues"] = cues
    if not moving.any() and not flashes and not (gs > 2).any():
        warnings.append("The picture hardly changes, so there is no visible action to mark.")
    elif not cues:
        warnings.append("No action peaks stood out. Raise sensitivity to catch weaker ones.")
    if cuts:
        warnings.append(f"{len(cuts)} hard scene cut(s) were skipped; cuts are listed under scene_cuts, not as cues.")
    if estimated:
        warnings.append("The file has no steady clock, so times are estimated from the frame rate.")
    curves = {"energy": E, "camera": gs, "reversal": rev, "stop": stop}
    return report, curves


def labels(cues):
    """Audacity label track: start, end and text, separated by tabs."""
    return "".join(f"{c['time']:.6f}\t{c['time']:.6f}\t{c['kind']}\n" for c in cues)
