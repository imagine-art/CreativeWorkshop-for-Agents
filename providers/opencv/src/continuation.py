"""Measure a generated continuation and apply only the edits at its join."""
import json
import tempfile
from contextlib import closing
from pathlib import Path

import cv2
import numpy as np

from continuation_media import Clip, Refused, audio_segments, encode


MAX_REPEAT_ERROR = 4.0
CLOSE = 1.08  # squared errors this near each other cannot be told apart
MIN_MOTION = 0.06  # pixels per frame in the small analysis image


def fit(reference, incoming):
    """Least-squares channel correction, measured on matching pixels."""
    target = np.asarray(reference, dtype=np.float32).reshape(-1, 3)
    source = np.asarray(incoming, dtype=np.float32).reshape(-1, 3)
    center_source, center_target = source.mean(axis=0), target.mean(axis=0)
    centered = source - center_source
    variance = (centered ** 2).mean(axis=0)
    covariance = (centered * (target - center_target)).mean(axis=0)
    gain = np.divide(covariance, variance, out=np.ones(3, dtype=np.float32), where=variance > 4)
    return gain, center_target - gain * center_source


def corrected(frame, gain, offset, strength):
    return np.rint(np.clip(frame * (1 + strength * (gain - 1)) + strength * offset, 0, 255)).astype(np.uint8)


def aligned(left, right):
    """Dense forward flow aligns the right image in the left image's coordinates."""
    gray = [cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) for frame in (left, right)]
    # Normalizing contrast keeps flow independent of a generator's exposure shift.
    gray = [cv2.normalize(frame, None, 0, 255, cv2.NORM_MINMAX) for frame in gray]
    flow = cv2.calcOpticalFlowFarneback(*gray, None, 0.5, 4, 17, 4, 7, 1.5, 0)
    height, width = gray[0].shape
    x, y = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    map_x, map_y = x + flow[:, :, 0], y + flow[:, :, 1]
    valid = (map_x >= 1) & (map_x < width - 1) & (map_y >= 1) & (map_y < height - 1)
    warped = cv2.remap(right, map_x, map_y, cv2.INTER_LINEAR)
    return left[valid], warped[valid], flow


def activity(*runs):
    """Where the shot changes over time. A speaker moves in front of a background that says nothing."""
    changes = [cv2.absdiff(a, b).astype(np.float32).mean(axis=2) for run in runs for a, b in zip(run, run[1:])]
    weight = cv2.GaussianBlur(np.mean(changes, axis=0), (0, 0), 3) ** 2
    return weight / weight.mean() if weight.mean() > 1e-6 else np.ones_like(weight)


def motion(frames, weight):
    """Speed of the moving parts, in pixels per frame of the small analysis image."""
    return [float(np.average(np.linalg.norm(aligned(left, right)[2], axis=2), weights=weight))
            for left, right in zip(frames, frames[1:])]


def compare(reference, incoming, weight):
    """Plain mean error, and squared error that counts the moving parts more, after matching colour."""
    reference, incoming = np.asarray(reference), np.asarray(incoming)
    gain, offset = fit(reference, incoming)
    # An unconstrained fit with zero gain could call an unrelated flat image a match.
    estimate = np.clip(incoming * gain.clip(0.6, 1.65) + offset.clip(-65, 65), 0, 255)
    residual = np.abs(reference.astype(np.float32) - estimate)
    squared = (residual ** 2).mean(axis=-1).reshape(-1, *weight.shape).mean(axis=0)
    return float(residual.mean()), float((squared * weight).mean())


def match_error(reference, incoming):
    gain, offset = fit(reference, incoming)
    return float(np.abs(reference - np.clip(incoming * gain + offset, 0, 255)).mean())


def join_kind(tail, head, weight, repeats):
    """Tell whether head[0] repeats tail[-1], follows it, runs backwards or belongs elsewhere.

    The step across the join is measured in steps of the motion before and after it, so a repeat
    is 0, the next picture is 1 and the picture before is -1.
    """
    def apart(a, b):
        return compare([a], [b], weight)[1]

    flow = aligned(tail[-1], head[0])[2]
    around = aligned(tail[-2], tail[-1])[2], aligned(head[0], head[1])[2]
    powers = [float(np.average((field ** 2).sum(axis=2), weights=weight)) for field in around]
    if min(powers) < MIN_MOTION ** 2:
        return "unclear"
    before, after = [float(np.average((flow * field).sum(axis=2), weights=weight)) / power
                     for field, power in zip(around, powers)]
    if before < -0.5:
        return "backwards"
    changes = apart(tail[-2], tail[-1]), apart(head[0], head[1])
    if not repeats:
        return "follows" if before > 0.2 and after > 0.2 and apart(tail[-1], head[0]) <= 1.6 * max(changes) else "elsewhere"
    # Tiny motion is noisy to track. Squared differences grow with the square of the distance, so
    # the pictures two apart are about 3 changes farther than the join, or 1 if head[0] is a repeat.
    join = apart(tail[-1], head[0])
    farther = [(apart(tail[-2], head[0]) - join) / max(changes[0], 0.01),
               (apart(tail[-1], head[1]) - join) / max(changes[1], 0.01)]
    # Both measures are 0 for a repeat and 1 for the next picture, and they fail in different ways.
    step = ((before + after) / 2 + (np.mean(farther) - 1) / 2) / 2
    return "follows" if 0.3 < step < 1.7 else "repeats"


def overlap_for(tail, head, limit, override, warnings):
    weight = activity(tail, head)
    if override >= 0:
        error = compare(tail[-override:], head[:override], weight)[0] if override else None
        return override, error, None

    scores = {}
    for count in range(1, limit + 1):
        pick = np.unique(np.linspace(0, count - 1, 8).round().astype(int))      # eight pairs are enough to rank
        scores[count] = compare([tail[at - count] for at in pick], [head[at] for at in pick], weight)
    plausible = {count: score[1] for count, score in scores.items() if score[0] <= MAX_REPEAT_ERROR}
    best = min(plausible, key=plausible.get, default=None)

    def runner_up(chosen):
        return min((score[0] for count, score in scores.items() if count != chosen), default=None)

    if best in (None, 1):
        kind = join_kind(tail, head, weight, best)
        if kind == "follows":
            return 0, match_error(*aligned(tail[-1], head[0])[:2]), runner_up(0)
        if kind == "backwards":
            best = None
    if best is None:
        raise Refused("the two clips do not appear to continue the same motion",
                      "use consecutive clips from the same take, or set overlap if the cut is known")
    still = max(motion(tail[-2:], weight) + motion(head[:2], weight)) < MIN_MOTION
    margin = 1.0 if still else 0.15      # in a still shot only compression differs
    close = [count for count, score in plausible.items() if score <= plausible[best] * CLOSE + margin]
    # Without motion at the join every count looks alike, and a short search may hold too few to show it.
    if still and (len(close) > 1 or limit == 1
                  or max(motion(tail[-limit - 1:], weight) + motion(head[:limit + 1], weight)) < MIN_MOTION):
        raise Refused("nothing moves enough at the join to tell how many frames repeat",
                      "set overlap to the known repeated frame count, or to 0 to keep both clips whole")
    if max(close) - min(close) > 2:
        raise Refused("several repeated frame counts match equally well", "set overlap to the known repeated frame count")
    chosen = min(close)
    if len(close) > 1:
        warnings.append("Nearby overlap counts match equally well. Used the smallest.")
    return chosen, scores[chosen][0], runner_up(chosen)


def pause_at_join(tail, head, maximum):
    weight = activity(tail[-5:], head[:12])
    before = float(np.median(motion(tail[-5:], weight)))
    speeds = motion(head[:12], weight)
    after = float(np.median(speeds[:3]))
    if not maximum or len(speeds) < 4:
        return 0, before, after
    later = float(np.median(speeds[-4:]))
    threshold = 0.45 * min(before, later)
    if threshold < MIN_MOTION or speeds[0] >= threshold:
        return 0, before, after
    skipped = 0
    for speed in speeds[:maximum]:
        if speed >= threshold:
            break
        skipped += 1
    return skipped, before, float(np.median(speeds[skipped:skipped + 3]))


def edit_pictures(first, second, cut, gain, offset, amount, settle):
    size = (first.width, first.height)
    with closing(first.pictures(size)) as source:
        yield from source
    with closing(second.pictures(size)) as source:
        for index, frame in enumerate(source):
            if index < cut:
                continue
            age = (index - cut) / float(first.fps)
            if amount and age < settle:
                fraction = age / settle
                weight = 1 - fraction * fraction * (3 - 2 * fraction)
                frame = corrected(frame, gain, offset, amount * weight)
            yield frame


def join(path, following, settings, out_dir):
    overlap = settings.get("overlap", -1)
    limit = settings.get("max_overlap", 24)
    window = max(overlap, limit, 5)
    first = Clip(path, window, keep_tail=True)
    second = Clip(following, window + 12, keep_tail=False)
    if abs(float(second.aspect / first.aspect) - 1) > 0.01:
        raise Refused("the clips have different aspect ratios", "crop or pad the continuation to the original display shape")
    if abs(float(second.fps / first.fps) - 1) > 0.001:
        raise Refused("the frame rates differ by more than 0.1%", "export both clips at the same frame rate")
    if overlap >= 0 and (overlap > first.count or second.count - overlap < 3):
        raise Refused("too few pictures remain for that overlap", "use a smaller overlap or supply longer clips")
    tail, head, warnings = list(first.tail), second.head, []
    count, error, runner_up = overlap_for(tail, head, min(limit, first.count, second.count),
                                          overlap, warnings)
    remaining = second.count - count
    if remaining < 3:
        raise Refused("fewer than three pictures remain after removing the overlap", "use a longer continuation")
    maximum = min(6, remaining - 3) if settings.get("smooth_motion", True) else 0
    skipped, before, after = pause_at_join(tail, head[count:], maximum)
    cut = count + skipped
    if count:
        gain, offset = fit(tail[-count:], head[:count])
    else:
        gain, offset = fit(*aligned(tail[-1], head[0])[:2])
    if np.any((gain <= 0.7) | (gain >= 1.4) | (np.abs(offset) >= 40)):
        warnings.append("Color correction reached a gain or offset limit.")
    gain, offset = gain.clip(0.7, 1.4), offset.clip(-40, 40)
    amount, settle = settings.get("match_color", 1), settings.get("settle", 1)
    if not settle:
        amount = 0      # no time to fade out means no correction
    for name, clip in (("first clip", first), ("continuation", second)):
        if clip.uneven:
            warnings.append(f"The {name} has slightly uneven frame times. The joined video has even ones.")
    left, right, _ = aligned(tail[-1], head[cut])
    step_before = float(np.abs(left.mean(axis=0) - right.mean(axis=0)).mean())
    step_after = float(np.abs(left.mean(axis=0) - corrected(right, gain, offset, amount).mean(axis=0)).mean())
    sound = settings.get("sound", "both")
    output = Path(out_dir) / "joined.mp4"
    report = Path(out_dir) / "join.json"
    with tempfile.TemporaryDirectory(dir=out_dir) as temp:
        picture = Path(temp) / "picture.mp4"
        encode(first, edit_pictures(first, second, cut, gain, offset, amount, settle), picture)
        audio_segments(first, second, cut, sound, picture, output)
    report.write_text(json.dumps({
        "frames_repeated": count, "frames_skipped": skipped,
        "join_time": float(first.count / first.fps), "match_error": error,
        "runner_up_error": runner_up, "color_gain": gain[::-1].tolist(),
        "color_offset": offset[::-1].tolist(), "color_step_before": step_before,
        "color_step_after": step_after, "speed_before": before, "speed_after": after,
        "sound": sound, "warnings": warnings,
    }, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return {"video": str(output), "report": str(report)}
