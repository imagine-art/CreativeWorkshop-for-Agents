"""Plan multicamera cuts against explicit picture and sound coverage."""

from dataclasses import dataclass
from fractions import Fraction
import heapq
import math

from mic_sync import Stop


MICROS = 1_000_000
COMMON_RATES = {
    Fraction("23.976"): Fraction(24000, 1001),
    Fraction("29.97"): Fraction(30000, 1001),
    Fraction("59.94"): Fraction(60000, 1001),
    Fraction("119.88"): Fraction(120000, 1001),
}


@dataclass(frozen=True)
class Coverage:
    angle: str
    start: Fraction
    end: Fraction


def frame_rate(fps, nominal):
    chosen = Fraction(str(fps)) if fps else Fraction(nominal)
    chosen = COMMON_RATES.get(chosen, chosen)
    if not 1 <= chosen <= 120:
        raise Stop("multicam.frame-rate", "the output frame rate must be from 1 to 120",
                   "Choose zero for a supported first-angle rate, or set fps explicitly.")
    return chosen.limit_denominator(1_000_000)


def merge_ranges(ranges):
    merged = []
    for start, end in sorted(ranges):
        if start >= end:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1] = merged[-1][0], max(end, merged[-1][1])
        else:
            merged.append((start, end))
    return merged


def output_range(pictures, sound):
    shared = merge_ranges((max(p.start, left), min(p.end, right))
                          for p in pictures for left, right in sound)
    if not shared:
        raise Stop("multicam.no-coverage", "the main sound and pictures never overlap",
                   "Choose sound and cameras recorded during the same take.")
    if len(shared) > 1:
        left, right = shared[0][1], shared[1][0]
        raise Stop("multicam.coverage-gap", f"picture or main sound is missing from {float(left):.6f} "
                   f"to {float(right):.6f} s on the reference clock",
                   "Supply the missing media, choose continuous main sound, or split the take at the gap.")
    return shared[0]


def select_sound(selection, external, angles, sounds, pictures):
    if selection == "external" or (selection == "auto" and external):
        if not external:
            raise Stop("multicam.main-sound", "there is no external recording",
                       "Supply an audio input or choose a camera angle for main_sound.")
        return "external", output_range(pictures, sounds["external"])
    if selection != "auto":
        if selection not in angles:
            raise Stop("multicam.main-sound", f"unknown main sound angle {selection!r}",
                       "Choose auto, external, or an angle ID from cameras.json.")
        return selection, output_range(pictures, sounds[selection])
    for angle in angles:
        try:
            return angle, output_range(pictures, sounds[angle])
        except Stop as exc:
            if exc.code not in ("multicam.coverage-gap", "multicam.no-coverage"):
                raise
    raise Stop("multicam.main-sound", "no camera has continuous sound across its shared picture range",
               "Supply a continuous external recording or split the take at the gaps.")


def _bad_edit(message):
    return Stop("multicam.edit", message, "Use ordered cut times within the output range and valid angle names.")


def edit_mode(switch, layout, edit, speakers):
    if layout == "side-by-side":
        if switch != "auto" or edit is not None:
            raise Stop("multicam.layout", "side-by-side uses fixed sides and cannot use a switch mode or edit file",
                       "Use switch auto and remove the edit file, or choose cut layout.")
        return "side-by-side"
    if edit is None:
        if switch == "list":
            raise _bad_edit("list mode requires an edit file")
        return ("speaker" if speakers else "fixed-times") if switch == "auto" else switch
    if switch == "speaker":
        raise _bad_edit("speaker mode cannot use an edit file")
    if (not isinstance(edit, dict) or edit.get("version") != 1
            or edit.get("timebase") != "microseconds" or not isinstance(edit.get("cuts"), list)
            or not all(isinstance(row, dict) for row in edit["cuts"])):
        raise _bad_edit("expected version 1, a microseconds timebase, and a cuts array")
    if edit.get("replayable") is False:
        raise _bad_edit("this side-by-side cut list cannot be replayed as a single-angle edit")
    has_angles = ["angle" in row for row in edit["cuts"]]
    if any(has_angles) and not all(has_angles):
        raise _bad_edit("every cut must name an angle, or every cut must give only a time")
    mode = "list" if has_angles and all(has_angles) else "fixed-times"
    if switch != "auto" and switch != mode:
        raise _bad_edit(f"the supplied edit requires {mode} mode")
    return mode


def frame_cut(start, angle, fps):
    # Integer frame indices make an emitted cut list lossless when a
    # fractional frame boundary cannot be represented in microseconds.
    return {"start": round(Fraction(start, 1) / fps * MICROS), "frame": start, "angle": angle}


def supplied_frames(edit, fps, count, angles, mode):
    rows = edit["cuts"]
    last = -1
    exact = edit.get("fps") == str(fps)
    for row in rows:
        start = row.get("start")
        if type(start) is not int or not 0 <= start:
            raise _bad_edit("cut times must be nonnegative integer microseconds")
        at = math.ceil(Fraction(start, MICROS) * fps)
        # An edited timestamp takes precedence over a stale replay frame.
        exact_frame = row.get("frame")
        if exact and type(exact_frame) is int and exact_frame >= 0:
            if frame_cut(exact_frame, None, fps)["start"] == start:
                at = exact_frame
        if not last < at < count:
            raise _bad_edit(f"cut at {start / MICROS:.6f} s is out of range or shares a frame with another cut")
        last = at
        angle = row.get("angle")
        if mode == "list" and angle not in angles:
            raise _bad_edit(f"unknown angle {angle!r} at {start / MICROS:.6f} s")
        yield at, angle


def plan_cuts(mode, angles, pictures, bounds, fps, minimum, edit=None, proposals=()):
    """Return cuts on frame boundaries, preserving supplied choices exactly."""
    first, end = bounds
    count = math.floor((end - first) * fps)
    if count < 1:
        raise Stop("multicam.no-coverage", "the shared range is shorter than one output frame",
                   "Use a longer range of shared sound and picture.")
    available = {angle: [] for angle in angles}
    for angle in angles:
        for left, right in merge_ranges((p.start, p.end) for p in pictures if p.angle == angle):
            begin_frame = max(0, math.ceil((left - first) * fps))
            end_frame = min(count, math.ceil((right - first) * fps))
            if begin_frame < end_frame:
                available[angle].append((begin_frame, end_frame))

    if mode == "list":
        requested = list(supplied_frames(edit, fps, count, angles, mode))
        if not requested or requested[0][0] != 0:
            raise _bad_edit("a named cut list must start at time zero")
        for (at, angle), (until, _) in zip(requested, requested[1:] + [(count, None)]):
            for left, right in available[angle]:
                if left <= at < right:
                    if right >= until:
                        break
                    at = right
            else:
                raise _bad_edit(f"angle {angle!r} has no picture at {float(Fraction(at, 1) / fps):.6f} s")
        cuts = []
        for row, (at, angle) in zip(edit["cuts"], requested):
            cut = frame_cut(at, angle, fps)
            # Preserve an authored time when it was rounded onto the frame
            # grid, also keeping it stable when the report is replayed.
            authored = row.get("requested_start", row["start"])
            if authored != cut["start"]:
                cut["requested_start"] = authored
            cuts.append(cut)
        return count, cuts

    supplied = edit is not None
    if supplied:
        proposed = dict(supplied_frames(edit, fps, count, angles, mode))
        authored_times = dict(zip(proposed, (row["start"] for row in edit["cuts"])))
    elif mode == "speaker":
        proposed = dict(proposals)
    else:
        proposed = {}
    minimum_frames = math.ceil(Fraction(str(minimum)) * fps)
    if mode == "fixed-times" and not supplied:
        proposed = dict.fromkeys(range(minimum_frames, count - minimum_frames + 1, minimum_frames))
    # Work only at decisions and coverage boundaries, even for a long take.
    boundaries = {0, *proposed, *(right for spans in available.values() for _, right in spans)}
    if mode in ("side-by-side", "speaker"):
        boundaries.update(left for spans in available.values() for left, _ in spans)
    cuts = []
    active = None
    # The person to show. It outlives the moment of the change, because the
    # cut may have to wait for the minimum shot or for that camera's picture.
    wanted = next((angle for at, angle in sorted(proposed.items()) if at < minimum_frames), None) \
        if mode == "speaker" else None
    queue, last = sorted(boundaries), -1
    while queue:
        at = heapq.heappop(queue)
        if at >= count:
            break
        if at == last:
            continue
        last = at
        if mode == "speaker" and at:
            wanted = proposed.get(at, wanted)
        present = [angle for angle in angles if any(left <= at < right for left, right in available[angle])]
        if not present:
            raise Stop("multicam.coverage-gap", f"no picture at frame {at}",
                       "Supply picture for this part of the recording.")
        if mode == "side-by-side":
            pair = [angle if angle in present else None for angle in angles[:2]]
            choice = pair if any(pair) else present[0]
        elif active not in present:
            choice = wanted if wanted in present else present[0]
        elif mode == "speaker":
            choice = active
            if wanted != active and wanted in present:
                ready = cuts[-1]["frame"] + minimum_frames
                if at >= ready:
                    choice = wanted
                else:
                    heapq.heappush(queue, ready)
        elif at in proposed and (supplied or at - cuts[-1]["frame"] >= minimum_frames):
            order = angles[angles.index(active) + 1:] + angles[:angles.index(active) + 1]
            choice = next(angle for angle in order if angle in present)
        else:
            choice = active
        if choice != active or (supplied and at in proposed):
            cut = frame_cut(at, choice, fps)
            if supplied and at in authored_times and authored_times[at] != cut["start"]:
                cut["requested_start"] = authored_times[at]
            cuts.append(cut)
            active = choice
    return count, cuts
