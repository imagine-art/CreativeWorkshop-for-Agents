"""Join screenshots of a scrolled page into one long picture, by the rows that two of them share."""
import os

import cv2
import numpy as np

import photos

CELLS = 96              # each row of pixels is compared as this many averages
SAME = 10               # levels that two averages may differ, for screenshots that were saved as JPEG
EDGE = 0.03             # share of the width on the right where a scroll bar may move
LEAST = 12              # rows of lettering or pictures that two screenshots must share


class Unsuitable(ValueError):
    """Readable screenshots that do not form one page."""


def _rows(picture):
    """Every row as a few averages, whether it differs from the row above, and the level of its background."""
    grey = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)
    grey = grey[:, :max(1, round(grey.shape[1] * (1 - EDGE)))]
    cells = cv2.resize(grey, (min(CELLS, grey.shape[1]), grey.shape[0]), interpolation=cv2.INTER_AREA).astype(np.int16)
    changes = np.abs(np.diff(cells, axis=0, prepend=cells[:1])).max(axis=1) > SAME
    return cells, changes, np.median(cells, axis=1, keepdims=True).astype(np.int16)


def _compare(upper, lower, shift):
    """For each row of the lower screenshot: 1 where it shows the same as the upper one, -1 where not.

    0 where the same says nothing, as inside a plain area.
    """
    (a, changes_a, _), (b, changes_b, ground) = upper, lower
    count = min(len(a) - shift, len(b))
    a, b, ground = a[shift:shift + count], b[:count], ground[:count]
    differ = np.abs(a - b) > SAME
    changes = changes_a[shift:shift + count] | changes_b[:count]
    # A short word fills few cells, so a row is judged by the cells that are not background.
    ink = (np.abs(a - ground) > SAME) | (np.abs(b - ground) > SAME)
    same = differ.sum(axis=1) <= 0.15 * ink.sum(axis=1)
    return np.where(same, np.where(changes, 1, 0), -1)


def _best_part(marks):
    """(sum, start, end) of the stretch of rows with the highest sum. A button that floats over the page may interrupt it."""
    total = np.concatenate(([0], np.cumsum(marks)))
    lowest = np.minimum.accumulate(total)
    end = int(np.argmax(total - lowest))
    start = int(np.flatnonzero(total[:end + 1] == lowest[end])[-1])
    return int(total[end] - lowest[end]), start, end


def overlap(upper, lower):
    """(shift, start, end): rows start to end of the lower screenshot are shift rows further down in the upper one.

    None when they share nothing, and a shift of 0 when both show the same.
    """
    if len(upper[0]) == len(lower[0]):
        still = _compare(upper, lower, 0)
        if (still < 0).sum() <= 0.02 * max(1, (still != 0).sum()):
            return 0, 0, len(still)
    found = []
    for shift in range(1, len(upper[0]) - LEAST):
        marks = _compare(upper, lower, shift)
        score, start, end = _best_part(marks)
        if score >= LEAST and score >= 0.6 * (marks[start:end] != 0).sum():
            found.append((score, -shift, start, end))
    if not found:
        return None
    score, shift, start, end = max(found)
    if any(other[0] > 0.5 * score and abs(other[1] - shift) > 3 for other in found):
        raise Unsuitable("two screenshots fit together in more than one way, because the page repeats itself there")
    return -shift, start, end


def _chain(rows, names):
    """How each screenshot sits on the one before."""
    joints = [overlap(upper, lower) for upper, lower in zip(rows, rows[1:])]
    apart = [f"{names[n]} and {names[n + 1]}" for n, joint in enumerate(joints) if joint is None]
    if apart:
        raise Unsuitable(f"these screenshots do not share any lines: {', '.join(apart)}")
    return joints


def _bars(upper, lower, joint):
    """Heights of the bars at the top and the bottom that stayed in place while the page moved."""
    shift, start, _ = joint
    moved, still = _compare(upper, lower, shift), _compare(upper, lower, 0)
    top = start
    while top and not (still[top - 1] >= 0 > moved[top - 1]):       # a button over the first lines hides no bar
        top -= 1
    if start - top <= 0.015 * len(lower[0]):                        # only the shadow of the bar
        top = start
    count = min(len(upper[0]), len(lower[0]))
    ends = [tuple(part[-count:] for part in rows) for rows in (upper, lower)]
    changed = np.flatnonzero(_compare(*ends, 0) < 0)
    return top, count - 1 - int(changed[-1]) if len(changed) else 0


def _seam(lower, start, end):
    """A row to cut at: soon after the top bar, so that buttons at the bottom of the upper one stay out, and between two lines."""
    first = start + min(round(lower[0].shape[0] * 0.01), (end - start) // 4)
    empty = np.flatnonzero(np.ptp(lower[0][first:(start + end) // 2], axis=1) <= SAME)
    return first + int(empty[0]) if len(empty) else first


def _below_corners(upper, lower, shift, start, end):
    """The start of the shared rows, moved down past those where the upper screenshot is more solid.

    The round corners at the top of a window would otherwise leave gaps at the sides of the page."""
    if upper.shape[2] == 3:
        return start
    solid = [picture[..., 3].sum(axis=1, dtype=np.int64) for picture in (upper[start + shift:end + shift], lower[start:end])]
    gaps = np.flatnonzero(solid[1][:(end - start) // 2] < solid[0][:(end - start) // 2])
    return start + int(gaps[-1]) + 1 if len(gaps) else start


def _fit(pictures, names, level):
    """(pictures from the top of the page down, their rows, how each sits on the one before), with see-through parts
    seen on this grey."""
    rows = [_rows(photos.on_paper(picture, level)) for picture in pictures]
    try:
        joints = _chain(rows, names)
    except Unsuitable as reason:
        # Whoever reads a chat upwards has the end of the page first.
        try:
            joints = _chain(rows[::-1], names[::-1])
        except Unsuitable:
            raise reason from None
        pictures, rows = pictures[::-1], rows[::-1]
    keep = [0] + [n for n, (shift, _, _) in enumerate(joints, 1) if shift]      # the same screen twice adds nothing
    joints = [joint for joint in joints if joint[0]]
    if not joints:
        raise Unsuitable("the screenshots all show the same part of the page")
    return [pictures[n] for n in keep], [rows[n] for n in keep], joints


def _levels(pictures):
    """The greys to try behind see-through parts. The one least like the page is first: white lettering cannot be read
    on white, and round corners should not look like more of the page."""
    clear = [picture for picture in pictures if picture.shape[2] == 4]
    if not clear:
        return [255]
    light = sum(float((cv2.cvtColor(p, cv2.COLOR_BGRA2GRAY) * (p[..., 3] / 255)).sum()) for p in clear)
    return [0, 255] if light > 127 * sum(float((p[..., 3] / 255).sum()) for p in clear) else [255, 0]


def join(paths, settings, out_dir):
    names = [os.path.basename(path) for path in paths]
    loaded = [photos.read(path, see_through=True) for path in paths]
    pictures = [picture for picture, _ in loaded]
    if len({picture.shape[1] for picture in pictures}) > 1:
        raise Unsuitable("the screenshots have different widths: "
                         + ", ".join(f"{name} {picture.shape[1]}" for name, picture in zip(names, pictures)))
    levels = _levels(pictures)
    if len(levels) > 1:                     # some are see-through, such as the round corners of a window
        pictures = [picture if picture.shape[2] == 4 else cv2.cvtColor(picture, cv2.COLOR_BGR2BGRA)
                    for picture in pictures]
    try:
        pictures, rows, joints = _fit(pictures, names, levels[0])
    except Unsuitable as reason:
        if len(levels) == 1:
            raise
        try:
            pictures, rows, joints = _fit(pictures, names, levels[1])
        except Unsuitable:
            raise reason from None
    top, bottom = 0, len(pictures[-1])
    if str(settings.get("bars", "keep")) == "remove":
        bars = [_bars(upper, lower, joint) for upper, lower, joint in zip(rows, rows[1:], joints)]
        top, bottom = min(bar[0] for bar in bars), bottom - min(bar[1] for bar in bars)
    parts = []
    for picture, following, lower, (shift, start, end) in zip(pictures, pictures[1:], rows[1:], joints):
        seam = _seam(lower, _below_corners(picture, following, shift, start, end), end)
        if seam + shift <= top:
            raise Unsuitable("the screenshots do not follow each other down the page")
        parts.append(picture[top:seam + shift])
        top = seam
    parts.append(pictures[-1][top:max(bottom, top + 1)])
    page = np.concatenate(parts)
    out = os.path.join(out_dir, "long-screenshot.png")
    profiles = {icc for _, icc in loaded}
    photos.write(out, page, profiles.pop() if len(profiles) == 1 else None)
    return {"path": out, "format": "png", "props": {"width": page.shape[1], "height": page.shape[0], "format": "png",
                                                    "screenshots": len(paths), "used": len(pictures)}}
