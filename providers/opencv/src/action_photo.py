"""One picture that shows a moving subject at several moments: a jump, a trick, a thrown ball.

The camera stands still, so the middle value of each pixel over time is the empty background. Whatever differs from it
in a picture is the subject, and the chosen moments are laid back onto that background in the order they happened.
"""
import os

import cv2
import numpy as np

import surface

SAMPLES = 60              # pictures looked at: enough to space the moments well, small enough to hold in memory
LONG_SIDE = 2160          # larger pictures are scaled down to this
SMALLEST = 0.0005         # share of the picture a change must cover to count as a subject and not as noise
COMPANION = 0.2           # a second moving thing, such as a ball, is kept when it is this large next to the largest
MOVED = 0.5               # share of the picture that may differ before the camera itself must have moved


class Unreadable(Exception):
    pass


class Unsuitable(Exception):
    pass


def _open(path):
    video = cv2.VideoCapture(path)
    video.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)            # a phone held upright records sideways, with a note
    return video


def read(path, start, end):
    """Up to SAMPLES pictures spread evenly between start and end seconds (end 0 means the last picture)."""
    video = _open(path)
    fps = video.get(cv2.CAP_PROP_FPS) or 30.0
    total = 0
    while video.grab():                                    # some files state a wrong length, so count them
        total += 1
    video.release()
    if not total:
        raise Unreadable("no picture could be read from this file")
    first = int(round(start * fps))
    last = total - 1 if end <= 0 else min(total - 1, int(round(end * fps)))
    if last - first < 2:
        raise Unsuitable("the chosen part of the video is shorter than three pictures")
    wanted = set(np.linspace(first, last, min(SAMPLES, last - first + 1)).round().astype(int).tolist())
    video, frames = _open(path), []
    for index in range(last + 1):
        if not video.grab():
            break
        if index in wanted:
            ok, picture = video.retrieve()
            if ok:
                scale = min(1.0, LONG_SIDE / max(picture.shape[:2]))
                if scale < 1:
                    picture = cv2.resize(picture, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                frames.append(picture)
    video.release()
    if len(frames) < 3:
        raise Unreadable("fewer than three pictures could be read from the chosen part")
    return np.stack(frames)


def background(frames):
    """The per-pixel median, in strips so that large pictures do not need several times their memory."""
    result = np.empty(frames.shape[1:], np.uint8)
    for top in range(0, result.shape[0], 128):
        result[top:top + 128] = np.median(frames[:, top:top + 128], axis=0).astype(np.uint8)
    return result


def subject(picture, empty, threshold):
    """A mask of what moves in this picture: speckles removed, holes filled, only the main shapes kept."""
    difference = cv2.GaussianBlur(cv2.absdiff(picture, empty), (5, 5), 0).max(axis=2)
    mask = (difference > threshold * 255).astype(np.uint8) * 255
    size = max(3, round(min(mask.shape) / 200)) | 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    outlines = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    areas = [cv2.contourArea(outline) for outline in outlines]
    least = max(SMALLEST * mask.size, COMPANION * max(areas, default=0))
    clean = np.zeros_like(mask)
    cv2.drawContours(clean, [o for o, area in zip(outlines, areas) if area >= least], -1, 255, cv2.FILLED)
    return clean


def choose(masks, moments, spacing):
    """Indices of the pictures to show: evenly along the path the subject travelled, or evenly in time."""
    seen = [i for i, mask in enumerate(masks) if mask.any()]
    if len(seen) < 2:
        raise Unsuitable("nothing was found moving in front of a still background")
    places = []
    for i in seen:
        m = cv2.moments(masks[i], binaryImage=True)
        places.append((m["m10"] / m["m00"], m["m01"] / m["m00"]))
    steps = np.linalg.norm(np.diff(np.array(places), axis=0), axis=1)
    if spacing == "distance" and steps.sum() > 0:
        along = np.concatenate([[0.0], np.cumsum(steps)])
    else:
        along = np.array(seen, float)
    picked = [seen[int(np.abs(along - target).argmin())] for target in np.linspace(along[0], along[-1], moments)]
    return sorted(set(picked))


def make(path, settings, out_dir):
    moments = int(settings.get("moments", 5))
    threshold = float(settings.get("threshold", 0.1))
    fade = float(settings.get("fade", 0.0))
    frames = read(path, float(settings.get("start", 0.0)), float(settings.get("end", 0.0)))
    empty = background(frames)
    masks = [subject(frame, empty, threshold) for frame in frames]
    if float(np.median([np.count_nonzero(mask) / mask.size for mask in masks])) > MOVED:
        raise Unsuitable("most of the picture changes from moment to moment, so the camera was not still")
    picked = choose(masks, moments, settings.get("spacing", "distance"))
    result = empty.astype(np.float32)
    soft = max(3, round(min(empty.shape[:2]) / 300)) | 1
    for order, index in enumerate(picked):
        strength = 1 - fade * (1 - order / max(1, len(picked) - 1))      # the last moment is always solid
        alpha = cv2.GaussianBlur(masks[index], (soft, soft), 0).astype(np.float32)[..., None] / 255 * strength
        result = result * (1 - alpha) + frames[index] * alpha
    shown = surface.Clip(path)
    if shown.display_width != shown.size[0]:            # pixels that are not square, as in DV and DVD footage
        wide = max(1, round(result.shape[1] * shown.display_width / shown.size[0]))
        result = cv2.resize(np.ascontiguousarray(result), (wide, result.shape[0]), interpolation=cv2.INTER_CUBIC)
        height, width = result.shape[:2]
    out = os.path.join(out_dir, "action-photo.png")
    ok, data = cv2.imencode(".png", result.clip(0, 255).round().astype(np.uint8))
    if not ok:
        raise OSError("the picture could not be written")
    data.tofile(out)                                       # imwrite fails on non-Latin Windows paths
    height, width = result.shape[:2]
    return {"path": out, "format": "png", "props": {"width": width, "height": height, "moments": len(picked)}}
