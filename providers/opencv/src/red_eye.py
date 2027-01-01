"""Take the red out of pupils that a flash lit up, and nothing else."""
import math
import os

import cv2
import numpy as np

import photos
import portrait

AREA = 128              # pixels: every eye is looked at this large, so small and large photos are judged alike
RED = 11.0              # least redness of a pupil. Redness is a* less half of b* of the Lab colours: skin has about 5, a brown iris 0
ABOVE = 8.0             # and how much more than the skin around the eye
LEAST, MOST = 0.06, 0.40        # width of a pupil, in distances between the eyes
FAINT, STRONG = (10.0, 0.10), (20.0, 0.30)     # how much redder than the skin, and how far from the eye it may then be:
                        # the face model is less exact on a tilted head, but a faint spot further off is an eyelid
ROUND = 0.6             # least part of the circle around it that a pupil fills
LID = 0.15              # a spot this much redder than the skin around a pupil is still skin, as a part of the redness of the pupil
FADE = 0.6              # most redness right around it, as a part of its own. An iris and an eyelid are not red
EASY = 0.6              # when the other eye of the face is red, this one needs only this part of RED, ABOVE and ROUND
PURE, APART = 0.46, 0.55        # least part of its red that is not in blue and green too, and the same away from the eye.
                        # Eyelids and brown irises have less
FULL = 0.6              # least part of it that is red itself. Red eyeliner is only a ring
ALONE, BACKED = 4.9, 4.5        # least likeness to a pupil (see _pupil) when only one eye of a face is red, and when
                        # the other one is red too but fainter
ALIKE = 0.6             # least size of the smaller pupil of a face, as a part of the larger
CLEAR = 0.8             # in how much of its surroundings that must hold. Red light on a cheek fails here


def points(value, wide, high):
    """[(x, y)] in pixels from the setting, or None to search."""
    pairs = [pair.strip().rstrip(",") for pair in str(value or "").split(";") if pair.strip()]
    if not pairs:
        return None
    try:
        found = [tuple(float(n) for n in pair.split(",")) for pair in pairs]
    except ValueError:
        found = []
    if not found or any(len(point) != 2 or not all(map(math.isfinite, point)) for point in found):
        raise ValueError("eyes needs places such as 410,320;560,318")
    found = [(x * wide, y * high) if max(x, y) <= 1.0 else (x, y) for x, y in found]
    if any(not (0 <= x <= wide and 0 <= y <= high) for x, y in found):
        raise ValueError(f"eyes has a place outside the photo, which is {wide} by {high} pixels")
    return found


def number(settings, name, usual, most):
    try:
        value = float(usual if settings.get(name) is None else settings[name])
    except (TypeError, ValueError):
        value = math.nan
    if not 0.0 <= value <= most:
        raise ValueError(f"{name} must be a number from 0 to {most:g}")
    return value


def redness(picture):
    """How much redder than skin or brown every spot is. Takes BGR from 0 to 1."""
    lab = cv2.cvtColor(picture, cv2.COLOR_BGR2LAB)
    return lab[..., 1] - 0.5 * np.maximum(lab[..., 2], 0)


def _pupil(picture, middle, reach, apart, by_hand, ease=1.0):
    """(x, y, radius, likeness) of the red pupil near a place, in pixels, or None. Likeness is high for a pure red, round,
    wide and central spot. It was weighed on real photos, with the red spots of eyelids and brows as the opposite.

    apart is the distance between the eyes, or what stands in for it when the place was given by hand."""
    scale = AREA / (2 * reach)
    move = np.array([[scale, 0, AREA / 2 - middle[0] * scale], [0, scale, AREA / 2 - middle[1] * scale]], np.float32)
    source, x0, y0 = picture, 0, 0
    if scale < 0.5:                             # shrink a large photo first, or thin lines would flicker
        x0, y0 = max(0, int(middle[0] - reach) - 2), max(0, int(middle[1] - reach) - 2)
        source = picture[y0:int(middle[1] + reach) + 3, x0:int(middle[0] + reach) + 3]
        blur = 0.4 / scale
        source = cv2.GaussianBlur(source, (0, 0), blur)
        move[0, 2] += x0 * scale
        move[1, 2] += y0 * scale
    view = cv2.warpAffine(source, move, (AREA, AREA), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    red = cv2.GaussianBlur(redness(view), (0, 0), 1.2)
    pure = 1 - view[..., :2].mean(axis=2) / np.maximum(view[..., 2], 0.01)
    unit = apart * scale
    y, x = np.mgrid[:AREA, :AREA].astype(np.float32)
    away = np.hypot(x - AREA / 2, y - AREA / 2)
    skin = float(np.median(red))
    near = away < (AREA / 2 if by_hand else STRONG[1] * unit)
    best = None
    peak = float(red[near].max())
    for part in (0.7, 0.55, 0.42, 0.32):        # a pupil stands out at several levels; take the widest that is still round
        chosen = None
        level = max(RED * ease, skin + ABOVE * ease, skin + part * (peak - skin))
        mask = (red > level).astype(np.uint8)
        outlines, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)      # a glint inside is part of it
        for outline in outlines:
            (cx, cy), radius = cv2.minEnclosingCircle(outline)
            full = np.zeros_like(mask)
            cv2.drawContours(full, [outline], -1, 1, -1)
            area = float(full.sum())
            if not LEAST * unit <= 2 * math.sqrt(area / math.pi) <= MOST * unit or area < ROUND * ease * math.pi * (radius + 0.5) ** 2:
                continue
            place = math.hypot(cx - AREA / 2, cy - AREA / 2)
            around = (np.hypot(x - cx, y - cy) > radius * 1.35 + 1) & (np.hypot(x - cx, y - cy) < radius * 1.8 + 2)
            inside = float(np.percentile(red[full > 0], 70))
            if float(mask[full > 0].mean()) < FULL:
                continue
            if by_hand:
                allowed, least = AREA / 2 - radius, PURE
            else:
                allowed = unit * np.interp(inside - skin, (FAINT[0] * ease, STRONG[0] * ease), (FAINT[1], STRONG[1]))
                least = APART if place > FAINT[1] * unit else PURE
            clean, width = float(np.median(pure[full > 0])), 2 * math.sqrt(area / math.pi) / unit
            if place > allowed or clean < least:
                continue
            if float((red[around] - min(skin, 5) <= FADE * (inside - min(skin, 5))).mean()) < CLEAR:
                continue
            worth = inside * (1 - place / AREA)
            if chosen is None or worth > chosen[0]:
                chosen = (worth, cx, cy, math.sqrt(area / math.pi) * 0.5 + radius * 0.5,
                          2.5 * clean + 4 * area / (math.pi * (radius + 0.5) ** 2) + 7 * width - 5 * place / unit)
        if chosen and (best is None or math.hypot(chosen[1] - best[1], chosen[2] - best[2]) < chosen[3]):
            best = chosen                   # the same spot, seen whole
    if best is None:
        return None
    _, cx, cy, radius, likeness = best
    return (cx - move[0, 2]) / scale + x0, (cy - move[1, 2]) / scale + y0, radius / scale, likeness


def _look(bgr, middle, reach, apart, by_hand, ease=1.0):
    """_pupil on the part of the photo around a place."""
    x0, y0 = max(0, int(middle[0] - 2 * reach) - 4), max(0, int(middle[1] - 2 * reach) - 4)
    crop = bgr[y0:max(0, int(middle[1] + 2 * reach) + 5), x0:max(0, int(middle[0] + 2 * reach) + 5)]
    if min(crop.shape[:2]) < 2:             # a face that hangs over the edge of the photo
        return None
    crop = crop.astype(np.float32) / float(np.iinfo(bgr.dtype).max)
    seen = _pupil(crop, (middle[0] - x0, middle[1] - y0), reach, apart, by_hand, ease)
    return seen and (seen[0] + x0, seen[1] + y0, *seen[2:])


def _darken(picture, middle, radius, strength):
    """Take the red out of one pupil, in place. The glint has little red, so it stays. An eyelid over the pupil stays too:
    what counts is how red a spot is between the skin around the pupil and the pupil itself."""
    reach = radius * 2 + 3
    x0, x1 = max(0, int(middle[0] - reach)), min(picture.shape[1], int(middle[0] + reach) + 2)
    y0, y1 = max(0, int(middle[1] - reach)), min(picture.shape[0], int(middle[1] + reach) + 2)
    top = float(np.iinfo(picture.dtype).max)
    part = picture[y0:y1, x0:x1].astype(np.float32) / top
    y, x = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    away = np.hypot(x - middle[0], y - middle[1])
    edge = np.clip((radius * 1.25 + 0.7 - away) / (radius * 0.3 + 0.8), 0, 1)
    dark = part[..., :2].mean(axis=2)                       # blue and green are what the pupil has without the glow
    glow = part[..., 2] - dark
    pure = glow / np.maximum(part[..., 2], 1e-3)
    pupil, around = pure[away < radius * 0.8], pure[(away > radius * 1.3 + 1) & (away < radius * 2 + 2)]
    least = max(0.0, float(np.percentile(around, 75))) if around.size else 0.0
    most = max(least + 0.1, float(np.percentile(pupil, 75)) if pupil.size else 0.0)
    share = np.clip(((pure - least) / (most - least) - LID) / 0.2, 0, 1)
    weight = (edge * share * strength)[..., None]
    black = np.repeat(np.minimum(dark * 0.8, 0.14 + 0.12 * dark)[..., None], 3, axis=2)      # a pale glow must not end as grey
    fresh = np.rint(np.clip(part * (1 - weight) + black * weight, 0, 1) * top).astype(picture.dtype)
    picture[y0:y1, x0:x1] = np.where(weight > 0, fresh, picture[y0:y1, x0:x1])


def correct(path, settings, out_dir, detector):
    bgr, alpha, icc = portrait._read_photo(path)
    strength = number(settings, "strength", 1.0, 1.0)
    size = number(settings, "size", 0.0, 0.5)
    high, wide = bgr.shape[:2]
    given = points(settings.get("eyes"), wide, high)
    faces, found, missed = 0, [], []
    threads = cv2.getNumThreads()
    try:
        cv2.setNumThreads(1)
        if given is None:
            for face in portrait._detect_faces(bgr, 0.6, detector):
                faces += 1
                pair = face["right_eye"], face["left_eye"]
                apart = max(math.dist(*pair), 0.3 * face["w"])
                seen = [_look(bgr, eye, 0.42 * apart, apart, False) for eye in pair]
                if (seen[0] is None) != (seen[1] is None):      # one red eye: look at the other less strictly
                    first = seen[0] or seen[1]
                    other = _look(bgr, pair[0] if seen[0] is None else pair[1], 0.42 * apart, apart, False, EASY)
                    if other and min(first[2], other[2]) < ALIKE * max(first[2], other[2]):
                        other = None
                    seen = [first, other] if first[3] >= (BACKED if other else ALONE) else []
                found += [eye for eye in seen if eye]
        else:
            seen_at = []
            for eye in given:
                pupil = None                                # must be at the place, or next to it
                for part in (size,) if size else (0.015, 0.03, 0.045, 0.06, 0.08, 0.12, 0.24):     # widen until the whole of a red pupil is in view
                    reach = max(4.0, part * min(high, wide))
                    seen = _look(bgr, eye, reach, reach * 2.4, True)
                    if seen and math.dist(seen[:2], eye) <= 2 * seen[2] and (pupil is None or math.dist(seen[:2], pupil[:2]) < seen[2] and seen[2] > pupil[2]):
                        pupil = seen
                seen_at.append((eye, pupil))
            for eye, pupil in seen_at:
                # A place beside a pupil that another place is closer to was meant for something else.
                if pupil and (math.dist(pupil[:2], eye) <= 1.3 * pupil[2] or not any(
                        other and math.dist(pupil[:2], other[:2]) <= pupil[2] and math.dist(other[:2], place) < math.dist(pupil[:2], eye)
                        for place, other in seen_at)):
                    found.append(pupil)
                else:
                    missed.append(eye)
        found = [eye for i, eye in enumerate(found)             # a face or a place can come twice
                 if all(math.dist(eye[:2], other[:2]) > max(eye[2], other[2]) for other in found[:i])]
        if found and strength > 0:
            bgr = bgr.copy()
            for x, y, radius, _ in found:
                _darken(bgr, (x, y), radius, strength)
    finally:
        cv2.setNumThreads(threads)
    result = np.dstack([bgr, alpha]) if alpha is not None else bgr
    out = os.path.join(out_dir, "red-eye.png")
    photos.write(out, result, icc)
    props = {"width": wide, "height": high, "format": "png", "faces": faces,
             "eyes": [{"x": round(x, 1), "y": round(y, 1), "radius": round(radius, 1)} for x, y, radius, _ in found]}
    if given is not None and missed:
        props["warnings"] = ["No red pupil was found at " + " and ".join(f"{x:.0f},{y:.0f}" for x, y in missed) + ". Point at its middle, or give another size."]
    elif not found:
        props["warnings"] = ["No red eyes were found, so the photo is unchanged. " + (
            "Name them with eyes if there are some." if faces else "No face was found either. Name the red eyes with eyes.")]
    return {"path": out, "format": "png", "props": props}
