"""Hide the faces in a photo for good: find them at several sizes, then average each into a few large patches."""
import math
import os

import cv2
import numpy as np

import photos
import portrait

LOOKS = (320, 960, 1920)    # long sides to look at: a close-up is only found small, a far face only found large
CANDIDATES = 5000           # possible faces to weigh up: each face gives several, a crowd hundreds
SAME = 0.3                  # overlap from which two looks have found the same face
PATCHES = 4                 # patches along a hidden area: two or three across the face itself, too few for any feature


class NoFace(ValueError):
    """Nothing was found to hide, so the photo must not come back looking safe."""


def find(bgr, confidence, detector_factory):
    """Boxes (x, y, width, height) of the faces in full-size pixels, each face once."""
    picture = portrait._to_uint8(bgr)
    height, width = picture.shape[:2]
    longest = max(height, width)
    boxes, scores = [], []
    for side in sorted({min(longest, look) for look in LOOKS}):
        size = (max(1, round(width * side / longest)), max(1, round(height * side / longest)))
        seen = picture if size == (width, height) else cv2.resize(picture, size, interpolation=cv2.INTER_AREA)
        detector = detector_factory(size, confidence)
        detector.setTopK(CANDIDATES)
        found = detector.detect(seen)[1]
        for face in () if found is None else found:
            across, down = width / size[0], height / size[1]
            boxes.append((float(face[0]) * across, float(face[1]) * down, float(face[2]) * across, float(face[3]) * down))
            scores.append(float(face[14]))
    return [boxes[i] for i in cv2.dnn.NMSBoxes(boxes, scores, 0.0, SAME)] if boxes else []


def _hide(result, bgr, box, grow, style):
    """Replace an oval around the box in `result`. False when the box lies outside the picture."""
    height, width = bgr.shape[:2]
    middle = (box[0] + box[2] / 2, box[1] + box[3] / 2)
    reach = (box[2] * (0.5 + grow) + 1, box[3] * (0.5 + grow) + 1)
    left, top = max(0, math.floor(middle[0] - reach[0])), max(0, math.floor(middle[1] - reach[1]))
    right, bottom = min(width, math.ceil(middle[0] + reach[0])), min(height, math.ceil(middle[1] + reach[1]))
    if left >= right or top >= bottom:
        return False
    area = bgr[top:bottom, left:right]
    patch = 2 * max(reach) / PATCHES
    few = (max(1, round((right - left) / patch)), max(1, round((bottom - top) / patch)))
    hidden = cv2.resize(cv2.resize(area, few, interpolation=cv2.INTER_AREA), (right - left, bottom - top),
                        interpolation=cv2.INTER_NEAREST if style == "pixelate" else cv2.INTER_LINEAR)
    across = (np.arange(left, right) + 0.5 - middle[0]) / reach[0]
    down = (np.arange(top, bottom) + 0.5 - middle[1]) / reach[1]
    np.copyto(result[top:bottom, left:right], hidden, where=(across ** 2 + down[:, None] ** 2 <= 1)[..., None])
    return True


def hide(path, settings, out_dir, detector_factory):
    bgr, alpha, icc = portrait._read_photo(path)
    if alpha is not None:
        bgr[alpha == 0] = 0         # a cutout still stores the people who were cut away
    # One thread, as for the other photo tools, so that every computer writes the same file.
    threads = cv2.getNumThreads()
    try:
        cv2.setNumThreads(1)
        result, count = bgr.copy(), 0
        for box in find(bgr, float(settings.get("confidence", 0.4)), detector_factory):
            count += _hide(result, bgr, box, float(settings.get("grow", 0.3)), settings.get("style", "blur"))
    finally:
        cv2.setNumThreads(threads)
    if not count:
        raise NoFace("no face was found, so nothing in this photo would be hidden")
    if alpha is not None:
        result = np.dstack([result, alpha])
    out = os.path.join(out_dir, "hidden.png")
    photos.write(out, result, icc)      # writes only the picture and its colours: no location, no small copy of the original
    faces = "1 face" if count == 1 else f"{count} faces"
    return {"path": out, "format": "png", "props": {
        "width": result.shape[1], "height": result.shape[0], "format": "png", "faces": count,
        "warnings": [f"hid {faces}. Look for faces that were missed before you share the photo"]}}
