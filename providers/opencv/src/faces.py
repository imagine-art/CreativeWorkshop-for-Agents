"""Find every face in a photo, from one that fills the picture to the small ones at the back of a crowd."""
import json
import math
import os

import cv2

import portrait

LOOKS = (320, 960, 1920)    # long sides to look at: a close-up is only found small, a far face only found large
SAME = 0.3                  # overlap from which two looks have found the same face
POINTS = ("right_eye", "left_eye", "nose", "right_mouth", "left_mouth")


def find(bgr, confidence, detector_factory):
    """Faces from every look, each one once, from left to right."""
    longest = max(bgr.shape[:2])
    sides = [side for side in LOOKS if side < longest] + [min(longest, LOOKS[-1])]
    found = [face for side in dict.fromkeys(sides)
             for face in portrait._detect_faces(bgr, confidence, detector_factory, side)]
    boxes = [(face["x"], face["y"], face["w"], face["h"]) for face in found]
    kept = cv2.dnn.NMSBoxes(boxes, [face["score"] for face in found], 0.0, SAME) if found else ()
    return sorted((found[i] for i in kept), key=lambda face: (face["x"] + face["w"] / 2, face["y"] + face["h"] / 2))


def _box(face, width, height):
    """Whole pixels that hold the face and stay inside the picture."""
    left, top = max(0, math.floor(face["x"])), max(0, math.floor(face["y"]))
    right, bottom = min(width, math.ceil(face["x"] + face["w"])), min(height, math.ceil(face["y"] + face["h"]))
    return [left, top, right - left, bottom - top]


def report(path, settings, out_dir, detector_factory):
    bgr, alpha, _ = portrait._read_photo(path)
    if alpha is not None:
        bgr[alpha == 0] = 0         # a cutout still stores the people who were cut away
    height, width = bgr.shape[:2]
    faces = [{"id": n, "box": _box(face, width, height), "confidence": round(face["score"], 3),
              "points": {name: [round(v) for v in face[name]] for name in POINTS}}
             for n, face in enumerate(find(bgr, float(settings.get("confidence", 0.7)), detector_factory), 1)]
    out = os.path.join(out_dir, "faces.json")
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        json.dump({"width": width, "height": height, "count": len(faces), "faces": faces}, f, indent=2)
    return {"path": out, "format": "json", "props": {"count": len(faces)}}
