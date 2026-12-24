"""One Y-up shot. Project numbered standing markers, drawing the nearest last."""
import json
import math
import os
import tempfile

import cv2
import numpy as np


def number(n, low, high):
    if type(n) not in (int, float) or not low <= n <= high:
        raise ValueError(f"Expected a number between {low} and {high}")
    return n


def endpoints(pair):
    if not isinstance(pair, list) or len(pair) != 2 or any(
            not isinstance(p, list) or len(p) != 3 for p in pair):
        raise ValueError("Each path needs a start and end in three dimensions")
    return np.array([[number(v, -100, 100) for v in p] for p in pair], dtype=float)


def shot(path):
    with open(path, "rb") as f:
        raw = f.read(65537)
    if len(raw) > 65536:
        raise ValueError("Shot plan exceeds 64 KiB")
    plan = json.loads(raw.decode("utf-8-sig"))
    if not isinstance(plan, dict):
        raise ValueError("Expected a shot object")
    seconds = number(plan.get("duration"), 0.25, 15)
    camera = endpoints(plan.get("camera", [[0, 1.5, 6], [0, 1.5, 4]]))
    target = endpoints(plan.get("target", [[0, 1, 0], [0, 1, 0]]))
    actors = plan.get("actors", [[[-0.65, 0, 1], [0.65, 0, 1]], [[0, 0, 0], [0, 0, 0]]])
    if not isinstance(actors, list) or not 1 <= len(actors) <= 12:
        raise ValueError("Expected 1 to 12 actor paths")
    return seconds, camera, target, [endpoints(p) for p in actors]


def unit(v):
    length = np.linalg.norm(v)
    if length < 1e-6:
        raise ValueError("Camera needs a distinct target away from the vertical axis")
    return v / length


def frame(size, focal, camera, target, actors, t):
    width, height = size
    image = np.full((height, width, 3), (44, 32, 27), np.uint8)
    mix = np.array([1 - t, t])
    eye = mix @ camera
    forward = unit(mix @ target - eye)
    right = unit(np.cross(forward, [0, 1, 0]))
    up = np.cross(right, forward)
    basis = np.array([right, -up, forward])

    def project(p):
        return tuple(np.rint([width/2, height/2] + p[:2] * focal / p[2]).astype(int))

    # Clip the metre grid against the near plane before the perspective divide.
    for i in range(-10, 11):
        for p, q in [([i, 0, -10], [i, 0, 10]), ([-10, 0, i], [10, 0, i])]:
            a, b = sorted((basis @ (p - eye), basis @ (q - eye)), key=lambda v: v[2])
            if b[2] <= 0.1:
                continue
            if a[2] < 0.1:
                a += (b - a) * ((0.1 - a[2]) / (b[2] - a[2]))
            cv2.line(image, project(a), project(b), (77, 60, 51), 1, cv2.LINE_AA)

    centres = [basis @ (mix @ path + [0, 0.9, 0] - eye) for path in actors]
    for index, p in sorted(enumerate(centres, 1), key=lambda item: -item[1][2]):
        if p[2] <= 0.1:
            continue
        x, y = project(p)
        r = max(1, round(0.2 * focal / p[2]))
        colour = (102, 184, 255) if index % 2 else (221, 218, 106)
        cv2.circle(image, (x, y - round(3.5*r)), r, colour, -1, cv2.LINE_AA)
        cv2.rectangle(image, (x-r, y-2*r), (x+r, y+round(4.5*r)), colour, -1)
        scale = min(1, r / 25)
        cv2.putText(image, str(index), (x-round(10*scale), y+round(10*scale)),
                    cv2.FONT_HERSHEY_SIMPLEX, scale, (25, 25, 25), 1, cv2.LINE_AA)
    return image


def render(path, settings, out_dir):
    seconds, camera, target, actors = shot(path)
    fps = number(settings.get("fps", 24), 8, 30)
    portrait = settings.get("portrait", False)
    if type(fps) is not int or type(portrait) is not bool:
        raise ValueError("Use an integer frame rate and a boolean portrait setting")
    size = (360, 640) if portrait else (640, 360)
    fov = number(settings.get("vertical_fov", 42), 15, 100)
    focal = size[1] / (2 * math.tan(math.radians(fov / 2)))
    count = round(fps * seconds)
    output = os.path.join(out_dir, "blocking.mp4")
    with tempfile.TemporaryDirectory(dir=out_dir) as tmp:
        clip = os.path.join(tmp, "preview.mp4")
        writer = cv2.VideoWriter(clip, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        try:
            if not writer.isOpened():
                raise RuntimeError("Could not open the MP4 encoder")
            for i in range(count):
                t = i / (count - 1)
                writer.write(frame(size, focal, camera, target, actors, t * t * (3 - 2 * t)))
        finally:
            writer.release()
        check = cv2.VideoCapture(clip)
        try:
            if not check.isOpened() or int(check.get(cv2.CAP_PROP_FRAME_COUNT)) != count or not check.grab():
                raise RuntimeError("Incomplete MP4 preview")
        finally:
            check.release()
        os.replace(clip, output)
    return {"path": output, "format": "mp4", "props": {
        "width": size[0], "height": size[1], "duration": count / fps, "has_audio": False, "fps": fps}}
