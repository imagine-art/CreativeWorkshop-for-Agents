"""Estimate a dominant similarity transform, never a camera pose."""
import math

import cv2
import numpy as np


def measure(a, b):
    height, width = a.shape
    points = cv2.goodFeaturesToTrack(a, maxCorners=400, qualityLevel=0.012, minDistance=6)
    if points is None or len(points) < 12:
        return {"unknown": "too_few_details"}

    # A track should lead back to its starting point. Discard points that
    # disappear behind a subject or land outside the next picture.
    opts = dict(winSize=(21, 21), maxLevel=3)
    moved, ok, error = cv2.calcOpticalFlowPyrLK(a, b, points, None, **opts)
    back, reverse_ok, _ = cv2.calcOpticalFlowPyrLK(b, a, moved, None, **opts)
    good = (ok[:, 0] == 1) & (reverse_ok[:, 0] == 1) & (error[:, 0] < 24)
    good &= np.linalg.norm((back-points)[:, 0], axis=1) < 1.5
    good &= ((moved[:, 0] >= 0) & (moved[:, 0] < (width, height))).all(axis=1)
    src, dst = points[good, 0], moved[good, 0]
    if len(src) < max(12, len(points) * .25):
        return {"unknown": "lost_tracks"}

    transform, mask = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=2)
    if transform is None or not np.isfinite(transform).all():
        return {"unknown": "no_consensus"}
    agree = mask.ravel().astype(bool)
    inliers = src[agree]
    if len(inliers) < 12 or agree.mean() < .6:
        return {"unknown": "no_consensus"}
    # A single textured object against an empty wall is a poor guide.
    area = cv2.contourArea(cv2.convexHull(inliers)) / (width * height)
    if area < .18:
        return {"unknown": "localized_tracks"}

    center = np.array([(width-1)/2, (height-1)/2])
    dx, dy = transform[:, :2] @ center + transform[:, 2] - center
    return {"dx": round(dx / width, 6), "dy": round(dy / height, 6),
            "clockwise_degrees": round(math.degrees(math.atan2(transform[1, 0], transform[0, 0])), 4),
            "scale": round(math.hypot(transform[0, 0], transform[1, 0]), 6),
            "inliers": len(inliers), "tracks": len(src), "coverage": round(area, 4)}


def analyze(path, rate):
    cap = cv2.VideoCapture(path)
    try:
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
        fps = cap.get(cv2.CAP_PROP_FPS)
        fps = fps if math.isfinite(fps) and fps > 0 else 30
        first = previous = None
        clock = -1
        index = 0
        target = 0
        pairs = []
        fallback = False
        while cap.grab():
            stamp = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if first is None:
                first = stamp
            now = stamp - first
            if not math.isfinite(now) or now <= clock:
                now = 0 if index == 0 else clock + 1/fps
                fallback = True
            clock = now
            index += 1
            if now + 1e-6 < target:
                continue
            target = (math.floor(now * rate + 1e-6) + 1) / rate
            ok, frame = cap.retrieve()
            if not ok:
                raise ValueError("A sampled picture could not be decoded")
            h, w = frame.shape[:2]
            if min(w, h) < 16:
                raise ValueError("Pictures need at least 16 pixels on each side")
            size = max(w, h)
            if size > 768:
                frame = cv2.resize(frame, (max(1, round(768*w/size)), max(1, round(768*h/size))),
                                   interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if previous is not None:
                result = measure(previous, gray) if previous.shape == gray.shape else {"unknown": "size_changed"}
                pairs.append({"from": round(last, 6), "to": round(now, 6), **result})
            previous, last = gray, now
        if previous is None:
            raise ValueError("No readable video frames")
        return {"rate": rate, "estimated_timing": fallback, "intervals": pairs,
                "measured": sum("unknown" not in p for p in pairs)}
    finally:
        cap.release()
