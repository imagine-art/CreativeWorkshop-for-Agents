"""Spinning disc (phenakistoscope): one picture per sector, each turned to face the centre.

The sectors pass in order when the disc is spun counterclockwise as seen from its printed side, which is clockwise for
someone behind it who looks through the slits into a mirror.
"""
import math
import os
import struct
import zlib

import cv2
import numpy as np

DPI = 300


def sample_times(duration, start, length, frames):
    """Evenly spaced moments of one loop; the end is left out so the loop does not stutter."""
    end = duration if length <= 0 else min(duration, start + length)
    if start >= end:
        raise ValueError("the start is past the end of the video")
    return [start + (end - start) * i / frames for i in range(frames)]


def _frames(path, settings, count):
    capture = cv2.VideoCapture(path)
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if not capture.isOpened() or fps <= 0 or total <= 0:
            raise ValueError("this file cannot be read as a video")
        times = sample_times(total / fps, float(settings.get("start", 0)), float(settings.get("length", 0)), count)
        wanted = [min(total - 1, int(t * fps + 1e-6)) for t in times]
        frames, position, frame = [], 0, None
        for index in wanted:                    # reading forward is exact where seeking is not
            while position <= index:
                ok, read = capture.read()
                if not ok:
                    raise ValueError(f"could not read frame {position + 1} of the video")
                frame, position = read, position + 1
            if frame is None:
                raise ValueError("no picture could be read from the video")
            frames.append(frame)
        return frames
    finally:
        capture.release()


def layout(diameter, frames):
    """Radius of the disc, centre distance of the pictures and their side, in pixels."""
    radius = diameter / 25.4 * DPI / 2
    middle = radius * 0.64
    half_angle = math.pi / frames
    # the widest square that stays inside its sector and inside the slits
    side = min(2 * middle * math.sin(half_angle) / (1 + math.sin(half_angle)) * 0.96, radius * 0.34)
    return radius, middle, int(side)


def draw_disc(pictures, diameter, slits):
    count = len(pictures)
    radius, middle, side = layout(diameter, count)
    size = int(math.ceil(radius * 2)) + 8
    centre = size / 2
    disc = np.full((size, size, 3), 255, np.uint8)
    line = max(2, round(DPI / 150))
    for i, picture in enumerate(pictures):
        height, width = picture.shape[:2]
        crop = min(height, width)
        square = picture[(height - crop) // 2:(height + crop) // 2, (width - crop) // 2:(width + crop) // 2]
        square = cv2.resize(square, (side, side), interpolation=cv2.INTER_AREA if crop > side else cv2.INTER_CUBIC)
        angle = 360 * i / count                                  # clockwise from the top
        rad = math.radians(angle)
        x, y = centre + middle * math.sin(rad), centre - middle * math.cos(rad)
        matrix = cv2.getRotationMatrix2D((side / 2, side / 2), -angle, 1)
        matrix[:, 2] += (x - side / 2, y - side / 2)
        mask = cv2.warpAffine(np.full((side, side), 255, np.uint8), matrix, (size, size), flags=cv2.INTER_LINEAR)
        placed = cv2.warpAffine(square, matrix, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        alpha = mask[..., None].astype(np.float32) / 255
        disc = (disc * (1 - alpha) + placed * alpha).astype(np.uint8)
    at = (int(centre), int(centre))
    cv2.circle(disc, at, int(radius), (0, 0, 0), line, cv2.LINE_AA)
    cv2.circle(disc, at, int(DPI / 25.4 * 3), (0, 0, 0), line, cv2.LINE_AA)          # where the pin goes
    cv2.drawMarker(disc, at, (0, 0, 0), cv2.MARKER_CROSS, int(DPI / 25.4 * 4), line)
    if slits:
        width = DPI / 25.4 * 3
        for i in range(count):
            rad = 2 * math.pi * (i + 0.5) / count
            out = np.array((math.sin(rad), -math.cos(rad)))
            across = np.array((math.cos(rad), math.sin(rad))) * width / 2
            near, far = centre + out * radius * 0.84, centre + out * radius * 0.96
            corners = np.array((near - across, far - across, far + across, near + across))
            cv2.fillConvexPoly(disc, corners.round().astype(np.int32), (0, 0, 0), cv2.LINE_AA)
    return disc


def make(path, settings, out_dir):
    pictures = _frames(path, settings, int(settings.get("frames", 12)))
    disc = draw_disc(pictures, int(settings.get("diameter", 200)), bool(settings.get("slits", True)))
    ok, data = cv2.imencode(".png", disc)
    if not ok:
        raise ValueError("the disc could not be written")
    blob = data.tobytes()
    # state the print size: a pHYs chunk in pixels per metre, placed right after the header
    body = b"pHYs" + struct.pack(">IIB", round(DPI / 0.0254), round(DPI / 0.0254), 1)
    chunk = struct.pack(">I", 9) + body + struct.pack(">I", zlib.crc32(body))
    out = os.path.join(out_dir, "spinning-disc.png")
    with open(out, "wb") as f:
        f.write(blob[:33] + chunk + blob[33:])
    return {"image": {"path": out, "format": "png", "props": {"width": disc.shape[1], "height": disc.shape[0]}}}
