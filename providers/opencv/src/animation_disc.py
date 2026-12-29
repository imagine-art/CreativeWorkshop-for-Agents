"""A phenakistoscope: pictures of one movement around a disc, with a slit beside each.

The printed side faces a mirror and the viewer looks through the slits from behind. Turning the disc brings the
next picture, clockwise on the printed side, to the slit at the eye.
"""
import math
import os
import struct
import zlib

import cv2
import numpy as np

import surface

LONGEST = 60                   # seconds
PICTURES = (0.24, 0.70)        # the ring the pictures sit in, as shares of the disc's radius
SLITS = (0.74, 0.96)           # the ring the slits are cut through
SLIT = 0.022                   # width of a slit, as a share of the radius (2 mm on a 190 mm disc)
LARGEST = 1600                 # frames are kept at most this long, more than any disc prints
AIR = 0.92                     # how much of its slice a picture may fill
INK, PAPER, CUT = (0, 0, 0), (255, 255, 255), (130, 130, 130)


class Unsuitable(ValueError):
    pass


def layout(count, aspect, radius):
    """(width, height, distance of the middle from the centre) of the largest picture that fits one slice."""
    inner, outer = PICTURES[0] * radius, PICTURES[1] * radius
    slope = math.tan(math.pi / count * AIR)
    low, high = 0.0, outer - inner
    for _ in range(40):
        height = (low + high) / 2
        half = aspect * height / 2
        # The outer corners touch the ring; the inner corners must stay inside the slice.
        near = math.sqrt(max(0.0, outer ** 2 - half ** 2)) - height
        low, high = (height, high) if near >= inner and half <= near * slope else (low, height)
    half = aspect * low / 2
    return aspect * low, low, math.sqrt(outer ** 2 - half ** 2) - low / 2


def choose(total, fps, count, start, duration):
    """Which frames to print: evenly spaced, leaving out the end so that a repeating movement joins up."""
    length = total / fps
    if start >= length:
        raise ValueError(f"the video is {length:.2f} seconds long, so nothing starts at {start:g} seconds")
    end = min(length, start + duration) if duration else length
    step = (end - start) / count
    picked = [min(total - 1, int((start + n * step) * fps + 1e-6)) for n in range(count)]
    if len(set(picked)) < count:
        raise Unsuitable(f"the movement has fewer than {count} different frames")
    return picked


def pictures(path, count, start, duration):
    clip = surface.Clip(path)
    total = 0
    for _ in clip:
        total += 1
        if total > LONGEST * clip.fps + 1:
            raise Unsuitable(f"the video is longer than {LONGEST} seconds")
    if not total:
        raise surface.DecodeError("no picture could be read from this file")
    wanted = choose(total, clip.fps, count, start, duration)
    shrink = min(1.0, LARGEST / max(clip.display_width, clip.size[1]))
    size = (max(1, round(clip.display_width * shrink)), max(1, round(clip.size[1] * shrink)))
    kept = {i: cv2.resize(frame, size, interpolation=cv2.INTER_AREA) if size != clip.size else frame.copy()
            for i, frame in enumerate(clip) if i in wanted}
    return [kept[i] for i in wanted]


def place(disc, picture, angle, distance, width, height):
    """Draw one picture `angle` degrees clockwise from the top, its head pointing outwards."""
    middle = (len(disc) - 1) / 2
    small = cv2.resize(picture, (max(1, round(width)), max(1, round(height))), interpolation=cv2.INTER_AREA)
    turn = math.radians(angle)
    move = cv2.getRotationMatrix2D(((small.shape[1] - 1) / 2, (small.shape[0] - 1) / 2), -angle, 1.0)
    move[0, 2] += middle + distance * math.sin(turn) - (small.shape[1] - 1) / 2
    move[1, 2] += middle - distance * math.cos(turn) - (small.shape[0] - 1) / 2
    cv2.warpAffine(small, move, disc.shape[1::-1], dst=disc, flags=cv2.INTER_LINEAR,
                   borderMode=cv2.BORDER_TRANSPARENT)


def draw(frames, size, mirrored):
    count, radius = len(frames), (size - 1) / 2
    disc = np.full((size, size, 3), PAPER, np.uint8)
    height, width = frames[0].shape[:2]
    across, tall, distance = layout(count, width / height, radius)
    centre = (round(radius), round(radius))
    line = max(1, round(size / 1200))
    for n, frame in enumerate(frames):
        angle = n * 360 / count
        place(disc, cv2.flip(frame, 1) if mirrored else frame, angle, distance, across, tall)
        turn = math.radians(angle)
        out = np.array([math.sin(turn), -math.cos(turn)])
        side = np.array([math.cos(turn), math.sin(turn)]) * SLIT * radius / 2
        slit = [radius + out * r * radius + s for r, s in
                ((SLITS[0], -side), (SLITS[1], -side), (SLITS[1], side), (SLITS[0], side))]
        cv2.fillConvexPoly(disc, np.int32(np.rint(slit)), INK, cv2.LINE_AA)
    edge = cv2.ellipse2Poly(centre, (int(radius) - line,) * 2, 0, 0, 360, 1)   # circle() shows corners at this size
    cv2.polylines(disc, [edge], True, CUT, line, cv2.LINE_AA)                  # cut here
    pin = max(3, round(size / 150))
    cv2.circle(disc, centre, pin, CUT, line, cv2.LINE_AA)                       # pin here
    cv2.drawMarker(disc, centre, INK, cv2.MARKER_CROSS, pin, line)
    return disc


def png(picture, dpi):
    """PNG bytes that carry the print size, which OpenCV cannot write."""
    ok, encoded = cv2.imencode(".png", picture)
    if not ok:
        raise OSError("the picture could not be written as PNG")
    data = encoded.tobytes()
    per_metre = round(dpi / 0.0254)
    chunk = b"pHYs" + struct.pack(">IIB", per_metre, per_metre, 1)
    after_header = 8 + 25                                      # signature, then IHDR
    return (data[:after_header] + struct.pack(">I", 9) + chunk + struct.pack(">I", zlib.crc32(chunk))
            + data[after_header:])


def make(path, settings, out_dir):
    count = int(settings.get("pictures", 12))
    dpi = int(settings.get("dpi", 300))
    size = round(float(settings.get("diameter", 190)) / 25.4 * dpi)
    frames = pictures(path, count, float(settings.get("start", 0)), float(settings.get("duration", 0)))
    data = png(draw(frames, size, bool(settings.get("for_mirror", True))), dpi)
    out = os.path.join(out_dir, "disc.png")
    with open(out, "wb") as f:
        f.write(data)
    return {"path": out, "format": "png", "props": {"width": size, "height": size}}
