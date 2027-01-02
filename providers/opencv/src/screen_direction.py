"""Warn when movement reverses across a cut, after the camera's own motion is removed."""
from __future__ import annotations

import json
import os

import cv2
import numpy as np

MAX_PIXELS = 8_000_000
MAX_SIDE = 4096
WORK = 256
# Mean grey levels: how much two frames must differ, and still differ after the
# movement between them is undone, to count as a cut.
CHANGED = 12
UNMATCHED = 8
# The share of a shot's moving frames that must agree before it has a direction.
AGREE = 0.7
# How far across the picture it must travel, so a nod or a wave is no direction.
TRAVEL = 0.1
# Movement is measured between frames about this far apart, so a 60 fps clip is
# judged like a 15 fps one.
PER_SECOND = 15


class Unsuitable(Exception):
    def __init__(self, message, fix):
        super().__init__(message)
        self.fix = fix


class Unreadable(Exception):
    def __init__(self, message, fix):
        super().__init__(message)
        self.fix = fix


def small(gray):
    height = max(16, round(gray.shape[0] * WORK / gray.shape[1]))
    return cv2.resize(gray, (WORK, height), interpolation=cv2.INTER_AREA)


def is_cut(previous, current, flow_finder):
    """Whether a cut lies between two small frames.

    A moving camera changes every pixel, so a plain difference would call it a
    cut. Here the second frame is moved back along the measured movement first:
    after a real cut it still does not match.
    """
    before = previous.astype(np.float32)
    if float(np.abs(current.astype(np.float32) - before).mean()) < CHANGED:
        return False
    flow = flow_finder.calc(previous, current, None)
    height, width = previous.shape
    across, down = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    back = cv2.remap(current, across + flow[:, :, 0], down + flow[:, :, 1], cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)
    return float(np.abs(back.astype(np.float32) - before).mean()) >= UNMATCHED


def motion(previous, flow, sensitivity):
    """The subject's sideways movement with the camera's own movement taken out."""
    nothing = {"direction": None, "moved": 0.0}
    # A flat area shows no movement, and a straight edge hides the movement along
    # it, so only corner-like texture votes.
    corners = cv2.cornerMinEigenVal(previous, 5)
    textured = corners > 1e-5
    # New picture enters at the edges of a moving frame and has nothing to match.
    edge_y, edge_x = (max(2, side // 12) for side in previous.shape)
    textured[:edge_y] = textured[-edge_y:] = False
    textured[:, :edge_x] = textured[:, -edge_x:] = False
    rows, columns = np.nonzero(textured)
    # Each part of the picture gets the same say about the camera, or one detailed
    # subject in front of a plain background would be taken for the background.
    cell = (rows // 16) * 1000 + columns // 16
    order = np.lexsort((-corners[rows, columns], cell))
    first = np.r_[True, cell[order][1:] != cell[order][:-1]] if len(order) else np.zeros(0, bool)
    starts = np.maximum.accumulate(np.where(first, np.arange(len(order)), 0))
    keep = order[np.arange(len(order)) - starts < 12]
    rows, columns = rows[keep], columns[keep]
    if len(rows) < 40:
        return nothing
    points = np.stack([columns, rows], axis=1).astype(np.float32)
    moved = points + flow[rows, columns]
    step = max(1, len(points) // 1500)
    cv2.setRNGSeed(0)
    camera, _ = cv2.estimateAffinePartial2D(points[::step].copy(), moved[::step].copy(), method=cv2.RANSAC,
                                            ransacReprojThreshold=0.7)
    if camera is None:
        return nothing
    left_over = moved - (points @ camera[:, :2].T + camera[:, 2]).astype(np.float32)
    limit = 0.5 + (1.0 - float(sensitivity)) * 1.5
    strong = np.linalg.norm(left_over, axis=1) > limit
    if int(strong.sum()) < max(12, 0.01 * len(points)):
        return nothing
    subject = float(np.median(left_over[strong, 0]))
    direction = None
    if abs(subject) >= 0.35:
        direction = 1 if subject > 0 else -1
    return {"direction": direction, "moved": subject / previous.shape[1]}


def finish(samples, start, end, rate, minimum, number):
    length = end - start + 1
    votes = [item["direction"] for item in samples if item["direction"] is not None]
    share = abs(sum(votes)) / len(votes) if votes else 0
    travel = abs(sum(item["moved"] for item in samples if item["direction"] is not None))
    # Movement in only a few frames, or back and forth, is no direction.
    clear = length >= minimum and len(votes) >= max(2, 0.2 * len(samples)) and (1 + share) / 2 >= AGREE
    clear = clear and travel >= TRAVEL
    return {
        "shot": number,
        "start": round(start / rate, 3),
        "end": round(end / rate, 3),
        "frames": length,
        "status": "measured" if clear else "not measured",
        "movement": ("right" if sum(votes) > 0 else "left") if clear else None,
    }


def warnings(shots):
    found = []
    last = None
    for shot in shots:
        if shot["movement"] is None:
            continue
        if last is not None and shot["movement"] != last["movement"]:
            found.append({
                "from_shot": last["shot"],
                "to_shot": shot["shot"],
                "at": shot["start"],
                "message": f"the subject moves {last['movement']} in shot {last['shot']} "
                           f"and {shot['movement']} in shot {shot['shot']}",
            })
        last = shot
    return found


def write_sheet(shots, pictures, found, path):
    """One picture per shot with an arrow for its direction; a warned shot is framed in red."""
    across, tile_w, tile_h = 4, 240, 160
    shown = min(len(shots), 80)
    rows = (shown + across - 1) // across
    sheet = np.full((rows * tile_h, min(shown, across) * tile_w, 3), 28, np.uint8)
    warned = {item["to_shot"] for item in found}
    for index, (shot, picture) in enumerate(zip(shots[:shown], pictures)):
        x, y = index % across * tile_w, index // across * tile_h
        scale = min((tile_w - 12) / picture.shape[1], (tile_h - 34) / picture.shape[0])
        size = (max(1, round(picture.shape[1] * scale)), max(1, round(picture.shape[0] * scale)))
        left, top = x + (tile_w - size[0]) // 2, y + 6
        sheet[top:top + size[1], left:left + size[0]] = cv2.resize(picture, size, interpolation=cv2.INTER_AREA)
        colour = (60, 60, 235) if shot["shot"] in warned else (220, 220, 220)
        if shot["shot"] in warned:
            cv2.rectangle(sheet, (x + 2, y + 2), (x + tile_w - 3, y + tile_h - 3), colour, 2)
        cv2.putText(sheet, f"{shot['shot']}  {shot['start']:.1f}s", (x + 10, y + tile_h - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, 1, cv2.LINE_AA)
        ends = [(x + 150, y + tile_h - 14), (x + 220, y + tile_h - 14)]
        if shot["movement"] is None:
            cv2.putText(sheet, "unclear", (x + 160, y + tile_h - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (140, 140, 140), 1, cv2.LINE_AA)
        else:
            tail, head = ends if shot["movement"] == "right" else ends[::-1]
            cv2.arrowedLine(sheet, tail, head, colour, 3, cv2.LINE_AA, tipLength=0.25)
    done, data = cv2.imencode(".png", sheet)
    if not done:
        raise Unsuitable("the sheet could not be drawn", "use a shorter video")
    # cv2.imwrite cannot open a path with other letters on Windows.
    with open(path, "wb") as handle:
        handle.write(data.tobytes())
    return sheet.shape[1], sheet.shape[0]


def apply(path, settings, out_dir):
    sensitivity = float(settings.get("sensitivity", 0.5))
    minimum = int(settings.get("minimum_shot", 4))
    if not 0 <= sensitivity <= 1:
        raise Unsuitable("sensitivity is outside its range", "use a sensitivity from 0 to 1")
    if minimum < 2 or minimum > 120:
        raise Unsuitable("minimum_shot is outside its range", "use 2 to 120 frames")
    if not os.path.isfile(path):
        raise Unreadable(f"file not found: {path}", "give the path of a video")

    capture = cv2.VideoCapture(path)
    capture.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    if not capture.isOpened():
        raise Unreadable("this file could not be read as video", "use a video file")
    rate = float(capture.get(cv2.CAP_PROP_FPS) or 0) or 25.0

    flow_finder = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    stride = max(1, round(rate / PER_SECOND))
    shots, pictures, samples = [], [], []
    previous = anchor = picture = None
    start = anchored = index = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if frame.shape[0] * frame.shape[1] > MAX_PIXELS or max(frame.shape[:2]) > MAX_SIDE:
            capture.release()
            raise Unsuitable("the picture is above the size limit", "use a smaller video")
        gray = small(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        if previous is not None and is_cut(previous, gray, flow_finder):
            shots.append(finish(samples, start, index - 1, rate, minimum, len(shots) + 1))
            pictures.append(picture)
            samples, picture, anchor = [], None, None
            start = index
        if picture is None or index - start == round(rate / 2):
            scale = min(1.0, 240 / max(frame.shape[:2]))
            picture = cv2.resize(frame, (max(1, round(frame.shape[1] * scale)), max(1, round(frame.shape[0] * scale))),
                                 interpolation=cv2.INTER_AREA)
        if anchor is None:
            anchor, anchored = gray, index
        elif index - anchored >= stride:
            samples.append(motion(anchor, flow_finder.calc(anchor, gray, None), sensitivity))
            anchor, anchored = gray, index
        previous = gray
        index += 1
        if index > 20000:
            capture.release()
            raise Unsuitable("the video is longer than the frame limit", "use a shorter clip")
    capture.release()
    if index == 0:
        raise Unreadable("no picture could be read", "use a video that opens")
    shots.append(finish(samples, start, index - 1, rate, minimum, len(shots) + 1))
    pictures.append(picture)

    found = warnings(shots)
    os.makedirs(out_dir, exist_ok=True)
    report_path = os.path.join(out_dir, "screen-direction.json")
    sheet_path = os.path.join(out_dir, "screen-direction.png")
    report = {"sensitivity": sensitivity, "shots": shots, "warnings": found}
    with open(report_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    width, height = write_sheet(shots, pictures, found, sheet_path)
    return {
        "report": {"path": report_path, "format": "json"},
        "sheet": {"path": sheet_path, "format": "png", "props": {"width": width, "height": height}},
    }
