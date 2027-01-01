"""Hold a whole picture still and let only one part of it keep moving, in a loop.

The still picture is one frame of the video. Inside the chosen area the frames of a part of the video play over
and over; outside it every frame of the result is the still picture itself. Only the rectangle around the area
is kept, and on disk once it is large, so a long or large video does not have to fit in memory.
"""
import os
import tempfile
from contextlib import closing

import cv2
import numpy as np

import long_exposure
from removal import area
from surface import Clip, encode

LONGEST = 30          # seconds of motion
MOST = 1800           # frames of motion
FROZEN = 0.995        # an area covering more than this share leaves nothing still
MEMORY = 128 * 1024 ** 2     # bytes of the moving rectangle kept in memory before they go to disk


class Unsuitable(Exception):
    pass


def read_mask(path, size, display_width):
    """The mask as 0 to 1 at the size of the frames; white moves, and clear parts stand still."""
    data = np.fromfile(path, np.uint8)      # imread cannot open every Windows path
    jpeg = data[:2].tobytes() == b"\xff\xd8"
    # Only the plain grayscale mode turns a JPEG the way its EXIF says; it would drop the transparency of others.
    picture = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE if jpeg else cv2.IMREAD_UNCHANGED) if data.size else None
    if picture is None:
        raise ValueError("the mask is not a picture that can be read")
    scale = 65535.0 if picture.dtype == np.uint16 else 255.0
    picture = picture.astype(np.float32) / scale
    if picture.ndim == 3:
        clear = picture[..., 3] if picture.shape[2] == 4 else 1
        picture = cv2.cvtColor(picture[..., :3], cv2.COLOR_BGR2GRAY) * clear
    height, width = picture.shape
    if min(abs(width / height / (wide / size[1]) - 1) for wide in (size[0], display_width)) > 0.02:
        raise ValueError(f"the mask is {width}x{height}, another shape than the {display_width}x{size[1]} video")
    return cv2.resize(picture, size, interpolation=cv2.INTER_LINEAR)


def soft_area(clip, settings, mask_path):
    """Where the picture moves, 0 to 1, with a soft edge."""
    width, height = clip.size
    if mask_path:
        moving = read_mask(mask_path, clip.size, clip.display_width)
    else:
        left, top, right, bottom = np.rint(area(str(settings["box"]), clip.size, clip.display_width)).astype(int)
        moving = np.zeros((height, width), np.float32)
        moving[top:bottom, left:right] = 1
    if not (moving > 0.5).any():
        raise ValueError("nothing would move: the mask has no white area")
    if moving.mean() > FROZEN:
        raise ValueError("nothing would stand still; use video.timeline.loop to loop the whole picture")
    soft = float(settings["feather"]) * max(clip.size)
    if soft >= 0.5:
        moving = cv2.GaussianBlur(moving, (0, 0), soft / 2)
    moving[moving < 1 / 255] = 0
    return moving


def still_picture(clip, second):
    wanted = round(second * clip.fps)
    with closing(iter(clip)) as pictures:
        for index, picture in enumerate(pictures):
            if index == wanted:
                return picture.copy()
    raise ValueError(f"there is no picture at {second} s: the video ends before it")


def steadier(still, moving):
    """Lines frames up with the still picture by what stands around the moving area; None when that is too plain."""
    guide = long_exposure._Steady(still)
    if guide.points is None:
        return None
    x, y = (guide.points[:, 0] / guide.scale).T
    rows = np.minimum(y.astype(int), moving.shape[0] - 1)
    columns = np.minimum(x.astype(int), moving.shape[1] - 1)
    guide.points = guide.points[moving[rows, columns] == 0]     # water or hair would pull the frames along
    guide.guess = guide.points.copy()
    return guide if len(guide.points) >= 12 else None


def collect(clip, store, window, first, last, guide):
    """Write the moving rectangle of every frame from first to last to disk; returns how many and if lined up."""
    top, bottom, left, right = window
    count, move, lined_up, missed = 0, None, False, 0
    with closing(iter(clip)) as pictures:
        for index, picture in enumerate(pictures):
            if last is not None and index >= last:
                break
            if index < first:
                continue
            if guide:
                found = guide.shift(picture)
                missed += found is None
                move = move if found is None else found     # one blurred frame keeps the place of the one before
                if move is not None:
                    try:
                        laid, _ = guide.lay(picture, move, True)
                    except long_exposure.Unsuitable as exc:
                        raise Unsuitable("the camera moves on to another view; a cinemagraph needs one view") from exc
                    if laid is not None:
                        picture, lined_up = laid, True
            store.write(np.ascontiguousarray(picture[top:bottom, left:right]))
            count += 1
            if count > min(MOST, LONGEST * clip.fps + 1):
                raise Unsuitable(f"the moving part is longer than {LONGEST} seconds or {MOST} frames; "
                                 "choose a shorter part with 'start' and 'end'")
    if lined_up and missed > count / 4:      # a few blurred frames are fine, a loop that jumps about is not
        raise Unsuitable(f"the camera could not be followed in {missed} of {count} frames")
    return count, lined_up


def plan(count, style, overlap):
    """For each frame of the loop: the source frame, and a second one with its share while the ends blend."""
    if style == "boomerang":
        return [(i, i, 0.0) for i in [*range(count), *range(count - 2, 0, -1)]]
    blend = min(round(overlap), count // 3)
    length = count - blend
    steps = [(i + blend, i + blend, 0.0) for i in range(length - blend)]
    # the last frames fade from the end of the motion into its beginning, which then leads on to the first one shown
    steps += [(length + i, i, (i + 1) / (blend + 1)) for i in range(blend)]
    return steps


def make(path, settings, out_dir, mask_path=None):
    style, start, end = str(settings["style"]), float(settings["start"]), float(settings["end"])
    at = float(settings["at"])
    if style not in ("blend", "boomerang"):
        raise ValueError(f"'style' is blend or boomerang, not {style}")
    if end and end <= start:
        raise ValueError("'end' must come after 'start'; 0 goes on to the end of the video")
    clip = Clip(path)
    moving = soft_area(clip, settings, mask_path)
    rows, columns = np.flatnonzero(moving.any(1)), np.flatnonzero(moving.any(0))
    window = top, bottom, left, right = rows.min(), rows.max() + 1, columns.min(), columns.max() + 1
    still = still_picture(clip, start if at < 0 else at)
    share = moving[top:bottom, left:right].copy()     # a copy, so the whole mask can be let go
    moved_share = float(moving.mean())
    shape = bottom - top, right - left, 3
    stride = int(np.prod(shape))
    os.makedirs(out_dir, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out_dir) as tmp:
        with tempfile.SpooledTemporaryFile(max_size=MEMORY, dir=tmp) as store:
            guide = steadier(still, moving) if settings["steady"] else None
            count, lined_up = collect(clip, store, window, round(start * clip.fps),
                                      round(end * clip.fps) if end else None, guide)
            if count < 3:
                raise ValueError("fewer than three pictures between 'start' and 'end'")
            steps = plan(count, style, float(settings["overlap"]) * clip.fps)

            def read(index):
                store.seek(index * stride)
                return np.frombuffer(store.read(stride), np.uint8).reshape(shape)

            def pictures():
                still_part, rest = still[top:bottom, left:right].copy(), 1 - share
                for one, other, weight in steps:
                    part = read(one)
                    if weight:
                        part = cv2.addWeighted(part, 1 - weight, read(other), weight, 0)
                    picture = still.copy()
                    picture[top:bottom, left:right] = cv2.blendLinear(part, still_part, share, rest)
                    yield picture

            result = encode(clip, path, pictures(), len(steps), tmp, out_dir, sound=False)
    result["props"].update(moving_share=round(moved_share, 3), steadied=lined_up)
    return result
