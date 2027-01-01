"""Move the camera around one photo: with a depth map, near things travel further than far ones."""
import math
import os
import subprocess
import tempfile

import cv2
import numpy as np

import photos
import portrait
import surface

TRAVEL = 0.06       # at full strength the nearest and farthest points part by this share of the longer side
PUSH = 0.3          # at full strength a push-in grows the nearest points by this much more than the farthest
STEPS = 48          # most depth levels searched for what is in front at each pixel
SEARCH = 640        # that search runs at most at this long side
MATCH = 0.02        # how far the depth map's shape may differ from the photo's
REACH = {"sway": (1, 0), "rise": (0, 1), "orbit": (1, 0.5)}     # how far each move goes sideways and up


def _picture(path, longest):
    """The photo as 8-bit BGR, upright, transparency over black, no longer than `longest`, with even sides."""
    bgr, alpha, _ = portrait._read_photo(path)
    if _moving(path):
        raise portrait.Unsuitable("this picture is an animation, and only one still picture can be turned into 3D. "
                                  "Take one frame first: image.animated.extract-frames")
    bgr = portrait._to_uint8(bgr)
    if alpha is not None:
        cover = alpha.astype(np.float32)[..., None] / np.iinfo(alpha.dtype).max
        bgr = np.rint(bgr * cover).astype(np.uint8)
    height, width = bgr.shape[:2]
    if min(width, height) < 32:
        raise portrait.Unsuitable("the photo must be at least 32 pixels wide and 32 pixels high")
    scale = min(1.0, longest / max(width, height))
    size = tuple(int(round(side * scale)) // 2 * 2 for side in (width, height))
    if min(size) < 32:
        raise portrait.Unsuitable("the photo is too long and thin: at this size its short side would be under "
                                  "32 pixels. Crop it, or raise size")
    if size != (width, height):
        bgr = cv2.resize(bgr, size, interpolation=cv2.INTER_AREA)
    return bgr, width / height


def _moving(path):
    """An animated PNG or WebP, which would otherwise lose all but its first frame without a word."""
    with open(path, "rb") as f:
        head = f.read(1 << 16)
    if head.startswith(b"\x89PNG"):
        return b"acTL" in head.split(b"IDAT", 1)[0]
    return head[:4] == b"RIFF" and head[8:16] == b"WEBPVP8X" and bool(head[20] & 2)


def _depth(path, size, shape):
    """The depth map at `size`, from 0 (farthest) to 1 (nearest), its near edges widened."""
    if not os.path.isfile(path):
        raise photos.Unreadable(f"depth map not found: {path}")
    with open(path, "rb") as f:
        data = np.frombuffer(f.read(), np.uint8)
    depth = cv2.imdecode(data, cv2.IMREAD_ANYDEPTH | cv2.IMREAD_GRAYSCALE) if data.size else None
    if depth is None:
        raise photos.Unreadable(f"{os.path.basename(path)} is not a picture that can be read")
    height, width = depth.shape
    if abs(width / height / shape - 1) > MATCH:
        raise portrait.Unsuitable(f"the depth map ({width}x{height}) is not the same shape as the photo")
    depth = np.nan_to_num(depth.astype(np.float32), posinf=0.0, neginf=0.0)
    low, high = float(depth.min()), float(depth.max())
    if high - low <= 1e-6 * max(1.0, abs(high)):
        raise portrait.Unsuitable("the depth map is one flat shade, so nothing is nearer than anything else")
    depth = cv2.resize((depth - low) / (high - low), size, interpolation=cv2.INTER_LINEAR)
    # Widening the near side makes the background stretch at an edge, instead of the subject tearing.
    reach = max(1, round(max(size) * 0.006))
    depth = cv2.dilate(depth, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 1,) * 2))
    return cv2.GaussianBlur(depth, (0, 0), reach / 2)


def _surface(depth, place, levels):
    """For each point of the small depth map, the depth of what the camera sees there.

    Searched from near to far: the first level at which the photo is at least that near hides what lies behind.
    """
    rows, columns = depth.shape
    seen = np.zeros(depth.shape, np.float32)
    found = np.zeros(depth.shape, bool)
    last = last_over = None
    for level in np.linspace(1.0, 0.0, levels + 1):
        zoom, shift_x, shift_y = place(float(level))
        matrix = np.float32([[zoom, 0, (columns - 1) / 2 * (1 - zoom) + shift_x],
                             [0, zoom, (rows - 1) / 2 * (1 - zoom) + shift_y]])
        over = cv2.warpAffine(depth, matrix, (columns, rows), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                              borderMode=cv2.BORDER_REPLICATE) - np.float32(level)
        hit = ~found & ((over >= 0) | (level <= 0))
        if last_over is None:
            seen[hit] = level
        else:
            now = over[hit]
            gap = now - last_over[hit]
            back = np.clip(np.divide(now, gap, out=np.zeros_like(now), where=gap > 1e-6), 0, 1)
            seen[hit] = level + (last - level) * back
        found |= hit
        if found.all():
            break
        last, last_over = level, over
    return seen


def _view(picture, depth, place, levels):
    """One new view.

    `place(level)` is (zoom, right, down): a point at `p` that shows something at that depth comes from
    middle + (p - middle) * zoom + (right, down) in the photo. `level` may be one number or one for each point.
    """
    height, width = picture.shape[:2]
    small = depth.shape[1], depth.shape[0]
    ratio_x, ratio_y = (small[0] - 1) / (width - 1), (small[1] - 1) / (height - 1)

    def place_small(level):
        zoom, shift_x, shift_y = place(level)
        return zoom, shift_x * ratio_x, shift_y * ratio_y

    seen = cv2.resize(_surface(depth, place_small, levels), (width, height), interpolation=cv2.INTER_LINEAR)
    zoom, shift_x, shift_y = place(seen)
    middle_x, middle_y = (width - 1) / 2, (height - 1) / 2
    map_x = (np.arange(width, dtype=np.float32) - middle_x) * zoom + np.float32(middle_x) + shift_x
    map_y = (np.arange(height, dtype=np.float32)[:, None] - middle_y) * zoom + np.float32(middle_y) + shift_y
    return cv2.remap(picture, np.broadcast_to(map_x, seen.shape).astype(np.float32),
                     np.broadcast_to(map_y, seen.shape).astype(np.float32), cv2.INTER_CUBIC,
                     borderMode=cv2.BORDER_REPLICATE)


def frames(picture, depth, settings, count):
    """The pictures of the move. The photo is enlarged just enough that its edges never come into view."""
    motion, strength = settings.get("motion", "sway"), float(settings.get("strength", 0.5))
    still = float(settings.get("focus", 0.5))
    height, width = depth.shape
    # What hides what is worked out on a smaller copy; the picture itself is then read at full size.
    scale = min(1.0, SEARCH / max(width, height))
    depth = cv2.resize(depth, (max(2, round(width * scale)), max(2, round(height * scale))),
                       interpolation=cv2.INTER_AREA)
    far = max(still, 1 - still)
    travel = strength * min(TRAVEL * max(width, height), 0.15 * min(width, height))     # a thin strip stays in frame
    for i in range(count):
        if motion == "push-in":
            push = strength * PUSH * (1 - math.cos(math.pi * i / max(1, count - 1))) / 2
            margin = 1 / (1 - strength * PUSH * still)

            def place(level, grow=push, margin=margin):
                return 1 / (margin * (1 + grow * (level - still))), 0.0, 0.0

            levels = min(STEPS, max(4, math.ceil(push * max(depth.shape) / 2)))
        else:
            turn = 2 * math.pi * i / count          # a whole turn, so the last picture leads into the first
            wave_x, wave_y = math.sin(turn), math.cos(turn) if motion == "orbit" else math.sin(turn)
            move_x, move_y = travel * REACH[motion][0] * wave_x, travel * REACH[motion][1] * wave_y
            margin = max(1 / (1 - 2 * far * travel * reach / (side - 1))
                         for side, reach in zip((width, height), REACH[motion]))

            def place(level, move_x=move_x, move_y=move_y, margin=margin):
                shift = level - still
                return 1 / margin, -move_x * shift, -move_y * shift

            levels = min(STEPS, max(4, math.ceil(math.hypot(move_x, move_y) * scale)))
        yield _view(picture, depth, place, levels)


def make(path, depth_path, settings, out_dir):
    picture, shape = _picture(path, int(settings.get("size", 1920)))
    size = picture.shape[1], picture.shape[0]
    depth = _depth(depth_path, size, shape)
    fps = float(settings.get("fps", 30))
    count = max(2, round(float(settings.get("duration", 4)) * fps))
    out = os.path.join(out_dir, "video.mp4")
    with tempfile.TemporaryDirectory(dir=out_dir) as tmp:
        finished = os.path.join(tmp, "video.mp4")
        with open(os.path.join(tmp, "log"), "w+b") as log:
            args = [surface.ffmpeg(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                    "-s", "%dx%d" % size, "-r", f"{fps:.6f}", "-i", "-",
                    "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-colorspace", "bt709",
                    "-color_primaries", "bt709", "-color_trc", "bt709", *surface.EXACT,
                    "-c:v", "libx264", "-preset", "fast", "-crf", "17", "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart", finished]
            try:
                with subprocess.Popen(args, stdin=subprocess.PIPE, stderr=log) as writer:
                    for frame in frames(picture, depth, settings, count):
                        writer.stdin.write(frame.tobytes())
            except BrokenPipeError as exc:
                raise RuntimeError("the video encoder stopped before the last frame") from exc
            if writer.returncode:
                log.seek(0)
                raise RuntimeError(log.read().decode("utf-8", "replace")[-300:])
        os.replace(finished, out)
    return {"path": out, "format": "mp4", "props": {
        "width": size[0], "height": size[1], "duration": round(count / fps, 3), "has_audio": False,
        "fps": round(fps, 3)}}
