"""Reveal the next clip behind an object that crosses the frame."""
import os
import subprocess
from fractions import Fraction

import cv2
import numpy as np

SHORTEST = 4
MAX_SIDE = 3840
MAX_PIXELS = 3840 * 2160
PEAK_HELD = 0


class Unsuitable(Exception):
    def __init__(self, message, fix):
        super().__init__(message)
        self.fix = fix


def ffmpeg():
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def check_size(width, height):
    if width < 16 or height < 16:
        raise Unsuitable("the picture is too small for a wipe", "use a larger clip")
    if width > MAX_SIDE or height > MAX_SIDE or width * height > MAX_PIXELS:
        raise Unsuitable("the picture is larger than 3840 by 2160", "use a smaller clip")


def open_video(path):
    video = cv2.VideoCapture(path)
    if not video.isOpened():
        raise Unsuitable("no picture could be read from this file", "check the path and the file")
    video.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    return video


def frame_times(path):
    import av
    times = []
    with av.open(path) as container:
        if not container.streams.video:
            raise Unsuitable("no picture could be read from this file", "check the path and the file")
        stream = container.streams.video[0]
        for picture in container.decode(stream):
            if picture.pts is None:
                return []
            times.append(float(picture.pts * stream.time_base))
    return times


def uneven_rate(times):
    if len(times) < 3:
        return False
    gaps = [times[i] - times[i - 1] for i in range(1, len(times))]
    if min(gaps) <= 0:
        return True
    middle = sorted(gaps)[len(gaps) // 2]
    return max(abs(gap - middle) for gap in gaps) > middle * 0.25


def parse_object(text):
    value = str(text).strip().lower()
    if value in ("", "auto"):
        return None
    parts = value.replace(",", " ").replace(" at ", " ").split()
    if len(parts) != 5:
        raise Unsuitable("object needs auto, or x y width height at seconds",
                         "give a box on the frame named by the time")
    x, y, w, h, at = [float(part) for part in parts]
    if w < 4 or h < 4:
        raise Unsuitable("the object box is too small", "draw the box around the passing object")
    return int(round(x)), int(round(y)), int(round(w)), int(round(h)), at


def motion_box(previous, frame):
    diff = cv2.absdiff(previous, frame)
    gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 18, 255, cv2.THRESH_BINARY)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < 24:
        return None
    return cv2.boundingRect(contour)


def track_box(frame, template, guess):
    height, width = frame.shape[:2]
    th, tw = template.shape[:2]
    x, y, w, h = guess
    pad = 24
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(width, x + w + pad), min(height, y + h + pad)
    region = frame[y0:y1, x0:x1]
    if region.shape[0] < th or region.shape[1] < tw:
        return None
    score = cv2.matchTemplate(region, template, cv2.TM_CCOEFF_NORMED)
    _, best, _, place = cv2.minMaxLoc(score)
    if best < 0.45:
        return None
    return x0 + place[0], y0 + place[1], tw, th


def foreground_box(background, frame):
    diff = cv2.absdiff(background, frame)
    gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 18, 255, cv2.THRESH_BINARY)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < 24:
        return None
    return cv2.boundingRect(contour)


def scan_object(path, object_text):
    video = open_video(path)
    fps = float(video.get(cv2.CAP_PROP_FPS) or 0) or 25.0
    wanted = parse_object(object_text)
    previous = None
    background = None
    boxes = []
    template = None
    guess = None
    count = 0
    width = height = 0
    start_index = 0
    while True:
        ok, frame = video.read()
        if not ok:
            break
        if count == 0:
            height, width = frame.shape[:2]
            check_size(width, height)
            background = frame.copy()
        box = None
        if wanted is None:
            box = foreground_box(background, frame)
            if box is None and previous is not None:
                box = motion_box(previous, frame)
        else:
            if template is None and count / fps + 1e-6 >= wanted[4]:
                x, y, w, h, _ = wanted
                x, y = max(0, x), max(0, y)
                w, h = min(w, width - x), min(h, height - y)
                if w < 4 or h < 4:
                    raise Unsuitable("the object box is outside the picture", "move the box onto the object")
                template = frame[y:y + h, x:x + w].copy()
                box = (x, y, w, h)
                guess = box
                start_index = count
            elif template is not None:
                box = track_box(frame, template, guess)
                if box is not None:
                    guess = box
        boxes.append(box)
        previous = frame
        count += 1
    video.release()
    if count < SHORTEST:
        raise Unsuitable("the clip is too short for a wipe", "use a clip with at least 4 frames")
    return {"fps": fps, "count": count, "width": width, "height": height, "boxes": boxes, "start": start_index}


def direction_of(boxes):
    centers = []
    for box in boxes:
        if box is None:
            continue
        x, y, w, h = box
        centers.append((x + w / 2, y + h / 2))
    if len(centers) < 2:
        raise Unsuitable("the object was not seen moving", "mark the object with a box and a time")
    dx = centers[-1][0] - centers[0][0]
    dy = centers[-1][1] - centers[0][1]
    if abs(dx) < 4 and abs(dy) < 4:
        raise Unsuitable("the object barely moved", "use a pass that crosses the frame")
    if abs(dx) >= abs(dy):
        return "right" if dx > 0 else "left"
    return "down" if dy > 0 else "up"


def trailing_edge(box, direction):
    x, y, w, h = box
    if direction == "right":
        return x
    if direction == "left":
        return x + w
    if direction == "down":
        return y
    return y + h


def span_of(direction, width, height):
    return width if direction in ("left", "right") else height


def progress(edge, direction, width, height):
    if direction == "right":
        return edge
    if direction == "left":
        return width - edge
    if direction == "down":
        return edge
    return height - edge


def leading_edge(box, direction):
    x, y, w, h = box
    if direction == "right":
        return x + w
    if direction == "left":
        return x
    if direction == "down":
        return y + h
    return y


def plan_wipe(info, direction):
    width, height = info["width"], info["height"]
    span = span_of(direction, width, height)
    edges = []
    last = 0.0
    lead = 0.0
    seen = False
    gone_after = False
    for box in info["boxes"]:
        if box is None:
            if seen and lead >= span - 1:
                gone_after = True
            edges.append(span if gone_after else (last if seen else 0.0))
            continue
        seen = True
        last = max(last, progress(trailing_edge(box, direction), direction, width, height))
        lead = max(lead, progress(leading_edge(box, direction), direction, width, height))
        edges.append(last)
    if not gone_after and last < span - 1:
        raise Unsuitable(
            f"the object crossed {lead:.0f} of {span:.0f} pixels and never crossed the whole frame",
            "use a pass that leaves the far side, or mark the object with a box and a time")
    return edges


def sharpness(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def match_blur(first, second):
    first_sharp = sharpness(first)
    second_sharp = sharpness(second)
    if second_sharp <= first_sharp * 1.15 or first_sharp < 1:
        return second
    sigma = min(3.0, max(0.4, (second_sharp / max(first_sharp, 1.0) - 1.0) * 0.6))
    return cv2.GaussianBlur(second, (0, 0), sigma)


def compose(first, second, edge, direction, softness):
    height, width = first.shape[:2]
    if direction in ("left", "right"):
        axis = np.arange(width, dtype=np.float32)[None, :]
        if direction == "right":
            revealed = edge - axis
        else:
            revealed = axis - (width - edge)
        weight = np.clip(revealed / max(softness, 1e-3), 0.0, 1.0) if softness > 0 else (revealed >= 0).astype(np.float32)
        weight = np.repeat(weight, height, axis=0)
    else:
        axis = np.arange(height, dtype=np.float32)[:, None]
        if direction == "down":
            revealed = edge - axis
        else:
            revealed = axis - (height - edge)
        weight = np.clip(revealed / max(softness, 1e-3), 0.0, 1.0) if softness > 0 else (revealed >= 0).astype(np.float32)
        weight = np.repeat(weight, width, axis=1)
    weight = weight[:, :, None]
    mixed = first.astype(np.float32) * (1.0 - weight) + second.astype(np.float32) * weight
    return np.clip(mixed, 0, 255).astype(np.uint8)


class Reader:
    def __init__(self, path):
        self.video = open_video(path)
        self.fps = float(self.video.get(cv2.CAP_PROP_FPS) or 0) or 25.0
        self.last = None
        self.index = -1

    def at(self, index):
        if index <= self.index and self.last is not None and index == self.index:
            return self.last
        while self.index < index:
            ok, frame = self.video.read()
            if not ok:
                if self.last is None:
                    raise Unsuitable("the next clip ended before a picture could be read", "use a longer next clip")
                return self.last
            self.last = frame
            self.index += 1
        return self.last

    def close(self):
        self.video.release()


def has_audio(path):
    info = subprocess.run([ffmpeg(), "-hide_banner", "-i", path], capture_output=True, text=True).stderr
    return "Audio:" in info


class FrameSink:
    def __init__(self, path, size, fps, times):
        self.count = 0
        self.times = times
        self.process = None
        self.container = None
        self.stream = None
        width, height = size
        if times is None:
            even = width % 2 == 0 and height % 2 == 0
            pix = "yuv420p" if even else "yuv444p"
            args = [ffmpeg(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                    "-s", f"{width}x{height}", "-r", f"{fps:.6f}", "-i", "-",
                    "-c:v", "libx264", "-pix_fmt", pix, path]
            self.process = subprocess.Popen(args, stdin=subprocess.PIPE)
        else:
            import av
            self.container = av.open(path, "w")
            self.stream = self.container.add_stream("libx264", rate=Fraction(25, 1))
            self.stream.width = width
            self.stream.height = height
            self.stream.pix_fmt = "yuv420p" if width % 2 == 0 and height % 2 == 0 else "yuv444p"
            self.stream.time_base = Fraction(1, 1000)

    def add(self, frame):
        if self.process is not None:
            self.process.stdin.write(np.ascontiguousarray(frame).tobytes())
        else:
            import av
            picture = av.VideoFrame.from_ndarray(np.ascontiguousarray(frame), format="bgr24")
            picture.pts = int(round(self.times[self.count] * 1000))
            picture.time_base = self.stream.time_base
            for packet in self.stream.encode(picture):
                self.container.mux(packet)
        self.count += 1

    def close(self):
        if self.process is not None:
            self.process.stdin.close()
            if self.process.wait() != 0 or self.count == 0:
                raise Unsuitable("the video could not be written", "check the output folder")
        else:
            for packet in self.stream.encode():
                self.container.mux(packet)
            self.container.close()
        return self.count


def mux_sound(video_path, source_path, out_path, seconds):
    args = [ffmpeg(), "-y", "-v", "error", "-i", video_path, "-i", source_path,
            "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac",
            "-t", f"{seconds:.6f}", out_path]
    done = subprocess.run(args, capture_output=True, text=True)
    if done.returncode != 0:
        raise Unsuitable("the sound could not be kept", "turn sound off, or use a clip with sound")


def apply(path, next_path, settings, out_dir):
    global PEAK_HELD
    info = scan_object(path, settings.get("object", "auto"))
    direction = direction_of(info["boxes"])
    edges = plan_wipe(info, direction)
    times = frame_times(path)
    if len(times) != info["count"]:
        times = [index / info["fps"] for index in range(info["count"])]
    uneven = uneven_rate(times)
    softness = float(settings.get("edge_softness", 6))
    if not 0 <= softness <= 40:
        raise Unsuitable("edge softness must be between 0 and 40", "choose a softness in that range")
    start_at = float(settings.get("next_starts_at", 0))
    blur = bool(settings.get("blur_match", True))

    nxt = Reader(next_path)
    first = open_video(path)
    os.makedirs(out_dir, exist_ok=True)
    silent = os.path.join(out_dir, "picture.mp4")
    video_path = os.path.join(out_dir, "video.mp4")
    sink = FrameSink(silent, (info["width"], info["height"]), info["fps"], times if uneven else None)
    PEAK_HELD = 0
    written = 0
    try:
        for index in range(info["count"]):
            ok, frame = first.read()
            if not ok:
                break
            PEAK_HELD = max(PEAK_HELD, 2)
            when = times[index] if uneven else index / info["fps"]
            next_index = int(round((when + start_at) * nxt.fps))
            other = nxt.at(max(0, next_index))
            if other.shape[1] != info["width"] or other.shape[0] != info["height"]:
                raise Unsuitable("the two clips are not the same size", "export both clips at one picture size")
            if blur:
                other = match_blur(frame, other)
            sink.add(compose(frame, other, edges[index], direction, softness))
        written = sink.close()
    except Exception:
        if sink.process is not None and sink.process.poll() is None:
            if sink.process.stdin:
                sink.process.stdin.close()
            sink.process.kill()
            sink.process.wait()
        raise
    finally:
        first.release()
        nxt.close()
    if written != info["count"]:
        raise Unsuitable("the clip ended before every frame was read", "export the clip again")
    seconds = (times[-1] - times[0] + (times[-1] - times[-2])) if uneven else info["count"] / info["fps"]
    if bool(settings.get("sound", True)) and has_audio(path):
        mux_sound(silent, path, video_path, seconds)
        os.remove(silent)
    else:
        os.replace(silent, video_path)
    return video_path
