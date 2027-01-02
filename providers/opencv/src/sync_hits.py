"""Find visible impacts and place the supplied sounds on those frames."""
from __future__ import annotations

import json
import os
import subprocess
import warnings
import wave
import zipfile

import cv2
import numpy as np

MAX_PIXELS = 8_000_000
MAX_SIDE = 4096
MAX_FRAMES = 20_000
WORK_SIDE = 480
SCENE_FRAMES = 25
MOVE_FRAMES = 3
SOUND_RATE = 48000


class Unsuitable(Exception):
    def __init__(self, message, fix):
        super().__init__(message)
        self.fix = fix


class Unreadable(Exception):
    def __init__(self, message, fix):
        super().__init__(message)
        self.fix = fix


def ffmpeg():
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def parse_area(text, width, height):
    if not text:
        return None
    parts = [float(item) for item in str(text).replace(" ", "").split(",") if item]
    if len(parts) != 4:
        raise Unsuitable("area must be x,y,width,height", "give four numbers, as shares or pixels")
    x, y, w, h = parts
    if max(parts) <= 1:
        x, y, w, h = x * width, y * height, w * width, h * height
    x, y, w, h = int(x), int(y), int(w), int(h)
    if w < 2 or h < 2 or x < 0 or y < 0 or x + w > width or y + h > height:
        raise Unsuitable("area is outside the picture", "give a box inside the frame")
    return x, y, w, h


def small_gray(frame):
    """A grey copy small enough to measure quickly, and the scale back to the picture."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    scale = min(1.0, WORK_SIDE / max(gray.shape))
    if scale < 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return gray, frame.shape[0] / gray.shape[0]


def camera_shift(previous, current):
    flow = cv2.calcOpticalFlowFarneback(previous, current, None, 0.5, 2, 15, 2, 5, 1.2, 0)
    median = np.median(flow.reshape(-1, 2), axis=0)
    return float(median[0]), float(median[1])


def opened(path):
    capture = cv2.VideoCapture(path)
    capture.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    if not capture.isOpened():
        raise Unreadable("this file could not be read as video", "use a video file")
    return capture


def camera_path(path):
    """Where the camera points on each frame, measured against the first frame."""
    capture = opened(path)
    rate = float(capture.get(cv2.CAP_PROP_FPS) or 0) or 25.0
    previous, size, offsets = None, None, []
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            height, width = frame.shape[:2]
            if height * width > MAX_PIXELS or max(height, width) > MAX_SIDE:
                raise Unsuitable("the picture is above the size limit", "use a smaller video")
            size = (width, height)
            gray, _scale = small_gray(frame)
            if previous is None:
                offsets.append((0.0, 0.0))
            else:
                dx, dy = camera_shift(previous, gray)
                offsets.append((offsets[-1][0] + dx, offsets[-1][1] + dy))
            previous = gray
            if len(offsets) > MAX_FRAMES:
                raise Unsuitable("the video is longer than the frame limit", "use a shorter clip")
    finally:
        capture.release()
    if size is None:
        raise Unreadable("no picture could be read", "use a video that opens")
    return offsets, rate, size


def steadied(gray, offset):
    """The frame moved back to where the first one pointed. Parts never filmed are NaN."""
    move = np.float32([[1, 0, -offset[0]], [0, 1, -offset[1]]])
    return cv2.warpAffine(gray.astype(np.float32), move, (gray.shape[1], gray.shape[0]),
                          flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=float("nan"))


def empty_scene(path, offsets):
    """The scene without its moving subject: the middle value of frames spread over the clip."""
    wanted = set(np.linspace(0, len(offsets) - 1, min(len(offsets), SCENE_FRAMES)).astype(int).tolist())
    capture, kept = opened(path), []
    try:
        for index, offset in enumerate(offsets):
            ok, frame = capture.read()
            if not ok:
                break
            if index in wanted:
                kept.append(steadied(small_gray(frame)[0], offset))
    finally:
        capture.release()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(np.stack(kept), axis=0)


def subject_center(difference, moved, near):
    """The middle of the moving part that differs from the empty scene, and the box around it."""
    # A blur hides single-pixel noise. The cut follows the strongest change, so a faint shadow is left out.
    smooth = cv2.GaussianBlur(difference, (3, 3), 0)
    cut = max(12.0, 0.35 * float(smooth.max()))
    count, labels, stats, _centers = cv2.connectedComponentsWithStats((smooth >= cut).astype(np.uint8), connectivity=8)
    parts = []
    for item in range(1, count):
        x, y, w, h, size = (int(value) for value in stats[item])
        if size < 6:
            continue
        ys, xs = np.nonzero(labels[y:y + h, x:x + w] == item)
        ys, xs = ys + y, xs + x
        # A spot where the subject comes to rest later also differs from the scene, but nothing moves there.
        if float(moved[ys, xs].mean()) < 0.25 * cut:
            continue
        weight = smooth[ys, xs]
        parts.append((size, float((xs * weight).sum() / weight.sum()), float((ys * weight).sum() / weight.sum()), (x, y, x + w, y + h)))
    if not parts:
        return None
    largest = max(part[0] for part in parts)
    parts = [part for part in parts if part[0] >= largest * 0.4]
    if near is None:
        best = max(parts)
    else:
        best = min(parts, key=lambda part: (part[1] - near[0]) ** 2 + (part[2] - near[1]) ** 2)
    return best[1:]


def leaving(last, step, shape):
    """Whether one more step like the last one carries the box over the edge of the picture."""
    left, top, right, bottom = last[2]
    return (left + min(0, step[0]) <= 1 or top + min(0, step[1]) <= 1
            or right + max(0, step[0]) >= shape[1] - 1 or bottom + max(0, step[1]) >= shape[0] - 1)


def steady_frames(path, offsets):
    """Each frame in order, held still, with the scale back to the picture."""
    capture = opened(path)
    try:
        for offset in offsets:
            ok, frame = capture.read()
            if not ok:
                break
            gray, scale = small_gray(frame)
            yield steadied(gray, offset), scale
    finally:
        capture.release()


def only_inside(difference, area, offset, scale):
    inside = np.zeros_like(difference)
    x, y = area[0] / scale - offset[0], area[1] / scale - offset[1]
    x0, y0 = max(0, int(x)), max(0, int(y))
    x1, y1 = max(0, int(x + area[2] / scale)), max(0, int(y + area[3] / scale))
    inside[y0:y1, x0:x1] = difference[y0:y1, x0:x1]
    return inside


def follow_subject(path, offsets, area_text, size):
    """The height of the moving subject on each frame, with the camera's own movement taken out."""
    scene = empty_scene(path, offsets)
    area = parse_area(area_text, *size)
    source = steady_frames(path, offsets)
    window, heights, near, step = {}, [], None, (0.0, 0.0)
    for index, offset in enumerate(offsets):
        while len(window) == 0 or max(window) < index + MOVE_FRAMES:
            item = next(source, None)
            if item is None:
                break
            window[max(window, default=-1) + 1] = item
        window.pop(index - MOVE_FRAMES - 1, None)
        if index not in window:
            heights.append(None)
            continue
        here, scale = window[index]
        difference = np.nan_to_num(np.abs(here - scene), nan=0.0)
        if area is not None:
            difference = only_inside(difference, area, offset, scale)
        others = [window[other][0] for other in (index - MOVE_FRAMES, index + MOVE_FRAMES) if other in window]
        moved = np.zeros_like(difference)
        for other in others:
            moved = np.maximum(moved, np.nan_to_num(np.abs(here - other), nan=0.0))
        point = subject_center(difference, moved, near)
        if point is not None:
            step = (point[0] - near[0], point[1] - near[1]) if near is not None else (0.0, 0.0)
            near = point
        # A subject that stops becomes part of the scene, so it keeps its place. One that left the picture does not.
        gone = near is None or (point is None and leaving(near, step, here.shape))
        heights.append(None if gone else near[1] * scale)
    source.close()
    return heights


def impact(track, index, threshold):
    """How fast the subject was falling when it struck on this frame, or None."""
    around = track[index - 3:index + 3]
    if len(around) < 6 or any(item is None for item in around):
        return None
    steps = [later - first for first, later in zip(around, around[1:])]
    sooner, before, falling, after, later = steps
    # The ground can be met between two frames, so the step that ends here may be cut short.
    speed = max(falling, before)
    if speed < threshold or falling < 0:
        return None
    # A hand that slows down before it turns is not a hit: a falling thing is fastest just before it strikes.
    if speed < sooner * 0.9:
        return None
    if after <= 0 and -min(after, later) >= max(speed * 0.25, threshold * 0.45):
        return speed
    # A thing that lands and stays: full speed on one frame, then still.
    if falling >= before * 0.7 and speed >= threshold * 1.5 and max(abs(after), abs(later)) <= max(1.0, speed * 0.12):
        return speed
    return None


def find_hits(path, sensitivity, minimum_gap, area_text):
    offsets, rate, size = camera_path(path)
    frames = len(offsets)
    track = follow_subject(path, offsets, area_text, size)

    ys = [item for item in track if item is not None]
    if len(ys) < 4:
        return [], rate, frames, size
    span = max(ys) - min(ys)
    threshold = max(1.2, (1.15 - float(sensitivity)) * max(span * 0.08, 1.5))
    hits = []
    last_time = -1e9
    for index in range(3, len(track) - 2):
        force = impact(track, index, threshold)
        when = index / rate
        if force is None or when - last_time < float(minimum_gap):
            continue
        hits.append({"frame": index, "time": round(when, 3), "force": round(min(1.0, force / (threshold * 3.0)), 3)})
        last_time = when
    return hits, rate, frames, size


def read_sounds(archive):
    if not archive or not os.path.isfile(archive):
        raise Unreadable("the sound archive was not found", "give a ZIP of WAV files")
    sounds = []
    try:
        with zipfile.ZipFile(archive) as bundle:
            names = sorted(name for name in bundle.namelist() if name.lower().endswith(".wav") and not name.endswith("/"))
            if not names:
                raise Unsuitable("the archive has no WAV sound", "put at least one WAV file in the ZIP")
            for name in names:
                with bundle.open(name) as handle:
                    sounds.append(load_wav(handle.read(), name))
    except zipfile.BadZipFile as exc:
        raise Unreadable("the sound archive could not be read", "give a ZIP of WAV files") from exc
    return sounds


def load_wav(data, name):
    import io
    try:
        with wave.open(io.BytesIO(data), "rb") as handle:
            channels = handle.getnchannels()
            width = handle.getsampwidth()
            rate = handle.getframerate()
            frames = handle.readframes(handle.getnframes())
    except wave.Error as exc:
        raise Unsuitable(f"{name} is not a WAV sound", "use 16-bit WAV files") from exc
    if width != 2:
        raise Unsuitable(f"{name} is not 16-bit", "use 16-bit WAV files")
    samples = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    if rate != SOUND_RATE:
        count = int(round(len(samples) * SOUND_RATE / rate))
        samples = np.interp(np.linspace(0, len(samples) - 1, count), np.arange(len(samples)), samples).astype(np.float32)
    return samples


def read_background(path, frames, rate):
    length = int(round(frames / rate * SOUND_RATE))
    bed = np.zeros(length, np.float32)
    command = [ffmpeg(), "-v", "error", "-i", path, "-vn", "-ac", "1", "-ar", str(SOUND_RATE), "-f", "f32le", "-"]
    done = subprocess.run(command, capture_output=True)
    if done.returncode != 0 or not done.stdout:
        return bed
    heard = np.frombuffer(done.stdout, dtype="<f4")
    bed[:min(len(bed), len(heard))] = heard[:min(len(bed), len(heard))]
    return bed


def mix(hits, sounds, frames, rate, volume, variation, background, path):
    length = int(round(frames / rate * SOUND_RATE))
    track = read_background(path, frames, rate) if background == "keep" else np.zeros(length, np.float32)
    for index, hit in enumerate(hits):
        sound = sounds[index % len(sounds)]
        level = float(volume) * (0.35 + 0.65 * float(hit["force"]))
        if variation:
            level *= 1.0 - float(variation) * 0.15 * ((index % 3) - 1)
        start = int(round(hit["frame"] / rate * SOUND_RATE))
        end = min(length, start + len(sound))
        if start >= length or end <= start:
            continue
        track[start:end] += sound[:end - start] * level
    peak = float(np.max(np.abs(track))) if len(track) else 0.0
    if peak > 0.99:
        track *= 0.99 / peak
    return track


def write_wav(path, samples):
    pcm = np.clip(samples * 32767.0, -32768, 32767).astype("<i2")
    with wave.open(path, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(SOUND_RATE)
        handle.writeframes(pcm.tobytes())


def write_video(source, wav_path, out_path, rate, size):
    width, height = size
    even = (width + width % 2, height + height % 2)
    command = [
        ffmpeg(), "-v", "error", "-y", "-i", source, "-i", wav_path,
        "-map", "0:v:0", "-map", "1:a:0",
        "-vf", f"pad={even[0]}:{even[1]}:0:0",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-r", f"{rate:.4f}",
        "-c:a", "aac", "-shortest", out_path,
    ]
    done = subprocess.run(command, capture_output=True, text=True)
    if done.returncode != 0 or not os.path.isfile(out_path):
        raise Unsuitable("the video with sound could not be written", "use a video that can be read again")
    return even


def manual_hits(text, rate, frames):
    hits = []
    for item in str(text).split(","):
        item = item.strip()
        if not item:
            continue
        when = float(item)
        frame = int(round(when * rate))
        if frame < 0 or frame >= frames:
            raise Unsuitable("a time is outside the clip", "give times inside the video, in seconds")
        hits.append({"frame": frame, "time": round(frame / rate, 3), "force": 1.0})
    return hits


def apply(path, settings, out_dir, sounds=None):
    sensitivity = float(settings.get("sensitivity", 0.55))
    minimum_gap = float(settings.get("minimum_gap", 0.12))
    variation = float(settings.get("variation", 0.2))
    volume = float(settings.get("volume", 0.8))
    background = str(settings.get("background", "keep"))
    area = str(settings.get("area", ""))
    times = str(settings.get("times", ""))
    if not 0 <= sensitivity <= 1 or not 0 <= variation <= 1 or not 0 <= volume <= 1:
        raise Unsuitable("sensitivity, variation or volume is outside its range", "use values from 0 to 1")
    if minimum_gap < 0 or minimum_gap > 5:
        raise Unsuitable("minimum_gap is outside its range", "use a gap from 0 to 5 seconds")
    if background not in ("keep", "replace"):
        raise Unsuitable("background must be keep or replace", "choose keep or replace")
    if not os.path.isfile(path):
        raise Unreadable(f"file not found: {path}", "give the path of a video")

    hits, rate, frames, size = find_hits(path, sensitivity, minimum_gap, area)
    if times.strip():
        hits = manual_hits(times, rate, frames)
    if not hits:
        raise Unsuitable("no clear impact was found", "raise sensitivity, or give the times yourself")
    clips = read_sounds(sounds)
    track = mix(hits, clips, frames, rate, volume, variation, background, path)

    os.makedirs(out_dir, exist_ok=True)
    wav_path = os.path.join(out_dir, "hits.wav")
    video_path = os.path.join(out_dir, "hits.mp4")
    report_path = os.path.join(out_dir, "hits.json")
    write_wav(wav_path, track)
    even = write_video(path, wav_path, video_path, rate, size)
    report = {"hits": hits, "rate": rate, "frames": frames, "width": even[0], "height": even[1]}
    with open(report_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    return {
        "video": {"path": video_path, "format": "mp4"},
        "audio": {"path": wav_path, "format": "wav"},
        "report": {"path": report_path, "format": "json"},
    }
