"""Pan a clip's sound so it follows the source across the picture."""
from __future__ import annotations

import json
import os
import subprocess
import wave

import cv2
import numpy as np

MAX_PIXELS = 8_000_000
MAX_SIDE = 4096
SOUND_RATE = 48000
MAX_FRAMES = 20_000
WORK_SIDE = 480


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


def model_path():
    import sys
    path = os.path.join(os.environ.get("CW_FILES_DIR") or os.path.join(sys.prefix, "files"), "yunet.onnx")
    if not os.path.isfile(path):
        raise Unsuitable("the face model is not installed", "install the opencv provider files")
    return path


def parse_box(text, width, height):
    parts = [float(item) for item in str(text).replace(" ", "").split(",") if item]
    if len(parts) != 4:
        raise Unsuitable("follow box must be x,y,width,height", "give four numbers, as shares or pixels")
    x, y, w, h = parts
    if max(parts) <= 1:
        x, y, w, h = x * width, y * height, w * width, h * height
    return int(x), int(y), int(w), int(h)


def faces(frame):
    height, width = frame.shape[:2]
    found = cv2.FaceDetectorYN.create(model_path(), "", (width, height), 0.6, 0.3, 200).detect(frame)[1]
    if found is None:
        return []
    boxes = []
    for row in found:
        boxes.append((float(row[0] + row[2] / 2), float(row[1] + row[3] / 2), float(row[2])))
    return boxes


def inside(box, x, y):
    return box[0] <= x <= box[0] + box[2] and box[1] <= y <= box[1] + box[3]


def one_face(found, box):
    """The face to follow, chosen on the first frame that shows one."""
    if box is not None:
        found = [face for face in found if inside(box, face[0], face[1])]
        return max(found, key=lambda face: face[2]) if found else None
    if len(found) > 1:
        raise Unsuitable("several faces are visible and none was chosen", "give a box around the person to follow")
    return found[0] if found else None


def same_face(found, last, missed):
    """The face that is still where the last one was. Another person further away is not it."""
    reach = last[2] * (1.0 + 0.25 * min(missed, 8))
    near = [face for face in found
            if np.hypot(face[0] - last[0], face[1] - last[1]) <= reach and 0.5 <= face[2] / last[2] <= 2.0]
    return min(near, key=lambda face: np.hypot(face[0] - last[0], face[1] - last[1])) if near else None


class Subject:
    """What is inside the box on the first frame, found again on every later frame by how it looks."""

    SURE = 0.6

    def __init__(self, frame, box):
        height, width = frame.shape[:2]
        x0, y0 = max(0, box[0]), max(0, box[1])
        x1, y1 = min(width, box[0] + box[2]), min(height, box[1] + box[3])
        if x1 - x0 < 4 or y1 - y0 < 4:
            raise Unsuitable("the box is empty or outside the picture", "draw the box around the subject on the first frame")
        if (x1 - x0) * (y1 - y0) > 0.6 * width * height:
            raise Unsuitable("the box covers most of the picture, so there is no subject to follow",
                             "draw the box closely around the subject on the first frame")
        # A small subject keeps enough pixels to be recognised.
        self.scale = min(1.0, max(WORK_SIDE / max(width, height), min(1.0, 16 / min(x1 - x0, y1 - y0))))
        view = self.shrink(frame)
        x0, y0, x1, y1 = (int(round(value * self.scale)) for value in (x0, y0, x1, y1))
        self.first = view[y0:y1, x0:x1].copy()
        if float(self.first.reshape(-1, 3).std(axis=0).max()) < 3:
            raise Unsuitable("the box holds one flat colour, so there is nothing to recognise",
                             "draw the box so the edge of the subject is inside it")
        self.now, self.size = self.first.copy(), 1.0
        self.x, self.y = (x0 + x1) / 2, (y0 + y1) / 2
        self.step, self.missed = (0.0, 0.0), 0

    def shrink(self, frame):
        if self.scale == 1:
            return frame
        return cv2.resize(frame, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)

    def find(self, frame):
        view = self.shrink(frame)
        best = None
        side = max(self.first.shape[:2]) * self.size
        reach = side * 0.9 + 1.5 * max(abs(self.step[0]), abs(self.step[1])) + 6 + side * 0.3 * min(self.missed, 10)
        for change in (1.0, 0.95, 1.05):
            size = min(4.0, max(0.25, self.size * change))
            for pattern in (self.now, self.first):
                sample = cv2.resize(pattern, (max(4, int(round(self.first.shape[1] * size))), max(4, int(round(self.first.shape[0] * size)))))
                score, x, y = self.match(view, sample, reach)
                # A change of size must be clearly better, or noise makes the size wander.
                score -= 0.0 if change == 1 else 0.01
                if best is None or score > best[0]:
                    best = (score, x, y, size)
        score, x, y, size = best
        if score < self.SURE:
            self.missed += 1
            self.step = (0.0, 0.0)
            return None
        self.step = (x - self.x, y - self.y) if self.missed == 0 else (0.0, 0.0)
        self.x, self.y, self.size, self.missed = x, y, size, 0
        if score > 0.8:
            high, wide = (int(round(value * size)) for value in self.first.shape[:2])
            left, top = int(round(x - wide / 2)), int(round(y - high / 2))
            if left >= 0 and top >= 0 and left + wide <= view.shape[1] and top + high <= view.shape[0]:
                fresh = cv2.resize(view[top:top + high, left:left + wide], (self.first.shape[1], self.first.shape[0]))
                self.now = cv2.addWeighted(self.now, 0.8, fresh, 0.2, 0)
        return self.x / self.scale, self.y / self.scale

    def match(self, view, sample, reach):
        """The best place for the sample near the last one. The picture is widened so a subject may be half out."""
        high, wide = sample.shape[:2]
        pad_x, pad_y = wide // 2, high // 2
        x0, x1 = int(self.x - wide / 2 - reach), int(self.x + wide / 2 + reach) + 1
        y0, y1 = int(self.y - high / 2 - reach), int(self.y + high / 2 + reach) + 1
        x0, y0 = max(-pad_x, x0), max(-pad_y, y0)
        x1, y1 = min(view.shape[1] + pad_x, x1), min(view.shape[0] + pad_y, y1)
        part = view[max(0, y0):max(0, y1), max(0, x0):max(0, x1)]
        if part.size == 0 or x1 - x0 < wide or y1 - y0 < high:
            return -1.0, self.x, self.y
        part = cv2.copyMakeBorder(part, max(0, -y0), max(0, y1 - view.shape[0]), max(0, -x0), max(0, x1 - view.shape[1]),
                                  cv2.BORDER_REPLICATE)
        scores = np.nan_to_num(cv2.matchTemplate(part, sample, cv2.TM_CCOEFF_NORMED), nan=-1.0, posinf=-1.0, neginf=-1.0)
        _low, score, _where, place = cv2.minMaxLoc(scores)
        return float(score), x0 + place[0] + wide / 2, y0 + place[1] + high / 2


def find_points(capture, follow, box_text):
    """Where the source is on each frame, or None where it was not seen."""
    rate = float(capture.get(cv2.CAP_PROP_FPS) or 0) or 25.0
    points, size, lost = [], None, 0
    face = subject = box = None
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        height, width = frame.shape[:2]
        if height * width > MAX_PIXELS or max(height, width) > MAX_SIDE:
            raise Unsuitable("the picture is above the size limit", "use a smaller video")
        if size is None:
            size = (width, height)
            box = parse_box(box_text, width, height) if box_text else None
        if follow == "face":
            found = faces(frame)
            seen = one_face(found, box) if face is None else same_face(found, face, lost)
            face = seen or face
            point = None if seen is None else (seen[0], seen[1])
        elif subject is None:
            subject = Subject(frame, box)
            point = (subject.x / subject.scale, subject.y / subject.scale)
        else:
            point = subject.find(frame)
        lost = 0 if point is not None else lost + 1
        points.append(point)
        if lost > max(8, int(rate)) and any(item is not None for item in points):
            raise Unsuitable(f"the source was lost at {max(0, len(points) - lost) / rate:.1f} seconds",
                             "cut the clip where the source leaves, or draw the box around a part that stays visible")
        if len(points) > MAX_FRAMES:
            raise Unsuitable("the video is longer than the frame limit", "use a shorter clip")
    if size is None:
        raise Unreadable("no picture could be read", "use a video that opens")
    return points, rate, size


def track(path, follow, box_text, smooth):
    capture = cv2.VideoCapture(path)
    capture.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    if not capture.isOpened():
        raise Unreadable("this file could not be read as video", "use a video file")
    try:
        points, rate, size = find_points(capture, follow, box_text)
    finally:
        capture.release()
    frames = len(points)
    seen = sum(point is not None for point in points)
    if seen == 0:
        raise Unsuitable("the source was not found", "use follow face, or give a box around the source")
    if seen < frames * 0.5:
        raise Unsuitable("the source was seen on less than half of the frames", "use a part of the clip that shows it")

    filled = []
    last = next(point for point in points if point is not None)
    for point in points:
        if point is not None:
            last = point
        filled.append(last)
    alpha = 1.0 - 0.85 * float(smooth)
    xs = []
    current = filled[0][0]
    for point in filled:
        current = current + alpha * (point[0] - current)
        xs.append(current)
    return xs, rate, frames, size


def read_sound(path, frames, rate):
    length = int(round(frames / rate * SOUND_RATE))
    command = [ffmpeg(), "-v", "error", "-i", path, "-vn", "-ac", "1", "-ar", str(SOUND_RATE), "-f", "f32le", "-"]
    done = subprocess.run(command, capture_output=True)
    if done.returncode != 0 or not done.stdout:
        raise Unsuitable("this video has no sound", "use a video with a voice or an effect")
    heard = np.frombuffer(done.stdout, dtype="<f4").copy()
    if len(heard) < 8 or float(np.max(np.abs(heard))) < 1e-4:
        raise Unsuitable("this video has no sound", "use a video with a voice or an effect")
    sound = np.zeros(length, np.float32)
    sound[:min(length, len(heard))] = heard[:min(length, len(heard))]
    return sound


def pan_gains(x, width, pan_width, distance, off_screen):
    share = float(np.clip(x / max(width - 1, 1), 0.0, 1.0))
    if off_screen == "hold":
        share = float(np.clip(share, 0.0, 1.0))
    angle = (0.5 + (share - 0.5) * float(pan_width)) * (np.pi / 2)
    angle = float(np.clip(angle, 0.0, np.pi / 2))
    near = 1.0 / (1.0 + float(distance))
    left = np.cos(angle) * near
    right = np.sin(angle) * near
    # Keep the mono sum from collapsing: both sides stay in phase.
    return float(left), float(right)


def render(sound, xs, rate, frames, width, pan_width, distance, off_screen):
    stereo = np.zeros((len(sound), 2), np.float32)
    for index, sample in enumerate(sound):
        frame = min(frames - 1, int(index / SOUND_RATE * rate))
        left, right = pan_gains(xs[frame], width, pan_width, distance, off_screen)
        stereo[index, 0] = sample * left
        stereo[index, 1] = sample * right
    return stereo


def write_wav(path, stereo):
    pcm = np.clip(stereo * 32767.0, -32768, 32767).astype("<i2")
    with wave.open(path, "wb") as handle:
        handle.setnchannels(2)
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


def apply(path, settings, out_dir):
    follow = str(settings.get("follow", "face"))
    box = str(settings.get("box", ""))
    pan_width = float(settings.get("width", 1))
    distance = float(settings.get("distance", 0))
    smooth = float(settings.get("smooth", 0.4))
    off_screen = str(settings.get("off_screen", "hold"))
    sound_mode = str(settings.get("sound", "follow"))
    if follow not in ("face", "box"):
        raise Unsuitable("follow must be face or box", "choose face or box")
    if follow == "box" and not box:
        raise Unsuitable("box follow needs a box", "give box as x,y,width,height")
    if not 0 <= pan_width <= 1 or not 0 <= distance <= 1 or not 0 <= smooth <= 1:
        raise Unsuitable("width, distance or smooth is outside its range", "use values from 0 to 1")
    if off_screen != "hold":
        raise Unsuitable("off_screen must be hold", "use hold")
    if sound_mode not in ("follow", "keep"):
        raise Unsuitable("sound must be follow or keep", "choose follow or keep")
    if not os.path.isfile(path):
        raise Unreadable(f"file not found: {path}", "give the path of a video")

    xs, rate, frames, size = track(path, follow, box, smooth)
    sound = read_sound(path, frames, rate)
    if sound_mode == "keep":
        stereo = np.stack([sound, sound], axis=1)
    else:
        stereo = render(sound, xs, rate, frames, size[0], pan_width, distance, off_screen)

    os.makedirs(out_dir, exist_ok=True)
    wav_path = os.path.join(out_dir, "follow.wav")
    video_path = os.path.join(out_dir, "follow.mp4")
    report_path = os.path.join(out_dir, "follow.json")
    write_wav(wav_path, stereo)
    even = write_video(path, wav_path, video_path, rate, size)
    report = {
        "follow": follow,
        "frames": frames,
        "rate": rate,
        "x": [round(float(value), 2) for value in xs],
        "width": even[0],
        "height": even[1],
    }
    with open(report_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    return {
        "video": {"path": video_path, "format": "mp4"},
        "report": {"path": report_path, "format": "json"},
    }
