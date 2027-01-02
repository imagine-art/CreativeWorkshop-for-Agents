"""Cut one wide talk into wide, medium and close shots."""
import json
import os
import subprocess

import cv2
import numpy as np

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


def model_path():
    path = os.path.join(os.environ.get("CW_FILES_DIR") or os.path.join(os.sys.prefix, "files"), "yunet.onnx")
    if not os.path.isfile(path):
        raise Unsuitable("the face model is not downloaded yet", "run: bin/cw add opencv")
    return path


def detector(width, height):
    return cv2.FaceDetectorYN.create(model_path(), "", (width, height), 0.6, 0.3, 200)


def open_video(path):
    video = cv2.VideoCapture(path)
    if not video.isOpened():
        raise Unsuitable("no picture could be read from this file", "check the path and the file")
    video.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    return video


def check_size(width, height):
    if width < 160 or height < 90:
        raise Unsuitable("the source is too small to cut into shots", "use a wider recording")
    if width > MAX_SIDE or height > MAX_SIDE or width * height > MAX_PIXELS:
        raise Unsuitable("the picture is larger than 3840 by 2160", "use a smaller clip")


def parse_aspect(text):
    parts = str(text).replace("/", ":").split(":")
    if len(parts) != 2:
        raise Unsuitable("aspect needs width:height", "use a shape such as 16:9")
    wide, tall = float(parts[0]), float(parts[1])
    if wide <= 0 or tall <= 0:
        raise Unsuitable("aspect needs width:height", "use a shape such as 16:9")
    return wide / tall


def parse_shots(text):
    names = [part for part in str(text).replace(",", " ").split() if part]
    allowed = {"wide", "medium", "close"}
    if not names or any(name not in allowed for name in names):
        raise Unsuitable("shots must name wide, medium or close", "use one or more of those words")
    return names


def audio_energy(path, fps, count):
    import av
    energy = [0.0] * count
    try:
        container = av.open(path)
    except Exception:
        return energy
    if not container.streams.audio:
        container.close()
        return energy
    stream = container.streams.audio[0]
    samples = []
    rate = stream.rate or 16000
    for frame in container.decode(stream):
        array = frame.to_ndarray()
        if array.ndim > 1:
            array = array.mean(axis=0)
        samples.append(array.astype(np.float32))
    container.close()
    if not samples:
        return energy
    wave = np.concatenate(samples)
    if np.max(np.abs(wave)) > 2:
        wave = wave / 32768.0
    for index in range(count):
        start = int(index * rate / fps)
        end = int((index + 1) * rate / fps)
        piece = wave[start:end]
        energy[index] = float(np.sqrt(np.mean(piece * piece))) if len(piece) else 0.0
    return energy


def mouth_box(face):
    x, y, w, h = face
    return int(x + w * 0.2), int(y + h * 0.55), int(w * 0.6), int(h * 0.4)


def brow_box(face):
    x, y, w, h = face
    return int(x + w * 0.2), int(y), int(w * 0.6), int(h * 0.4)


def region_motion(previous, frame, box):
    x, y, w, h = box
    height, width = frame.shape[:2]
    x, y = max(0, x), max(0, y)
    w, h = min(w, width - x), min(h, height - y)
    if w < 2 or h < 2:
        return 0.0
    a = previous[y:y + h, x:x + w].astype(np.int16)
    b = frame[y:y + h, x:x + w].astype(np.int16)
    return float(np.mean(np.abs(a - b)))


def assign(tracks, faces, patience, seen):
    """Match faces to people by place. A person keeps one number for the whole clip."""
    used = set()
    for track in tracks:
        best = None
        tx, ty = track["cx"], track["cy"]
        for index, face in enumerate(faces):
            if index in used:
                continue
            cx, cy = face[0] + face[2] / 2, face[1] + face[3] / 2
            dist = (cx - tx) ** 2 + (cy - ty) ** 2
            if best is None or dist < best[0]:
                best = (dist, index)
        if best and best[0] < (track["w"] * 1.5) ** 2:
            face = faces[best[1]]
            used.add(best[1])
            track["face"] = face
            track["cx"] = face[0] + face[2] / 2
            track["cy"] = face[1] + face[3] / 2
            track["w"] = face[2]
            track["miss"] = 0
        else:
            track["miss"] += 1
            # Keep the last box for a while, so turning away does not lose the person.
    for index, face in enumerate(faces):
        if index in used:
            continue
        tracks.append({
            "id": seen,
            "face": face,
            "cx": face[0] + face[2] / 2,
            "cy": face[1] + face[3] / 2,
            "w": face[2],
            "miss": 0,
        })
        seen += 1
    return [track for track in tracks if track["miss"] < patience], seen


def talking(motion, energy, fps):
    """Who is talking in each frame, from mouth movement over about half a second."""
    reach = max(1, int(round(fps * 0.25)))
    people = max((len(row) for row in motion), default=0)
    table = np.zeros((len(motion), people), np.float32)
    for index, row in enumerate(motion):
        table[index, :len(row)] = row
    has_sound = max(energy, default=0.0) > 0.001
    chosen = []
    for index in range(len(motion)):
        first, last = max(0, index - reach), index + reach + 1
        level = table[first:last].mean(axis=0)
        loud = float(np.mean(energy[first:last]))
        best = int(np.argmax(level)) if people else None
        # A still mouth is not a speaker, even when the sound is loud.
        if best is None or level[best] < 0.8:
            chosen.append(None)
        elif has_sound and loud < 0.01 and level[best] < 2.5:
            chosen.append(None)
        else:
            chosen.append(best)
    return chosen


def scan(path):
    video = open_video(path)
    fps = float(video.get(cv2.CAP_PROP_FPS) or 0) or 25.0
    ok, frame = video.read()
    if not ok:
        raise Unsuitable("no picture could be read from this file", "check the path and the file")
    height, width = frame.shape[:2]
    check_size(width, height)
    detect = detector(width, height)
    tracks = []
    seen = 0
    patience = max(8, int(round(fps * 3)))
    previous = None
    speakers = []
    boxes = []
    count = 0
    peak = 0
    while True:
        found = detect.detect(frame)[1]
        faces = [] if found is None else [tuple(map(float, row[:4])) for row in found]
        if len(faces) > 4:
            video.release()
            raise Unsuitable("more than four faces are in the picture", "use a recording with at most four people")
        tracks, seen = assign(tracks, faces, patience, seen)
        peak = max(peak, len(faces))
        motion = [0.0] * seen
        row = [None] * seen
        for track in tracks:
            row[track["id"]] = track["face"]
            if previous is not None and track["miss"] == 0:
                # A moving head moves the brow too, so only the extra mouth movement counts.
                mouth = region_motion(previous, frame, mouth_box(track["face"]))
                brow = region_motion(previous, frame, brow_box(track["face"]))
                motion[track["id"]] = max(0.0, mouth - brow)
        speakers.append(motion)
        boxes.append(row)
        previous = frame
        count += 1
        ok, frame = video.read()
        if not ok:
            break
    video.release()
    if peak == 0:
        raise Unsuitable("no face was found", "use a recording where a face is visible")
    if count < 2:
        raise Unsuitable("the clip is too short to cut", "use a longer recording")
    energy = audio_energy(path, fps, count)
    chosen = talking(speakers, energy, fps)
    # Carry a speaker across a short gap, so one quiet frame does not drop the choice.
    held = None
    gap = 0
    for index, speaker in enumerate(chosen):
        if speaker is None:
            gap += 1
            if held is not None and gap <= max(3, int(round(fps * 0.5))):
                chosen[index] = held
        else:
            held = speaker
            gap = 0
    return {
        "fps": fps,
        "count": count,
        "width": width,
        "height": height,
        "speakers": chosen,
        "boxes": boxes,
        "faces": peak,
    }


def hold_frames(settings, fps):
    minimum = float(settings.get("minimum_shot", 1.2))
    if not 0.4 <= minimum <= 8:
        raise Unsuitable("minimum shot must be between 0.4 and 8 seconds", "choose a length in that range")
    pace = str(settings.get("pace", "medium"))
    scale = {"slow": 1.6, "medium": 1.25, "fast": 1.0}.get(pace)
    if scale is None:
        raise Unsuitable("pace must be slow, medium or fast", "choose one of those words")
    return max(1, int(round(minimum * scale * fps)))


def plan_shots(info, settings):
    kinds = parse_shots(settings.get("shots", "wide medium close"))
    follow = bool(settings.get("follow", True))
    hold = hold_frames(settings, info["fps"])
    shots = []
    current = {"kind": "wide" if "wide" in kinds else kinds[0], "face": None, "start": 0}
    last_change = 0
    for index, speaker in enumerate(info["speakers"]):
        want_face = speaker if follow else None
        want_kind = current["kind"]
        if follow and speaker is not None:
            if "close" in kinds and speaker == current["face"]:
                want_kind = "close" if "close" in kinds else kinds[-1]
            elif "medium" in kinds:
                want_kind = "medium"
            elif "close" in kinds:
                want_kind = "close"
            else:
                want_kind = "wide"
        elif "wide" in kinds:
            want_kind = "wide"
            want_face = None
        changed = want_face != current["face"] or want_kind != current["kind"]
        if changed and index - last_change >= hold:
            current["end"] = index
            shots.append(current)
            current = {"kind": want_kind, "face": want_face, "start": index}
            last_change = index
    current["end"] = info["count"]
    shots.append(current)
    return shots


def shot_face(info, shot, aspect):
    """One box that holds the face for the whole shot, so the picture does not shake."""
    rows = info["boxes"][shot["start"]:shot["end"]]
    people = {}
    for row in rows:
        for person, face in enumerate(row):
            if face is not None:
                people.setdefault(person, []).append(face)
    hulls = {}
    for person, faces in people.items():
        faces = np.array(faces)
        x0, y0 = np.percentile(faces[:, 0], 3), np.percentile(faces[:, 1], 3)
        x1 = np.percentile(faces[:, 0] + faces[:, 2], 97)
        y1 = np.percentile(faces[:, 1] + faces[:, 3], 97)
        hulls[person] = (float(x0), float(y0), float(x1 - x0), float(y1 - y0))
    if shot["kind"] != "wide":
        return hulls.get(shot["face"])
    if not hulls:
        return None
    # A narrow wide shot holds everyone if it can, or else the largest face.
    left = min(box[0] for box in hulls.values())
    right = max(box[0] + box[2] for box in hulls.values())
    if right - left <= min(info["width"], info["height"] * aspect) * 0.95:
        return left, 0.0, right - left, float(info["height"])
    return max(hulls.values(), key=lambda box: box[2] * box[3])


def crop_box(info, shot, face, aspect, maximum_zoom):
    width, height = info["width"], info["height"]
    if shot["kind"] == "wide" or face is None:
        crop_w, crop_h = width, height
        if width / height > aspect:
            crop_w = height * aspect
        else:
            crop_h = width / aspect
        middle = width / 2 if face is None else face[0] + face[2] / 2
        x = min(max(0, middle - crop_w / 2), width - crop_w)
        y = (height - crop_h) / 2
        return x, y, crop_w, crop_h
    zoom = 1.45 if shot["kind"] == "medium" else min(maximum_zoom, 2.2)
    crop_h = height / zoom
    crop_w = crop_h * aspect
    if crop_w > width:
        crop_w = width
        crop_h = crop_w / aspect
    cx = face[0] + face[2] / 2
    cy = face[1] + face[3] / 2
    # Leave a little room above the face.
    x = cx - crop_w / 2
    y = cy - crop_h * 0.42
    x = min(max(0, x), width - crop_w)
    y = min(max(0, y), height - crop_h)
    # Keep the face inside a safe margin. Widen the crop if the zoom is too tight.
    margin_x, margin_y = crop_w * 0.08, crop_h * 0.08
    for _ in range(12):
        inside = (face[0] >= x + margin_x and face[1] >= y + margin_y
                  and face[0] + face[2] <= x + crop_w - margin_x
                  and face[1] + face[3] <= y + crop_h - margin_y)
        if inside:
            break
        crop_w = min(width, crop_w * 1.12)
        crop_h = min(height, crop_w / aspect)
        x = min(max(0, cx - crop_w / 2), width - crop_w)
        y = min(max(0, cy - crop_h * 0.42), height - crop_h)
        margin_x, margin_y = crop_w * 0.08, crop_h * 0.08
    return x, y, crop_w, crop_h


def render_frame(frame, box, size):
    x, y, w, h = [int(round(value)) for value in box]
    x, y = max(0, x), max(0, y)
    piece = frame[y:y + max(1, h), x:x + max(1, w)]
    shrinks = piece.shape[1] >= size[0]
    return cv2.resize(piece, size, interpolation=cv2.INTER_AREA if shrinks else cv2.INTER_CUBIC)


def output_size(width, height, aspect):
    if width / height >= aspect:
        out_h = height - height % 2
        out_w = int(round(out_h * aspect))
    else:
        out_w = width - width % 2
        out_h = int(round(out_w / aspect))
    out_w -= out_w % 2
    out_h -= out_h % 2
    return max(2, out_w), max(2, out_h)


def write_video(path, frames, fps, size):
    width, height = size
    args = [ffmpeg(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{width}x{height}", "-r", f"{fps:.6f}", "-i", "-",
            "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", path]
    process = subprocess.Popen(args, stdin=subprocess.PIPE)
    count = 0
    for frame in frames:
        process.stdin.write(np.ascontiguousarray(frame).tobytes())
        count += 1
    process.stdin.close()
    if process.wait() != 0 or count == 0:
        raise Unsuitable("the video could not be written", "check the output folder")
    return count


def has_audio(path):
    info = subprocess.run([ffmpeg(), "-hide_banner", "-i", path], capture_output=True, text=True).stderr
    return "Audio:" in info


def apply(path, settings, out_dir):
    global PEAK_HELD
    info = scan(path)
    if info["count"] / info["fps"] < float(settings.get("minimum_shot", 1.2)):
        raise Unsuitable("the clip is shorter than one shot", "use a longer recording, or lower minimum_shot")
    aspect = parse_aspect(settings.get("aspect", "16:9"))
    maximum_zoom = float(settings.get("maximum_zoom", 2.2))
    if not 1 <= maximum_zoom <= 4:
        raise Unsuitable("maximum zoom must be between 1 and 4", "choose a zoom in that range")
    shots = plan_shots(info, settings)
    size = output_size(info["width"], info["height"], aspect)
    os.makedirs(out_dir, exist_ok=True)
    silent = os.path.join(out_dir, "picture.mp4")
    video_path = os.path.join(out_dir, "video.mp4")
    shots_path = os.path.join(out_dir, "shots.json")

    crop_at = []
    for shot in shots:
        box = crop_box(info, shot, shot_face(info, shot, aspect), aspect, maximum_zoom)
        crop_at.extend([box] * (shot["end"] - shot["start"]))

    def frames():
        global PEAK_HELD
        video = open_video(path)
        index = 0
        while True:
            ok, frame = video.read()
            if not ok:
                break
            PEAK_HELD = max(PEAK_HELD, 1)
            box = crop_at[min(index, len(crop_at) - 1)]
            yield render_frame(frame, box, size)
            index += 1
        video.release()

    write_video(silent, frames(), info["fps"], size)
    if has_audio(path):
        sounded = video_path
        seconds = info["count"] / info["fps"]
        done = subprocess.run([ffmpeg(), "-y", "-v", "error", "-i", silent, "-i", path,
                               "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac",
                               "-t", f"{seconds:.6f}", sounded], capture_output=True, text=True)
        if done.returncode != 0:
            raise Unsuitable("the sound could not be kept", "use a clip whose sound can be read")
        os.remove(silent)
    else:
        os.replace(silent, video_path)
    report = []
    for shot in shots:
        report.append({
            "start": round(shot["start"] / info["fps"], 3),
            "end": round(shot["end"] / info["fps"], 3),
            "kind": shot["kind"],
            "face": shot["face"],
        })
    with open(shots_path, "w", encoding="utf-8") as handle:
        json.dump({"shots": report, "speakers": info["speakers"]}, handle, allow_nan=False)
    return video_path, shots_path
