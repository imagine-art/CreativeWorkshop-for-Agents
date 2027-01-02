"""Place captions where they do not cover a face, existing text or a busy area."""
import json
import os
import re
import textwrap

import cv2
import numpy as np

AVOID = ("faces", "text", "busy")
# A covered face is worse than covered lettering, and a busy area is the least bad.
WEIGHT = {"faces": 3.0, "text": 2.0, "busy": 1.0}
# Pictures are checked this often, in seconds. A line stays up far longer than that.
CHECK_EVERY = 0.2
TIME = re.compile(
    r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,.](\d+)")


class Unsuitable(Exception):
    def __init__(self, message, fix):
        super().__init__(message)
        self.fix = fix


def model_path():
    path = os.path.join(os.environ.get("CW_FILES_DIR") or os.path.join(os.sys.prefix, "files"), "yunet.onnx")
    if not os.path.isfile(path):
        raise Unsuitable("the face model is not installed", "install the opencv provider files")
    return path


def detector(width, height):
    return cv2.FaceDetectorYN.create(model_path(), "", (width, height), 0.6, 0.3, 200)


def seconds(h, m, s, frac):
    scale = 10 ** len(frac)
    return int(h) * 3600 + int(m) * 60 + int(s) + int(frac) / scale


def parse_subtitle(path):
    try:
        with open(path, encoding="utf-8-sig") as handle:
            text = handle.read()
    except OSError as exc:
        raise Unsuitable("the subtitle file could not be read", "give an SRT or WebVTT file") from exc
    cues = []
    blocks = re.split(r"\n\s*\n", text.replace("\r\n", "\n").strip())
    for block in blocks:
        lines = [line for line in block.split("\n") if line.strip() and line.strip() != "WEBVTT"]
        stamp = None
        words = []
        for line in lines:
            match = TIME.search(line)
            if match:
                stamp = match
                continue
            if stamp is not None and not line.strip().isdigit():
                words.append(line.strip())
        if stamp is None or not words:
            continue
        start = seconds(*stamp.group(1, 2, 3, 4))
        end = seconds(*stamp.group(5, 6, 7, 8))
        if end <= start:
            raise Unsuitable("a caption ends before it starts", "fix the subtitle times")
        cues.append({"start": start, "end": end, "text": "\n".join(words)})
    if not cues:
        raise Unsuitable("the subtitle file has no captions", "give a file with at least one timed line")
    return cues


def avoid_set(value):
    parts = [part.strip() for part in str(value or "").split(",") if part.strip()]
    if not parts:
        raise Unsuitable("avoid is empty", "name faces, text, busy, or a list of those")
    unknown = [part for part in parts if part not in AVOID]
    if unknown:
        raise Unsuitable(f"avoid does not know {unknown[0]}", "use faces, text, busy, or a list of those")
    return set(parts)


def open_video(path):
    video = cv2.VideoCapture(path)
    if not video.isOpened():
        raise Unsuitable("the video could not be read", "give a video file this machine can open")
    video.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    return video


def face_boxes(frame, finder):
    finder.setInputSize((frame.shape[1], frame.shape[0]))
    _ok, faces = finder.detect(frame)
    boxes = []
    if faces is None:
        return boxes
    for face in faces:
        x, y, w, h = [float(v) for v in face[:4]]
        boxes.append((x, y, x + w, y + h))
    return boxes


def text_boxes(frame):
    """Rows of close, strong strokes, light or dark. A plain bright area such as sky is not one."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    strokes = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    strokes = cv2.threshold(strokes, 90, 255, cv2.THRESH_BINARY)[1]
    reach = max(9, height // 20)
    joined = cv2.morphologyEx(strokes, cv2.MORPH_CLOSE, np.ones((3, reach), np.uint8))
    count, _labels, stats, _cent = cv2.connectedComponentsWithStats(joined, 8)
    boxes = []
    for index in range(1, count):
        x, y, w, h, area = [int(v) for v in stats[index]]
        if h < 6 or h > height * 0.3 or w < h * 1.5 or area < w * h * 0.35:
            continue
        inside = strokes[y:y + h, x:x + w] > 0
        # Lettering switches between stroke and gap many times along a row.
        switches = np.count_nonzero(inside[:, 1:] != inside[:, :-1], axis=1)
        if np.percentile(switches, 75) < max(6, 2 * w / h):
            continue
        boxes.append((float(x), float(y), float(x + w), float(y + h)))
    return boxes


def busy_boxes(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    step = max(16, min(height, width) // 8)
    boxes = []
    for y in range(0, height - step + 1, step):
        for x in range(0, width - step + 1, step):
            patch = gray[y:y + step, x:x + step]
            if float(patch.std()) > 38:
                boxes.append((float(x), float(y), float(x + step), float(y + step)))
    return boxes


def overlap(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    if x2 <= x1 or y2 <= y1:
        return 0.0
    return (x2 - x1) * (y2 - y1)


def font_size(height):
    return max(14, int(height * 0.06))


def wrap(text, width, height):
    """Break a long line so that it fits in nine tenths of the picture."""
    limit = max(8, int(width * 0.9 / (font_size(height) * 0.55)))
    lines = []
    for line in text.split("\n"):
        lines.extend(textwrap.wrap(line, limit) or [line])
    return "\n".join(lines)


def caption_size(text, width, height):
    lines = wrap(text, width, height).split("\n")
    longest = max(len(line) for line in lines)
    font = font_size(height)
    box_w = min(width * 0.9, max(width * 0.28, longest * font * 0.55))
    box_h = max(font * 1.4, len(lines) * font * 1.35)
    return box_w, box_h, font


def candidates(width, height, box_w, box_h, margin_px, prefer):
    spots = []
    xs = [margin_px, (width - box_w) / 2, width - margin_px - box_w]
    ys = [height * step / 12 for step in range(13)]
    if prefer == "bottom":
        ys = [height, height * 0.78, height * 0.7, height * 0.62, margin_px]
    elif prefer == "top":
        ys = [margin_px, height * 0.14, height * 0.22, height * 0.3, height]
    for y in ys:
        for x in xs:
            x = min(max(margin_px, x), width - margin_px - box_w)
            y = min(max(margin_px, y), height - margin_px - box_h)
            spots.append((x, y, x + box_w, y + box_h))
    unique = []
    for spot in spots:
        if spot not in unique:
            unique.append(spot)
    return unique


def cover_share(spot, pictures, weighted=False):
    """The largest share of the line's place that is taken in any one checked picture."""
    area = max(1.0, (spot[2] - spot[0]) * (spot[3] - spot[1]))
    worst = 0.0
    for boxes in pictures:
        share = sum(overlap(spot, box) * (WEIGHT[kind] if weighted else 1.0) for kind, box in boxes) / area
        worst = max(worst, share if weighted else min(1.0, share))
    return worst


def prefer_cost(spot, height, prefer):
    middle = (spot[1] + spot[3]) / 2
    if prefer == "top":
        return middle / height
    if prefer == "bottom":
        return 1 - middle / height
    # auto likes the lower third, then the top
    if middle > height * 0.62:
        return 0.0
    if middle < height * 0.28:
        return 0.15
    return 0.4


def sample_obstacles(path, cues, wanted):
    video = open_video(path)
    width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    finder = detector(max(width, 1), max(height, 1)) if "faces" in wanted else None
    obstacles = [[] for _ in cues]
    checked = [None] * len(cues)
    rate = video.get(cv2.CAP_PROP_FPS) or 25
    frames = 0
    while True:
        ok, frame = video.read()
        if not ok:
            break
        stamp = video.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        now = stamp if stamp > 0 or frames == 0 else frames / rate
        frames += 1
        height, width = frame.shape[:2]
        due = [index for index, cue in enumerate(cues)
               if cue["start"] - 0.05 <= now <= cue["end"] + 0.05
               and (checked[index] is None or now - checked[index] >= CHECK_EVERY - 1e-3)]
        if not due:
            continue
        found = []
        if finder is not None:
            found.extend(("faces", box) for box in face_boxes(frame, finder))
        if "text" in wanted:
            found.extend(("text", box) for box in text_boxes(frame))
        if "busy" in wanted:
            found.extend(("busy", box) for box in busy_boxes(frame))
        for index in due:
            checked[index] = now
            obstacles[index].append(found)
        # frames are released here; only the boxes are kept
    video.release()
    if frames == 0:
        raise Unsuitable("the video has no frames", "give a video with a picture")
    return obstacles, width, height, frames


def choose_path(cues, obstacles, width, height, margin, prefer, stay):
    margin_px = margin / 100.0 * height
    plans = []
    for cue, boxes in zip(cues, obstacles):
        box_w, box_h, font = caption_size(cue["text"], width, height)
        spots = candidates(width, height, box_w, box_h, margin_px, prefer)
        costs = []
        for spot in spots:
            cover = cover_share(spot, boxes, weighted=True)
            costs.append(cover * 8 + prefer_cost(spot, height, prefer))
        plans.append({"spots": spots, "costs": costs, "font": font, "boxes": boxes})
    # one path through every caption: cover first, then how far the caption moves
    best = [None] * len(plans)
    prev = [None] * len(plans)
    best[0] = list(plans[0]["costs"])
    prev[0] = [-1] * len(plans[0]["spots"])
    for index in range(1, len(plans)):
        best[index] = []
        prev[index] = []
        for spot_index, spot in enumerate(plans[index]["spots"]):
            choice = None
            for earlier, old in enumerate(plans[index - 1]["spots"]):
                move = abs((spot[0] + spot[2]) / 2 - (old[0] + old[2]) / 2) / width
                move += abs((spot[1] + spot[3]) / 2 - (old[1] + old[3]) / 2) / height
                total = best[index - 1][earlier] + plans[index]["costs"][spot_index] + stay * move
                if choice is None or total < choice[0]:
                    choice = (total, earlier)
            best[index].append(choice[0])
            prev[index].append(choice[1])
    pick = min(range(len(best[-1])), key=lambda i: best[-1][i])
    chosen = [0] * len(plans)
    for index in range(len(plans) - 1, -1, -1):
        chosen[index] = pick
        pick = prev[index][pick] if index else pick
    placed = []
    for index, cue in enumerate(cues):
        spot = plans[index]["spots"][chosen[index]]
        pictures = plans[index]["boxes"]
        cover = cover_share(spot, pictures)
        # Some busy picture under a line is normal. A face or lettering under it is not.
        strict = cover_share(spot, [[item for item in boxes if item[0] != "busy"] for boxes in pictures])
        placed.append({
            "start": round(cue["start"], 3),
            "end": round(cue["end"], 3),
            "text": cue["text"],
            "shown": wrap(cue["text"], width, height),
            "box": [round(v, 1) for v in spot],
            "cover": round(cover, 4),
            "flagged": strict > 0.02 or cover > 0.5,
            "font": plans[index]["font"],
        })
    return placed


def ass_time(value):
    hours = int(value // 3600)
    minutes = int((value % 3600) // 60)
    seconds_part = value % 60
    return f"{hours}:{minutes:02d}:{seconds_part:05.2f}"


def write_ass(path, placed, width, height, style):
    # Border style 3 fills a plate in the outline colour, and 1 draws an outline around the letters.
    font = placed[0]["font"]
    border_style = 3 if style == "boxed" else 1
    border = round(font * 0.2, 1) if style == "boxed" else round(max(1.0, font * 0.08), 1)
    edge = "&H60000000" if style == "boxed" else "&H00000000"
    lines = [
        "[Script Info]",
        "ScriptType: v4.00+",
        f"PlayResX: {width}",
        f"PlayResY: {height}",
        "WrapStyle: 2",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        f"Style: Default,Arial,{font},&H00FFFFFF,&H000000FF,{edge},{edge},0,0,0,0,100,100,0,0,{border_style},{border},0,5,10,10,10,1",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]
    for item in placed:
        x = (item["box"][0] + item["box"][2]) / 2
        y = (item["box"][1] + item["box"][3]) / 2
        text = item["shown"].replace("{", "(").replace("}", ")").replace("\n", "\\N")
        lines.append(
            f"Dialogue: 0,{ass_time(item['start'])},{ass_time(item['end'])},Default,,0,0,0,,"
            f"{{\\an5\\pos({x:.1f},{y:.1f})}}{text}")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def apply(path, subtitle, settings, out_dir):
    prefer = settings.get("prefer", "auto")
    if prefer not in ("auto", "bottom", "top"):
        raise Unsuitable("prefer must be auto, bottom or top", "choose one of those")
    style = settings.get("style", "boxed")
    if style not in ("boxed", "plain"):
        raise Unsuitable("style must be boxed or plain", "choose one of those")
    try:
        margin = float(settings.get("margin", 4))
        stay = float(settings.get("stay", 0.7))
    except (TypeError, ValueError) as exc:
        raise Unsuitable("margin and stay must be numbers", "give numbers in range") from exc
    if not 0 <= margin <= 20 or not 0 <= stay <= 1:
        raise Unsuitable("margin or stay is out of range", "margin is 0 to 20 and stay is 0 to 1")
    wanted = avoid_set(settings.get("avoid", "faces,text,busy"))
    if not subtitle:
        raise Unsuitable("no subtitle was given", "give the subtitle input")
    cues = parse_subtitle(subtitle)
    obstacles, width, height, _frames = sample_obstacles(path, cues, wanted)
    placed = choose_path(cues, obstacles, width, height, margin, prefer, stay)
    os.makedirs(out_dir, exist_ok=True)
    ass_path = os.path.join(out_dir, "placed.ass")
    data_path = os.path.join(out_dir, "placement.json")
    write_ass(ass_path, placed, width, height, style)
    report = {
        "width": width,
        "height": height,
        "avoid": sorted(wanted),
        "flagged": any(item["flagged"] for item in placed),
        "captions": [{k: item[k] for k in ("start", "end", "text", "box", "cover", "flagged")} for item in placed],
    }
    with open(data_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    return ass_path, data_path
