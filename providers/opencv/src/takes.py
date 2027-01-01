"""Rank several takes of one shot by faults that can be measured, and say what each take lost on."""

import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import zipfile

import cv2
import numpy as np

from surface import Clip, DecodeError, ffmpeg

MOST_TAKES = 24
MAX_SECONDS = 60
MAX_FRAMES = 3600
MAX_BYTES = 2 * 1024 ** 3
LONG_SIDE = 960        # every take is measured at this size, so a small take shows its softness
LOOK_SIDE = 160        # frames are compared with their neighbours at this size
THUMB_SIDE = 240
VIDEOS = (".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi", ".mpg", ".mpeg", ".ts", ".mts")
RATE = 48000

# Per measure: the smallest gap that counts as a full loss, and what a losing take is told. Without the gap,
# the worst of several nearly equal takes would score zero for a difference nobody can see.
MEASURES = {
    "sharpness": (1.0, "softer than the sharpest take"),
    "steadiness": (0.5, "shakes more than the steadiest take"),
    "flicker": (2.0, "brightness flickers more than in the calmest take"),
    "glitches": (1.0, "has more broken, repeated or jumping frames than the cleanest take"),
    "exposure": (5.0, "loses more of the picture to pure black or white"),
    "sound": (0.1, "has more clipped sound"),
    "reference": (10.0, "starts further from the reference picture"),
}
FAULTS = ("glitches", "jumps", "clipped-sound")


class Unsuitable(Exception):
    """The archive or the settings cannot give a fair comparison."""


def names(text, allowed, setting):
    chosen = [part.strip().lower() for part in str(text or "").split(",") if part.strip()]
    unknown = sorted(set(chosen) - set(allowed))
    if unknown:
        raise Unsuitable(f"{setting} does not know {', '.join(unknown)}; choose from {', '.join(allowed)}")
    return set(chosen)


def frames(clip):
    """Every stored frame at the measuring size. Nothing is added or dropped to even out the rate."""
    shown_width, height = clip.display_width, clip.size[1]
    scale = LONG_SIDE / max(shown_width, height)
    width, height = max(16, round(shown_width * scale)), max(16, round(height * scale))
    args = [ffmpeg(), "-v", "error", "-xerror", "-abort_on", "empty_output", "-i", clip.path, "-map", "0:v:0",
            "-vf", f"scale={width}:{height}:flags=area+accurate_rnd+full_chroma_int", "-fps_mode", "passthrough",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    size = width * height * 3
    with tempfile.TemporaryFile() as log, subprocess.Popen(args, stdout=subprocess.PIPE, stderr=log) as process:
        try:
            while raw := process.stdout.read(size):
                if len(raw) != size:
                    raise DecodeError("the video ended in the middle of a frame")
                yield np.frombuffer(raw, np.uint8).reshape(height, width, 3)
            failed = process.wait()
            log.seek(0)
            if failed or b"ended prematurely" in log.read():
                raise DecodeError("the video is damaged or incomplete")
        finally:
            if process.poll() is None:
                process.kill()


def detail(gray):
    """Fine edges against the contrast of the picture, in octaves, so that stronger contrast does not pass for sharpness.

    The first blur keeps fine grain from passing for detail.
    """
    gray = gray.astype(np.float32)
    edges = cv2.Laplacian(cv2.GaussianBlur(gray, (0, 0), 1.2), cv2.CV_32F)
    return math.log2((float(edges.std()) + 0.01) / (float(gray.std()) + 1))


def movement(before, after):
    """How far the picture as a whole moved, in shares of its width, or None when too little can be followed."""
    before, after = (cv2.convertScaleAbs(gray, alpha=1, beta=128 - float(gray.mean())) for gray in (before, after))
    points = cv2.goodFeaturesToTrack(before, 200, 0.01, 8)
    if points is None or len(points) < 12:
        return None
    there, ok, _ = cv2.calcOpticalFlowPyrLK(before, after, points, None, winSize=(21, 21), maxLevel=3)
    back, ok2, _ = cv2.calcOpticalFlowPyrLK(after, before, there, None, winSize=(21, 21), maxLevel=3)
    good = (ok.ravel() > 0) & (ok2.ravel() > 0) & (np.abs(back - points).max((1, 2)) < 0.7)
    if good.sum() < 12:
        return None
    move, agree = cv2.estimateAffinePartial2D(points[good], there[good], method=cv2.RANSAC, ransacReprojThreshold=1.0)
    if move is None or agree.sum() < max(12, 0.3 * good.sum()):
        return None
    height, width = before.shape
    middle = np.array([width / 2, height / 2, 1])
    return (move @ middle - middle[:2]) / width


def around(values, i, reach=6):
    near = [values[j] for j in range(max(0, i - reach), min(len(values), i + reach + 1)) if j != i]
    return float(np.median(near)) if near else 0.0


def broken_frames(steps, skips):
    """Frame numbers of lone odd frames, repeated frames and jumps.

    steps[i] is the change from frame i to i+1, skips[i] the change from frame i to i+2.
    Odd frames side by side are flicker, which has its own measure. Single repeats a few frames apart are the
    cadence of the material, such as animation drawn on twos, and not a fault.
    """
    odd = []
    for i in range(1, len(steps)):
        calm = max(skips[i - 1], 0.5)
        if min(steps[i - 1], steps[i]) > max(4.0, 3 * calm):
            odd.append(i)
    odd = [i for i in odd if i - 1 not in odd and i + 1 not in odd]
    beside = {i - 1 for i in odd} | set(odd)
    clear = [0.0 if i in beside else step for i, step in enumerate(steps)]
    jumps = [i + 1 for i, step in enumerate(clear) if step > max(12.0, 6 * around(clear, i))]
    repeated = [i + 1 for i, step in enumerate(steps)
                if i not in beside and around(steps, i) > 0.3 and step < 0.12 * around(steps, i)]
    held = set(repeated)
    repeated = [i for i in repeated if {i - 1, i + 1} & held or not held & {*range(i - 6, i), *range(i + 1, i + 7)}]
    return odd, repeated, jumps


def shake(moves, broken, fps):
    """RMS distance from the smooth path of the camera, in percent of the picture width."""
    usable = [move is not None and i not in broken for i, move in enumerate(moves)]
    if len(moves) < 4 or sum(usable) < 0.7 * len(moves):
        return None
    path = np.cumsum([move if ok else (0.0, 0.0) for move, ok in zip(moves, usable)], axis=0)
    reach = max(1, round(fps * 0.25))
    away = []
    for i in range(len(path)):
        near = min(reach, i, len(path) - 1 - i)       # an even window keeps a steady pan from looking like shake
        away.append(path[i] - path[i - near:i + near + 1].mean(axis=0))
    return 100 * float(np.sqrt(np.mean(np.sum(np.square(away), axis=1))))


def sound(path):
    """Percent of samples that sit in a flattened peak, or None without sound."""
    about = subprocess.run([ffmpeg(), "-hide_banner", "-i", path], capture_output=True, text=True,
                           encoding="utf-8", errors="replace").stderr
    line = next((line for line in about.splitlines() if "Audio:" in line), None)
    if line is None:
        return None
    channels = 2 if re.search(r"\bstereo\b", line) else 1
    pick = [] if re.search(r"\b(mono|stereo)\b", line) else ["-af", "pan=mono|c0=c0"]
    done = subprocess.run([ffmpeg(), "-v", "error", "-i", path, "-map", "0:a:0", *pick, "-t", str(MAX_SECONDS + 1),
                           "-ar", str(RATE), "-f", "f32le", "-"], capture_output=True)
    if done.returncode or not done.stdout:
        raise DecodeError("the sound could not be read")
    samples = np.frombuffer(done.stdout, np.float32)
    samples = samples[:len(samples) // channels * channels].reshape(-1, channels)
    full = np.abs(samples) >= 0.99
    if len(full) < 3:
        return 0.0
    run = full[:-2] & full[1:-1] & full[2:]           # one full-scale sample is a peak, three in a row are flat
    flat = np.zeros_like(full)
    for shift in range(3):
        flat[shift:len(full) - 2 + shift] |= run
    return 100 * float(flat.mean())


def fit(picture, side):
    scale = side / max(picture.shape[:2])
    size = (max(1, round(picture.shape[1] * scale)), max(1, round(picture.shape[0] * scale)))
    return cv2.resize(picture, size, interpolation=cv2.INTER_AREA)


def distance(picture, reference):
    """Mean colour distance (CIE76) between two pictures of the same shape, looked at small."""
    pair = [cv2.cvtColor(cv2.resize(image, (96, 96), interpolation=cv2.INTER_AREA).astype(np.float32) / 255,
                         cv2.COLOR_BGR2LAB) for image in (picture, reference)]
    return float(np.linalg.norm(pair[0] - pair[1], axis=2).mean())


def measure(path, reference=None):
    clip = Clip(path)
    steps, skips, moves, levels, details, lost = [], [], [], [], [], []
    thumbs, looks, previous, start_distance = [], [], None, None
    count = 0
    for picture in frames(clip):
        if count >= MAX_FRAMES or count / clip.fps > MAX_SECONDS:
            raise Unsuitable(f"longer than {MAX_SECONDS} seconds or {MAX_FRAMES} frames")
        gray = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)
        if reference is not None and count == 0:
            start_distance = distance(picture, reference)
        if count % 3 == 0:                            # detail and exposure change slowly
            details.append(detail(gray))
            lost.append(100 * float(np.mean((gray <= 2) | (gray >= 253))))
        levels.append(float(gray.mean()))
        look = fit(gray, LOOK_SIDE).astype(np.int16)
        if looks:
            steps.append(float(np.abs(look - looks[-1]).mean()))
        if len(looks) > 1:
            skips.append(float(np.abs(look - looks[-2]).mean()))
        looks = [*looks[-1:], look]
        small = fit(gray, LONG_SIDE // 2)
        if previous is not None:
            moves.append(movement(previous, small))
        previous = small
        thumbs.append(cv2.imencode(".jpg", fit(picture, THUMB_SIDE), [cv2.IMWRITE_JPEG_QUALITY, 92])[1])
        count += 1
    if count < 3:
        raise Unsuitable("fewer than three frames")
    odd, repeated, jumps = broken_frames(steps, skips)
    broken = {i - 1 for i in odd} | set(odd) | {i - 1 for i in jumps}
    swings = [abs(levels[i - 1] - 2 * levels[i] + levels[i + 1]) / 2 for i in range(1, count - 1)
              if i not in broken and i - 1 not in broken]
    seconds = count / clip.fps
    clipped = sound(path)
    return {
        "size": list(clip.size), "frames": count, "seconds": round(seconds, 3),
        "measures": {
            "sharpness": round(float(np.median(details)), 3),
            "steadiness": rounded(shake(moves, broken, clip.fps)),
            "flicker": round(float(np.mean(swings)), 3) if swings else None,
            "glitches": round((len(odd) + len(repeated) + len(jumps)) / seconds, 3),
            "exposure": round(float(np.mean(lost)), 3),
            "sound": rounded(clipped),
            "reference": rounded(start_distance),
        },
        "odd_frames": odd, "repeated_frames": repeated, "jumps": jumps,
    }, [thumbs[round((count - 1) * share)] for share in (0.1, 0.5, 0.9)]


def rounded(value):
    return None if value is None else round(value, 3)


def rank(rows, priorities):
    """Score each measure against the best take. A measure that some take lacks is left out for all of them."""
    used, left_out = [], []
    for name in MEASURES:
        missing = [row["take"] for row in rows if row["measures"][name] is None]
        if not missing:
            used.append(name)
        elif name in priorities or len(missing) < len(rows):
            left_out.append({"measure": name, "not_measured_in": missing})
    total = sum(3 if name in priorities else 1 for name in used)
    for row in rows:
        row["scores"], row["reasons"], points, most, closest = {}, [], 0.0, 0.0, None
        for name in used:
            gap, complaint = MEASURES[name]
            values = [other["measures"][name] for other in rows]
            best = max(values) if name == "sharpness" else min(values)
            loss = abs(row["measures"][name] - best) / max(gap, max(values) - min(values))
            row["scores"][name] = round(100 * (1 - loss))
            weight = 3 if name in priorities else 1
            points += (1 - loss) * weight
            reason = f"{complaint} ({row['measures'][name]:g} against {best:g})"
            if loss >= 0.25:
                row["reasons"].append(reason)
            if loss * weight > most:
                most, closest = loss * weight, reason
        row["score"] = round(100 * points / total)
        row["closest"] = closest
    rows.sort(key=lambda row: (-row["score"], row["take"]))
    for i, row in enumerate(rows):
        row["rank"] = rows[i - 1]["rank"] if i and rows[i - 1]["score"] == row["score"] else i + 1
        closest = row.pop("closest")
        if row["rank"] > 1 and not row["reasons"] and closest:
            row["reasons"].append(closest)                  # a close call is explained by its largest difference
    return used, left_out


def faults_of(row, unwanted):
    found = []
    if "glitches" in unwanted and (row["odd_frames"] or row["repeated_frames"]):
        found.append("broken or repeated frames")
    if "jumps" in unwanted and row["jumps"]:
        found.append("a jump or cut inside the take")
    if "clipped-sound" in unwanted and (row["measures"]["sound"] or 0) > 0.01:
        found.append("clipped sound")
    return found


def overview(rows, pictures, used, top):
    """One line per take: place, score, three frames and a bar for each measure."""
    line, label, bars = THUMB_SIDE + 16, 150, 330
    sheet = np.full((line * min(top, len(rows)) + 16, label + 3 * (THUMB_SIDE + 8) + bars, 3), 28, np.uint8)
    font, white, soft = cv2.FONT_HERSHEY_SIMPLEX, (240, 240, 240), (165, 165, 165)
    for number, row in enumerate(rows[:top]):
        y = 16 + number * line
        cv2.putText(sheet, f"#{row['rank']}", (16, y + 60), font, 1.6, white, 3, cv2.LINE_AA)
        cv2.putText(sheet, f"{row['score']}/100", (16, y + 100), font, 0.7, white, 1, cv2.LINE_AA)
        stem = os.path.splitext(os.path.basename(row["take"]))[0].encode("ascii", "replace").decode()
        cv2.putText(sheet, stem if len(stem) <= 14 else stem[:12] + "..", (16, y + 132), font, 0.45, soft, 1, cv2.LINE_AA)
        for column, data in enumerate(pictures[row["take"]]):
            image = cv2.imdecode(data, cv2.IMREAD_COLOR)
            x = label + column * (THUMB_SIDE + 8) + (THUMB_SIDE - image.shape[1]) // 2
            above = y + (THUMB_SIDE - image.shape[0]) // 2
            sheet[above:above + image.shape[0], x:x + image.shape[1]] = image
        left = label + 3 * (THUMB_SIDE + 8) + 12
        for place, name in enumerate(used):
            at, value = y + 24 + place * 30, row["scores"][name]
            cv2.putText(sheet, name, (left, at), font, 0.5, soft, 1, cv2.LINE_AA)
            cv2.rectangle(sheet, (left + 100, at - 11), (left + 300, at + 1), (60, 60, 60), -1)
            color = (96, 190, 96) if value >= 75 else (70, 180, 230) if value >= 40 else (80, 80, 225)
            if value:
                cv2.rectangle(sheet, (left + 100, at - 11), (left + 100 + 2 * value, at + 1), color, -1)
    return sheet


def listed(archive):
    entries, total = [], 0
    for info in sorted(archive.infolist(), key=lambda info: info.filename):
        name = info.filename.replace("\\", "/")
        if info.is_dir() or name.startswith("__MACOSX/") or os.path.basename(name).startswith("."):
            continue
        entries.append((name, info))
        total += info.file_size
    if total > MAX_BYTES:
        raise Unsuitable("the takes are larger than 2 GiB together")
    videos = [entry for entry in entries if entry[0].lower().endswith(VIDEOS)]
    # The report and overview use the same normalized path to identify each take.
    seen = set()
    for name, _ in videos:
        if name in seen:
            raise Unsuitable(f"more than one take is called {name!r}. Give each take a different name")
        seen.add(name)
    if len(videos) > MOST_TAKES:
        raise Unsuitable(f"{len(videos)} takes; compare at most {MOST_TAKES} at a time")
    others = [{"file": name, "why": "not a video"} for name, _ in entries if not name.lower().endswith(VIDEOS)]
    return videos, others


def compare(path, settings, out_dir, reference=None):
    priorities = names(settings.get("priorities"), MEASURES, "priorities")
    unwanted = names(settings.get("reject_if"), FAULTS, "reject_if")
    top = int(settings.get("top", 10))
    guide = None
    if reference is not None:
        with open(reference, "rb") as stream:
            guide = cv2.imdecode(np.frombuffer(stream.read(), np.uint8), cv2.IMREAD_COLOR)
        if guide is None:
            raise DecodeError("the reference picture could not be read")
    elif "reference" in priorities:
        raise Unsuitable("priorities names the reference, but no reference picture was given")
    rows, pictures = [], {}
    with zipfile.ZipFile(path) as archive, tempfile.TemporaryDirectory() as folder:
        videos, skipped = listed(archive)
        for number, (name, info) in enumerate(videos):
            # The name in the archive never becomes a path.
            copy = os.path.join(folder, f"take{number}{os.path.splitext(name)[1].lower()}")
            try:
                with archive.open(info) as source, open(copy, "wb") as target:
                    shutil.copyfileobj(source, target)
                row, pictures[name] = measure(copy, guide)
                rows.append({"take": name, **row})
            except (DecodeError, Unsuitable, zipfile.BadZipFile, RuntimeError, NotImplementedError) as exc:
                skipped.append({"file": name, "why": str(exc)})
            finally:
                if os.path.exists(copy):
                    os.remove(copy)
    if len(rows) < 2:
        why = "; ".join(f"{item['file']}: {item['why']}" for item in skipped[:3])
        raise Unsuitable(f"at least two readable takes are needed, found {len(rows)}" + (f" ({why})" if why else ""))
    rejected = []
    for row in rows:
        if found := faults_of(row, unwanted):
            rejected.append({**row, "rejected_for": found})
    kept = [row for row in rows if not faults_of(row, unwanted)]
    if not kept:
        raise Unsuitable("every take has a fault listed in reject_if")
    used, left_out = rank(kept, priorities)
    report = {"version": 1, "best": [row["take"] for row in kept if row["rank"] == 1], "measures_used": used,
              "counted_three_times": sorted(priorities & set(used)), "left_out": left_out,
              "ranking": kept, "rejected": rejected, "skipped": skipped}
    out = os.path.join(out_dir, "takes.json")
    with open(out, "w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    sheet = os.path.join(out_dir, "takes.png")
    image = overview(kept, pictures, used, top)
    with open(sheet, "wb") as stream:
        stream.write(cv2.imencode(".png", image)[1])
    return {"report": {"path": out, "format": "json", "props": {"takes": len(kept), "rejected": len(rejected)}},
            "overview": {"path": sheet, "format": "png", "props": {"width": image.shape[1], "height": image.shape[0]}}}
