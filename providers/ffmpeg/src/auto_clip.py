"""Automatic clipping: find the best clip windows in a long spoken video, and edit a raw video into a tight social clip.

Standard library only. Speech and pauses come from short level windows of the decoded soundtrack,
scene changes come from the picture, and the edit is rendered in one pass.
"""
import array
import json
import math
import os
import re
import subprocess

RATE = 16000
HOP = 0.02            # seconds per level window
FLOOR_DB = -120.0
PUNCH_ZOOM = 1.06
TARGET_LUFS = -14.0
TARGET_PEAK_DB = -1.5
ASPECTS = {"9:16": (9, 16), "1:1": (1, 1), "4:5": (4, 5), "16:9": (16, 9)}


def _run(ffmpeg, args):
    return subprocess.run([ffmpeg, "-hide_banner", "-nostdin", "-v", "info"] + args,
                          capture_output=True, text=True, encoding="utf-8", errors="replace")


def envelope(ffmpeg, path, start=0.0, length=None):
    """Level in dB of every 20 ms window of the soundtrack, and the peak level of the decoded samples."""
    args = []
    if start > 0:
        args += ["-ss", f"{start:.4f}"]
    args += ["-i", path]
    if length is not None:
        args += ["-t", f"{length:.4f}"]
    proc = subprocess.run([ffmpeg, "-hide_banner", "-nostdin", "-v", "error"] + args +
                          ["-map", "0:a:0", "-af", "aresample=async=1:first_pts=0", "-ac", "1", "-ar", str(RATE), "-f", "f32le", "-acodec", "pcm_f32le", "-"],
                          capture_output=True)
    data = array.array("f")
    usable = len(proc.stdout) - (len(proc.stdout) % 4)
    data.frombytes(proc.stdout[:usable])
    hop = int(RATE * HOP)
    levels = []
    peak = 0.0
    for i in range(0, len(data), hop):
        chunk = data[i:i + hop]
        if not chunk:
            break
        total = 0.0
        for sample in chunk:
            total += sample * sample
            if abs(sample) > peak:
                peak = abs(sample)
        rms = math.sqrt(total / len(chunk))
        levels.append(max(FLOOR_DB, 20 * math.log10(rms)) if rms > 0 else FLOOR_DB)
    peak_db = max(FLOOR_DB, 20 * math.log10(peak)) if peak > 0 else FLOOR_DB
    return levels, peak_db


def silences(levels, threshold_db, min_silence, duration):
    """Pauses: runs of quiet windows at least min_silence long, as (start, end) seconds."""
    found = []
    run_start = None
    count = len(levels)
    for index in range(count + 1):
        quiet = index < count and levels[index] < threshold_db
        if quiet and run_start is None:
            run_start = index
        elif not quiet and run_start is not None:
            start = run_start * HOP
            end = duration if index == count else min(index * HOP, duration)
            if end - start >= min_silence - 1e-9:
                found.append((round(start, 4), round(end, 4)))
            run_start = None
    return found


def active_spans(pauses, duration):
    """The parts between pauses."""
    spans = []
    cursor = 0.0
    for start, end in pauses:
        if start - cursor > 1e-6:
            spans.append((cursor, start))
        cursor = max(cursor, end)
    if duration - cursor > 1e-6:
        spans.append((cursor, duration))
    return spans


def scene_changes(ffmpeg, path, threshold=10):
    filters = (f"scale=160:90,format=yuv420p,scdet=threshold={threshold},"
               "metadata=print:key=lavfi.scd.time:file='pipe\\:2'")
    proc = _run(ffmpeg, ["-i", path, "-map", "0:V:0", "-vf", filters, "-an", "-f", "null", "-"])
    times = []
    for value in re.findall(r"lavfi\.scd\.time=([\d.]+)", proc.stderr or ""):
        times.append(float(value))
    return times


def _mean_db(levels, start, end):
    first = max(0, int(start / HOP))
    last = min(len(levels), max(first + 1, int(math.ceil(end / HOP))))
    window = levels[first:last]
    if not window:
        return FLOOR_DB
    power = sum(10 ** (value / 10) for value in window) / len(window)
    return 10 * math.log10(power) if power > 0 else FLOOR_DB


def _peak_db(levels, start, end):
    first = max(0, int(start / HOP))
    last = min(len(levels), max(first + 1, int(math.ceil(end / HOP))))
    window = levels[first:last]
    return max(window) if window else FLOOR_DB


def find_clips(ffmpeg, path, duration, settings):
    min_duration = float(settings.get("min_duration", 15.0))
    max_duration = float(settings.get("max_duration", 60.0))
    max_clips = int(settings.get("max_clips", 5))
    threshold = float(settings.get("silence_threshold_db", -35.0))
    min_silence = float(settings.get("min_silence", 0.4))
    if min_duration > max_duration:
        raise ValueError("min_duration must not be longer than max_duration")
    levels, _ = envelope(ffmpeg, path)
    if duration <= 0:
        duration = len(levels) * HOP
    pauses = silences(levels, threshold, min_silence, duration)
    spans = active_spans(pauses, duration)
    silent_seconds = sum(end - start for start, end in pauses)
    summary = {
        "pause_count": len(pauses),
        "silence_seconds": round(silent_seconds, 3),
        "speech_seconds": round(max(0.0, duration - silent_seconds), 3),
        "silence_ratio": round(silent_seconds / duration, 4) if duration > 0 else 0.0,
        "speech_ratio": round(max(0.0, duration - silent_seconds) / duration, 4) if duration > 0 else 0.0,
        "pauses": [{"start": s, "end": e, "duration": round(e - s, 3)} for s, e in pauses],
    }
    if not spans or all(_peak_db(levels, s, e) < threshold for s, e in spans):
        return None, summary
    try:
        cuts = scene_changes(ffmpeg, path)
    except Exception:
        cuts = []

    # Do not manufacture a boundary in uninterrupted speech.
    units = spans

    def pause_before(t):
        for s, e in pauses:
            if abs(e - t) < HOP * 1.5 or (s <= t <= e):
                return (s, e)
        return None

    def pause_after(t):
        for s, e in pauses:
            if abs(s - t) < HOP * 1.5 or (s <= t <= e):
                return (s, e)
        return None

    candidates = []
    for i in range(len(units)):
        for j in range(i, len(units)):
            core_start, core_end = units[i][0], units[j][1]
            before = pause_before(core_start)
            after = pause_after(core_end)
            # snap into the surrounding pause, keeping a short lead and tail so words are not clipped
            start = core_start if before is None else max(before[0], core_start - min(0.3, (before[1] - before[0]) / 2))
            end = core_end if after is None else min(after[1], core_end + min(0.3, (after[1] - after[0]) / 2))
            if core_start <= 0.0:
                start = 0.0
            if core_end >= duration - HOP:
                end = duration
            length = end - start
            if length > max_duration + 1e-6:
                break
            if length + 1e-6 < min_duration:
                continue
            candidates.append((start, end))
    if not candidates and duration > 0:
        # nothing fits the length limits: offer the whole video when it is shorter than the minimum
        if duration < min_duration:
            candidates.append((0.0, duration))

    scored = []
    loudest = max((_peak_db(levels, s, e) for s, e in candidates), default=FLOOR_DB)
    quietest = min((_mean_db(levels, s, e) for s, e in candidates), default=FLOOR_DB)
    for start, end in candidates:
        length = end - start
        peak = _peak_db(levels, start, end)
        mean = _mean_db(levels, start, end)
        active = 0.0
        for s, e in spans:
            active += max(0.0, min(end, e) - max(start, s))
        speech_ratio = min(1.0, active / length) if length > 0 else 0.0
        changes = sum(1 for t in cuts if start <= t < end)
        # energy: how loud the clip is on average and at its peak, relative to the whole soundtrack
        spread = max(6.0, loudest - quietest)
        energy = max(0.0, min(1.0, (mean - quietest) / spread))
        peak_part = max(0.0, min(1.0, (peak - (loudest - 30.0)) / 30.0))
        scene_part = min(1.0, changes / 3.0)
        score = 100.0 * (0.45 * energy + 0.20 * peak_part + 0.25 * speech_ratio + 0.10 * scene_part)
        reasons = []
        if energy >= 0.66:
            reasons.append("loud, energetic delivery")
        elif energy >= 0.33:
            reasons.append("steady delivery")
        else:
            reasons.append("quieter passage")
        if speech_ratio >= 0.85:
            reasons.append("dense speech with few pauses")
        elif speech_ratio >= 0.6:
            reasons.append("speech with natural pauses")
        else:
            reasons.append("speech broken by long pauses")
        if changes:
            reasons.append(f"{changes} scene change{'s' if changes != 1 else ''}")
        starts_clean = start <= 0.0 or pause_before(start) is not None or any(s <= start <= e for s, e in pauses)
        ends_clean = end >= duration - 1e-6 or any(s <= end <= e for s, e in pauses)
        if starts_clean and ends_clean:
            reasons.append("starts and ends in a pause")
        scored.append({
            "start": round(start, 3),
            "end": round(end, 3),
            "duration": round(length, 3),
            "score": round(max(0.0, min(100.0, score)), 1),
            "peak_db": round(peak, 2),
            "speech_ratio": round(speech_ratio, 3),
            "reason": ", ".join(reasons),
        })
    scored.sort(key=lambda c: (-c["score"], c["start"]))
    chosen = []
    for clip in scored:
        if all(clip["end"] <= c["start"] or c["end"] <= clip["start"] for c in chosen):
            chosen.append(clip)
        if len(chosen) >= max_clips:
            break
    for rank, clip in enumerate(chosen, start=1):
        clip["rank"] = rank
    ordered = [{key: clip[key] for key in ("rank", "start", "end", "duration", "score", "peak_db", "speech_ratio", "reason")}
               for clip in chosen]
    return ordered, summary


def kept_segments(levels, threshold_db, min_silence, padding, duration):
    """Speech segments with a short breath kept around each pause, and the pauses removed between them."""
    pauses = silences(levels, threshold_db, min_silence, duration)
    cuts = []
    for start, end in pauses:
        lead = padding if start > 0 else 0.0
        tail = padding if end < duration - 1e-6 else 0.0
        cut_start, cut_end = start + lead, end - tail
        if cut_end - cut_start > 0.02:
            cuts.append((cut_start, cut_end))
    segments = []
    cursor = 0.0
    for start, end in cuts:
        if start - cursor > 0.02:
            segments.append((cursor, start))
        cursor = end
    if duration - cursor > 0.02:
        segments.append((cursor, duration))
    return segments, pauses, sum(e - s for s, e in cuts)


def aspect_filter(aspect, width, height):
    """Center crop to the target shape, then keep the cropped size even."""
    if aspect == "keep" or aspect not in ASPECTS:
        return None, width, height
    rw, rh = ASPECTS[aspect]
    target = rw / rh
    if width / height > target:
        crop_h = height
        crop_w = height * target
    else:
        crop_w = width
        crop_h = width / target
    crop_w = max(2, int(math.floor(crop_w / 2) * 2))
    crop_h = max(2, int(math.floor(crop_h / 2) * 2))
    # scale the cropped picture so the stored size matches the ratio exactly when even sizes allow it
    out_w, out_h = crop_w, crop_h
    if aspect == "9:16":
        unit = max(1, crop_h // 16)
        while unit > 1 and (16 * unit > crop_h or 9 * unit > crop_w or (9 * unit) % 2 or (16 * unit) % 2):
            unit -= 1
        if (9 * unit) % 2 == 0 and (16 * unit) % 2 == 0:
            out_w, out_h = 9 * unit, 16 * unit
    elif aspect == "4:5":
        unit = max(1, crop_h // 5)
        while unit > 1 and ((4 * unit) % 2 or (5 * unit) % 2):
            unit -= 1
        out_w, out_h = 4 * unit, 5 * unit
    elif aspect == "1:1":
        side = min(crop_w, crop_h)
        out_w = out_h = side
    elif aspect == "16:9":
        unit = max(1, crop_w // 16)
        while unit > 1 and ((16 * unit) % 2 or (9 * unit) % 2):
            unit -= 1
        out_w, out_h = 16 * unit, 9 * unit
    chain = f"crop={crop_w}:{crop_h}:(iw-{crop_w})/2:(ih-{crop_h})/2"
    if (out_w, out_h) != (crop_w, crop_h):
        chain += f",scale={out_w}:{out_h}:flags=lanczos"
    return chain + ",setsar=1", out_w, out_h


def loudness_measure(ffmpeg, path):
    proc = _run(ffmpeg, ["-i", path, "-map", "0:a:0", "-af",
                         f"loudnorm=I={TARGET_LUFS}:TP={TARGET_PEAK_DB}:LRA=11:print_format=json", "-f", "null", "-"])
    text = proc.stderr or ""
    block = text[text.rfind("{"):text.rfind("}") + 1] if "{" in text else ""
    try:
        return json.loads(block)
    except ValueError:
        return None
