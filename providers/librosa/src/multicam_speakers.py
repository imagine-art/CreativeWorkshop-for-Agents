"""Measure whether supplied microphones can distinguish speakers."""

from fractions import Fraction
import math

import numpy as np

from mic_sync import RATE, Stop
from multicam_clock import fit_camera, measure_clip
from multicam_media import FFMPEG, inspect, matching_sound, refuse, run


STEP = Fraction(1, 10)
BLOCK = RATE // 10
SEPARATION_DB = 6.0
MIN_WINDOWS = 8
STABLE_WINDOWS = 3


def _energy(media, channel, target, limit):
    if channel is not None and (type(channel) is not int or not 1 <= channel <= media.channels):
        refuse("speaker-source", f"{media.name}: invalid speaker channel {channel!r}",
               "Number the channels starting at 1 and choose a channel present in the recording.")
    downmix = f"pan=mono|c0=c{channel - 1}" if channel else "aformat=channel_layouts=mono"
    run([FFMPEG, "-v", "error", "-xerror", "-nostdin", "-y", "-i", str(media.path), "-map", "0:a:0",
         "-af", f"{downmix},aresample=async=1:first_pts=0,aresample={RATE}", "-t", str(limit + 1),
         "-f", "f32le", str(target)], media.name)
    with open(target, "rb") as samples:
        blocks = []
        while data := samples.read(4 * BLOCK * 100):
            wave = np.frombuffer(data, dtype="<f4")
            complete = len(wave) // BLOCK
            blocks.extend(np.sqrt(np.mean(wave[:complete * BLOCK].reshape(-1, BLOCK) ** 2, axis=1)))
    target.unlink()
    return np.asarray(blocks)


def measure_speakers(definitions, groups, external, files, work, bounds, limit):
    first, last = bounds
    count = math.ceil((last - first) / STEP)
    centers = float(first) + (np.arange(count) + 0.5) * float(STEP)
    tracks, labels, angles = [], [], []
    for index, definition in enumerate(definitions):
        if not isinstance(definition, dict):
            refuse("speaker-source", "each speaker must be an object", "Check cameras.json.")
        label, angle = definition.get("id"), definition.get("angle")
        source = definition.get("source")
        if (not isinstance(label, str) or not label or label in labels
                or not isinstance(angle, str) or angle not in groups or not isinstance(source, dict)):
            refuse("speaker-source", f"invalid speaker entry {definition!r}",
                   "Give each speaker a unique ID, a known angle and a microphone source.")
        kind, channel = source.get("type"), source.get("channel")
        if kind == "external" and external:
            parts = [external]
        elif kind == "angle" and isinstance(source.get("angle"), str) and source["angle"] in groups:
            parts = groups[source["angle"]]
        elif kind == "file" and isinstance(source.get("path"), str) and source["path"] in files:
            name = source["path"]
            media = inspect(name, files[name], limit, picture=False)
            if not media.audio:
                refuse("speaker-source", f"{name} has no sound", "Supply a readable microphone recording.")
            scratch = work / f"speaker-match-{index}.f32"
            clip = matching_sound(media, scratch, limit)
            reference = np.memmap(work / "reference.f32", mode="r", dtype="<f4")
            try:
                media.clock = fit_camera([measure_clip(name, clip, reference)])[name]
            finally:
                clip._mmap.close()
                reference._mmap.close()
                scratch.unlink()
            parts = [media]
        else:
            refuse("speaker-source", f"{label}: microphone source is missing or unknown",
                   "Choose external, a file in the ZIP, or one of the camera angles.")
        values = np.zeros(count)
        for media in parts:
            energy = _energy(media, channel, work / f"speaker-{index}.f32", limit)
            if not len(energy):
                continue
            scaled = (np.arange(len(energy)) + 0.5) * float(STEP)
            if media.clock:
                scaled = media.clock.offset + media.clock.speed * scaled
            values = np.maximum(values, np.interp(centers, scaled, energy, left=0, right=0))
        tracks.append(values)
        labels.append(label)
        angles.append(angle)
    return labels, angles, np.asarray(tracks)


def separate(labels, tracks):
    if len(labels) < 2:
        return None, {"reason": "at least two distinct speaker microphones are required", "speakers": []}
    # Normalize using loud regions so one microphone's gain cannot win
    # simply because it was recorded at a higher level.
    levels = np.maximum(np.percentile(tracks, 95, axis=1), 1e-6)
    energy = tracks / levels[:, None]
    order = np.argsort(energy, axis=0, kind="stable")
    best, second = order[-1], order[-2]
    index = np.arange(len(best))
    loudest = energy[best, index]
    ratio = 20 * np.log10(np.maximum(loudest, 1e-8) / np.maximum(energy[second, index], 1e-8))
    clearly_louder = (loudest >= 0.15) & (tracks[best, index] >= 0.001) & (ratio >= SEPARATION_DB)
    stats = []
    for i, label in enumerate(labels):
        won = best == i
        audible = won & (tracks[i] >= 0.001) & (energy[i] >= 0.15)
        clear = won & clearly_louder
        stats.append({"id": label, "clear_windows": int(clear.sum()),
                      "dominant_windows": int(audible.sum()),
                      "median_separation_db": float(np.median(ratio[audible])) if audible.any() else None})
    report = {"threshold_db": SEPARATION_DB, "window_seconds": float(STEP), "speakers": stats}
    if any(row["clear_windows"] < MIN_WINDOWS or row["clear_windows"] < row["dominant_windows"] * 0.4
           for row in stats):
        report["reason"] = "one or more microphones have too little clearly separate speech"
        return None, report
    return np.where(clearly_louder, best, -1), report


def speaker_proposals(winners, angles, fps, minimum, reaction):
    changes = []
    previous = None
    for n in range(len(winners) - STABLE_WINDOWS + 1):
        speaker = winners[n]
        if speaker >= 0 and speaker != previous and np.all(winners[n:n + STABLE_WINDOWS] == speaker):
            changes.append((math.ceil(n * STEP * fps), angles[speaker]))
            previous = speaker
    if not reaction:
        return changes
    spacing = math.ceil(Fraction(str(minimum)) * fps)
    eligible = [(start + spacing, angle) for (start, angle), (end, _) in zip(changes, changes[1:])
                if end - start >= 3 * spacing and len(set(angles)) > 1]
    extra = []
    for i, (at, speaker) in enumerate(eligible, 1):
        if math.floor(i * reaction) > math.floor((i - 1) * reaction):
            extra.extend([(at, next(angle for angle in angles if angle != speaker)), (at + spacing, speaker)])
    return sorted(changes + extra)


def speaker_error(report):
    values = ", ".join(f"{row['id']}: {row['median_separation_db']} dB, {row['clear_windows']} clear windows"
                       for row in report.get("speakers", []))
    return Stop("multicam.speaker-separation", f"{report['reason']}. {values}".rstrip(),
                "Use isolated speaker microphones, or use auto or fixed-times to cycle angles.")
