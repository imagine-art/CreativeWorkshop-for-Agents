"""Assemble aligned camera angles, continuous sound, and a reusable cut list."""

from collections import defaultdict
from fractions import Fraction
import json
import math
from pathlib import Path
import tempfile

from multicam_clock import SYNC_TARGET, ClipClock, fit_camera, measure_clip
from multicam_edit import Coverage, edit_mode, frame_rate, merge_ranges, plan_cuts, select_sound
from multicam_media import (
    CUT_LIST_LIMIT, FFMPEG, SOUND, VIDEO_SUFFIXES, canvas, check_cut_count, extract_archive, inspect,
    json_object, json_text, matching_sound, refuse, render_picture, render_sound, run,
)
from multicam_speakers import measure_speakers, separate, speaker_error, speaker_proposals
from mic_sync import Stop


TAKE_SECONDS = 3600


def read_manifest(files):
    if "cameras.json" not in files:
        clips = sorted(name for name, path in files.items() if path.suffix in VIDEO_SUFFIXES)
        manifest = {"version": 1, "angles": [{"id": name, "clips": [name]} for name in clips]}
    else:
        manifest = json_object(files["cameras.json"])
    angles = manifest.get("angles")
    if manifest.get("version") != 1 or not isinstance(angles, list) or len(angles) < 2:
        refuse("manifest", "expected version 1 and at least two camera angles", "Check cameras.json.")
    seen_angles, seen_clips = set(), set()
    for angle in angles:
        if not isinstance(angle, dict):
            refuse("manifest", "each angle must be an object", "Check cameras.json.")
        name, clips, nudge = angle.get("id"), angle.get("clips"), angle.get("nudge", 0)
        if (not isinstance(name, str) or not 1 <= len(name) <= 240 or name in seen_angles
                or name in ("auto", "external") or not isinstance(clips, list) or not clips
                or type(nudge) not in (int, float) or not math.isfinite(nudge) or abs(nudge) > 0.5):
            refuse("manifest", f"invalid angle entry {angle!r}",
                   "Use unique angle IDs, a list of clips, and nudge between -0.5 and 0.5 seconds.")
        seen_angles.add(name)
        for clip in clips:
            if (not isinstance(clip, str) or clip not in files or clip in seen_clips
                    or files[clip].suffix not in VIDEO_SUFFIXES):
                refuse("manifest", f"{name}: invalid or repeated clip {clip!r}",
                       "List each camera clip once using its exact ZIP member name.")
            seen_clips.add(clip)
    speakers = manifest.get("speakers", [])
    if not isinstance(speakers, list):
        refuse("manifest", "speakers must be an array", "Check cameras.json.")
    return angles, speakers


def align_sources(groups, angles, external, work):
    candidates = [media for group in groups.values() for media in group if media.audio]
    if not candidates or (external and not external.audio):
        refuse("sound", "no usable reference sound", "Use camera clips with sound and a readable external recording.")
    # Clips of one camera never overlap, so a camera that was restarted cannot be the common clock.
    whole = [group[0] for group in groups.values() if len(group) == 1 and group[0].audio]
    if not external and not whole:
        refuse("sound", "every camera was stopped and restarted, so nothing ties their clips together",
               "Add one uninterrupted camera or a separate sound recording of the whole take.")
    reference = external or max(whole, key=lambda media: media.end)
    ref_waveform = matching_sound(reference, work / "reference.f32", TAKE_SECONDS)
    try:
        align_groups(groups, angles, reference, ref_waveform, work)
    finally:
        ref_waveform._mmap.close()
    return reference


def align_groups(groups, angles, reference, ref_waveform, work):
    for definition in angles:
        group = groups[definition["id"]]
        measured = []
        for media in group:
            if not media.audio:
                refuse("sound", f"{media.name} has no matching sound", "Use clips with their original camera sound.")
            if media is reference:
                continue
            scratch = work / "match.f32"
            clip = matching_sound(media, scratch, TAKE_SECONDS)
            try:
                measured.append(measure_clip(media.name, clip, ref_waveform))
            finally:
                clip._mmap.close()
                scratch.unlink()
        nudge = definition.get("nudge", 0)
        if reference in group:
            reference.clock = ClipClock(0.0, 1.0, 0.0, 0.0, nudge)
        else:
            clocks = fit_camera(measured, nudge)
            for media in group:
                media.clock = clocks[media.name]


def report_clocks(groups):
    return {
        angle: [{"file": media.name, "offset_seconds": media.clock.offset, "speed": media.clock.speed,
                 "drift_ppm": (media.clock.speed - 1) * 1e6, "nudge_seconds": media.clock.nudge,
                 "uncertainty_ms": media.clock.uncertainty * 1000,
                 "sound_spread_ms": media.clock.sound_spread * 1000,
                 "picture_seconds": [float(media.mapped(media.stamps[0], True)), float(media.mapped(media.end, True))]}
                for media in sources]
        for angle, sources in groups.items()
    }


def coverage_report(order, pictures, first, end):
    coverage, gaps = {}, {}
    for angle in order:
        spans = merge_ranges((item.start, item.end) for item in pictures if item.angle == angle)
        coverage[angle] = [[float(left), float(right)] for left, right in spans]
        cursor = first
        uncovered = []
        for left, right in spans:
            if cursor < min(left, end):
                uncovered.append([float(cursor), float(min(left, end))])
            cursor = max(cursor, right)
        if cursor < end:
            uncovered.append([float(cursor), float(end)])
        gaps[angle] = uncovered
    return coverage, gaps


def invoke(inputs, settings, output_dir):
    destination = Path(output_dir)
    with tempfile.TemporaryDirectory(dir=destination, prefix="multicam-") as temporary:
        work = Path(temporary)
        files = extract_archive(inputs["cameras"]["path"], work)
        angles, speakers = read_manifest(files)
        order = [angle["id"] for angle in angles]
        edit = json_object(inputs["edit"]["path"], CUT_LIST_LIMIT) if "edit" in inputs else None
        mode = edit_mode(settings["switch"], settings["layout"], edit, bool(speakers))
        groups = defaultdict(list)
        for angle in angles:
            for name in angle["clips"]:
                groups[angle["id"]].append(inspect(name, files[name], TAKE_SECONDS))
        external = None
        if "audio" in inputs:
            external = inspect("external", Path(inputs["audio"]["path"]), TAKE_SECONDS, picture=False)
        reference = align_sources(groups, angles, external, work)
        pictures = [Coverage(angle, media.mapped(media.stamps[0], True), media.mapped(media.end, True))
                    for angle, sources in groups.items() for media in sources]
        sounds = {angle: merge_ranges((media.mapped(left), media.mapped(right))
                                      for media in sources for left, right in media.audio)
                  for angle, sources in groups.items()}
        if external:
            sounds["external"] = external.audio
        selection = settings["main_sound"]
        if selection == "auto" and edit and edit.get("replayable") is True:
            selection = edit.get("main_sound", "auto")
        sound, bounds = select_sound(selection, external, order, sounds, pictures)
        first, last = bounds
        if last - first > TAKE_SECONDS:
            refuse("duration", "the covered take exceeds 60 minutes", "Split the take into shorter parts.")
        first_media = groups[order[0]][0]
        nominal = first_media.fps
        if not settings["fps"] and edit and edit.get("replayable") is True:
            try:
                nominal = Fraction(edit["fps"])
            except (KeyError, ValueError, TypeError, ZeroDivisionError):
                refuse("edit", "invalid replay frame rate", "Use the fps fraction from the returned cut list.")
        fps = frame_rate(settings["fps"], nominal)
        separation = None
        proposals = ()
        warnings = [f"{media.name}: sound alignment may be off by {1000 * media.clock.uncertainty:.1f} ms"
                    for sources in groups.values() for media in sources if media.clock.uncertainty > SYNC_TARGET]
        if mode == "speaker":
            try:
                labels, speaker_angles, tracks = measure_speakers(
                    speakers, groups, external, files, work, bounds, TAKE_SECONDS)
                winners, separation = separate(labels, tracks)
                if winners is None:
                    raise speaker_error(separation)
                proposals = speaker_proposals(winners, speaker_angles, fps, settings["minimum_shot"],
                                              settings["reaction_shots"])
            except Stop as exc:
                if settings["switch"] != "auto":
                    raise
                mode = "fixed-times"
                warnings.append(f"Auto cycled angles: {exc}")
        elif settings["switch"] == "auto" and mode == "fixed-times" and edit is None:
            warnings.append("Auto cycled angles because no speaker map was supplied.")
        count, cuts = plan_cuts(mode, order, pictures, bounds, fps, settings["minimum_shot"], edit, proposals)
        check_cut_count(cuts, groups)
        end = first + Fraction(count, 1) / fps
        video_only, pcm = work / "picture.mp4", work / "sound.f32"
        width, height, largest_error = render_picture(
            video_only, groups, cuts, first, count, fps, canvas(first_media), first_media.color)
        sound_sources = [external] if sound == "external" else groups[sound]
        microphones = assigned_channels(speakers, sound)
        render_sound(pcm, sound_sources, first, end, microphones)
        rendered = work / "video.mp4"
        run([FFMPEG, "-v", "error", "-nostdin", "-y", "-i", str(video_only), "-f", "f32le",
             "-ar", str(SOUND), "-ac", "2", "-i", str(pcm), "-map", "0:v:0", "-map", "1:a:0",
             "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(rendered)], "output")
        coverage, gaps = coverage_report(order, pictures, first, end)
        report = {"version": 1, "timebase": "microseconds", "fps": str(fps), "layout": settings["layout"],
                  "replayable": settings["layout"] == "cut", "switch": mode, "main_sound": sound,
                  "reference": reference.name, "frames": count, "output_range_seconds": [float(first), float(end)],
                  "picture_timing_error_max_ms": largest_error * 1000, "clocks": report_clocks(groups),
                  "picture_coverage_seconds": coverage, "picture_gaps_seconds": gaps,
                  "trimmed_sound_seconds": [float(first - sounds[sound][0][0]),
                                            float(sounds[sound][-1][1] - end)],
                  "frame_rounding_trim_seconds": float(last - end), "cuts": cuts, "warnings": warnings,
                  "speaker_separation": separation, "main_sound_channels_mixed_to_both_ears": bool(microphones)}
        report_file = work / "cut-list.json"
        report_file.write_text(json_text(report), encoding="utf-8")
        video_path, cut_path = destination / "video.mp4", destination / "cut-list.json"
        rendered.replace(video_path)
        report_file.replace(cut_path)
    return {"video": {"path": str(video_path), "format": "mp4",
                      "props": {"width": width, "height": height, "duration": float(end - first),
                                "fps": float(fps), "format": "mp4", "has_audio": True}},
            "cut_list": {"path": str(cut_path), "format": "json", "props": {"cuts": len(cuts)}}}


def assigned_channels(speakers, main_sound):
    """The main recording's speaker microphones, or none unless there are at least two."""
    channels = set()
    for speaker in speakers:
        source = speaker.get("source") if isinstance(speaker, dict) else None
        if not isinstance(source, dict) or type(source.get("channel")) is not int:
            continue
        if ((source.get("type") == "external" and main_sound == "external")
                or (source.get("type") == "angle" and source.get("angle") == main_sound)):
            channels.add(source["channel"])
    return channels if len(channels) > 1 else set()
