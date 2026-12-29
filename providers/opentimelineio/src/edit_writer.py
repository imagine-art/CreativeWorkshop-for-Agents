"""Write and independently check native OpenTimelineIO interchange."""

from fractions import Fraction as F
from pathlib import PureWindowsPath
from urllib.parse import quote

import opentimelineio as otio

from edit_time import EditError, timecode


def media_url(target, path, bundled):
    path = str(path).replace("\\", "/")
    if bundled or target == "resolve":
        return path
    win = PureWindowsPath(path)
    if win.drive and not path.startswith("//"):
        return "file:///" + quote(path, safe="/:")
    if path.startswith("//"):
        return "file:" + quote(path, safe="/")
    return "file://" + quote(path, safe="/")


def rt(seconds, rate):
    return otio.opentime.RationalTime(float(seconds * rate), float(rate))


def time_range(start, duration, rate):
    return otio.opentime.TimeRange(rt(start, rate), rt(duration, rate))


def build_timeline(edit, media, urls, rate, start_label):
    start, drop = timecode(start_label, rate)
    timeline = otio.schema.Timeline(name=edit.name)
    timeline.global_start_time = otio.opentime.RationalTime(start, float(rate))
    timeline.metadata["creativeworkshop"] = {
        "rate": str(rate), "timecode_start": start_label, "drop_frame": drop,
    }
    for track in edit.tracks:
        destination = otio.schema.Track(
            name=track.name, kind=otio.schema.TrackKind.Video if track.kind == "video" else otio.schema.TrackKind.Audio)
        cursor = F(0)
        for span in track.clips:
            if span.at < cursor:
                raise EditError(f"Track {track.name!r} overlaps at {float(span.at):.6f} s")
            if span.at > cursor:
                destination.append(otio.schema.Gap(source_range=time_range(F(0), span.at - cursor, rate)))
            item = media[span.media]
            start, end = item.picture if track.kind == "video" else item.sound
            clock = item.fps if track.kind == "video" else item.sample_rate
            reference = otio.schema.ExternalReference(
                target_url=urls[span.media], available_range=time_range(item.start + start, end - start, clock))
            clip = otio.schema.Clip(name=span.media, media_reference=reference,
                                   source_range=time_range(item.start + span.start, span.duration, clock))
            if span.speed != 1:
                clip.effects.append(otio.schema.LinearTimeWarp(time_scalar=float(span.speed)))
            destination.append(clip)
            cursor = span.at + span.duration
        timeline.tracks.append(destination)
    for at, name in edit.markers:
        timeline.tracks.markers.append(otio.schema.Marker(name=name, marked_range=time_range(at, F(0), rate)))
    if not any(track.clips for track in edit.tracks):
        raise EditError("The timeline has no clips")
    return timeline


def close_time(actual, expected, where):
    # OTIO stores doubles. Require the same frame/sample coordinates to
    # within a small serialization epsilon, never a frame-sized tolerance.
    if abs(actual.to_seconds() - float(expected)) > 1e-9:
        raise EditError(f"Read-back changed {where}: {actual.to_seconds()} != {float(expected)} s")


def verify(timeline, edit, media, urls, rate, start_label):
    start, _ = timecode(start_label, rate)
    close_time(timeline.global_start_time, F(start, rate), "timeline start")
    if timeline.metadata["creativeworkshop"]["timecode_start"] != start_label:
        raise EditError("Read-back changed the timecode label")
    if len(timeline.tracks) != len(edit.tracks):
        raise EditError("Read-back changed the track count")
    for actual, intended in zip(timeline.tracks, edit.tracks):
        if actual.name != intended.name or actual.kind.lower() != intended.kind:
            raise EditError("Read-back changed a track name or kind")
        clips = [clip for clip in actual if isinstance(clip, otio.schema.Clip)]
        if len(clips) != len(intended.clips):
            raise EditError(f"Read-back changed the cut count in {intended.name!r}")
        for clip, span in zip(clips, intended.clips):
            if clip.name != span.media or clip.media_reference.target_url != urls[span.media]:
                raise EditError(f"Read-back changed source {span.media!r}")
            close_time(clip.range_in_parent().start_time, span.at, "clip placement")
            item = media[span.media]
            close_time(clip.source_range.start_time, item.start + span.start, "source in")
            close_time(clip.source_range.duration, span.duration, "timeline duration")
            speed = clip.effects[0].time_scalar if clip.effects else 1
            if len(clip.effects) != (span.speed != 1) or abs(speed - float(span.speed)) > 1e-12:
                raise EditError("Read-back changed the requested speed")
            computed_out = clip.source_range.start_time.to_seconds() + clip.source_range.duration.to_seconds() * speed
            if abs(computed_out - float(item.start + span.start + span.duration * span.speed)) > 1e-9:
                raise EditError("Read-back changed the source out point")
            first, last = item.picture if intended.kind == "video" else item.sound
            close_time(clip.media_reference.available_range.start_time, item.start + first, "available source start")
            close_time(clip.media_reference.available_range.duration, last - first, "available source length")
    if len(timeline.tracks.markers) != len(edit.markers):
        raise EditError("Read-back changed the marker count")
    for marker, (at, name) in zip(timeline.tracks.markers, edit.markers):
        if marker.name != name:
            raise EditError("Read-back changed a marker name")
        close_time(marker.marked_range.start_time, at, "marker time")


def write_checked(path, edit, media, urls, rate, start):
    timeline = build_timeline(edit, media, urls, rate, start)
    otio.adapters.write_to_file(timeline, str(path), adapter_name="otio_json")
    decoded = otio.adapters.read_from_file(str(path), adapter_name="otio_json")
    verify(decoded, edit, media, urls, rate, start)
