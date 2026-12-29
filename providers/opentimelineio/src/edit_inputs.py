"""Read the supported version-one editing interchange documents."""

from dataclasses import dataclass
from fractions import Fraction as F
import json
from pathlib import Path

from edit_time import EditError, drift_segments, frame_rate, nearest, rational

EDGE = F(1, 4)


@dataclass(frozen=True)
class Span:
    media: str
    at: F
    start: F
    duration: F
    speed: F = F(1)


@dataclass(frozen=True)
class Track:
    kind: str
    name: str
    clips: list


@dataclass(frozen=True)
class Edit:
    name: str
    tracks: list
    markers: list
    picture_error: F = F(0)
    audio_error: F = F(0)
    warnings: tuple = ()


def json_file(path):
    try:
        def pairs(items):
            result = {}
            for key, value in items:
                if key in result:
                    raise EditError(f"Duplicate field {key!r}")
                result[key] = value
            return result

        with Path(path).open("rb") as source:
            raw = source.read(8 * 1024 * 1024 + 1)
        if len(raw) > 8 * 1024 * 1024:
            raise EditError("JSON exceeds 8 MiB")
        return json.loads(raw, object_pairs_hook=pairs)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise EditError(f"Cannot read JSON: {exc}") from exc


def fields(value, where, required, optional=()):
    if not isinstance(value, dict):
        raise EditError(f"{where} must be an object")
    for key in value:
        if key not in required and key not in optional:
            raise EditError(f"{where}: unknown field {key!r}")
    for key in required:
        if key not in value:
            raise EditError(f"{where}: missing field {key!r}")


def sequence(value, where):
    if not isinstance(value, list):
        raise EditError(f"{where} must be an array")
    return value


def name(value, where):
    if not isinstance(value, str) or not value.strip() or len(value) > 1024:
        raise EditError(f"{where} must be a nonempty string of at most 1024 characters")
    return value


def integer(value, where):
    if type(value) is not int or value < 0:
        raise EditError(f"{where} must be a nonnegative integer")
    return value


def source_map(document, mapping):
    if not isinstance(document, dict) or type(document.get("version")) is not int or document["version"] != 1:
        raise EditError("Expected cut list version 1")
    paths = {}
    if mapping is not None:
        fields(mapping, "media map", ("version", "files"))
        if type(mapping["version"]) is not int or mapping["version"] != 1 or not isinstance(mapping["files"], dict):
            raise EditError("Expected media map version 1 with a files object")
        paths = {name(key, "media key"): name(path, f"media path for {key}") for key, path in mapping["files"].items()}
    kind = document.get("kind")
    if kind == "edit-cut-list":
        fields(document, "cut list", ("version", "kind", "frame_rate", "media", "tracks"), ("name", "markers"))
        if not isinstance(document["media"], dict):
            raise EditError("media must be an object")
        for key, entry in document["media"].items():
            name(key, "media ID")
            fields(entry, f"media {key}", ("path",))
            paths.setdefault(key, name(entry["path"], "media path"))
        unknown = paths.keys() - document["media"].keys()
        if unknown:
            raise EditError(f"Unknown media map key {min(unknown)!r}")
    elif kind is None and {"clocks", "layout", "timebase"}.intersection(document):
        fields(document, "multicam report", ("version", "timebase", "fps", "layout", "frames",
                                           "output_range_seconds", "main_sound", "clocks", "cuts"),
               ("reference", "switch", "picture_timing_error_max_ms", "replayable", "picture_coverage_seconds",
                "picture_gaps_seconds", "trimmed_sound_seconds", "frame_rounding_trim_seconds", "warnings",
                "speaker_separation", "main_sound_channels_mixed_to_both_ears"))
        if document["layout"] != "cut" or document["timebase"] != "microseconds" or document.get("replayable") is False:
            raise EditError("Multicam input requires a replayable cut layout")
        if not isinstance(document["clocks"], dict):
            raise EditError("clocks must be an object")
        clock_files = set()
        for angle, clocks in document["clocks"].items():
            for clock in sequence(clocks, f"clocks.{angle}"):
                fields(clock, f"clock {angle}", ("file", "offset_seconds", "speed", "picture_seconds"),
                       ("drift_ppm", "nudge_seconds", "uncertainty_ms", "sound_spread_ms"))
                key = name(clock["file"], "clock file")
                clock_files.add(key)
                paths.setdefault(key, key)
        expected = clock_files | ({"external"} if document["main_sound"] == "external" else set())
        unknown = paths.keys() - expected
        if unknown:
            raise EditError(f"Unknown media map key {min(unknown)!r}")
        if document["main_sound"] == "external" and "external" not in paths:
            raise EditError("Missing media map key 'external' for the main sound recording")
    elif kind == "clips":
        fields(document, "find-clips report", ("version", "kind", "source_duration", "clips"), ("speech", "silence"))
    elif kind is None and {"cuts_seconds", "shot_durations_seconds", "video"}.intersection(document):
        fields(document, "edit blueprint", ("version", "duration_seconds", "cuts_seconds", "video"),
               ("shot_durations_seconds", "measured_cuts_seconds", "measured_duration_seconds", "color", "audio"))
        fields(document["video"], "blueprint video", ("fps",), ("width", "height", "aspect_ratio"))
        fields(document["video"]["fps"], "blueprint fps", ("numerator", "denominator"))
    else:
        raise EditError(f"Unknown cut list kind {kind!r}; expected edit-cut-list, multicam, find-clips, or edit-blueprint")
    if kind == "clips" or "cuts_seconds" in document:
        if set(paths) != {"source"}:
            raise EditError("This report requires one media map entry named 'source'")
    if not paths:
        raise EditError("No source media identified")
    return paths


def pick_rate(document, media, setting):
    rates = {item.fps for item in media.values() if item.fps}
    if setting != "auto":
        return frame_rate(setting)
    if "fps" in document:
        return frame_rate(document["fps"])
    if "frame_rate" in document and document["frame_rate"] != "auto":
        return frame_rate(document["frame_rate"])
    if "cuts_seconds" in document:
        rate = document["video"]["fps"]
        return frame_rate(f'{rate["numerator"]}/{rate["denominator"]}')
    if len(rates) > 1:
        raise EditError("Mixed source frame rates require an explicit frame_rate")
    if not rates:
        raise EditError("Specify frame_rate when there is no source video rate")
    return rates.pop()


def require_media(media, key, kind):
    key = name(key, "media ID")
    if key not in media:
        raise EditError(f"Missing media {key!r}")
    item = media[key]
    if (kind == "video" and not item.fps) or (kind == "audio" and not item.sample_rate):
        raise EditError(f"Media {key!r} has no {kind} stream")
    return item


def read_edit(document, media, rate):
    if document.get("kind") == "edit-cut-list":
        return read_tracks(document, media, rate)
    if "clocks" in document:
        return read_multicam(document, media, rate)
    return read_single_source(document, media, rate)


def range_check(media, key, kind, start, end):
    source = require_media(media, key, kind)
    first, last = source.picture if kind == "video" else source.sound
    if start < first or end > last or end <= start:
        raise EditError(f"{key!r} {kind} range [{float(start):.9g}, {float(end):.9g}) s "
                        f"is outside available [{float(first):.9g}, {float(last):.9g}) s")
    if kind == "audio" and not any(a <= start < end <= b for a, b in source.audio_parts):
        raise EditError(f"{key!r} has a sound gap within [{float(start):.9g}, {float(end):.9g}) s")


def read_tracks(document, media, rate):
    authored_rate = rate if document["frame_rate"] == "auto" else frame_rate(document["frame_rate"])
    tracks = []
    for track in sequence(document["tracks"], "tracks"):
        fields(track, "track", ("kind", "name", "clips"))
        kind = track["kind"]
        if kind not in ("video", "audio"):
            raise EditError(f"Unknown track kind {kind!r}")
        clips, next_at = [], F(0)
        edges = ("in", "out") if kind == "video" else ("in_sample", "out_sample")
        for clip in sequence(track["clips"], "clips"):
            fields(clip, "clip", ("media", "at", *edges), ("speed",))
            key = clip["media"]
            item = require_media(media, key, kind)
            clock = item.fps if kind == "video" else item.sample_rate
            # Frame zero is the first picture and sample zero the first sound, however late the file starts them.
            first = item.picture[0] if kind == "video" else item.sound[0]
            start, end = (first + F(integer(clip[edge], edge)) / clock for edge in edges)
            at = F(integer(clip["at"], "at"), authored_rate)
            speed = rational(clip.get("speed", 1))
            if speed <= 0:
                raise EditError("speed must be positive")
            range_check(media, key, kind, start, end)
            duration = (end - start) / speed
            if at < next_at or (at * rate).denominator != 1:
                raise EditError(f"Overlapping or off-grid clip at {float(at):.9g} s")
            if speed != 1 and ((duration * rate).denominator != 1 or (duration * clock).denominator != 1):
                raise EditError(f"Requested speed for {key!r} cannot preserve the exact endpoints")
            clips.append(Span(key, at, start, duration, speed))
            next_at = at + duration
        tracks.append(Track(kind, name(track["name"], "track name"), clips))
    markers = []
    for marker in sequence(document.get("markers", []), "markers"):
        fields(marker, "marker", ("frame", "name"))
        markers.append((F(integer(marker["frame"], "marker frame"), authored_rate), name(marker["name"], "marker name")))
    return Edit(name(document.get("name", "Edit"), "timeline name"), tracks, markers)


def read_single_source(document, media, rate):
    source = require_media(media, "source", "video")
    clips, audio, markers = [], [], []
    if document.get("kind") == "clips":
        rows = sequence(document["clips"], "find-clips selections")
        for row in rows:
            fields(row, "clip suggestion", ("rank", "start", "end"),
                   ("duration", "score", "peak_db", "speech_ratio", "reason"))
        windows = [(row["start"], row["end"], f'Select {integer(row["rank"], "rank")}') for row in rows]
    else:
        boundaries = [0, *sequence(document["cuts_seconds"], "blueprint cuts"), document["duration_seconds"]]
        windows = [(start, end, f"Shot {i}") for i, (start, end) in enumerate(zip(boundaries, boundaries[1:]), 1)]
    at = F(0)
    for start, end, title in windows:
        first, last = source.picture
        start, end = (first + F(nearest((rational(value) - first) * source.fps)) / source.fps for value in (start, end))
        # Reports measure the whole file, whose sound may start before or end after its picture.
        if first - EDGE <= start < first:
            start = first
        if last < end <= last + EDGE:
            end = last
        range_check(media, "source", "video", start, end)
        duration = end - start
        clips.append(Span("source", at, start, duration))
        for sound_start, sound_end in source.audio_parts:
            a, b = max(start, sound_start), min(end, sound_end)
            if b > a:
                audio.append(Span("source", at + a - start, a, b - a))
        markers.append((at, title))
        at += duration
    tracks = [Track("video", "Picture", clips)]
    if audio:
        tracks.append(Track("audio", "Sound", audio))
    return Edit("Clip selections" if document.get("kind") else "Edit blueprint", tracks, markers)


def checked_pair(value, where):
    if len(sequence(value, where)) != 2:
        raise EditError(f"{where} must have two endpoints")
    first, end = map(rational, value)
    if end <= first:
        raise EditError(f"{where} has a nonpositive duration")
    return first, end


def clock_spans(parts, at, stop, origin, rate, media, kind):
    result, worst = [], F(0)
    ordered = list(parts)
    while at < stop:
        absolute = origin + F(at, rate)
        # Rounding of serialized decimal coverage can be subnanosecond.
        epsilon = F(1, 10**9)
        available = [i for i, p in enumerate(ordered) if p[1] - epsilon <= absolute < p[2] - epsilon]
        if not available:
            raise EditError(f"No {kind} coverage at timeline {float(F(at, rate)):.6f} s")
        active = available[0] if kind == "video" else max(available, key=lambda i: ordered[i][2])
        key, _, end, offset, speed = ordered[active]
        earlier = [p[1] for p in ordered[:active] if kind == "video" and p[1] > absolute + epsilon]
        if earlier:
            end = min(end, min(earlier))
        item = require_media(media, key, kind)
        source_rate = item.fps if kind == "video" else item.sample_rate
        limit = speed / (2 * source_rate) if kind == "video" else F(999, 100000)
        finish = min(stop, ((end - origin - epsilon) * rate).__ceil__())
        if finish <= at:
            raise EditError(f"Empty {kind} coverage at {float(absolute):.6f} s")
        if kind == "video":
            coverage = item.picture
        else:
            coverage = next((span for span in item.audio_parts
                             if span[0] * speed + offset - epsilon <= absolute < span[1] * speed + offset),
                            item.sound)
        for start, last, source, error in drift_segments(at, finish, origin, offset, speed,
                                                       source_rate, rate, limit, *coverage):
            duration = F(last - start, rate)
            try:
                range_check(media, key, kind, source, source + duration)
            except EditError as exc:
                raise EditError(f"At timeline {float(F(start, rate)):.6f} s: {exc}") from exc
            result.append(Span(key, F(start, rate), source, duration))
            worst = max(worst, error)
        at = finish
    return result, worst


def read_multicam(document, media, rate):
    warnings = ()
    if document.get("main_sound_channels_mixed_to_both_ears"):
        warnings = ("The main sound has one speaker per channel. The multicamera video played both in both ears. "
                    "The timeline holds the original recording, so set its channels to mono in the editor.",)
    original_rate = frame_rate(document["fps"])
    origin, _ = checked_pair(document["output_range_seconds"], "multicam output range")
    length = F(integer(document["frames"], "multicam frames"), original_rate)
    end_tick = nearest(length * rate)
    cuts = []
    for cut in sequence(document["cuts"], "multicam cuts"):
        fields(cut, "multicam cut", ("frame", "angle", "start", "sources"), ("requested_start",))
        frame = integer(cut["frame"], "multicam cut frame")
        tick = nearest(F(frame, original_rate) * rate)
        if (cuts and tick <= cuts[-1][0]) or tick >= end_tick:
            raise EditError(f"Multicam cut at frame {frame} falls outside the chosen timeline grid")
        sources = sequence(cut["sources"], "multicam cut sources")
        if len(sources) != 1:
            raise EditError(f"Multicam cut at frame {frame} must identify one source clip")
        fields(sources[0], "multicam source", ("angle", "file", "frame", "time_seconds"))
        cuts.append((tick, name(cut["angle"], "multicam cut angle"), sources[0]))
    if not cuts or cuts[0][0] != 0:
        raise EditError("Multicam picture must start at frame zero")
    picture, picture_error = [], F(0)
    for (at, angle, source), stop in zip(cuts, [row[0] for row in cuts[1:]] + [end_tick]):
        if angle not in document["clocks"] or source["angle"] != angle:
            raise EditError(f"Unknown or mismatched multicam angle {angle!r}")
        parts = []
        for clock in document["clocks"][angle]:
            first, last = checked_pair(clock["picture_seconds"], f'{clock["file"]} picture coverage')
            offset = rational(clock["offset_seconds"]) + rational(clock.get("nudge_seconds", 0))
            parts.append((clock["file"], first, last, offset, rational(clock["speed"])))
        spans, error = clock_spans(parts, at, stop, origin, rate, media, "video")
        if spans[0].media != source["file"]:
            raise EditError(f"Multicam cut at output frame {at} does not match its recorded source file")
        picture.extend(spans)
        picture_error = max(picture_error, error)
    sound = name(document["main_sound"], "main_sound")
    parts = []
    if sound == "external":
        item = require_media(media, "external", "audio")
        parts.extend(("external", start, end, F(0), F(1)) for start, end in item.audio_parts)
    else:
        if sound not in document["clocks"]:
            raise EditError(f"Unknown main sound angle {sound!r}")
        for clock in document["clocks"][sound]:
            item = require_media(media, clock["file"], "audio")
            offset, speed = rational(clock["offset_seconds"]), rational(clock["speed"])
            parts.extend((clock["file"], start * speed + offset, end * speed + offset, offset, speed)
                         for start, end in item.audio_parts)
    audio_rate = max(require_media(media, part[0], "audio").sample_rate for part in parts)
    audio_end = nearest(F(end_tick, rate) * audio_rate)
    audio, audio_error = clock_spans(parts, 0, audio_end, origin, F(audio_rate), media, "audio")
    return Edit("Multicam edit", [Track("video", "Picture", picture), Track("audio", "Main sound", audio)],
                [], picture_error, audio_error, warnings)
