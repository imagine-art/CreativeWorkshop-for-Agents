"""Redraw the bad frames of a video and pass every other frame on exactly as it was decoded.

The video is read twice: once small, to find the bad frames, and once in full. Good frames go from the decoder to
the encoder without a colour conversion, with the time they had. The sound is copied, not encoded again.
"""
import json
import os
import re
import shutil
import subprocess
import tempfile
from bisect import bisect_right
from fractions import Fraction

import av
import numpy as np
from bad_frames import Search, apart, joined
from redraw import Between, moved, outside, tiles
from surface import DecodeError, _check_mp4_length, ffmpeg

LONGEST = 600          # seconds
LOOK_SIDE = 480        # frames are compared at this size
DRAW_SIDE = 960        # movement is measured at this size, and applied in full size
CUT = 0.25             # more of the picture than this does not fit: the frames around the gap are not one shot
STORED = {"yuv420p": "libx264", "yuvj420p": "libx264", "yuv420p10le": "libx265"}


class Unsuitable(Exception):
    pass


def fitted(width, height, side):
    scale = min(1, side / max(width, height))
    return max(16, round(width * scale)), max(16, round(height * scale))


def small(frame, side, form):
    width, height = fitted(frame.width, frame.height, side)
    return frame.reformat(width, height, form, interpolation="AREA").to_ndarray()


def planes(frame):
    """The numbers of every plane, without the padding at the end of the rows."""
    kind = np.uint8 if frame.format.components[0].bits == 8 else np.dtype("<u2")
    return [np.frombuffer(p, kind).reshape(-1, p.line_size // np.dtype(kind).itemsize)[:p.height, :p.width]
            for p in frame.planes]


def picture(arrays, like):
    """A new frame from planes, with the format, colours and time of another frame."""
    frame = av.VideoFrame(like.width, like.height, like.format.name)
    for plane, values in zip(frame.planes, arrays):
        rows = np.zeros((plane.height, plane.line_size // values.itemsize), values.dtype)
        rows[:, :plane.width] = values
        plane.update(rows.tobytes())
    frame.pts, frame.time_base = like.pts, like.time_base
    frame.colorspace, frame.color_range = like.colorspace, like.color_range
    return frame


class Source:
    """The pictures of a file in order, each with its own time."""

    def __init__(self, path):
        self.path = path
        try:
            with av.open(path, metadata_errors="replace") as file:      # an old title may not be UTF-8
                if not file.streams.video:
                    raise DecodeError("this file has no video in it")
                stream = file.streams.video[0]
                length = stream.duration * stream.time_base if stream.duration else (file.duration or 0) / av.time_base
                self.start = (file.start_time or 0) / av.time_base
                self.rate = stream.average_rate or stream.guessed_rate or Fraction(25)
                self.time_base = stream.time_base
                context = stream.codec_context
                self.size = context.width, context.height
                self.shape = context.sample_aspect_ratio
                self.colours = {name: int(getattr(context, name))
                                for name in ("color_primaries", "color_trc", "colorspace", "color_range")}
                if "mov" in file.format.name.split(","):
                    _check_mp4_length(path)
        except (av.FFmpegError, OSError) as exc:
            raise DecodeError(f"this file could not be read as video ({exc})") from exc
        if length > LONGEST:
            raise ValueError(f"the video is {float(length):.0f} s long, and the limit is {LONGEST} s; trim it first")
        self.rotation = 0

    def __iter__(self):
        previous = None
        try:
            with av.open(self.path, metadata_errors="replace") as file:
                stream = file.streams.video[0]
                stream.thread_type = "AUTO"
                for frame in file.decode(stream):
                    if frame.pts is None or previous is not None and frame.pts <= previous:
                        raise DecodeError("the frames of this video have no usable times")
                    if (frame.width, frame.height) != self.size:
                        raise Unsuitable("the size of the picture changes during the video")
                    if frame.interlaced_frame:
                        raise Unsuitable("this video is interlaced: every picture holds two moments")
                    if previous is None:
                        self.rotation = frame.rotation
                    previous = frame.pts
                    yield frame
        except av.FFmpegError as exc:
            raise DecodeError(f"the video is damaged or incomplete ({exc})") from exc


def listed(text, times):
    """The frames meant by a list such as '1.24, 2.5-2.6, f37, f40-f42'."""
    chosen = []
    for item in filter(None, re.split(r"[,;\s]+", re.sub(r"\s*-\s*", "-", text.strip()))):
        match = re.fullmatch(r"(f?)(\d+(?:\.\d+)?)(?:-(f?)(\d+(?:\.\d+)?))?", item)
        if not match or match[4] and match[1] != match[3] or match[1] and "." in item:
            raise ValueError(f"'{item}' is not a time or a frame; write 1.24, 2.5-2.6, f37 or f40-f42")
        ends = []
        for value in (match[2], match[4] or match[2]):
            number = int(value) if match[1] else bisect_right(times, float(value) + 1e-6) - 1
            if number >= len(times) or not match[1] and float(value) > times[-1] + 1:
                raise ValueError(f"'{item}' is after the end; the last frame is f{len(times) - 1} at {times[-1]:.3f} s")
            ends.append(number)
        if ends[0] > ends[1]:
            raise ValueError(f"'{item}' runs backwards")
        chosen += range(ends[0], ends[1] + 1)
    if not chosen:
        raise ValueError("find is 'listed', but 'times' names no frames")
    return chosen


def study(source, settings):
    """The runs to repair, the runs to leave, and the time of every frame."""
    find, max_gap = settings["find"], settings["max_gap"]
    search = Search(find, max_gap, settings["sensitivity"])
    times, first = [], None
    for frame in source:
        first = frame.pts if first is None else first
        times.append(float((frame.pts - first) * source.time_base))
        if times[-1] > LONGEST:
            raise ValueError(f"the video is longer than the limit of {LONGEST} s; trim it first")
        if find != "listed":
            search.add(small(frame, LOOK_SIDE, "bgr24"), frame.is_corrupt)
    if not times:
        raise DecodeError("no picture could be read from this file")
    if find != "listed":
        return *search.done(), times
    repair, leave = apart(joined(listed(settings["times"], times), "listed"), len(times), max_gap)
    if leave:
        run = leave[0]
        raise Unsuitable(f"frames {run.first} to {run.last} cannot be redrawn: {run.reason}")
    return repair, [], times


def misfit(between, before, after):
    """The share of the picture in which the frames around a gap do not show the same thing."""
    return float((tiles(outside(after, moved(before, between.back, 1))) > 17).mean())


def redrawn(before, bad, after, run):
    """New frames for a run, or None when the frames around it are not one continuous shot."""
    ends = [small(f, DRAW_SIDE, "gray") for f in (before, after)]
    between = Between(*ends)
    apart_by = misfit(between, *ends)
    run.match = round(1 - apart_by, 3)
    if apart_by > CUT:
        return None
    sides = planes(before), planes(after)
    begin, whole = before.pts, after.pts - before.pts
    frames = []
    for frame in bad:
        plan = between.plan((frame.pts - begin) / whole)
        frames.append(picture([between.draw(plan, a, b) for a, b in zip(*sides)], frame))
    return frames


def mended(source, runs):
    """Every frame of the video, with new ones in place of the runs. Runs that could not be redrawn get a reason."""
    starts = {run.first: run for run in runs}
    before, bad, run = None, [], None
    for number, frame in enumerate(source):
        frame = workable(frame)
        if number in starts:
            run = starts[number]
        if run and number <= run.last:
            bad.append(frame)
            continue
        if run:
            new = redrawn(before, bad, frame, run)
            if new is None:
                run.reason = "the frames around it do not show the same shot, so there may be a cut"
            yield from new or bad
            bad, run = [], None
        yield frame
        before = frame


def workable(frame):
    """Formats with one plane per colour are used as they are. The few others are spread out first."""
    parts = frame.format.components
    if len(frame.planes) == len(parts) and not frame.format.is_big_endian and frame.format.name != "pal8":
        return frame
    deep = parts[0].bits > 8
    new = frame.reformat(format="yuv444p10le" if deep else "yuv444p")
    new.pts, new.time_base = frame.pts, frame.time_base
    return new


def write(frames, source, path):
    first = next(frames)
    deep = first.format.components[0].bits > 8
    form = first.format.name if first.format.name in STORED else "yuv420p10le" if deep else "yuv420p"
    offset = round(source.start / source.time_base)
    with av.open(path, "w") as file:
        stream = file.add_stream(STORED[form], rate=source.rate)
        context = stream.codec_context
        stream.width, stream.height = source.size
        stream.pix_fmt = form
        context.time_base = stream.time_base = source.time_base
        if source.shape:
            context.sample_aspect_ratio = source.shape
        colours = dict(source.colours)
        convert = {}
        if first.format.is_rgb:
            colours.update(colorspace=1, color_range=1)
            convert = {"dst_colorspace": 1, "dst_color_range": 1}
        for name, value in colours.items():
            setattr(context, name, value)
        if form == "yuv420p10le":
            context.codec_tag = "hvc1"
            context.options = {"crf": "15", "preset": "medium", "x265-params": "log-level=error"}
        else:
            # With its macroblock tree on, x264 now and then stores the same pictures differently.
            context.options = {"crf": "14", "preset": "medium", "x264-params": "mbtree=0"}

        def send(frame):
            pts = frame.pts - offset
            if frame.format.name != form:
                frame = frame.reformat(format=form, **convert)
            frame.pts, frame.time_base, frame.pict_type = pts, source.time_base, 0
            file.mux(stream.encode(frame))

        send(first)
        for frame in frames:
            send(frame)
        file.mux(stream.encode(None))


def attach(silent, source, out):
    """Put the untouched sound next to the new pictures, and turn the picture the way the original was turned."""
    def run(sound):
        return subprocess.run(
            [ffmpeg(), "-v", "error", "-y", "-copyts", "-display_rotation", str(source.rotation), "-i", silent,
             "-itsoffset", f"{-source.start:.6f}", "-i", source.path, "-map", "0:v:0", "-map", "1:a?",
             "-map_metadata", "1", "-c:v", "copy", *sound, "-movflags", "+faststart", out],
            capture_output=True, text=True, encoding="utf-8", errors="replace")
    done = run(["-c:a", "copy"])
    if done.returncode:                          # a kind of sound that does not fit in an MP4
        done = run(["-c:a", "aac", "-b:a", "256k"])
    if done.returncode:
        raise RuntimeError(done.stderr.strip()[-400:] or "the sound could not be attached")


def repair(path, settings, out_dir):
    settings = {"find": "both", "times": "", "max_gap": 3, "sensitivity": 0.5, **settings}
    if settings["times"].strip() and settings["find"] != "listed":
        raise ValueError("'times' is only used when find is 'listed'")
    source = Source(path)
    runs, leave, times = study(source, settings)
    out = os.path.join(out_dir, "repaired.mp4")
    if runs:
        if source.size[0] % 2 or source.size[1] % 2:
            raise Unsuitable("the width and height must be even numbers; scale the video first")
        with tempfile.TemporaryDirectory(dir=out_dir) as work:
            silent = os.path.join(work, "silent.mp4")
            write(mended(source, runs), source, silent)
            cuts = [run for run in runs if run.reason]
            if cuts and settings["find"] == "listed":
                raise Unsuitable(f"frames {cuts[0].first} to {cuts[0].last} cannot be redrawn: {cuts[0].reason}")
            leave = sorted(leave + cuts, key=lambda run: run.first)
            runs = [run for run in runs if not run.reason]
            if runs:
                attach(silent, source, out)
    if not runs:
        out = os.path.join(out_dir, "repaired" + (os.path.splitext(path)[1].lower() or ".mp4"))
        shutil.copyfile(path, out)

    def entry(run):
        item = {"first_frame": run.first, "last_frame": run.last, "start_seconds": round(times[run.first], 4),
                "end_seconds": round(times[run.last], 4), "kind": run.kind}
        return {**item, "reason": run.reason} if run.reason else {**item, "neighbours_match": run.match}

    redone = sum(run.length for run in runs)
    report = os.path.join(out_dir, "report.json")
    with open(report, "w", encoding="utf-8") as file:
        json.dump({"frames": len(times), "redrawn_frames": redone, "repaired": [entry(run) for run in runs],
                   "left_alone": [entry(run) for run in leave]}, file, indent=1)
    kind = os.path.splitext(out)[1][1:]
    return {"video": {"path": out, "format": kind, "props": {"redrawn_frames": redone, "left_alone": len(leave)}},
            "report": {"path": report, "format": "json", "props": {}}}
