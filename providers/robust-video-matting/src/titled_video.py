"""Preserve frame timestamps through matting, then attach the original sound."""
import json
import os
import subprocess
import tempfile
from collections import deque
from contextlib import closing
from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np

import matting
import title
from behind import Camera, Shot, composite, preview

DEFAULTS = dict(text="TITLE", size=14, color="#FFFFFF", position="center",
                start=0, end=0, enter="none", edge_softness=1, follow_camera=True)


MATRICES = {1: "bt709", 4: "fcc", 5: "bt470bg", 6: "smpte170m", 7: "smpte240m", 9: "bt2020", 10: "bt2020"}
BRIGHT = {16: "PQ", 18: "HLG"}         # HDR brightness curves


class Repaint:
    """Convert pictures with rounding and full colour detail, so that untouched areas keep their colour."""
    def __init__(self, width, height, before, after, options):
        self.graph = av.filter.Graph()
        source = self.graph.add_buffer(width=width, height=height, format=before, time_base=Fraction(1, 1000))
        scale = self.graph.add("scale", f"{options}:flags=bicubic+accurate_rnd+full_chroma_int+full_chroma_inp")
        steps = [source, scale]
        if "out_range=pc" in options:       # going straight to 8 bits rounds full-range colours down
            steps += [self.graph.add("format", after + "10le"),
                      self.graph.add("scale", "in_range=pc:out_range=pc:flags=bicubic+accurate_rnd+full_chroma_int+full_chroma_inp")]
        steps += [self.graph.add("format", after), self.graph.add("buffersink")]
        for one, two in zip(steps, steps[1:]):
            one.link_to(two)
        self.graph.configure()

    def __call__(self, frame):
        self.graph.push(frame)
        return self.graph.pull()


class TimedClip(matting.Clip):
    """Use Clip's display geometry, but feed people() each original presentation time."""
    def __init__(self, path, source):
        super().__init__(path)
        self.source = source
        self.stream = source.streams.video[0]
        self.queue = deque()
        self.duration = 0.
        self.rotation = 0
        self.origin = None
        self.rate = self.stream.average_rate or Fraction(self.rate)
        context = self.stream.codec_context
        if int(context.color_trc) in BRIGHT:
            raise ValueError(f"This is an HDR video ({BRIGHT[int(context.color_trc)]}). Convert it to SDR first.")
        self.matrix = MATRICES.get(int(context.colorspace), "smpte170m")
        self.range = "pc" if int(context.color_range) == 2 or context.pix_fmt.startswith("yuvj") else "tv"
        self.lead = 0.         # seconds of sound before the first picture
        self.read = None
        self.stream.codec_context.options = {"err_detect": "explode"}
        if self.stream.duration and self.stream.duration * self.stream.time_base > matting.LONGEST:
            raise ValueError("Video exceeds five minutes. Trim it first.")

    def __iter__(self):
        count = 0
        for frame in self.source.decode(self.stream):
            if frame.is_corrupt or frame.pts is None:
                raise matting.DecodeError("Damaged video frame")
            if self.origin is None:
                self.origin = frame.pts
                self.rotation = frame.rotation
                self.lead = float(frame.pts * frame.time_base) - (self.source.start_time or 0) / av.time_base
                self.read = Repaint(frame.width, frame.height, frame.format.name, "rgb24",
                                    f"in_color_matrix={self.matrix}:in_range={self.range}")
            pts = frame.pts - self.origin
            duration = frame.duration or round(1 / self.rate / frame.time_base)
            self.duration = float((pts + duration) * frame.time_base)
            if self.duration > matting.LONGEST + .001:
                raise ValueError("Video exceeds five minutes. Trim it first.")
            rgb = np.rot90(self.read(frame).to_ndarray(), self.rotation // 90)
            if rgb.shape[1::-1] != self.size:
                rgb = cv2.resize(rgb, self.size)
            self.queue.append((rgb, pts, duration))
            count += 1
            yield rgb
        if not count:
            raise matting.DecodeError("Incomplete video")


def checked_frames(clip, masks, start, end):
    """Wait for the next preview to tell a one-frame flash from a new shot."""
    shot = Shot()
    pending = None
    for foreground, alpha in masks:
        rgb, pts, duration = clip.queue.popleft()
        time = float(pts * clip.stream.time_base)
        active = start <= time and (not end or time < end)
        if active:
            shot.check(preview(rgb), time)
        else:
            shot.finish()
        if pending:
            yield (*pending, shot.flash)
        pending = rgb, pts, duration, time, active, foreground, alpha
    shot.finish()
    if pending:
        yield (*pending, False)


def encode(clip, target, settings, ink, color):
    camera = Camera()
    hidden, most = [], 0
    start, end = settings["start"], settings["end"]
    src = clip.stream
    with av.open(str(target), "w") as output, closing(matting.people(clip)) as masks:
        # With its macroblock tree on, x264 now and then stores the same pictures differently.
        video = output.add_stream("libx264", rate=clip.rate, options={"crf": "17", "preset": "fast", "bf": "0",
                                                                      "x264-params": "mbtree=0"})
        video.width, video.height = src.width, src.height
        video.pix_fmt = "yuv420p" if not (src.width % 2 or src.height % 2) else "yuv444p"
        video.time_base = video.codec_context.time_base = src.time_base
        video.codec_context.sample_aspect_ratio = src.sample_aspect_ratio or Fraction(1)
        for tag in ("color_range", "colorspace", "color_primaries", "color_trc"):
            setattr(video.codec_context, tag, getattr(src.codec_context, tag))
        write = Repaint(src.width, src.height, "rgb24", video.pix_fmt,
                        f"out_color_matrix={clip.matrix}:out_range={clip.range}")
        durations = {}

        def mux(frame):
            for packet in video.encode(frame):
                packet.duration = durations.pop(packet.pts)
                output.mux(packet)

        for rgb, pts, duration, time, active, foreground, alpha, flash in checked_frames(clip, masks, start, end):
            if active:
                most = max(most, float((alpha > .5).mean()))
                pose = np.eye(3)[:2]
                if settings["follow_camera"]:
                    pose = camera.follow(rgb, alpha, time, flash).copy()
                progress = min(1., (time - start + duration * float(src.time_base)) / .4)
                if settings["enter"] == "rise":
                    pose[1, 2] += clip.size[1] * .1 * (1 - progress) ** 2
                coverage = cv2.warpAffine(ink, pose, clip.size)
                if settings["enter"] == "fade":
                    coverage *= progress
                hidden.append(float((coverage * alpha[:, :, 0]).sum() / max(coverage.sum(), 1e-8)))
                rgb = composite(rgb, foreground, alpha, color, coverage, settings["edge_softness"])
            raw = np.rot90(rgb, -clip.rotation // 90)
            if raw.shape[1::-1] != (src.width, src.height):
                raw = cv2.resize(raw, (src.width, src.height))
            frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(raw), format="rgb24")
            frame = write(frame)
            frame.pts, frame.time_base = pts, src.time_base
            durations[pts] = duration
            mux(frame)
        mux(None)
    if not hidden:
        raise ValueError("No frames in title interval. Start earlier and end after start.")
    if most < matting.FEWEST:
        raise ValueError("No person found during the title. Choose a shot or time with a visible person.")
    warnings = []
    if camera.low_detail:
        warnings.append("Little background detail. Treated the unchanged background as still.")
    if max(hidden) < .001:
        warnings.append("The person never overlaps the title.")
    if np.mean(hidden) > .9:
        warnings.append("The person hides nearly all the title.")
    mode = "followed" if camera.moving else "still"
    return dict(start=start, end=min(end or clip.duration, clip.duration),
                camera=mode if settings["follow_camera"] else "fixed to screen",
                max_tracking_error_px=camera.error, min_inlier_share=camera.share,
                average_hidden=float(np.mean(hidden)), max_hidden=max(hidden), warnings=warnings)


def run(path, settings, out_dir, font=None):
    settings = {**DEFAULTS, **settings}
    if settings["start"] < 0 or (settings["end"] and settings["end"] <= settings["start"]):
        raise ValueError("Invalid times. Start at zero or later and end after start.")
    color = matting.plain(settings["color"])
    output = Path(out_dir)
    with tempfile.TemporaryDirectory(dir=out_dir) as folder, av.open(path) as source:
        tmp = Path(folder).resolve()
        clip = TimedClip(path, source)
        ink, names = title.render(settings["text"], font, settings["size"], settings["position"], clip.size)
        report = encode(clip, tmp / "silent.mp4", settings, ink, color)
        report["fonts"] = names
        sound = ["-c:a", "copy"] if source.streams.audio and source.streams.audio[0].name == "aac" else ["-c:a", "aac"]
        args = [matting.ffmpeg(), "-v", "error", "-xerror", "-display_rotation", str(clip.rotation),
                "-itsoffset", f"{clip.lead:.6f}", "-i", str(tmp / "silent.mp4"), "-i", path, "-map", "0:v", "-map", "1:a:0?", "-c:v", "copy",
                *sound, "-fflags", "+bitexact", "-movflags", "+faststart", str(tmp / "video.mp4")]
        finished = subprocess.run(args, capture_output=True)
        if finished.returncode or b"ended prematurely" in finished.stderr:
            raise matting.DecodeError("Could not read the sound or finish the video")
        (tmp / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        for file in ("video.mp4", "report.json"):
            os.replace(tmp / file, output / file)
    props = dict(width=clip.size[0], height=clip.size[1], duration=clip.duration,
                 fps=float(clip.rate), has_audio=clip.has_audio)
    return {"video": dict(path=str(output / "video.mp4"), format="mp4", props=props),
            "report": dict(path=str(output / "report.json"), format="json", props={})}
