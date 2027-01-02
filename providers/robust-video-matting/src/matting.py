"""Cut people out of a video, frame by frame, with what the model remembers from the frames before."""
import os
import re
import subprocess
import sys
import tempfile
from contextlib import closing
from itertools import chain, islice

import numpy as np

LONGEST = 300          # seconds
FASTEST = 60           # frames per second
LOOK_SIDE = 512        # people are found at this size, their edges are refined at full size
FEWEST = 0.002         # share of a frame that must be a person in at least one frame
WARM_UP_BYTES = 128 * 1024 * 1024  # bound the reverse pass even at 4K and 60 fps
WARM_UP = 1.0          # seconds looked at backwards first, because the model is unsure until it has seen some frames
MODEL = "rvm_mobilenetv3_fp32.onnx"
UPRIGHT = "scale=ceil(iw*sar/2)*2:ceil(ih/2)*2:flags=bicubic,setsar=1"      # square pixels and even sides


class DecodeError(Exception):
    pass


class Nobody(Exception):
    pass


class MissingModel(Exception):
    pass


def ffmpeg():
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def about(path):
    return subprocess.run([ffmpeg(), "-hide_banner", "-i", path], capture_output=True, text=True,
                          encoding="utf-8", errors="replace").stderr


def _check_mp4_length(path):
    """An MP4 cut exactly between two pictures otherwise looks like a shorter video."""
    with open(path, "rb") as stream:
        size, offset = os.fstat(stream.fileno()).st_size, 0
        while offset + 8 <= size:
            stream.seek(offset)
            head = stream.read(16)
            length = int.from_bytes(head[:4], "big")
            if length == 1:
                length = int.from_bytes(head[8:16], "big")
            if length < 8:                       # zero means that it reaches to the end
                return
            offset += length
            if head[4:8] == b"mdat" and offset > size:
                raise DecodeError("the video is damaged or incomplete")


class Clip:
    """Upright RGB frames with square pixels at a steady rate."""

    def __init__(self, path):
        self.path = path
        first = subprocess.run([ffmpeg(), "-v", "error", "-i", path, "-map", "0:v:0", "-frames:v", "1", "-vf", UPRIGHT,
                                "-pix_fmt", "yuv420p", "-f", "yuv4mpegpipe", "-"], capture_output=True).stdout
        head = re.match(rb"YUV4MPEG2 W(\d+) H(\d+) F(\d+):(\d+)", first)
        if not head:
            raise DecodeError("no picture could be read from this file")
        width, height, frames, seconds = (int(n) for n in head.groups())
        self.size = width, height
        self.rate = f"{frames}/{seconds}" if 0 < frames <= FASTEST * seconds else str(FASTEST)
        self.fps = min(FASTEST, frames / seconds) if frames and seconds else FASTEST
        info = about(path)
        self.has_audio = "Audio:" in info
        if "Input #0, mov," in info:
            _check_mp4_length(path)

    def __iter__(self):
        width, height = self.size
        args = [ffmpeg(), "-v", "error", "-xerror", "-abort_on", "empty_output", "-i", self.path, "-map", "0:v:0",
                # The option -r stays on one picture to the end once a picture has stood still for long.
                "-vf", f"fps={self.rate}:start_time=0,{UPRIGHT}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
        with tempfile.TemporaryFile() as log, subprocess.Popen(args, stdout=subprocess.PIPE, stderr=log) as process:
            try:
                while raw := process.stdout.read(width * height * 3):
                    if len(raw) != width * height * 3:
                        raise DecodeError("the video ended in the middle of a frame")
                    yield np.frombuffer(raw, np.uint8).reshape(height, width, 3)
                failed = process.wait()
                log.seek(0)
                if failed or b"ended prematurely" in log.read():     # a cut MKV or WebM still ends with success
                    raise DecodeError("the video is damaged or incomplete")
            finally:
                if process.poll() is None:      # the consumer stopped early
                    process.kill()


def people(clip):
    """(colours, how much of a person) for every frame, both from 0 to 1. The colours are free of the background."""
    import onnxruntime
    model = os.path.join(os.environ.get("CW_FILES_DIR") or os.path.join(sys.prefix, "files"), MODEL)
    if not os.path.isfile(model):
        raise MissingModel("the model is not downloaded yet")
    options = onnxruntime.SessionOptions()
    options.log_severity_level = 3
    options.intra_op_num_threads = min(4, os.cpu_count() or 1)
    options.inter_op_num_threads = 1
    session = onnxruntime.InferenceSession(model, options, providers=["CPUExecutionProvider"])
    ratio = np.float32([min(1.0, LOOK_SIDE / max(clip.size))])
    memory = [np.zeros((1, 1, 1, 1), np.float32)] * 4

    def look(picture):
        nonlocal memory
        source = picture.astype(np.float32).transpose(2, 0, 1)[None] / 255
        colours, there, *memory = session.run(None, {
            "src": source, "downsample_ratio": ratio, **{f"r{i}i": m for i, m in enumerate(memory, 1)}})
        return colours[0].transpose(1, 2, 0), there[0].transpose(1, 2, 0)

    with closing(iter(clip)) as pictures:
        width, height = clip.size
        limit = WARM_UP_BYTES // (width * height * 3)
        start = list(islice(pictures, min(limit, round(WARM_UP * clip.fps))))
        for picture in reversed(start[1:]):
            look(picture)
        for picture in chain(start, pictures):
            yield look(picture)


def plain(text):
    code = text.strip().lstrip("#")
    if re.fullmatch(r"[0-9a-fA-F]{3}", code):
        code = "".join(c * 2 for c in code)
    if not re.fullmatch(r"[0-9a-fA-F]{6}", code):
        raise ValueError(f"{text!r} is not a hex colour")
    return np.float32([int(code[i:i + 2], 16) for i in (0, 2, 4)]) / 255


def backdrop(path, size):
    """The picture, scaled and cropped to fill the frame. Its transparent parts become black."""
    width, height = size
    # FFmpeg would take the first frame of an animation, or of a video, and drop the rest without a word
    counted = subprocess.run([ffmpeg(), "-v", "error", "-i", path, "-map", "0:v:0", "-frames:v", "2", "-f", "null", "-",
                              "-progress", "pipe:1"], capture_output=True, text=True).stdout
    if re.findall(r"^frame=(\d+)$", counted, re.MULTILINE)[-1:] == ["2"]:
        raise ValueError("the background picture has several frames: choose one still picture, "
                         "for example one frame saved from the animation")
    fill = f"scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height}"
    graph = f"[0:v]{fill},format=rgba[p];color=black:s={width}x{height},format=rgba[b];[b][p]overlay=format=rgb:shortest=1"
    raw = subprocess.run([ffmpeg(), "-v", "error", "-i", path, "-filter_complex", graph, "-frames:v", "1",
                          "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True).stdout
    if len(raw) != width * height * 3:
        raise ValueError("the background picture could not be read")
    return np.frombuffer(raw, np.uint8).reshape(height, width, 3).astype(np.float32) / 255


def to_bytes(values):
    return np.clip(values * 255 + 0.5, 0, 255).astype(np.uint8)


def cut_out(path, settings, out_dir, picture=None):
    clip = Clip(path)
    behind = backdrop(picture, clip.size) if picture else plain(settings["color"]) if settings["color"].strip() else None
    kind = "mp4" if behind is not None else settings["transparent"]
    seen = {"frames": 0, "most": 0.0}

    def finished():
        with closing(people(clip)) as frames:
            for colours, there in frames:
                seen["frames"] += 1
                if seen["frames"] > LONGEST * clip.fps + 1:
                    raise ValueError(f"this video is longer than {LONGEST // 60} minutes; trim it first")
                seen["most"] = max(seen["most"], float((there > 0.5).mean()))
                if behind is not None:
                    yield to_bytes(colours * there + behind * (1 - there))
                else:              # nothing of the old background stays in the file, not even where it cannot be seen
                    yield np.dstack([to_bytes(colours * (there > 0)), to_bytes(there)])

    sound = {"webm": ["-c:a", "libopus", "-b:a", "128k"]}.get(kind, ["-c:a", "aac", "-b:a", "192k"])
    matrix = "scale=out_color_matrix=bt709:out_range=tv:flags=bicubic+accurate_rnd+full_chroma_int"
    video = {
        "mp4": ["-vf", matrix, "-c:v", "libx264", "-preset", "fast", "-crf", "17", "-pix_fmt", "yuv420p"],
        "webm": ["-vf", matrix, "-c:v", "libvpx-vp9", "-crf", "20", "-b:v", "0", "-cpu-used", "4", "-row-mt", "0",
                 "-auto-alt-ref", "0", "-pix_fmt", "yuva420p"],
        "mov": ["-vf", matrix, "-c:v", "prores_ks", "-profile:v", "4444", "-pix_fmt", "yuva444p10le", "-vendor", "apl0"],
    }[kind]
    with tempfile.TemporaryDirectory(dir=out_dir) as tmp:
        made = os.path.join(tmp, f"video.{kind}")
        with open(os.path.join(tmp, "log"), "w+b") as log:
            args = [ffmpeg(), "-y", "-v", "error", "-xerror", "-f", "rawvideo",
                    "-pix_fmt", "rgba" if behind is None else "rgb24", "-s", "%dx%d" % clip.size, "-r", clip.rate, "-i", "-",
                    "-i", path, "-map", "0:v:0", "-map", "1:a:0?", *video,
                    "-fflags", "+bitexact", "-flags:v", "+bitexact", "-flags:a", "+bitexact",
                    "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", *sound,
                    *([] if kind == "webm" else ["-movflags", "+faststart"]), made]
            try:
                # Close the input pipe before waiting, even if a frame fails.
                with subprocess.Popen(args, stdin=subprocess.PIPE, stderr=log) as writer, closing(finished()) as pictures:
                    for frame in pictures:
                        writer.stdin.write(frame.tobytes())
            except BrokenPipeError as exc:
                raise RuntimeError("the video encoder stopped before the last frame") from exc
            if writer.returncode:
                log.seek(0)
                raise RuntimeError(log.read().decode("utf-8", "replace")[-300:])
        if seen["most"] < FEWEST:
            raise Nobody("no person was found in this video")
        out = os.path.join(out_dir, f"video.{kind}")
        os.replace(made, out)
    return {"path": out, "format": kind, "props": {
        "width": clip.size[0], "height": clip.size[1], "duration": round(seen["frames"] / clip.fps, 3),
        "fps": round(clip.fps, 3), "has_audio": clip.has_audio, "transparent": behind is None}}
