"""Read and write the video for a focus pull: upright frames, square pixels, a steady rate, and the first sound."""
import os
import re
import subprocess
import tempfile
from contextlib import closing

import numpy as np

FASTEST = 60           # frames per second
UPRIGHT = "scale=ceil(iw*sar/2)*2:ceil(ih/2)*2:flags=bicubic,setsar=1"      # square pixels and even sides


class DecodeError(Exception):
    pass


def ffmpeg():
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def about(path):
    return subprocess.run([ffmpeg(), "-nostdin", "-hide_banner", "-i", path], capture_output=True, text=True,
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
    def __init__(self, path):
        self.path = path
        first = subprocess.run([ffmpeg(), "-nostdin", "-v", "error", "-i", path, "-map", "0:v:0", "-frames:v", "1", "-vf", UPRIGHT,
                                "-pix_fmt", "yuv420p", "-f", "yuv4mpegpipe", "-"], capture_output=True).stdout
        head = re.match(rb"YUV4MPEG2 W(\d+) H(\d+) F(\d+):(\d+)", first)
        if not head:
            raise DecodeError("no picture could be read from this file")
        width, height, frames, seconds = (int(n) for n in head.groups())
        self.size = width, height
        self.rate = f"{frames}/{seconds}" if 0 < frames <= FASTEST * seconds else str(FASTEST)
        self.fps = min(FASTEST, frames / seconds) if frames and seconds else FASTEST
        info = about(path)
        picture = next((line for line in info.splitlines() if "Video:" in line), "")
        if "smpte2084" in picture or "arib-std-b67" in picture:
            raise ValueError("this is an HDR video, and its colors would come out wrong; save it as ordinary SDR first")
        self.has_audio = "Audio:" in info
        length = re.search(r"Duration: (\d+):(\d+):([\d.]+)", info)
        self.stated = sum(float(n) * unit for n, unit in zip(length.groups(), (3600, 60, 1))) if length else None
        if "Input #0, mov," in info:
            _check_mp4_length(path)

    def __iter__(self):
        width, height = self.size
        args = [ffmpeg(), "-nostdin", "-v", "error", "-xerror", "-abort_on", "empty_output", "-i", self.path, "-map", "0:v:0",
                "-r", self.rate, "-vf", UPRIGHT, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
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


def write(pictures, size, rate, out, sound=None):
    """Write RGB pictures as an MP4, with the first sound of the file `sound`."""
    with tempfile.TemporaryDirectory(dir=os.path.dirname(out)) as work, tempfile.TemporaryFile() as log:
        made = os.path.join(work, "made.mp4")
        extra = ["-i", sound, "-map", "0:v:0", "-map", "1:a:0?", "-c:a", "aac", "-b:a", "192k"] if sound else []
        args = [ffmpeg(), "-y", "-v", "error", "-xerror", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % size,
                "-r", rate, "-i", "-", *extra, "-vf",
                "scale=out_color_matrix=bt709:out_range=tv:flags=bicubic+accurate_rnd+full_chroma_int",
                "-c:v", "libx264", "-preset", "fast", "-crf", "17", "-pix_fmt", "yuv420p", "-colorspace", "bt709",
                "-color_primaries", "bt709", "-color_trc", "bt709", "-fflags", "+bitexact", "-flags:v", "+bitexact",
                "-flags:a", "+bitexact", "-movflags", "+faststart", made]
        try:
            # Close the input pipe before waiting, even if making a frame fails.
            with subprocess.Popen(args, stdin=subprocess.PIPE, stderr=log) as writer, closing(pictures) as frames:
                for picture in frames:
                    writer.stdin.write(picture.tobytes())
        except BrokenPipeError as exc:
            raise RuntimeError("the video encoder stopped before the last frame") from exc
        if writer.returncode:
            log.seek(0)
            raise RuntimeError(log.read().decode("utf-8", "replace")[-300:])
        os.replace(made, out)
