"""Make a video of a moving background that can be repeated without a visible seam."""
import os
import subprocess
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import imageio_ffmpeg
import numpy as np

import paint
from scenes import SCENES
from stop import Stop

GRAINS = 4


class Film:
    def __init__(self, palette, settings):
        self.size = tuple(int(settings.get(name, own)) // 2 * 2 for name, own in (("width", 1920), ("height", 1080)))
        self.fps = int(settings.get("fps", 30))
        self.count = max(2, round(float(settings.get("seconds", 10)) * self.fps))
        colours = paint.read(palette)
        self.scene = SCENES[settings.get("style", "flow")](colours, self.size, settings)
        self.dim = 1 - float(settings.get("dim", 0))
        # A little noise hides the steps between colours that are almost the same. Eight bits are too few for a soft blend.
        dice, wide, high = np.random.default_rng(11), *self.size
        strength = 0.5 + 6 * float(settings.get("grain", 0.1))
        self.grains = [(dice.triangular(-1, 0, 1, (high, wide, 1)) * strength + 0.5).astype(np.float32) for _ in range(GRAINS)]

    def frame(self, number):
        image = self.scene.picture((number % self.count) / self.count).astype(np.float32, copy=False)
        image *= np.float32(255 * self.dim)
        image += self.grains[number % self.count % GRAINS]
        return np.clip(image, 0, 255, out=image).astype(np.uint8)


    def frames(self):
        """All pictures in order. A few are drawn at the same time."""
        workers = max(1, min(4, (os.cpu_count() or 2) - 1))
        with ThreadPoolExecutor(workers) as pool:
            waiting = deque()
            try:
                for number in range(self.count):
                    waiting.append(pool.submit(self.frame, number))
                    if len(waiting) > workers:
                        yield waiting.popleft().result().tobytes()
                while waiting:
                    yield waiting.popleft().result().tobytes()
            finally:
                for task in waiting:
                    task.cancel()


def make(palette, settings, out_dir):
    film = Film(palette, settings)
    out, log = os.path.join(out_dir, "background.mp4"), os.path.join(out_dir, "ffmpeg.log")
    command = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % film.size, "-r", str(film.fps), "-i", "-",
               "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,setsar=1", "-c:v", "libx264", "-preset", "fast", "-crf", "17",
               "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv", "-movflags", "+faststart", out]
    with open(log, "wb") as errors:
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=errors)
        try:
            for picture in film.frames():
                process.stdin.write(picture)
            process.stdin.close()
        except OSError:
            pass                                    # ffmpeg stopped, and its log says why
        except BaseException:
            process.kill()
            raise
        finally:
            process.wait()
    with open(log, encoding="utf-8", errors="replace") as f:
        said = f.read().strip()
    os.remove(log)
    if process.returncode or not os.path.isfile(out):
        raise Stop("video.not-written", f"the video could not be written: {said[-300:]}", "check that there is room on the disk")
    props = {"format": "mp4", "width": film.size[0], "height": film.size[1], "fps": film.fps, "duration_s": round(film.count / film.fps, 3), "frames": film.count, "loops": True}
    return {"video": {"path": out, "format": "mp4", "props": props}}
