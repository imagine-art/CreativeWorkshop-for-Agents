"""Make a video of a terminal session."""
import os
import subprocess

import imageio_ffmpeg

import session as sessions
from look import Look
from picture import Picture
from screen import Terminal
from stop import Stop

BLINK = 0.53


class Film:
    def __init__(self, path, font, settings):
        self.session = session = sessions.read(path, settings)
        columns, rows = (int(settings.get(name, 0)) or own for name, own in (("columns", session.columns), ("rows", session.rows)))
        sizes = [what for _, kind, what in session.events if kind == "r"] if not (settings.get("columns") or settings.get("rows")) else []
        self.follow = bool(sizes)
        self.terminal = Terminal(columns, rows)
        self.picture = Picture(max([columns] + [c for c, _ in sizes]), max([rows] + [r for _, r in sizes]), Look(settings.get("theme", "auto"), settings.get("backdrop", "auto"), session.look), settings, font)
        self.fps = int(settings.get("fps", 30))
        self.seconds = session.events[-1][0] + float(settings.get("hold", 3))
        self.count = max(1, round(self.seconds * self.fps))

    def frames(self):
        """Each picture, and whether it differs from the one before."""
        screen, events, at, last = self.terminal.screen, self.session.events, 0, 0.0
        screen.dirty.update(range(self.picture.rows))
        shown = None
        for number in range(self.count):
            now = number / self.fps
            while at < len(events) and (events[at][0] <= now + 1e-9 or number == self.count - 1):
                _, kind, what = events[at]
                if kind == "o":
                    self.terminal.write(what)
                elif self.follow:
                    self.terminal.resize(*what)
                    screen.dirty.update(range(self.picture.rows))
                last, at = now, at + 1
            blink = int((now - last) / BLINK) % 2 == 0
            cursor = (screen.cursor.y, min(screen.cursor.x, screen.columns - 1)) if blink and not screen.cursor.hidden else None
            rows = set(screen.dirty)
            if cursor != shown:
                rows |= {place[0] for place in (cursor, shown) if place}
            screen.dirty.clear()
            for y in sorted(rows):
                if y < self.picture.rows:
                    self.picture.row(screen, y, cursor[1] if cursor and cursor[0] == y else None)
            shown = cursor
            yield self.picture.image, bool(rows) or number == 0


def make(path, font, settings, out_dir):
    film = Film(path, font, settings)
    out, log = os.path.join(out_dir, "terminal.mp4"), os.path.join(out_dir, "ffmpeg.log")
    command = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % film.picture.size, "-r", str(film.fps), "-i", "-",
               "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,setsar=1", "-c:v", "libx264", "-preset", "fast", "-crf", "16", "-tune", "animation",
               "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv", "-movflags", "+faststart", out]
    with open(log, "wb") as errors:
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=errors)
        try:
            for image, new in film.frames():
                if new:
                    picture = image.tobytes()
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
    screen = film.terminal.screen
    props = {"format": "mp4", "width": film.picture.size[0], "height": film.picture.size[1], "fps": film.fps, "duration_s": round(film.count / film.fps, 3),
             "columns": screen.columns, "rows": screen.lines}
    if film.session.skipped >= 0.05:
        props["waiting_left_out_s"] = round(film.session.skipped, 1)
    if film.picture.letters.missing:
        props["missing_letters"] = "".join(film.picture.letters.missing)[:200]
    return {"video": {"path": out, "format": "mp4", "props": props}}
