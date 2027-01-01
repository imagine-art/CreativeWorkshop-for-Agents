"""Read a recording as a stream, and make sure that all of it could be read."""
import os
import re
import subprocess
import tempfile

import imageio_ffmpeg
import numpy as np

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
LONGEST = 60            # minutes


class Refusal(Exception):
    def __init__(self, code, message, fix):
        super().__init__(message)
        self.code, self.fix = code, fix


def _ends_too_early(path):
    """FFmpeg takes the end of a cut WAV or Ogg file for the end of the recording."""
    with open(path, "rb") as file:
        size, start = os.fstat(file.fileno()).st_size, file.read(12)
        if start[:4] == b"RIFF" and start[8:] == b"WAVE":
            while len(head := file.read(8)) == 8:
                length = int.from_bytes(head[4:], "little")
                if head[:4] == b"data":     # a program that writes while it records leaves about the largest number here
                    return length < 0x7FFF0000 and file.tell() + length > size + 128
                file.seek(length + length % 2, os.SEEK_CUR)
        elif start[:4] == b"OggS":
            at, unfinished = 0, set()
            while at < size:                # from page to page; each stream needs one that says it is the last
                file.seek(at)
                head = file.read(27)
                if len(head) < 27 or head[:4] != b"OggS":
                    return True
                at += 27 + head[26] + sum(file.read(head[26]))
                (unfinished.discard if head[5] & 4 else unfinished.add)(head[14:18])
            return at > size or bool(unfinished)
    return False


class Recording:
    """One sound file. Mono stays mono, and anything with more than two channels is mixed to stereo."""

    def __init__(self, path, name):
        self.path, self.name = path, name
        about = subprocess.run([FFMPEG, "-hide_banner", "-nostdin", "-i", path], capture_output=True, text=True,
                               encoding="utf-8", errors="replace").stderr
        sound = re.search(r"^\s*Stream #0:\d+.*?: Audio: (.*)", about, re.MULTILINE)
        if not sound:
            if re.search(r"^\s*Stream #0:\d+", about, re.MULTILINE):
                raise Refusal("audio.no-sound", f"{name} has no sound in it", "choose a file with sound")
            raise Refusal("audio.unreadable", f"{name} is not a sound file, or it is damaged", "choose another file or export it again")
        if _ends_too_early(path):
            raise self.cut_off()
        self.channels = 1 if re.search(r" Hz, (mono|1 channels)", sound[1]) else 2
        self.surround = self.channels == 2 and not re.search(r" Hz, (stereo|2 channels|downmix)", sound[1])
        length = re.search(r"Duration: (\d+):(\d+):([\d.]+)", about)
        self.promised = (int(length[1]) * 3600 + int(length[2]) * 60 + float(length[3])
                         if length and "Estimating duration" not in about else 0)
        self.film = bool(re.search(r"Stream #0:\d+.*?: Video: (?!.*attached pic)", about))
        if self.promised > LONGEST * 60 + 1:
            raise self.too_long()

    def cut_off(self):
        return Refusal("audio.incomplete", f"{self.name} is damaged, or was cut off before its end", "download, copy or export it again")

    def too_long(self):
        return Refusal("audio.too-long", f"{self.name} is longer than {LONGEST} minutes",
                       "cut the same part out of both recordings with audio.edit.trim")


class Stream:
    """The samples of a recording from front to back, one column for each channel. Close it when done."""

    def __init__(self, recording, rate):
        self.recording, self.rate = recording, rate
        self.held, self.first, self.length = np.empty((0, recording.channels), np.float32), 0, None
        self.log = tempfile.TemporaryFile()
        # Fill a late start and gaps with silence, so that times count from the start of the file.
        self.process = subprocess.Popen(
            [FFMPEG, "-v", "error", "-nostdin", "-xerror", "-i", recording.path, "-map", "0:a:0",
             "-af", "aresample=async=1:first_pts=0", "-ac", str(recording.channels), "-ar", str(rate), "-f", "f32le", "-"],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=self.log)

    def part(self, start, stop):
        """These samples, with silence before the start and after the end. What lies before `start` is forgotten."""
        have = self.first + len(self.held)
        if stop > have and self.length is None:
            size = 4 * self.recording.channels
            raw = self.process.stdout.read((stop - have) * size)
            new = np.frombuffer(raw[:len(raw) // size * size], "<f4").reshape(-1, self.recording.channels)
            if not np.isfinite(new).all():
                raise self.recording.cut_off()
            self.held = np.concatenate([self.held, new])
            if len(new) < stop - have:
                self._finish(have + len(new))
            elif have + len(new) > (LONGEST * 60 + 1) * self.rate:
                raise self.recording.too_long()
        forget = min(max(0, start - self.first), len(self.held))
        self.held, self.first = self.held[forget:], self.first + forget
        result = np.zeros((stop - start, self.recording.channels), np.float32)
        known = self.held[max(0, start - self.first):max(0, stop - self.first)]
        at = max(0, self.first - start)
        result[at:at + len(known)] = known
        return result

    def _finish(self, length):
        self.length, recording = length, self.recording
        failed = self.process.wait()
        self.log.seek(0)
        # A cut MKV or WebM still ends with success. In a film the promised length is that of the picture.
        if (failed or b"ended prematurely" in self.log.read()
                or not recording.film and length / self.rate < recording.promised - 0.25):
            raise recording.cut_off()

    def close(self):
        if self.process.poll() is None:
            self.process.kill()
        self.process.stdout.close()
        self.process.wait()
        self.log.close()
