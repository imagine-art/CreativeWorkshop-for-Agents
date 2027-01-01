"""Read a recording as a stream of overlapping pieces, and make sure that all of it could be read."""
import os
import re
import subprocess
import tempfile

import imageio_ffmpeg
import numpy as np

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
RATE = 16000
PIECE, STEP = 4 * RATE, 2 * RATE        # four seconds of sound, moving two seconds each time
SHORTEST = 0.5                          # seconds
LONGEST = 4                             # hours


class Refusal(Exception):
    def __init__(self, code, message, fix):
        super().__init__(message)
        self.code, self.fix = code, fix


def cut_off(message="this recording is damaged, or was cut off before its end"):
    return Refusal("audio.incomplete", message, "download, copy or export it again")


def too_long():
    return Refusal("audio.too-long", f"this recording is longer than {LONGEST} hours",
                   f"split it into parts of up to {LONGEST} hours with audio.edit.split")


def _check_end(path):
    """FFmpeg takes the end of a cut WAV or Ogg file for the end of the recording."""
    with open(path, "rb") as file:
        size, start = os.fstat(file.fileno()).st_size, file.read(12)
        if start[:4] == b"RIFF" and start[8:] == b"WAVE":
            while len(head := file.read(8)) == 8:
                length = int.from_bytes(head[4:], "little")
                if head[:4] == b"data":
                    # A program that writes while it records leaves about the largest number here.
                    if length < 0x7FFF0000 and file.tell() + length > size + 128:
                        raise cut_off()
                    return
                file.seek(length + length % 2, os.SEEK_CUR)
        elif start[:4] == b"OggS":
            at, unfinished = 0, set()
            while at < size:                # from page to page; each stream needs one that says it is the last
                file.seek(at)
                head = file.read(27)
                if len(head) < 27 or head[:4] != b"OggS":
                    raise cut_off()
                at += 27 + head[26] + sum(file.read(head[26]))
                (unfinished.discard if head[5] & 4 else unfinished.add)(head[14:18])
            if at > size or unfinished:
                raise cut_off()


def _mono(piece):
    """Mix the channels. Left and right can be opposites that cancel each other out; then the louder one counts."""
    if piece.shape[1] == 1:
        return piece[:, 0]
    mix, energy = piece.sum(1) * np.float32(0.5 ** 0.5), np.square(piece).sum(0)      # as loud as FFmpeg mixes them
    return piece[:, energy.argmax()] if np.square(mix).sum() < 0.01 * energy.max() else mix


class Recording:
    def __init__(self, path):
        self.path, self.seconds = path, 0
        about = subprocess.run([FFMPEG, "-hide_banner", "-nostdin", "-i", path], capture_output=True, text=True,
                               encoding="utf-8", errors="replace").stderr
        sound = re.search(r"^\s*Stream #0:\d+.*?: Audio: (.*)", about, re.MULTILINE)
        if not sound:
            if re.search(r"^\s*Stream #0:\d+", about, re.MULTILINE):
                raise Refusal("audio.no-sound", "this file has no sound in it", "choose a file with sound")
            raise Refusal("audio.unreadable", "this is not a sound file, or it is damaged", "choose another file or export it again")
        _check_end(path)
        self.channels = 1 if re.search(r" Hz, (mono|1 channels)", sound[1]) else 2      # a mono sound stays exactly as it is
        length = re.search(r"Duration: (\d+):(\d+):([\d.]+)", about)
        self.promised = (int(length[1]) * 3600 + int(length[2]) * 60 + float(length[3])
                         if length and "Estimating duration" not in about else 0)
        self.film = bool(re.search(r"Stream #0:\d+.*?: Video: (?!.*attached pic)", about))
        if self.promised > LONGEST * 3600 + 1:
            raise too_long()

    def pieces(self):
        """The start in seconds and the samples of each piece. The last one ends where the recording ends."""
        # Fill a late start and gaps with silence, so that times count from the start of the file.
        args = [FFMPEG, "-v", "error", "-nostdin", "-xerror", "-i", self.path, "-map", "0:a:0",
                "-af", "aresample=async=1:first_pts=0", "-ac", str(self.channels), "-ar", str(RATE), "-f", "f32le", "-"]
        frame = 4 * self.channels
        with tempfile.TemporaryFile() as log, subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                                               stderr=log) as process:
            try:
                piece, total, wanted = np.empty((0, self.channels), np.float32), 0, PIECE
                while raw := process.stdout.read(wanted * frame):
                    new = np.frombuffer(raw[:len(raw) // frame * frame], "<f4").reshape(-1, self.channels)
                    if not np.isfinite(new).all():
                        raise cut_off()
                    total += len(new)
                    if total > LONGEST * 3600 * RATE + RATE:
                        raise too_long()
                    piece, wanted = np.concatenate([piece, new])[-PIECE:], STEP
                    if total >= SHORTEST * RATE:
                        yield (total - len(piece)) / RATE, _mono(piece)
                failed = process.wait()
                log.seek(0)
                if failed or b"ended prematurely" in log.read():        # a cut MKV or WebM still ends with success
                    raise cut_off()
            finally:
                if process.poll() is None:              # stopped early
                    process.kill()
        self.seconds = total / RATE
        # In a film the promised length is that of the picture, and the sound can be shorter.
        if not self.film and self.seconds < self.promised - 0.25:
            raise cut_off(f"this recording should last {self.promised:.1f} seconds, but only {self.seconds:.1f} can be read")
        if self.seconds < SHORTEST:
            raise Refusal("audio.too-short", f"this recording lasts {self.seconds:.2f} seconds, which is too short to judge",
                          f"use at least {SHORTEST} seconds; 4 seconds or more works best")
