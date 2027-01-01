"""Find when a separate recording runs against a video, and lay it under the picture.

A clock in a camera and a clock in a recorder never agree exactly, so the place of the recording is a line:
recording time = start + speed * video time. Short pieces of the camera's sound are looked up in the whole
recording by how their loudness changes per frequency band, which survives distance, noise and automatic gain.
The pieces that agree on one line win, and the waveforms then place each of them to a fraction of a millisecond.
"""
import json
import os
import re
import subprocess
import tempfile

import imageio_ffmpeg
import librosa
import numpy as np
import soxr
from scipy import fft

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
RATE, WINDOW, HOP, BANDS = 16000, 512, 160, 24       # one row per 10 ms
SOUND = 48000                           # the finished track
PIECE, MOST_PIECES = 12, 60             # seconds, count
SHORTEST = 3                            # seconds of shared sound that can be recognised
MAX_DRIFT = 0.0015                      # quartz clocks stay under 0.0001; film and video speeds differ by 0.001
STEADY = 60                             # seconds over which pieces must spread before a drift can be told
SHARP = 7.5                             # how far a waveform match must stand out, in standard deviations of its surroundings
TOGETHER = 5.5                          # enough for the waveforms of all pieces together, next to a known place
HEARD, SURE, ALONE = 5.5, 9.0, 15.0     # the least for the loudness, for both matches together, and for a single piece
MOST_RIVAL, MOST_ALONE = 0.85, 0.6      # a second place that fits almost as well means that nobody can tell
NEAR = 0.08                             # seconds around the rough place where waveforms are compared
SPREAD = 0.012                          # seconds: people and microphones move, and sound takes 3 ms per metre
FADE = 0.25


class Stop(Exception):
    """The files are fine but cannot give what was asked; says why and what to do instead."""

    def __init__(self, code, message, fix):
        super().__init__(message)
        self.code, self.fix = code, fix


# ---------------------------------------------------------------- reading

def _streams(path):
    return subprocess.run([FFMPEG, "-hide_banner", "-nostdin", "-i", path], capture_output=True, text=True,
                          encoding="utf-8", errors="replace").stderr


def _decode(path):
    # A camera's sound may start after its picture, or skip; both are kept as silence so the times stay true.
    done = subprocess.run([FFMPEG, "-v", "error", "-nostdin", "-i", path, "-map", "0:a:0", "-af",
                           f"aresample=async=1:first_pts=0,aresample={RATE}:out_chlayout=mono:rematrix_maxval=1",
                           "-f", "f32le", "-"], capture_output=True)
    if done.returncode:
        raise RuntimeError("\n".join(done.stderr.decode("utf-8", "replace").strip().splitlines()[-4:]))
    sound = np.frombuffer(done.stdout, "<f4")
    if len(sound) < RATE * SHORTEST:
        raise Stop("audio.sync-too-short", f"there are less than {SHORTEST} seconds of sound in one of the files",
                   "use a longer take; matching needs a few seconds that both microphones heard")
    return sound


def _changes(sound):
    """How the loudness of each frequency band changes, one row per 10 ms, scaled so that every band counts the same."""
    count, block, rows = (len(sound) - WINDOW) // HOP + 1, 30000, []
    for first in range(0, count, block):
        last = min(first + block, count)
        part = np.asarray(sound[first * HOP:(last - 1) * HOP + WINDOW])
        rows.append(librosa.feature.melspectrogram(y=part, sr=RATE, n_fft=WINDOW, hop_length=HOP, n_mels=BANDS,
                                                   fmin=100, fmax=7000, center=False).T)
    power = np.concatenate(rows)
    loud = np.log(power + 0.1 * np.median(power, axis=0) + 1e-9)
    change = np.zeros_like(loud)
    change[1:-1] = loud[2:] - loud[:-2]
    return change / (change.std(axis=0) + 1e-6)


# ---------------------------------------------------------------- matching

class _Finder:
    """Looks up a piece of one sound in the whole of another."""

    def __init__(self, whole, rows):
        self.rows, self.count = rows, len(whole)
        self.size = fft.next_fast_len(self.count + rows, real=True)
        self.spectrum = fft.rfft(whole, self.size, axis=0, workers=-1)
        energy = np.concatenate([[0], np.cumsum((whole ** 2).sum(axis=1), dtype=float)])
        at = np.arange(-rows + 1, self.count)
        inside = energy[np.clip(at + rows, 0, self.count)] - energy[np.clip(at, 0, self.count)]
        self.scale = np.sqrt(np.maximum(inside, 0.25 * rows * BANDS))

    def places(self, piece, most=5):
        """The places that fit best as (row, how far it stands out)."""
        cross = fft.irfft((self.spectrum * np.conj(fft.rfft(piece, self.size, axis=0, workers=-1))).sum(axis=1), self.size)
        fit = np.concatenate([cross[len(cross) - self.rows + 1:], cross[:self.count]]) / self.scale
        fit = (fit - np.median(fit)) / (1.4826 * np.median(np.abs(fit - np.median(fit))) + 1e-9)
        found = []
        for _ in range(most):
            best = int(fit.argmax())
            found.append((best - self.rows + 1, float(fit[best])))
            fit[max(0, best - 5):best + 6] = -np.inf
        return found


def _line(times, places, spread):
    """The line most points lie on, as (start, speed, which points lie on it)."""
    times, places = np.asarray(times, float), np.asarray(places, float)
    speed = 1.0
    if np.ptp(times) >= STEADY:
        a, b = np.triu_indices(len(times), 1)
        apart = np.abs(times[a] - times[b]) >= STEADY / 2
        a, b = a[apart], b[apart]
        speed = float(np.median((places[a] - places[b]) / (times[a] - times[b])))
    start = float(np.median(places - speed * times))
    on = np.abs(places - start - speed * times) <= spread
    if on.sum() >= 3 and np.ptp(times[on]) >= STEADY:
        speed, start = (float(v) for v in np.polyfit(times[on], places[on], 1))
        on = np.abs(places - start - speed * times) <= spread
    elif on.any():
        start = float(np.mean(places[on] - speed * times[on]))
    return start, speed, on


def _match(piece, whole, start, speed):
    """Compare waveforms around a rough place: how well they fit from NEAR seconds early to NEAR seconds late."""
    margin = int(NEAR * RATE)
    at = start * RATE + speed * np.arange(-margin, len(piece) + margin)
    first, last = int(np.floor(at[0])), int(np.ceil(at[-1])) + 1
    part = np.zeros(last - first + 1, np.float32)
    lo, hi = max(0, first), min(len(whole), last + 1)
    part[lo - first:hi - first] = whole[lo:hi]
    other = np.interp(at - first, np.arange(len(part)), part)
    size = fft.next_fast_len(len(other) + len(piece), real=True)
    cross = fft.rfft(other, size) * np.conj(fft.rfft(piece, size))
    pitch = fft.rfftfreq(size, 1 / RATE)
    cross[(pitch < 100) | (pitch > 6000)] = 0
    fit = fft.irfft(cross / (np.abs(cross) + 1e-12), size)[:2 * margin + 1]     # every pitch counts the same
    return fit / (1.4826 * np.median(np.abs(fit)) + 1e-12)


def _peak(fit):
    """(seconds late, how far it stands out), between the samples."""
    best = int(fit.argmax())
    late, clear = float(best), float(fit[best])
    if 0 < best < len(fit) - 1:
        before, top, after = fit[best - 1:best + 2]
        late += 0.5 * (before - after) / (before - 2 * top + after)
    return (late - len(fit) // 2) / RATE, clear


def _refine(short, long, times, start, speed, clear):
    """Place each piece by its waveform. Returns the line and, per piece, (time, place, sureness, sharpness)."""
    checks = []
    for seconds in (3, PIECE):          # short pieces first: a drift that is not known yet blurs long ones
        checks, fits = [], []
        for n, t in enumerate(times):
            piece = np.asarray(short[int(t * RATE):int((t + seconds) * RATE)])
            at = start + speed * t
            if min(at + len(piece) / RATE, len(long) / RATE) - max(at, 0) < 2:
                continue                # this piece lies outside the other sound
            fits.append(_match(piece, long, at, speed))
            late, sharp = _peak(fits[-1])
            checks.append((t, at + late, float(np.hypot(sharp, clear[n])), sharp))
        good = [c for c in checks if c[3] >= SHARP]
        if good:
            start, speed, on = _line([c[0] for c in good], [c[1] for c in good], SPREAD)
            keep = {c[0] for c, fine in zip(good, on) if fine}
            checks = [c for c in checks if c[3] < SHARP or c[0] in keep]
        elif fits:                      # an echoing room: no piece is sharp alone, but together they can be
            late, sharp = _peak(np.sum(fits, axis=0) / np.sqrt(len(fits)))
            if sharp >= TOGETHER:
                start += late
    return start, speed, checks


def locate(short, long):
    """Where the shorter sound lies in the longer one: long time = start + speed * short time."""
    a, b = _changes(short), _changes(long)
    rows = min(PIECE * RATE // HOP, len(a))
    firsts = np.linspace(0, len(a) - rows, min(MOST_PIECES, -(-len(a) // rows))).astype(int)
    firsts = [int(n) for n in firsts if np.abs(short[n * HOP:(n + rows) * HOP]).max() > 1e-4]
    if not firsts:
        raise Stop("audio.sync-silent", "one of the files is silent", "choose files in which both microphones heard the scene")
    finder = _Finder(b, rows)
    guesses = np.array([finder.places(a[n:n + rows]) for n in firsts], float)       # piece, guess, (place, clear)
    del finder
    begin = np.array(firsts) * HOP / RATE
    places, clear = guesses[:, :, 0] * HOP / RATE, guesses[:, :, 1]
    gap, times = places - begin[:, None], np.repeat(begin, guesses.shape[1])

    # Every guess proposes a place for the whole recording, and every piece supports it with its best guess nearby.
    near = np.abs(gap.reshape(-1, 1) - gap.reshape(-1)) <= 0.03 + MAX_DRIFT * np.abs(times[:, None] - times)
    support = np.where(near, clear.reshape(-1), 0).reshape(len(times), *clear.shape).max(axis=2)
    total, tried = support.sum(axis=1), []
    for n in np.argsort(-total, kind="stable"):
        if total[n] < 0.75 * total.max() or len(tried) == 4:
            break
        if any(near[n, other] for other, *_ in tried):
            continue
        start, speed, _ = _line(times[near[n]], places.reshape(-1)[near[n]], 0.03)
        tried.append((n, *_refine(short, long, begin, start, speed, support[n])))
    tried.sort(key=lambda t: -sum(c[2] for c in t[3]))
    best, start, speed, checks = tried[0]
    heard = dict(zip(begin, support[best]))
    sure = [c for c in checks if c[2] >= (SURE if len(checks) > 1 else ALONE) and heard[c[0]] >= HEARD]
    strays = [t for t, own in zip(begin, clear[:, 0]) if own >= SURE and heard[t] < 0.6 * own]
    if len(strays) >= 2 and len(strays) >= 0.1 * len(begin):
        raise Stop("audio.sync-broken", "only a part of the two sounds runs together: one of them was paused or cut in between",
                   "split the video or the recording where that happened, and match each part on its own")
    if len(sure) < max(min(2, len(checks)), 0.25 * len(checks), 1):
        raise Stop("audio.sync-no-match", "no place was found where both microphones clearly heard the same thing",
                   "check that the files are from the same take, or use a longer part where people talk or play")
    # Two rough guesses, such as a voice and its echo, can lead to the same place; only another place is a rival.
    rivals = [t for t in tried[1:] if max(abs(t[1] - start + (t[2] - speed) * at) for at in (0, begin[-1])) > 0.03]
    if rivals and sum(c[2] for c in rivals[0][3]) > \
            (MOST_RIVAL if len(checks) > 1 else MOST_ALONE) * sum(c[2] for c in checks):
        raise Stop("audio.sync-repeats", "the sound repeats itself, so it fits in more than one place",
                   "use a longer take, or one that includes something that happens only once")
    return start, speed, len(sure), len(checks)


# ---------------------------------------------------------------- laying it under the picture

def _level(sound):
    """How loud the loud parts are; pauses say nothing about the level of a microphone."""
    block = RATE // 5
    blocks = np.asarray(sound[:len(sound) // block * block]).reshape(-1, block)
    return float(np.percentile(np.sqrt((blocks ** 2).mean(axis=1)), 90)) if len(blocks) else 0.0


def _placed(path, begins, speed, seconds, layout):
    """The recording on the video's clock: blocks of 48 kHz stereo that start at 0 and last as long as the video."""
    source = subprocess.Popen([FFMPEG, "-v", "error", "-nostdin", "-i", path, "-map", "0:a:0", "-af",
                               f"aresample=async=1:first_pts=0,aresample={SOUND},{layout}", "-f", "f32le", "-"],
                              stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    clock = soxr.ResampleStream(SOUND * speed, SOUND, 2, dtype="float32", quality="VHQ") if speed != 1 else None
    left, skip = round(seconds * SOUND), round(-begins * SOUND)
    if skip < 0:
        quiet = min(left, -skip)
        for start in range(0, quiet, SOUND):
            yield np.zeros((min(SOUND, quiet - start), 2), "<f4")
        left, skip = left - quiet, 0
    try:
        while left:
            raw = source.stdout.read(8 * SOUND)
            block = np.frombuffer(raw, "<f4").reshape(-1, 2)
            if clock:
                block = clock.resample_chunk(block, last=not raw)
            first = min(skip, len(block))
            skip, block = skip - first, block[first:first + left]
            left -= len(block)
            yield block
            if not raw:
                return
    finally:
        source.stdout.close()
        source.wait()


def sync(video, recording, settings, out_dir):
    streams = _streams(video)
    picture = next((line for line in streams.splitlines() if ": Video: " in line and "(attached pic)" not in line), None)
    if picture is None:
        raise Stop("video.no-picture", "this file has no moving picture", "choose the video as the first file")
    if ": Audio: " not in streams:
        raise Stop("video.no-sound", "the video has no sound of its own to match the recording with",
                   "keep the camera's sound on, or use video.audio.replace when both files already start together")
    heard = _streams(recording)
    if ": Audio: " not in heard:
        raise Stop("audio.no-sound", "no sound could be read from the recording", "choose a sound file, or export it again")

    camera = _decode(video)
    mic = _decode(recording)
    if len(camera) <= len(mic):
        start, speed, sure, checked = locate(camera, mic)
    else:
        start, speed, sure, checked = locate(mic, camera)
        start, speed = -start / speed, 1 / speed
    # from here on: recording time = start + speed * video time
    start -= settings["nudge"] * speed
    # The container can run longer than the picture. Use the clock of the video we keep.
    timing = subprocess.run([FFMPEG, "-v", "error", "-nostdin", "-i", video, "-map", "0:V:0",
                             "-fps_mode", "passthrough", "-progress", "pipe:1", "-f", "null", "-"],
                            capture_output=True, text=True, encoding="utf-8", errors="replace")
    times = re.findall(r"^out_time_us=(\d+)$", timing.stdout, re.MULTILINE)
    if timing.returncode or not times or int(times[-1]) <= 0:
        raise Stop("video.no-picture", "could not measure the camera picture", "export the video and try again")
    length = int(times[-1]) / 1_000_000
    begins, ends = -start / speed, (len(mic) / RATE - start) / speed
    covered = max(0.0, begins), min(length, ends)
    if covered[1] - covered[0] <= 0:
        raise Stop("audio.sync-no-match", "the recording lies outside the video after the nudge", "use a smaller nudge")
    shared = [int(t * RATE) for t in covered]
    inside = camera[shared[0]:shared[1]]
    loud = _level(mic[int((start + speed * covered[0]) * RATE):int((start + speed * covered[1]) * RATE)])
    gain = loud / max(_level(inside), 1e-5)
    # the limiter takes off a few peaks, but should not have to hold down the whole sound
    gain = float(np.clip(gain, 0.1, min(10, 2 / max(float(np.abs(camera).max()), 1e-5))))

    out = os.path.join(out_dir, "video.mp4")
    _write(video, _placed(recording, begins, speed, length + 1, _stereo(heard)),
           ["-filter_complex", _mix(covered, length, gain, settings["camera_volume"], settings["gaps"] == "camera",
                                    _stereo(streams)),
            "-map", "0:V:0", "-map", "[sound]", *_picture_args(picture), "-c:a", "aac", "-b:a", settings["bitrate"],
            "-shortest", "-movflags", "+faststart", out])
    report = {
        "recording_starts_at_seconds": round(begins, 4),
        "recording_speed": round(speed, 8),
        "drift_ms_per_hour": round((speed - 1) * 3.6e6, 1),
        "covered_seconds": [round(t, 3) for t in covered],
        "video_seconds": round(length, 3),
        "pieces_matched": sure,
        "pieces_checked": checked,
    }
    path = os.path.join(out_dir, "report.json")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, indent=2)
    made = _streams(out)
    size = [int(n) for n in re.search(r": Video: .*?,\s*(\d+)x(\d+)\b", made).groups()]
    turned = re.search(r"rotation of (-?[\d.]+)", made)
    if turned and round(abs(float(turned[1]))) % 180 == 90:     # a phone held upright
        size.reverse()
    return {"video": {"path": out, "format": "mp4", "props": {"width": size[0], "height": size[1],
                                                             "duration": round(length, 3), "has_audio": True, "format": "mp4"}},
            "report": {"path": path, "format": "json", "props": {"starts_at": report["recording_starts_at_seconds"],
                                                                 "drift_ms_per_hour": report["drift_ms_per_hour"]}}}


def _picture_args(line):
    if re.search(r"Video: (h264|hevc)\b", line):
        return ["-c:v", "copy"]
    return ["-vf", "crop=trunc(iw/2)*2:trunc(ih/2)*2", "-c:v", "libx264", "-preset", "fast", "-crf", "19", "-pix_fmt", "yuv420p"]


def _stereo(streams):
    """Both ears get one microphone at its full level; the usual conversion makes it 3 dB quieter."""
    sound = next(line for line in streams.splitlines() if ": Audio: " in line)
    return "pan=stereo|c0=c0|c1=c0" if re.search(r" Hz, (mono|1 channels)", sound) else "aformat=channel_layouts=stereo"


def _mix(covered, length, gain, camera_volume, fill, camera_layout):
    first, last = covered
    opens, closes, mic = first > 0, last < length - 0.05, []
    if opens:
        mic.append(f"afade=t=in:st={first:.4f}:d={FADE}")
    if closes:
        mic.append(f"afade=t=out:st={max(first, last - FADE):.4f}:d={FADE}")
    mic = ",".join([*mic, "apad"])
    outside, within = gain if fill and (opens or closes) else 0, gain * camera_volume
    if not outside and not within:
        return f"[1:a:0]{mic}[sound]"
    # how much of the recording can be heard, from 0 to 1; the camera fills the rest
    part = "*".join([f"clip((t-{first:.4f})/{FADE},0,1)"] * opens + [f"clip(({last:.4f}-t)/{FADE},0,1)"] * closes) or "1"
    volume = f"{outside:.5f}+({within - outside:.5f})*{part}"
    return (f"[1:a:0]{mic}[mic];"
            f"[0:a:0]aresample=async=1:first_pts=0,aresample={SOUND},aformat=sample_fmts=fltp,{camera_layout},"
            f"asetnsamples=n=128:p=0,volume=eval=frame:volume='{volume}',apad[camera];"
            f"[mic][camera]amix=inputs=2:normalize=0:duration=longest,alimiter=limit=0.97:level=0:latency=1[sound]")


def _write(video, sound, args):
    with tempfile.TemporaryFile() as problems:
        make = subprocess.Popen([FFMPEG, "-v", "error", "-y", "-nostdin", "-i", video, "-f", "f32le", "-ar", str(SOUND),
                                 "-ac", "2", "-i", "pipe:0", *args], stdin=subprocess.PIPE, stderr=problems)
        try:
            for block in sound:
                make.stdin.write(block.astype("<f4").tobytes())
        except OSError:                 # it has all it needs, or it failed and says why below
            pass
        finally:
            sound.close()
            try:
                make.stdin.close()
            except OSError:
                pass
            failed = make.wait()
        if failed:
            problems.seek(0)
            raise RuntimeError("\n".join(problems.read().decode("utf-8", "replace").strip().splitlines()[-4:]))
