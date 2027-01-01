"""Put a sound around the listener, for headphones."""
import os
import re
import subprocess

import imageio_ffmpeg
import numpy as np
import soundfile
from scipy.signal import oaconvolve

import path as places
from ears import SIZE, Ears
from stop import Stop

HOP, WINDOW = SIZE // 4, SIZE // 2
LONGEST = 20 * 60
TAPS, FINE = 32, 512            # of the filters that shift a sound by a part of a sample
MIDDLE = 0.0006                 # seconds: more than half of the longest delay between the ears
LOUDEST = 10 ** (-1 / 20)
BASS = None
# Where the loudspeakers stand, in the order of the channels.
LAYOUTS = {"mono": [0], "stereo": [-30, 30], "2.1": [-30, 30, BASS], "3.0": [-30, 30, 0], "3.1": [-30, 30, 0, BASS], "4.0": [-30, 30, 0, 180], "quad": [-45, 45, -135, 135],
           "quad(side)": [-30, 30, -110, 110], "5.0": [-30, 30, 0, -110, 110], "5.0(side)": [-30, 30, 0, -110, 110], "5.1": [-30, 30, 0, BASS, -110, 110],
           "5.1(side)": [-30, 30, 0, BASS, -110, 110], "6.1": [-30, 30, 0, BASS, 180, -90, 90], "7.1": [-30, 30, 0, BASS, -145, 145, -90, 90]}


def load(path):
    """(samples of each channel, samples per second, name of the layout)"""
    program = imageio_ffmpeg.get_ffmpeg_exe()
    about = subprocess.run([program, "-hide_banner", "-nostdin", "-i", path], capture_output=True).stderr.decode("utf-8", "replace")
    found = re.search(r"Stream #0:\d+.*?: Audio: .*?, (\d+) Hz, ([^,\n]+)", about)
    if not found:
        raise Stop("audio.none", "there is no sound in this file", "give a sound file")
    layout = re.sub(r"^1 channels?$", "mono", re.sub(r"^2 channels$", "stereo", found[2].strip()))
    if layout not in LAYOUTS:
        raise Stop("audio.layout", f"the sound has the channels {layout!r}, and it is not known where their loudspeakers stand", "change it to stereo or 5.1 first")
    rate = 44100 if 44100 % int(found[1]) == 0 else 48000
    done = subprocess.run([program, "-v", "error", "-nostdin", "-i", path, "-map", "0:a:0", "-t", str(LONGEST + 1), "-ar", str(rate), "-f", "f32le", "-"], capture_output=True)
    if done.returncode:
        raise Stop("audio.unreadable", "the sound cannot be read: " + " ".join(done.stderr.decode("utf-8", "replace").split())[-300:], "check that the file plays")
    sound = np.frombuffer(done.stdout, "<f4").reshape(-1, len(LAYOUTS[layout])).T
    if not sound.size:
        raise Stop("audio.empty", "the sound is empty", "give a longer file")
    if sound.shape[1] > LONGEST * rate:
        raise Stop("audio.too-long", f"the sound is longer than {LONGEST // 60} minutes", "divide it with audio.edit.split")
    return np.nan_to_num(sound), rate, layout


def _shifts():
    """Filters that shift a sound by 0, 1/512, 2/512 ... of a sample."""
    at = np.arange(TAPS) - (TAPS // 2 - 1) - np.arange(FINE + 1)[:, None] / FINE
    return (np.sinc(at) * np.kaiser(TAPS * FINE + 1, 8)[np.clip(np.round((at + TAPS / 2) * FINE).astype(int), 0, TAPS * FINE)]).astype(np.float32)


SHIFTS = _shifts()


def shifted(sound, delay):
    """The sound with a delay, in samples, that may be another one at every sample."""
    out = np.empty(len(sound), np.float32)
    padded = np.concatenate([np.zeros(TAPS * 4, np.float32), sound, np.zeros(TAPS * 4, np.float32)])
    for first in range(0, len(sound), 1 << 16):
        place = np.arange(first, min(len(sound), first + (1 << 16))) - delay[first:first + (1 << 16)]
        whole = np.floor(place).astype(int)
        taps = padded[(whole + TAPS * 4 - (TAPS // 2 - 1))[:, None] + np.arange(TAPS)]
        out[first:first + len(place)] = np.einsum("nt,nt->n", taps, SHIFTS[np.round((place - whole) * FINE).astype(int)])
    return out


def heard(ears, sound, rate, angle, height, away):
    """Both ears for one sound. The places are for every 512th sample."""
    count = len(sound)
    corners, shares = ears.around(angle, height)
    between = (ears.between[corners] * shares).sum(1)
    out = np.zeros((2, count + 3 * SIZE), np.float32)
    window = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(WINDOW) / WINDOW)).astype(np.float32)
    for ear, sign in enumerate((1, -1)):
        delay = np.interp(np.arange(count), np.arange(len(between)) * HOP, (MIDDLE + sign * between / 2) * rate)
        moved = np.concatenate([np.zeros(HOP, np.float32), shifted(sound, delay), np.zeros(WINDOW, np.float32)])
        blocks = np.lib.stride_tricks.sliding_window_view(moved, WINDOW)[::HOP][:len(angle)]
        for first in range(0, len(blocks), 256):
            part = slice(first, first + 256)
            blend = np.einsum("nc,ncf->nf", shares[part].astype(np.float32), ears.filters[corners[part], ear])
            pieces = np.fft.irfft(np.fft.rfft(blocks[part] * window, SIZE) * np.exp(blend) / away[part, None], SIZE)
            for n, piece in enumerate(pieces, first):
                out[ear, n * HOP:n * HOP + SIZE] += piece
    return out[:, HOP:HOP + count]


def room(rate):
    """The late echoes of a living room for both ears, as loud as the sound itself at 1 m. They come from everywhere, so the ears hear different ones, but the same bass."""
    count = int(0.5 * rate)
    noise = np.random.default_rng(7).standard_normal((2, count))
    time = np.arange(count) / rate
    steps = np.fft.rfftfreq(2 * count, 1 / rate)
    one, two = (np.fft.rfft(value, 2 * count) for value in noise)
    same = np.sinc(2 * steps * 0.09 * 2 / 343)
    ears = np.stack([one, same * one + np.sqrt(1 - same ** 2) * two])
    dark = ears / np.sqrt(1 + (steps / 2500) ** 2)
    late = np.fft.irfft(ears)[:, :count] * 10 ** (-3 * time / 0.2) + np.fft.irfft(dark)[:, :count] * 10 ** (-3 * time / 0.45)
    late *= np.clip((time - 0.006) / 0.004, 0, 1)
    return (late / np.sqrt((late ** 2).sum(1).mean())).astype(np.float32)


def make(sound_path, moves, settings, out_dir):
    sound, rate, layout = load(sound_path)
    count = sound.shape[1]
    times = np.arange(count // HOP + 2) * HOP / rate
    if moves:
        spots = places.read(moves, float(settings.get("distance", 1.5)), count / rate)
        angle, height, away = places.along(spots, times)
    else:
        angle, height, away = places.circle(settings, times)
    ears = Ears(rate)
    stands = LAYOUTS[layout]
    if layout == "stereo":
        half = float(settings.get("spread", 60)) / 2
        stands = [-half, half]
    out = np.zeros((2, count), np.float32)
    for channel, stand in zip(sound, stands):
        if stand is BASS:
            # Bass reaches both ears equally, with the same distance loss as the other channels.
            gains = 1 / (away * np.sqrt(2))
            for start in range(0, count, 65536):
                end = min(start + 65536, count)
                out[:, start:end] += channel[start:end] * np.interp(np.arange(start, end) / rate, times, gains)
        elif channel.any():
            out += heard(ears, channel, rate, angle + stand, height, away)
    echoes = float(settings.get("room", 25)) / 100
    if echoes:
        mixed = sum(channel for channel, stand in zip(sound, stands) if stand is not BASS)
        out += np.stack([oaconvolve(mixed, ear)[:count] for ear in room(rate)]) * echoes
    # As loud as before, unless that would be too loud for a file.
    before, after = (sound.astype(np.float64) ** 2).sum() / min(2, len(sound)), (out.astype(np.float64) ** 2).sum() / 2
    gain = np.sqrt(before / after) if after else 1.0
    peak = float(np.abs(out).max()) * gain
    quieter = min(1.0, LOUDEST / peak) if peak else 1.0
    path = os.path.join(out_dir, "around.wav")
    soundfile.write(path, (out * gain * quieter).T, rate, subtype="PCM_24")
    props = {"format": "wav", "sample_rate": rate, "channels": 2, "duration_s": round(count / rate, 3), "input_layout": layout, "motion": "path" if moves else settings.get("motion", "circle"),
             "turned_down_db": round(-20 * float(np.log10(quieter)), 1) + 0.0}
    return {"audio": {"path": path, "format": "wav", "props": props}}
