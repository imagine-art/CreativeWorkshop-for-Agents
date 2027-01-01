"""Turn down sharp s, sh and ch sounds in a voice.

An s is a short burst of hiss that is louder above a few kilohertz than the voice is below it. What counts as too loud
is measured against the voice in the same recording, so the result does not depend on how loud the recording is, and
an s that was turned down to the limit is left alone the next time. Only the hiss is turned down, and only while an s sounds: everything
else is copied from the recording sample by sample.
"""
import os

import numpy as np
import soundfile
from scipy import ndimage, signal

import fit_music
from fit_music import Stop

LOWEST, HIGHEST = 100, 3000             # Hz between which the body of a voice is measured
STEPS = 200                             # measurements per second
VOICED = 25.0                           # dB below the loud moments that still count as voice
LONGEST = 3600                          # seconds
BLOCK = 20                              # seconds that are filtered at a time


def _blocks(sound, taps, rate):
    """(start, filtered part) of the sound for each block, without the delay of the filter."""
    around = len(taps) // 2
    padded = np.pad(sound, ((around, around), (0, 0)))
    for start in range(0, len(sound), BLOCK * rate):
        part = padded[start:start + BLOCK * rate + 2 * around]
        yield start, signal.oaconvolve(part, taps[:, None], mode="valid", axes=0).astype(np.float32)


def _levels(sound, taps, rate, size):
    """How loud the filtered sound is in every step in dB."""
    power = np.zeros(-(-len(sound) // size))
    for start, part in _blocks(sound, taps, rate):
        at = (start + np.arange(len(part))) // size
        power += np.bincount(at, (part.astype(np.float64) ** 2).mean(axis=1), len(power))
    return 10 * np.log10(np.maximum(power / size, 1e-12))


def soften(path, settings, out_dir):
    from_hz, most = float(settings.get("from_hz", 4500)), float(settings.get("max_reduction", 10))
    sound, rate = fit_music._read(path)
    if len(sound) > LONGEST * rate:
        raise Stop("audio.too-long", f"the recording is longer than {LONGEST // 60} minutes",
                   "cut it into parts with audio.edit.split first")
    if rate < 2.5 * from_hz:
        raise Stop("audio.no-highs", f"a recording at {rate} Hz has next to nothing above {from_hz:g} Hz",
                   "use the original recording, or choose a lower from_hz")
    if not len(sound) or float(np.abs(sound).max()) < 1e-4:
        raise Stop("audio.silent", "the recording is silent", "choose a file with a voice")

    size = max(1, round(rate / STEPS))
    length = 2 * round(rate * 0.004) + 1
    hiss_filter = signal.firwin(length, from_hz, fs=rate, pass_zero=False)
    body = _levels(sound, signal.firwin(2 * round(rate * 0.01) + 1, (LOWEST, HIGHEST), fs=rate, pass_zero=False), rate, size)
    hiss = _levels(sound, hiss_filter, rate, size)
    voiced = body[body > np.percentile(body, 95) - VOICED]
    voice = 10 * np.log10((10 ** (voiced / 10)).mean())
    limit = voice + float(settings.get("limit", -9))

    sharp = (hiss > body) & (hiss > limit)
    cut = np.where(sharp, np.minimum(hiss - limit, most), 0.0)
    sounds, count = ndimage.label(ndimage.binary_closing(np.pad(sharp, 4), np.ones(5)))
    # Reach the full reduction before the s starts, and move in and out of it without a click.
    cut = ndimage.convolve1d(ndimage.maximum_filter1d(cut, 5), np.array([1, 2, 1]) / 4)
    middle = np.arange(len(cut)) * size + size / 2
    for start, part in _blocks(sound, hiss_filter, rate):
        less = 1 - 10 ** (-np.interp(start + np.arange(len(part)), middle, cut) / 20)
        sound[start:start + len(part)] -= part * less[:, None].astype(np.float32)

    out = os.path.join(out_dir, "softened.wav")
    # Only floating point holds the peaks above full scale of a 32-bit float recorder. 24 bits would cut them off flat.
    if np.abs(sound).max() > 1:
        # libsndfile puts the current time in the PEAK chunk of float WAV files.
        from scipy.io import wavfile
        wavfile.write(out, rate, sound)
    else:
        soundfile.write(out, sound, rate, subtype="PCM_24")
    return {"audio": {"path": out, "format": "wav", "props": {
        "duration": round(len(sound) / rate, 3), "sample_rate": rate, "channels": sound.shape[1],
        "sounds_softened": int(count), "most_reduction_db": round(float(cut.max()), 1)}}}
