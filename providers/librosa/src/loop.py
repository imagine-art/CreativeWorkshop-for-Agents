"""Make a sound run into its own beginning.

A loop is the part of a recording between two places. What comes after the second place fades into what comes after
the first one, so the last sample is followed by the one that also followed it in the recording. For ambience the two
places are the ends of the recording. For music they are two beats that sound alike, found the way fit_music finds
its joins.
"""
import os

import numpy as np
import soundfile
import soxr

import fit_music
from fit_music import Stop

REACH = 0.05            # seconds the end may move so that its waveform meets that of the beginning
BLOCK = 0.05            # seconds over which loudness is measured
FADED = 0.7             # a first or last moment below this part of the usual quiet level belongs to a fade
AS_GOOD = 0.05          # joins this close to the smoothest one sound the same; the longest loop wins then
MOST = 3600             # seconds that are written


def _without_fades(sound, rate):
    """The recording without silence or a fade at its ends, which would be heard as a dip in every round."""
    sound = fit_music._without_silence(sound, rate)
    sound = fit_music._without_silence(sound[::-1], rate)[::-1]
    size = max(1, round(BLOCK * rate))
    count = len(sound) // size
    if count < 3:
        return sound
    levels = np.sqrt((sound[:count * size].reshape(count, -1) ** 2).mean(axis=1))
    steady = np.flatnonzero(levels >= FADED * np.percentile(levels, 20))
    end = len(sound) if steady[-1] == count - 1 else (steady[-1] + 1) * size
    return sound[steady[0] * size:end]


def _ends(sound, rate, overlap):
    """(first, last, fade) in samples: the beginning, and the place near the end that runs along with it best."""
    fade = max(1, min(round(overlap * rate), len(sound) // 3))
    reach = min(round(REACH * rate), len(sound) - 2 * fade)
    mono = fit_music._mono(sound)
    last = len(sound) - fade - reach
    return 0, last + int(fit_music._likeness(mono[:fade], mono[last:]).argmax()), fade


def _beats(sound, rate, shortest):
    """(first, last, fade) in samples: two beats, whole bars apart, around which the music sounds alike."""
    mono = fit_music._mono(sound)
    heard = soxr.resample(mono, rate, fit_music.RATE) if rate != fit_music.RATE else mono
    times, loud, notes = fit_music._describe(heard)
    times = times[times < len(sound) / rate - 0.05]
    differences = fit_music._differences(loud[:len(times)], notes[:len(times)])
    bar, rough = fit_music._bar(differences), fit_music._roughness(differences)
    beat = float(np.median(np.diff(times)))

    at = np.arange(len(times))
    apart = at[:, None] - at                        # row: the beat that ends the loop, column: the one that starts it
    seconds = times[:, None] - times
    allowed = (apart >= bar) & (apart % bar == 0) & (seconds >= shortest - 0.25 * beat)
    allowed[len(times) - len(fit_music.AROUND) // 2:] = False           # the music that follows must be known
    price = np.where(allowed & (rough <= fit_music.ROUGHEST), rough, np.inf)
    if not np.isfinite(price.min()):
        raise Stop("audio.no-smooth-join", f"no part of at least {shortest:g} seconds ends the way it begins",
                   "choose a smaller shortest, use music with parts that return, or fade the end into the beginning "
                   "with style: blend")
    length = np.where(price <= price.min() + AS_GOOD, seconds, -1)
    last, first = np.unravel_index(int(length.argmax()), length.shape)
    here, there = round(times[last] * rate), round(times[first] * rate)
    there = max(0, there + fit_music._line_up(mono, rate, here, there, beat))
    offset, fade = fit_music._place(mono, rate, here, there, beat)
    return there + offset, here + offset, fade


def make(path, settings, out_dir):
    music, shortest = settings.get("style", "blend") == "music", float(settings.get("shortest", 4))
    sound, rate = fit_music._read(path)
    if music and len(sound) > fit_music.LONGEST * rate:
        raise Stop("audio.too-long", f"the music is longer than {fit_music.LONGEST // 60} minutes",
                   "cut out the part you need with audio.edit.trim first")
    if not len(sound) or float(np.abs(sound).max()) < 1e-4:
        raise Stop("audio.silent", "the recording is silent", "choose a file with sound")
    if music:
        first, last, fade = _beats(sound, rate, shortest)
    else:
        sound = _without_fades(sound, rate)
        if len(sound) < 0.1 * rate:
            raise Stop("audio.too-short", "less than a tenth of a second of sound is left without the silence",
                       "choose a longer recording")
        first, last, fade = _ends(sound, rate, float(settings.get("overlap", 2)))

    repeats = int(settings.get("repeats", 1))
    if (last - first) * repeats > MOST * rate:
        raise Stop("setting.invalid", f"{repeats} rounds of {(last - first) / rate:.1f} seconds are longer than an hour",
                   f"choose at most {MOST * rate // (last - first)} repeats")
    pieces = []
    fit_music._add(pieces, sound[first:last], sound[last:last + fade])
    once = pieces[0]
    once = once / max(1.0, float(np.abs(once).max()))

    out = os.path.join(out_dir, "loop.wav")
    with soundfile.SoundFile(out, "w", rate, once.shape[1], subtype="PCM_24") as f:
        for _ in range(repeats):
            f.write(once)
    return {"audio": {"path": out, "format": "wav", "props": {
        "duration": round(len(once) * repeats / rate, 3), "sample_rate": rate, "channels": once.shape[1],
        "round_seconds": round(len(once) / rate, 3), "fade_seconds": round(fade / rate, 3)}}}
