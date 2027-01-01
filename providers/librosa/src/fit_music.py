"""Make a piece of music shorter or longer by joining it to itself where nobody hears it.

The music is cut on its beats into short steps. Every pair of beats gets a price: how different the music around
one is from the music around the other. The cheapest walk through the piece that starts at its beginning, stops at
its own ending and takes the wanted time is then found step by step. Each join is lined up by its waveform and
crossfaded in the quietest place near the beat. The fraction of a beat that is left over is taken out by a change
of speed too small to hear.
"""
import json
import os
import subprocess
import tempfile

import imageio_ffmpeg
import librosa
import numpy as np
import soundfile
import soxr
from scipy import signal

RATE, HOP = 22050, 512                  # what the analysis listens to
PARTS, BANDS = 4, 40                    # each beat is described in quarters, so that the rhythm inside it counts
FLOOR = 60                              # dB below the loudest moment that count as silence
AROUND = np.array([1, 2, 3, 4, 4, 3, 2, 1]) / 20        # four beats before a join and four after it
LOUD, NOTES = 8.0, 0.3                  # dB and chroma distance between passages that do not belong together
CHOICES = 24                            # joins considered per beat
STAY = 8                                # beats that play between two joins
PER_JOIN, OFF_BAR, OFTEN = 0.15, 0.3, 0.3       # prices of a join, of leaving the bar, of repeating a short passage
ROUGHEST = 0.62                         # a join above this is heard as a mistake
MOST_SPEED = 0.01                       # one percent is a sixth of a semitone
WAIT = 1.5                              # seconds of silence that may be added after the ending
FADE_OUT = 3                            # seconds
LONGEST = 900                           # seconds of music that are analysed


class Stop(Exception):
    """The music is fine but cannot give the wanted length; says why and what to do instead."""

    def __init__(self, code, message, fix):
        super().__init__(message)
        self.code, self.fix = code, fix


# ---------------------------------------------------------------- listening

def _read(path):
    """The sound as (samples, channels) at its own rate."""
    try:
        return soundfile.read(path, dtype="float32", always_2d=True)
    except soundfile.LibsndfileError:
        pass
    with tempfile.TemporaryDirectory() as work:
        wav = os.path.join(work, "sound.wav")
        done = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-nostdin", "-i", path, "-map", "0:a:0",
                               "-c:a", "pcm_f32le", wav], capture_output=True, text=True, encoding="utf-8", errors="replace")
        if done.returncode or not os.path.isfile(wav):
            raise Stop("audio.no-sound", "no sound could be read from this file", "choose a sound file, or export it again")
        return soundfile.read(wav, dtype="float32", always_2d=True)


def _mono(sound):
    """One channel to listen to; the louder one where left and right would cancel each other."""
    mix, levels = sound.mean(axis=1), np.sqrt((sound ** 2).mean(axis=0))
    return sound[:, int(levels.argmax())] if np.sqrt((mix ** 2).mean()) < 0.25 * levels.max() else mix


def _without_silence(sound, rate):
    """The music without the silence a file often ends with."""
    if not len(sound):
        return sound
    block = max(1, rate // 100)
    peaks = np.maximum.reduceat(np.abs(sound).max(axis=1), np.arange(0, len(sound), block))
    heard = np.flatnonzero(peaks > max(peaks.max() * 1e-3, 1e-5))
    return sound[:min(len(sound), (heard[-1] + 2) * block)] if len(heard) else sound[:0]


def _describe(heard):
    """The beats in seconds, and per beat its loudness in every frequency band and its notes."""
    power = np.abs(librosa.stft(heard, hop_length=HOP)) ** 2
    mel = librosa.feature.melspectrogram(S=power, sr=RATE, n_mels=BANDS, fmax=10000)
    loud = librosa.power_to_db(mel, ref=np.max, top_db=FLOOR)
    onsets = librosa.onset.onset_strength(S=librosa.power_to_db(mel, ref=np.max), sr=RATE)
    _, beats = librosa.beat.beat_track(onset_envelope=onsets, sr=RATE, hop_length=HOP, trim=False)
    beats = np.unique(beats)
    if len(beats) < 2 * STAY + 2:
        raise Stop("audio.no-beat", "no steady beat was found, or the music is too short to be joined to itself",
                   "use a longer piece with a clear rhythm, or cut this one with audio.edit.trim and audio.edit.fade")
    chroma = librosa.feature.chroma_stft(S=librosa.decompose.hpss(power)[0], sr=RATE, tuning=0.0)     # drums carry no notes
    ends = np.append(beats[1:], beats[-1] + int(np.median(np.diff(beats))))
    edges = beats[:, None] + (ends - beats)[:, None] * np.arange(PARTS + 1) / PARTS

    def average(rows, edges):
        total = np.concatenate([np.zeros((len(rows), 1)), np.cumsum(rows, axis=1, dtype=float)], axis=1)
        edges = np.minimum(np.round(edges).astype(int), rows.shape[1])
        first, last = edges[:, :-1], edges[:, 1:]
        first = np.minimum(first, rows.shape[1] - 1)
        last = np.maximum(last, first + 1)
        return ((total[:, last] - total[:, first]) / (last - first)).transpose(1, 2, 0).reshape(len(edges), -1)

    return beats * HOP / RATE, average(loud, edges), average(chroma, edges[:, ::PARTS // 2])


def _differences(loud, notes):
    """How different any two beats sound: 0 is the same, 1 is something else altogether."""
    loud = loud.astype(np.float32)
    squares = (loud ** 2).sum(axis=1)
    apart = np.sqrt(np.maximum(squares[:, None] + squares - 2 * loud @ loud.T, 0) / loud.shape[1])
    notes = (notes / np.maximum(np.linalg.norm(notes, axis=1, keepdims=True), 1e-9)).astype(np.float32)
    return 0.5 * apart / LOUD + 0.5 * (1 - notes @ notes.T) / NOTES


def _bar(differences):
    """Beats per bar: the distance at which the music resembles itself more, 3 or 4."""
    def alike(lag):
        return float(np.mean([np.diagonal(differences, lag * n).mean() for n in (1, 2) if lag * n < len(differences)]))
    return 3 if alike(3) < 0.93 * alike(4) else 4


def _roughness(differences):
    """The price of going on at beat j where beat i was due, from the beats around both."""
    count, half = len(differences), len(AROUND) // 2
    padded = np.pad(differences, half, mode="edge")
    rough = np.zeros_like(differences)
    for n, weight in enumerate(AROUND):
        rough += weight * padded[n:n + count, n:n + count]
    return rough


# ---------------------------------------------------------------- the way through the music

def _walk(times, rough, bar, seconds, ends_after, quiet, keep_start, keep_end, fade):
    """The cheapest way from the first beat to the last that takes about `seconds`, as joins (from beat, to beat).
    With `fade` it may stop anywhere, as soon as the time is filled. `quiet` is the silence the file ended with."""
    count, whole = len(times), times[-1] + ends_after
    lead = times[0] + ends_after
    at = np.arange(count)
    ahead = at - at[:, None]                        # row: the beat that was due, column: the beat that follows instead
    price = PER_JOIN + rough + 2 * rough ** 2 + OFF_BAR * (ahead % bar != 0)
    price += OFTEN * np.clip(1 - np.maximum(-ahead, 0) / (16 * bar), 0, 1) * (ahead < 0)
    price[np.abs(ahead) < bar] = np.inf
    price[rough > ROUGHEST] = np.inf
    price[(at < STAY) | (times < keep_start)] = np.inf
    price[:, (at > count - 1 - STAY) | (whole - times < keep_end)] = np.inf
    most = min(CHOICES, count)
    sources = np.argpartition(price, most - 1, axis=0)[:most]                   # choice, following beat
    prices = np.take_along_axis(price, sources, axis=0)

    step = float(np.median(np.diff(times)))
    longest = int(1.15 * max(seconds - lead, 0) / step) + 2 * STAY
    cost = np.full((longest + 1, count), np.inf, np.float32)
    spent = np.zeros((longest + 1, count), np.float32)
    came = np.full((longest + 1, count), -1, np.int8)
    cost[0, 0] = 0
    steps, stays = np.diff(times), times[STAY:] - times[:-STAY]
    for t in range(1, longest + 1):
        cost[t, 1:] = cost[t - 1, :-1]
        spent[t, 1:] = spent[t - 1, :-1] + steps
        if t < STAY:
            continue
        offers = cost[t - STAY][sources[:, :-STAY]] + prices[:, :-STAY]
        pick = offers.argmin(axis=0)
        best = offers[pick, at[:-STAY]]
        better = np.flatnonzero(best < cost[t, STAY:])
        cost[t, STAY + better] = best[better]
        came[t, STAY + better] = pick[better]
        spent[t, STAY + better] = spent[t - STAY][sources[pick[better], better]] + stays[better]

    if fade:
        filled = spent + times[0]
        filled[:, -1] += ends_after
        final = np.where(filled >= seconds, cost, np.inf)
        t, beat = (int(n) for n in np.unravel_index(final.argmin(), final.shape))
        found = np.isfinite(final[t, beat])
        return (_joins(came, sources, t, beat) if found else None), []
    total = spent[:, -1] + lead
    speed = _speed(total, seconds, quiet)
    missing = seconds - total / speed
    final = cost[:, -1] + 0.2 * np.abs(speed - 1) / MOST_SPEED + 0.5 * np.maximum(missing - quiet, 0)
    final[(missing < -1e-3) | (missing > max(WAIT, quiet))] = np.inf
    t = int(final.argmin())
    if not np.isfinite(final[t]):
        possible = np.append(total[np.isfinite(cost[:, -1])], whole)
        shorter, longer = possible[possible < seconds], possible[possible > seconds]
        return None, [round(float(n)) for n in (*np.sort(shorter)[-1:], *np.sort(longer)[:1])]
    return _joins(came, sources, t, count - 1), []


def _speed(total, seconds, quiet):
    """How much faster `total` seconds of music must run. Silence the file ended with may stay as it was."""
    return np.clip(total / np.clip(total, seconds - quiet, seconds), 1 - MOST_SPEED, 1 + MOST_SPEED)


def _joins(came, sources, t, beat):
    joins = []
    while t:
        if came[t, beat] < 0:
            t, beat = t - 1, beat - 1
        else:
            to = beat - STAY
            beat = int(sources[came[t, beat], to])
            joins.append((beat, to))
            t -= STAY
    return joins[::-1]


# ---------------------------------------------------------------- joining

def _likeness(piece, other):
    """The correlation, -1 to 1, of a piece with every place in a longer one."""
    cross = signal.correlate(other, piece, mode="valid", method="fft")
    energy = np.concatenate([[0], np.cumsum(other.astype(float) ** 2)])
    energy = energy[len(piece):] - energy[:-len(piece)]
    return cross / np.sqrt(np.maximum(energy * (piece.astype(float) ** 2).sum(), 1e-12))


def _line_up(mono, rate, here, there, beat):
    """Samples to move `there` so that both places run together: first by their attacks, then by their waveforms."""
    half, reach = int(beat * rate), int(0.04 * rate)
    if min(here, there) < half + reach or max(here, there) + half + reach > len(mono):
        half = min(here, there, len(mono) - max(here, there)) - reach
        if half < reach:
            return 0
    piece, other = mono[here - half:here + half], mono[there - half - reach:there + half + reach]
    waves = _likeness(piece, other)
    if waves.max() > 0.7:                           # the same recording again: this is exact
        return int(waves.argmax()) - reach
    size = max(1, rate // 1000)

    def attacks(part):
        level = np.sqrt(np.add.reduceat(np.diff(part, prepend=part[:1]) ** 2, np.arange(0, len(part), size)))
        return np.maximum(np.diff(level, prepend=level[:1]), 0)
    fit = _likeness(attacks(piece), attacks(other)) if np.any(piece) and np.any(other) else np.zeros(1)
    if fit.max() < 0.2:
        return 0
    rough = int(fit.argmax()) * size
    near = max(0, rough - 4 * size), min(len(waves), rough + 4 * size + 1)
    return near[0] + int(waves[near[0]:near[1]].argmax()) - reach


def _place(mono, rate, here, there, beat):
    """Where to cross over, in samples from the beat, and for how long: where both sides differ least."""
    fade = int(0.03 * rate)
    first = -min(int(0.5 * beat * rate), here, there)
    last = min(int(0.1 * beat * rate), len(mono) - max(here, there) - fade)
    if last - first < 2 * fade:
        return 0, max(1, min(fade, len(mono) - max(here, there)))
    a, b = mono[here + first:here + last], mono[there + first:there + last]
    apart = np.convolve((a - b) ** 2, np.ones(fade) / fade, mode="valid")
    usual = float((a ** 2).mean() + (b ** 2).mean()) / 2 + 1e-9
    away = np.abs(np.arange(len(apart)) + first + fade) / (beat * rate)         # best is a fade that ends on the beat
    return first + int((apart / usual + 0.3 * away).argmin()), fade


def _join(sound, rate, times, joins):
    """The music along the walk, and what every join does in seconds of the original."""
    mono, beat = _mono(sound), float(np.median(np.diff(times)))
    pieces, made, start, length = [], [], 0, 0
    carry = None                                    # the end of the last piece, to fade into the next
    for leave, enter in joins:
        here, there = round(times[leave] * rate), round(times[enter] * rate)
        there += _line_up(mono, rate, here, there, beat)
        offset, fade = _place(mono, rate, here, there, beat)
        here, there = here + offset, there + offset
        _add(pieces, sound[start:here], carry)
        length += here - start
        carry, start = sound[here:here + fade], there
        made.append((length, here, there))
    _add(pieces, sound[start:], carry)
    return np.concatenate(pieces), made


def _add(pieces, piece, carry):
    if carry is not None:
        fade = min(len(carry), len(piece))
        rise = np.linspace(0, 1, fade, dtype=np.float32)
        old, new = carry[:fade], piece[:fade]
        alike = float((old * new).sum() / np.sqrt(max((old ** 2).sum() * (new ** 2).sum(), 1e-12)))
        level = 1 / np.sqrt(rise ** 2 + (1 - rise) ** 2 + 2 * rise * (1 - rise) * np.clip(alike, 0, 1))
        piece = np.concatenate([(old * (1 - rise)[:, None] + new * rise[:, None]) * level[:, None], piece[fade:]])
    pieces.append(piece)


# ---------------------------------------------------------------- the utility

def fit(path, settings, out_dir):
    seconds = float(settings["length"])
    keep_start, keep_end = float(settings["keep_start"]), float(settings["keep_end"])
    if keep_end and settings["ending"] == "fade":
        raise Stop("setting.invalid", "a fade replaces the ending that keep_end protects",
                   "choose ending song or set keep_end to zero")
    if keep_start + keep_end >= seconds:
        raise Stop("setting.invalid", f"the parts to keep are together as long as the wanted {seconds:g} seconds",
                   "keep less of the start or the end, or choose a longer length")
    sound, rate = _read(path)
    if len(sound) > LONGEST * rate:
        raise Stop("audio.too-long", f"the recording is longer than {LONGEST // 60} minutes",
                   "cut out the piece of music you need with audio.edit.trim first")
    original = len(sound) / rate
    sound = _without_silence(sound, rate)
    if not len(sound):
        raise Stop("audio.silent", "the recording is silent", "choose a file with music")
    heard = _mono(sound)
    heard = soxr.resample(heard, rate, RATE) if rate != RATE else heard
    times, loud, notes = _describe(heard)
    times = times[times < len(sound) / rate - 0.05]
    differences = _differences(loud[:len(times)], notes[:len(times)])
    bar, rough = _bar(differences), _roughness(differences)
    whole = len(sound) / rate
    ends_after, quiet = whole - times[-1], original - whole
    # music that is over just when it should be needs no fade
    fade = settings["ending"] == "fade" and not whole <= seconds <= whole + max(WAIT, quiet)
    joins, nearest = _walk(times, rough, bar, seconds, ends_after, quiet, keep_start, keep_end, fade)
    if joins is None:
        hint = f"; about {' or '.join(map(str, nearest))} seconds would work" if nearest else ""
        raise Stop("audio.no-smooth-join", f"no smooth way to make this music {seconds:g} seconds long was found{hint}",
                   "choose another length, keep less of the start and end, or use music with parts that return" if fade else
                   "choose another length, keep less of the start and end, or let the music fade out with ending: fade")

    music, made = _join(sound, rate, times, joins)
    wanted = round(seconds * rate)
    speed = float(_speed(len(music) / rate, seconds, quiet))
    if fade or abs(len(music) - wanted) <= 1:
        speed = 1.0
    if speed != 1:
        music = soxr.resample(music, rate * speed, rate, quality="VHQ")
    music = music[:wanted]
    soft = min(len(music) // 3, FADE_OUT * rate) if fade else min(len(music), rate // 100)
    music[len(music) - soft:] *= np.linspace(1, 0, soft, dtype=np.float32)[:, None]
    silence = wanted - len(music)
    music = np.concatenate([music, np.zeros((silence, music.shape[1]), np.float32)])
    peak = float(np.abs(music).max())
    if peak > 1:
        music /= peak

    out = os.path.join(out_dir, "music.wav")
    soundfile.write(out, music, rate, subtype="PCM_24")
    report = {
        "length_seconds": round(wanted / rate, 3),
        "original_seconds": round(original, 3),
        "tempo_bpm": round(60 / float(np.median(np.diff(times))), 1),
        "beats_per_bar": bar,
        "speed_change_percent": round((speed - 1) * 100, 3),
        "silence_at_end_seconds": round(max(silence, 0) / rate, 3),
        "joins": [{"at": round(place / speed / rate, 3), "leaves_original_at": round(here / rate, 3),
                   "continues_original_at": round(there / rate, 3),
                   "smoothness": round(float(1 - rough[leave, enter]), 2)}
                  for (place, here, there), (leave, enter) in zip(made, joins)],
    }
    notes_path = os.path.join(out_dir, "report.json")
    with open(notes_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, indent=2)
    return {"audio": {"path": out, "format": "wav",
                      "props": {"duration": report["length_seconds"], "sample_rate": rate, "channels": music.shape[1]}},
            "report": {"path": notes_path, "format": "json",
                       "props": {"joins": len(joins), "speed_change_percent": report["speed_change_percent"]}}}
