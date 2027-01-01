"""Rebuild the peaks of a recording that was too loud and got cut off flat.

The method is analysis SPADE (Kitic, Bertin and Gribonval, 2015): in every short piece of sound, look for the picture
with the fewest frequencies that still passes through all undamaged samples and lies beyond the limit where it was cut.
"""
import json
import os

import numpy as np
import soundfile
from scipy import fft

FRAME = 0.046        # seconds in one piece
ROUNDS = 400         # most steps for one piece
DONE = 0.02          # a piece is finished when both sides differ by less than this share of its level
FASTER = 40          # steps after which the number of frequencies grows twice as fast
BATCH = 256          # pieces worked on at once
FLAT = 2.5 / 32768   # samples of a cut peak differ by no more than this
MOST = 0.30          # share of cut samples above which too little is left to go by
LONGEST = 30 * 60    # seconds
PEAK = 0.98          # loudest sample of the result


class Stop(Exception):
    def __init__(self, code, message, fix):
        super().__init__(message)
        self.code, self.fix = code, fix


def limits(sound):
    """The levels at which one channel was cut, above and below, or None where it was not."""
    found = []
    for side in (sound, -sound):
        top = side.max()
        if top <= 1e-3:
            found.append(None)
            continue
        flat = np.concatenate([[0], (side >= top - FLAT).astype(np.int8), [0]])
        edge = np.flatnonzero(np.diff(flat))
        long = (edge[1::2] - edge[::2]) >= 3
        # The round top of a low note has as many samples just below as at the top. A cut one has nearly all at the top.
        under = np.count_nonzero((side < top - FLAT) & (side >= top - 4 * FLAT))
        found.append(float(top - FLAT) if long.sum() >= 3 and flat.sum() > 3 * under else None)
    return found


def rebuild(sound, high, low, size):
    """One channel with the samples at or beyond `high` and `low` drawn anew. All others stay exactly the same."""
    above = sound >= high if high is not None else np.zeros(sound.shape, bool)
    below = sound <= -low if low is not None else np.zeros(sound.shape, bool)
    hop = size // 4
    pad = np.pad(sound, (size, size + hop))
    up, down = np.pad(above, (size, size + hop)), np.pad(below, (size, size + hop))
    window = np.sqrt(np.hanning(size + 1)[:-1])
    starts = np.arange(0, pad.size - size + 1, hop)
    hits = np.concatenate([[0], np.cumsum(up | down)])
    starts = starts[hits[starts + size] > hits[starts]]
    total, weight = np.zeros(pad.size), np.zeros(pad.size)
    for first in range(0, starts.size, BATCH):
        place = starts[first:first + BATCH, None] + np.arange(size)
        pieces = spade(pad[place] * window, up[place], down[place])
        np.add.at(total, place, pieces * window)
        np.add.at(weight, place, np.broadcast_to(window ** 2, place.shape))
    drawn = (total / np.maximum(weight, 1e-9))[size:size + sound.size]
    result = sound.copy()
    result[above] = np.maximum(drawn[above], sound[above])
    result[below] = np.minimum(drawn[below], sound[below])
    return result, above | below


def spade(piece, up, down):
    count, size = piece.shape
    wide, bins = 2 * size, size + 1
    piece = piece.astype(np.float32)
    level = np.linalg.norm(piece, axis=1) + 1e-9
    answer = piece.copy()
    active = np.arange(count)
    spectrum = fft.rfft(piece, wide, norm="ortho", workers=-1)
    rest = np.zeros_like(spectrum)
    for turn in range(1, ROUNDS + 1):
        moved = spectrum + rest
        size_of = moved.real ** 2 + moved.imag ** 2
        many = min(round(turn * (1 + turn / FASTER)), bins - 1)     # one more frequency each time, later several
        least = np.partition(size_of, bins - many, axis=1)[:, bins - many, None]
        sparse = np.where(size_of >= least, moved, 0)
        guess = fft.irfft(sparse - rest, wide, norm="ortho", workers=-1)[:, :size]
        guess = np.where(up, np.maximum(guess, piece), np.where(down, np.minimum(guess, piece), piece))
        spectrum = fft.rfft(guess, wide, norm="ortho", workers=-1)
        off = spectrum - sparse
        gap = np.sqrt(2 * (off.real ** 2 + off.imag ** 2).sum(axis=1))
        rest += off
        answer[active] = guess
        go = gap > DONE * level
        if not go.any():
            break
        if not go.all():
            active, piece, up, down, level, spectrum, rest = (v[go] for v in (active, piece, up, down, level, spectrum, rest))
    return answer


def repair(sound, rate, level=None):
    """All channels, as rows. Returns the new sound before any gain, and which samples were drawn anew."""
    size = 2 ** round(np.log2(FRAME * rate))
    rows, marks = [], []
    for row in sound.astype(np.float64):
        high, low = (level, level) if level else limits(row)
        row, mark = rebuild(row, high, low, size)
        rows.append(row)
        marks.append(mark)
    return np.array(rows), np.array(marks)


def declip(sound, rate, settings, out_dir):
    if sound.shape[1] < rate * 0.1:
        raise Stop("audio.too-short", "the recording is shorter than a tenth of a second", "choose a longer recording")
    if sound.shape[1] > LONGEST * rate:
        raise Stop("audio.too-long", f"the recording is longer than {LONGEST // 60} minutes", "split it first")
    limit = float(settings.get("limit", 0))
    new, cut = repair(sound, rate, 10 ** (limit / 20) if limit < 0 else None)
    share = float(cut.mean())
    if share > MOST:
        raise Stop("audio.too-damaged", f"{share:.0%} of the sound is at its limit, too much to rebuild",
                   "set a limit nearer to 0 if it is too low; sounds that are flat by design, such as a square wave, are not damaged")
    peak = float(np.abs(new).max())
    gain = min(1.0, PEAK / peak) if share or peak > 1 else 1.0
    out, notes = os.path.join(out_dir, "declipped.wav"), os.path.join(out_dir, "declip.json")
    soundfile.write(out, (new * gain).T, rate, subtype="PCM_24")
    edges = np.flatnonzero(np.diff(np.concatenate([[0], cut.any(axis=0).astype(np.int8), [0]])))
    report = {"rebuilt_samples": int(cut.sum()), "rebuilt_share": round(share, 6), "cut_peaks": len(edges) // 2,
              "first_seconds": round(edges[0] / rate, 3) if len(edges) else None,
              "last_seconds": round(edges[-1] / rate, 3) if len(edges) else None,
              "gain_db": round(20 * float(np.log10(gain)), 2)}
    with open(notes, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
    return {"audio": {"path": out, "format": "wav", "props": {"sample_rate": rate, "channels": len(new),
                                                              "duration": round(sound.shape[1] / rate, 3)}},
            "report": {"path": notes, "format": "json", "props": report}}
