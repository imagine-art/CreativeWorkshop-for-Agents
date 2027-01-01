"""Line two recordings up, score how different they sound part by part, and find the worst moments.

They are read twice: once at a low rate to see whether they belong together and how they are shifted, and once to score them.
"""
import json
import math
import os
from contextlib import closing

import numpy as np
from recording import Recording, Refusal, Stream
from zimtohrli import Pyohrli, mos_from_zimtohrli

RATE = 48000                    # what the scorer listens at
LOW = 8000                      # enough to line recordings up
PART = 10                       # seconds; the scorer gets much slower with length, and parts show where a problem is
SHIFT = 1                       # seconds that the copy can be earlier or later
SILENT = 1e-4                   # -80 dB
STEPS = 100                     # loudness values a second for recognising another speed
SAME = 0.3                      # how well the waves match: processed copies reach 0.37 and more, other recordings at most 0.23
LOOSE = 0.6                     # below this, the two may not belong together
CLEAR = 0.5                     # from here on, a side is surely the right way up or upside down
OTHER_SPEED = 0.0005            # from here on, a copy that gets out of step is refused
SAME_LOUDNESS = 0.8             # how well the ups and downs match: other parts of the same song reach 0.66


class Scorer:
    def __init__(self):
        self.tool = Pyohrli()

    def score(self, original, copy):
        """From 1 to 5 for one channel, or nothing if both are silent."""
        # The tool writes outside its memory when it gets a fraction of a second, and that kills the process.
        if len(original) != len(copy) or len(original) < RATE:
            raise ValueError("the scorer needs two sounds of the same length and of at least one second")
        if max(np.abs(original).max(), np.abs(copy).max()) < SILENT:
            return None
        if np.array_equal(original, copy):
            return 5.0
        return float(mos_from_zimtohrli(self.tool.distance(original, copy)))

    def lower_side(self, original, copy):
        """Left and right by themselves. A mono recording is compared with both sides of the other one."""
        sides = [(original[:, side % original.shape[1]], copy[:, side % copy.shape[1]])
                 for side in range(max(original.shape[1], copy.shape[1]))]
        if len(sides) == 2 and all(np.array_equal(a, b) for a, b in zip(*sides)):
            sides.pop()
        return min((score for a, b in sides if (score := self.score(a, b)) is not None), default=None)


def _matches(original, copy):
    """How well the original fits the copy at every place in it, from 0 to 1. The copy is longer by the places to try."""
    size, places = len(original), len(copy) - len(original) + 1
    points = 1 << (len(copy) - 1).bit_length()
    found = 0
    for side in range(max(original.shape[1], copy.shape[1])):
        a, b = original[:, side % original.shape[1]], copy[:, side % copy.shape[1]]
        # Either sign counts: a sound that is upside down sounds the same.
        found = found + np.abs(np.fft.irfft(np.fft.rfft(b, points) * np.conj(np.fft.rfft(a, points)), points)[:places])
    both = max(original.shape[1], copy.shape[1])
    energy = np.concatenate([[0], np.cumsum(np.square(copy.astype(np.float64)).mean(1))]) * both
    energy = np.maximum(energy[size:] - energy[:-size], 0)
    whole = np.square(original.astype(np.float64)).mean() * size * both
    return found / np.sqrt(whole * energy + (1e-6 * size) ** 2)


def _loudness(sound):
    """The square of the loudness, a hundred times a second."""
    size = LOW // STEPS
    return np.square(sound[:len(sound) // size * size].astype(np.float64)).mean(1).reshape(-1, size).mean(1)


def _ups_and_downs(loudness):
    level = np.sqrt(loudness)
    return np.log(level + 1e-3 * level.max() + 1e-9)


def _speed_by_loudness(original, copy):
    """(seconds of the copy for a second of the original, how well that matches, how well the same speed matches)"""
    start = int(np.argmax(original > SILENT ** 2))
    a, b = _ups_and_downs(original[start:start + 60 * STEPS]), _ups_and_downs(copy)
    a, b = a - a.mean(), b - b.mean()
    if len(a) < 3 * STEPS or not a.any():
        return 1, 0, 0
    points, reach = 1 << (len(a) + 2 * SHIFT * STEPS).bit_length(), np.arange(-SHIFT * STEPS, len(a) + SHIFT * STEPS)
    spectrum, results = np.conj(np.fft.rfft(a, points)), []
    for thousandths in range(900, 1101):
        ratio = thousandths / 1000
        moved = np.interp((start + reach) * ratio, np.arange(len(b)), b, 0, 0)
        fit = np.fft.irfft(np.fft.rfft(moved, points) * spectrum, points)[:2 * SHIFT * STEPS + 1].max()
        results.append((fit / math.sqrt(np.square(a).sum() * np.square(moved).sum() + 1e-9), ratio))
    best, ratio = max(results)
    return 1 if ratio in (0.9, 1.1) else ratio, best, results[100][0]      # the edge of the range is no real match


def _speed(loudness, first, fit):
    """Seconds of the copy for a second of the original. `first` is the first part with sound in both: where, original, copy."""
    ratio, best, same = _speed_by_loudness(*loudness)
    clear = fit < 0.6 and best > max(0.7, same + 0.05)
    if best <= 0.7:
        ratio = 1
    at, a, b = first
    reach, here = SHIFT * LOW, np.arange(len(b))
    places, results = at + here - reach, []
    for close in [1, *(ratio + step / 10000 for step in range(-20, 21))]:       # the waves tell the speed far more exactly
        moved = np.stack([np.interp(places * close - at + reach, here, side, 0, 0) for side in b.T], axis=1)
        results.append((float(_matches(a, moved).max()), close))
    best, close = max(results)
    return close if best > max(SAME, results[0][0] + 0.02) else ratio if clear else 1


def line_up(original, copy):
    """The shift in seconds at every 10 seconds of the original, the length of both, the drift, and whether they match only loosely.

    Refuses what does not belong together.
    """
    reach, size = SHIFT * LOW, PART * LOW
    shifts, fits, loudness, at, now, heard = [], [], ([], []), 0, None, None       # now: the last shift that was found
    with closing(Stream(original, LOW)) as first, closing(Stream(copy, LOW)) as second:
        while first.length is None or second.length is None or at < first.length:
            a, b = first.part(at, at + size), second.part(at - reach, at + size + reach)
            for values, sound in zip(loudness, (a, b[reach:-reach])):
                values.append(_loudness(sound))
            if min(np.abs(a).max(), np.abs(b).max()) >= SILENT:
                fit = _matches(a, b)
                # Music repeats itself, so stay with the last shift unless another one is clearly better.
                good = np.flatnonzero(fit >= 0.995 * fit.max())
                best = int(good[np.argmin(np.abs(good - reach - (now or 0)))]) - reach
                fits.append(float(fit.max()))
                if fits[-1] >= SAME and (now is None or fits[-1] > fit[now + reach] + 0.01):
                    now = best
                heard = heard or (at, a, b)
            shifts.append(now)
            at += size
        lengths = first.length / LOW, second.length / LOW
    for recording, length in zip((original, copy), lengths):
        if length < 1:
            raise Refusal("audio.too-short", f"{recording.name} lasts {length:.2f} seconds, which is too short to compare",
                          "use recordings of at least 1 second")
    loudness = [np.concatenate(values)[:int(length * STEPS)] for values, length in zip(loudness, lengths)]
    drift, fit = 0, 1
    if heard:
        fit = float(np.median(fits))
        drift = _speed(loudness, heard, fit) - 1 if fit < 0.99 else 0
        if abs(drift) >= OTHER_SPEED:
            raise Refusal("audio.different-speed", f"the copy runs about {abs(1 / (1 + drift) - 1) * 100:.1f}% {'faster' if drift < 0 else 'slower'} "
                          "than the original, so the two cannot be compared", "make the copy again at the same speed")
        if fit < SAME and _speed_by_loudness(*loudness)[2] < SAME_LOUDNESS:
            raise Refusal("audio.different-recordings", "these do not seem to be the same recording, or one starts more than "
                          f"{SHIFT} second later than the other", "choose the original of this copy, or cut both to the same start")
    start = next((shift for shift in shifts if shift is not None), 0)       # a silent beginning has the shift of what follows
    return [(start if shift is None else shift) / LOW for shift in shifts], lengths, drift, fit < LOOSE and not drift


def _exact(original, copy, margin):
    """The copy moved to the sample where it fits best, given with `margin` extra samples on both sides."""
    if np.array_equal(original, copy[margin:-margin]) or min(np.abs(original).max(), np.abs(copy).max()) < SILENT:
        return copy[margin:-margin], 0
    fit = _matches(original, copy)
    good = np.flatnonzero(fit >= 0.9999 * fit.max())
    place = int(good[np.argmin(np.abs(good - margin))]) if fit.max() >= SAME else margin
    return copy[place:place + len(original)], place - margin


def _bad_seconds(scorer, start, original, copy, score):
    """The worst second of a part, with the seconds around it that are about as bad."""
    last = len(original) - RATE
    places = [*range(0, last, RATE), last]
    scores = [scorer.lower_side(original[at:at + RATE], copy[at:at + RATE]) for at in places]
    scores = [5.0 if value is None else value for value in scores]
    first = end = int(np.argmin(scores))
    limit = (scores[first] + score) / 2
    lowest = scores[first]
    while first and scores[first - 1] < limit:
        first -= 1
    while end + 1 < len(places) and scores[end + 1] < limit:
        end += 1
    return {"start": round(start + places[first] / RATE, 2), "end": round(start + places[end] / RATE + 1, 2), "score": round(lowest, 2)}


def _spread(sound):
    """(energy of each side, energy of what differs between the sides)"""
    sound = sound.astype(np.float64)
    left, right = sound[:, 0], sound[:, -1]
    return np.array([np.square(left).sum(), np.square(right).sum(), np.square(left - right).sum() / 2])


def _products(original, copy):
    """For left and right: the sound of both multiplied, and the energy of each, to tell how well they match and with which sign."""
    return np.array([[np.dot(a, b), np.dot(a, a), np.dot(b, b)] for side in (0, -1)
                     for a, b in [(original[:, side].astype(np.float64), copy[:, side].astype(np.float64))]])


def _one_side_flipped(products, copy_spread, samples):
    """Whether one side of the copy is upside down and the other is not, or nothing if that cannot be told."""
    both, energy, copy_energy = products.T
    if min(energy.min(), copy_energy.min()) <= samples * SILENT ** 2:
        return None
    signs = both / np.sqrt(energy * copy_energy)
    if np.abs(signs).min() < CLEAR:
        return None
    left, right, width = copy_spread
    in_step = ((left + right) / 2 - width) / math.sqrt(left * right)        # near 1 when mono playback loses nothing
    return bool(signs.min() < 0 < signs.max() and in_step < CLEAR)


def _flipped_note(seconds):
    """What to say about (start, whether one side is upside down) for every second, or nothing."""
    flipped = [start for start, answer in seconds if answer]
    if not flipped:
        return None
    where = ""
    if len(flipped) <= 0.9 * sum(answer is not None for _, answer in seconds):
        ranges, ended = [], True
        for start, answer in seconds:
            if answer and not ended and start - ranges[-1][1] < 2.5:    # a pause of up to 2 seconds does not end a stretch
                ranges[-1][1] = start + 1
            elif answer:
                ranges.append([start, start + 1])
            if answer is not None:
                ended = not answer
        ranges.sort(key=lambda stretch: (stretch[0] - stretch[1], stretch[0]))
        named = [f"from {round(start, 1):g} to {round(end, 1):g}" for start, end in ranges[:3]]
        where = " " + " and ".join([", ".join(named[:-1]), named[-1]] if named[1:] else named) + " seconds"
        if (more := len(ranges) - 3) > 0:
            where += f", and in {more} more place{'s' if more > 1 else ''}"
    return (f"One side of the copy is upside down against the other{where}. The score does not count that, but the sound can "
            "partly or fully disappear when it is played in mono, such as on a phone.")


def _notes(original, copy, shifts, drift, loose, flipped, missing, extra, loudness, spread, heard):
    notes = ["The score is a computer's guide to what people hear, not a listening test."]
    if not heard:
        notes.append("Both recordings are silent in the part that was compared.")
    (left, right, width), (copy_left, copy_right, copy_width) = spread
    if left + right and not copy_left + copy_right:
        notes.append("The copy is silent, but the original is not.")
    elif copy_left + copy_right and not left + right:
        notes.append("The original is silent, but the copy is not.")
    elif heard:
        for side, energy, whole, now, all_now in (("left", left, left + right, copy_left, copy_left + copy_right),
                                                  ("right", right, left + right, copy_right, copy_left + copy_right)):
            if copy.channels == 2 and energy > 0.01 * whole and now < 1e-5 * all_now:
                notes.append(f"The {side} side of the copy is silent.")
        if width > 0.001 * (left + right) and copy_width * (left + right) < 0.01 * width * (copy_left + copy_right):
            notes.append("The original is in stereo, but the copy has the same sound on both sides.")
    if flipped:
        notes.append(flipped)
    if loudness is not None and abs(loudness) >= 1:
        notes.append(f"The copy is {abs(loudness):.1f} dB {'louder' if loudness > 0 else 'quieter'}. "
                     + ("The score hardly counts that." if abs(loudness) <= 6 else "A change of volume this big lowers the score by itself."))
    if drift or max(shifts) - min(shifts) > 0.005:
        notes.append(f"The copy does not stay in step with the original: "
                     + (f"it gets {abs(drift) * 60000:.0f} thousandths of a second {'later' if drift > 0 else 'earlier'} every minute. " if drift
                        else f"its shift lies between {min(shifts):.3f} and {max(shifts):.3f} seconds. ")
                     + "Every part was lined up by itself.")
    if loose:
        notes.append("The two match only loosely. Check that this is the original of this copy.")
    if missing >= 0.1:
        notes.append(f"{missing:.1f} seconds of the original are missing from the copy. Only the part that both have was compared.")
    if extra >= 0.1:
        notes.append(f"The copy has {extra:.1f} seconds that the original does not have. They were not compared.")
    if original.surround or copy.surround:
        notes.append("Surround sound was mixed to stereo first.")
    return notes


def compare(copy_path, original_path, settings, out_dir):
    most = int(settings.get("worst_moments", 5))
    copy, original = Recording(copy_path, "the copy"), Recording(original_path, "the original")
    shifts, (length, copy_length), drift, loose = line_up(original, copy)
    begin, end = max(0, -shifts[0]), min(length, copy_length - shifts[-1])
    if end - begin < 1:
        raise Refusal("audio.too-short", "the two recordings share less than 1 second", "use longer recordings")
    begin, end, margin = math.ceil(begin * RATE), math.floor(end * RATE), RATE // 100
    starts = list(range(begin, end, PART * RATE))
    if len(starts) > 1 and end - starts[-1] < RATE:         # too short for the scorer, so the part before it gets longer
        starts.pop()
    scorer, parts, worst, exact = Scorer(), [], [], []
    spread, products, seconds_flipped = np.zeros((2, 3)), np.zeros((2, 3)), []
    with closing(Stream(original, RATE)) as first, closing(Stream(copy, RATE)) as second:
        for start, stop in zip(starts, [*starts[1:], end]):
            shift = round(shifts[min(start // (PART * RATE), len(shifts) - 1)] * RATE)
            a = first.part(start, stop)
            b, fine = _exact(a, second.part(start + shift - margin, stop + shift + margin), margin)
            score = scorer.lower_side(a, b)
            spread += [_spread(a), _spread(b)]
            products += _products(a, b)
            for at in range(0, len(a) - RATE + 1, RATE):
                one, other = a[at:at + RATE], b[at:at + RATE]
                seconds_flipped.append(((start + at) / RATE, _one_side_flipped(_products(one, other), _spread(other), RATE)))
            parts.append({"start": round(start / RATE, 2), "end": round(stop / RATE, 2),
                          "score": 5.0 if score is None else round(score, 2), "silent": score is None})
            if score is not None:
                exact.append((shift + fine) / RATE)
                if score < 4.995:
                    worst = sorted([*worst, (score, start / RATE, a, b)], key=lambda part: part[:2])[:most]
    heard = [part for part in parts if not part["silent"]]
    seconds = sum(part["end"] - part["start"] for part in heard)
    exact = exact or [shifts[0]]
    energy, copy_energy = spread[:, :2].sum(1)
    audible = [value / (2 * (end - begin)) > SILENT ** 2 / 100 for value in (energy, copy_energy)]
    loudness = round(10 * math.log10(copy_energy / energy), 1) + 0.0 if all(audible) else None
    both, *energies = products.T
    # Lining up hears nothing above 4 kHz, so what it finds loose has to be loose in the full sound as well.
    loose = loose and np.abs(both).sum() < LOOSE * math.sqrt(energies[0].sum() * energies[1].sum())
    missing = max(0, -shifts[0]) + max(0, length - (copy_length - shifts[-1]))
    extra = max(0, shifts[0]) + max(0, copy_length - shifts[-1] - length)
    report = {
        "score": round(sum(part["score"] * (part["end"] - part["start"]) for part in heard) / seconds, 2) if heard else 5.0,
        "worst_score": min((part["score"] for part in heard), default=5.0),
        "worst_moments": [_bad_seconds(scorer, start, a, b, score) for score, start, a, b in worst],
        "parts": parts,
        "shift_seconds": round(exact[0], 4) + 0.0,
        "loudness_difference_db": loudness,
        "seconds_compared": round((end - begin) / RATE, 2),
        "seconds_missing": round(missing, 2),
        "seconds_extra": round(extra, 2),
        "notes": _notes(original, copy, exact, drift, loose, _flipped_note(seconds_flipped), missing, extra, loudness, spread, heard)}
    out = os.path.join(out_dir, "comparison.json")
    with open(out, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
    return {"path": out, "format": "json", "props": {name: report[name] for name in (
        "score", "worst_score", "shift_seconds", "loudness_difference_db", "seconds_compared")}}
