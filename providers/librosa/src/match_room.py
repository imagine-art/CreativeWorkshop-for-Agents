"""Make a clean line sound recorded in the room of another recording.

A studio line laid over a scene recorded on location gives itself away: it has no echo, it is
too close, too bright and too quiet between the words. This module reads four things from a
stretch of speech recorded in the scene and gives them to the clean line:

echo       How long the room rings. When a speaker stops, the level falls in a straight line
           (in decibels), and its slope is the room's decay time. Every such fall is fitted, per
           octave, and the middle one is kept.
distance   How much of the sound is echo. In those same falls only echo is left, so its level
           against the speech before it says how far the microphone stood.
tone       The long-term balance of the speech, in broad bands.
noise      What is left in the pauses, per frequency.

The echo is then built from seeded noise that fades at the measured rate in every octave. The
falls of near speech look faster than the room really is, so the same two measurements are
taken from a known test signal played in the built room, and the room is corrected until the
test signal measures what the recording measured.
"""

import numpy as np
from scipy import signal

RATE = 24000                 # the recording is measured at this rate
HOP = 0.005                  # one level reading every 5 ms
OCTAVES = (125, 250, 500, 1000, 2000, 4000, 8000)
MEASURED = (1000, 2000, 4000)   # lower octaves hold the pitch of the voice, not free falls
SHAPE = {125: 1.2, 250: 1.12, 500: 1.05, 8000: 0.8}  # how other octaves usually follow
MIN_SECONDS = 3.0
MIN_FALLS = 4
DRY_SECONDS = 0.29           # speech itself falls this fast: a shorter echo cannot be told apart
LONGEST = 3.5
MAX_MINUTES = 30
# Direct sound over echo, in decibels. With more echo than the first, falls no longer change.
SHARES = (-2.0, 1.0, 4.0, 7.0, 10.0, 14.0)
TONE_BOOST, TONE_CUT = 9.0, 24.0


class Stop(Exception):
    def __init__(self, code, message, fix):
        super().__init__(message)
        self.code, self.message, self.fix = code, message, fix


def octave(x, centre, rate):
    low, high = centre / 2 ** 0.5, min(centre * 2 ** 0.5, rate / 2 * 0.98)
    return signal.sosfiltfilt(signal.butter(3, [low, high], "band", fs=rate, output="sos"), x)


def levels(x, centre, rate=RATE):
    """The energy of one octave, one reading per HOP."""
    hop = int(round(HOP * rate))
    count = len(x) // hop
    energy = (octave(x, centre, rate)[:count * hop].reshape(count, hop) ** 2).mean(1)
    window = np.hanning(7)[1:-1]
    return np.convolve(energy, window / window.sum(), "same")


def falls(energy, noise):
    """Every stretch where the level falls freely: [(start, end)], and the level in decibels."""
    level = 10 * np.log10(np.maximum(energy - noise, noise * 0.05) + 1e-15)
    floor = 10 * np.log10(noise + 1e-15) + 6
    smooth = np.convolve(level, np.ones(5) / 5, "same")
    found, i, n = [], 0, len(smooth)
    while i < n - 3:
        if smooth[i + 1] >= smooth[i] or smooth[i] < floor + 10:
            i += 1
            continue
        j, low = i, smooth[i]
        while j + 1 < n and smooth[j + 1] < low + 1 and smooth[j + 1] > floor:
            j += 1
            low = min(low, smooth[j])
        if (j - i) * HOP >= 0.06 and smooth[i] - smooth[j] >= 8:
            found.append((i, j))
        i = max(j, i + 1)
    return found, level


def decay_times(found, level):
    """Seconds to fall 60 dB, for every fall that is a straight line."""
    times = []
    for i, j in found:
        start = i + int(np.argmax(level[i:j + 1] < level[i] - 3))
        y = level[start:j + 1]
        if len(y) < 10:
            continue
        t = np.arange(len(y)) * HOP
        slope, base = np.polyfit(t, y, 1)
        spread = ((y - y.mean()) ** 2).sum()
        if slope < 0 and ((y - slope * t - base) ** 2).sum() < 0.2 * spread:
            times.append(-60 / slope)
    return np.array(times)


def echo_share(energy, noise, found, seconds):
    """How far the direct sound stands above the echo, in decibels.

    The echo is modelled as the past direct sound, faded at `seconds`. Its gain is the one that
    explains the last third of the falls, where nobody is speaking any more.
    """
    energy = np.maximum(energy - noise, 0)
    keep = 10 ** (-6 * HOP / seconds)
    gain = 1.0
    for _ in range(12):
        past = signal.lfilter([0, 1 - keep], [1, (1 - keep) * gain - keep], energy)
        ratios = [np.median(energy[(i + 2 * j) // 3:j + 1]
                            / np.maximum(past[(i + 2 * j) // 3:j + 1], 1e-20))
                  for i, j in found]
        new = float(np.clip(np.percentile(ratios, 35), 1e-3, 30))
        done = abs(np.log(new / gain)) < 0.02
        gain = (gain * new) ** 0.5
        if done:
            break
    return -10 * np.log10(gain)


def measure(x, rate=RATE):
    """{octave: (decay seconds, direct over echo in dB, number of falls)} of a stretch of speech."""
    out = {}
    for centre in MEASURED:
        if centre * 2 ** 0.5 > rate / 2:
            continue
        energy = levels(x, centre, rate)
        noise = np.percentile(energy, 2) + 1e-14
        found, level = falls(energy, noise)
        times = decay_times(found, level)
        if len(times) >= MIN_FALLS:
            seconds = float(np.median(times))
            out[centre] = (seconds, echo_share(energy, noise, found, seconds), len(times))
    return out


def held_tones(x, rate=RATE):
    """The share of the sound that stays on one exact pitch for a third of a second.

    Voices slide all the time; instruments hold their notes. This is what tells music apart.
    """
    _, times, spec = signal.stft(x, rate, nperseg=2048, noverlap=2048 - 480, boundary=None)
    low, high = int(200 * 2048 / rate), int(4000 * 2048 / rate)
    power = np.abs(spec[low:high]) ** 2
    if power.shape[1] < 40:
        return 0.0
    around = signal.fftconvolve(power, np.ones((25, 1)) / 25, "same") + 1e-12
    peak = (power > np.roll(power, 1, 0)) & (power >= np.roll(power, -1, 0)) & (power > 5 * around)
    run = np.zeros(peak.shape[0], int)
    held = np.zeros(peak.shape, bool)
    need = int(round(0.33 * rate / 480))
    for t in range(peak.shape[1]):
        near = np.maximum(run, 0)
        run = np.where(peak[:, t], near + 1, 0)
        for b in np.flatnonzero(run >= need):
            held[b, t - need + 1:t + 1] = True
    loud = power.sum(0) > np.percentile(power.sum(0), 95) * 0.01
    wide = signal.fftconvolve(held.astype(float), np.ones((3, 1)), "same") > 0.5
    return float((power * wide)[:, loud].sum() / power[:, loud].sum())


def test_signal(seconds=14.0):
    """Bursts of noise with the timing of speech: short syllables, and pauses between phrases."""
    rng = np.random.default_rng(7)
    out = np.zeros(int(seconds * RATE))
    at, phrase = 0.05, 0
    while at < seconds - 0.8:
        length = rng.uniform(0.09, 0.22)
        n = int((length + 0.12) * RATE)
        t = np.arange(n) / RATE
        shape = np.minimum(t / 0.015, 1) * np.where(t < length, 1, np.exp(-(t - length) / 0.014))
        start = int(at * RATE)
        burst = rng.normal(size=n) * shape * 10 ** (rng.uniform(-8, 0) / 20)
        out[start:start + n] += burst[:len(out) - start]
        phrase += 1
        at += length + (rng.uniform(0.35, 0.75) if phrase % 5 == 0 else rng.uniform(0.02, 0.09))
    return out + rng.normal(size=len(out)) * 1e-4


def build_room(seconds, share, rate, seed=0):
    """An impulse response: the direct sound, then noise that fades at its own rate per octave.

    seconds and share are given for the octaves in MEASURED that could be read; the others follow.
    """
    middle = seconds.get(1000) or next(iter(seconds.values()))
    length = int(min(1.2 * 1.2 * max(seconds.values()), LONGEST) * rate) + 1
    noise = np.random.default_rng(seed).normal(size=length + rate // 5)
    t = np.arange(length) / rate
    level = float(np.mean(list(share.values())))
    room = np.zeros(length)
    for centre in OCTAVES:
        if centre / 2 ** 0.5 > rate / 2 * 0.9:
            continue
        nearest = min(seconds, key=lambda c: abs(np.log2(c / centre)))
        fall = seconds.get(centre) or SHAPE.get(centre, 1.0) * (
            middle if centre < 1000 else seconds[nearest])
        tail = octave(noise, centre, rate)[rate // 10:rate // 10 + length] * 10 ** (-3 * t / fall)
        tail[:int(0.003 * rate)] = 0
        # The same echo in every octave, against what the direct click holds there.
        click = np.zeros(rate // 5)
        click[rate // 10] = 1
        direct = (octave(click, centre, rate) ** 2).sum()
        room += tail * (direct * 10 ** (-share.get(centre, level) / 10) / (tail ** 2).sum()) ** 0.5
    room[0] += 1.0
    fade = int(0.05 * length)
    room[-fade:] *= np.linspace(1, 0, fade)
    return room


def fit_room(wanted):
    """Decay times and the echo share whose room makes the test signal measure `wanted`."""
    test = test_signal()

    def hear(seconds, share):
        room = build_room(seconds, {c: share for c in seconds}, RATE, 1)
        return measure(signal.fftconvolve(test, room)[:len(test)])

    seconds = {c: v[0] for c, v in wanted.items()}
    aim = float(np.mean([v[1] for v in wanted.values()]))
    share = 4.0
    for _ in range(2):
        for _ in range(3):
            got = hear(seconds, share)
            for c in set(wanted) & set(got):
                seconds[c] = float(np.clip(seconds[c] * (wanted[c][0] / got[c][0]) ** 0.8,
                                           0.12, min(LONGEST, 1.8 * wanted[c][0])))
        # The same rooms with the microphone at known distances, and where the recording lies
        # between them. A share for each octave would be read from too few falls to be honest.
        readings = []
        for known in SHARES:
            got = hear(seconds, known)
            readings.append(np.mean([v[1] for v in got.values()]) if got else np.nan)
        readings = np.array(readings)
        heard = np.isfinite(readings)
        if heard.any():
            rising = np.maximum.accumulate(readings[heard]) + np.arange(heard.sum()) * 1e-6
            share = float(np.interp(aim, rising, np.array(SHARES)[heard]))
    return seconds, {c: share for c in seconds}


def spectrum(x, rate, reading, size=2048):
    """Energy per hertz: the sum over all frequencies times their step is the mean square."""
    x = np.pad(x, (0, max(0, size * 2 - len(x))), "wrap")
    window = np.hanning(size + 1)[:-1]
    _, _, spec = signal.stft(x, rate, window, size, size // 2, boundary=None)
    power = reading(np.abs(spec) ** 2)
    return power * window.sum() ** 2 / (window ** 2).sum() / (rate / 2)


def pauses_spectrum(x, rate):
    """The background: the mean of the quietest moments, where the echo has faded the most."""
    def quietest(power):
        order = np.argsort(np.log(power + 1e-20).mean(0))
        moments = power[:, order[:max(4, len(order) // 50)]].mean(1)
        # Speech that never pauses still leaves gaps at single frequencies. In steady noise
        # 3 in 100 readings lie under 0.0305 times the mean.
        return np.minimum(moments, np.percentile(power, 3, axis=1) / 0.0305)

    low = spectrum(x, rate, quietest)
    return np.convolve(np.pad(low, 4, "edge"), np.ones(9) / 9, "valid")


def at_rate(density, rate, new_rate):
    """The same energy per hertz, read at the frequencies of another sample rate."""
    return np.interp(np.linspace(0, new_rate / 2, len(density)),
                     np.linspace(0, rate / 2, len(density)), density, right=0.0)


def mean_square(density, rate):
    return float(density.mean() * rate / 2)


def shaped_noise(density, length, rate, seed):
    """Seeded noise with the given energy per hertz."""
    size = 2 * (len(density) - 1)
    taps = np.roll(np.fft.irfft(np.sqrt(density), size), size // 2) * np.hanning(size)
    white = np.random.default_rng(seed + 100).normal(size=length + size)
    made = signal.fftconvolve(white, taps, "same")[size // 2:size // 2 + length]
    have = float((made ** 2).mean())
    return made * (mean_square(density, rate) / have) ** 0.5 if have > 0 else made


def speaking(x, rate):
    """The readings that hold speech, and the speech level (mean energy over them)."""
    hop = int(round(0.02 * rate))
    count = len(x) // hop
    energy = (x[:count * hop].reshape(count, hop) ** 2).mean(1)
    on = energy > np.percentile(energy, 95) * 10 ** -2.5
    return np.repeat(on, hop), float(energy[on].mean()) if on.any() else 0.0


def balance(x, rate, background=None):
    """Energy in half-octave bands of the speaking parts, in decibels around their mean."""
    on, _ = speaking(x, rate)
    spoken = x[:len(on)][on]
    power = spectrum(spoken, rate, lambda p: p.mean(1))
    if background is not None:
        power = np.maximum(power - background, power * 0.03)
    freqs = np.linspace(0, rate / 2, len(power))
    centres = 125 * 2 ** (np.arange(0, 14) / 2)
    centres = centres[centres * 2 ** 0.25 < rate / 2 * 0.95]
    bands = [10 * np.log10(power[(freqs >= c / 2 ** 0.35) & (freqs < c * 2 ** 0.35)].sum() + 1e-20)
             for c in centres]
    return centres, np.array(bands)


def tone_filter(wanted, have, centres, amount, rate, size=1025):
    """A linear-phase filter that moves one balance towards another, in broad gentle strokes."""
    change = wanted - have
    change = change - np.average(change, weights=(centres > 300) & (centres < 3000))
    change = np.convolve(np.pad(change, 1, "edge"), [0.25, 0.5, 0.25], "valid")
    change = np.clip(change, -TONE_CUT, TONE_BOOST) * amount
    grid = np.linspace(0, rate / 2, 513)
    gain = np.interp(np.log2(np.maximum(grid, 20)), np.log2(centres), change)
    return signal.firwin2(size, grid / (rate / 2), 10 ** (gain / 20)), change


def match(line, line_rate, reference, reference_rate, echo=1.0, distance=1.0, tone=1.0,
          room_noise=1.0, loudness="line", ring_out=True, seed=0):
    """line: [channels][samples]. Returns (sound with the same rate, what was measured)."""
    import soxr

    mono = np.mean(reference, axis=0)
    heard = soxr.resample(mono, reference_rate, RATE) if reference_rate != RATE else mono
    useful = min(reference_rate, RATE)
    if len(heard) < MIN_SECONDS * RATE:
        raise Stop("reference.too_short",
                   f"the recording of the room holds {len(heard) / RATE:.1f} seconds",
                   f"give at least {MIN_SECONDS:g} seconds of someone speaking there, "
                   "with a few pauses")
    if np.abs(heard).max() < 1e-4:
        raise Stop("reference.silent", "the recording of the room is silent",
                   "give a stretch where someone speaks")
    if held_tones(heard) > 0.35:
        raise Stop("reference.music", "the recording of the room holds music or a steady tone",
                   "pick a stretch with only speech with reference_start, or separate the voice "
                   "first with audio.separate.vocals")
    found = {c: v for c, v in measure(heard).items() if c * 2 ** 0.5 <= useful / 2}
    if not found:
        raise Stop("reference.no_pauses",
                   "nobody stops speaking long enough in the recording to hear the room ring",
                   "give a longer stretch, or one with pauses between the sentences")
    if np.abs(line).max() < 1e-5:
        raise Stop("audio.silent", "the line is silent", "give a recording with speech in it")

    line = np.atleast_2d(line).astype(float)
    dry = float(np.median([v[0] for v in found.values()])) < DRY_SECONDS
    report = {"room": {"echo_seconds": None if dry else round(float(np.median(
        [v[0] for v in found.values()])), 2), "falls_heard": int(sum(v[2] for v in found.values()))}}
    wet = line
    if not dry and echo > 0:
        seconds, share = fit_room(found)
        report["room"]["echo_seconds"] = round(float(np.median(list(seconds.values()))), 2)
        report["room"]["direct_over_echo_db"] = round(float(np.mean(list(share.values()))), 1)
        seconds = {c: float(np.clip(v * echo, 0.05, LONGEST)) for c, v in seconds.items()}
        share = {c: v - 20 * np.log10(distance) for c, v in share.items()}
        room = build_room(seconds, share, line_rate, seed)
        wet = np.array([signal.fftconvolve(c, room) for c in line])

    background = pauses_spectrum(mono, reference_rate)
    centres, wanted = balance(mono, reference_rate, background)
    own, have = balance(wet.mean(0), line_rate)
    shared = min(len(centres), len(own))
    taps, change = tone_filter(wanted[:shared], have[:shared], centres[:shared], tone, line_rate)
    if tone > 0:
        half = len(taps) // 2
        wet = np.array([signal.fftconvolve(c, taps)[half:half + wet.shape[1]] for c in wet])
    report["tone_change_db"] = {str(int(round(c))): round(float(d), 1)
                                for c, d in zip(centres, change)}

    # Loudness of the speech, then the background as far under it as in the recording.
    _, target = speaking(line.mean(0) if loudness == "line" else mono,
                         line_rate if loudness == "line" else reference_rate)
    _, now = speaking(wet.mean(0), line_rate)
    wet = wet * (target / now) ** 0.5
    if not ring_out:
        wet = wet[:, :line.shape[1]]
    # The echo between the words is background too, and the line has its own by now: only what
    # is still missing is added.
    _, spoken = speaking(mono, reference_rate)
    wanted_background = at_rate(background, reference_rate, line_rate) * target / spoken
    on = np.flatnonzero(speaking(wet.mean(0), line_rate)[0])
    between = wet.mean(0)[on[0]:on[-1] + 1]
    missing = np.maximum(wanted_background - pauses_spectrum(between, line_rate), 0)
    if mean_square(missing, line_rate) < 0.1 * mean_square(wanted_background, line_rate):
        missing = missing * 0
    level = mean_square(missing, line_rate) / target
    report["room"]["noise_under_speech_db"] = round(float(-10 * np.log10(level)), 1) if level else None
    if room_noise > 0 and level:
        wet = wet + shaped_noise(missing, wet.shape[1], line_rate, seed) * room_noise
    peak = np.abs(wet).max()
    if peak > 0.98:
        wet = wet * 0.98 / peak
        report["turned_down_db"] = round(float(20 * np.log10(peak / 0.98)), 1)
    return wet, report



def deliver(inputs, settings, out_dir, read):
    """Read both files, match them, and write the sound and the report."""
    import json
    import os

    import soundfile

    try:
        line, rate = read(inputs["audio"]["path"], out_dir)
    except ValueError as exc:
        raise Stop("audio.unreadable", f"the line can not be read: {exc}",
                   "give a sound file, or a video with sound") from exc
    line = np.atleast_2d(line)
    if line.shape[1] > MAX_MINUTES * 60 * rate:
        raise Stop("audio.too_long", f"the line is longer than {MAX_MINUTES} minutes",
                   "cut it into parts with audio.edit.trim")
    try:
        reference, reference_rate = read(inputs["reference"]["path"], out_dir)
    except ValueError as exc:
        raise Stop("reference.unreadable", f"the recording of the room has no sound: {exc}",
                   "give a sound file, or a video with sound") from exc
    reference = np.atleast_2d(reference)
    start = float(settings.get("reference_start", 0))
    seconds = reference.shape[1] / reference_rate
    if start >= seconds:
        raise Stop("setting.invalid", f"reference_start is {start:g}, but the recording of the "
                   f"room ends at {seconds:.1f} seconds", "choose an earlier start")
    first = int(start * reference_rate)
    last = first + int(float(settings.get("reference_length", 60)) * reference_rate)
    reference = reference[:, first:last]
    made, report = match(line, rate, reference, reference_rate,
                         echo=float(settings.get("echo", 1)),
                         distance=float(settings.get("distance", 1)),
                         tone=float(settings.get("tone", 1)),
                         room_noise=float(settings.get("room_noise", 1)),
                         loudness=str(settings.get("loudness", "line")),
                         ring_out=bool(settings.get("ring_out", True)))
    report["listened_to_seconds"] = [round(start, 2),
                                     round(start + reference.shape[1] / reference_rate, 2)]
    sound = os.path.join(out_dir, "matched.wav")
    soundfile.write(sound, made.T, int(rate), subtype="PCM_24")
    listing = os.path.join(out_dir, "report.json")
    with open(listing, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return {"audio": {"path": sound, "format": "wav",
                      "props": {"duration": round(made.shape[1] / rate, 3), "sample_rate": int(rate),
                                "channels": made.shape[0], "format": "wav"}},
            "report": {"path": listing, "format": "json", "props": dict(report["room"])}}
