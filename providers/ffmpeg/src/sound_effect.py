"""Sound effects for edits, made from nothing but filtered noise, sine sweeps and envelopes.

Every sound is written in two channels: what both speakers share, and a side signal that only makes it wider.
"""
import array
import math
import os
import random
import sys
import wave

KINDS = ("whoosh", "riser", "impact", "sub-drop", "click", "swell", "reverse-cymbal")
STEP = 32               # samples between two updates of a moving filter: 0.7 ms, too short to hear as steps
CEILING = 10 ** (-1.2 / 20)     # the loudest a sample gets, just under -1 dBFS
METAL = (1.0, 1.342, 1.2312, 1.6532, 1.9523, 2.1523, 2.6314, 3.0127)      # uneven partials sound like metal, even ones like a note


def _glide(a, b, x):
    """From one frequency to another in equal musical steps."""
    return a * (b / a) ** min(1.0, max(0.0, x))


def _bell(x, peak):
    """0 at both ends and 1 at `peak`, without corners."""
    x = x / peak if x < peak else (1 - x) / (1 - peak)
    return math.sin(math.pi / 2 * min(1.0, max(0.0, x))) ** 2


def _noise(rng, count):
    draw = rng.random
    return [2.0 * draw() - 1.0 for _ in range(count)]


def _filtered(samples, rate, cutoff, resonance, mode):
    """A state variable filter whose frequency may move: `cutoff` gives Hz for a position from 0 to 1."""
    low = band = 0.0
    out, count = [0.0] * len(samples), len(samples)
    damping = 1.0 / resonance
    for start in range(0, count, STEP):
        g = math.tan(math.pi * min(rate * 0.45, max(10.0, cutoff(start / count))) / rate)
        a1 = 1.0 / (1.0 + g * (g + damping))
        a2 = g * a1
        a3 = g * a2
        for i in range(start, min(count, start + STEP)):
            x = samples[i]
            v3 = x - low
            v1 = a1 * band + a2 * v3
            v2 = low + a2 * band + a3 * v3
            band, low = 2.0 * v1 - band, 2.0 * v2 - low
            out[i] = v2 if mode == "low" else v1 * damping if mode == "band" else x - damping * v1 - v2
    return out


def _shaped(samples, level):
    """Samples under a volume curve that is given for a position from 0 to 1."""
    count, out = len(samples), []
    for start in range(0, count, STEP):
        now, then = level(start / count), level(min(1.0, (start + STEP) / count))
        slope = (then - now) / STEP
        out += [x * (now + slope * n) for n, x in enumerate(samples[start:start + STEP])]
    return out


def _sweep(rate, count, frequency, level):
    """A sine whose frequency and volume both follow a position from 0 to 1."""
    out, phase = [], 0.0
    for start in range(0, count, STEP):
        now, then = level(start / count), level(min(1.0, (start + STEP) / count))
        slope, turn = (then - now) / STEP, math.tau * frequency(start / count) / rate
        for n in range(min(STEP, count - start)):
            out.append(math.sin(phase) * (now + slope * n))
            phase = (phase + turn) % math.tau
    return out


def _mixed(*parts):
    return [sum(column) for column in zip(*parts)]


def _whoosh(rate, count, tone, rng):
    """Air that passes by: the noise band climbs to the loudest moment and falls away after it."""
    low, high, peak = _glide(160, 500, tone), _glide(1400, 7000, tone), 0.45

    def cutoff(x):
        return _glide(low, high, _bell(x, peak))

    def air():
        body = _filtered(_noise(rng, count), rate, cutoff, 1.6, "band")
        return _shaped(_filtered(body, rate, lambda x: cutoff(x) * 2.5, 0.7, "low"), lambda x: _bell(x, peak) ** 1.5)
    return air(), air()


def _riser(rate, count, tone, rng):
    """Tension that keeps climbing to the last moment: noise that opens up over a tone that rises two octaves."""
    base = _glide(90, 330, tone)

    def level(x):
        return 0.03 + 0.97 * x ** 2.2

    def air():
        return _shaped(_filtered(_noise(rng, count), rate, lambda x: _glide(300, 9000, x * (0.6 + 0.4 * tone)), 2.0, "band"), level)
    tones = [_sweep(rate, count, lambda x, k=k: base * k * 4 ** x, lambda x, v=v: v * level(x)) for k, v in ((1, 0.22), (1.006, 0.22), (2.003, 0.1))]
    return _mixed(air(), *tones), air()


def _impact(rate, count, tone, rng):
    """A hit: a hard crack, a body that drops in pitch, and the rumble of a large dark room behind it."""
    seconds = count / rate
    top, bottom = _glide(110, 260, tone), _glide(32, 62, tone)

    def fall(speed):
        return lambda x: math.exp(-x * seconds * speed)

    body = _sweep(rate, count, lambda x: bottom + (top - bottom) * math.exp(-x * seconds * 8), fall(max(2.2, 4.5 / seconds)))
    body = [math.tanh(1.8 * v) / math.tanh(1.8) for v in body]
    crack = _shaped(_filtered(_noise(rng, count), rate, lambda x: _glide(1800, 6000, tone), 0.8, "band"), fall(45))

    def room():
        air = _noise(rng, count)
        rumble = _shaped(_filtered(air, rate, lambda x: _glide(420 + 700 * tone, 70, x ** 0.5), 0.9, "low"), fall(max(1.2, 4.5 / seconds)))
        hall = _shaped(_filtered(air, rate, lambda x: _glide(2600 + 2500 * tone, 300, x ** 0.4), 0.7, "low"), fall(max(2.4, 6 / seconds)))
        return [4.2 * a + b for a, b in zip(rumble, hall)]
    return _mixed(body, [0.4 * v for v in crack], room()), room()


def _sub_drop(rate, count, tone, rng):
    """The floor falling away: a deep tone that slides down, with a little warmth so small speakers show it."""
    top, bottom = _glide(85, 170, tone), _glide(24, 40, tone)

    def level(x):
        return min(1.0, x / 0.02) * (1 - x) ** 0.8

    def pitch(x):
        return _glide(top, bottom, x ** 0.6)
    deep = _sweep(rate, count, pitch, level)
    warm = [math.tanh(2.2 * v) / math.tanh(2.2) for v in deep]
    air = _shaped(_filtered(_noise(rng, count), rate, lambda x: pitch(x) * 5, 0.7, "low"), level)
    return _mixed([0.55 * v for v in deep], [0.45 * v for v in warm]), [0.25 * v for v in air]


def _click(rate, count, tone, rng):
    """An interface tap: a few milliseconds of tone and noise, then silence for the rest of the length."""
    pitch, seconds = _glide(900, 4200, tone), count / rate

    def fall(speed):
        return lambda x: math.exp(-x * seconds * speed)
    ping = _sweep(rate, count, lambda x: pitch * (1 + 0.6 * math.exp(-x * seconds * 900)), fall(260))
    wood = _sweep(rate, count, lambda x: pitch * 0.41, fall(180))

    def tick():
        return _shaped(_filtered(_noise(rng, count), rate, lambda x: pitch * 1.5, 0.9, "high"), fall(700))
    return _mixed(ping, [0.4 * v for v in wood], [0.5 * v for v in tick()]), [0.5 * v for v in tick()]


def _swell(rate, count, tone, rng):
    """A soft chord that breathes in and out, for reveals and logos."""
    root = _glide(110, 330, tone)
    voices = [(ratio * drift, volume) for ratio, volume in ((1, 0.3), (1.5, 0.22), (2, 0.2), (2.5198, 0.12)) for drift in (0.997, 1.003)]

    def level(x):
        return _bell(x, 0.6)
    left, right = ([_sweep(rate, count, lambda x, k=k: root * k, lambda x, v=v: v * level(x)) for k, v in voices[side::2]] for side in (0, 1))
    air = _shaped(_filtered(_noise(rng, count), rate, lambda x: _glide(500, 3500, level(x)), 0.8, "band"), lambda x: 0.35 * level(x))
    left, right = _mixed(*left), _mixed(*right)
    return _mixed([(a + b) / 2 for a, b in zip(left, right)], air), [(a - b) / 2 for a, b in zip(left, right)]


def _reverse_cymbal(rate, count, tone, rng):
    """A crash played backwards: it grows out of nothing and is cut off at its loudest."""
    seconds, base = count / rate, _glide(320, 620, tone)

    def level(x):
        return math.exp(-(1 - x) * max(3.5, 5 / max(1.0, seconds)))
    partials = [_sweep(rate, count, lambda x, f=min(rate * 0.45, base * k * (4 if n % 2 else 7)): f, lambda x: 0.09 * level(x)) for n, k in enumerate(METAL)]

    def wash():
        return _shaped(_filtered(_noise(rng, count), rate, lambda x: _glide(2500, 6500, tone), 0.8, "high"), level)
    return _mixed(wash(), *partials), wash()


MAKERS = dict(zip(KINDS, (_whoosh, _riser, _impact, _sub_drop, _click, _swell, _reverse_cymbal)))


def _number(s, name, default, low, high, kind=float):
    try:
        value = kind(s.get(name, default))
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number") from None
    if not low <= value <= high:       # also refuses nan
        raise ValueError(f"{name} must be between {low} and {high}")
    return value


def synthesize(kind, duration, tone=0.5, intensity=0.7, width=0.5, fade_out=0.1, rate=48000, seed=1):
    """Left and right samples from -1 to 1. The same arguments always give the same sound."""
    count = max(1, round(duration * rate))
    shared, side = MAKERS[kind](rate, count, tone, random.Random(f"{kind}:{seed}"))
    left = [m + width * d for m, d in zip(shared, side)]
    right = [m - width * d for m, d in zip(shared, side)]
    # A sound that starts or stops in the middle of a wave clicks. Hits keep their attack: theirs is only 0.3 ms.
    begin = min(count, max(1, round(rate * (0.0003 if kind in ("impact", "click") else 0.004))))
    end = min(count, max(round(rate * 0.001), round(rate * min(fade_out, duration))))
    for channel in (left, right):
        for n in range(begin):
            channel[n] *= n / begin
        for n in range(end):
            channel[count - 1 - n] *= math.sin(math.pi / 2 * n / end)
    loudest = max(max(map(abs, left)), max(map(abs, right))) or 1.0
    gain = CEILING * 10 ** (-24 * (1 - intensity) / 20) / loudest
    return [v * gain for v in left], [v * gain for v in right]


def render(s, out_dir, kit):
    kind = str(s.get("kind", "whoosh"))
    if kind not in MAKERS:
        raise kit.Stop("audio.unknown-effect", f"There is no sound effect called {kind!r}", f"choose one of: {', '.join(KINDS)}")
    rate = _number(s, "sample_rate", 48000, 44100, 48000, int)
    if rate not in (44100, 48000):
        raise ValueError("sample_rate must be 44100 or 48000")
    left, right = synthesize(kind, _number(s, "duration", 1.0, 0.05, 20), _number(s, "tone", 0.5, 0, 1),
                             _number(s, "intensity", 0.7, 0, 1), _number(s, "stereo_width", 0.5, 0, 1),
                             _number(s, "fade_out", 0.1, 0, 5), rate, _number(s, "seed", 1, 0, 2 ** 31 - 1, int))
    samples = array.array("h", bytes(4 * len(left)))
    samples[0::2] = array.array("h", [round(v * 32767) for v in left])
    samples[1::2] = array.array("h", [round(v * 32767) for v in right])
    peak = max(max(samples), -min(samples)) / 32767
    if sys.byteorder == "big":
        samples.byteswap()
    out = os.path.join(out_dir, f"{kind}.wav")
    with wave.open(out, "wb") as f:
        f.setnchannels(2)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes(samples.tobytes())
    result = kit._audio_out(out, "wav")
    result["props"].update({"kind": kind, "channels": 2, "peak_db": round(20 * math.log10(peak), 2) if peak else None})
    return {"audio": result}
