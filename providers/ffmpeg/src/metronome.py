"""Make a metronome click track with accents, subdivisions, and an optional tempo ramp."""
import array
import json
import math
import os
import wave

SIGNATURES = {
    "2/4": (2, 4),
    "3/4": (3, 4),
    "4/4": (4, 4),
    "5/4": (5, 4),
    "6/8": (6, 8),
    "7/8": (7, 8),
}
SOUNDS = {
    "wood": {"accent": 980.0, "beat": 720.0, "sub": 540.0, "decay": 0.010, "noise": 0.35},
    "beep": {"accent": 1760.0, "beat": 1174.0, "sub": 880.0, "decay": 0.018, "noise": 0.0},
    "stick": {"accent": 2100.0, "beat": 1600.0, "sub": 1200.0, "decay": 0.006, "noise": 0.55},
    "digital": {"accent": 1400.0, "beat": 1000.0, "sub": 760.0, "decay": 0.014, "noise": 0.08},
}
RATES = (22050, 44100, 48000)


def read_spec(path):
    if not path or not os.path.isfile(path):
        return {}
    with open(path, encoding="utf-8-sig") as fh:
        text = fh.read().strip()
    if not text:
        return {}
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("metronome spec must be a JSON object")
    known = {
        "bpm", "end_bpm", "beats", "bars", "accent_every", "sample_rate", "click_ms",
        "signature", "subdivision", "count_in", "sound", "accent_pattern",
    }
    return {key: data[key] for key in known if key in data}


def clamp_number(value, low, high, name, integer=False):
    try:
        number = int(value) if integer else float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a number") from exc
    if number < low or number > high:
        raise ValueError(f"{name} must be between {low} and {high}")
    return number


def parse_pattern(text, beats_per_bar):
    raw = str(text or "").strip()
    if not raw:
        return None
    parts = [item.strip() for item in raw.replace(";", ",").split(",") if item.strip()]
    if len(parts) != beats_per_bar:
        raise ValueError("accent_pattern must list one value per beat in the bar")
    flags = []
    for item in parts:
        if item not in ("0", "1", "accent", "beat"):
            raise ValueError("accent_pattern values must be 0, 1, beat, or accent")
        flags.append(item in ("1", "accent"))
    return flags


def parse_settings(settings):
    raw = settings or {}
    signature = str(raw.get("signature", "4/4") or "4/4")
    if signature not in SIGNATURES:
        raise ValueError("signature must be 2/4, 3/4, 4/4, 5/4, 6/8, or 7/8")
    sound = str(raw.get("sound", "wood") or "wood")
    if sound not in SOUNDS:
        raise ValueError("sound must be wood, beep, stick, or digital")
    beats_per_bar, _unit = SIGNATURES[signature]
    parsed = {
        "bpm": clamp_number(raw.get("bpm", 120) or 120, 30, 240, "bpm"),
        "end_bpm": clamp_number(raw.get("end_bpm", 0) or 0, 0, 240, "end_bpm"),
        "beats": clamp_number(raw.get("beats", 0) or 0, 0, 256, "beats", integer=True),
        "bars": clamp_number(raw.get("bars", 0) or 0, 0, 64, "bars", integer=True),
        "accent_every": clamp_number(raw.get("accent_every", beats_per_bar) or beats_per_bar, 1, 16, "accent_every", integer=True),
        "sample_rate": clamp_number(raw.get("sample_rate", 44100) or 44100, 22050, 48000, "sample_rate", integer=True),
        "click_ms": clamp_number(raw.get("click_ms", 35) or 35, 8, 120, "click_ms"),
        "subdivision": clamp_number(raw.get("subdivision", 1) or 1, 1, 4, "subdivision", integer=True),
        "count_in": clamp_number(raw.get("count_in", 0) or 0, 0, 4, "count_in", integer=True),
        "signature": signature,
        "sound": sound,
        "beats_per_bar": beats_per_bar,
        "pattern": parse_pattern(raw.get("accent_pattern", ""), beats_per_bar),
    }
    if parsed["sample_rate"] not in RATES:
        raise ValueError("sample_rate must be 22050, 44100, or 48000")
    if parsed["end_bpm"] and parsed["end_bpm"] < 30:
        raise ValueError("end_bpm must be 0 or between 30 and 240")
    if parsed["beats"] == 0 and parsed["bars"] == 0:
        parsed["beats"] = 8
    if parsed["bars"]:
        parsed["beats"] = parsed["bars"] * beats_per_bar
    elif parsed["beats"] < 1 or parsed["beats"] > 256:
        raise ValueError("beats must be between 1 and 256")
    return parsed


def beat_tempo(parsed, beat_index, total_beats):
    start = parsed["bpm"]
    end = parsed["end_bpm"] or start
    if total_beats <= 1 or start == end:
        return start
    mix = beat_index / float(total_beats - 1)
    return start + (end - start) * mix


def click_samples(sr, freq, length, accent, sound):
    voice = SOUNDS[sound]
    n = max(8, int(sr * length))
    amp = 0.88 if accent else 0.52
    decay = voice["decay"] * (1.15 if accent else 1.0)
    noise = voice["noise"]
    samples = array.array("h")
    for i in range(n):
        env = math.exp(-i / (sr * decay))
        tone = math.sin(2 * math.pi * freq * i / sr)
        grit = math.sin(2 * math.pi * (freq * 2.7) * i / sr) * noise
        sample = amp * env * (tone * (1.0 - noise * 0.4) + grit)
        samples.append(int(max(-1.0, min(1.0, sample)) * 32767))
    return samples


def mix_click(buf, start, click):
    for offset, sample in enumerate(click):
        pos = start + offset
        if pos >= len(buf):
            break
        mixed = buf[pos] + sample
        buf[pos] = max(-32767, min(32767, mixed))


def is_accent(parsed, beat_in_bar, absolute_beat):
    if parsed["pattern"] is not None:
        return parsed["pattern"][beat_in_bar]
    if parsed["accent_every"]:
        return (absolute_beat % parsed["accent_every"]) == 0
    return beat_in_bar == 0


def schedule(parsed):
    events = []
    cursor = 0.0
    count_beats = parsed["count_in"] * parsed["beats_per_bar"]
    total_main = parsed["beats"]
    for i in range(count_beats):
        tempo = parsed["bpm"]
        step = 60.0 / tempo
        events.append({"time": cursor, "kind": "count", "accent": (i % parsed["beats_per_bar"]) == 0})
        cursor += step
    for i in range(total_main):
        tempo = beat_tempo(parsed, i, total_main)
        step = 60.0 / tempo
        beat_in_bar = i % parsed["beats_per_bar"]
        events.append({
            "time": cursor,
            "kind": "beat",
            "accent": is_accent(parsed, beat_in_bar, i),
        })
        sub = parsed["subdivision"]
        if sub > 1:
            for part in range(1, sub):
                events.append({
                    "time": cursor + step * part / sub,
                    "kind": "sub",
                    "accent": False,
                })
        cursor += step
    return events, cursor


def render_buffer(parsed):
    events, duration = schedule(parsed)
    sr = parsed["sample_rate"]
    total = max(1, int(round(duration * sr)))
    buf = array.array("h", [0]) * total
    length = parsed["click_ms"] / 1000.0
    voice = SOUNDS[parsed["sound"]]
    onsets = []
    for event in events:
        start = int(round(event["time"] * sr))
        if event["kind"] == "sub":
            freq = voice["sub"]
            click = click_samples(sr, freq, length * 0.7, False, parsed["sound"])
        elif event["accent"] or event["kind"] == "count" and event["accent"]:
            freq = voice["accent"]
            click = click_samples(sr, freq, length, True, parsed["sound"])
        else:
            freq = voice["beat"]
            click = click_samples(sr, freq, length, False, parsed["sound"])
        mix_click(buf, start, click)
        onsets.append(round(event["time"], 4))
    return buf, onsets, duration


def write_wav(path, buf, sr):
    chunk = 4096
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        for start in range(0, len(buf), chunk):
            wf.writeframes(buf[start:start + chunk].tobytes())


def metronome(adapter, spec_path, settings, out_dir):
    merged = dict(settings or {})
    merged.update(read_spec(spec_path))
    parsed = parse_settings(merged)
    buf, onsets, duration = render_buffer(parsed)
    out = os.path.join(out_dir, "metronome.wav")
    write_wav(out, buf, parsed["sample_rate"])
    result = adapter._audio_out(out, "wav")
    result["props"].update({
        "bpm": parsed["bpm"],
        "end_bpm": parsed["end_bpm"] or parsed["bpm"],
        "beats": parsed["beats"],
        "signature": parsed["signature"],
        "subdivision": parsed["subdivision"],
        "count_in": parsed["count_in"],
        "sound": parsed["sound"],
        "onsets": onsets,
        "length": round(duration, 4),
    })
    return {"audio": result}
