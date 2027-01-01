"""Sound blueprints: measure how a reference video sounds, and match another video's mix to it.

Standard library only. Measurements come from the media tool's loudness, level and silence meters;
stereo correlation and width are computed from the decoded samples.
"""
import array
import json
import math
import os
import re
import subprocess

FLOOR_DB = -120.0
BANDS = {
    "low_db": "highpass=f=20:poles=2,lowpass=f=250:poles=2",
    "mid_db": "highpass=f=250:poles=2,lowpass=f=4000:poles=2",
    "high_db": "highpass=f=4000:poles=2,lowpass=f=16000:poles=2",
}
EQ_LIMIT_DB = 8.0
PEAK_CEILING_DB = -1.0


def _db(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _level(value):
    number = _db(value)
    return FLOOR_DB if number is None else max(number, FLOOR_DB)


def _meter(ffmpeg, path, filters):
    proc = subprocess.run([ffmpeg, "-hide_banner", "-nostdin", "-i", path, "-map", "0:a:0", "-af", filters,
                           "-f", "null", "-"], capture_output=True, text=True, encoding="utf-8", errors="replace")
    return proc.stderr or ""


def _last(pattern, text):
    found = re.findall(pattern, text)
    return found[-1] if found else None


def loudness(ffmpeg, path):
    text = _meter(ffmpeg, path, "ebur128=peak=true")
    summary = text[text.rfind("Summary:"):] if "Summary:" in text else text
    integrated = _db(_last(r"I:\s*(-?[\d.]+|-inf)\s*LUFS", summary))
    lra = _db(_last(r"LRA:\s*(-?[\d.]+|-inf)\s*LU", summary))
    peak = _db(_last(r"Peak:\s*(-?[\d.]+|-inf)\s*dBFS", summary))
    stats = _meter(ffmpeg, path, "astats=measure_perchannel=none:measure_overall=RMS_level+Peak_level")
    rms = _db(_last(r"RMS level dB:\s*(-?[\d.]+|-inf|nan)", stats))
    sample_peak = _db(_last(r"Peak level dB:\s*(-?[\d.]+|-inf|nan)", stats))
    if peak is None:
        peak = sample_peak
    crest = None
    if sample_peak is not None and rms is not None:
        crest = max(0.0, sample_peak - rms)
    return {
        "lufs": integrated,
        "true_peak_db": peak,
        "lra": lra,
        "rms_db": rms,
        "crest_db": crest,
    }


def spectrum(ffmpeg, path):
    bands = {}
    for name, chain in BANDS.items():
        text = _meter(ffmpeg, path, chain + ",astats=measure_perchannel=none:measure_overall=RMS_level")
        bands[name] = _level(_last(r"RMS level dB:\s*(-?[\d.]+|-inf|nan)", text))
    bands["tilt_db"] = bands["high_db"] - bands["low_db"]
    return bands


def _samples(ffmpeg, path, channels):
    proc = subprocess.run([ffmpeg, "-hide_banner", "-nostdin", "-v", "error", "-i", path, "-map", "0:a:0",
                           "-ac", str(channels), "-ar", "48000", "-f", "f32le", "-acodec", "pcm_f32le", "-"],
                          capture_output=True)
    data = array.array("f")
    usable = len(proc.stdout) - (len(proc.stdout) % 4)
    data.frombytes(proc.stdout[:usable])
    return data


def stereo(ffmpeg, path, channels):
    report = {"channels": channels, "layout": "mono" if channels <= 1 else "stereo" if channels == 2 else "surround",
              "correlation": None, "side_to_mid_db": None, "balance_db": None}
    if channels != 2:
        return report
    data = _samples(ffmpeg, path, 2)
    ll = rr = lr = 0.0
    for i in range(0, len(data) - 1, 2):
        left, right = data[i], data[i + 1]
        ll += left * left
        rr += right * right
        lr += left * right
    if ll <= 0 or rr <= 0:
        report["correlation"] = 1.0 if ll == rr else 0.0
    else:
        report["correlation"] = max(-1.0, min(1.0, lr / math.sqrt(ll * rr)))
    mid = (ll + rr + 2 * lr) / 4
    side = (ll + rr - 2 * lr) / 4
    if mid > 0:
        report["side_to_mid_db"] = max(FLOOR_DB, 10 * math.log10(max(side, 1e-12) / mid))
    elif side > 0:
        report["side_to_mid_db"] = 0.0
    if ll > 0 and rr > 0:
        report["balance_db"] = 10 * math.log10(ll / rr)
    for key in ("correlation", "side_to_mid_db", "balance_db"):
        if report[key] is not None:
            report[key] = round(report[key], 4)
    return report


def pacing(ffmpeg, path, duration, rms_db):
    threshold = -40.0 if rms_db is None else min(-30.0, max(-60.0, rms_db - 16.0))
    text = _meter(ffmpeg, path, f"silencedetect=noise={threshold:.2f}dB:d=0.15")
    segments = []
    start = None
    for line in text.splitlines():
        # FFmpeg also prints input tags, which can contain the same words.
        if not re.match(r"^\s*\[(?:Parsed_)?silencedetect(?:_\d+)? @ [^\]]+\]", line):
            continue
        opened = re.search(r"silence_start:\s*(-?[\d.]+)", line)
        if opened:
            start = max(0.0, float(opened.group(1)))
        closed = re.search(r"silence_end:\s*(-?[\d.]+)\s*\|\s*silence_duration:\s*([\d.]+)", line)
        if closed:
            end = float(closed.group(1))
            length = float(closed.group(2))
            segments.append(length if start is None else max(0.0, end - start))
            start = None
    if start is not None and duration > start:
        segments.append(duration - start)
    silent = min(sum(segments), duration) if duration > 0 else 0.0
    ratio = silent / duration if duration > 0 else 0.0
    ratio = min(max(ratio, 0.0), 1.0)
    average = sum(segments) / len(segments) if segments else 0.0
    if ratio < 0.05:
        style = "continuous"
    elif ratio < 0.2:
        style = "steady"
    elif ratio < 0.45:
        style = "paced"
    else:
        style = "sparse"
    return {
        "silence_ratio": round(ratio, 4),
        "active_ratio": round(1.0 - ratio, 4),
        "silence_segments": len(segments),
        "average_pause_seconds": round(average, 4),
        "style": style,
        "silence_threshold_db": round(threshold, 2),
    }


def tags(levels, bands, pace):
    lufs = levels["lufs"]
    if lufs is None or lufs <= -60:
        loudness_class = "silent"
    elif lufs >= -12:
        loudness_class = "loud"
    elif lufs >= -20:
        loudness_class = "moderate"
    else:
        loudness_class = "quiet"
    tilt = bands["tilt_db"]
    if tilt <= -12:
        tone = "warm"
    elif tilt >= -2:
        tone = "bright"
    else:
        tone = "balanced"
    crest = levels["crest_db"] or 0.0
    lra = levels["lra"] or 0.0
    if crest < 9 or lra < 3:
        dynamics = "compressed"
    elif crest > 16 or lra > 9:
        dynamics = "dynamic"
    else:
        dynamics = "natural"
    return {"loudness_class": loudness_class, "tone": tone, "dynamics": dynamics, "pacing": pace["style"]}


def _round(value, digits=3):
    return None if value is None else round(value, digits)


def analyze(ffmpeg, path, info):
    duration = float(info.get("duration") or 0.0)
    levels = loudness(ffmpeg, path)
    bands = spectrum(ffmpeg, path)
    pace = pacing(ffmpeg, path, duration, levels["rms_db"])
    image = stereo(ffmpeg, path, int(info.get("channels") or 0))
    profile = tags(levels, bands, pace)
    return {
        "version": 1,
        "kind": "sound-blueprint",
        "duration": round(duration, 3),
        "loudness": {k: _round(v) for k, v in levels.items()},
        "spectrum": {k: _round(v) for k, v in bands.items()},
        "pacing": pace,
        "stereo": image,
        "profile": profile,
    }


def read_blueprint(path):
    with open(path, encoding="utf-8") as stream:
        data = json.load(stream)
    if not isinstance(data, dict) or data.get("kind") != "sound-blueprint":
        raise ValueError("not a sound blueprint")
    loud = data["loudness"]
    spec = data["spectrum"]
    return {
        "loudness": {k: _db(loud.get(k)) for k in ("lufs", "true_peak_db", "lra", "rms_db", "crest_db")},
        "spectrum": {k: _level(spec.get(k)) for k in ("low_db", "mid_db", "high_db")},
    }


def _relative(profile):
    rms = profile["loudness"]["rms_db"]
    base = _level(rms)
    return {name: profile["spectrum"][name] - base for name in ("low_db", "mid_db", "high_db")}


def plan(source, reference, strength, shaped_lufs=None):
    """EQ and loudness moves from the source profile toward the reference profile.

    shaped_lufs is the source loudness after the tone move, when it has been measured, so the
    loudness move lands on the target instead of being undone by the tone move.
    """
    strength = max(0.0, min(1.0, float(strength)))
    src_rel, ref_rel = _relative(source), _relative(reference)
    eq = {}
    for name in ("low_db", "mid_db", "high_db"):
        delta = (ref_rel[name] - src_rel[name]) * strength
        eq[name] = max(-EQ_LIMIT_DB, min(EQ_LIMIT_DB, delta))
    src_lufs = source["loudness"]["lufs"]
    ref_lufs = reference["loudness"]["lufs"]
    gain = 0.0
    if src_lufs is not None and ref_lufs is not None and src_lufs > -69 and ref_lufs > -69:
        wanted = src_lufs + (ref_lufs - src_lufs) * strength
        current = shaped_lufs if shaped_lufs is not None and shaped_lufs > -69 else src_lufs
        gain = wanted - current
    gain = max(-24.0, min(24.0, gain))
    return {"eq_db": {k: round(v, 3) for k, v in eq.items()}, "gain_db": round(gain, 3), "strength": strength}


def eq_filters(eq):
    parts = []
    if abs(eq["low_db"]) >= 0.05:
        parts.append(f"bass=f=140:t=q:w=0.7:g={eq['low_db']:.3f}")
    if abs(eq["mid_db"]) >= 0.05:
        parts.append(f"equalizer=f=1100:t=q:w=0.9:g={eq['mid_db']:.3f}")
    if abs(eq["high_db"]) >= 0.05:
        parts.append(f"treble=f=6500:t=q:w=0.7:g={eq['high_db']:.3f}")
    return parts


def process_filters(move, duration):
    parts = eq_filters(move["eq_db"])
    if abs(move["gain_db"]) >= 0.01:
        parts.append(f"volume={move['gain_db']:.3f}dB")
    limit = 10 ** (PEAK_CEILING_DB / 20)
    parts.append(f"alimiter=limit={limit:.4f}:level=0:attack=5:release=50:latency=1")
    if duration > 0:
        parts.extend(["apad", f"atrim=0:{duration:.6f}"])
    return ",".join(parts)
