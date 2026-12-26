"""Measurements and frame-grid arithmetic for the version 1 edit blueprint."""

from collections import Counter
from fractions import Fraction
import math


def ratio(value):
    return {"numerator": value.numerator, "denominator": value.denominator}


def color_profile(pixels):
    """Summarize sampled RGB pixels on a 0–255 scale."""
    histogram = Counter(zip(pixels[::3], pixels[1::3], pixels[2::3]))
    count = sum(histogram.values())
    if not count:
        raise ValueError("No video frames could be sampled")
    palette = Counter()
    sums = [0, 0, 0]
    luma_squared = 0.0
    for rgb, weight in histogram.items():
        for channel, value in enumerate(rgb):
            sums[channel] += weight * value
        luma_squared += weight * luma(rgb) ** 2
        palette[tuple((value // 32) * 32 + 16 for value in rgb)] += weight
    mean = [total / count for total in sums]
    luminance = luma(mean)
    return {
        "dominant_colors": [
            {"rgb": list(rgb), "share": round(weight / count, 6)}
            for rgb, weight in palette.most_common(5)
        ],
        "mean_rgb": [round(value, 6) for value in mean],
        "luminance": round(luminance, 6),
        "contrast": round(math.sqrt(max(0, luma_squared / count - luminance ** 2)), 6),
    }


def luma(rgb):
    red, green, blue = rgb
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue


def audio_profile(levels, window):
    onsets = []
    previous = -90
    for index, level in enumerate(levels):
        timestamp = round(index * window, 6)
        if level is not None and level >= -45 and level - previous >= 6:
            if not onsets or timestamp - onsets[-1] >= 0.199999:
                onsets.append(timestamp)
        previous = max(-90, level) if level is not None else -90
    return {"window_seconds": window, "energy_dbfs": levels, "onset_peaks_seconds": onsets}


def read_ratio(data):
    numerator, denominator = data["numerator"], data["denominator"]
    if any(type(value) is not int or not 0 < value <= 2_147_483_647 for value in (numerator, denominator)):
        raise ValueError("Expected a positive rational number")
    return Fraction(numerator, denominator)


def number(value, minimum, maximum):
    if type(value) not in (int, float) or not minimum <= value <= maximum:
        raise ValueError("Blueprint measurement is outside its valid range")
    return value


def render_parameters(data):
    """Validate the fields consumed by the renderer and round cumulative cut times."""
    if type(data["version"]) is not int or data["version"] != 1:
        raise ValueError("Expected edit blueprint version 1")
    video = data["video"]
    rate, aspect = read_ratio(video["fps"]), read_ratio(video["aspect_ratio"])
    width, height = video["width"], video["height"]
    if any(type(value) is not int or not 1 <= value <= 16384 for value in (width, height)):
        raise ValueError("Invalid blueprint image dimensions")
    if not 0 < rate <= 240 or not Fraction(1, 100) <= aspect <= 100:
        raise ValueError("Unsupported blueprint frame rate or aspect ratio")
    duration = number(data["duration_seconds"], 0, 2 ** 31 / rate)
    cuts, shots = data["cuts_seconds"], data["shot_durations_seconds"]
    if not isinstance(cuts, list) or not isinstance(shots, list) or len(shots) != len(cuts) + 1:
        raise ValueError("Cut timestamps and shot durations must describe the same timeline")
    boundaries = [0, *(number(cut, 0, duration) for cut in cuts), duration]
    for start, end, shot in zip(boundaries, boundaries[1:], shots):
        if end <= start or abs(number(shot, 0, duration) - (end - start)) > 0.000002:
            raise ValueError("Shot durations must match the ordered cut timestamps")
    frames = [round(Fraction(str(time)) * rate) for time in boundaries]
    if any(end <= start for start, end in zip(frames, frames[1:])):
        raise ValueError("Each shot must occupy at least one output frame")
    color = data["color"]
    mean = color["mean_rgb"]
    if not isinstance(mean, list) or len(mean) != 3:
        raise ValueError("Expected three mean color channels")
    for value in mean:
        number(value, 0, 255)
    number(color["contrast"], 0, 127.5)
    return rate, aspect, height, frames, color


def grade(source, reference):
    """Match global contrast and channel means with bounded adjustments."""
    gain = 1.0
    if source["contrast"] >= 1:
        gain = min(1.5, max(0.67, reference["contrast"] / source["contrast"]))
    channels = []
    for name, before, after in zip("rgb", source["mean_rgb"], reference["mean_rgb"]):
        offset = min(32, max(-32, after - (128 + (before - 128) * gain)))
        channels.append(f"{name}='clip((val-128)*{gain:.8f}+128+({offset:.8f}),0,255)'")
    return "format=rgb24,lutrgb=" + ":".join(channels)
