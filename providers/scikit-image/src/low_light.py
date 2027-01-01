"""Brighten a dark photo: first the whole exposure, then the parts that are still dark, and take out the noise this would show."""
import numpy as np
from scipy import ndimage

LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)
WHITE = 0.9             # how bright the lightest things of a photo should be
MIDDLE = 0.36           # and its average
ENOUGH = 0.5            # a photo with this average has light enough, also without anything white
SHADE = 0.12            # the average of its darker part, such as a person in front of a window
MOST = 24               # times more light at most; beyond that there is only noise
FLATTEST = 0.4          # exponent of the strongest lift; lower ones look grey


def brighten(before, seen, strength, clean):
    """The pixels are 32-bit numbers from 0 to 1 in any RGB space for screens or photos. seen marks those that count, or is None.
    Returns the new photo, or None if it is bright enough or holds nothing."""
    seen = _without_frame(before, seen)
    highest = before.max(2)
    white = float(np.percentile(_box(highest, 2) if seen is None else highest[seen], 99.5))
    # A photo that is black all over holds nothing but noise.
    strength, extra = min(strength, 1) * min(max((white - 0.01) / 0.03, 0), 1), max(strength - 1, 0)
    if not strength > 0:
        return None
    luma = before @ LUMA
    grain = _noise(luma, seen)
    lacks = min(_linear(WHITE) / _linear(white), _linear(ENOUGH) / _linear(_average(luma, seen)[0]), MOST)
    light = float(max(lacks, 1)) ** strength
    rgb = before.copy()         # one colour at a time below, as photos can be very large
    if light > 1:
        for n in range(3):
            rgb[..., n] = _display(_linear(rgb[..., n]) * light)
        luma = rgb @ LUMA

    # What is still dark after that gets a lift of its own.
    average, shade = _average(luma, seen)
    bend = min(np.log(MIDDLE) / np.log(min(average, MIDDLE)), np.log(SHADE) / np.log(min(shade, SHADE)))
    bend = float(max(1 - (1 - max(bend, FLATTEST)) * strength - 0.3 * extra, 0.3))
    if light == 1 and bend == 1:
        return None

    if clean:
        # Noise grows with the light. What was bright already is left alone, also a small star in a dark sky.
        level = np.maximum(np.maximum(highest, _box(highest, 2)), 0.004)
        lit = _display(_linear(level) * light)
        share = np.clip(1 - level / (lit * np.minimum(lit, 1) ** (bend - 1)), 0, 1)
        grain = max(_noise(luma, seen), grain)
        calm = _smooth(luma, luma, 2, (4 * clean * grain) ** 2 + 1e-6)
        wide = max(3, round(min(luma.shape) / 150))
        for n in range(3):
            tint = _smooth(rgb[..., n] - luma, calm, wide, (8 * clean * grain) ** 2 + 1e-6)
            rgb[..., n] = np.maximum(rgb[..., n] + share * (calm + tint - rgb[..., n]), 0)

    # The lift is even for each thing, so its details keep their contrast. Single pixels must not steer it.
    peak = ndimage.median_filter(np.clip(rgb.max(2), 0, 1), 3, mode="nearest")
    even = np.clip(_smooth(peak, peak, max(2, round(min(peak.shape) / 24)), 0.0016), np.maximum(_box(peak, 2) / 4, 1e-3), 1)
    rgb *= (even ** (bend - 1))[..., None]
    top = rgb.max(2)
    fits = _fit(top)
    fits = np.maximum(fits, highest)
    rgb *= np.divide(fits, top, out=np.ones_like(top), where=top > 1e-6)[..., None]
    np.maximum(rgb, before, out=rgb)            # nothing gets darker than it was
    return np.clip(rgb, 0, 1, out=rgb)


def _fit(values, knee=0.85):
    """Press what is brighter than the knee together, up to the brightest point, so that nothing is cut off."""
    room, over = 1 - knee, float(values.max()) - knee
    if over <= room:
        return values
    low, high = 1e-6, 1e4           # the curve goes on from the knee as steeply as before it, and gets flatter
    for _ in range(60):
        middle = (low + high) / 2
        low, high = (middle, high) if np.log1p(middle * over) > room * middle else (low, middle)
    return np.where(values > knee, knee + np.log1p(low * np.maximum(values - knee, 0)) / low, values)


def _without_frame(rgb, seen):
    """Black bars and white borders say nothing about the light of a photo."""
    rows, columns = (_plain_edges(rgb if axis == 0 else rgb.swapaxes(0, 1)) for axis in (0, 1))
    if rows == (0, rgb.shape[0]) and columns == (0, rgb.shape[1]):
        return seen
    inside = np.zeros(rgb.shape[:2], bool)
    inside[slice(*rows), slice(*columns)] = True
    if seen is not None:
        inside &= seen
    return inside if inside.any() else seen


def _plain_edges(rgb):
    """The first row that is not all black or all white, and the one after the last such row."""
    low, high = rgb.min((1, 2)), rgb.max((1, 2))
    photo = np.flatnonzero((high > 0.03) & (low < 0.97))
    return (int(photo[0]), int(photo[-1]) + 1) if len(photo) else (0, len(rgb))


def _box(values, reach):
    return ndimage.uniform_filter(values, 2 * reach + 1, mode="nearest")


def _smooth(values, guide, reach, step):
    """A guided filter: evens out what differs less than the root of step, and keeps the edges of the guide."""
    mean_guide, mean = _box(guide, reach), _box(values, reach)
    slope = (_box(guide * values, reach) - mean_guide * mean) / (np.maximum(_box(guide * guide, reach) - mean_guide ** 2, 0) + step)
    return _box(slope, reach) * guide + _box(mean - slope * mean_guide, reach)


def _average(luma, seen):
    """The average as eyes judge it, where twice the light is one step, of the whole photo and of its darker 40 percent."""
    steps = np.log(np.maximum(luma if seen is None else luma[seen], 0.01)).ravel()
    darker = np.partition(steps, len(steps) * 2 // 5)[:len(steps) * 2 // 5 + 1]
    return float(np.exp(steps.mean())), float(np.exp(darker.mean()))


def _noise(luma, seen):
    """How strong the grain is: what is left of each pixel after its surroundings are taken away."""
    left = np.abs(ndimage.convolve(luma, np.outer([1, -2, 1], [1, -2, 1]).astype(np.float32) / 6, mode="nearest"))
    return float(np.median(left if seen is None else left[seen])) / 0.6745


def _linear(values):
    return np.where(np.less_equal(values, 0.04045), np.divide(values, 12.92), ((np.maximum(values, 0) + 0.055) / 1.055) ** 2.4)


def _display(values):
    return np.where(values <= 0.0031308, values * 12.92, 1.055 * np.maximum(values, 1e-9) ** (1 / 2.4) - 0.055)
