"""Take haze, fog and smog out of a photo.

Haze adds the colour of the air to every pixel, the more the farther away it is. In a clear photo nearly every
small patch holds something dark in at least one colour; where a patch does not, that much is air (the dark
channel prior of He, Sun and Tang). The amount is then fitted to the edges of the photo with a guided filter.
"""
import numpy as np
from scipy import ndimage
from skimage import transform

LOOK = 1024         # haze is measured on a copy of at most this many pixels: it has no fine detail
PATCH = 0.02        # share of the longer side one patch covers
FAINT = 0.001       # how much two neighbouring pixels may differ and still count as one surface
THICK = 0.1         # share of its light a place keeps at least: beyond that only noise would be brought out
ALIKE = 0.35        # places this close to the colour of the air are sky or fog itself, and stay soft
GIVEN_BACK = 0.7    # share of the brightness lost with the haze that the photo gets back
STRIP = 256         # rows worked on at a time
HARDLY = 0.05       # share of haze below which a photo is clear
NONE = 1e-6         # share of a neighbourhood that shows, below which there is nothing there to go by
LUMA = np.float32([0.2126, 0.7152, 0.0722])


def _smaller(rgb, step):
    """The picture with every step x step block of pixels averaged into one, a strip at a time to stay within memory."""
    if step == 1:
        return rgb
    height, width = rgb.shape[:2]
    small = np.empty((-(-height // step), -(-width // step), rgb.shape[2]), np.float32)
    for row in range(0, len(small), STRIP):
        part = rgb[row * step:(row + STRIP) * step]
        part = np.pad(part, ((0, -len(part) % step), (0, -width % step), (0, 0)), mode="edge")
        blocks = part.reshape(len(part) // step, step, -1, step, rgb.shape[2])
        small[row:row + STRIP] = blocks.mean(axis=(1, 3), dtype=np.float32)
    return small


def _mean(values, reach, shown=None):
    """The mean around each place, and where part of the picture is hidden the mean of what shows."""
    if shown is None:
        return ndimage.uniform_filter(values, 2 * reach + 1, mode="nearest")
    share = ndimage.uniform_filter(shown.astype(np.float32), 2 * reach + 1, mode="nearest")
    total = ndimage.uniform_filter(np.where(shown, values, 0).astype(np.float32), 2 * reach + 1, mode="nearest")
    return total / np.maximum(share, NONE)


def measure(rgb, seen=None):
    """The colour of the air, and for a small copy of the picture the two numbers that give the share of light
    each place keeps from its brightness (share = slope * brightness + base). None when there is nothing to see."""
    step = max(1, -(-max(rgb.shape[:2]) // LOOK))
    small = _smaller(rgb, step)
    shown = None if seen is None else _smaller(seen[:, :, None], step)[:, :, 0] > 0.5
    if shown is not None and not shown.any():
        return None
    patch = max(3, int(PATCH * max(small.shape[:2])) | 1)
    lowest = small.min(axis=2)
    if shown is not None:
        lowest = np.where(shown, lowest, 1.0)       # what is hidden says nothing about the air
    dark = ndimage.minimum_filter(lowest, patch, mode="nearest")
    # The air shows purest where the dark channel is highest: the most distant tenth of a percent of the picture.
    far = dark >= np.quantile(dark if shown is None else dark[shown], 0.999)
    if shown is not None:
        far &= shown
    air = np.clip(small[far].mean(axis=0, dtype=np.float64), 0.2, 1.0).astype(np.float32)
    lowest = (small / air).min(axis=2)
    if shown is not None:
        lowest = np.where(shown, lowest, 1.0)
    kept = 1 - ndimage.minimum_filter(lowest, patch, mode="nearest")
    # Patches are square and the world is not: follow the edges of the photo instead (guided filter).
    # Only what shows is counted, so a clear margin or a hole does not pass for air.
    guide, reach = small @ LUMA, 4 * patch
    mean, mean_kept = _mean(guide, reach, shown), _mean(kept, reach, shown)
    slope = (_mean(guide * kept, reach, shown) - mean * mean_kept) / (_mean(guide * guide, reach, shown) - mean * mean + FAINT)
    base = mean_kept - slope * mean
    return air, _mean(slope, reach, shown), _mean(base, reach, shown)


def clear(rgb, air, slope, base, strength, brighten=True, seen=None):
    """Takes the air between the camera and each place out of the picture, in place, and returns the share of its
    light that was haze. Where part of the picture is hidden, only what shows is counted."""
    height, width = rgb.shape[:2]
    count = height * width if seen is None else int(seen.sum())
    slope = transform.resize(slope, (height, width), order=1, mode="edge", anti_aliasing=False).astype(np.float32)
    base = transform.resize(base, (height, width), order=1, mode="edge", anti_aliasing=False).astype(np.float32)
    haze = before = after = 0.0
    for top in range(0, height, STRIP):
        part = rgb[top:top + STRIP]
        light = part @ LUMA
        kept = np.clip(slope[top:top + STRIP] * light + base[top:top + STRIP], 0, 1)
        shown = None if seen is None else seen[top:top + STRIP]
        haze += float((1 - kept).sum(dtype=np.float64, where=shown if shown is not None else True))
        kept = np.maximum(1 - strength * (1 - kept), THICK)
        # Sky and fog have the colour of the air. Taking all of it away would leave only noise and odd colours,
        # so the nearer a place is to that colour the more of it stays, without a step where that begins.
        apart = np.clip(np.abs(part - air).max(axis=2) / ALIKE, 0, 1)
        kept = 1 - apart * apart * (3 - 2 * apart) * (1 - kept)
        before += float(light.sum(dtype=np.float64, where=shown if shown is not None else True))
        np.clip((part - air) / kept[:, :, None] + air, 0, 1, out=part)
        after += float((part @ LUMA).sum(dtype=np.float64, where=shown if shown is not None else True))
    if brighten and 0 < after < before:
        # Haze is light, so a photo without it is darker. A curve gives most of it back and keeps black and white.
        curve = np.log((after + GIVEN_BACK * (before - after)) / count) / np.log(after / count)
        for top in range(0, height, STRIP):
            rgb[top:top + STRIP] **= curve
    return haze / count
