"""Find the specks, hairs and scratches of a scanned photo or film, and fill only those from around them."""
import numpy as np
from scipy import ndimage
from skimage import measure, restoration

LUMA = np.array([0.2126, 0.7152, 0.0722])
TILE = 512          # a large scan is searched and filled piece by piece, so that memory stays small


def _above(plane, mark, base):
    """How far a mark stands above the most of what is right around it, or None when it does not stand out."""
    near = ndimage.binary_dilation(mark, iterations=2)          # leave out the soft rim of the mark
    ring = ndimage.binary_dilation(near, iterations=3) & ~near
    if not ring.any():
        return None
    low, high = np.percentile(plane[ring], (10, 90))
    above = np.percentile(plane[mark], 75) - high
    # An edge or a detail of the picture has surroundings as varied as itself. Dust does not.
    return above if above > base * 0.8 and above > high - low else None


def _is_scratch(plane, mark, width, base):
    """A long mark counts only as one straight thin line, standing out along most of its length."""
    points = np.argwhere(mark)
    centred = points - points.mean(axis=0)
    spread, axes = np.linalg.eigh(centred.T @ centred / len(centred))
    # An eyelid or a mouth is long too, but far thicker for its length.
    if spread[0] > (0.6 * width) ** 2 or spread[1] < 40 * spread[0]:
        return False
    # The background changes along a long scratch, so each short piece is judged against its own.
    along = centred @ axes[:, 1]
    pieces = ((along - along.min()) // 16).astype(int)
    passed = []
    for number in np.unique(pieces):
        piece = np.zeros_like(mark)
        piece[tuple(points[pieces == number].T)] = True
        passed.append(_above(plane, piece, base) is not None)
    return np.mean(passed) >= 0.5


def _is_speck(plane, mark, base):
    above = _above(plane, mark, base)
    if above is None:
        return False
    # Look further out too: the pupil of an eye has a clear ring, and busy detail beyond it.
    inner = ndimage.binary_dilation(mark, iterations=5)
    far = ndimage.binary_dilation(inner, iterations=7) & ~inner
    if not far.any():
        return True
    low, high = np.percentile(plane[far], (10, 90))
    return above >= 0.6 * (high - low)


def _stand_out(plane, width, base):
    """The marks of one sign that are thin, and stand clearly out of everything around them."""
    square = np.ones((width + 1, width + 1), bool)
    # How much higher each pixel is than what a shape wider than the defect leaves.
    top = plane - ndimage.grey_opening(plane, footprint=square, mode="reflect")
    found = np.zeros(plane.shape, bool)
    busy = ndimage.uniform_filter((top > base * 0.5).astype(np.float32), size=12 * width + 1, mode="reflect")
    labels = measure.label(top > base, connectivity=2)
    for index, box in enumerate(ndimage.find_objects(labels), 1):
        wide = tuple(slice(max(side.start - 14, 0), side.stop + 14) for side in box)
        mark = labels[wide] == index
        if np.median(busy[wide][mark]) > 0.3:       # one of a crowd: this is texture
            continue
        long = max(side.stop - side.start for side in box) > 2 * width
        if _is_scratch(plane[wide], mark, width, base) if long else _is_speck(plane[wide], mark, base):
            found[wide] |= ndimage.binary_dilation(mark)
    return found


def _marks(gray, settings):
    width = int(settings.get("size", 7))
    base = 0.30 - 0.24 * float(settings.get("sensitivity", 0.5))
    kind = str(settings.get("defects", "both"))
    found = np.zeros(gray.shape, bool)
    for wanted, plane in (("light", gray), ("dark", -gray)):
        if kind in ("both", wanted):
            found |= _stand_out(plane, width, base)
    return found


def find(rgb, settings):
    """A True pixel is a defect."""
    gray = rgb @ LUMA
    height, width = gray.shape
    margin = 8 * int(settings.get("size", 7)) + 32
    found = np.zeros(gray.shape, bool)
    for top in range(0, height, TILE):
        for left in range(0, width, TILE):
            y0, x0 = max(top - margin, 0), max(left - margin, 0)
            part = _marks(gray[y0:top + TILE + margin, x0:left + TILE + margin], settings)
            found[top:top + TILE, left:left + TILE] = part[top - y0:top - y0 + TILE, left - x0:left - x0 + TILE]
    return found


def fill(rgb, marks):
    """Fill each marked region from its own surroundings. Pixels outside the marks are not touched."""
    result = rgb.copy()
    labels = measure.label(marks, connectivity=2)
    for region in measure.regionprops(labels):
        top, left, bottom, right = region.bbox
        y0, x0 = max(top - 4, 0), max(left - 4, 0)
        y1, x1 = min(bottom + 4, marks.shape[0]), min(right + 4, marks.shape[1])
        hole, around = region.image, marks[y0:y1, x0:x1]
        patch = result[y0:y1, x0:x1]
        here = np.zeros(around.shape, bool)
        here[top - y0:bottom - y0, left - x0:right - x0] = hole
        if (y1 - y0) * (x1 - x0) <= 160 * 160 and not around.all():
            filled = restoration.inpaint_biharmonic(patch, around, channel_axis=-1)
        else:       # a long scratch: its box is too large to solve at once, so take the nearest clean pixel
            nearest = ndimage.distance_transform_edt(around, return_distances=False, return_indices=True)
            smooth = ndimage.uniform_filter(patch[tuple(nearest)], size=(3, 3, 1), mode="reflect")
            filled = smooth
        patch[here] = np.clip(filled[here], 0, 1)
    return result, int(labels.max())


def clean(rgb, settings):
    size = int(settings.get("size", 7))
    if size * 4 > min(rgb.shape[:2]):
        raise ValueError(f"size {size} is too large for a picture of {rgb.shape[1]} x {rgb.shape[0]} pixels")
    marks = find(rgb, settings)
    result, regions = fill(rgb, marks)
    return result, marks, {"defects": regions, "share_changed": round(float(marks.mean()), 5)}
