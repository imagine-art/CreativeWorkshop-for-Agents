"""Join photos that are sharp at different distances into one that is sharp everywhere."""
import os

import cv2
import numpy as np

import photos

SMALLEST = 16           # pixels of the coarsest layer
MOST_PHOTOS = 300       # more than any focus rail takes for one picture
MOST_PIXELS = 60_000_000        # of one photo; the memory needed grows with this, not with the number of photos
FOUND = 25              # matching points that an alignment needs


class Unsuitable(ValueError):
    """Pictures, but not a focus series."""


def _points(picture):
    share = min(1.0, 1600 / max(picture.shape[:2]))
    gray = cv2.cvtColor(cv2.resize(picture, None, fx=share, fy=share, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    keys, marks = cv2.SIFT_create(4000, contrastThreshold=0.01).detectAndCompute(gray, None)
    return (np.float32([key.pt for key in keys]) + 0.5) / share - 0.5 if keys else np.empty((0, 2), np.float32), marks


class _Steady:
    """Focusing makes a lens zoom a little and a hand moves. Lays every photo over one of them, and knows what they share."""

    def __init__(self, reference):
        self.height, self.width = reference.shape[:2]
        self.base, self.marks = _points(reference)
        self.shared = np.full((self.height, self.width), 255, np.uint8)

    def lay(self, picture, number):
        own, other = _points(picture)
        turn, size = None, (self.width, self.height)
        if self.marks is not None and other is not None and min(len(self.marks), len(other)) >= 2:
            pairs = cv2.BFMatcher().knnMatch(other, self.marks, k=2)
            good = [two[0] for two in pairs if len(two) == 2 and two[0].distance < 0.75 * two[1].distance]
            if len(good) >= FOUND:
                turn, kept = cv2.estimateAffinePartial2D(np.float32([own[m.queryIdx] for m in good]),
                                                         np.float32([self.base[m.trainIdx] for m in good]),
                                                         method=cv2.RANSAC, ransacReprojThreshold=2.0)
                if kept is None or kept.sum() < FOUND:
                    turn = None
        if turn is None:
            raise Unsuitable(f"photo {number} does not show the same view as the others, or shares no sharp part with them. "
                             "Leave it out, add photos focused in between, or turn align off for a tripod")
        corners = np.float32([[0, 0], [self.width, 0], [0, self.height], [self.width, self.height]])
        moved = float(np.abs(corners @ turn[:, :2].T + turn[:, 2] - corners).max())
        if moved > 0.2 * max(size):
            raise Unsuitable(f"photo {number} was taken from another place: it is moved by {moved:.0f} pixels")
        if moved < 0.75:        # a tripod: moving by a part of a pixel would only soften the photo
            return picture
        self.shared &= cv2.warpAffine(np.full((self.height, self.width), 255, np.uint8), turn, size, flags=cv2.INTER_NEAREST)
        return cv2.warpAffine(picture, turn, size, flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)


def _trim(shared):
    """The part of the picture that every photo covers. They are only moved a little, so its edges are nearly straight."""
    top, left, (bottom, right) = 0, 0, shared.shape
    while top < bottom and left < right:
        part = shared[top:bottom, left:right] == 0
        sides = [part[0].mean(), part[-1].mean(), part[:, 0].mean(), part[:, -1].mean()]
        worst = int(np.argmax(sides))
        if sides[worst] == 0:
            break
        top, bottom, left, right = top + (worst == 0), bottom - (worst == 1), left + (worst == 2), right - (worst == 3)
    return top, bottom, left, right


def _layers(picture, depth):
    """Fine detail first, then coarser and coarser, and what is left at the end."""
    found, now = [], picture
    for _ in range(depth):
        less = cv2.pyrDown(now)
        found.append(now - cv2.pyrUp(less, dstsize=now.shape[1::-1]))
        now = less
    return found, now


def _one(path, like, number):
    """A photo of the series, and its colour profile. Only one is open at a time, however many there are."""
    picture, icc = photos.read(path)
    height, width = picture.shape[:2]
    if height * width > MOST_PIXELS:
        raise Unsuitable(f"photo {number} has {height * width / 1e6:.0f} megapixels, and {MOST_PIXELS / 1e6:.0f} is the most. "
                         "Make the photos smaller first")
    if like is not None and picture.shape != like:
        raise Unsuitable(f"the photos have different sizes: photo {number} is {width}x{height}, others are {like[1]}x{like[0]}")
    return picture, icc


def stack(paths, settings, out_dir):
    if len(paths) > MOST_PHOTOS:
        raise Unsuitable(f"these are {len(paths)} photos, and {MOST_PHOTOS} is the most. Stack them in groups, then stack the results")
    middle = len(paths) // 2
    reference = _one(paths[middle], None, middle + 1)[0]
    shape, (height, width) = reference.shape, reference.shape[:2]
    steady = _Steady(reference) if settings.get("align", True) else None
    del reference
    depth = max(1, int(np.log2(max(min(height, width) / SMALLEST, 2))))
    calm = max(1, int(settings.get("smooth", 2)))
    best = power = rest = low = high = profile = None
    sharpest = np.zeros((height, width), np.uint16)
    for n, path in enumerate(paths):
        picture, icc = _one(path, shape, n + 1)
        if steady and n != middle:
            picture = steady.lay(picture, n + 1)
        if n == 0:
            profile, low, high = icc, picture.copy(), picture.copy()
        else:
            np.minimum(low, picture, out=low)
            np.maximum(high, picture, out=high)
        layers, last = _layers(picture.astype(np.float32), depth)
        del picture
        rest = last / len(paths) if rest is None else rest + last / len(paths)
        if best is None:
            best, power = layers, [_strength(layer, calm) for layer in layers]
            continue
        for i, layer in enumerate(layers):
            energy = _strength(layer, calm)
            wins = energy > power[i]
            if i == 0:
                sharpest[wins] = n
            best[i][wins] = layer[wins]
            np.maximum(power[i], energy, out=power[i])
            layers[i] = None
    del power
    top, bottom, left, right = _trim(steady.shared) if steady else (0, height, 0, width)
    if steady and (bottom - top < 32 or right - left < 32):
        raise Unsuitable("the photos share too little of the view")
    result = rest
    while best:
        layer = best.pop()
        result = cv2.pyrUp(result, dstsize=layer.shape[1::-1])
        result += layer
    # Detail never gets brighter or darker than any of the photos, which would draw halos around edges.
    around = np.ones((3, 3), np.uint8)
    np.clip(result, cv2.erode(low, around), cv2.dilate(high, around), out=result)
    result = np.rint(result[top:bottom, left:right]).astype(np.uint8)
    used = np.bincount(sharpest[top:bottom, left:right].ravel(), minlength=len(paths))
    path = os.path.join(out_dir, "focus-stack.png")
    photos.write(path, result, profile)
    return {"path": path, "format": "png", "props": {
        "width": right - left, "height": bottom - top, "photos": len(paths),
        "sharpest_share": [round(float(count) / max(used.sum(), 1), 3) for count in used]}}


def _strength(layer, calm):
    """How much detail there is around every point of a layer."""
    return cv2.GaussianBlur(np.square(layer).sum(axis=2), (0, 0), calm)
