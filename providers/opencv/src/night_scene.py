"""Find the sky of a shot, and follow the places where lamps are to burn.

The colours of the sky are learned once from pictures spread over the whole shot and then looked up in every frame, and
each frame's answer leans on the one before it, moved along with the picture. So the sky does not flicker when a cloud
passes or a branch swings. Nothing is downloaded and nothing knows what a tree is: sky is what reaches down from the
top of the picture, is bright and smooth, and has the colours found there.
"""
import cv2
import numpy as np

SIDE = 384               # pictures are searched for sky with this long side
EDGES = np.linspace(6, 90, 22)      # steps in colour that may mark the end of the sky
CALM = 14                # a sky changes less than this from one place to the next
LEAST = .02              # a smaller share of the picture is not called a sky
OWN = .88                # colours that the ground has as well are no sky: this much of them must be the sky's own
GAPS = .09               # sky seen through leaves lies within this share of the picture from the open sky
FEWEST = 6               # points around a lamp that must agree on the movement
LUMA = np.float32([.114, .587, .299])


class Lost(Exception):
    pass


def small(picture, side=SIDE):
    height, width = picture.shape[:2]
    scale = side / max(height, width)
    if scale >= 1:
        return picture.copy()
    return cv2.resize(picture, (max(8, round(width * scale)), max(8, round(height * scale))), interpolation=cv2.INTER_AREA)


def _steps(picture):
    soft = cv2.GaussianBlur(picture, (0, 0), 1).astype(np.float32)
    return np.sqrt(cv2.Sobel(soft, cv2.CV_32F, 1, 0) ** 2 + cv2.Sobel(soft, cv2.CV_32F, 0, 1) ** 2).max(2) / 4


def _down_from_the_top(picture, allowed):
    """The rows above the first clear edge of each column, with the edge strength that best splits the picture in two."""
    edges, rows = _steps(picture), np.arange(len(picture))[:, None]
    flat, best, found = picture.reshape(-1, 3).astype(np.float64), -1, None
    top = np.where(allowed.any(0), allowed.argmax(0), len(picture))
    for strength in EDGES:
        stop = (edges > strength) & (rows >= top) | (rows > top) & ~allowed
        end = np.where(stop.any(0), stop.argmax(0), len(picture))
        sky = (rows >= top) & (rows < end)
        share = sky.mean()
        if not LEAST / 2 < share < .97:
            continue
        # Two calm groups of colours are better than one: small spreads give a high score.
        spread = [np.maximum(np.linalg.eigvalsh(np.cov(flat[part].T)), 0) for part in (sky.ravel(), ~sky.ravel())]
        score = 1 / (2 * np.prod(spread[0]) ** (1 / 3) + np.prod(spread[1]) ** (1 / 3) + 2 * spread[0][-1] ** .5 + 1)
        if score > best:
            best, found = score, sky
    if found is None:
        return None
    # Around a low sun the sky gets brighter faster than some roofs differ from it, and clouds have soft edges of their
    # own. Whatever is joined to the sky without an edge belongs to it, with more patience for what is brighter.
    level = picture @ LUMA
    calm = ((edges < CALM) & (level > np.median(level[found])) | (edges < CALM / 3)) & allowed
    _, names = cv2.connectedComponents((found | calm).astype(np.uint8), connectivity=4)
    return np.isin(names, np.unique(names[found]))


def _could_be_sky(picture):
    """Blue, grey, white or sunset colours, and not dark. Leaves, skin in shade and brick walls are none of these."""
    blue, green, red = (picture[..., i].astype(np.float32) for i in range(3))
    level = picture @ LUMA
    leafy = green > np.maximum(blue, red) + 6
    brown = (red > blue * 1.45) & (level < 105)
    return (level > 85) & ~leafy & ~brown


def _blur_colours(counts):
    for axis in range(3):
        padded = np.pad(counts, [(1, 1) if i == axis else (0, 0) for i in range(3)], mode="edge")
        counts = (np.take(padded, range(0, 32), axis) + 2 * np.take(padded, range(1, 33), axis)
                  + np.take(padded, range(2, 34), axis)) / 4
    return counts


def _bins(picture):
    low = (picture >> 3).astype(np.int32)
    return low[..., 0] * 1024 + low[..., 1] * 32 + low[..., 2]


class Sky:
    """How much of every pixel is sky, from 0 to 1. Ask for the frames in order."""

    def __init__(self, pictures, box=None):
        self.colours, self.before, self.share = None, None, 0.0
        height, width = pictures[0].shape[:2]
        self.allowed = np.ones((height, width), bool)
        if box is not None:
            left, top, right, bottom = np.rint(np.float32(box) * [width, height, width, height]).astype(int)
            self.allowed[:] = False
            self.allowed[top:bottom, left:right] = True
        self.flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
        skies, kept = [], []
        for picture in pictures:
            sky = _down_from_the_top(picture, self.allowed)
            if sky is None:
                continue
            good = sky & _could_be_sky(picture)
            # Most of what reaches down from the top has to look like sky, or it is a ceiling, a wall or a hill.
            if good.sum() > .6 * sky.sum() and good.mean() > LEAST / 2:
                skies.append(good)
                kept.append(picture)
        if len(skies) < max(1, len(pictures) / 4):
            return
        for _ in range(2):          # the second time, sky between branches is no longer counted as ground
            counts = [_blur_colours(np.bincount(np.concatenate([_bins(p)[(s == side) & self.allowed] for p, s in zip(kept, skies)]),
                                                minlength=32768).reshape(32, 32, 32).astype(np.float64)).ravel()
                      for side in (True, False)]
            self.colours = (counts[0] / (counts[0] + counts[1] + .5)).astype(np.float32)
            skies = [self._look(p) > .5 for p in kept]
        self.share = float(np.mean([s.mean() for s in skies])) * len(kept) / len(pictures)
        own = np.concatenate([self.colours[_bins(p)[s]] for p, s in zip(kept, skies)])
        if self.share < LEAST or own.mean() < OWN:
            self.colours, self.share = None, 0.0

    def _look(self, picture):
        sure = cv2.GaussianBlur(self.colours[_bins(picture)], (0, 0), .8) * (self.allowed & _could_be_sky(picture))
        _, names = cv2.connectedComponents((sure > .5).astype(np.uint8), connectivity=4)
        rows = np.flatnonzero(self.allowed.any(1))
        edge = np.unique(names[rows[0]:rows[0] + max(2, len(names) // 60)])
        open_sky = np.isin(names, edge[edge > 0])
        if not open_sky.any():
            return np.zeros_like(sure)
        return sure * (cv2.distanceTransform((~open_sky).astype(np.uint8), cv2.DIST_L2, 3) <= GAPS * len(names))

    def read(self, picture):
        """The sky in a small picture, steadied by the small picture before it."""
        if self.colours is None:
            return None
        sky, grey = self._look(picture), cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)
        if self.before is not None:
            old, old_grey = self.before
            move = self.flow.calc(grey, old_grey, None)
            height, width = grey.shape
            x, y = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
            x, y = x + move[..., 0], y + move[..., 1]
            came = cv2.remap(old, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            same = cv2.absdiff(cv2.remap(old_grey, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), grey)
            trust = .75 * np.exp(-(cv2.blur(same.astype(np.float32), (3, 3)) / 9) ** 2)
            sky = sky + trust * (came - sky)
        self.before = sky, grey
        return sky


def sharpen(sky, picture, full):
    """Bring a small sky up to the full picture along its real edges, and take its light out of what is in front of it.

    Gives the share of sky in every pixel and the picture without that share, so no bright rim is left around leaves.

    Along the edge every pixel is a mix of the sky and the thing in front of it, as in hair and twigs. How much of each
    follows from how bright the pixel is compared with the clear sky and the clear ground next to it. Where the two are
    equally bright that says nothing, and a guided filter places the edge.
    """
    guide, reach = picture[..., 0].astype(np.float32) / 255, max(12, len(sky) // 14)

    def mean(values, side=9):
        return cv2.blur(values, (side, side), borderType=cv2.BORDER_REFLECT)

    middle, level = mean(guide), mean(sky)
    slope = (mean(guide * sky) - middle * level) / (mean(guide * guide) - middle ** 2 + 4e-4)
    square = np.ones((3, 3), np.uint8)
    above = (cv2.erode(sky, square, iterations=2) > .8).astype(np.float32)
    # Birds, wires and twigs are too thin for that: of them only the darkest pixels are free of sky.
    light = (picture @ LUMA).astype(np.float32)
    core = (sky < .5) & (light <= cv2.erode(light, square, iterations=2) + 6)
    below = np.maximum(cv2.dilate(sky, square, iterations=2) < .1, .25 * core).astype(np.float32)
    weights = [mean(part, 2 * reach + 1)[..., None] for part in (above, below)]
    colours = picture.astype(np.float32) / 255
    clear, dark = (mean(part[..., None] * colours, 2 * reach + 1) / np.maximum(weight, 4e-4)
                   for part, weight in zip((above, below), weights))
    gap = np.maximum(clear - dark, 0)           # by how much the sky is brighter, in each colour
    size = np.sqrt((gap ** 2).sum(2))
    sure = np.clip((size - .15) / .2, 0, 1) * (np.minimum(*weights)[..., 0] > 4e-4)
    sure = mean(cv2.erode(sure.astype(np.float32), square), 3)
    ways = gap / np.maximum(size, .15)[..., None] ** 2
    plan = np.dstack([mean(slope), mean(level - slope * middle), sure, ways, (ways * dark).sum(2)]).astype(np.float32)
    plan = cv2.resize(plan[..., :4], full.shape[1::-1]), cv2.resize(plan[..., 4:], full.shape[1::-1])
    clear = cv2.resize((clear * sure[..., None]).astype(np.float32), full.shape[1::-1])
    whole, full = full, full.astype(np.float32) / 255
    filtered = np.clip((plan[0][..., 0] * full[..., 0] + plan[0][..., 1] - .04) / .92, 0, 1)
    share = plan[0][..., 3] * full[..., 0] + plan[1][..., 0] * full[..., 1] + plan[1][..., 1] * full[..., 2] - plan[1][..., 2]
    share = filtered + plan[0][..., 2] * (np.clip((share - .05) / .7, 0, 1) - filtered)
    front = whole.copy()
    edge = (share > .02) & (share < .98)
    part = share[edge][:, None]
    left = np.clip((full[edge] - part * clear[edge]) / np.maximum(1 - part, .15), 0, full[edge])
    front[edge] = 255 * np.minimum(left, left.min(1, keepdims=True) * 1.2 + .04 + .5 * (1 - part) * left)    # no red rims
    return share, front


def same_shot(a, b):
    """False across a cut: neither the layout nor the colours of two small pictures agree."""
    first, second = ((cv2.resize(p, (32, 18), interpolation=cv2.INTER_AREA) @ LUMA).ravel() for p in (a, b))
    first, second = first - first.mean(), second - second.mean()
    layout = (first @ second + 1) / (np.sqrt((first @ first) * (second @ second)) + 1)      # two plain pictures agree
    tones = [np.bincount(((p >> 6).astype(int) @ [16, 4, 1]).ravel(), minlength=64) / (p.size / 3) for p in (a, b)]
    return layout > .5 or np.minimum(*tones).sum() > .6


def follow(frames, start, place, near):
    """Where a place of frame `start` is in every frame, with its size: an array of x, y, scale.

    `frames` are grey pictures that can be read in any order; `near` is how far around the place points are used.
    """
    reference, place = np.array(frames[start]), np.float32(place)
    height, width = reference.shape
    look = {"winSize": (21, 21), "maxLevel": 4}

    def points(frame, where, reach):
        mask = np.zeros(frame.shape, np.uint8)
        cv2.circle(mask, tuple(int(v) for v in np.rint(where)), int(reach), 255, -1)
        found = cv2.goodFeaturesToTrack(frame, 160, .01, 4, mask=mask)
        return np.empty((0, 1, 2), np.float32) if found is None else found

    def moved(a, b, found):
        there, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, found, None, **look)
        back, ok2, _ = cv2.calcOpticalFlowPyrLK(b, a, there, None, **look)
        return there, (ok.ravel() > 0) & (ok2.ravel() > 0) & (np.abs(back - found).max((1, 2)) < 1)

    def fit(a, b):
        if len(a) < FEWEST:
            return None, None
        move, agree = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=1.5)
        if move is None or agree.sum() < max(FEWEST, .35 * len(a)) or not .1 < np.hypot(*move[:, 0]) < 10:
            return None, None
        return move, agree.ravel() > 0

    while len(first := points(reference, place, near)) < 3 * FEWEST and near < max(width, height):
        near *= 1.6             # a lamp on a plain wall is followed by what is further away
    if len(first) < FEWEST:
        raise Lost("the picture around a lamp is too plain to follow")
    path = np.zeros((len(frames), 3), np.float32)
    path[start] = *place, 1
    for step, end in ((1, len(frames)), (-1, -1)):
        previous, here, origin = reference, first, first
        for i in range(start + step, end, step):
            frame = np.array(frames[i])
            there, good = moved(previous, frame, here) if len(here) else (here, np.zeros(0, bool))
            move, agree = fit(origin[good], there[good])
            if move is None:
                x, y = path[i - step, :2]
                margin = .08 * width
                if margin < x < width - margin and margin < y < height - margin:
                    raise Lost(i)
                speed = path[i - step] - path[i - 2 * step] if 0 <= i - 2 * step < len(frames) and i - step != start else 0
                for j in range(i, end, step):       # it left the picture: let its glow drift out with it
                    path[j] = path[j - step] + speed
                    path[j, 2] = path[i - step, 2]
                break
            # Compare with the marked frame itself, so small errors do not add up along the way.
            straight = cv2.warpAffine(frame, move, (width, height), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
            settled, sure = moved(reference, straight, first)
            nudge, _ = fit(first[sure], settled[sure])
            if nudge is not None and np.abs(nudge @ [*place, 1] - place).max() < 3:
                move = (np.vstack([move, [0, 0, 1]]) @ np.vstack([nudge, [0, 0, 1]]))[:2]
            size = float(np.hypot(*move[:, 0]))
            path[i] = *(move @ [*place, 1]), size
            here, origin = there[good][agree], origin[good][agree]
            if len(here) < .6 * len(first):
                more = points(frame, path[i, :2], near * size)
                if len(more):
                    here = np.concatenate([here, more])
                    origin = np.concatenate([origin, cv2.transform(more, cv2.invertAffineTransform(move)).astype(np.float32)])
            previous = frame
    return path
