"""Take the printing dots out of a scan of a printed picture.

A press prints a photo as rows of small dots, each ink at its own angle. A scan shows them, and
they turn into wavy bands (moire) as soon as the scan is resized or printed again. This finds how
far apart the dots are and where they are, mixes them into even tones without mixing across the
edges of the picture, and leaves the parts without dots, such as plain text, as they were. Dots
run in even rows and the lines of the picture do not: that tells the two apart, also where a
letter is thinner than the dots.
"""
import math
import os

import cv2
import numpy as np

import photos
import portrait

TILE = 256                  # the picture is looked at in squares of this many pixels
MOST = 600                  # squares looked at, spread over the picture
CLOSEST, WIDEST = 2.5, 12.0     # dot spacing in pixels that is found without being told
GIVEN = (2.5, 64.0)         # dot spacing that can be asked for
CLEAR = 200.0               # a row of dots stands this far above its surroundings in the spectrum
SURE = 5000.0               # one square alone is believed when its rows stand this far above them
ALONE = 8.0                 # and this far above what lies before and behind it, unlike an edge
PARTNER = 0.08              # the second row direction: same spacing and a right angle, within this
COARSER = 0.3               # a pattern is the overtone of a coarser one that is this strong beside it
COARSE = tuple((a, sign * b, a * a + b * b) for a, b in ((1, 1), (2, 1), (1, 2), (3, 1), (1, 3), (3, 2), (2, 3))
               for sign in (1, -1))         # where its rows lie: it is their overtone a steps along and b across
AGREE = 0.06                # squares count for one screen when their spacing differs by less
ROW = (0.9, 1.15)           # rows of dots lie between these shares of the dot rate
INKS = 8                    # row directions followed: four inks, two directions each
FAINT = 0.03                # a row direction this much weaker than the strongest is no ink of its own
STOP = {1: 0.9, 2: 0.6}     # mixing is complete from this share of the dot rate: one ink, several
LEFT = 0.003                # what is left of a pattern at that rate
TONE = 0.1                  # tones this far apart are different things, and their dots are not mixed
TURNS = 2                   # times the edges of the larger things are found again
FINE = 32                   # the tone of a pixel is read to this part of the step between two such tones
FOLLOW = 1.5                # dot spacings over which the strength of a row of dots is read
SEED = 0.25                 # blur, in dot spacings, of the scan without its rows before the edges are found in it
REGION = 2.0                # rows are followed over this many dot spacings
WIDE = 6.0                  # and counted over this many
SHARE = (0.08, 0.12)        # share of the fine detail that is rows of dots: none of the effect, all of it
HERE = (0.08, 0.12)         # the same share within the few dot spacings around a place
SPOT = 0.75                 # dot spacings over which the detail at a place itself is read
FADED = 0.25                # less of the detail around a place than this lies at the place: it is beside a print, not in it
RIM = 2.0                   # dot spacings a print is taken to reach past its last rows, so its rim is cleaned in full
PAPER = (4.0, 0.8)          # no paper within this many dot spacings: nothing there is this light, of the lightest
FILL = 8.0                  # edges and lines this many dot spacings wide inside a print count as print
APART = 0.55                # dot spacings around ink that belong with it: more clear paper than that keeps two things apart
DARK = 0.9                  # ink is darker than this share of the paper
OWN = 0.1                   # a thing apart from the prints is one itself with rows on this share of its ink
SPECK = 2.0                 # dot spacings: a thing smaller than this both ways is too small to tell from a dot or two
BESIDE = (3.0, 0.25)        # rows are a thing's own when, of the strongest within this many dot spacings, they have this share
UNSURE = 0.05               # with the spacing given, less of the picture than this changed: say how to go on
AREAS = ("dots", "all")


def _grid(size):
    fy = np.fft.fftfreq(size).astype(np.float32)[:, None]
    fx = np.fft.rfftfreq(size).astype(np.float32)[None, :]
    return fy, fx, np.hypot(fy, fx)


def _squares(planes):
    """Power spectra of squares spread over the picture, the planes added up."""
    high, wide = planes[0].shape
    size = TILE
    while size > min(high, wide):
        size //= 2
    if size < 64:
        return None
    ys = np.unique(np.rint(np.linspace(0, high - size, -(-high // size))).astype(int))
    xs = np.unique(np.rint(np.linspace(0, wide - size, -(-wide // size))).astype(int))
    spots = [(y, x) for y in ys for x in xs]
    if len(spots) > MOST:
        spots = [spots[i] for i in np.rint(np.linspace(0, len(spots) - 1, MOST)).astype(int)]
    window = np.outer(np.hanning(size), np.hanning(size)).astype(np.float32)
    powers = np.empty((len(spots), size, size // 2 + 1), np.float32)
    for i, (y, x) in enumerate(spots):
        total = 0.0
        for plane in planes:
            piece = plane[y:y + size, x:x + size]
            total = total + np.abs(np.fft.rfft2((piece - piece.mean()) * window)) ** 2
        powers[i] = total
    return size, powers


def _rings(size, lowest, highest):
    """Each place of a spectrum belongs to a ring of about one rate; -1 outside the rates looked at."""
    radius = _grid(size)[2]
    ring = np.floor(np.log(np.maximum(radius, 1e-9) / lowest) / math.log(1.12)).astype(int)
    ring[(radius < lowest) | (radius > highest)] = -1
    return ring


def _stand_out(powers, ring):
    """How far each place stands above the usual level of its ring."""
    out = np.zeros_like(powers)
    for r in range(ring.max() + 1):
        here = ring == r
        if here.sum() < 8:
            continue
        floor = np.median(powers[:, here], axis=1)
        out[:, here] = powers[:, here] / np.maximum(floor, 1e-20)[:, None]
    return out


def _at(power, by, bx):
    """The strongest value around a place given in whole steps, also left of the middle."""
    size = power.shape[0]
    best = 0.0
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            y, x = by + dy, bx + dx
            if x < 0:
                y, x = -y, -x
            if x <= size // 2:
                best = max(best, float(power[y % size, x]))
    return best


def _alone(power, by, bx):
    """How far a place stands above what lies four steps nearer to and further from the middle."""
    length = math.hypot(by, bx)
    if length < 6:
        return 0.0
    beside = 0.0
    for sign in (-1, 1):
        scale = (length + 4 * sign) / length
        beside = max(beside, _at(power, round(by * scale), round(bx * scale)))
    return float(power[by % power.shape[0], bx]) / max(beside, 1e-20)


def _tops(power, clear, count, least):
    """The clearest single places of one spectrum as (steps down, steps across), strongest first."""
    size = power.shape[0]
    flat = np.argsort(clear, axis=None)[::-1][:count * 12]
    found = []
    for index in flat:
        y, x = divmod(int(index), clear.shape[1])
        if clear[y, x] < least:
            break
        by = y if y < size // 2 else y - size
        if any(abs(by - py) <= 2 and abs(x - px) <= 2 for py, px in found):
            continue
        if x == 0 and by < 0:
            continue                    # the left edge holds every place twice
        if float(power[y, x]) < _at(power, by, x) or _alone(power, by, x) < ALONE:
            continue
        found.append((by, x))
        if len(found) == count:
            break
    return found


def _strongest_near(power, clear, by, bx, reach):
    """(clearness, power, steps) of the strongest place within reach of a place."""
    size, best = power.shape[0], (0.0, 0.0, (by, bx))
    span = range(-int(math.ceil(reach)), int(math.ceil(reach)) + 1)
    for dy in span:
        for dx in span:
            if dy * dy + dx * dx > reach * reach:
                continue
            y, x = by + dy, bx + dx
            if x < 0:
                y, x = -y, -x
            if x > size // 2:
                continue
            value = float(power[y % size, x])
            if value > best[1]:
                best = (float(clear[y % size, x]), value, (y, x))
    return best


def _blocks(by, bx, size):
    """Whether a place is one of those where the 8 and 16 pixel blocks of a JPEG file show."""
    return all(abs(v * 16 / size - round(v * 16 / size)) * size / 16 < 0.6 for v in (by, bx))


def _rows(power, clear, blocks=False):
    """The steps of the strongest row of dots in one square, or None when it holds no dots.

    Dots stand in rows two ways, at a right angle and equally far apart. That sets them apart from
    lines of text, fences and stripes, which repeat one way only. A pattern that also shows at a
    coarser rate it fits into is the overtone of that, such as of ruled lines or of dots that are
    too far apart to be looked for.
    """
    size = power.shape[0]
    tops = _tops(power, clear, 6, CLEAR)
    tops.sort(key=lambda t: -float(power[t[0] % size, t[1]]))
    tried = set()
    while tops:
        by, bx = tops.pop(0)
        if (by, bx) in tried or (-by, -bx) in tried:
            continue
        tried.add((by, bx))
        if blocks and _blocks(by, bx, size):
            continue
        strength = float(power[by % size, bx])
        length = math.hypot(by, bx)
        reach = PARTNER * length + 1.0
        partner = _strongest_near(power, clear, -bx, by, reach)
        if partner[0] < CLEAR / 4 or partner[1] < 0.01 * strength:
            continue
        # Where a coarser pattern would show that puts a mark here too: anywhere on the way from
        # the middle, as ruled lines do, and where the rows of a coarser screen of dots lie.
        coarser = [(by * part / length, bx * part / length) for part in range(4, int(0.9 * length))]
        coarser += [((ay * by - ax * bx) / part, (ay * bx + ax * by) / part) for ay, ax, part in COARSE]
        below = None
        for cy, cx in coarser:
            if math.hypot(cy, cx) >= 4:
                near = _strongest_near(power, clear, round(cy), round(cx), 1.5)
                if near[0] >= CLEAR / 2 and near[1] >= COARSER * strength and (below is None or near[1] > below[1]):
                    below = near
        if below is None:
            return by, bx
        # Small hard dots mark their overtones more clearly than their own rate, which is then
        # not among the clearest places. It is looked at in its turn, and has to pass as they do.
        cy, cx = below[2]
        cy = cy if cy < size // 2 else cy - size
        if below[0] >= CLEAR and _alone(power, cy, cx) >= ALONE:
            tops.insert(0, (cy, cx))
    return None


def _exact(power, by, bx):
    """A place to a fraction of a step: the middle of the power around it."""
    size, weight, sy, sx = power.shape[0], 0.0, 0.0, 0.0
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            y, x = by + dy, bx + dx
            if x < 0 or x > size // 2:
                continue
            value = float(power[y % size, x])
            weight, sy, sx = weight + value, sy + value * dy, sx + value * dx
    return (by + sy / weight) / size, (bx + sx / weight) / size


def _square(fy, fx, others):
    """Whether a row direction has its partner: equally far apart and at a right angle."""
    length = math.hypot(fy, fx)
    return any(abs(math.hypot(oy, ox) - length) <= PARTNER * length
               and abs(fy * oy + fx * ox) <= 0.12 * length * math.hypot(oy, ox) for oy, ox in others)


def find(planes, spacing=0.0, blocks=False):
    """What kind of dots a picture holds, or None when it holds none.

    planes: the colour planes as float32. spacing: the dot spacing in pixels when it is known.
    blocks: the picture was stored as JPEG, whose blocks of 8 pixels also repeat evenly.
    Returns {"spacing": pixels, "rows": [(fy, fx)], "angles": [degrees], "inks": count}. rows are
    the directions the dots repeat in, in turns per pixel, strongest first. Each ink has two, and
    one angle.
    """
    squares = _squares(planes)
    if squares is None:
        return None
    size, powers = squares
    if spacing:
        rate, chosen = 1.0 / spacing, np.arange(len(powers))
    else:
        # Dots further apart than can be found are still looked for, so that their overtones,
        # which do lie in reach, are not taken for a finer screen.
        ring = _rings(size, 1.0 / (2.2 * WIDEST), 0.5)
        clear = _stand_out(powers, ring) * (_grid(size)[2] <= 1.0 / CLOSEST)
        rates, sure = {}, False
        for i in range(len(powers)):
            rows = _rows(powers[i], clear[i], blocks)
            if rows is not None:
                rate = math.hypot(*_exact(powers[i], *rows))
                if rate * WIDEST >= 1:
                    rates[i] = rate
                    sure = sure or clear[i][rows[0] % size, rows[1]] >= SURE
        if not rates:
            return None
        # Most squares agree on one screen. A few may hold something else that repeats.
        rate = max(rates.values(), key=lambda r: (sum(abs(o - r) <= AGREE * r for o in rates.values()), -r))
        chosen = np.array([i for i, r in rates.items() if abs(r - rate) <= AGREE * rate])
        if len(chosen) < 2 and len(powers) > 2 and not sure:
            return None                 # one faint square among many is a texture, not a print
        rate = float(np.median([rates[i] for i in chosen]))
    mean = powers[chosen].mean(axis=0)
    level = _stand_out(mean[None], _rings(size, ROW[0] * rate, min(0.5, ROW[1] * rate)))[0]
    rows = []
    for by, bx in _tops(mean, level, 2 * INKS, CLEAR / 2):
        if not (blocks and not spacing and _blocks(by, bx, size)):
            rows.append((float(mean[by % size, bx]),) + _exact(mean, by, bx))
    rows.sort(reverse=True)
    rows = [row for row in rows[:INKS] if row[0] >= 0.002 * rows[0][0]]
    places = [(fy, fx) for _, fy, fx in rows]
    if not spacing and not any(_square(fy, fx, places) for fy, fx in places):
        return None
    turned = angles([(fy, fx) for strength, fy, fx in rows if strength >= FAINT * rows[0][0]])
    return {"spacing": spacing or 1.0 / rate, "rows": places, "angles": turned, "inks": len(turned)}


def angles(rows):
    """The angles the screens of a print are turned by, in degrees from 0 up to 90, one for each ink."""
    out = []
    for fy, fx in rows:
        angle = math.degrees(math.atan2(fy, fx)) % 90
        if all(min(abs(angle - other), 90 - abs(angle - other)) > 5 for other in out):
            out.append(angle)
    return sorted(max(0.0, round((a + 0.5) % 90 - 0.5, 1)) for a in out)


def _carrier(shape, fy, fx):
    """One wave across the picture as its cosine and sine."""
    ys = (2 * math.pi * fy) * np.arange(shape[0], dtype=np.float32)[:, None]
    xs = (2 * math.pi * fx) * np.arange(shape[1], dtype=np.float32)[None, :]
    cy, sy, cx, sx = np.cos(ys), np.sin(ys), np.cos(xs), np.sin(xs)
    return cy * cx - sy * sx, sy * cx + cy * sx


def _followed(plane, cosine, sine, step, sigma):
    """How strong one wave is around each place, on a grid `step` times coarser, as two parts."""
    small = (max(1, plane.shape[1] // step), max(1, plane.shape[0] // step))
    parts = []
    for wave in (cosine, sine):
        part = cv2.resize(plane * wave, small, interpolation=cv2.INTER_AREA)
        parts.append(cv2.GaussianBlur(part, (0, 0), sigma))
    return parts


def _mixed(lights, guide, sigma):
    """Each plane with its dots mixed, but only among pixels that are alike in `guide`.

    A plain blur also mixes a black line into the colour beside it, and the line comes out thin
    and grey. Here a pixel takes from its surroundings only where the guide has about its own
    tone, so the dots of one area are mixed with each other and not with what lies across an edge.
    """
    low, high = float(guide.min()), float(guide.max())
    if high - low < 1e-6:
        return [cv2.GaussianBlur(light, (0, 0), sigma) for light in lights]
    count = int(math.ceil((high - low) / TONE)) + 1
    gap = (high - low) / (count - 1)
    place = np.rint((guide - low) * (FINE / gap)).astype(np.int32)      # the tone of each pixel, in small steps
    tones = np.arange(int(place.max()) + 1, dtype=np.float32) / FINE
    step = max(1, int(sigma / 1.5))
    size = (guide.shape[1], guide.shape[0])
    small = (max(1, size[0] // step), max(1, size[1] // step))

    def around(plane):
        if step == 1:
            return cv2.GaussianBlur(plane, (0, 0), sigma)
        coarse = cv2.GaussianBlur(cv2.resize(plane, small, interpolation=cv2.INTER_AREA), (0, 0), sigma / step)
        return cv2.resize(coarse, size, interpolation=cv2.INTER_LINEAR)

    sums, weights = [np.zeros_like(light) for light in lights], np.zeros_like(guide)
    for tone in range(count):
        alike = np.exp(((tones - tone) * gap) ** 2 / (-2 * TONE * TONE))[place]
        counts = np.clip(1 - np.abs(tones - tone), 0, 1)[place]     # each pixel reads the two tones nearest to its own
        weights += counts * around(alike)
        for light, total in zip(lights, sums):
            total += counts * around(alike * light)
    return [total / np.maximum(weights, 1e-6) for total in sums]


def _without(plane, rows, spacing):
    """The plane without its rows of dots.

    Each row is a wave of one rate and direction whose strength follows the picture. That strength
    is read over a few dots and the wave taken away. What is not in even rows stays as it was,
    also when it is finer than the dots: the thin strokes of small print over a tint.
    """
    step = max(1, int(spacing / 2))
    size = (plane.shape[1], plane.shape[0])
    out = plane.copy()
    for fy, fx in rows:
        cosine, sine = _carrier(plane.shape, fy, fx)
        for wave, part in zip((cosine, sine), _followed(plane, cosine, sine, step, FOLLOW * spacing / step)):
            out -= 2 * cv2.resize(part, size, interpolation=cv2.INTER_LINEAR) * wave
    return out


def _smooth(lights, top, spacing, strength, stop, rows):
    """The planes as values, without anything as fine as the dots.

    The dots are mixed as light, which is how the eye mixes them on paper: mixing the numbers of
    the file instead makes a print darker than it is. A first look shows where the things in the
    picture are: the scan without its rows of dots, or a plain blur when no rows are known. Each
    turn then mixes the dots within those things only, and so finds their edges more exactly. All
    turns but the last work at half the size: they only have to say where the things are.
    """
    sigma = strength * spacing * math.sqrt(-math.log(LEFT) / (2 * math.pi ** 2)) / stop
    size = (lights[0].shape[1], lights[0].shape[0])
    half = (max(1, size[0] // 2), max(1, size[1] // 2))
    halves = [cv2.resize(light, half, interpolation=cv2.INTER_AREA) for light in lights]
    if rows:
        seen = _without(sum(_values(light, 1.0) for light in lights) / len(lights), rows, spacing)
        guide = cv2.GaussianBlur(cv2.resize(seen, half, interpolation=cv2.INTER_AREA), (0, 0), max(0.3, SEED * strength * spacing / 2))
    else:
        guide = sum(_values(cv2.GaussianBlur(light, (0, 0), sigma / 2), 1.0) for light in halves) / len(halves)
    for _ in range(TURNS - 1):
        guide = sum(_values(plane, 1.0) for plane in _mixed(halves, guide, sigma / 2)) / len(halves)
    guide = cv2.resize(guide, size, interpolation=cv2.INTER_CUBIC)
    return [_values(plane, top) for plane in _mixed(lights, guide, sigma)]


def _where(views, rows, spacing):
    """0 to 1 for each pixel: how far it lies in a part that was printed with dots.

    The detail as fine as the dots is measured twice around each pixel: all of it, and the part
    that runs in the even rows that were found. In a print, a good share of it is rows, also
    where an edge or a deep shadow hides them. The letters and lines of plain text have fine
    detail and no rows, so a text column stays as sharp as it was scanned.

    views: the picture as its lightest and as its darkest colour plane. Dots of a light ink
    show in the darkest plane only, the last dots of a deep shadow in the lightest.
    """
    high, wide = views[0].shape
    step = max(1, int(spacing / 2))
    near, far = REGION * spacing / step, WIDE * spacing / step
    small = (max(1, wide // step), max(1, high // step))
    cover = np.zeros(small[::-1], np.float32)
    close = np.zeros(small[::-1], np.float32)
    own = np.zeros(small[::-1], np.float32)
    reach = 2 * int(round(BESIDE[0] * spacing / step)) + 1
    beside = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (reach, reach))
    for plane in views:
        fine = cv2.GaussianBlur(plane, (0, 0), 0.25 * spacing) - cv2.GaussianBlur(plane, (0, 0), 0.45 * spacing)
        whole = cv2.GaussianBlur(cv2.resize(fine * fine, small, interpolation=cv2.INTER_AREA), (0, 0), near)
        even = np.zeros_like(whole)
        for fy, fx in rows:
            cosine, sine = _carrier(plane.shape, fy, fx)
            for part in _followed(fine, cosine, sine, step, near):
                even += 2 * part * part
        share = cv2.GaussianBlur(even, (0, 0), far) / np.maximum(cv2.GaussianBlur(whole, (0, 0), far), 1e-12)
        cover = np.maximum(cover, np.clip((share - SHARE[0]) / (SHARE[1] - SHARE[0]), 0, 1))
        # Close by, rows only count where there is detail at the place itself: the strength of a
        # print fades out over the paper beside it, and its share of rows does not fade with it.
        spot = cv2.GaussianBlur(cv2.resize(fine * fine, small, interpolation=cv2.INTER_AREA), (0, 0), SPOT * spacing / step)
        here = np.where(spot >= FADED * whole, even / np.maximum(whole, 1e-12), 0)
        here = np.clip((here - HERE[0]) / (HERE[1] - HERE[0]), 0, 1)
        close = np.maximum(close, here)
        # The rows of a print fade out over whatever lies beside it, and there they are much weaker than in the print.
        own = np.maximum(own, np.where(even >= BESIDE[1] * cv2.dilate(even, beside), here, 0))
    tone = cv2.GaussianBlur(cv2.resize(views[0], small, interpolation=cv2.INTER_AREA), (0, 0), 0.5 * spacing / step)
    paper = float(np.percentile(tone, 99))
    reach = 2 * int(round(FILL * spacing / step)) + 1
    ring = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (reach, reach))
    # A wide count reaches out of a print, into a heading or a column beside it. So rows must also be
    # found close by: at the place itself, on both sides of it as around a line inside a print, or in
    # the same patch of ink as in a shadow at the rim of a print. Paper lies between a print and text.
    inside = cv2.morphologyEx(close, cv2.MORPH_CLOSE, ring)
    count, patches = cv2.connectedComponents((tone < PAPER[1] * paper).astype(np.uint8))
    printed = np.zeros(count, bool)
    printed[patches[inside > 0.5]] = True
    printed[0] = False
    inside = np.maximum(inside, printed[patches].astype(np.float32))
    reach = 2 * int(round(RIM * spacing / step)) + 1
    cover = np.minimum(cover, cv2.dilate(inside, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (reach, reach))))
    # Deep shadows of a print hold dots too faint to follow. Plain text always has paper close by.
    reach = 2 * int(round(PAPER[0] * spacing / step)) + 1
    lightest = cv2.dilate(tone, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (reach, reach)))
    cover = np.maximum(cover, np.clip((PAPER[1] * paper - lightest) / (0.1 * paper + 1e-6), 0, 1))
    cover = cv2.morphologyEx(cover, cv2.MORPH_CLOSE, ring)
    cover = cv2.GaussianBlur(cover, (0, 0), max(0.5, spacing / step))
    # All of this reaches a few dot spacings past a print. Nothing of it may cross clear paper to a thing without rows.
    cover[_apart(views[-1], own, spacing, small)] = 0
    return np.clip(cv2.resize(cover, (wide, high), interpolation=cv2.INTER_LINEAR), 0, 1)


def _apart(plane, rows, spacing, small):
    """True where something lies that is no print and has clear paper all around it: a word, a heading, a rule.

    The dots of a print are never further apart than their spacing, so ink with more clear paper
    around it than that is a thing of its own. Such a thing is left exactly as it is unless it
    holds rows of dots itself, however close to a print it lies: what is known about a print
    reaches a few dot spacings past its rim, and must not be taken for something about its neighbour.

    plane: the picture as its darkest colour plane. rows: 0 to 1, where rows of its own were found.
    """
    cell = max(1, int(spacing / 8))
    size = (max(1, plane.shape[1] // cell), max(1, plane.shape[0] // cell))
    light = cv2.resize(plane, size, interpolation=cv2.INTER_AREA)
    paper = float(np.percentile(cv2.GaussianBlur(light, (0, 0), 0.5 * spacing / cell), 99))
    ink = cv2.resize((plane < DARK * paper).astype(np.float32), size, interpolation=cv2.INTER_AREA) > 0
    reach = 2 * max(1, int(round(APART * spacing / cell))) + 1
    around = cv2.dilate(ink.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (reach, reach)))
    count, things, boxes, _ = cv2.connectedComponentsWithStats(around)
    shown = cv2.resize(rows, size, interpolation=cv2.INTER_LINEAR) > 0.5
    inked = np.bincount(things[ink], minlength=count)
    with_rows = np.bincount(things[ink & shown], minlength=count)
    # The last dots of a tint that fades into the paper stand alone too. They go with their print, as far as it reaches.
    longest = np.maximum(boxes[:, cv2.CC_STAT_WIDTH], boxes[:, cv2.CC_STAT_HEIGHT]) - (reach - 1)
    plain = (with_rows < OWN * inked) & (longest * cell >= SPECK * spacing)
    plain[0] = False
    return cv2.resize(plain[things].astype(np.float32), small, interpolation=cv2.INTER_AREA) > 0


def _light(plane, top):
    """Values as light: dots mix on paper the way light does, not the way the numbers of a file do."""
    table = np.arange(top + 1, dtype=np.float64) / top
    table = np.where(table <= 0.04045, table / 12.92, ((table + 0.055) / 1.055) ** 2.4)
    return table.astype(np.float32)[plane]


def _values(light, top):
    light = np.clip(light, 0, 1)
    curved = 1.055 * cv2.pow(light, 1 / 2.4) - 0.055
    return (np.where(light <= 0.0031308, light * 12.92, curved) * top).astype(np.float32)


def clean(picture, spacing=0.0, strength=1.0, area="dots", blocks=False):
    """(picture without its printing dots, what was found or None, share of the picture changed)."""
    top = int(np.iinfo(picture.dtype).max)
    gray = picture.ndim == 2 or bool((picture[..., 0] == picture[..., 1]).all()
                                     and (picture[..., 1] == picture[..., 2]).all())
    planes = [picture] if picture.ndim == 2 else [picture[..., c] for c in range(1 if gray else 3)]
    seen = [plane.astype(np.float32) / top for plane in planes]
    found = find(seen, spacing, blocks)
    if found is None:
        return picture, None, 0.0
    if spacing and area == "dots" and not found["rows"]:
        # Without rows to go by, print and plain text cannot be told apart, and smoothing both would
        # wipe out the text. The picture is kept, with the spacing that is found without being told.
        other = find(seen, 0.0, blocks)
        return picture, {**found, "instead": other["spacing"] if other else 0.0}, 0.0
    spacing = found["spacing"]
    cover, part = None, (slice(None), slice(None))
    if area == "dots" and found["rows"]:
        views = seen if gray else [np.maximum(np.maximum(seen[0], seen[1]), seen[2]),
                                   np.minimum(np.minimum(seen[0], seen[1]), seen[2])]
        cover = _where(views, found["rows"], spacing)
        down, across = np.flatnonzero(cover.max(axis=1) > 0), np.flatnonzero(cover.max(axis=0) > 0)
        if not len(down):
            return picture, found, 0.0
        edge = int(8 * spacing * strength) + 8      # work on the printed part only, with room for the mixing
        part = (slice(max(0, down[0] - edge), down[-1] + 1 + edge), slice(max(0, across[0] - edge), across[-1] + 1 + edge))
    del seen
    # One ink makes rows of dots. Several inks, each at its own angle, also make rosettes about
    # two dots wide, and a print holds no detail finer than that, so the mixing reaches further.
    several = found["inks"] > 1 if found["rows"] else not gray
    lights = [_light(plane[part], top) for plane in planes]
    done = []
    for plane, new in zip(planes, _smooth(lights, top, spacing, strength, STOP[2 if several else 1], found["rows"])):
        whole = plane.copy()
        if cover is None:
            whole[part] = np.rint(np.clip(new, 0, top)).astype(picture.dtype)
        else:
            old, much = plane[part], cover[part]
            mixed = np.rint(np.clip(old + much * (new - old), 0, top)).astype(picture.dtype)
            whole[part] = np.where(much > 0, mixed, old)
        done.append(whole)
    out = done[0] if picture.ndim == 2 else cv2.merge(done * 3 if gray else done)
    return out, found, 1.0 if cover is None else float(cover.mean())


def descreen(path, settings, out_dir):
    spacing = float(settings.get("spacing", 0) or 0)
    strength = float(settings.get("strength", 1))
    area = settings.get("area", "dots")
    if spacing and not GIVEN[0] <= spacing <= GIVEN[1]:
        raise ValueError(f"spacing must be 0 to find it, or between {GIVEN[0]:g} and {GIVEN[1]:g} pixels")
    if not 0.5 <= strength <= 2:
        raise ValueError("strength must be between 0.5 and 2")
    if area not in AREAS:
        raise ValueError(f"area must be one of: {', '.join(AREAS)}")
    picture, alpha, icc = portrait._read_photo(path)
    with open(path, "rb") as f:
        blocks = f.read(2) == b"\xff\xd8"
    threads = cv2.getNumThreads()
    cv2.setNumThreads(1)                # one thread gives the same picture on every computer
    try:
        out, found, share = clean(picture, spacing, strength, area, blocks)
    finally:
        cv2.setNumThreads(threads)
    warnings = []
    if found is None:
        warnings.append("No printing dots were found, so the picture was kept as it is. Dots closer than "
                        f"{CLOSEST:g} pixels cannot be told apart: scan at 600 dpi or more. For dots more than "
                        f"{WIDEST:g} pixels apart, or a screen of lines, give their spacing in pixels.")
    elif not found["rows"] and area == "dots":
        instead = found.get("instead")
        warnings.append(f"No dots {spacing:g} pixels apart were found, so the printed parts could not be told from "
                        "plain text and the picture was kept as it is."
                        + (f" Dots {instead:.3g} pixels apart were found: leave spacing at 0 to take those out."
                           if instead else "")
                        + " To smooth the whole picture for this spacing, text included, use area: all.")
    elif not found["rows"]:
        warnings.append(f"No dots {spacing:g} pixels apart were found, so the whole picture was smoothed "
                        "for that spacing.")
    elif spacing and area == "dots" and share < UNSURE:
        warnings.append(f"Dots {spacing:g} pixels apart were found, but hardly any part of the picture could be told to "
                        "be printed with them, as happens under heavy black lettering. If dots are left, use area: all.")
    if alpha is not None:
        out = np.dstack([out, alpha])
    target = os.path.join(out_dir, "descreened.png")
    photos.write(target, out, icc)
    props = {"format": "png", "width": int(out.shape[1]), "height": int(out.shape[0]),
             "dots_found": bool(found and found["rows"]),
             "spacing": round(found["spacing"], 2) if found else 0,
             "inks": found["inks"] if found and found["rows"] else 0,
             "angles": found["angles"] if found else [],
             "changed": round(share, 4)}
    if warnings:
        props["warnings"] = warnings
    return {"path": target, "format": "png", "props": props}
