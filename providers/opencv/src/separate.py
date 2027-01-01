"""Cut a flatbed scan of several photos into one straight picture each.

People scan a stack of old prints four or six at a time, and then have one wide picture of the
scanner lid with photos lying on it, each a little crooked. Here every photo is found, turned
straight by its own edges, and cut out at the full quality of the scan.

A photo is found in two steps. First, everything that does not look like the lid is gathered into
things, and each thing gets a rough frame. Then each edge of the frame is followed closely on the
full scan: the lid is even, so along an edge of the paper the average across many pixels shows a
step that no single pixel shows. That also finds the white rim of a print on a white lid, and it
tells the thin shadow beside a print from the print itself.
"""
import itertools
import math
import os
import struct
import zipfile
import zlib

import cv2
import numpy as np

import photos

LOOK = 1600                 # the scan is searched at this many pixels along its longer side
RIM = 0.03                  # the part of the scan along its four sides where the lid is most likely to show
EVEN = 0.02                 # a place is even when its tone changes less than this from pixel to pixel
NEAR = 0.1                  # a tone this close to the lid's, along the sides of the scan, is the lid in shade
CLOSE = 0.04                # and anywhere, a tone this close to what the lid has there by its shade
SHADE = 0.04                # the lid's tone is followed over this share of the scan, since a lid is rarely lit evenly
OFF = (0.045, 8.0)          # not the lid: this far from its tone, and this many times the grain of the lid
FAINT = (0.0008, 3.5, 0.4)  # the edge of pale paper on a pale lid: this much change a pixel, this many times the
                            # lid's own, and an edge that began is followed while it keeps this share of that
SMALLEST = (2.0, 10.0)      # percent of the scan's shorter side: smallest photo that can be asked for, and the default
BLOCK = (16, 0.25, 0.3, 1.25)   # a JPEG file: an edge rings this many pixels into its blocks, with this share of its
                            # strength at most; and next to the step between two plain blocks, how much an edge
                            # changes a pixel when blurred, and how far a tone has to leave the lid
BREAK = 5                   # pixels: a break this long in an outline is closed
SPECK = 0.0075              # a speck of dust is smaller than this share of the scan's longer side
STRIP = (0.1, 0.9)          # the scanner's frame shows within this share of the scan from a side, along this share of it
THIN = 6.0                  # a thing this many times longer than wide is a strip of the scanner's frame, not a photo
INSIDE = 0.3                # a thing with this share of itself inside another's frame is a part of it
EDGE = 0.04                 # a line on the frame of a thing is in it: the frame counts as this much larger, as a share of its shorter side
NEARBY = 0.12               # a line this near a thing, as a share of its shorter side, is its rim or its shadow
STRAIGHT = 0.5              # an outline runs one way when this share of it does
PIECES = (24, 6)            # an edge is followed in this many pieces, each four pixels long at least, and in no fewer than this
REACH = (0.08, 0.12, 5.0)   # an edge is looked for this far inside and outside the rough frame, as shares of the
                            # shorter side, and outside it by this many pixels at least, also beside another thing
PIECE = 6.0                 # pieces of one photo: their frames lie this many pixels into each other at least
STEP = (0.006, 6.0)         # an edge: the tone leaves the lid's by this much, and by this many times the grain
SHADOW = (0.008, 5, 0.1)         # the shadow beside a photo is no wider than this share of its shorter side, or this many pixels
SURE = 0.25                 # an edge goes by the pieces that are sure when this share of them are
AGREE = (1.5, 0.55)         # pieces lie on one line within this many pixels, and this share of them must
TURN = 0.05                 # degrees: a photo that lies straighter than this is cut without being turned
MOST = 60                   # photos in one scan: with more it is refused, so that none is left out without a word
FILLS = 0.85                # one thing over this share of the scan, with no edge of its own, is the scan itself
WHOLE = 0.92                 # one photo fills this share of its frame at least; two that touch fill less
SIZES = (64, 150_000_000)    # pixels: the smallest side of a scan, and the most it may hold (a full sheet at 1200 dpi)
STAMP = (1980, 1, 1, 0, 0, 0)
FORMATS = ("png", "jpeg")
GROUNDS = ("auto", "light", "dark")


class Unsuitable(ValueError):
    """A picture that cannot be a scan of photos, or one that holds too many. fix: what to do about it, if that is
    something else than scanning again."""

    def __init__(self, message, fix=None):
        super().__init__(message)
        self.fix = fix


def _ground(small, want):
    """(the tone of the lid at every place, its grain). The lid is what is even and shows along the sides."""
    high, wide = small.shape[:2]
    gray = small.mean(axis=2)
    soft = cv2.GaussianBlur(gray, (0, 0), 1.0)
    slope = cv2.magnitude(cv2.Sobel(soft, cv2.CV_32F, 1, 0), cv2.Sobel(soft, cv2.CV_32F, 0, 1)) / 4
    even = slope < EVEN
    band = max(2, int(round(RIM * min(high, wide))))
    rim = np.zeros((high, wide), bool)
    rim[:band], rim[-band:], rim[:, :band], rim[:, -band:] = True, True, True, True
    tones = small[rim & even]
    if want == "light":
        tones = tones[tones.mean(axis=1) > 0.55]
    elif want == "dark":
        tones = tones[tones.mean(axis=1) < 0.45]
    if len(tones) < 16:
        tones = small[even] if even.sum() >= 16 else small.reshape(-1, 3)
    keys = (np.clip(tones, 0, 0.999) * 16).astype(np.int32)
    keys = keys[:, 0] * 256 + keys[:, 1] * 16 + keys[:, 2]
    most = np.bincount(keys, minlength=4096).argmax()
    lid = np.median(tones[keys == most], axis=0).astype(np.float32)
    # A lid is rarely lit evenly: it is lighter where it lies flat on the glass and darker where a thick album holds
    # it up. That changes smoothly from side to side, so a curved sheet is laid through the lid that shows along the
    # sides, and then through everything even that lies close to the sheet. A dark photo on a dark lid lies further
    # from the sheet than the lid ever does, and so it is not taken for lid in shade. The sheet is laid on a picture
    # eight times smaller, which is plenty for something that changes this slowly.
    less = (max(1, wide // 8), max(1, high // 8))
    tiny = cv2.resize(small, less, interpolation=cv2.INTER_AREA)
    calm = cv2.resize(even.astype(np.float32), less, interpolation=cv2.INTER_AREA) > 0.9
    x, y = np.meshgrid(np.linspace(-1, 1, less[0], dtype=np.float32), np.linspace(-1, 1, less[1], dtype=np.float32))
    terms = np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], axis=-1)
    sheet = np.broadcast_to(lid, tiny.shape).astype(np.float32)
    edge = cv2.resize(rim.astype(np.float32), less, interpolation=cv2.INTER_AREA) > 0.5
    chosen = edge & calm & (np.abs(tiny - lid).max(axis=2) < NEAR)
    for _ in range(3):
        if chosen.sum() < 4 * terms.shape[-1]:
            break
        fit = np.linalg.lstsq(terms[chosen], tiny[chosen], rcond=None)[0]
        sheet = (terms @ fit).astype(np.float32)
        chosen = calm & (np.abs(tiny - sheet).max(axis=2) < CLOSE)
    alike = even & (np.abs(small - cv2.resize(sheet, (wide, high), interpolation=cv2.INTER_LINEAR)).max(axis=2) < CLOSE)
    # What the sheet leaves over is followed from place to place: the lid is not exactly a curved sheet either.
    sigma = SHADE * max(less)
    weight = cv2.GaussianBlur(cv2.resize(alike.astype(np.float32), less, interpolation=cv2.INTER_AREA), (0, 0), sigma)
    tones = cv2.GaussianBlur(cv2.resize(small * alike[..., None], less, interpolation=cv2.INTER_AREA), (0, 0), sigma)
    field = np.where(weight[..., None] > 0.02, tones / np.maximum(weight, 1e-6)[..., None], sheet).astype(np.float32)
    field = cv2.resize(field, (wide, high), interpolation=cv2.INTER_LINEAR)
    rest = np.abs(gray - cv2.GaussianBlur(gray, (0, 0), 2.0))[alike]
    grain = float(1.4826 * np.median(rest)) if len(rest) else 0.0
    return field, lid, grain, alike


def _run(points):
    """Which way the outline of a thing runs, as two sums. The sides of a photo are straight and square to each
    other, so counted by quarter turns they all run one way, however many of them show."""
    reach = 16
    if len(points) < 4 * reach:
        return np.zeros(2)
    ahead = np.roll(points, -reach, axis=0) - points
    angle = 4 * np.arctan2(ahead[:, 1], ahead[:, 0])
    return np.array([np.cos(angle).sum(), np.sin(angle).sum()])


def _frame(points, run=None, count=0):
    """(centre, (width, height), turn in degrees from -45 to 45) of a frame around the points.

    With the way the outline runs the frame lies that way. That holds for a corner of a photo or one side of it
    too, where the smallest frame around the points may lie askew. Without it, the smallest frame."""
    if run is not None and count and math.hypot(*run) >= STRAIGHT * count:
        turn = math.degrees(math.atan2(run[1], run[0])) / 4
        across = np.array([math.cos(math.radians(turn)), math.sin(math.radians(turn))])
        down = np.array([-across[1], across[0]])
        x, y = points @ across, points @ down
        middle = across * (x.min() + x.max()) / 2 + down * (y.min() + y.max()) / 2
        return (float(middle[0]), float(middle[1])), (float(x.max() - x.min()), float(y.max() - y.min())), turn
    (cx, cy), (wide, high), turn = cv2.minAreaRect(np.asarray(points, np.float32))
    while turn > 45:
        turn, wide, high = turn - 90, high, wide
    while turn <= -45:
        turn, wide, high = turn + 90, high, wide
    return (cx, cy), (wide, high), turn


def _beside(points, frame):
    """How far outside the frame the points lie, on average, and the share of them within `NEARBY` of it."""
    centre, size, turn = frame
    box = cv2.boxPoints((centre, size, turn))
    some = points[::max(1, len(points) // 64)]
    far = np.array([max(0.0, -cv2.pointPolygonTest(box, (float(x), float(y)), True)) for x, y in some])
    return float(far.mean()), float((far <= NEARBY * min(size)).mean())


def _within(points, frame, line=False):
    """The share of the points that lie in the frame. A line may be a side of the thing, which lies on its frame
    and not in it, so for a line the frame is taken a little larger."""
    centre, size, turn = frame
    more = 2 + (EDGE * min(size) if line else 0)
    box = cv2.boxPoints((centre, (size[0] + more, size[1] + more), turn))
    some = points[::max(1, len(points) // 64)]
    return float(np.mean([cv2.pointPolygonTest(box, (float(x), float(y)), False) >= 0 for x, y in some]))


def _body(points):
    """(how much of its smallest frame an outline fills, the area of that frame), once the thin lines that stick out
    of it are taken off."""
    x, y, wide, high = cv2.boundingRect(points.astype(np.int32))
    mask = np.zeros((high + 2, wide + 2), np.uint8)
    cv2.fillPoly(mask, [(points - (x - 1, y - 1)).astype(np.int32)], 1)
    thick = 2 * max(2, int(0.03 * min(wide, high))) + 1
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (thick, thick)))
    outlines, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not outlines:
        return 0.0, 0.0
    largest = max(outlines, key=cv2.contourArea)
    frame = cv2.minAreaRect(largest)[1]
    return float(cv2.contourArea(largest)) / max(1.0, frame[0] * frame[1]), frame[0] * frame[1]


def _corners(centre, size, turn):
    """The four corners, clockwise from the top left as the photo lies."""
    across = np.array([math.cos(math.radians(turn)), math.sin(math.radians(turn))])
    down = np.array([-across[1], across[0]])
    c, half = np.array(centre, np.float64), np.array(size, np.float64) / 2
    return np.array([c - across * half[0] - down * half[1], c + across * half[0] - down * half[1],
                     c + across * half[0] + down * half[1], c - across * half[0] + down * half[1]])


def _rough(small, want, smallest, steps=(0.0, 0.0), scale=1.0):
    """Rough frames of the things on the lid at the size the scan is searched, and what the lid looks like."""
    high, wide = small.shape[:2]
    field, lid, grain, alike = _ground(small, want)
    away = np.abs(small - field).max(axis=2)
    thing = away > max(OFF[0], OFF[1] * grain)
    # White paper on a white lid differs from it by a shade or two, which is less than the lid differs from itself
    # across the glass. But the change is sudden there and runs along the whole edge, and the lid changes slowly.
    soft = cv2.GaussianBlur(small, (0, 0), 2.0)
    slope = np.zeros((high, wide), np.float32)
    across, down = np.zeros((high, wide), np.float32), np.zeros((high, wide), np.float32)
    for plane in cv2.split(soft):
        x, y = cv2.Sobel(plane, cv2.CV_32F, 1, 0) / 8, cv2.Sobel(plane, cv2.CV_32F, 0, 1) / 8
        steeper = cv2.magnitude(x, y) > slope
        across[steeper], down[steeper] = x[steeper], y[steeper]
        slope = cv2.magnitude(across, down)
    calm = cv2.erode((alike & ~thing).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    # Nine tenths of the lid change less than this. A photo as dark as a dark lid counts as lid here, and so do its
    # edges, but they are a small part of it. The blocks of a JPEG file are a large part, and raise the bar.
    own = float(np.percentile(slope[calm], 90)) if calm.sum() > 100 else 0.0
    bar = max(FAINT[0], FAINT[1] * own, BLOCK[2] * steps[1])
    # Only the crest of each change is kept, one pixel wide, so that the lid between two photos that lie close
    # together stays lid. A wider line would fill that gap and make one thing of the two.
    unit = 60000.0
    crest = cv2.Canny((across * unit).astype(np.int16), (down * unit).astype(np.int16), FAINT[2] * bar * unit, bar * unit,
                      L2gradient=True)
    crest = crest > 0
    if steps[1]:
        # In a JPEG file a strong edge rings through the blocks it crosses. Beside something large that stands out
        # from the lid, a crest much weaker than the strongest change near it is that ringing. The rim of a print
        # is weak too, and if it is narrow it goes as well, but it is found again when the edges are followed.
        near = 2 * int(math.ceil(BLOCK[0] / scale)) + 1
        large = cv2.morphologyEx(thing.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
        around = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (near, near))
        crest &= ~((cv2.dilate(large, around) > 0) & (slope < BLOCK[1] * cv2.dilate(slope, around)))
    thing = (thing | crest).astype(np.uint8)
    # A crest breaks for a pixel or two where the blocks of a JPEG file cross it, and the outline of a photo has to
    # hold together, so short breaks are closed. Specks of dust are taken off first: one that lies in the narrow
    # strip of lid between two photos would close that strip and make one thing of the two.
    if BREAK > 1:
        count, labels, stats, _ = cv2.connectedComponentsWithStats(thing, connectivity=8)
        speck = SPECK * max(high, wide)
        small_ones = (stats[:, cv2.CC_STAT_WIDTH] < speck) & (stats[:, cv2.CC_STAT_HEIGHT] < speck)
        small_ones[0] = False
        thing[small_ones[labels]] = 0
        thing = cv2.morphologyEx(thing, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (BREAK, BREAK)))
    # Where the glass ends a scan shows a strip of the scanner's own frame, from end to end of that side. It is not
    # on the lid, and a photo pushed into the corner would hang together with it.
    for turned in range(4):
        side = np.rot90(thing, turned)
        most = int(STRIP[0] * side.shape[0])
        deep = 0
        while deep <= most and side[deep].mean() >= STRIP[1]:
            deep += 1
        if deep <= most:                                    # deeper than that is a photo that fills the scan
            side[:deep] = 0
    outlines, _ = cv2.findContours(thing, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    least = smallest / 100 * min(high, wide)
    parts = []
    for outline in outlines:
        points = outline.reshape(-1, 2).astype(np.float32)
        if len(points) < 8:
            continue
        run = _run(points)
        centre, size, turn = _frame(points, run, len(points))
        if max(size) < 0.35 * least:
            continue                                        # dust and scratches of the lid
        area = float(cv2.contourArea(outline))
        parts.append({"points": points, "area": area, "frame": (centre, size, turn), "run": run, "count": len(points),
                      "solid": area >= 0.5 * size[0] * size[1], "most": (area, points)})

    def join(group, part):
        group["points"] = np.vstack([group["points"], part["points"]])
        group["area"] += part["area"]
        group["most"] = max(group["most"], part["most"], key=lambda most: most[0])
        group["run"], group["count"] = group["run"] + part["run"], group["count"] + part["count"]
        group["frame"] = _frame(cv2.convexHull(group["points"]).reshape(-1, 2), group["run"], group["count"])

    def belongs(part, group, line=False):
        return (_within(part["points"], group["frame"], line) >= INSIDE
                or _within(group["points"], part["frame"]) >= INSIDE)

    # A photo shows as something wide: the picture, the whole sheet when its outline is closed, or two sides of the
    # sheet with the corner between them, which is what a shadow draws. The largest come first, and what lies in the
    # frame of one of them is a part of it. What is left are single lines: one side of a white rim on a white lid.
    # A line goes with the thing whose frame it lies in, or else with the nearest thing it lies close beside.
    parts.sort(key=lambda part: -part["frame"][1][0] * part["frame"][1][1])
    groups = []
    lines = []
    for part in parts:
        if min(part["frame"][1]) < 0.5 * least:
            lines.append(part)
            continue
        homes = [group for group in groups if belongs(part, group)]
        if len(homes) > 1 and not part["solid"]:
            continue                                        # no rim goes around two photos
        if homes:
            join(homes[0], part)
        else:
            groups.append({key: part[key] for key in ("points", "area", "frame", "run", "count", "most")})
    # A frame grows as parts join it, and then holds things that lay outside it before. So it goes round until
    # nothing changes: two sides of a dark photo on a dark lid may show apart, with nothing to tell that they are
    # one photo until the line between them has joined one of the two.
    changed = True
    while changed:
        changed = False
        for first in range(len(groups)):
            for second in range(len(groups) - 1, first, -1):
                if belongs(groups[second], groups[first]):
                    join(groups[first], groups.pop(second))
                    changed = True
        waiting = []
        for part in lines:
            homes = [group for group in groups if belongs(part, group, True)]
            if not homes:
                waiting.append(part)
            elif len(homes) == 1:
                join(homes[0], part)
                changed = True
        lines = waiting
        if changed:
            continue
        for part in lines:                                  # nothing else moves: the lines that lie beside something
            home, nearest = None, None
            for group in groups:
                far, share = _beside(part["points"], group["frame"])
                if share >= 0.7 and (nearest is None or far < nearest):
                    home, nearest = group, far
            if home is not None:
                join(home, part)
                changed = True
        lines = []
    found = []
    for group in groups:
        centre, size, turn = group["frame"]
        short, long = min(size), max(size)
        if long < least or short < 0.5 * least:
            continue
        touches = (group["points"][:, 0].min() <= 1 or group["points"][:, 1].min() <= 1
                   or group["points"][:, 0].max() >= wide - 2 or group["points"][:, 1].max() >= high - 2)
        if touches and long > THIN * short:
            continue                                        # the dark strip where the glass ends
        # When the largest part is most of the thing: how much of its own frame it fills. One photo fills all of
        # it, and two that touch leave a corner of it empty. Lines that stick out of it say nothing, such as two
        # sides of a white rim around the picture, and neither does a pale photo that shows as lines alone.
        fills, frame = _body(group["most"][1])
        filled = fills if frame >= 0.5 * size[0] * size[1] else 1.0
        found.append({"centre": centre, "size": size, "turn": turn, "filled": filled})
    return found, lid, grain


def _edge(profile, grain, shadow, outside, step=0.0):
    """Where the paper begins on a line of tones that runs from the lid inwards: (the place, whether that is sure),
    or None.

    The first `outside` tones lie outside the rough frame, and the tone most of them have is the lid's. It is not
    simply the first few: between two photos the line starts in the shadow of the other one. From where the lid
    shows, the place where the tones leave it is where something begins. If that is darker than the lid it may be
    the shadow beside the paper, which is narrow, and then the paper begins where the tone steps once more within
    the width of a shadow. Where the paper is as dark as its shadow there is no second step, and the place is not
    sure: the paper may begin a little further in.
    """
    count = len(profile)
    need = max(STEP[0], STEP[1] * grain, BLOCK[3] * step)
    before = profile[:max(3, min(outside, count))]
    alike = np.abs(before[:, None] - before[None, :]) <= need / 2
    most = before[alike[int(alike.sum(axis=1).argmax())]]
    if len(most) < 3:
        return None                                         # no lid shows
    lid = float(np.median(most))
    off = np.abs(profile - lid) > need
    shows = np.flatnonzero(~off)
    run = off[:-2] & off[1:-1] & off[2:]                    # three in a row: a speck of dust is shorter
    starts = np.flatnonzero(run)
    starts = starts[starts > shows[0]] if len(shows) else starts[:0]
    if not len(starts):
        return None
    start = int(starts[0])
    rise = np.abs(np.diff(profile))
    low, high = max(0, start - 2), min(count - 1, start + 3)
    at = low + int(rise[low:high].argmax())
    sure = True
    if profile[min(count - 1, start + 1)] < lid - need and at + 1 < count:
        # Darker than the lid: this may be the shadow, and the paper begins where the tone steps once more. That
        # step is a place where the tone changes more than just before and just after it, and where it stays
        # changed: the grain of a photo makes places of the first kind all the time.
        steps = rise[at:min(count - 1, at + shadow + 2)]
        first = abs(float(np.median(profile[at + 1:at + 4])) - lid)
        tops = [place for place in range(1, len(steps) - 1)
                if steps[place] >= steps[place - 1] and steps[place] > steps[place + 1]
                and abs(float(np.median(profile[at + place + 1:at + place + 4]))
                        - float(np.median(profile[max(0, at + place - 2):at + place + 1]))) >= max(need, SHADOW[2] * first)]
        at += tops[-1] if tops else 0
        sure = len(tops) > 0
    if step:
        # A JPEG file: a weak step just before a strong one is the ringing of the strong one, which swings to both
        # sides of the lid's tone. Unless the tones between the two stay on one side of it: that is a narrow rim.
        ahead = rise[at:min(count - 1, at + BLOCK[0] + 1)]
        if len(ahead) and rise[at] < BLOCK[1] * ahead.max():
            jump = int(np.flatnonzero(ahead >= 0.6 * ahead.max())[-1])
            between = profile[at + 2:at + jump] - lid
            rim = len(between) >= 4 and bool((np.abs(between) > need / 2).all()) and (
                bool((between > 0).all()) or bool((between < 0).all()))
            if not rim:
                at += jump
    shift = 0.0
    if 0 < at < len(rise) - 1:                              # between two pixels, where the step is steepest
        before, here, after = rise[at - 1], rise[at], rise[at + 1]
        bend = before - 2 * here + after
        shift = float(np.clip(0.5 * (before - after) / bend, -0.5, 0.5)) if bend < 0 else 0.0
    return at + 1 + shift, sure


def _follow(gray, full, start, along, inward, length, reach, grain, shadow, step=0.0):
    """One edge of a rough frame, followed on the scan: (places of its pieces along it, how far in the paper begins
    at each, which of those are sure) or None.

    start: the corner the edge starts at. along, inward: unit vectors. reach: (pixels outside, pixels inside).
    """
    outside, inside = reach
    deep = outside + inside
    first, last = 0.06 * length, 0.94 * length
    span = last - first
    pieces = int(min(PIECES[0], span // 4))                 # a short edge is followed in fewer pieces
    if pieces < PIECES[1] or outside < 4:
        return None                                         # too short to follow, or no lid shows beside it
    origin = np.array(start, np.float64) + np.array(along) * first - np.array(inward) * outside
    # strip[d, a] is the scan at origin + along * (a + 0.5) + inward * (d + 0.5). Places are counted from the corner
    # of the first pixel, and OpenCV counts from its middle.
    origin = origin + 0.5 * (np.array(along) + np.array(inward)) - 0.5
    matrix = np.float32([[along[0], inward[0], origin[0]], [along[1], inward[1], origin[1]]])
    size = (int(span), int(deep))
    strip = cv2.warpAffine(gray, matrix, size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                           borderMode=cv2.BORDER_REPLICATE).astype(np.float32) / full
    bounds = np.linspace(0, size[0], pieces + 1).astype(int)
    places, offsets, sure = [], [], []
    for low, high in zip(bounds[:-1], bounds[1:]):
        ends = [origin + np.array(along) * a + np.array(inward) * d for a in (low, high - 1) for d in (0, size[1] - 1)]
        if any(not (0 <= x <= gray.shape[1] - 1 and 0 <= y <= gray.shape[0] - 1) for x, y in ends):
            continue                                        # off the scan
        profile = np.median(strip[:, low:high], axis=1)
        wide = high - low
        at = _edge(profile, grain / math.sqrt(max(1, wide / 4)), shadow, outside, step)
        if at is not None:
            places.append(first + (low + high) / 2)
            offsets.append(at[0] - outside)
            sure.append(at[1])
    if len(places) < 4:
        return None
    return np.array(places), np.array(offsets), np.array(sure)


def _line(places, offsets):
    """The straight line most pieces lie on: (tilt, offset at place 0, the pieces on it) or None."""
    best = None
    count = len(places)
    for i in range(count):
        for j in range(i + max(1, count // 4), count):
            tilt = (offsets[j] - offsets[i]) / (places[j] - places[i])
            if abs(tilt) > 0.12:
                continue
            on = np.abs(offsets - (offsets[i] + tilt * (places - places[i]))) <= AGREE[0]
            if best is None or on.sum() > best.sum():
                best = on
    if best is None or best.sum() < max(4, AGREE[1] * count):
        return None
    tilt, base = np.polyfit(places[best], offsets[best], 1)
    return float(tilt), float(base), best


def _level(places, offsets, lean):
    """With the lean known, how far in most pieces say the edge lies at place 0: (that, the pieces that agree), or
    None. All four edges of a photo lean the same, and one edge alone may be misled by what the picture shows."""
    rest = offsets - lean * places
    near = np.abs(rest[:, None] - rest[None, :]) <= AGREE[0]
    on = near[int(near.sum(axis=1).argmax())]
    if on.sum() < max(4, AGREE[1] * len(rest)):
        return None
    return float(np.median(rest[on])), on


def _fine(gray, full, rough, scale, grain, others, step=0.0):
    """The frame of one photo on the full scan: (centre, size, turn, how many edges were found, and which of the
    top, right, bottom and left ones)."""
    centre = (np.array(rough["centre"], np.float64) + 0.5) * scale
    size = np.array(rough["size"], np.float64) * scale
    turn = rough["turn"]
    short = float(min(size))
    high, wide = gray.shape
    found = 0
    for _ in range(2):                                      # the second time round the turn is right, so edges are sharper
        corners = _corners(centre, size, turn)
        across = np.array([math.cos(math.radians(turn)), math.sin(math.radians(turn))])
        down = np.array([-across[1], across[0]])
        # top, right, bottom, left: where it starts, which way it runs, which way is inwards, how long it is
        sides = [(corners[0], across, down, size[0]), (corners[1], down, -across, size[1]),
                 (corners[2], -across, -down, size[0]), (corners[3], -down, across, size[1])]
        lines = []
        for start, along, inward, length in sides:
            room = REACH[1] * short
            for other in others:                            # not as far as the next photo
                away = (other - np.array(start)) @ -np.array(inward)
                beside = (other - np.array(start)) @ np.array(along)
                facing = away[(beside > 0) & (beside < length) & (away > -0.25 * short)]
                if len(facing):
                    room = min(room, max(REACH[2] * scale, float(facing.min()) - 1.5 * scale))
            for end in (np.array(start) + along * 0.06 * length, np.array(start) + along * 0.94 * length):
                for axis, limit in ((0, wide - 1), (1, high - 1)):     # and not off the scan
                    if inward[axis] > 1e-6:
                        room = min(room, end[axis] / inward[axis])
                    elif inward[axis] < -1e-6:
                        room = min(room, (limit - end[axis]) / -inward[axis])
            reach = (int(max(0, room)), int(max(12 * scale, REACH[0] * short, 1.5 * BLOCK[0] if step else 0)))
            traced = _follow(gray, full, start, along, inward, length, reach, grain,
                             max(SHADOW[1], int(round(SHADOW[0] * short))), step)
            if traced:
                # Pieces that see the paper begin behind its shadow say more than pieces that cannot tell the two
                # apart, which put the edge where the shadow begins.
                places, offsets, sure = traced
                if sure.sum() >= max(4, SURE * len(sure)) and _line(places[sure], offsets[sure]):
                    traced = places[sure], offsets[sure]
                else:
                    traced = places, offsets
            lines.append(traced)
        free = [_line(*traced) if traced else None for traced in lines]
        tilts = [(line[0], int(line[2].sum())) for line in free if line]
        if not tilts:
            found, shown = 0, (False,) * 4
            break
        # An edge that leans by `tilt` inwards per pixel along it means the photo is turned further by that much.
        order = sorted(tilts)
        half, seen, lean = sum(weight for _, weight in order) / 2, 0, order[-1][0]
        for tilt, weight in order:
            seen += weight
            if seen >= half:
                lean = tilt
                break
        moves, shown = [], []
        for (start, along, inward, length), traced in zip(sides, lines):
            level = _level(*traced, lean) if traced else None
            shown.append(level is not None)
            moves.append(0.0 if level is None else level[0] + lean * length / 2)           # how far in its middle lies
        found = sum(shown)
        top, right, bottom, left = moves
        centre = centre + down * (top - bottom) / 2 + across * (left - right) / 2
        size = np.array([size[0] - left - right, size[1] - top - bottom])
        turn += math.degrees(math.atan(lean))
        if min(size) < 8:
            break
    return tuple(centre), tuple(size), turn, found, tuple(shown)


def _pieces(one, other, scale):
    """Whether two things that were found may be pieces of one photo. Two photos have lid between them, and each
    shows an edge towards the other. Pieces of one photo lie in each other's frames, and neither shows an edge
    where it faces the other."""
    shared = cv2.rotatedRectangleIntersection(tuple(one[:3]), tuple(other[:3]))[1]
    if shared is None or len(shared) < 3 or min(cv2.minAreaRect(shared)[1]) < PIECE * scale:
        return False
    faces = []
    for here, there in ((one, other), (other, one)):
        across = np.array([math.cos(math.radians(here[2])), math.sin(math.radians(here[2]))])
        way = np.array(there[0]) - np.array(here[0])
        right, below = way @ across / here[1][0], way @ np.array([-across[1], across[0]]) / here[1][1]
        side = (1 if right > 0 else 3) if abs(right) > abs(below) else (2 if below > 0 else 0)
        faces.append(here[4][side])
    return not any(faces)


def find(picture, want="auto", smallest=SMALLEST[1], steps=(0.0, 0.0)):
    """The photos in a scan: [dict(centre, size, turn, corners, edges)] in reading order, and the lid's tone."""
    high, wide = picture.shape[:2]
    top = float(np.iinfo(picture.dtype).max)
    scale = max(1.0, max(high, wide) / LOOK)
    small_size = (max(1, int(round(wide / scale))), max(1, int(round(high / scale))))
    small = cv2.resize(picture, small_size, interpolation=cv2.INTER_AREA).astype(np.float32) / top
    rough, lid, grain = _rough(small, want, smallest, steps, scale)
    if len(rough) > MOST:
        # Cutting the first of them and leaving the rest would give an archive with photos missing and no word of it.
        raise Unsuitable(f"{len(rough)} photos were found on this scan, and one scan is cut into {MOST} at most",
                         "scan fewer photos at a time, or raise smallest to leave out stamps and scraps")
    gray = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)          # kept as it is stored: a large scan is large enough
    sx, sy = wide / small_size[0], high / small_size[1]
    scale = (sx + sy) / 2

    def outline(thing):
        """The outline of a rough frame on the full scan, as points a few pixels apart: what lies beside an edge."""
        box = _corners((np.array(thing["centre"]) + 0.5) * scale, np.array(thing["size"]) * scale, thing["turn"])
        share = np.linspace(0, 1, 48, endpoint=False)[:, None]
        return np.vstack([box[side] + share * (box[(side + 1) % 4] - box[side]) for side in range(4)])

    def trace(thing, rest):
        return _fine(gray, top, thing, scale, grain, [outline(other) for other in rest if other is not thing], steps[0])

    things = list(rough)
    traced = [trace(thing, things) for thing in things]
    # A photo as dark as a dark lid shows by its outline alone, and a speck of dust on an edge breaks that outline.
    # Each piece of it then looks like a thing of its own. Two such pieces are tried as one thing, and they stay one
    # when that shows no fewer edges than the better of the two.
    joined = True
    while joined:
        joined = False
        for first, second in itertools.combinations(range(len(things)), 2):
            if not _pieces(traced[first], traced[second], scale):
                continue
            lead = max(traced[first], traced[second], key=lambda piece: (piece[3], piece[1][0] * piece[1][1]))
            across = np.array([math.cos(math.radians(lead[2])), math.sin(math.radians(lead[2]))])
            down = np.array([-across[1], across[0]])
            corners = np.vstack([_corners(*piece[:3]) for piece in (traced[first], traced[second])])
            along, below = corners @ across, corners @ down
            middle = across * (along.min() + along.max()) / 2 + down * (below.min() + below.max()) / 2
            both = {"centre": tuple(middle / scale - 0.5), "turn": lead[2],
                    "size": ((along.max() - along.min()) / scale, (below.max() - below.min()) / scale),
                    "filled": min(things[first]["filled"], things[second]["filled"])}
            rest = [thing for place, thing in enumerate(things) if place not in (first, second)]
            whole = trace(both, rest)
            if whole[3] >= max(traced[first][3], traced[second][3]):
                things = rest + [both]
                traced = [line for place, line in enumerate(traced) if place not in (first, second)] + [whole]
                joined = True
                break
    found = []
    for thing, (centre, size, turn, edges, _) in zip(things, traced):
        if min(size) < 8:
            continue
        found.append({"centre": centre, "size": size, "turn": turn, "edges": edges, "filled": thing["filled"],
                      "corners": _corners(centre, size, turn)})
    # Reading order: rows from the top, and in each row from the left.
    found.sort(key=lambda photo: photo["centre"][1])
    rows = []
    for photo in found:
        if rows and photo["centre"][1] < rows[-1][0]["centre"][1] + 0.5 * rows[-1][0]["size"][1]:
            rows[-1].append(photo)
        else:
            rows.append([photo])
    ordered = [photo for row in rows for photo in sorted(row, key=lambda photo: photo["centre"][0])]
    return ordered, lid, grain


def cut(picture, photo, trim=0.0, straighten=True):
    """One photo out of the scan, turned straight. trim: percent of its shorter side taken off each edge."""
    high, wide = picture.shape[:2]
    inset = trim / 100 * min(photo["size"])
    size = (max(1.0, photo["size"][0] - 2 * inset), max(1.0, photo["size"][1] - 2 * inset))
    if not straighten or abs(photo["turn"]) < TURN:
        corners = _corners(photo["centre"], size, photo["turn"] if not straighten else 0.0)
        left, top = np.floor(corners.min(axis=0) + 0.5).astype(int)
        right, bottom = np.floor(corners.max(axis=0) + 0.5).astype(int)
        left, top, right, bottom = max(0, left), max(0, top), min(wide, right), min(high, bottom)
        if right - left < 1 or bottom - top < 1:
            return None
        return picture[top:bottom, left:right].copy()
    out = (max(1, int(round(size[0]))), max(1, int(round(size[1]))))
    turn = math.radians(photo["turn"])
    across, down = (math.cos(turn), math.sin(turn)), (-math.sin(turn), math.cos(turn))
    # the middle of the cut, (out - 1) / 2, lies on the middle of the photo; pixel (0, 0) of the scan has its middle at 0.5
    cx, cy = photo["centre"][0] - 0.5, photo["centre"][1] - 0.5
    mx, my = (out[0] - 1) / 2, (out[1] - 1) / 2
    matrix = np.float64([[across[0], down[0], cx - across[0] * mx - down[0] * my],
                         [across[1], down[1], cy - across[1] * mx - down[1] * my]])
    return cv2.warpAffine(picture, matrix, out, flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)


def resolution(data):
    """Dots per inch stored in a PNG, JPEG or TIFF, as (across, down), or None."""
    try:
        if data[:8] == b"\x89PNG\r\n\x1a\n":
            for kind, body in photos._chunks(data):
                if kind == b"pHYs" and len(body) == 9 and body[8] == 1:
                    across, down = struct.unpack(">II", body[:8])
                    return (across * 0.0254, down * 0.0254) if across and down else None
                if kind == b"IDAT":
                    break
        elif data[:2] == b"\xff\xd8":
            for marker, body in photos._segments(data):
                if marker == 0xE0 and body[:5] == b"JFIF\0" and len(body) >= 12:
                    unit, across, down = body[7], *struct.unpack(">HH", body[8:12])
                    if unit in (1, 2) and across and down:
                        return (across * (2.54 if unit == 2 else 1.0), down * (2.54 if unit == 2 else 1.0))
        elif data[:4] in (b"II*\0", b"MM\0*"):
            order = "<" if data[:2] == b"II" else ">"
            at = struct.unpack(order + "I", data[4:8])[0]
            count = struct.unpack(order + "H", data[at:at + 2])[0]
            tags = {}
            for entry in range(count):
                tag, kind, _, value = struct.unpack(order + "HHII", data[at + 2 + 12 * entry:at + 14 + 12 * entry])
                if tag in (282, 283) and kind == 5:
                    above, below = struct.unpack(order + "II", data[value:value + 8])
                    tags[tag] = above / below if below else 0
                elif tag == 296:
                    tags[tag] = struct.unpack(order + "H", data[at + 10 + 12 * entry:at + 12 + 12 * entry])[0]
            if tags.get(282) and tags.get(283) and tags.get(296, 2) in (2, 3):
                per = 2.54 if tags.get(296, 2) == 3 else 1.0
                return tags[282] * per, tags[283] * per
    except (struct.error, IndexError, ValueError):
        return None
    return None


def blocks(data):
    """How far apart two plain blocks of a JPEG file can be, as (gray, any colour) in tones from 0 to 1. (0, 0) for
    any other file. A JPEG stores the average of each block to the nearest step of its table, so on an even lid
    neighbouring blocks differ by one step, which looks like a faint edge."""
    if data[:2] != b"\xff\xd8":
        return 0.0, 0.0
    first = {}
    try:
        for marker, body in photos._segments(data):
            at = 0
            while marker == 0xDB and at < len(body):
                wide, table = body[at] >> 4, body[at] & 15
                first[table] = struct.unpack(">H", body[at + 1:at + 3])[0] if wide else body[at + 1]
                at += 1 + (128 if wide else 64)
    except (struct.error, IndexError):
        return 0.0, 0.0
    gray = first.get(0, 0) / 8 / 255
    return gray, max(gray, 1.8 * first.get(1, first.get(0, 0)) / 8 / 255)       # blue moves 1.8 steps for one of Cb


def _chunk(kind, body):
    return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))


def encode(picture, kind, icc=None, dpi=None):
    """The picture as the bytes of a PNG or JPEG file, with its colour profile and its dots per inch."""
    if kind == "jpeg":
        if picture.dtype != np.uint8:
            picture = (picture / 257.0 + 0.5).astype(np.uint8)
        done, data = cv2.imencode(".jpg", picture[..., :3], [cv2.IMWRITE_JPEG_QUALITY, 95])
        if not done:
            raise OSError("the photo could not be written as JPEG")
        data = data.tobytes()
        head = data[:2]
        rest = data[2:]
        if rest[:2] == b"\xff\xe0" and rest[4:9] == b"JFIF\0":
            size = struct.unpack(">H", rest[2:4])[0]
            body = bytearray(rest[4:2 + size])
            if dpi:
                body[7:12] = struct.pack(">BHH", 1, min(65535, round(dpi[0])), min(65535, round(dpi[1])))
            head += b"\xff\xe0" + struct.pack(">H", size) + bytes(body)
            rest = rest[2 + size:]
        if icc and icc[16:20] == b"RGB ":
            parts = [icc[at:at + 65519] for at in range(0, len(icc), 65519)]
            for number, part in enumerate(parts):
                body = b"ICC_PROFILE\0" + bytes([number + 1, len(parts)]) + part
                head += b"\xff\xe2" + struct.pack(">H", len(body) + 2) + body
        return head + rest
    done, data = cv2.imencode(".png", picture)
    if not done:
        raise OSError("the photo could not be written as PNG")
    data = data.tobytes()
    extra = b""
    if icc and icc[16:20] == b"RGB ":
        extra += _chunk(b"iCCP", b"icc\0\0" + zlib.compress(icc))
    if dpi:
        extra += _chunk(b"pHYs", struct.pack(">IIB", round(dpi[0] / 0.0254), round(dpi[1] / 0.0254), 1))
    return data[:33] + extra + data[33:]                    # right after the header, before any pixels


def separate(path, settings, out_dir):
    import portrait
    want = settings.get("background", "auto")
    kind = settings.get("format", "png")
    straighten = settings.get("straighten", True)
    trim, smallest = settings.get("trim", 0.5), settings.get("smallest", SMALLEST[1])
    for name, value in (("trim", trim), ("smallest", smallest)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{name} must be a number")
    if want not in GROUNDS:
        raise ValueError(f"background must be one of: {', '.join(GROUNDS)}")
    if kind not in FORMATS:
        raise ValueError(f"format must be one of: {', '.join(FORMATS)}")
    if not isinstance(straighten, bool):
        raise ValueError("straighten must be true or false")
    if not 0 <= trim <= 10:
        raise ValueError("trim must be between 0 and 10 percent")
    if not SMALLEST[0] <= smallest <= 90:
        raise ValueError(f"smallest must be between {SMALLEST[0]:g} and 90 percent")
    picture, alpha, icc = portrait._read_photo(path)
    if min(picture.shape[:2]) < SIZES[0]:
        raise Unsuitable(f"{os.path.basename(path)} is {picture.shape[1]} by {picture.shape[0]} pixels, too small to "
                         f"hold photos. A scan is at least {SIZES[0]} pixels each way")
    if picture.shape[0] * picture.shape[1] > SIZES[1]:
        raise Unsuitable(f"{os.path.basename(path)} has {picture.shape[0] * picture.shape[1] // 1_000_000} million "
                         f"pixels, and the most is {SIZES[1] // 1_000_000} million. Scan at a lower resolution, "
                         "600 dpi is plenty for a print")
    with open(path, "rb") as f:
        data = f.read()
    dpi, steps = resolution(data), blocks(data)
    threads = cv2.getNumThreads()
    cv2.setNumThreads(1)                # one thread gives the same pictures on every computer
    try:
        found, lid, grain = find(picture, want, smallest, steps)
        whole = picture if alpha is None else np.dstack([picture, alpha])
        cuts = []
        for photo in found:
            piece = cut(whole, photo, trim, straighten)
            if piece is not None:
                cuts.append((photo, piece))
    finally:
        cv2.setNumThreads(threads)
    # A photo that fills the scan has no lid around it, and what was found is a guess at its middle.
    if len(cuts) == 1 and cuts[0][0]["edges"] < 2 and (
            cuts[0][0]["size"][0] * cuts[0][0]["size"][1] >= FILLS * picture.shape[0] * picture.shape[1]):
        found, cuts = [], []
    warnings = []
    if not cuts:
        warnings.append("No separate photos were found on an even background, so the scan was kept whole. Leave some "
                        "of the scanner lid showing around every photo, or set background to light or dark.")
        cuts = [({"centre": (picture.shape[1] / 2, picture.shape[0] / 2), "size": (picture.shape[1], picture.shape[0]),
                  "turn": 0.0, "edges": 0, "filled": 1.0, "corners": _corners((picture.shape[1] / 2, picture.shape[0] / 2),
                                                               (picture.shape[1], picture.shape[0]), 0.0)}, whole)]
    elif kind == "jpeg" and picture.dtype != np.uint8:
        warnings.append("JPEG holds 8 bits, so the 16 bits of this scan were reduced. Choose png to keep them.")
    digits = max(2, len(str(len(cuts))))
    ending = "jpg" if kind == "jpeg" else "png"
    target = os.path.join(out_dir, "photos.zip")
    listed = []
    with zipfile.ZipFile(target, "w") as archive:        # the pictures are compressed already
        for number, (photo, piece) in enumerate(cuts, 1):
            name = f"photo-{number:0{digits}d}.{ending}"
            archive.writestr(zipfile.ZipInfo(name, date_time=STAMP), encode(piece, kind, icc, dpi))
            entry = {"file": name, "width": int(piece.shape[1]), "height": int(piece.shape[0]),
                     "turned": round(float(photo["turn"]) if straighten else 0.0, 2),
                     "corners": [[round(float(x), 1), round(float(y), 1)] for x, y in photo["corners"]],
                     "edges_found": int(photo["edges"])}
            if dpi:
                entry["size_mm"] = [round(piece.shape[1] / dpi[0] * 25.4, 1), round(piece.shape[0] / dpi[1] * 25.4, 1)]
            listed.append(entry)
    unsure = [entry["file"] for entry, (photo, _) in zip(listed, cuts) if found and photo["edges"] < 2]
    if unsure:
        warnings.append(f"The edges of {', '.join(unsure)} do not show against the lid, so {'it was' if len(unsure) == 1 else 'they were'} "
                        "cut by what the picture shows. Check for a missing rim.")
    joined = [entry["file"] for entry, (photo, _) in zip(listed, cuts) if found and photo["filled"] < WHOLE]
    if joined:
        warnings.append(f"{', '.join(joined)} {'is' if len(joined) == 1 else 'are'} not shaped like one photo. Photos that "
                        "touch or overlap come out as one picture: lay them apart and scan again.")
    tone = "#%02x%02x%02x" % tuple(int(round(float(v) * 255)) for v in lid[::-1])
    props = {"format": "zip", "count": len(found), "photos": listed, "background": tone,
             "bytes": os.path.getsize(target)}
    if dpi:
        props["dpi"] = [round(dpi[0], 1), round(dpi[1], 1)]
    if warnings:
        props["warnings"] = warnings
    return {"path": target, "format": "zip", "props": props}
