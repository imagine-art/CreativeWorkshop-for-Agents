"""Take the slides out of a recorded talk: one PDF page for each picture that stands still.

The video is looked at twice a second, on small colour copies cut into cells. A cell that keeps changing, such as the
camera picture of the speaker, a clock or a film on the slide, says nothing about the slide and is left out. What
stands still between two changes of the other cells is a slide. What pops up over several slides, such as the buttons
of a presentation program, is no part of them.
"""
import json
import os
import tempfile
from contextlib import closing

import cv2
import numpy as np

import surface

RATE = 2                    # looks a second
SIDE, CELL = 480, 15        # pixels of the long side of the small copies, and of the cells they are cut into
DIFFERENT = 20              # levels per channel, more than compression changes in a picture that stands still
SPOT = 8                    # pixels that must differ before a cell counts as changed
WORD = 4                    # changed cells side by side are a new word, however small. A mouse pointer has two at most.
                            # Above one percent of change a word has to be longer in the same measure
RUN = 4                     # seconds of changes without a stop that no slide and no fade between slides takes
OFTEN, AROUND = 0.3, 20     # a busy cell changes in this share of the looks, this many seconds before and after; slides
                            # of two seconds each change it in a quarter of them
FILM = 0.6                  # with this share of busy cells it is a film and not a slide
GONE = 0.2                  # share of the lettering of a slide that has to go before little of it counts as a lot
LARGE = 0.2                 # share of the picture that a bar, a menu or a note that pops up covers at most
TIMES, AWAY = 3, 2          # it is on this many different slides, and this often it goes away while the slide stays
PAGE = 960                  # points of the long side of a page, as in a slide of 13.33 inches


class Unsuitable(ValueError):
    """A readable video without slides."""


def box(text, clip):
    """x, y, width and height of the part to look at. Given for the picture as it is shown, returned as it is stored."""
    (width, height), shown = clip.size, clip.display_width
    if not text.strip():
        return 0, 0, width, height
    try:
        x, y, wide, high = (int(n) for n in text.split(","))
    except ValueError:
        raise ValueError(f"'box' needs four whole numbers as x,y,width,height, not {text!r}") from None
    left, right = (round(max(0, min(n, shown)) * width / shown) for n in (x, x + wide))
    top, bottom = (max(0, min(n, height)) for n in (y, y + high))
    if right - left < 2 * CELL or bottom - top < 2 * CELL:
        raise ValueError(f"'box' {text} leaves nothing to look at in a picture of {shown} x {height}")
    return left, top, right - left, bottom - top


def _small(width, height):
    """The size of the small copies: whole cells, about in the shape of the picture."""
    scale = SIDE / max(width, height)
    return tuple(max(2, round(side * scale / CELL)) * CELL for side in (width, height))


def _different(delta):
    """Mark a pixel if any colour channel passes the threshold."""
    return cv2.inRange(delta, (0, 0, 0), (DIFFERENT,) * 3) == 0


def _cells(mask):
    """Which cells of a small copy hold enough marked pixels."""
    height, width = mask.shape
    return mask.reshape(height // CELL, CELL, width // CELL, CELL).sum((1, 3)) >= SPOT


def _word(cells, change):
    """Whether enough cells side by side are marked, in one picture or in each of several."""
    wide = round(WORD * max(1, change * 100))
    last = cells.shape[-1] - wide + 1
    return np.logical_and.reduce([cells[..., n:max(n, last + n)] for n in range(wide)]).any((-2, -1))


def _busy(moved):
    """For every look, the cells that keep changing around that time, with their neighbours."""
    count, (rows, columns) = len(moved), moved.shape[1:]
    changes, looks = moved.reshape(count, -1), np.arange(count + 1)
    # A film: one long run of changes. It ends with the last one, since the next slide may use the same place.
    run = cv2.morphologyEx(changes.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 1), np.uint8))
    run = cv2.morphologyEx(run, cv2.MORPH_OPEN, np.ones((RUN * RATE, 1), np.uint8)) > 0
    film = np.vstack([run[:1], run[:-1] & run[1:], run[-1:]])
    # A speaker, who also sits still for a while: many changes both before and after.
    total = np.vstack([np.zeros((1, changes.shape[1]), np.int32), np.cumsum(changes, 0, np.int32)])
    low, high = np.maximum(0, looks - AROUND * RATE), np.minimum(count, looks + AROUND * RATE)
    before, after = total - total[low], total[high] - total
    often = [(part >= OFTEN * length[:, None]) | (length[:, None] < RUN * RATE)
             for part, length in ((before, looks - low), (after, high - looks))]
    speaker = often[0] & often[1] & (before + after >= RUN * RATE)
    busy = (film | speaker).reshape(count + 1, rows, columns).astype(np.uint8)
    return np.array([cv2.dilate(look, np.ones((3, 3), np.uint8)) for look in busy]) > 0


def still(clip, crop, change, seconds):
    """[(first look, last look, look to show, busy cells)] for every stretch in which nothing but busy cells changes."""
    size, moved, before = _small(*crop[2:]), [], None
    filters = f"{_looks(crop)},scale={size[0]}:{size[1]}:flags=area"
    with closing(clip.pictures(["-vf", filters], size, "bgr24")) as pictures:
        for picture in pictures:
            picture = cv2.blur(picture, (3, 3))
            if before is not None:
                moved.append(_cells(_different(cv2.absdiff(before, picture))))
            before = picture
    if not moved:
        return []
    moved = np.array(moved)
    busy = _busy(moved)
    film = busy.mean((1, 2)) > FILM
    moved &= ~busy[1:]
    quiet = (moved.mean((1, 2)) < change) & ~_word(moved, change) & ~film[1:]
    found, start = [], None
    for look, calm in enumerate([*quiet, False]):
        if calm and start is None:
            start = look
        elif not calm and start is not None:
            # A run of equal adjacent pairs includes the first picture of the first pair.
            if look - start + 1 >= seconds * RATE:
                show = look - 1             # the last look could already be fading
                found.append((start, look, show, busy[show]))
            start = None
    return found


def _looks(crop):
    x, y, width, height = crop
    return f"fps={RATE}:start_time=0:round=up,crop={width}:{height}:{x}:{y}:exact=1"


class Slide:
    """A picture that stands still, and where its letters and lines are on a small copy."""

    def __init__(self, picture, busy):
        self.shown, self.busy = [], np.kron(busy, np.ones((CELL, CELL), bool)).ravel()
        height, width = (side * CELL for side in busy.shape)
        small = cv2.resize(picture, (width, height), interpolation=cv2.INTER_AREA)
        small = cv2.blur(small, (3, 3))
        edges = _different(cv2.morphologyEx(small, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)))
        self.small, self.marks = small, np.flatnonzero(edges.ravel() & ~self.busy)
        self.cells, self.columns = busy.size, busy.shape[1]
        self.covered = 0                                    # things that lie on it
        self.size = picture.shape[1], picture.shape[0]
        self.jpeg = cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, 95, cv2.IMWRITE_JPEG_SAMPLING_FACTOR,
                                                   cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444])[1].tobytes()

    def on(self, other, change):
        """Whether all that this slide shows is also on the other one, which may show more."""
        marks = self.marks[~other.busy[self.marks]]
        if len(marks) < len(self.marks) / 2:            # most of it is where the other one plays a film
            return False
        gone = marks[_different(cv2.absdiff(self.small, other.small)).ravel()[marks]]
        if len(gone) > GONE * len(marks):
            return False
        row, column = np.divmod(gone, self.columns * CELL)
        cells = np.bincount(row // CELL * self.columns + column // CELL, minlength=self.cells).reshape(-1, self.columns) >= SPOT
        return cells.sum() < change * self.cells and not _word(cells, change)

    def cover(self, part):
        """Leave out some rows and columns of cells, because something else lies on the slide there."""
        self.busy.reshape(-1, self.columns * CELL)[_pixels(part)] = True
        self.marks = self.marks[~self.busy[self.marks]]
        self.covered += 1


def _pixels(part):
    """Rows and columns of a small copy from those of its cells."""
    return tuple(slice(side.start * CELL, side.stop * CELL) for side in part)


def _largest(cells):
    """The rows and columns around the largest group of changed cells, if it has the size of something that pops up."""
    count, _, about, _ = cv2.connectedComponentsWithStats(cells.astype(np.uint8), connectivity=8)
    if count < 2:
        return None
    x, y, wide, high, _ = about[1 + np.argmax(about[1:, cv2.CC_STAT_AREA])]
    return (slice(y, y + high), slice(x, x + wide)) if wide >= WORD and wide * high <= LARGE * cells.size else None


def uncover(slides, seconds, change):
    """Find what pops up over the slides, such as the buttons of a presentation program, and leave it out of them.

    It looks the same on different slides, and it goes away again while the slide stays. New words on a slide do not.
    When in doubt nothing is left out: a slide that comes twice is better than one that is hidden.
    """
    small = np.array([cv2.cvtColor(slide.small, cv2.COLOR_BGR2GRAY) for slide in slides])
    marks, busy = np.zeros(small.shape, bool), np.array([slide.busy for slide in slides]).reshape(small.shape)
    for mark, slide in zip(marks, slides):
        mark.ravel()[slide.marks] = True

    def changed(one, other):
        return _cells((cv2.absdiff(small[one], small[other]) > DIFFERENT) & ~busy[one] & ~busy[other])

    def same_but(part, one, other):
        cells = changed(one, other)
        cells[part] = False
        return cells.sum() < change * cells.size

    def on_top(part, on):
        """Whether this look is the thing on the slide and not the slide below it: there is more to see, for less time."""
        lines = marks[(slice(None), *_pixels(part))].sum((1, 2))
        both = [(a, b) if on[a] else (b, a) for _, a, b in pops if on[a] != on[b]]
        above, below = (list(side) for side in zip(*both)) if both else ([], [])
        return lines[above].sum() > lines[below].sum() and seconds[above].sum() < seconds[below].sum()

    def comes_and_goes(part, on):
        """Whether it goes away while the slide stays, and is on several different slides."""
        shown = np.flatnonzero(on)
        return (sum(on[a] and not on[b] for _, a, b in pops) >= AWAY
                and 1 + sum(not same_but(part, a, b) for a, b in zip(shown, shown[1:])) >= TIMES)

    pops = [(_largest(changed(n, n + 1)), n, n + 1) for n in range(len(slides) - 1)]
    pops = [pop for pop in pops if pop[0] and same_but(*pop)]           # only this part changes from one to the next
    looks = []                                                          # (part, which slides look like one of them there)
    for part, *both in pops:
        there, lines = (every[(slice(None), *_pixels(part))] for every in (small, marks))
        for n in both:
            if lines[n].any() and not any(part == known and on[n] for known, on in looks):
                differ = np.abs(there.astype(np.int16) - there[n]) > DIFFERENT
                looks.append((part, differ.sum((1, 2)) <= GONE * (lines | lines[n]).sum((1, 2))))
    # Each look is judged by all the pops, since the first one may leave too few to judge the second.
    looks = [look for look in looks if on_top(*look) and comes_and_goes(*look)]
    while looks:
        part, on = max(looks, key=lambda look: sum(look[1][a] != look[1][b] for _, a, b in pops))
        left = [pop for pop in pops if on[pop[1]] == on[pop[2]]]
        if len(left) == len(pops):
            break
        for n in np.flatnonzero(on):
            slides[n].cover(part)
        pops = left


def _any(looks):
    """An expression that is true for these looks, in halves because FFmpeg takes no more than 100 terms in a row."""
    if len(looks) == 1:
        return f"eq(n,{looks[0]})"
    half = len(looks) // 2
    return f"({_any(looks[:half])}+{_any(looks[half:])})"


def _shown(clip, crop, looks):
    """The full pictures of these looks, with square pixels."""
    with tempfile.TemporaryDirectory() as folder:
        filters = os.path.join(folder, "filters.txt")       # a long recording needs more than fits in a command
        with open(filters, "w", encoding="ascii") as f:
            f.write(f"{_looks(crop)},select='{_any(looks)}'")
        with closing(clip.pictures(["-/filter:v", filters, "-fps_mode", "passthrough"], crop[2:], "bgr24")) as pictures:
            for picture in pictures:
                if clip.display_width != clip.size[0]:
                    wide = max(1, round(crop[2] * clip.display_width / clip.size[0]))
                    picture = cv2.resize(picture, (wide, crop[3]), interpolation=cv2.INTER_CUBIC)
                yield picture


def gather(pictures, stretches, change, steps):
    """The slides in order. One that comes back is not repeated, and one that fills up is kept when it is full."""
    stills = [Slide(picture, busy) for (_, _, _, busy), picture in zip(stretches, pictures)]
    uncover(stills, np.array([end - start for start, end, _, _ in stretches]) / RATE, change)
    slides, at, stays = [], None, False
    for (start, end, _, _), slide in zip(stretches, stills):
        if len(slide.marks) < SPOT:                         # an empty screen
            stays = False
            continue
        place = next((n for n, page in enumerate(slides)
                      if slide.on(page, change) and (steps == "last" or page.on(slide, change))), None)
        if place is None and steps == "last" and at is not None and slides[at].on(slide, change):
            place, slide.shown, slides[at] = at, slides[at].shown, slide
        elif place is None:
            place = len(slides)
            slides.append(slide)
        elif slide.covered < slides[place].covered and slides[place].on(slide, change):
            slide.shown, slides[place] = slides[place].shown, slide
        shown = slides[place].shown
        if stays and place == at:
            shown[-1][1] = end / RATE
        else:
            shown.append([start / RATE, end / RATE])
        at, stays = place, True
    return slides


def pdf(slides, path):
    """A PDF of JPEG pictures, one on each page."""
    kids = " ".join(f"{3 + 3 * n} 0 R" for n in range(len(slides)))
    objects = [b"<< /Type /Catalog /Pages 2 0 R >>", f"<< /Type /Pages /Count {len(slides)} /Kids [{kids}] >>".encode()]
    for slide in slides:
        page, (width, height) = len(objects) + 1, slide.size
        wide, high = (round(side * PAGE / max(width, height), 2) for side in (width, height))
        draw = f"{wide} 0 0 {high} 0 0 cm /Slide Do".encode()
        objects += [f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {wide} {high}] /Contents {page + 1} 0 R "
                    f"/Resources << /XObject << /Slide {page + 2} 0 R >> >> >>".encode(),
                    b"<< /Length %d >>\nstream\n" % len(draw) + draw + b"\nendstream",
                    (f"<< /Type /XObject /Subtype /Image /Width {width} /Height {height} /ColorSpace /DeviceRGB "
                     f"/BitsPerComponent 8 /Filter /DCTDecode /Length {len(slide.jpeg)} >>\nstream\n").encode()
                    + slide.jpeg + b"\nendstream"]
    with open(path, "wb") as f:
        f.write(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
        starts = []
        for number, body in enumerate(objects, 1):
            starts.append(f.tell())
            f.write(b"%d 0 obj\n" % number + body + b"\nendobj\n")
        table = f.tell()
        f.write(b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1) + b"".join(b"%010d 00000 n \n" % at for at in starts)
                + b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objects) + 1, table))


def take(path, settings, out_dir):
    change = float(settings.get("change", 1)) / 100
    seconds, steps = float(settings.get("min_seconds", 2)), str(settings.get("steps", "last"))
    clip = surface.Clip(path)
    crop = box(str(settings.get("box", "")), clip)
    stretches = still(clip, crop, change, seconds)
    if not stretches:
        raise Unsuitable(f"no picture stands still for {seconds:g} seconds")
    with closing(_shown(clip, crop, [show for _, _, show, _ in stretches])) as pictures:
        slides = gather(pictures, stretches, change, steps)
    if not slides:
        raise Unsuitable("the pictures that stand still are empty")
    document, times = os.path.join(out_dir, "slides.pdf"), os.path.join(out_dir, "slides.json")
    pdf(slides, document)
    with open(times, "w", encoding="utf-8") as f:
        json.dump({"count": len(slides), "slides": [{"page": n, "shown": slide.shown} for n, slide in enumerate(slides, 1)]}, f)
    return {"document": {"path": document, "format": "pdf", "props": {"pages": len(slides)}},
            "times": {"path": times, "format": "json", "props": {"count": len(slides)}}}
